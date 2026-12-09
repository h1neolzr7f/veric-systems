/*
 * vs_exclip_avx2.h — Single-Header C99+AVX2 Implementation of ExCLIP-AVX2:
 *                    Exact Subspace Cauchy-Schwarz Inverted-List Pruning for IVF-Flat.
 *
 * Integrated from exclip-avx2-ivf-refutation (Wave 5 Egg 41).
 *
 * Verified Operating Envelope (Empirical Track 1/5 Real-Data Boundary):
 *   - RECOMMENDED ENVELOPE: 64D–256D embeddings OR clustered/low-rank high-D
 *     embeddings where a compact orthonormal subspace basis (sub_m = 8..32)
 *     captures a substantial fraction of intra-cluster variance, yielding strong
 *     exact IVF-Flat pruning speedups with 0% false prunes (100% exact top-k).
 *   - OUT-OF-ENVELOPE BEHAVIOR: On high-dimensional isotropic/uniform random
 *     vectors (D >= 512 with flat spectrum), distance concentration naturally
 *     reduces exact Cauchy-Schwarz pruning rates toward full scan; correctness
 *     remains 100% exact (0% false prunes), but prefer approximate quantization
 *     (e.g., `vs_cspq.h` or `vs_e8q_midrise_avx2.h`) for speed in that regime.
 *
 * Key Properties:
 *   - Overflow-checked allocations & clamped slice indexing (zero OOB reads).
 *   - Strict validation for NULL, 0-size, and NaN/Inf inputs.
 *   - Exact 4-stage pruning (Full-Radius InterCP -> Dual-Radius Subspace InterCP
 *     -> IntraCP Triangle Binary-Search Window -> SoA-8 Cauchy-Schwarz LB).
 *   - Bit-exact (0-ULP) portable C99 scalar and AVX2+FMA SoA-8 kernels.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_EXCLIP_AVX2_H
#define VERIC_SYSTEMS_EXCLIP_AVX2_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define VS_EXCLIP_HAS_AVX2 1
#else
#define VS_EXCLIP_HAS_AVX2 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VS_EXCLIP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define VS_EXCLIP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define VS_EXCLIP_LIKELY(x)   (x)
#define VS_EXCLIP_UNLIKELY(x) (x)
#endif

/* Empirically verified recommended operating envelope for ExCLIP exact pruning */
#define VS_EXCLIP_RECOMMENDED_MIN_DIM 32u
#define VS_EXCLIP_RECOMMENDED_MAX_DIM 256u

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Status Codes & Public Data Structures
 * ============================================================================ */

typedef enum vs_exclip_status {
    VS_EXCLIP_OK              =  0,
    VS_EXCLIP_ERR_NULL        = -1,
    VS_EXCLIP_ERR_INVALID_ARG = -2,
    VS_EXCLIP_ERR_NONFINITE   = -3,
    VS_EXCLIP_ERR_OVERFLOW    = -4,
    VS_EXCLIP_ERR_OOM         = -5
} vs_exclip_status_t;

typedef struct vs_exclip_topk_item {
    float    dist;
    uint32_t id;
} vs_exclip_topk_item_t;

typedef struct vs_exclip_search_stats {
    uint64_t full_evals;
    uint64_t inter_pruned;
    uint64_t intra_candidates;
    uint64_t lb_blocks_scanned;
} vs_exclip_search_stats_t;

typedef struct vs_exclip_cluster {
    uint32_t  count;
    uint32_t  n_blocks;
    uint32_t *ids;
    float    *vecs;       /* count * dim */
    float    *c_dists;    /* sorted ||v_i - c|| */
    float     r_max;      /* max ||v - c|| */
    float     r_par_max;  /* max ||P(v - c)|| */
    float     r_perp_max; /* max ||(v - c)_perp|| */
    float    *basis;      /* sub_m * dim orthonormal rows */
    float    *soa_par;    /* n_blocks * sub_m * 8 (32-byte aligned) */
    float    *soa_perp;   /* n_blocks * 8         (32-byte aligned) */
} vs_exclip_cluster_t;

typedef struct vs_exclip_index {
    uint32_t             n_vec;
    uint32_t             dim;
    uint32_t             n_list;
    uint32_t             sub_m;
    float               *centroids; /* n_list * dim */
    vs_exclip_cluster_t *clusters;
} vs_exclip_index_t;

/* ============================================================================
 * Overflow-Safe Memory & Input Hygiene Utilities
 * ============================================================================ */

static inline int vs_exclip_checked_mul_size(size_t a, size_t b, size_t *out) {
    if (out == NULL) return 0;
    if (a != 0u && b > SIZE_MAX / a) {
        *out = 0u;
        return 0;
    }
    *out = a * b;
    return 1;
}

static inline int vs_exclip_checked_mul3_size(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0u;
    if (!vs_exclip_checked_mul_size(a, b, &ab)) {
        if (out != NULL) *out = 0u;
        return 0;
    }
    return vs_exclip_checked_mul_size(ab, c, out);
}

static inline void *vs_exclip_checked_calloc(size_t count, size_t elem_size) {
    size_t total = 0u;
    if (count == 0u || elem_size == 0u) return NULL;
    if (!vs_exclip_checked_mul_size(count, elem_size, &total)) return NULL;
    return calloc(count, elem_size);
}

static inline void *vs_exclip_aligned_alloc_32(size_t count, size_t elem_size) {
    size_t total = 0u;
    size_t extra = 31u + sizeof(void *);
    if (count == 0u || elem_size == 0u) return NULL;
    if (!vs_exclip_checked_mul_size(count, elem_size, &total)) return NULL;
    if (total > SIZE_MAX - 31u) return NULL;
    total = (total + 31u) & ~(size_t)31u;
    if (total > SIZE_MAX - extra) return NULL;
    void *raw = malloc(total + extra);
    if (raw == NULL) return NULL;
    uintptr_t addr = ((uintptr_t)raw + (uintptr_t)sizeof(void *) + (uintptr_t)31u) & ~(uintptr_t)31u;
    void *aligned = (void *)addr;
    ((void **)aligned)[-1] = raw;
    memset(aligned, 0, total);
    return aligned;
}

static inline void vs_exclip_aligned_free_32(void *ptr) {
    if (ptr == NULL) return;
    free(((void **)ptr)[-1]);
}

static inline int vs_exclip_vec_is_finite(const float *v, uint32_t d) {
    if (v == NULL || d == 0u) return 0;
    for (uint32_t i = 0u; i < d; ++i) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

static inline uint32_t vs_exclip_ctz32(unsigned int x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(x);
#else
    uint32_t n = 0u;
    while ((x & 1u) == 0u) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

/* ============================================================================
 * Deterministic SplitMix64 PRNG & Safe Clamped Slice Indexing
 * ============================================================================ */

static inline uint64_t vs_exclip_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float vs_exclip_rand_uniform(uint64_t *state) {
    return (float)(vs_exclip_splitmix64(state) >> 40) * (1.0f / 16777216.0f);
}

static inline float vs_exclip_rand_normal(uint64_t *state) {
    float u1 = vs_exclip_rand_uniform(state);
    float u2 = vs_exclip_rand_uniform(state);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

static inline int vs_exclip_safe_slice_idx(float gmin2, float g2, float slice_len, int p) {
    if (p <= 0) return 0;
    if (!isfinite(gmin2) || !isfinite(g2) || !isfinite(slice_len) || slice_len <= 0.0f) {
        return 0;
    }
    double raw = floor(((double)g2 - (double)gmin2) / (double)slice_len);
    if (raw <= 0.0) return 0;
    if (raw >= (double)(p - 1)) return p - 1;
    return (int)raw;
}

/* ============================================================================
 * Bit-Exact (0-ULP) Portable Scalar & AVX2+FMA Vector Kernels
 * ============================================================================ */

static inline float vs_exclip_hsum8_exact(const float lanes[8]) {
    float s0 = lanes[0] + lanes[4];
    float s1 = lanes[1] + lanes[5];
    float s2 = lanes[2] + lanes[6];
    float s3 = lanes[3] + lanes[7];
    float h0 = s0 + s1;
    float h1 = s2 + s3;
    return h0 + h1;
}

static inline float vs_exclip_l2sq_scalar(const float *a, const float *b, uint32_t d) {
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum8[8];
    uint32_t i = 0u;
    if (a == NULL || b == NULL || d == 0u) return 0.0f;
    for (; i + 16u <= d; i += 16u) {
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            float d0 = a[i + lane] - b[i + lane];
            float d1 = a[i + 8u + lane] - b[i + 8u + lane];
            acc0[lane] = fmaf(d0, d0, acc0[lane]);
            acc1[lane] = fmaf(d1, d1, acc1[lane]);
        }
    }
    for (uint32_t lane = 0u; lane < 8u; ++lane) {
        sum8[lane] = acc0[lane] + acc1[lane];
    }
    float tail = vs_exclip_hsum8_exact(sum8);
    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        tail = fmaf(diff, diff, tail);
    }
    return tail;
}

static inline float vs_exclip_dot_scalar(const float *a, const float *b, uint32_t d) {
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum8[8];
    uint32_t i = 0u;
    if (a == NULL || b == NULL || d == 0u) return 0.0f;
    for (; i + 16u <= d; i += 16u) {
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            acc0[lane] = fmaf(a[i + lane], b[i + lane], acc0[lane]);
            acc1[lane] = fmaf(a[i + 8u + lane], b[i + 8u + lane], acc1[lane]);
        }
    }
    for (uint32_t lane = 0u; lane < 8u; ++lane) {
        sum8[lane] = acc0[lane] + acc1[lane];
    }
    float tail = vs_exclip_hsum8_exact(sum8);
    for (; i < d; ++i) {
        tail = fmaf(a[i], b[i], tail);
    }
    return tail;
}

#if VS_EXCLIP_HAS_AVX2
static inline float vs_exclip_hsum256_exact(__m256 v) {
    /* Bit-exact (0-ULP) horizontal reduction matching vs_exclip_hsum8_exact:
     * ((l0+l4)+(l1+l5)) + ((l2+l6)+(l3+l7)), avoiding slow multi-uop vhaddps. */
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);                 /* [s0, s1, s2, s3] */
    __m128 p  = _mm_add_ps(s, _mm_shuffle_ps(s, s, 0xB1)); /* [s0+s1, s1+s0, s2+s3, s3+s2] */
    __m128 h1 = _mm_movehl_ps(p, p);                /* [s2+s3, ...] */
    return _mm_cvtss_f32(_mm_add_ss(p, h1));        /* (s0+s1) + (s2+s3) */
}

static inline float vs_exclip_l2sq_avx2(const float *a, const float *b, uint32_t d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    if (VS_EXCLIP_UNLIKELY(a == NULL || b == NULL || d == 0u)) return 0.0f;
    for (; i + 16u <= d; i += 16u) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    float total = vs_exclip_hsum256_exact(_mm256_add_ps(acc0, acc1));
    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        total = fmaf(diff, diff, total);
    }
    return total;
}

static inline float vs_exclip_dot_avx2(const float *a, const float *b, uint32_t d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    if (VS_EXCLIP_UNLIKELY(a == NULL || b == NULL || d == 0u)) return 0.0f;
    for (; i + 16u <= d; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    float total = vs_exclip_hsum256_exact(_mm256_add_ps(acc0, acc1));
    for (; i < d; ++i) {
        total = fmaf(a[i], b[i], total);
    }
    return total;
}
#endif

static inline float vs_exclip_l2sq(const float *a, const float *b, uint32_t d) {
#if VS_EXCLIP_HAS_AVX2
    return vs_exclip_l2sq_avx2(a, b, d);
#else
    return vs_exclip_l2sq_scalar(a, b, d);
#endif
}

static inline float vs_exclip_dot(const float *a, const float *b, uint32_t d) {
#if VS_EXCLIP_HAS_AVX2
    return vs_exclip_dot_avx2(a, b, d);
#else
    return vs_exclip_dot_scalar(a, b, d);
#endif
}

/* Bit-exact (0-ULP) in-place residual deflation: r[i] = fmaf(-p, b[i], r[i]).
 * Eliminates FP32 catastrophic cancellation when computing ||r_perp||_2 for
 * large-magnitude vectors lying near or inside span(basis). */
static inline void vs_exclip_axpy_neg_scalar(float *r, const float *b, float p, uint32_t d) {
    if (r == NULL || b == NULL || d == 0u) return;
    for (uint32_t i = 0u; i < d; ++i) {
        r[i] = fmaf(-p, b[i], r[i]);
    }
}

#if VS_EXCLIP_HAS_AVX2
static inline void vs_exclip_axpy_neg_avx2(float *r, const float *b, float p, uint32_t d) {
    if (VS_EXCLIP_UNLIKELY(r == NULL || b == NULL || d == 0u)) return;
    __m256 vp = _mm256_set1_ps(p);
    uint32_t i = 0u;
    for (; i + 16u <= d; i += 16u) {
        __m256 r0 = _mm256_loadu_ps(r + i);
        __m256 r1 = _mm256_loadu_ps(r + i + 8u);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 b1 = _mm256_loadu_ps(b + i + 8u);
        _mm256_storeu_ps(r + i,      _mm256_fnmadd_ps(vp, b0, r0));
        _mm256_storeu_ps(r + i + 8u, _mm256_fnmadd_ps(vp, b1, r1));
    }
    for (; i + 8u <= d; i += 8u) {
        __m256 r0 = _mm256_loadu_ps(r + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(r + i, _mm256_fnmadd_ps(vp, b0, r0));
    }
    for (; i < d; ++i) {
        r[i] = fmaf(-p, b[i], r[i]);
    }
}
#endif

static inline void vs_exclip_axpy_neg(float *r, const float *b, float p, uint32_t d) {
#if VS_EXCLIP_HAS_AVX2
    vs_exclip_axpy_neg_avx2(r, b, p, d);
#else
    vs_exclip_axpy_neg_scalar(r, b, p, d);
#endif
}

/* Scale-aware conservative pruning threshold that absorbs tiny FP32 ULP drift
 * in projection/norm arithmetic (proportional to ||q - c|| + r_max) without
 * weakening pruning power on normal-scale embeddings. */
static inline float vs_exclip_slack_thresh(float max_dist, float norm_eps) {
    if (!isfinite(max_dist) || max_dist < 0.0f) return (float)INFINITY;
    float base = max_dist * 1.00001f + 1e-5f;
    float r    = sqrtf(max_dist) + norm_eps;
    float s    = r * r;
    float out  = (s > base) ? s : base;
    return isfinite(out) ? out : (float)INFINITY;
}

static inline void vs_exclip_block_lb8_scalar(
    const float *q_par, float q_perp, uint32_t sub_m,
    const float *bp, const float *bperp, float out_lb[8]
) {
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t m = 0u;
    for (; m + 2u <= sub_m; m += 2u) {
        const float *row0 = bp + (size_t)m * 8u;
        const float *row1 = bp + (size_t)(m + 1u) * 8u;
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            float d0 = q_par[m] - row0[lane];
            float d1 = q_par[m + 1u] - row1[lane];
            acc0[lane] = fmaf(d0, d0, acc0[lane]);
            acc1[lane] = fmaf(d1, d1, acc1[lane]);
        }
    }
    for (; m < sub_m; ++m) {
        const float *row = bp + (size_t)m * 8u;
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            float d0 = q_par[m] - row[lane];
            acc0[lane] = fmaf(d0, d0, acc0[lane]);
        }
    }
    for (uint32_t lane = 0u; lane < 8u; ++lane) {
        float dp = q_perp - bperp[lane];
        out_lb[lane] = fmaf(dp, dp, acc0[lane] + acc1[lane]);
    }
}

#if VS_EXCLIP_HAS_AVX2
static inline void vs_exclip_block_lb8_avx2(
    const float *q_par, float q_perp, uint32_t sub_m,
    const float *bp, const float *bperp, float out_lb[8]
) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 v_qperp = _mm256_set1_ps(q_perp);
    uint32_t m = 0u;
    for (; m + 2u <= sub_m; m += 2u) {
        __m256 d0 = _mm256_sub_ps(_mm256_set1_ps(q_par[m]), _mm256_load_ps(bp + (size_t)m * 8u));
        __m256 d1 = _mm256_sub_ps(_mm256_set1_ps(q_par[m + 1u]), _mm256_load_ps(bp + (size_t)(m + 1u) * 8u));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    for (; m < sub_m; ++m) {
        __m256 d0 = _mm256_sub_ps(_mm256_set1_ps(q_par[m]), _mm256_load_ps(bp + (size_t)m * 8u));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    }
    __m256 dp = _mm256_sub_ps(v_qperp, _mm256_load_ps(bperp));
    __m256 lb = _mm256_fmadd_ps(dp, dp, _mm256_add_ps(acc0, acc1));
    _mm256_storeu_ps(out_lb, lb);
}
#endif

/* ============================================================================
 * Max-Heap Top-k Maintenance & Binary Search Helpers
 * ============================================================================ */

static inline int vs_exclip_topk_better(float d_new, uint32_t id_new, float d_old, uint32_t id_old) {
    return (d_new < d_old) || (d_new == d_old && id_new < id_old);
}

static inline int vs_exclip_topk_worse(float d_a, uint32_t id_a, float d_b, uint32_t id_b) {
    return (d_a > d_b) || (d_a == d_b && id_a > id_b);
}

static inline void vs_exclip_topk_insert(
    vs_exclip_topk_item_t *heap, uint32_t *sz, uint32_t k, float dist, uint32_t id
) {
    if (k == 0u) return;
    if (*sz < k) {
        uint32_t i = (*sz)++;
        heap[i].dist = dist;
        heap[i].id   = id;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!vs_exclip_topk_worse(heap[i].dist, heap[i].id, heap[p].dist, heap[p].id)) break;
            vs_exclip_topk_item_t t = heap[p];
            heap[p] = heap[i];
            heap[i] = t;
            i = p;
        }
    } else if (vs_exclip_topk_better(dist, id, heap[0].dist, heap[0].id)) {
        uint32_t i = 0u;
        heap[0].dist = dist;
        heap[0].id   = id;
        for (;;) {
            uint32_t l  = 2u * i + 1u;
            uint32_t r  = l + 1u;
            uint32_t lg = i;
            if (l < k && vs_exclip_topk_worse(heap[l].dist, heap[l].id, heap[lg].dist, heap[lg].id)) lg = l;
            if (r < k && vs_exclip_topk_worse(heap[r].dist, heap[r].id, heap[lg].dist, heap[lg].id)) lg = r;
            if (lg == i) break;
            vs_exclip_topk_item_t t = heap[i];
            heap[i]  = heap[lg];
            heap[lg] = t;
            i = lg;
        }
    }
}

static inline uint32_t vs_exclip_lower_bound_f(const float *arr, uint32_t n, float val) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static inline int64_t vs_exclip_upper_bound_f(const float *arr, uint32_t n, float val) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= val) lo = mid + 1u;
        else hi = mid;
    }
    return (int64_t)lo - 1;
}

typedef struct vs_exclip_pair_fu32 {
    float    d;
    uint32_t idx;
} vs_exclip_pair_fu32_t;

static inline int vs_exclip_cmp_pairfu32(const void *a, const void *b) {
    const vs_exclip_pair_fu32_t *pa = (const vs_exclip_pair_fu32_t *)a;
    const vs_exclip_pair_fu32_t *pb = (const vs_exclip_pair_fu32_t *)b;
    if (pa->d < pb->d) return -1;
    if (pa->d > pb->d) return 1;
    if (pa->idx < pb->idx) return -1;
    if (pa->idx > pb->idx) return 1;
    return 0;
}

static inline int vs_exclip_cmp_topk_asc(const void *a, const void *b) {
    const vs_exclip_topk_item_t *pa = (const vs_exclip_topk_item_t *)a;
    const vs_exclip_topk_item_t *pb = (const vs_exclip_topk_item_t *)b;
    if (pa->dist < pb->dist) return -1;
    if (pa->dist > pb->dist) return 1;
    if (pa->id < pb->id) return -1;
    if (pa->id > pb->id) return 1;
    return 0;
}

/* ============================================================================
 * Index Construction & Destruction
 * ============================================================================ */

static inline void vs_exclip_index_free(vs_exclip_index_t *idx) {
    if (idx == NULL) return;
    if (idx->clusters != NULL) {
        for (uint32_t c = 0u; c < idx->n_list; ++c) {
            free(idx->clusters[c].ids);
            free(idx->clusters[c].vecs);
            free(idx->clusters[c].c_dists);
            free(idx->clusters[c].basis);
            vs_exclip_aligned_free_32(idx->clusters[c].soa_par);
            vs_exclip_aligned_free_32(idx->clusters[c].soa_perp);
        }
        free(idx->clusters);
    }
    free(idx->centroids);
    memset(idx, 0, sizeof(*idx));
}

static inline void vs_exclip_mgs_2pass_orthonormalize(float *basis, uint32_t sub_m, uint32_t dim) {
    for (uint32_t m = 0u; m < sub_m; ++m) {
        float *bm = basis + (size_t)m * dim;
        float init_nrm2 = vs_exclip_dot(bm, bm, dim);
        float nrm2 = 0.0f, nrm = 0.0f;

        if (init_nrm2 > 0.0f && isfinite(init_nrm2)) {
            float init_inv = 1.0f / sqrtf(init_nrm2);
            for (uint32_t j = 0u; j < dim; ++j) bm[j] *= init_inv;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t k = 0u; k < m; ++k) {
                    const float *bk = basis + (size_t)k * dim;
                    float proj = vs_exclip_dot(bm, bk, dim);
                    for (uint32_t j = 0u; j < dim; ++j) bm[j] -= proj * bk[j];
                }
            }
            nrm2 = vs_exclip_dot(bm, bm, dim);
            nrm  = (nrm2 > 0.0f && isfinite(nrm2)) ? sqrtf(nrm2) : 0.0f;
        }

        if (nrm < 1e-5f) {
            for (uint32_t cand = 0u; cand < dim; ++cand) {
                memset(bm, 0, (size_t)dim * sizeof(float));
                bm[(m + cand) % dim] = 1.0f;
                for (int pass = 0; pass < 2; ++pass) {
                    for (uint32_t k = 0u; k < m; ++k) {
                        const float *bk = basis + (size_t)k * dim;
                        float proj = vs_exclip_dot(bm, bk, dim);
                        for (uint32_t j = 0u; j < dim; ++j) bm[j] -= proj * bk[j];
                    }
                }
                nrm2 = vs_exclip_dot(bm, bm, dim);
                nrm  = (nrm2 > 0.0f && isfinite(nrm2)) ? sqrtf(nrm2) : 0.0f;
                if (nrm >= 1e-5f) break;
            }
        }

        if (nrm >= 1e-5f && isfinite(nrm)) {
            float inv = 1.0f / nrm;
            for (uint32_t j = 0u; j < dim; ++j) bm[j] *= inv;
        } else {
            memset(bm, 0, (size_t)dim * sizeof(float));
        }
    }
}

static inline vs_exclip_status_t vs_exclip_build_cluster_subspace(
    vs_exclip_cluster_t *cl, const float *centroid, uint32_t dim, uint32_t sub_m, uint64_t *rng
) {
    size_t basis_elems = 0u, basis_bytes = 0u;
    size_t soa_par_elems = 0u, soa_perp_elems = 0u;

    if (cl->count == 0u) {
        cl->n_blocks   = 0u;
        cl->r_max      = 0.0f;
        cl->r_par_max  = 0.0f;
        cl->r_perp_max = 0.0f;
        return VS_EXCLIP_OK;
    }
    if (!vs_exclip_checked_mul_size((size_t)sub_m, (size_t)dim, &basis_elems) ||
        !vs_exclip_checked_mul3_size((size_t)sub_m, (size_t)dim, sizeof(float), &basis_bytes)) {
        return VS_EXCLIP_ERR_OVERFLOW;
    }
    cl->basis = (float *)vs_exclip_checked_calloc(basis_elems, sizeof(float));
    float *tmp = (float *)vs_exclip_checked_calloc(basis_elems, sizeof(float));
    float *r   = (float *)vs_exclip_checked_calloc((size_t)dim, sizeof(float));
    if (cl->basis == NULL || tmp == NULL || r == NULL) {
        free(tmp);
        free(r);
        return VS_EXCLIP_ERR_OOM;
    }

    for (uint32_t m = 0u; m < sub_m; ++m) {
        for (uint32_t j = 0u; j < dim; ++j) {
            cl->basis[(size_t)m * dim + j] = vs_exclip_rand_normal(rng);
        }
    }

    uint32_t step = (cl->count > 256u) ? (cl->count / 256u) : 1u;
    for (uint32_t iter = 0u; iter < 3u; ++iter) {
        vs_exclip_mgs_2pass_orthonormalize(cl->basis, sub_m, dim);
        memset(tmp, 0, basis_bytes);
        for (uint32_t i = 0u; i < cl->count; i += step) {
            const float *v = cl->vecs + (size_t)i * dim;
            for (uint32_t j = 0u; j < dim; ++j) r[j] = v[j] - centroid[j];
            for (uint32_t m = 0u; m < sub_m; ++m) {
                float c_m = vs_exclip_dot(r, cl->basis + (size_t)m * dim, dim);
                float *tm = tmp + (size_t)m * dim;
                for (uint32_t j = 0u; j < dim; ++j) tm[j] += c_m * r[j];
            }
        }
        memcpy(cl->basis, tmp, basis_bytes);
    }

    vs_exclip_mgs_2pass_orthonormalize(cl->basis, sub_m, dim);

    cl->n_blocks = cl->count ? (((cl->count - 1u) / 8u) + 1u) : 0u;
    if (!vs_exclip_checked_mul3_size((size_t)cl->n_blocks, (size_t)sub_m, 8u, &soa_par_elems) ||
        !vs_exclip_checked_mul_size((size_t)cl->n_blocks, 8u, &soa_perp_elems)) {
        free(tmp);
        free(r);
        return VS_EXCLIP_ERR_OVERFLOW;
    }
    cl->soa_par  = (float *)vs_exclip_aligned_alloc_32(soa_par_elems, sizeof(float));
    cl->soa_perp = (float *)vs_exclip_aligned_alloc_32(soa_perp_elems, sizeof(float));
    if (cl->soa_par == NULL || cl->soa_perp == NULL) {
        free(tmp);
        free(r);
        return VS_EXCLIP_ERR_OOM;
    }

    cl->r_max      = 0.0f;
    cl->r_par_max  = 0.0f;
    cl->r_perp_max = 0.0f;
    for (uint32_t i = 0u; i < cl->count; ++i) {
        uint32_t blk  = i >> 3;
        uint32_t lane = i & 7u;
        const float *v = cl->vecs + (size_t)i * dim;
        for (uint32_t j = 0u; j < dim; ++j) r[j] = v[j] - centroid[j];
        float r2 = vs_exclip_dot(r, r, dim);
        float par2 = 0.0f;
        for (uint32_t m = 0u; m < sub_m; ++m) {
            const float *bm = cl->basis + (size_t)m * dim;
            float p = vs_exclip_dot(r, bm, dim);
            cl->soa_par[((size_t)blk * sub_m + m) * 8u + lane] = p;
            par2 += p * p;
            vs_exclip_axpy_neg(r, bm, p, dim);
        }
        float perp2 = vs_exclip_dot(r, r, dim);
        if (!(perp2 > 0.0f) || !isfinite(perp2)) perp2 = 0.0f;
        float r_nrm    = sqrtf(r2);
        float par_nrm  = sqrtf(par2);
        float perp_nrm = sqrtf(perp2);
        cl->soa_perp[(size_t)blk * 8u + lane] = perp_nrm;
        if (r_nrm > cl->r_max) cl->r_max = r_nrm;
        if (par_nrm > cl->r_par_max) cl->r_par_max = par_nrm;
        if (perp_nrm > cl->r_perp_max) cl->r_perp_max = perp_nrm;
    }

    uint32_t rem = cl->count & 7u;
    if (rem != 0u) {
        uint32_t blk = cl->n_blocks - 1u;
        for (uint32_t lane = rem; lane < 8u; ++lane) {
            cl->soa_perp[(size_t)blk * 8u + lane] = 1e15f;
        }
    }

    free(tmp);
    free(r);
    return VS_EXCLIP_OK;
}

static inline vs_exclip_status_t vs_exclip_index_build(
    vs_exclip_index_t *idx,
    const float *vecs, uint32_t n_vec, uint32_t dim,
    const float *centroids, uint32_t n_list, uint32_t sub_m,
    uint64_t seed
) {
    size_t cent_elems = 0u, vec_elems = 0u, cent_bytes = 0u, vec_bytes = 0u;
    uint64_t rng = seed ? seed : 0x20260629ULL;

    if (idx == NULL || vecs == NULL || centroids == NULL) return VS_EXCLIP_ERR_NULL;
    memset(idx, 0, sizeof(*idx));
    if (n_vec == 0u || dim == 0u || n_list == 0u || sub_m == 0u || sub_m > dim) {
        return VS_EXCLIP_ERR_INVALID_ARG;
    }
    if (!vs_exclip_checked_mul_size((size_t)n_vec, (size_t)dim, &vec_elems) ||
        !vs_exclip_checked_mul_size((size_t)n_list, (size_t)dim, &cent_elems) ||
        !vs_exclip_checked_mul3_size((size_t)n_vec, (size_t)dim, sizeof(float), &vec_bytes) ||
        !vs_exclip_checked_mul3_size((size_t)n_list, (size_t)dim, sizeof(float), &cent_bytes)) {
        return VS_EXCLIP_ERR_OVERFLOW;
    }
    (void)vec_bytes;
    for (uint32_t c = 0u; c < n_list; ++c) {
        if (!vs_exclip_vec_is_finite(centroids + (size_t)c * dim, dim)) return VS_EXCLIP_ERR_NONFINITE;
    }
    for (uint32_t i = 0u; i < n_vec; ++i) {
        if (!vs_exclip_vec_is_finite(vecs + (size_t)i * dim, dim)) return VS_EXCLIP_ERR_NONFINITE;
    }

    idx->n_vec     = n_vec;
    idx->dim       = dim;
    idx->n_list    = n_list;
    idx->sub_m     = sub_m;
    idx->centroids = (float *)vs_exclip_checked_calloc(cent_elems, sizeof(float));
    idx->clusters  = (vs_exclip_cluster_t *)vs_exclip_checked_calloc((size_t)n_list, sizeof(vs_exclip_cluster_t));
    uint32_t *assign = (uint32_t *)vs_exclip_checked_calloc((size_t)n_vec, sizeof(uint32_t));
    uint32_t *counts = (uint32_t *)vs_exclip_checked_calloc((size_t)n_list, sizeof(uint32_t));
    if (idx->centroids == NULL || idx->clusters == NULL || assign == NULL || counts == NULL) {
        free(assign);
        free(counts);
        vs_exclip_index_free(idx);
        return VS_EXCLIP_ERR_OOM;
    }
    memcpy(idx->centroids, centroids, cent_bytes);

    for (uint32_t i = 0u; i < n_vec; ++i) {
        const float *v = vecs + (size_t)i * dim;
        uint32_t best_c = 0u;
        float best_d = vs_exclip_l2sq(v, idx->centroids, dim);
        for (uint32_t c = 1u; c < n_list; ++c) {
            float d = vs_exclip_l2sq(v, idx->centroids + (size_t)c * dim, dim);
            if (d < best_d) {
                best_d = d;
                best_c = c;
            }
        }
        assign[i] = best_c;
        counts[best_c]++;
    }

    for (uint32_t c = 0u; c < n_list; ++c) {
        size_t cl_vec_elems = 0u;
        idx->clusters[c].count = 0u;
        if (counts[c] == 0u) continue;
        if (!vs_exclip_checked_mul_size((size_t)counts[c], (size_t)dim, &cl_vec_elems)) {
            free(assign);
            free(counts);
            vs_exclip_index_free(idx);
            return VS_EXCLIP_ERR_OVERFLOW;
        }
        idx->clusters[c].ids     = (uint32_t *)vs_exclip_checked_calloc((size_t)counts[c], sizeof(uint32_t));
        idx->clusters[c].vecs    = (float *)vs_exclip_checked_calloc(cl_vec_elems, sizeof(float));
        idx->clusters[c].c_dists = (float *)vs_exclip_checked_calloc((size_t)counts[c], sizeof(float));
        if (idx->clusters[c].ids == NULL || idx->clusters[c].vecs == NULL ||
            idx->clusters[c].c_dists == NULL) {
            free(assign);
            free(counts);
            vs_exclip_index_free(idx);
            return VS_EXCLIP_ERR_OOM;
        }
    }

    for (uint32_t i = 0u; i < n_vec; ++i) {
        uint32_t cc  = assign[i];
        uint32_t pos = idx->clusters[cc].count++;
        idx->clusters[cc].ids[pos] = i;
        memcpy(idx->clusters[cc].vecs + (size_t)pos * dim,
               vecs + (size_t)i * dim, (size_t)dim * sizeof(float));
    }

    for (uint32_t c = 0u; c < n_list; ++c) {
        vs_exclip_cluster_t *cl = &idx->clusters[c];
        uint32_t n = cl->count;
        if (n == 0u) continue;
        size_t cl_vec_elems = 0u;
        if (!vs_exclip_checked_mul_size((size_t)n, (size_t)dim, &cl_vec_elems)) {
            free(assign);
            free(counts);
            vs_exclip_index_free(idx);
            return VS_EXCLIP_ERR_OVERFLOW;
        }
        vs_exclip_pair_fu32_t *arr = (vs_exclip_pair_fu32_t *)vs_exclip_checked_calloc((size_t)n, sizeof(vs_exclip_pair_fu32_t));
        uint32_t *nids = (uint32_t *)vs_exclip_checked_calloc((size_t)n, sizeof(uint32_t));
        float *nvecs   = (float *)vs_exclip_checked_calloc(cl_vec_elems, sizeof(float));
        if (arr == NULL || nids == NULL || nvecs == NULL) {
            free(arr); free(nids); free(nvecs);
            free(assign); free(counts);
            vs_exclip_index_free(idx);
            return VS_EXCLIP_ERR_OOM;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            arr[i].d   = sqrtf(vs_exclip_l2sq(idx->centroids + (size_t)c * dim,
                                              cl->vecs + (size_t)i * dim, dim));
            arr[i].idx = i;
        }
        qsort(arr, (size_t)n, sizeof(vs_exclip_pair_fu32_t), vs_exclip_cmp_pairfu32);
        for (uint32_t i = 0u; i < n; ++i) {
            cl->c_dists[i] = arr[i].d;
            nids[i]        = cl->ids[arr[i].idx];
            memcpy(nvecs + (size_t)i * dim,
                   cl->vecs + (size_t)arr[i].idx * dim, (size_t)dim * sizeof(float));
        }
        free(arr);
        free(cl->ids);
        free(cl->vecs);
        cl->ids  = nids;
        cl->vecs = nvecs;

        vs_exclip_status_t st = vs_exclip_build_cluster_subspace(
            cl, idx->centroids + (size_t)c * dim, dim, sub_m, &rng);
        if (st != VS_EXCLIP_OK) {
            free(assign);
            free(counts);
            vs_exclip_index_free(idx);
            return st;
        }
    }

    free(assign);
    free(counts);
    return VS_EXCLIP_OK;
}

/* ============================================================================
 * ExCLIP Cluster Scan (Scalar & AVX2+FMA — 0% False Prunes)
 * ============================================================================ */

static inline void vs_exclip_scan_cluster(
    const vs_exclip_cluster_t *cl,
    const float *q,
    const float *centroid,
    uint32_t dim,
    uint32_t sub_m,
    float qc_d2,
    uint32_t k,
    vs_exclip_topk_item_t *heap,
    uint32_t *hsz,
    vs_exclip_search_stats_t *stats,
    int force_scalar,
    float *scratch_rq,
    float *scratch_qpar
) {
    if (cl->count == 0u || k == 0u) return;

    float max_dist   = (*hsz == k) ? heap[0].dist : (float)INFINITY;
    float qc_d       = sqrtf(qc_d2);
    int finite_norms = isfinite(qc_d2) && isfinite(cl->r_max);
    float norm_eps   = finite_norms ? (1e-5f * (qc_d + cl->r_max)) : 0.0f;

    /* Stage 1: Exact O(1) Full-Radius InterCP */
    if (*hsz == k && finite_norms && isfinite(max_dist)) {
        float gap = qc_d - cl->r_max;
        float slack_thresh = vs_exclip_slack_thresh(max_dist, norm_eps);
        if (gap > 0.0f && gap * gap > slack_thresh) {
            if (stats != NULL) stats->inter_pruned++;
            return;
        }
    }

    /* Project residual r_q = q - centroid onto orthonormal basis P and deflate
     * in-place so q_perp = ||r_q - P(r_q)||_2 has ZERO catastrophic cancellation. */
    for (uint32_t j = 0u; j < dim; ++j) scratch_rq[j] = q[j] - centroid[j];
    float q_par2 = 0.0f;
    for (uint32_t m = 0u; m < sub_m; ++m) {
        const float *bm = cl->basis + (size_t)m * dim;
        float p = force_scalar
            ? vs_exclip_dot_scalar(scratch_rq, bm, dim)
            : vs_exclip_dot(scratch_rq, bm, dim);
        scratch_qpar[m] = p;
        q_par2 += p * p;
        if (force_scalar) {
            vs_exclip_axpy_neg_scalar(scratch_rq, bm, p, dim);
        } else {
            vs_exclip_axpy_neg(scratch_rq, bm, p, dim);
        }
    }
    float q_perp2 = force_scalar
        ? vs_exclip_dot_scalar(scratch_rq, scratch_rq, dim)
        : vs_exclip_dot(scratch_rq, scratch_rq, dim);
    if (!(q_perp2 > 0.0f) || !isfinite(q_perp2)) q_perp2 = 0.0f;
    float q_perp    = sqrtf(q_perp2);
    float q_par_nrm = sqrtf(q_par2);

    /* Stage 2: Exact O(1) Dual-Radius Subspace InterCP */
    if (*hsz == k && finite_norms && isfinite(max_dist) &&
        isfinite(q_par_nrm) && isfinite(q_perp) &&
        isfinite(cl->r_par_max) && isfinite(cl->r_perp_max)) {
        float g_par  = q_par_nrm - cl->r_par_max - norm_eps;
        float g_perp = q_perp - cl->r_perp_max - norm_eps;
        float lb_cluster = (g_par > 0.0f ? g_par * g_par : 0.0f) +
                           (g_perp > 0.0f ? g_perp * g_perp : 0.0f);
        float slack_thresh = vs_exclip_slack_thresh(max_dist, norm_eps);
        if (lb_cluster > slack_thresh) {
            if (stats != NULL) stats->inter_pruned++;
            return;
        }
    }

    /* Stage 3: Exact IntraCP Triangle-Inequality Binary-Search Window */
    uint32_t idx_l = 0u;
    int64_t idx_r_signed = (int64_t)cl->count - 1;
    if (*hsz == k && finite_norms && isfinite(max_dist)) {
        float r_thresh = sqrtf(vs_exclip_slack_thresh(max_dist, norm_eps));
        if (isfinite(r_thresh)) {
            float d_left  = qc_d - r_thresh;
            float d_right = qc_d + r_thresh;
            if (d_left > 0.0f) idx_l = vs_exclip_lower_bound_f(cl->c_dists, cl->count, d_left);
            idx_r_signed = vs_exclip_upper_bound_f(cl->c_dists, cl->count, d_right);
            if ((int64_t)idx_l > idx_r_signed) return;
        }
    }
    uint32_t idx_r = (uint32_t)idx_r_signed;
    if (stats != NULL) stats->intra_candidates += (uint64_t)(idx_r - idx_l + 1u);

    /* Stage 4: SoA-8 Exact Subspace Cauchy-Schwarz Lower-Bound Filter */
    uint32_t blk_l = idx_l >> 3;
    uint32_t blk_r = idx_r >> 3;
    float thresh   = (*hsz == k && finite_norms) ? vs_exclip_slack_thresh(heap[0].dist, norm_eps) : (float)INFINITY;

#if VS_EXCLIP_HAS_AVX2
    if (!force_scalar && sub_m <= 64u) {
        __m256 v_qperp = _mm256_set1_ps(q_perp);
        __m256 v_qpar[64];
        __m256 v_thresh = _mm256_set1_ps(thresh);
        for (uint32_t m = 0u; m < sub_m; ++m) v_qpar[m] = _mm256_set1_ps(scratch_qpar[m]);

        uint64_t local_full_evals = 0u;
        for (uint32_t blk = blk_l; blk <= blk_r; ++blk) {
            const float *bp = cl->soa_par + (size_t)blk * sub_m * 8u;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            uint32_t m = 0u;
            for (; m + 2u <= sub_m; m += 2u) {
                __m256 d0 = _mm256_sub_ps(v_qpar[m], _mm256_load_ps(bp + (size_t)m * 8u));
                __m256 d1 = _mm256_sub_ps(v_qpar[m + 1u], _mm256_load_ps(bp + (size_t)(m + 1u) * 8u));
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            }
            for (; m < sub_m; ++m) {
                __m256 d0 = _mm256_sub_ps(v_qpar[m], _mm256_load_ps(bp + (size_t)m * 8u));
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            }
            __m256 dp  = _mm256_sub_ps(v_qperp, _mm256_load_ps(cl->soa_perp + (size_t)blk * 8u));
            __m256 lb  = _mm256_fmadd_ps(dp, dp, _mm256_add_ps(acc0, acc1));
            __m256 cmp = _mm256_cmp_ps(lb, v_thresh, _CMP_NGT_UQ);
            int mask   = _mm256_movemask_ps(cmp);
            while (VS_EXCLIP_UNLIKELY(mask != 0)) {
                uint32_t lane  = vs_exclip_ctz32((unsigned int)mask);
                uint32_t idx_v = (blk << 3) + lane;
                mask &= mask - 1;
                if (idx_v < idx_l || idx_v > idx_r) continue;
                local_full_evals++;
                float d2 = vs_exclip_l2sq_avx2(q, cl->vecs + (size_t)idx_v * dim, dim);
                if (*hsz < k || vs_exclip_topk_better(d2, cl->ids[idx_v], heap[0].dist, heap[0].id)) {
                    vs_exclip_topk_insert(heap, hsz, k, d2, cl->ids[idx_v]);
                    if (*hsz == k && finite_norms) {
                        v_thresh = _mm256_set1_ps(vs_exclip_slack_thresh(heap[0].dist, norm_eps));
                    }
                }
            }
        }
        if (stats != NULL) {
            stats->lb_blocks_scanned += (uint64_t)(blk_r - blk_l + 1u);
            stats->full_evals        += local_full_evals;
        }
        return;
    }
#endif

    for (uint32_t blk = blk_l; blk <= blk_r; ++blk) {
        float lbs[8];
        const float *bp    = cl->soa_par + (size_t)blk * sub_m * 8u;
        const float *bperp = cl->soa_perp + (size_t)blk * 8u;
        if (stats != NULL) stats->lb_blocks_scanned++;
#if VS_EXCLIP_HAS_AVX2
        if (!force_scalar) {
            vs_exclip_block_lb8_avx2(scratch_qpar, q_perp, sub_m, bp, bperp, lbs);
        } else {
            vs_exclip_block_lb8_scalar(scratch_qpar, q_perp, sub_m, bp, bperp, lbs);
        }
#else
        vs_exclip_block_lb8_scalar(scratch_qpar, q_perp, sub_m, bp, bperp, lbs);
#endif
        float blk_thresh = thresh;
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            uint32_t idx_v = (blk << 3) + lane;
            if (lbs[lane] > blk_thresh) continue;
            if (idx_v < idx_l || idx_v > idx_r) continue;
            if (stats != NULL) stats->full_evals++;
            float d2 = force_scalar
                ? vs_exclip_l2sq_scalar(q, cl->vecs + (size_t)idx_v * dim, dim)
                : vs_exclip_l2sq(q, cl->vecs + (size_t)idx_v * dim, dim);
            if (*hsz < k || vs_exclip_topk_better(d2, cl->ids[idx_v], heap[0].dist, heap[0].id)) {
                vs_exclip_topk_insert(heap, hsz, k, d2, cl->ids[idx_v]);
                if (*hsz == k && finite_norms) {
                    thresh = vs_exclip_slack_thresh(heap[0].dist, norm_eps);
                }
            }
        }
    }
}

/* ============================================================================
 * Auto-Dispatch Envelope Helpers & Public Query Entrypoints
 * ============================================================================ */

/* Static dimension-based dispatch heuristic matching the verified 32D-256D
 * operating envelope (returns 1 if ExCLIP is recommended, 0 if flat AVX2 L2
 * or approximate quantization is preferable for isotropic high-D vectors). */
static inline int vs_exclip_should_use(uint32_t dim) {
    return (dim >= VS_EXCLIP_RECOMMENDED_MIN_DIM &&
            dim <= VS_EXCLIP_RECOMMENDED_MAX_DIM) ? 1 : 0;
}

/* Index-aware O(n_list) dispatch heuristic: inspects the precomputed cluster
 * subspace residual ratio (r_perp_max / r_max). Returns 1 whenever the learned
 * subspace captures substantial intra-cluster energy (even at D=768 low-rank),
 * and 0 on flat isotropic spectra where brute-force AVX2 L2 is faster. */
static inline int vs_exclip_should_use_index(const vs_exclip_index_t *idx) {
    if (idx == NULL || idx->clusters == NULL || idx->n_list == 0u || idx->dim == 0u) {
        return 0;
    }
    if (idx->dim < VS_EXCLIP_RECOMMENDED_MIN_DIM) {
        return 0;
    }
    double sum_ratio = 0.0;
    uint32_t nonempty = 0u;
    for (uint32_t c = 0u; c < idx->n_list; ++c) {
        const vs_exclip_cluster_t *cl = &idx->clusters[c];
        if (cl->count > 0u && cl->r_max > 1e-7f) {
            sum_ratio += (double)cl->r_perp_max / (double)cl->r_max;
            nonempty++;
        }
    }
    if (nonempty == 0u) return 0;
    double mean_perp_ratio = sum_ratio / (double)nonempty;
    /* Strong low-rank concentration wins across all D (including D=768);
     * moderate concentration wins inside the 32D-256D envelope. */
    if (mean_perp_ratio <= 0.65) return 1;
    if (vs_exclip_should_use(idx->dim) && mean_perp_ratio <= 0.78) return 1;
    return 0;
}

/* Partial selection of the `eff_probe` nearest centroids in ascending (d, idx)
 * order — avoids full qsort overhead when eff_probe << n_list. */
static inline void vs_exclip_select_top_centroids(
    vs_exclip_pair_fu32_t *cd, uint32_t n_list, uint32_t eff_probe
) {
    if (eff_probe <= 16u && n_list <= 256u) {
        for (uint32_t i = 0u; i < eff_probe; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < n_list; ++j) {
                if (cd[j].d < cd[best].d || (cd[j].d == cd[best].d && cd[j].idx < cd[best].idx)) {
                    best = j;
                }
            }
            if (best != i) {
                vs_exclip_pair_fu32_t tmp = cd[i];
                cd[i] = cd[best];
                cd[best] = tmp;
            }
        }
    } else {
        qsort(cd, (size_t)n_list, sizeof(vs_exclip_pair_fu32_t), vs_exclip_cmp_pairfu32);
    }
}

static inline vs_exclip_status_t vs_exclip_search_topk(
    const vs_exclip_index_t *idx,
    const float *q,
    uint32_t n_probe,
    uint32_t k,
    vs_exclip_topk_item_t *out_results,
    uint32_t *out_count,
    vs_exclip_search_stats_t *stats,
    int force_scalar
) {
    if (VS_EXCLIP_UNLIKELY(idx == NULL || q == NULL || out_results == NULL || out_count == NULL)) {
        return VS_EXCLIP_ERR_NULL;
    }
    if (VS_EXCLIP_UNLIKELY(idx->n_list == 0u || idx->dim == 0u ||
                           idx->centroids == NULL || idx->clusters == NULL)) {
        return VS_EXCLIP_ERR_INVALID_ARG;
    }
    if (VS_EXCLIP_UNLIKELY(k == 0u || n_probe == 0u)) {
        *out_count = 0u;
        return VS_EXCLIP_OK;
    }
    if (VS_EXCLIP_UNLIKELY(!vs_exclip_vec_is_finite(q, idx->dim))) {
        return VS_EXCLIP_ERR_NONFINITE;
    }
    uint32_t eff_probe = (n_probe > idx->n_list) ? idx->n_list : n_probe;

    /* Zero-malloc stack scratch buffers for common sizes (eliminates 3 calloc+free/query). */
    vs_exclip_pair_fu32_t stack_cd[256];
    float stack_rq[1024];
    float stack_qpar[64];

    vs_exclip_pair_fu32_t *cd = (idx->n_list <= 256u)
        ? stack_cd
        : (vs_exclip_pair_fu32_t *)vs_exclip_checked_calloc((size_t)idx->n_list, sizeof(vs_exclip_pair_fu32_t));
    float *scratch_rq = (idx->dim <= 1024u)
        ? stack_rq
        : (float *)vs_exclip_checked_calloc((size_t)idx->dim, sizeof(float));
    float *scratch_qpar = (idx->sub_m <= 64u)
        ? stack_qpar
        : (float *)vs_exclip_checked_calloc((size_t)idx->sub_m, sizeof(float));
    if (VS_EXCLIP_UNLIKELY(cd == NULL || scratch_rq == NULL || scratch_qpar == NULL)) {
        if (cd != stack_cd) free(cd);
        if (scratch_rq != stack_rq) free(scratch_rq);
        if (scratch_qpar != stack_qpar) free(scratch_qpar);
        return VS_EXCLIP_ERR_OOM;
    }

    for (uint32_t c = 0u; c < idx->n_list; ++c) {
        cd[c].d = force_scalar
            ? vs_exclip_l2sq_scalar(q, idx->centroids + (size_t)c * idx->dim, idx->dim)
            : vs_exclip_l2sq(q, idx->centroids + (size_t)c * idx->dim, idx->dim);
        cd[c].idx = c;
    }
    vs_exclip_select_top_centroids(cd, idx->n_list, eff_probe);

    uint32_t hsz = 0u;
    for (uint32_t pi = 0u; pi < eff_probe; ++pi) {
        uint32_t cid = cd[pi].idx;
        vs_exclip_scan_cluster(
            &idx->clusters[cid], q, idx->centroids + (size_t)cid * idx->dim,
            idx->dim, idx->sub_m, cd[pi].d, k, out_results, &hsz,
            stats, force_scalar, scratch_rq, scratch_qpar);
    }

    qsort(out_results, (size_t)hsz, sizeof(vs_exclip_topk_item_t), vs_exclip_cmp_topk_asc);
    *out_count = hsz;
    if (cd != stack_cd) free(cd);
    if (scratch_rq != stack_rq) free(scratch_rq);
    if (scratch_qpar != stack_qpar) free(scratch_qpar);
    return VS_EXCLIP_OK;
}

static inline vs_exclip_status_t vs_exclip_search_flat(
    const vs_exclip_index_t *idx,
    const float *q,
    uint32_t n_probe,
    uint32_t k,
    vs_exclip_topk_item_t *out_results,
    uint32_t *out_count,
    uint64_t *out_evals,
    int force_scalar
) {
    if (VS_EXCLIP_UNLIKELY(idx == NULL || q == NULL || out_results == NULL || out_count == NULL)) {
        return VS_EXCLIP_ERR_NULL;
    }
    if (VS_EXCLIP_UNLIKELY(idx->n_list == 0u || idx->dim == 0u ||
                           idx->centroids == NULL || idx->clusters == NULL)) {
        return VS_EXCLIP_ERR_INVALID_ARG;
    }
    if (VS_EXCLIP_UNLIKELY(k == 0u || n_probe == 0u)) {
        *out_count = 0u;
        return VS_EXCLIP_OK;
    }
    if (VS_EXCLIP_UNLIKELY(!vs_exclip_vec_is_finite(q, idx->dim))) {
        return VS_EXCLIP_ERR_NONFINITE;
    }
    uint32_t eff_probe = (n_probe > idx->n_list) ? idx->n_list : n_probe;

    vs_exclip_pair_fu32_t stack_cd[256];
    vs_exclip_pair_fu32_t *cd = (idx->n_list <= 256u)
        ? stack_cd
        : (vs_exclip_pair_fu32_t *)vs_exclip_checked_calloc((size_t)idx->n_list, sizeof(vs_exclip_pair_fu32_t));
    if (VS_EXCLIP_UNLIKELY(cd == NULL)) return VS_EXCLIP_ERR_OOM;

    for (uint32_t c = 0u; c < idx->n_list; ++c) {
        cd[c].d = force_scalar
            ? vs_exclip_l2sq_scalar(q, idx->centroids + (size_t)c * idx->dim, idx->dim)
            : vs_exclip_l2sq(q, idx->centroids + (size_t)c * idx->dim, idx->dim);
        cd[c].idx = c;
    }
    vs_exclip_select_top_centroids(cd, idx->n_list, eff_probe);

    uint32_t hsz = 0u;
    uint64_t evals = 0u;
    for (uint32_t pi = 0u; pi < eff_probe; ++pi) {
        const vs_exclip_cluster_t *cl = &idx->clusters[cd[pi].idx];
        evals += (uint64_t)cl->count;
        for (uint32_t i = 0u; i < cl->count; ++i) {
            float d2 = force_scalar
                ? vs_exclip_l2sq_scalar(q, cl->vecs + (size_t)i * idx->dim, idx->dim)
                : vs_exclip_l2sq(q, cl->vecs + (size_t)i * idx->dim, idx->dim);
            if (hsz < k || vs_exclip_topk_better(d2, cl->ids[i], out_results[0].dist, out_results[0].id)) {
                vs_exclip_topk_insert(out_results, &hsz, k, d2, cl->ids[i]);
            }
        }
    }
    if (out_evals != NULL) *out_evals += evals;
    qsort(out_results, (size_t)hsz, sizeof(vs_exclip_topk_item_t), vs_exclip_cmp_topk_asc);
    *out_count = hsz;
    if (cd != stack_cd) free(cd);
    return VS_EXCLIP_OK;
}

/* Auto-dispatching exact IVF-Flat top-k search: routes low-rank/in-envelope
 * indices through ExCLIP exact pruning and isotropic high-D indices directly
 * to brute-force AVX2 L2 (100% exact top-k in both branches). */
static inline vs_exclip_status_t vs_exclip_search_auto(
    const vs_exclip_index_t *idx,
    const float *q,
    uint32_t n_probe,
    uint32_t k,
    vs_exclip_topk_item_t *out_results,
    uint32_t *out_count,
    vs_exclip_search_stats_t *stats,
    int force_scalar
) {
    if (vs_exclip_should_use_index(idx)) {
        return vs_exclip_search_topk(idx, q, n_probe, k, out_results, out_count, stats, force_scalar);
    }
    uint64_t evals = 0u;
    vs_exclip_status_t st = vs_exclip_search_flat(
        idx, q, n_probe, k, out_results, out_count, &evals, force_scalar);
    if (st == VS_EXCLIP_OK && stats != NULL) {
        stats->full_evals += evals;
    }
    return st;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_EXCLIP_AVX2_H */
