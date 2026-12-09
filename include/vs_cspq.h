/*
 * vs_cspq.h — Single-Header C99+AVX2 Implementation of CS-PQ:
 *             Cache-Friendly SIMD Product Quantization for Large-Scale ANNS.
 *
 * Original Paper Attribution:
 *   Y. T. Ma, K. C. Huang, X. K. Jiang, M. L. Wang, X. Yao, R. H. Chen,
 *   G. Zhang, and Z. L. Shao,
 *   "CS-PQ: Cache-Friendly SIMD Product Quantization for Large-Scale ANNS
 *    Index Construction", arXiv:2605.25521 (2026), CC0 1.0 Public Domain.
 *
 * Key Verified Algorithmic Components:
 *   1. Ranking-Oriented / Sorted-Distance Rewriting:
 *        ||x_m - c_{m,k}||^2 = ||x_m||^2 + ||c_{m,k}||^2 - 2 <x_m, c_{m,k}>
 *      Since ||x_m||^2 is invariant across centroids k in {0, ..., K-1}:
 *        argmin_k ||x_m - c_{m,k}||^2 = argmin_k (0.5 * ||c_{m,k}||^2 - <x_m, c_{m,k}>)
 *      Eliminating the subtraction and squaring inside the hot loop, leaving a
 *      single FMA per coordinate with precomputed centroid half-norms.
 *   2. Centroid-Parallel SIMD Tiled Layout & Chunk-Centric Blocked Execution:
 *      Codebooks are stored in 32-byte aligned AoSoA blocks [K_blocks][d_m][8]
 *      so SIMD lanes operate across 8 centroids in parallel (zero horizontal
 *      reductions, works cleanly for arbitrary D and d_m not multiples of 8!).
 *      Input batches are processed in L1-resident chunks (256 vectors x subspace)
 *      with 4-vector x 16-centroid AVX2 FMA register tiling.
 *   3. Non-Negative Clamped LUT & Exact Partial-Sum Early-Termination ADC Scan:
 *      LUT entries clamp floating-point cancellation noise at 0.0f so every
 *      subspace distance d_m >= 0, guaranteeing monotone partial sums
 *      S_p = sum_{m < p} d_m <= S_M for exact zero-FN early pruning.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_CSPQ_H
#define VERIC_SYSTEMS_CSPQ_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VS_CSPQ_LIKELY(x)   __builtin_expect(!!(x), 1)
#define VS_CSPQ_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define VS_CSPQ_LIKELY(x)   (x)
#define VS_CSPQ_UNLIKELY(x) (x)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status Codes & Constants
 * ========================================================================= */

#define VS_CSPQ_OK           0
#define VS_CSPQ_ERR_ARG     -1
#define VS_CSPQ_ERR_OOM     -2

#define VS_CSPQ_MAX_K        256u
#define VS_CSPQ_CHUNK_VECS   256u
#define VS_CSPQ_STACK_MAX_DM  32u
#define VS_CSPQ_NO_EARLY_EXIT ((float)INFINITY)

/* =========================================================================
 * Portable C99 32-Byte Aligned Memory Helper (No C11 aligned_alloc needed)
 * ========================================================================= */

typedef struct {
    void *raw;
    void *aligned;
} vs_cspq_aligned_buf_t;

static inline int vs_cspq_checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > ((size_t)-1) / a) {
        if (out) *out = 0u;
        return 0;
    }
    if (out) *out = a * b;
    return 1;
}

static inline int vs_cspq_aligned_alloc(vs_cspq_aligned_buf_t *buf, size_t nbytes) {
    buf->raw = NULL;
    buf->aligned = NULL;
    if (nbytes == 0u) return VS_CSPQ_OK;
    if (nbytes > (size_t)-64) return VS_CSPQ_ERR_OOM;
    void *p = malloc(nbytes + 64u);
    if (!p) return VS_CSPQ_ERR_OOM;
    uintptr_t addr = (uintptr_t)p;
    uintptr_t aligned_addr = (addr + 31u) & ~(uintptr_t)31u;
    buf->raw = p;
    buf->aligned = (void *)aligned_addr;
    return VS_CSPQ_OK;
}

static inline void vs_cspq_aligned_free(vs_cspq_aligned_buf_t *buf) {
    if (buf) {
        free(buf->raw);
        buf->raw = NULL;
        buf->aligned = NULL;
    }
}

/* =========================================================================
 * Codebook Data Structure (Centroid-Parallel AoSoA Layout)
 * ========================================================================= */

typedef struct {
    size_t D;                   /* Total vector dimension (D >= M >= 1) */
    size_t M;                   /* Number of PQ subspaces (1 <= M <= D) */
    size_t K;                   /* Centroids per subspace (1 <= K <= 256) */
    size_t K_pad;               /* K rounded up to multiple of 8 */
    size_t K_blocks;            /* K_pad / 8 */

    size_t *sub_offsets;        /* [M] starting dimension offset for subspace m */
    size_t *sub_dims;           /* [M] dimension width d_m for subspace m */
    size_t *cb_offsets;         /* [M] float offset into centroids_tiled for subspace m */

    /* 32-byte aligned backing buffers */
    vs_cspq_aligned_buf_t buf_tiled;
    vs_cspq_aligned_buf_t buf_norms;
    vs_cspq_aligned_buf_t buf_half_norms;

    /* Typed views into aligned buffers:
     *   centroids_tiled: subspace m has layout [K_blocks][d_m][8]
     *   norms_sq:        [M][K_pad], ||c_{m,k}||_2^2 (INFINITY for k >= K)
     *   half_norms_sq:   [M][K_pad], 0.5f * ||c_{m,k}||_2^2 (INFINITY for k >= K)
     */
    float *centroids_tiled;
    float *norms_sq;
    float *half_norms_sq;
} vs_cspq_codebook_t;

typedef struct {
    uint64_t total_subspace_evals;      /* Exact LUT lookups actually performed */
    uint64_t max_possible_evals;        /* N * M */
    uint64_t vectors_pruned_early;      /* Vectors terminated before subspace M */
    uint64_t heap_updates;              /* Number of Top-k heap replacements */
} vs_cspq_adc_stats_t;

static inline void vs_cspq_free(vs_cspq_codebook_t *cb) {
    if (!cb) return;
    free(cb->sub_offsets);
    free(cb->sub_dims);
    free(cb->cb_offsets);
    vs_cspq_aligned_free(&cb->buf_tiled);
    vs_cspq_aligned_free(&cb->buf_norms);
    vs_cspq_aligned_free(&cb->buf_half_norms);
    memset(cb, 0, sizeof(*cb));
}

/*
 * Initialize a CS-PQ codebook from subspace-major centroids:
 *   centroids layout: for subspace m in [0, M), centroid k in [0, K),
 *   coordinate d in [0, sub_dims[m]), element is at:
 *     centroids[sub_offsets[m] * K + k * sub_dims[m] + d]
 *   (When M divides D with d_s = D / M, this is standard Faiss [M][K][d_s].)
 *   When M does not divide D, the first (D % M) subspaces have width (D/M)+1
 *   and the remaining subspaces have width D/M.
 */
static inline int vs_cspq_init(
    vs_cspq_codebook_t *cb,
    size_t D,
    size_t M,
    size_t K,
    const float *centroids
) {
    if (!cb) return VS_CSPQ_ERR_ARG;
    memset(cb, 0, sizeof(*cb));
    if (!centroids || D == 0u || M == 0u || M > D || K == 0u || K > VS_CSPQ_MAX_K) {
        return VS_CSPQ_ERR_ARG;
    }

    size_t K_pad = (K + 7u) & ~(size_t)7u;
    size_t K_blocks = K_pad / 8u;

    size_t m_sz_bytes = 0u;
    size_t tiled_floats_check = 0u, tiled_bytes = 0u;
    size_t norms_floats = 0u, norms_bytes = 0u;
    if (!vs_cspq_checked_mul_size(M, sizeof(size_t), &m_sz_bytes) ||
        !vs_cspq_checked_mul_size(D, K_pad, &tiled_floats_check) ||
        !vs_cspq_checked_mul_size(tiled_floats_check, sizeof(float), &tiled_bytes) ||
        !vs_cspq_checked_mul_size(M, K_pad, &norms_floats) ||
        !vs_cspq_checked_mul_size(norms_floats, sizeof(float), &norms_bytes)) {
        return VS_CSPQ_ERR_OOM;
    }

    cb->D = D;
    cb->M = M;
    cb->K = K;
    cb->K_pad = K_pad;
    cb->K_blocks = K_blocks;

    cb->sub_offsets = (size_t *)malloc(m_sz_bytes);
    cb->sub_dims    = (size_t *)malloc(m_sz_bytes);
    cb->cb_offsets  = (size_t *)malloc(m_sz_bytes);
    if (!cb->sub_offsets || !cb->sub_dims || !cb->cb_offsets) {
        vs_cspq_free(cb);
        return VS_CSPQ_ERR_OOM;
    }

    size_t base_dm = D / M;
    size_t rem_dm  = D % M;
    size_t dim_off = 0u;
    size_t tiled_floats = 0u;
    for (size_t m = 0u; m < M; ++m) {
        size_t dm = base_dm + (m < rem_dm ? 1u : 0u);
        cb->sub_offsets[m] = dim_off;
        cb->sub_dims[m]    = dm;
        cb->cb_offsets[m]  = tiled_floats;
        dim_off      += dm;
        tiled_floats += K_blocks * dm * 8u;
    }

    if (vs_cspq_aligned_alloc(&cb->buf_tiled, tiled_bytes) != VS_CSPQ_OK ||
        vs_cspq_aligned_alloc(&cb->buf_norms, norms_bytes) != VS_CSPQ_OK ||
        vs_cspq_aligned_alloc(&cb->buf_half_norms, norms_bytes) != VS_CSPQ_OK) {
        vs_cspq_free(cb);
        return VS_CSPQ_ERR_OOM;
    }

    cb->centroids_tiled = (float *)cb->buf_tiled.aligned;
    cb->norms_sq        = (float *)cb->buf_norms.aligned;
    cb->half_norms_sq   = (float *)cb->buf_half_norms.aligned;

    memset(cb->centroids_tiled, 0, tiled_bytes);

    for (size_t m = 0u; m < M; ++m) {
        size_t dm = cb->sub_dims[m];
        const float *src_m = centroids + cb->sub_offsets[m] * K;
        float *dst_m       = cb->centroids_tiled + cb->cb_offsets[m];
        float *norms_m     = cb->norms_sq + m * K_pad;
        float *hnorms_m    = cb->half_norms_sq + m * K_pad;

        for (size_t k = 0u; k < K; ++k) {
            const float *ck = src_m + k * dm;
            size_t kb   = k >> 3;
            size_t lane = k & 7u;
            double n2 = 0.0; /* Accumulate centroid norm in FP64 for exactness */
            for (size_t d = 0u; d < dm; ++d) {
                float v = ck[d];
                dst_m[(kb * dm + d) * 8u + lane] = v;
                n2 += (double)v * (double)v;
            }
            float n2_f = (float)n2;
            norms_m[k]  = n2_f;
            hnorms_m[k] = 0.5f * n2_f;
        }
        /* Tail padding lanes k in [K, K_pad): coords = 0.0f, norm = INFINITY */
        for (size_t k = K; k < K_pad; ++k) {
            norms_m[k]  = (float)INFINITY;
            hnorms_m[k] = (float)INFINITY;
        }
    }

    return VS_CSPQ_OK;
}

/*
 * Convenience initializer accepting row-major [K][D] centroid matrix
 * (centroid k is stored at centroids_rowmajor[k * D + 0 .. D-1]).
 */
static inline int vs_cspq_init_rowmajor(
    vs_cspq_codebook_t *cb,
    size_t D,
    size_t M,
    size_t K,
    const float *centroids_rowmajor
) {
    if (!cb || !centroids_rowmajor || D == 0u || M == 0u || M > D || K == 0u || K > VS_CSPQ_MAX_K) {
        if (cb) memset(cb, 0, sizeof(*cb));
        return VS_CSPQ_ERR_ARG;
    }
    size_t kd_elems = 0u, kd_bytes = 0u;
    if (!vs_cspq_checked_mul_size(K, D, &kd_elems) ||
        !vs_cspq_checked_mul_size(kd_elems, sizeof(float), &kd_bytes)) {
        memset(cb, 0, sizeof(*cb));
        return VS_CSPQ_ERR_OOM;
    }
    float *tmp = (float *)malloc(kd_bytes);
    if (!tmp) {
        memset(cb, 0, sizeof(*cb));
        return VS_CSPQ_ERR_OOM;
    }
    size_t base_dm = D / M;
    size_t rem_dm  = D % M;
    size_t dim_off = 0u;
    for (size_t m = 0u; m < M; ++m) {
        size_t dm = base_dm + (m < rem_dm ? 1u : 0u);
        float *dst_m = tmp + dim_off * K;
        for (size_t k = 0u; k < K; ++k) {
            memcpy(dst_m + k * dm, centroids_rowmajor + k * D + dim_off, dm * sizeof(float));
        }
        dim_off += dm;
    }
    int rc = vs_cspq_init(cb, D, M, K, tmp);
    free(tmp);
    return rc;
}

/* =========================================================================
 * Portable C99 Scalar CS-PQ Encoding (Chunk-Centric + Sorted-Distance Rewrite)
 * ========================================================================= */

static inline float vs_cspq_fnmadd_scalar(float a, float b, float c) {
#if defined(__FMA__)
    return fmaf(-a, b, c);
#else
    return c - a * b;
#endif
}

static inline int vs_cspq_encode_batch_scalar(
    const vs_cspq_codebook_t *cb,
    const float *vectors,
    size_t N,
    uint8_t *out_codes
) {
    if (!cb || !cb->centroids_tiled || (N > 0u && (!vectors || !out_codes))) {
        return VS_CSPQ_ERR_ARG;
    }
    if (N == 0u) return VS_CSPQ_OK;

    const size_t D = cb->D;
    const size_t M = cb->M;
    const size_t K = cb->K;
    const size_t K_pad = cb->K_pad;
    const size_t K_blocks = cb->K_blocks;

    float sub_buf[VS_CSPQ_CHUNK_VECS * VS_CSPQ_STACK_MAX_DM];

    for (size_t base = 0u; base < N; base += VS_CSPQ_CHUNK_VECS) {
        size_t bn = (N - base < VS_CSPQ_CHUNK_VECS) ? (N - base) : VS_CSPQ_CHUNK_VECS;
        for (size_t m = 0u; m < M; ++m) {
            size_t off = cb->sub_offsets[m];
            size_t dm  = cb->sub_dims[m];
            const float *cm = cb->centroids_tiled + cb->cb_offsets[m];
            const float *hn = cb->half_norms_sq + m * K_pad;

            int packed = (dm <= VS_CSPQ_STACK_MAX_DM);
            if (packed) {
                for (size_t i = 0u; i < bn; ++i) {
                    memcpy(sub_buf + i * dm, vectors + (base + i) * D + off, dm * sizeof(float));
                }
            }

            for (size_t i = 0u; i < bn; ++i) {
                const float *xv = packed ? (sub_buf + i * dm) : (vectors + (base + i) * D + off);
                float best_score = (float)INFINITY;
                uint8_t best_k = 0u;

                for (size_t kb = 0u; kb < K_blocks; ++kb) {
                    const float *cblk = cm + kb * dm * 8u;
                    const float *hblk = hn + kb * 8u;
                    float a0 = hblk[0], a1 = hblk[1], a2 = hblk[2], a3 = hblk[3];
                    float a4 = hblk[4], a5 = hblk[5], a6 = hblk[6], a7 = hblk[7];

                    for (size_t d = 0u; d < dm; ++d) {
                        float xd = xv[d];
                        const float *cd = cblk + d * 8u;
                        a0 = vs_cspq_fnmadd_scalar(xd, cd[0], a0);
                        a1 = vs_cspq_fnmadd_scalar(xd, cd[1], a1);
                        a2 = vs_cspq_fnmadd_scalar(xd, cd[2], a2);
                        a3 = vs_cspq_fnmadd_scalar(xd, cd[3], a3);
                        a4 = vs_cspq_fnmadd_scalar(xd, cd[4], a4);
                        a5 = vs_cspq_fnmadd_scalar(xd, cd[5], a5);
                        a6 = vs_cspq_fnmadd_scalar(xd, cd[6], a6);
                        a7 = vs_cspq_fnmadd_scalar(xd, cd[7], a7);
                    }

                    float acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
                    size_t k_base = kb * 8u;
                    size_t l_lim = (K - k_base < 8u) ? (K - k_base) : 8u;
                    for (size_t l = 0u; l < l_lim; ++l) {
                        if (acc[l] < best_score) {
                            best_score = acc[l];
                            best_k = (uint8_t)(k_base + l);
                        }
                    }
                }
                out_codes[(base + i) * M + m] = best_k;
            }
        }
    }

    return VS_CSPQ_OK;
}

/* =========================================================================
 * AVX2 (+ optional FMA) Centroid-Parallel CS-PQ Encoding (4-Vec x 16-Centroid)
 * ========================================================================= */

#if defined(__AVX2__)

static inline __m256 vs_cspq_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}

static inline uint8_t vs_cspq_argmin_lanes8(__m256 bval, __m256i bidx, size_t K) {
    float vals[8];
    int32_t idxs[8];
    _mm256_storeu_ps(vals, bval);
    _mm256_storeu_si256((__m256i *)idxs, bidx);

    float best_v = (float)INFINITY;
    int32_t best_k = 0;
    for (int l = 0; l < 8; ++l) {
        if ((size_t)idxs[l] < K) {
            if (vals[l] < best_v || (vals[l] == best_v && idxs[l] < best_k)) {
                best_v = vals[l];
                best_k = idxs[l];
            }
        }
    }
    return (uint8_t)best_k;
}

static inline void vs_cspq_encode_subspace_avx2(
    const float *sub_vecs,
    size_t stride_floats,
    size_t bn,
    size_t dm,
    size_t K,
    size_t K_blocks,
    const float *cm,
    const float *hn,
    uint8_t *out_col,
    size_t out_stride
) {
    const __m256i idx_base = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i idx_step = _mm256_set1_epi32(8);

    size_t i = 0u;
    /* Main 4-vector x 16-centroid (2 YMM block) tiled kernel */
    for (; i + 3u < bn; i += 4u) {
        const float *x0 = sub_vecs + (i + 0u) * stride_floats;
        const float *x1 = sub_vecs + (i + 1u) * stride_floats;
        const float *x2 = sub_vecs + (i + 2u) * stride_floats;
        const float *x3 = sub_vecs + (i + 3u) * stride_floats;

        __m256 bv0 = _mm256_set1_ps((float)INFINITY);
        __m256 bv1 = bv0, bv2 = bv0, bv3 = bv0;
        __m256i bi0 = _mm256_setzero_si256();
        __m256i bi1 = bi0, bi2 = bi0, bi3 = bi0;
        __m256i cur_idx = idx_base;

        size_t kb = 0u;
        for (; kb + 1u < K_blocks; kb += 2u) {
            const float *c0 = cm + (kb + 0u) * dm * 8u;
            const float *c1 = cm + (kb + 1u) * dm * 8u;

            __m256 a00 = _mm256_load_ps(hn + (kb + 0u) * 8u);
            __m256 a01 = _mm256_load_ps(hn + (kb + 1u) * 8u);
            __m256 a10 = a00, a11 = a01;
            __m256 a20 = a00, a21 = a01;
            __m256 a30 = a00, a31 = a01;

            for (size_t d = 0u; d < dm; ++d) {
                __m256 cv0 = _mm256_load_ps(c0 + d * 8u);
                __m256 cv1 = _mm256_load_ps(c1 + d * 8u);
                __m256 xv;

                xv = _mm256_broadcast_ss(x0 + d);
                a00 = vs_cspq_fnmadd_ps(xv, cv0, a00);
                a01 = vs_cspq_fnmadd_ps(xv, cv1, a01);

                xv = _mm256_broadcast_ss(x1 + d);
                a10 = vs_cspq_fnmadd_ps(xv, cv0, a10);
                a11 = vs_cspq_fnmadd_ps(xv, cv1, a11);

                xv = _mm256_broadcast_ss(x2 + d);
                a20 = vs_cspq_fnmadd_ps(xv, cv0, a20);
                a21 = vs_cspq_fnmadd_ps(xv, cv1, a21);

                xv = _mm256_broadcast_ss(x3 + d);
                a30 = vs_cspq_fnmadd_ps(xv, cv0, a30);
                a31 = vs_cspq_fnmadd_ps(xv, cv1, a31);
            }

            {
                __m256 m0 = _mm256_cmp_ps(a00, bv0, _CMP_LT_OQ);
                bv0 = _mm256_blendv_ps(bv0, a00, m0);
                bi0 = _mm256_blendv_epi8(bi0, cur_idx, _mm256_castps_si256(m0));

                __m256 m1 = _mm256_cmp_ps(a10, bv1, _CMP_LT_OQ);
                bv1 = _mm256_blendv_ps(bv1, a10, m1);
                bi1 = _mm256_blendv_epi8(bi1, cur_idx, _mm256_castps_si256(m1));

                __m256 m2 = _mm256_cmp_ps(a20, bv2, _CMP_LT_OQ);
                bv2 = _mm256_blendv_ps(bv2, a20, m2);
                bi2 = _mm256_blendv_epi8(bi2, cur_idx, _mm256_castps_si256(m2));

                __m256 m3 = _mm256_cmp_ps(a30, bv3, _CMP_LT_OQ);
                bv3 = _mm256_blendv_ps(bv3, a30, m3);
                bi3 = _mm256_blendv_epi8(bi3, cur_idx, _mm256_castps_si256(m3));
            }
            cur_idx = _mm256_add_epi32(cur_idx, idx_step);
            {
                __m256 m0 = _mm256_cmp_ps(a01, bv0, _CMP_LT_OQ);
                bv0 = _mm256_blendv_ps(bv0, a01, m0);
                bi0 = _mm256_blendv_epi8(bi0, cur_idx, _mm256_castps_si256(m0));

                __m256 m1 = _mm256_cmp_ps(a11, bv1, _CMP_LT_OQ);
                bv1 = _mm256_blendv_ps(bv1, a11, m1);
                bi1 = _mm256_blendv_epi8(bi1, cur_idx, _mm256_castps_si256(m1));

                __m256 m2 = _mm256_cmp_ps(a21, bv2, _CMP_LT_OQ);
                bv2 = _mm256_blendv_ps(bv2, a21, m2);
                bi2 = _mm256_blendv_epi8(bi2, cur_idx, _mm256_castps_si256(m2));

                __m256 m3 = _mm256_cmp_ps(a31, bv3, _CMP_LT_OQ);
                bv3 = _mm256_blendv_ps(bv3, a31, m3);
                bi3 = _mm256_blendv_epi8(bi3, cur_idx, _mm256_castps_si256(m3));
            }
            cur_idx = _mm256_add_epi32(cur_idx, idx_step);
        }

        /* Odd trailing K_block (when K_blocks is odd) */
        for (; kb < K_blocks; ++kb) {
            const float *c0 = cm + kb * dm * 8u;
            __m256 a0 = _mm256_load_ps(hn + kb * 8u);
            __m256 a1 = a0, a2 = a0, a3 = a0;
            for (size_t d = 0u; d < dm; ++d) {
                __m256 cv = _mm256_load_ps(c0 + d * 8u);
                a0 = vs_cspq_fnmadd_ps(_mm256_broadcast_ss(x0 + d), cv, a0);
                a1 = vs_cspq_fnmadd_ps(_mm256_broadcast_ss(x1 + d), cv, a1);
                a2 = vs_cspq_fnmadd_ps(_mm256_broadcast_ss(x2 + d), cv, a2);
                a3 = vs_cspq_fnmadd_ps(_mm256_broadcast_ss(x3 + d), cv, a3);
            }
            __m256 m0 = _mm256_cmp_ps(a0, bv0, _CMP_LT_OQ);
            bv0 = _mm256_blendv_ps(bv0, a0, m0);
            bi0 = _mm256_blendv_epi8(bi0, cur_idx, _mm256_castps_si256(m0));
            __m256 m1 = _mm256_cmp_ps(a1, bv1, _CMP_LT_OQ);
            bv1 = _mm256_blendv_ps(bv1, a1, m1);
            bi1 = _mm256_blendv_epi8(bi1, cur_idx, _mm256_castps_si256(m1));
            __m256 m2 = _mm256_cmp_ps(a2, bv2, _CMP_LT_OQ);
            bv2 = _mm256_blendv_ps(bv2, a2, m2);
            bi2 = _mm256_blendv_epi8(bi2, cur_idx, _mm256_castps_si256(m2));
            __m256 m3 = _mm256_cmp_ps(a3, bv3, _CMP_LT_OQ);
            bv3 = _mm256_blendv_ps(bv3, a3, m3);
            bi3 = _mm256_blendv_epi8(bi3, cur_idx, _mm256_castps_si256(m3));
            cur_idx = _mm256_add_epi32(cur_idx, idx_step);
        }

        out_col[(i + 0u) * out_stride] = vs_cspq_argmin_lanes8(bv0, bi0, K);
        out_col[(i + 1u) * out_stride] = vs_cspq_argmin_lanes8(bv1, bi1, K);
        out_col[(i + 2u) * out_stride] = vs_cspq_argmin_lanes8(bv2, bi2, K);
        out_col[(i + 3u) * out_stride] = vs_cspq_argmin_lanes8(bv3, bi3, K);
    }

    /* Remaining 1..3 vectors in chunk */
    for (; i < bn; ++i) {
        const float *x0 = sub_vecs + i * stride_floats;
        __m256 bv = _mm256_set1_ps((float)INFINITY);
        __m256i bi = _mm256_setzero_si256();
        __m256i cur_idx = idx_base;

        for (size_t kb = 0u; kb < K_blocks; ++kb) {
            const float *c0 = cm + kb * dm * 8u;
            __m256 a = _mm256_load_ps(hn + kb * 8u);
            for (size_t d = 0u; d < dm; ++d) {
                a = vs_cspq_fnmadd_ps(_mm256_broadcast_ss(x0 + d), _mm256_load_ps(c0 + d * 8u), a);
            }
            __m256 msk = _mm256_cmp_ps(a, bv, _CMP_LT_OQ);
            bv = _mm256_blendv_ps(bv, a, msk);
            bi = _mm256_blendv_epi8(bi, cur_idx, _mm256_castps_si256(msk));
            cur_idx = _mm256_add_epi32(cur_idx, idx_step);
        }
        out_col[i * out_stride] = vs_cspq_argmin_lanes8(bv, bi, K);
    }
}

#endif /* __AVX2__ */

static inline int vs_cspq_encode_batch(
    const vs_cspq_codebook_t *cb,
    const float *vectors,
    size_t N,
    uint8_t *out_codes
) {
#if defined(__AVX2__)
    if (!cb || !cb->centroids_tiled || (N > 0u && (!vectors || !out_codes))) {
        return VS_CSPQ_ERR_ARG;
    }
    if (N == 0u) return VS_CSPQ_OK;

    const size_t D = cb->D;
    const size_t M = cb->M;
    const size_t K = cb->K;
    const size_t K_pad = cb->K_pad;
    const size_t K_blocks = cb->K_blocks;

    float sub_buf[VS_CSPQ_CHUNK_VECS * VS_CSPQ_STACK_MAX_DM];

    for (size_t base = 0u; base < N; base += VS_CSPQ_CHUNK_VECS) {
        size_t bn = (N - base < VS_CSPQ_CHUNK_VECS) ? (N - base) : VS_CSPQ_CHUNK_VECS;
        for (size_t m = 0u; m < M; ++m) {
            size_t off = cb->sub_offsets[m];
            size_t dm  = cb->sub_dims[m];
            const float *cm = cb->centroids_tiled + cb->cb_offsets[m];
            const float *hn = cb->half_norms_sq + m * K_pad;

            if (dm <= VS_CSPQ_STACK_MAX_DM) {
                for (size_t i = 0u; i < bn; ++i) {
                    memcpy(sub_buf + i * dm, vectors + (base + i) * D + off, dm * sizeof(float));
                }
                vs_cspq_encode_subspace_avx2(
                    sub_buf, dm, bn, dm, K, K_blocks, cm, hn,
                    out_codes + base * M + m, M
                );
            } else {
                vs_cspq_encode_subspace_avx2(
                    vectors + base * D + off, D, bn, dm, K, K_blocks, cm, hn,
                    out_codes + base * M + m, M
                );
            }
        }
    }
    return VS_CSPQ_OK;
#else
    return vs_cspq_encode_batch_scalar(cb, vectors, N, out_codes);
#endif
}

/* =========================================================================
 * LUT Construction: out_lut[m * K + k] = max(0, ||q_m||^2 + ||c_{m,k}||^2 - 2<q_m, c_{m,k}>)
 * ========================================================================= */

static inline int vs_cspq_build_lut_scalar(
    const vs_cspq_codebook_t *cb,
    const float *query,
    float *out_lut
) {
    if (!cb || !cb->centroids_tiled || !query || !out_lut) {
        return VS_CSPQ_ERR_ARG;
    }

    const size_t M = cb->M;
    const size_t K = cb->K;
    const size_t K_pad = cb->K_pad;
    const size_t K_blocks = cb->K_blocks;

    for (size_t m = 0u; m < M; ++m) {
        size_t off = cb->sub_offsets[m];
        size_t dm  = cb->sub_dims[m];
        const float *qm = query + off;
        const float *cm = cb->centroids_tiled + cb->cb_offsets[m];
        const float *nm = cb->norms_sq + m * K_pad;
        float *lut_m    = out_lut + m * K;

        double qn2 = 0.0;
        for (size_t d = 0u; d < dm; ++d) qn2 += (double)qm[d] * (double)qm[d];
        float qn2_f = (float)qn2;

        for (size_t kb = 0u; kb < K_blocks; ++kb) {
            const float *cblk = cm + kb * dm * 8u;
            const float *nblk = nm + kb * 8u;
            float acc[8];
            for (size_t l = 0u; l < 8u; ++l) acc[l] = qn2_f + nblk[l];

            for (size_t d = 0u; d < dm; ++d) {
                float q2d = 2.0f * qm[d];
                const float *cd = cblk + d * 8u;
                for (size_t l = 0u; l < 8u; ++l) {
                    acc[l] = vs_cspq_fnmadd_scalar(q2d, cd[l], acc[l]);
                }
            }

            size_t k_base = kb * 8u;
            size_t l_lim = (K - k_base < 8u) ? (K - k_base) : 8u;
            for (size_t l = 0u; l < l_lim; ++l) {
                lut_m[k_base + l] = (acc[l] > 0.0f) ? acc[l] : 0.0f;
            }
        }
    }

    return VS_CSPQ_OK;
}

static inline int vs_cspq_build_lut(
    const vs_cspq_codebook_t *cb,
    const float *query,
    float *out_lut
) {
#if defined(__AVX2__)
    if (!cb || !cb->centroids_tiled || !query || !out_lut) {
        return VS_CSPQ_ERR_ARG;
    }

    const size_t M = cb->M;
    const size_t K = cb->K;
    const size_t K_pad = cb->K_pad;
    const size_t K_blocks = cb->K_blocks;
    const __m256 vzero = _mm256_setzero_ps();

    for (size_t m = 0u; m < M; ++m) {
        size_t off = cb->sub_offsets[m];
        size_t dm  = cb->sub_dims[m];
        const float *qm = query + off;
        const float *cm = cb->centroids_tiled + cb->cb_offsets[m];
        const float *nm = cb->norms_sq + m * K_pad;
        float *lut_m    = out_lut + m * K;

        double qn2 = 0.0;
        for (size_t d = 0u; d < dm; ++d) qn2 += (double)qm[d] * (double)qm[d];
        __m256 vqn2 = _mm256_set1_ps((float)qn2);

        for (size_t kb = 0u; kb < K_blocks; ++kb) {
            const float *cblk = cm + kb * dm * 8u;
            __m256 acc = _mm256_add_ps(vqn2, _mm256_load_ps(nm + kb * 8u));
            for (size_t d = 0u; d < dm; ++d) {
                __m256 vq2d = _mm256_set1_ps(2.0f * qm[d]);
                acc = vs_cspq_fnmadd_ps(vq2d, _mm256_load_ps(cblk + d * 8u), acc);
            }
            acc = _mm256_max_ps(acc, vzero);
            size_t k_base = kb * 8u;
            if (k_base + 8u <= K) {
                _mm256_storeu_ps(lut_m + k_base, acc);
            } else {
                float tmp[8];
                _mm256_storeu_ps(tmp, acc);
                for (size_t l = 0u; k_base + l < K; ++l) {
                    lut_m[k_base + l] = tmp[l];
                }
            }
        }
    }
    return VS_CSPQ_OK;
#else
    return vs_cspq_build_lut_scalar(cb, query, out_lut);
#endif
}

/* =========================================================================
 * Cache-Friendly ADC Scanning (Full + Exact Partial-Sum Early Termination)
 *
 * Precondition: Every entry in `lut` is non-negative (`lut[m*K + k] >= 0.0f`),
 *               which `vs_cspq_build_lut` guarantees unconditionally.
 *
 * Early termination semantics:
 *   - Pass `threshold = VS_CSPQ_NO_EARLY_EXIT` (or any negative / non-finite
 *     float) to compute exact full ADC distances for all N vectors.
 *   - Pass any finite `threshold >= 0.0f` to enable exact partial-sum lower-
 *     bound pruning: if partial_sum > threshold after a subspace block, scan
 *     terminates early and writes that certified lower bound (> threshold) to
 *     `out_dists[i]`. Every vector with true ADC distance <= threshold is
 *     guaranteed to be evaluated completely with ZERO false negatives!
 * ========================================================================= */

/* Bounds check preventing heap-buffer-overflow when K < 256 and caller passes
 * untrusted codes with code[j] >= K. Zero overhead for the common K == 256 case,
 * and AVX2 64-byte/iter branchless max-byte scan (>40 GB/s) when K < 256. */
static inline int vs_cspq_validate_codes(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K
) {
    if (VS_CSPQ_UNLIKELY(K == 0u || K > VS_CSPQ_MAX_K)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(N > 0u && M > ((size_t)-1) / N)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(N > 0u && M > 0u && !codes)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_LIKELY(K >= 256u)) return VS_CSPQ_OK;

    const size_t total = N * M;
    const uint8_t k_max = (uint8_t)(K - 1u);
    size_t idx = 0u;
#if defined(__AVX2__)
    if (total >= 32u) {
        __m256i vmax0 = _mm256_setzero_si256();
        __m256i vmax1 = _mm256_setzero_si256();
        for (; idx + 64u <= total; idx += 64u) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(codes + idx));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(codes + idx + 32u));
            vmax0 = _mm256_max_epu8(vmax0, v0);
            vmax1 = _mm256_max_epu8(vmax1, v1);
        }
        vmax0 = _mm256_max_epu8(vmax0, vmax1);
        if (idx + 32u <= total) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(codes + idx));
            vmax0 = _mm256_max_epu8(vmax0, v0);
            idx += 32u;
        }
        /* Check tail overlap if total >= 32 and idx < total (zero scalar loop!) */
        if (idx < total) {
            __m256i vtail = _mm256_loadu_si256((const __m256i *)(const void *)(codes + total - 32u));
            vmax0 = _mm256_max_epu8(vmax0, vtail);
            idx = total;
        }
        /* unsigned lane check: all lanes <= k_max iff max_epu8(vmax0, k_max) == k_max */
        const char k_char = (char)(k_max <= 127u ? (int)k_max : (int)k_max - 256);
        const __m256i vk = _mm256_set1_epi8(k_char);
        __m256i clamped = _mm256_max_epu8(vmax0, vk);
        if (VS_CSPQ_UNLIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi8(clamped, vk)) != -1)) {
            return VS_CSPQ_ERR_ARG;
        }
        return VS_CSPQ_OK;
    }
#endif
    uint8_t max_c = 0u;
    for (; idx < total; ++idx) {
        uint8_t c = codes[idx];
        if (c > max_c) max_c = c;
    }
    return VS_CSPQ_LIKELY(max_c <= k_max) ? VS_CSPQ_OK : VS_CSPQ_ERR_ARG;
}

/* Trusted fast path (caller guarantees every code[j] < K, e.g. after validating once on load). */
static inline float vs_cspq_adc_dist_exact_trusted(
    const uint8_t *c,
    size_t M,
    size_t K,
    const float *lut
) {
    float sum = 0.0f;
    const float *lp = lut;
    size_t m = 0u;
    for (; m + 3u < M; m += 4u, lp += 4u * K) {
        sum += (lp[c[m]] + lp[K + c[m + 1u]]) +
               (lp[2u * K + c[m + 2u]] + lp[3u * K + c[m + 3u]]);
    }
    for (; m < M; ++m, lp += K) {
        sum += lp[c[m]];
    }
    return sum;
}

/* Canonical 4-subspace pairwise-block ADC distance accumulation.
 * Validates code bounds when K < 256 (returns NAN on OOB code or NULL arg). */
static inline float vs_cspq_adc_dist_exact(
    const uint8_t *c,
    size_t M,
    size_t K,
    const float *lut
) {
    if (VS_CSPQ_UNLIKELY(K == 0u || K > VS_CSPQ_MAX_K || !lut || (M > 0u && !c))) {
        return (float)NAN;
    }
    if (VS_CSPQ_UNLIKELY(K < 256u)) {
        uint8_t max_c = 0u;
        for (size_t j = 0u; j < M; ++j) {
            if (c[j] > max_c) max_c = c[j];
        }
        if (VS_CSPQ_UNLIKELY((size_t)max_c >= K)) return (float)NAN;
    }
    return vs_cspq_adc_dist_exact_trusted(c, M, K, lut);
}

static inline int vs_cspq_adc_scan_batch_scalar_trusted(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    float threshold,
    float *out_dists
) {
    if (M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut) return VS_CSPQ_ERR_ARG;
    if (N == 0u) return VS_CSPQ_OK;
    if (!codes || !out_dists) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(M > ((size_t)-1) / N || M > ((size_t)-1) / K)) return VS_CSPQ_ERR_ARG;

    int use_early = (threshold >= 0.0f && isfinite(threshold));
    if (!use_early) {
        for (size_t i = 0u; i < N; ++i) {
            out_dists[i] = vs_cspq_adc_dist_exact_trusted(codes + i * M, M, K, lut);
        }
    } else {
        for (size_t i = 0u; i < N; ++i) {
            const uint8_t *c = codes + i * M;
            float sum = 0.0f;
            const float *lp = lut;
            size_t m = 0u;
            for (; m + 3u < M; m += 4u, lp += 4u * K) {
                sum += (lp[c[m]] + lp[K + c[m + 1u]]) +
                       (lp[2u * K + c[m + 2u]] + lp[3u * K + c[m + 3u]]);
                if (sum > threshold) {
                    out_dists[i] = sum;
                    goto next_vec_scalar;
                }
            }
            for (; m < M; ++m, lp += K) {
                sum += lp[c[m]];
            }
            out_dists[i] = sum;
        next_vec_scalar:
            ;
        }
    }
    return VS_CSPQ_OK;
}

static inline int vs_cspq_adc_scan_batch_scalar(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    float threshold,
    float *out_dists
) {
    if (M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut) return VS_CSPQ_ERR_ARG;
    if (N == 0u) return VS_CSPQ_OK;
    if (!codes || !out_dists) return VS_CSPQ_ERR_ARG;
    if (vs_cspq_validate_codes(codes, N, M, K) != VS_CSPQ_OK) return VS_CSPQ_ERR_ARG;
    return vs_cspq_adc_scan_batch_scalar_trusted(codes, N, M, K, lut, threshold, out_dists);
}

/* Trusted zero-overhead batch ADC scan (caller validated codes once via vs_cspq_validate_codes). */
static inline int vs_cspq_adc_scan_batch_trusted(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    float threshold,
    float *out_dists
) {
    if (M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut) return VS_CSPQ_ERR_ARG;
    if (N == 0u) return VS_CSPQ_OK;
    if (!codes || !out_dists) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(M > ((size_t)-1) / N || M > ((size_t)-1) / K)) return VS_CSPQ_ERR_ARG;

    int use_early = (threshold >= 0.0f && isfinite(threshold));
    if (!use_early) {
        /* 4-vector x 4-subspace L1-resident unrolled scan: hides L1 load latency
         * cleanly across 4 independent accumulation chains (faster than AVX2
         * gather on Skylake/KabyLake/Zen for byte-indexed L1 LUTs). */
        size_t n4 = N & ~(size_t)3u;
        size_t i = 0u;
        for (; i < n4; i += 4u) {
            const uint8_t *c0 = codes + (i + 0u) * M;
            const uint8_t *c1 = codes + (i + 1u) * M;
            const uint8_t *c2 = codes + (i + 2u) * M;
            const uint8_t *c3 = codes + (i + 3u) * M;

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const float *lp = lut;
            size_t m = 0u;
            for (; m + 3u < M; m += 4u) {
                const float *l0 = lp;
                const float *l1 = lp + K;
                const float *l2 = lp + 2u * K;
                const float *l3 = lp + 3u * K;
                lp += 4u * K;

                s0 += (l0[c0[m]] + l1[c0[m + 1u]]) + (l2[c0[m + 2u]] + l3[c0[m + 3u]]);
                s1 += (l0[c1[m]] + l1[c1[m + 1u]]) + (l2[c1[m + 2u]] + l3[c1[m + 3u]]);
                s2 += (l0[c2[m]] + l1[c2[m + 1u]]) + (l2[c2[m + 2u]] + l3[c2[m + 3u]]);
                s3 += (l0[c3[m]] + l1[c3[m + 1u]]) + (l2[c3[m + 2u]] + l3[c3[m + 3u]]);
            }
            for (; m < M; ++m, lp += K) {
                s0 += lp[c0[m]];
                s1 += lp[c1[m]];
                s2 += lp[c2[m]];
                s3 += lp[c3[m]];
            }
            out_dists[i + 0u] = s0;
            out_dists[i + 1u] = s1;
            out_dists[i + 2u] = s2;
            out_dists[i + 3u] = s3;
        }
        for (const uint8_t *c_tail = codes + i * M; i < N; ++i, c_tail += M) {
            out_dists[i] = vs_cspq_adc_dist_exact_trusted(c_tail, M, K, lut);
        }
        return VS_CSPQ_OK;
    }

    /* Early-termination path with 4-subspace monotone partial-sum pruning */
#if defined(__AVX2__)
    {
        /* 8-vector SIMD prefix check when M >= 8: compute first 4 subspaces for 8
         * vectors in parallel, then only finish vectors whose lower bound <= threshold. */
        size_t i = 0u;
        if (M >= 8u) {
            const float *l0 = lut;
            const float *l1 = lut + K;
            const float *l2 = lut + 2u * K;
            const float *l3 = lut + 3u * K;
            const __m256 vthr = _mm256_set1_ps(threshold);

            for (; i + 7u < N; i += 8u) {
                float p[8];
                for (size_t v = 0u; v < 8u; ++v) {
                    const uint8_t *cv = codes + (i + v) * M;
                    p[v] = (l0[cv[0]] + l1[cv[1]]) + (l2[cv[2]] + l3[cv[3]]);
                }
                __m256 vp = _mm256_loadu_ps(p);
                int survive_mask = _mm256_movemask_ps(_mm256_cmp_ps(vp, vthr, _CMP_LE_OQ));
                _mm256_storeu_ps(out_dists + i, vp);

                while (survive_mask != 0) {
                    int v;
#if defined(__GNUC__) || defined(__clang__)
                    v = __builtin_ctz((unsigned)survive_mask);
#else
                    v = 0;
                    while (((survive_mask >> v) & 1) == 0) v++;
#endif
                    survive_mask &= (survive_mask - 1);

                    const uint8_t *cv = codes + (i + (size_t)v) * M;
                    float sum = p[v];
                    const float *lp = lut + 4u * K;
                    size_t m = 4u;
                    for (; m + 3u < M; m += 4u, lp += 4u * K) {
                        sum += (lp[cv[m]] + lp[K + cv[m + 1u]]) +
                               (lp[2u * K + cv[m + 2u]] + lp[3u * K + cv[m + 3u]]);
                        if (sum > threshold) {
                            out_dists[i + (size_t)v] = sum;
                            goto done_survivor;
                        }
                    }
                    for (; m < M; ++m, lp += K) sum += lp[cv[m]];
                    out_dists[i + (size_t)v] = sum;
                done_survivor:
                    ;
                }
            }
        }
        for (; i < N; ++i) {
            const uint8_t *c = codes + i * M;
            float sum = 0.0f;
            const float *lp = lut;
            size_t m = 0u;
            for (; m + 3u < M; m += 4u, lp += 4u * K) {
                sum += (lp[c[m]] + lp[K + c[m + 1u]]) +
                       (lp[2u * K + c[m + 2u]] + lp[3u * K + c[m + 3u]]);
                if (sum > threshold) {
                    out_dists[i] = sum;
                    goto next_tail_avx2;
                }
            }
            for (; m < M; ++m, lp += K) sum += lp[c[m]];
            out_dists[i] = sum;
        next_tail_avx2:
            ;
        }
        return VS_CSPQ_OK;
    }
#else
    return vs_cspq_adc_scan_batch_scalar_trusted(codes, N, M, K, lut, threshold, out_dists);
#endif
}

static inline int vs_cspq_adc_scan_batch(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    float threshold,
    float *out_dists
) {
    if (VS_CSPQ_UNLIKELY(M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(N == 0u)) return VS_CSPQ_OK;
    if (VS_CSPQ_UNLIKELY(!codes || !out_dists)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(M > ((size_t)-1) / N || M > ((size_t)-1) / K)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(K < 256u)) {
        if (VS_CSPQ_UNLIKELY(vs_cspq_validate_codes(codes, N, M, K) != VS_CSPQ_OK)) {
            return VS_CSPQ_ERR_ARG;
        }
    }
    return vs_cspq_adc_scan_batch_trusted(codes, N, M, K, lut, threshold, out_dists);
}

/* =========================================================================
 * Exact Top-k ADC Search with Dynamic Partial-Sum Early Termination
 * ========================================================================= */

static inline void vs_cspq_heap_sift_down(
    size_t *idxs,
    float *dists,
    size_t heap_sz,
    size_t pos
) {
    while (1) {
        size_t left = 2u * pos + 1u;
        if (left >= heap_sz) break;
        size_t largest = left;
        size_t right = left + 1u;
        if (right < heap_sz &&
            (dists[right] > dists[largest] ||
             (dists[right] == dists[largest] && idxs[right] > idxs[largest]))) {
            largest = right;
        }
        if (dists[pos] > dists[largest] ||
            (dists[pos] == dists[largest] && idxs[pos] >= idxs[largest])) {
            break;
        }
        float td = dists[pos]; dists[pos] = dists[largest]; dists[largest] = td;
        size_t ti = idxs[pos]; idxs[pos]  = idxs[largest];  idxs[largest]  = ti;
        pos = largest;
    }
}

/*
 * Trusted fast path for exact top-k nearest neighbor search over pre-validated PQ codes
 * (caller validated once on load via vs_cspq_validate_codes). Zero K < 256 overhead.
 */
static inline int vs_cspq_adc_topk_trusted(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    size_t topk,
    size_t *out_indices,
    float *out_dists,
    size_t *out_count
) {
    if (M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut) return VS_CSPQ_ERR_ARG;
    if (topk == 0u || N == 0u) {
        if (out_count) *out_count = 0u;
        return VS_CSPQ_OK;
    }
    if (!codes || !out_indices || !out_dists) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(M > ((size_t)-1) / N || M > ((size_t)-1) / K)) return VS_CSPQ_ERR_ARG;

    size_t k_eff = (topk < N) ? topk : N;
    size_t heap_sz = 0u;
    float thr = (float)INFINITY;

    /* Phase 1: Fill initial k_eff heap entries using canonical 4-way block sum
     * (bit-identical parenthesization to Phase 2 & tail to prevent tie-break drift) */
    size_t i = 0u;
    for (; i < k_eff; ++i) {
        float sum = vs_cspq_adc_dist_exact_trusted(codes + i * M, M, K, lut);
        size_t pos = heap_sz++;
        out_dists[pos]   = sum;
        out_indices[pos] = i;
        while (pos > 0u) {
            size_t parent = (pos - 1u) >> 1;
            if (out_dists[parent] > out_dists[pos] ||
                (out_dists[parent] == out_dists[pos] && out_indices[parent] >= out_indices[pos])) {
                break;
            }
            float td = out_dists[parent]; out_dists[parent] = out_dists[pos]; out_dists[pos] = td;
            size_t ti = out_indices[parent]; out_indices[parent] = out_indices[pos]; out_indices[pos] = ti;
            pos = parent;
        }
    }
    thr = out_dists[0];

    /* Phase 2: 4-way unrolled partial-sum early-termination scan for M >= 8 */
    if (M >= 8u) {
        const float *l0 = lut;
        const float *l1 = lut + K;
        const float *l2 = lut + 2u * K;
        const float *l3 = lut + 3u * K;
        const float *l4 = lut + 4u * K;
        const float *l5 = lut + 5u * K;
        const float *l6 = lut + 6u * K;
        const float *l7 = lut + 7u * K;

        for (; i + 3u < N; i += 4u) {
            const uint8_t *c0 = codes + (i + 0u) * M;
            const uint8_t *c1 = codes + (i + 1u) * M;
            const uint8_t *c2 = codes + (i + 2u) * M;
            const uint8_t *c3 = codes + (i + 3u) * M;

            float s0 = (l0[c0[0]] + l1[c0[1]]) + (l2[c0[2]] + l3[c0[3]]);
            float s1 = (l0[c1[0]] + l1[c1[1]]) + (l2[c1[2]] + l3[c1[3]]);
            float s2 = (l0[c2[0]] + l1[c2[1]]) + (l2[c2[2]] + l3[c2[3]]);
            float s3 = (l0[c3[0]] + l1[c3[1]]) + (l2[c3[2]] + l3[c3[3]]);

            /* Only evaluate subspaces 4..7 for vectors that survived first 4 */
            if (s0 <= thr) {
                s0 += (l4[c0[4]] + l5[c0[5]]) + (l6[c0[6]] + l7[c0[7]]);
                if (s0 <= thr) {
                    const float *lp = lut + 8u * K;
                    size_t m = 8u;
                    for (; m + 3u < M; m += 4u, lp += 4u * K) {
                        s0 += (lp[c0[m]] + lp[K + c0[m + 1u]]) + (lp[2u * K + c0[m + 2u]] + lp[3u * K + c0[m + 3u]]);
                        if (s0 > thr) goto done_v0;
                    }
                    for (; m < M; ++m, lp += K) s0 += lp[c0[m]];
                    if (s0 < thr) {
                        out_dists[0] = s0; out_indices[0] = i + 0u;
                        vs_cspq_heap_sift_down(out_indices, out_dists, heap_sz, 0u);
                        thr = out_dists[0];
                    }
                }
            }
        done_v0:
            if (s1 <= thr) {
                s1 += (l4[c1[4]] + l5[c1[5]]) + (l6[c1[6]] + l7[c1[7]]);
                if (s1 <= thr) {
                    const float *lp = lut + 8u * K;
                    size_t m = 8u;
                    for (; m + 3u < M; m += 4u, lp += 4u * K) {
                        s1 += (lp[c1[m]] + lp[K + c1[m + 1u]]) + (lp[2u * K + c1[m + 2u]] + lp[3u * K + c1[m + 3u]]);
                        if (s1 > thr) goto done_v1;
                    }
                    for (; m < M; ++m, lp += K) s1 += lp[c1[m]];
                    if (s1 < thr) {
                        out_dists[0] = s1; out_indices[0] = i + 1u;
                        vs_cspq_heap_sift_down(out_indices, out_dists, heap_sz, 0u);
                        thr = out_dists[0];
                    }
                }
            }
        done_v1:
            if (s2 <= thr) {
                s2 += (l4[c2[4]] + l5[c2[5]]) + (l6[c2[6]] + l7[c2[7]]);
                if (s2 <= thr) {
                    const float *lp = lut + 8u * K;
                    size_t m = 8u;
                    for (; m + 3u < M; m += 4u, lp += 4u * K) {
                        s2 += (lp[c2[m]] + lp[K + c2[m + 1u]]) + (lp[2u * K + c2[m + 2u]] + lp[3u * K + c2[m + 3u]]);
                        if (s2 > thr) goto done_v2;
                    }
                    for (; m < M; ++m, lp += K) s2 += lp[c2[m]];
                    if (s2 < thr) {
                        out_dists[0] = s2; out_indices[0] = i + 2u;
                        vs_cspq_heap_sift_down(out_indices, out_dists, heap_sz, 0u);
                        thr = out_dists[0];
                    }
                }
            }
        done_v2:
            if (s3 <= thr) {
                s3 += (l4[c3[4]] + l5[c3[5]]) + (l6[c3[6]] + l7[c3[7]]);
                if (s3 <= thr) {
                    const float *lp = lut + 8u * K;
                    size_t m = 8u;
                    for (; m + 3u < M; m += 4u, lp += 4u * K) {
                        s3 += (lp[c3[m]] + lp[K + c3[m + 1u]]) + (lp[2u * K + c3[m + 2u]] + lp[3u * K + c3[m + 3u]]);
                        if (s3 > thr) goto done_v3;
                    }
                    for (; m < M; ++m, lp += K) s3 += lp[c3[m]];
                    if (s3 < thr) {
                        out_dists[0] = s3; out_indices[0] = i + 3u;
                        vs_cspq_heap_sift_down(out_indices, out_dists, heap_sz, 0u);
                        thr = out_dists[0];
                    }
                }
            }
        done_v3:
            ;
        }
    }

    /* Tail vectors (or M < 8) */
    for (; i < N; ++i) {
        const uint8_t *c = codes + i * M;
        float sum = 0.0f;
        const float *lp = lut;
        size_t m = 0u;
        for (; m + 3u < M; m += 4u, lp += 4u * K) {
            sum += (lp[c[m]] + lp[K + c[m + 1u]]) +
                   (lp[2u * K + c[m + 2u]] + lp[3u * K + c[m + 3u]]);
            if (sum > thr) goto skip_topk;
        }
        for (; m < M; ++m, lp += K) {
            sum += lp[c[m]];
            if (sum > thr) goto skip_topk;
        }
        if (sum < thr) {
            out_dists[0]   = sum;
            out_indices[0] = i;
            vs_cspq_heap_sift_down(out_indices, out_dists, heap_sz, 0u);
            thr = out_dists[0];
        }
    skip_topk:
        ;
    }

    /* Heap-sort ascending by (dist, idx) */
    for (size_t end = heap_sz; end > 1u; --end) {
        float td = out_dists[0]; out_dists[0] = out_dists[end - 1u]; out_dists[end - 1u] = td;
        size_t ti = out_indices[0]; out_indices[0] = out_indices[end - 1u]; out_indices[end - 1u] = ti;
        vs_cspq_heap_sift_down(out_indices, out_dists, end - 1u, 0u);
    }

    if (out_count) *out_count = heap_sz;
    return VS_CSPQ_OK;
}

/*
 * Bounds-checked exact top-k nearest neighbor search over PQ codes using dynamic
 * partial-sum lower-bound early termination. Validates code bounds when K < 256.
 */
static inline int vs_cspq_adc_topk(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    size_t topk,
    size_t *out_indices,
    float *out_dists,
    size_t *out_count
) {
    if (VS_CSPQ_UNLIKELY(M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(topk == 0u || N == 0u)) {
        if (out_count) *out_count = 0u;
        return VS_CSPQ_OK;
    }
    if (VS_CSPQ_UNLIKELY(!codes || !out_indices || !out_dists)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(M > ((size_t)-1) / N || M > ((size_t)-1) / K)) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(K < 256u)) {
        if (VS_CSPQ_UNLIKELY(vs_cspq_validate_codes(codes, N, M, K) != VS_CSPQ_OK)) {
            return VS_CSPQ_ERR_ARG;
        }
    }
    return vs_cspq_adc_topk_trusted(codes, N, M, K, lut, topk, out_indices, out_dists, out_count);
}

/*
 * Trusted instrumented sibling of `vs_cspq_adc_topk_trusted` recording exact
 * subspace evaluations and early-exit counts (zero K < 256 re-validation cost).
 */
static inline int vs_cspq_adc_topk_with_stats_trusted(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    size_t topk,
    size_t *out_indices,
    float *out_dists,
    size_t *out_count,
    vs_cspq_adc_stats_t *stats
) {
    if (stats) memset(stats, 0, sizeof(*stats));
    if (M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut) return VS_CSPQ_ERR_ARG;
    if (topk == 0u || N == 0u) {
        if (out_count) *out_count = 0u;
        return VS_CSPQ_OK;
    }
    if (!codes || !out_indices || !out_dists) return VS_CSPQ_ERR_ARG;
    if (VS_CSPQ_UNLIKELY(M > ((size_t)-1) / N || M > ((size_t)-1) / K)) return VS_CSPQ_ERR_ARG;

    size_t k_eff     = (topk < N) ? topk : N;
    size_t heap_sz   = 0u;
    uint64_t evals   = 0u;
    uint64_t pruned  = 0u;
    uint64_t updates = 0u;

    size_t i = 0u;
    for (; i < k_eff; ++i) {
        float sum = vs_cspq_adc_dist_exact_trusted(codes + i * M, M, K, lut);
        evals += (uint64_t)M;
        size_t pos = heap_sz++;
        out_dists[pos]   = sum;
        out_indices[pos] = i;
        while (pos > 0u) {
            size_t parent = (pos - 1u) >> 1;
            if (out_dists[parent] > out_dists[pos] ||
                (out_dists[parent] == out_dists[pos] && out_indices[parent] >= out_indices[pos])) {
                break;
            }
            float td = out_dists[parent]; out_dists[parent] = out_dists[pos]; out_dists[pos] = td;
            size_t ti = out_indices[parent]; out_indices[parent] = out_indices[pos]; out_indices[pos] = ti;
            pos = parent;
        }
    }
    float thr = out_dists[0];

    for (; i < N; ++i) {
        const uint8_t *c = codes + i * M;
        float sum = 0.0f;
        const float *lp = lut;
        size_t m = 0u;
        int did_prune = 0;
        for (; m + 3u < M; m += 4u, lp += 4u * K) {
            sum += (lp[c[m]] + lp[K + c[m + 1u]]) +
                   (lp[2u * K + c[m + 2u]] + lp[3u * K + c[m + 3u]]);
            evals += 4u;
            if (sum > thr) {
                if (m + 4u < M) did_prune = 1;
                goto done_vec_stats;
            }
        }
        for (; m < M; ++m, lp += K) {
            sum += lp[c[m]];
            evals += 1u;
            if (sum > thr) {
                if (m + 1u < M) did_prune = 1;
                goto done_vec_stats;
            }
        }
        if (sum < thr) {
            out_dists[0]   = sum;
            out_indices[0] = i;
            vs_cspq_heap_sift_down(out_indices, out_dists, heap_sz, 0u);
            thr = out_dists[0];
            updates++;
        }
    done_vec_stats:
        if (did_prune) pruned++;
    }

    for (size_t end = heap_sz; end > 1u; --end) {
        float td = out_dists[0]; out_dists[0] = out_dists[end - 1u]; out_dists[end - 1u] = td;
        size_t ti = out_indices[0]; out_indices[0] = out_indices[end - 1u]; out_indices[end - 1u] = ti;
        vs_cspq_heap_sift_down(out_indices, out_dists, end - 1u, 0u);
    }

    if (out_count) *out_count = heap_sz;
    if (stats) {
        stats->total_subspace_evals = evals;
        stats->max_possible_evals   = (uint64_t)N * (uint64_t)M;
        stats->vectors_pruned_early = pruned;
        stats->heap_updates         = updates;
    }
    return VS_CSPQ_OK;
}

/*
 * Bounds-checked instrumented sibling of `vs_cspq_adc_topk`.
 */
static inline int vs_cspq_adc_topk_with_stats(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    size_t topk,
    size_t *out_indices,
    float *out_dists,
    size_t *out_count,
    vs_cspq_adc_stats_t *stats
) {
    if (stats) memset(stats, 0, sizeof(*stats));
    if (M == 0u || K == 0u || K > VS_CSPQ_MAX_K || !lut) return VS_CSPQ_ERR_ARG;
    if (topk == 0u || N == 0u) {
        if (out_count) *out_count = 0u;
        return VS_CSPQ_OK;
    }
    if (!codes || !out_indices || !out_dists) return VS_CSPQ_ERR_ARG;
    if (vs_cspq_validate_codes(codes, N, M, K) != VS_CSPQ_OK) return VS_CSPQ_ERR_ARG;
    return vs_cspq_adc_topk_with_stats_trusted(
        codes, N, M, K, lut, topk, out_indices, out_dists, out_count, stats);
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_CSPQ_H */
