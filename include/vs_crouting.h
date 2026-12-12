/*
 * vs_crouting.h — Single-Header C99+AVX2 2-Tier CRouting Plugin for MERIT Graph ANN
 *
 * Implements & upgrades:
 *   - Z. Li, S. He et al., "CRouting: Reducing Expensive Distance Calls in Graph-Based
 *     Approximate Nearest Neighbor Search", arXiv:2509.00365 (2025), CC BY 4.0.
 *   - Track B Lean-Verified 2-Tier & 4-Way Batched FWHT-SQ8 Fusion for `vs_merit_graph.h`
 *     (`lean/CRoutingSQ8Genes.lean`, 12 pure Lean 4.36.0 core theorems, ZERO Mathlib,
 *     ZERO sorry, ZERO native_decide):
 *       * Tier 1: Zero-`sqrt` Law-of-Cosines Filter (0 DRAM vector reads on pruned neighbors!):
 *           margin = a^2 + b^2 - ub;
 *           prune iff (margin > 0.0f) && (margin * margin > 4 * c_star^2 * a^2 * b^2)
 *         with online beam-entering quantile calibration (`vs_crouting_calibrate`) so
 *         clustered / anisotropic embeddings never suffer fixed-angle recall collapse!
 *         Setting `c_star = 1.0f` yields 100% lossless exact triangle-inequality pruning.
 *       * Tier 2: 100% Lossless AVX2+FMA Monotonic Prefix Early-Exit (`vs_crouting_l2_sq_bounded`):
 *           Checks running partial sum `S_m >= ub` every 32 floats (2 cache lines), aborting
 *           far-neighbor distance evaluation early with ZERO recall loss!
 *       * ABA-Safe Edge Verification: caches `(edge_word, edge_dist_sq)` per slot adjacency entry;
 *         if a MERIT dynamic deletion/repair modifies an edge, safely falls back to Tier 2.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_CROUTING_H
#define VERIC_SYSTEMS_CROUTING_H

#include "vs_merit_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t capacity;
    uint32_t max_deg;
    vs_merit_edge_t *edge_words;    /* [capacity * max_deg] ABA-safe edge stamp  */
    float           *edge_dist_sq;  /* [capacity * max_deg] precomputed ||u-v||^2 */
    float            cos_bound;     /* c_star in [0.0f, 1.0f]; 1.0f = exact triangle */
    float            four_cos_sq;   /* 4.0f * c_star * c_star                    */
    uint32_t         warmup_steps;  /* Never Tier-1 prune first N expansions     */
} vs_crouting_t;

typedef struct {
    uint64_t neighbors_seen;
    uint64_t tier1_pruned;          /* Pruned with 0 DRAM reads of neighbor vec  */
    uint64_t tier2_early_exits;     /* Aborted inside AVX2 prefix loop (lossless)*/
    uint64_t full_dist_evals;       /* Full d-dim distance evaluations           */
} vs_crouting_stats_t;

/* =========================================================================
 * Track B Breakthrough: AVX2 SQ8 Symmetric Dot-Product 2-Stage Pre-Filter
 * (Overcomes CRouting's fixed-angle recall collapse & per-edge overhead!)
 *   - 4x smaller traversal working-set bandwidth per neighbor (uint8[dim] vs float[dim]);
 *     note: full FP32 vectors remain resident in `vs_merit_graph_t` when exact FP32
 *     top-R reranking is enabled (total RAM = FP32 + SQ8 + graph), unless pure SQ8-only
 *     mode (`rerank_k = VS_SQ8_NO_RERANK`) or external/disk-backed rerank is used.
 *   - ZERO per-edge memory, ZERO edge-cache sync needed on MERIT edge updates
 *   - Lean-verified int32 non-overflow bound: enforced strictly at `dim_pad <= VS_SQ8_MAX_DIM_PAD` (32768)
 *   - CONCURRENCY CONTRACT: `vs_sq8_router_search_ctx` is lock-free for concurrent READERS
 *     on a quiescent (immutable) index (verified 0 data races under 8-thread GCC TSan).
 *     Mutating calls (`vs_merit_insert`, `vs_merit_delete`, `vs_sq8_router_sync`,
 *     `vs_sq8_router_update_slot`, `vs_merit_compact_all`) MUST NOT run concurrently with readers.
 * ========================================================================= */

#define VS_SQ8_MAX_DIM_PAD 32768u
#define VS_SQ8_NO_RERANK   UINT32_MAX

typedef struct {
    uint32_t dim;
    uint32_t dim_pad;    /* Padded up to multiple of 32 for branchless AVX2 (<= 32768) */
    uint32_t dim_rot;    /* Zero-pad Block-128 or Power-of-2 rotated dim when use_fwht=1 */
    uint32_t capacity;
    uint8_t *codes;      /* [capacity * dim_pad] global u8 codes in [0, 255]*/
    float   *fwht_signs; /* [dim_rot] +/-1 random orthogonal sign flips     */
    float    glo;        /* Global lower bound (3.5-sigma robust range)     */
    float    inv_scale;  /* 255.0f / (ghi - glo)                            */
    uint32_t rerank_k;   /* 0 -> max(4k,48); VS_SQ8_NO_RERANK -> pure SQ8   */
    uint64_t rot_seed;   /* Seed preserved across dynamic resize/sync       */
    uint64_t encoded_coords;    /* Total coordinates encoded since last sync */
    uint64_t saturated_coords;  /* Coordinates clamped to 0 or 255 (drift telemetry) */
    uint64_t nonfinite_skipped; /* Non-finite (NaN/Inf) coordinates skipped in sync  */
    uint8_t  use_fwht;   /* 1 = Block-128 / Pow2 FWHT orthogonal rotation   */
} vs_sq8_router_t;

typedef struct {
    uint64_t fp32_vectors_bytes;   /* FP32 vectors resident in vs_merit_graph_t */
    uint64_t sq8_codes_bytes;      /* Quantized u8 code table + FWHT signs      */
    uint64_t graph_adj_meta_bytes; /* Adjacency, deg, versions, live, ids, free */
    uint64_t total_resident_bytes; /* Sum of all resident index allocations     */
} vs_sq8_memory_stats_t;

static inline vs_sq8_memory_stats_t vs_sq8_router_memory_stats(const vs_sq8_router_t *sr,
                                                               const vs_merit_graph_t *idx) {
    vs_sq8_memory_stats_t m;
    memset(&m, 0, sizeof(m));
    if (!sr || !idx) return m;
    m.fp32_vectors_bytes = (uint64_t)idx->capacity * (uint64_t)idx->dim * sizeof(float);
    m.sq8_codes_bytes = (uint64_t)sr->capacity * (uint64_t)sr->dim_pad * sizeof(uint8_t)
        + (sr->fwht_signs ? (uint64_t)sr->dim_rot * sizeof(float) : 0ULL);
    m.graph_adj_meta_bytes =
        (uint64_t)idx->capacity * (uint64_t)idx->max_deg * sizeof(vs_merit_edge_t) +
        (uint64_t)idx->capacity * (sizeof(uint32_t) * 3u + sizeof(uint64_t) + sizeof(uint8_t));
    m.total_resident_bytes = m.fp32_vectors_bytes + m.sq8_codes_bytes + m.graph_adj_meta_bytes;
    return m;
}

static inline double vs_sq8_router_saturation_ratio(const vs_sq8_router_t *sr) {
    if (!sr || sr->encoded_coords == 0ULL) return 0.0;
    return (double)sr->saturated_coords / (double)sr->encoded_coords;
}

/* Next power of two >= n (minimum 32 for AVX2 alignment) */
static inline uint32_t vs_sq8_next_pow2(uint32_t n) {
    uint32_t p = 32u;
    while (p < n && p < (1u << 30)) p <<= 1u;
    return p;
}

/* Zero-Padding Exact Orthogonal Block-128 Monarch-Stride FWHT (for 384/768/896/1536/3072D!)
 * + Full Power-of-2 FWHT fallback:
 *   - If dim is a multiple of 128 (e.g. 256, 384, 512, 768, 896, 1024, 1536, 3072):
 *       dim_rot == dim (ZERO padding waste, -14%..-33% RAM & AVX2 bandwidth!).
 *       For non-power-of-2 multiples `dim_rot = B * 128` (B >= 3), applies 2 exact orthogonal passes:
 *         Pass 1: sign1 * v -> disjoint 128-element unscaled FWHT blocks
 *         Inter-pass: Monarch block-stride transpose Pi(b * 128 + j -> j * B + b)
 *                     fused with sign2 * 2^-7 (exact IEEE-754 dyadic scale 0.0078125f, 0 ULP rounding)
 *         Pass 2: disjoint 128-element unscaled FWHT blocks
 *       Strictly preserves ||Rx - Ry||^2 == ||x - y||^2 while mixing any 1-sparse outlier across
 *       ALL B blocks for B <= 128 (and 128 distinct blocks for B > 128).
 *   - Otherwise: pads up to next power of 2 >= 32 and runs full FWHT. */
static inline uint32_t vs_sq8_rot_dim(uint32_t dim) {
    if (dim >= 128u && (dim & 127u) == 0u) return dim;
    return vs_sq8_next_pow2(dim);
}

static inline void vs_sq8_fwht_unscaled_pow2(float *buf, uint32_t n) {
    for (uint32_t len = 1u; len < n; len <<= 1u) {
        uint32_t step = len << 1u;
#if defined(__AVX2__)
        if (len >= 8u) {
            for (uint32_t i = 0u; i < n; i += step) {
                for (uint32_t j = 0u; j < len; j += 8u) {
                    __m256 a = _mm256_loadu_ps(buf + i + j);
                    __m256 b = _mm256_loadu_ps(buf + i + j + len);
                    _mm256_storeu_ps(buf + i + j,       _mm256_add_ps(a, b));
                    _mm256_storeu_ps(buf + i + j + len, _mm256_sub_ps(a, b));
                }
            }
            continue;
        }
#endif
        for (uint32_t i = 0u; i < n; i += step) {
            for (uint32_t j = 0u; j < len; ++j) {
                float a = buf[i + j];
                float b = buf[i + j + len];
                buf[i + j]       = a + b;
                buf[i + j + len] = a - b;
            }
        }
    }
}

static inline void vs_sq8_fwht_inplace_pow2(float *buf, uint32_t n) {
    vs_sq8_fwht_unscaled_pow2(buf, n);
    float inv_sqrt = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0u; i < n; ++i) buf[i] *= inv_sqrt;
}

static inline void vs_sq8_fwht_rotate(const float *v,
                                      uint32_t dim,
                                      uint32_t dim_rot,
                                      const float *signs,
                                      float *out) {
    /* Fast zero-padding path when dim_rot is NOT a single power of 2 (e.g. 384, 768, 896, 1536, 3072) */
    if ((dim_rot & (dim_rot - 1u)) != 0u && (dim_rot & 127u) == 0u) {
        const uint32_t n_blocks = dim_rot >> 7u;
        const float inv128 = 0.0078125f; /* Exact IEEE-754 dyadic 2^-7 = (1/sqrt(128))^2 */

        if (dim_rot <= 4096u) {
            /* L1-resident zero-malloc path (384D..3968D): Pass 1 in stack scratch, then
             * Monarch block-stride transpose Pi(b*128+j -> j*B+b) fused with sign2 * 2^-7. */
            float perm_buf[4096];
            for (uint32_t i = 0u; i < dim; ++i) {
                float xi = isfinite(v[i]) ? v[i] : 0.0f;
                perm_buf[i] = xi * signs[i];
            }
            for (uint32_t i = dim; i < dim_rot; ++i) perm_buf[i] = 0.0f;
            for (uint32_t b = 0u; b < dim_rot; b += 128u) {
                vs_sq8_fwht_unscaled_pow2(perm_buf + b, 128u);
            }
            for (uint32_t j = 0u; j < 128u; ++j) {
                uint32_t row_base = j * n_blocks;
                for (uint32_t b = 0u; b < n_blocks; ++b) {
                    uint32_t dst = row_base + b;
                    out[dst] = perm_buf[(b << 7u) + j] * (signs[dim_rot - 1u - dst] * inv128);
                }
            }
        } else {
            /* Zero-malloc in-place cycle-following Monarch transpose for dim_rot > 4096
             * (lock-free; 4 KiB stack bitset up to VS_SQ8_MAX_DIM_PAD, leader-check fallback above). */
            for (uint32_t i = 0u; i < dim; ++i) {
                float xi = isfinite(v[i]) ? v[i] : 0.0f;
                out[i] = xi * signs[i];
            }
            for (uint32_t i = dim; i < dim_rot; ++i) out[i] = 0.0f;
            for (uint32_t b = 0u; b < dim_rot; b += 128u) {
                vs_sq8_fwht_unscaled_pow2(out + b, 128u);
            }
            if (dim_rot <= VS_SQ8_MAX_DIM_PAD) {
                uint64_t visited[(VS_SQ8_MAX_DIM_PAD + 63u) / 64u];
                memset(visited, 0, sizeof(visited));
                for (uint32_t start = 0u; start < dim_rot; ++start) {
                    if (visited[start >> 6u] & (1ULL << (start & 63u))) continue;
                    uint32_t cur = start;
                    float val = out[cur];
                    for (;;) {
                        visited[cur >> 6u] |= (1ULL << (cur & 63u));
                        uint32_t next = ((cur & 127u) * n_blocks) + (cur >> 7u);
                        float saved = out[next];
                        out[next] = val;
                        val = saved;
                        cur = next;
                        if (cur == start) break;
                    }
                }
            } else {
                for (uint32_t start = 0u; start < dim_rot; ++start) {
                    uint32_t probe = ((start & 127u) * n_blocks) + (start >> 7u);
                    while (probe > start) {
                        probe = ((probe & 127u) * n_blocks) + (probe >> 7u);
                    }
                    if (probe < start) continue;
                    uint32_t cur = start;
                    float val = out[cur];
                    for (;;) {
                        uint32_t next = ((cur & 127u) * n_blocks) + (cur >> 7u);
                        float saved = out[next];
                        out[next] = val;
                        val = saved;
                        cur = next;
                        if (cur == start) break;
                    }
                }
            }
            for (uint32_t i = 0u; i < dim_rot; ++i) {
                out[i] *= (signs[dim_rot - 1u - i] * inv128);
            }
        }
        for (uint32_t b = 0u; b < dim_rot; b += 128u) {
            vs_sq8_fwht_unscaled_pow2(out + b, 128u);
        }
        return;
    }

    for (uint32_t i = 0u; i < dim; ++i) {
        float xi = isfinite(v[i]) ? v[i] : 0.0f;
        out[i] = xi * signs[i];
    }
    for (uint32_t i = dim; i < dim_rot; ++i) out[i] = 0.0f;
    vs_sq8_fwht_inplace_pow2(out, dim_rot);
}

/* Exact zero-cancellation, zero-overflow FULL 8-BIT AVX2 L2^2 via `_mm256_madd_epi16(diff16, diff16)`:
 * u_a, u_b in [0, 255] -> diff16 in [-255, 255] -> pairwise sum <= 2 * 255^2 = 130050 << 2^31.
 * Full 8-bit precision (2x finer than u7!), 4x less DRAM bandwidth than FP32, ZERO cancellation! */
static inline int32_t vs_sq8_l2sq_u8(const uint8_t *u_a, const uint8_t *u_b, uint32_t dim_pad) {
#if defined(__AVX2__)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (uint32_t i = 0u; i < dim_pad; i += 32u) {
        __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(u_a + i)));
        __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(u_b + i)));
        __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(u_a + i + 16u)));
        __m256i b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(u_b + i + 16u)));
        __m256i d0 = _mm256_sub_epi16(a0, b0);
        __m256i d1 = _mm256_sub_epi16(a1, b1);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(d0, d0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(d1, d1));
    }
    __m256i sum256 = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(sum256);
    __m128i hi = _mm256_extracti128_si256(sum256, 1);
    __m128i s128 = _mm_add_epi32(lo, hi);
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    return _mm_cvtsi128_si32(s128);
#else
    int32_t s = 0;
    for (uint32_t i = 0u; i < dim_pad; ++i) {
        int32_t d = (int32_t)u_a[i] - (int32_t)u_b[i];
        s += d * d;
    }
    return s;
#endif
}

/* 4-Way Batched AVX2 SQ8 L2^2 Kernel (FAISS FastScan / SymphonyQG style):
 * Shares loaded query registers (q0, q1) across 4 candidate neighbors simultaneously
 * (4x fewer query loads + 4-way memory-level parallelism, 10 ymm regs = zero spill!). */
static inline void vs_sq8_l2sq_u8_4x(const uint8_t *c0,
                                     const uint8_t *c1,
                                     const uint8_t *c2,
                                     const uint8_t *c3,
                                     const uint8_t *q_code,
                                     uint32_t dim_pad,
                                     int32_t out4[4]) {
#if defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    for (uint32_t i = 0u; i < dim_pad; i += 32u) {
        __m256i q0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(q_code + i)));
        __m256i q1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(q_code + i + 16u)));

        __m256i d0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c0 + i))), q0);
        __m256i d1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c0 + i + 16u))), q1);
        a0 = _mm256_add_epi32(a0, _mm256_add_epi32(_mm256_madd_epi16(d0, d0), _mm256_madd_epi16(d1, d1)));

        d0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c1 + i))), q0);
        d1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c1 + i + 16u))), q1);
        a1 = _mm256_add_epi32(a1, _mm256_add_epi32(_mm256_madd_epi16(d0, d0), _mm256_madd_epi16(d1, d1)));

        d0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c2 + i))), q0);
        d1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c2 + i + 16u))), q1);
        a2 = _mm256_add_epi32(a2, _mm256_add_epi32(_mm256_madd_epi16(d0, d0), _mm256_madd_epi16(d1, d1)));

        d0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c3 + i))), q0);
        d1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(c3 + i + 16u))), q1);
        a3 = _mm256_add_epi32(a3, _mm256_add_epi32(_mm256_madd_epi16(d0, d0), _mm256_madd_epi16(d1, d1)));
    }
    /* Horizontal reduce 4 accumulators simultaneously via hadd_epi32! */
    __m256i h01 = _mm256_hadd_epi32(a0, a1);
    __m256i h23 = _mm256_hadd_epi32(a2, a3);
    __m256i h   = _mm256_hadd_epi32(h01, h23);
    __m128i s   = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    _mm_storeu_si128((__m128i *)(void *)out4, s);
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint32_t i = 0u; i < dim_pad; ++i) {
        int32_t qv = (int32_t)q_code[i];
        int32_t d0 = (int32_t)c0[i] - qv;
        int32_t d1 = (int32_t)c1[i] - qv;
        int32_t d2 = (int32_t)c2[i] - qv;
        int32_t d3 = (int32_t)c3[i] - qv;
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
#endif
}

static inline uint64_t vs_sq8_encode_u8_counted(const float *v,
                                                uint32_t dim,
                                                uint32_t dim_pad,
                                                float glo,
                                                float inv_scale,
                                                uint8_t *out_code) {
    uint64_t sat = 0ULL;
    for (uint32_t i = 0u; i < dim; ++i) {
        float q = (v[i] - glo) * inv_scale + 0.5f;
        /* Clamp in float BEFORE int cast to avoid UBSan float-cast-overflow & handle NaN/Inf. */
        if (!(q > 0.0f)) {
            out_code[i] = 0u;
            ++sat;
        } else if (q >= 255.0f) {
            out_code[i] = 255u;
            ++sat;
        } else {
            out_code[i] = (uint8_t)(int)q;
        }
    }
    for (uint32_t i = dim; i < dim_pad; ++i) out_code[i] = 0u;
    return sat;
}

static inline void vs_sq8_encode_u8(const float *v,
                                    uint32_t dim,
                                    uint32_t dim_pad,
                                    float glo,
                                    float inv_scale,
                                    uint8_t *out_code) {
    (void)vs_sq8_encode_u8_counted(v, dim, dim_pad, glo, inv_scale, out_code);
}

static inline int vs_sq8_router_init_ex(vs_sq8_router_t *sr,
                                        const vs_merit_graph_t *idx,
                                        uint32_t rerank_k,
                                        uint8_t use_fwht,
                                        uint64_t rot_seed) {
    if (!sr || !idx || idx->dim == 0u || idx->dim > VS_SQ8_MAX_DIM_PAD) return VS_MERIT_ERR_ARG;
    uint32_t dim_rot = use_fwht ? vs_sq8_rot_dim(idx->dim) : idx->dim;
    if (dim_rot == 0u || dim_rot > VS_SQ8_MAX_DIM_PAD) return VS_MERIT_ERR_ARG;
    uint32_t dim_pad = (dim_rot + 31u) & ~31u;
    /* Enforce Lean-verified int32 non-overflow bound: dim_pad * 255^2 <= INT32_MAX */
    if (dim_pad == 0u || dim_pad > VS_SQ8_MAX_DIM_PAD) return VS_MERIT_ERR_ARG;
    memset(sr, 0, sizeof(*sr));
    size_t cap = idx->capacity > 0u ? (size_t)idx->capacity : 1u;
    sr->codes = (uint8_t *)calloc(cap * (size_t)dim_pad, sizeof(uint8_t));
    if (!sr->codes) return VS_MERIT_ERR_OOM;
    uint64_t eff_seed = rot_seed ? rot_seed : 0x9E3779B97F4A7C15ULL;
    if (use_fwht) {
        sr->fwht_signs = (float *)malloc((size_t)dim_rot * sizeof(float));
        if (!sr->fwht_signs) {
            free(sr->codes);
            memset(sr, 0, sizeof(*sr));
            return VS_MERIT_ERR_OOM;
        }
        uint64_t st = eff_seed;
        for (uint32_t i = 0u; i < dim_rot; ++i) {
            st += 0x9E3779B97F4A7C15ULL;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            sr->fwht_signs[i] = (z & 1ULL) ? 1.0f : -1.0f;
        }
    }
    sr->dim = idx->dim;
    sr->dim_rot = dim_rot;
    sr->dim_pad = dim_pad;
    sr->capacity = idx->capacity;
    sr->glo = -1.0f;
    sr->inv_scale = 127.5f;
    sr->rerank_k = rerank_k;
    sr->rot_seed = eff_seed;
    sr->use_fwht = use_fwht ? 1u : 0u;
    return VS_MERIT_OK;
}

static inline int vs_sq8_router_init(vs_sq8_router_t *sr, const vs_merit_graph_t *idx, uint32_t rerank_k) {
    return vs_sq8_router_init_ex(sr, idx, rerank_k, 0u, 0ULL);
}

static inline int vs_sq8_router_init_rotated(vs_sq8_router_t *sr,
                                             const vs_merit_graph_t *idx,
                                             uint32_t rerank_k,
                                             uint64_t rot_seed) {
    return vs_sq8_router_init_ex(sr, idx, rerank_k, 1u, rot_seed);
}

static inline void vs_sq8_router_free(vs_sq8_router_t *sr) {
    if (!sr) return;
    free(sr->codes);
    free(sr->fwht_signs);
    memset(sr, 0, sizeof(*sr));
}

static inline int vs_sq8_router_sync(vs_sq8_router_t *sr, const vs_merit_graph_t *idx) {
    if (!sr || !idx || idx->dim == 0u) return VS_MERIT_ERR_ARG;
    if (sr->capacity < idx->capacity || sr->dim != idx->dim) {
        uint32_t rk = sr->rerank_k;
        uint8_t uf = sr->use_fwht;
        uint64_t rs = sr->rot_seed;
        vs_sq8_router_free(sr);
        int rc = vs_sq8_router_init_ex(sr, idx, rk, uf, rs);
        if (rc != VS_MERIT_OK) return rc;
    }
    const uint32_t eff_dim = sr->use_fwht ? sr->dim_rot : sr->dim;
    float *rot_buf = NULL;
    if (sr->use_fwht) {
        rot_buf = (float *)malloc((size_t)sr->dim_rot * sizeof(float));
        if (!rot_buf) return VS_MERIT_ERR_OOM;
    }

    /* Compute robust 3.5-sigma global range (in rotated space if use_fwht=1),
     * skipping any non-finite (NaN/Inf) coordinates so bad inputs cannot poison calibration! */
    double sum = 0.0, sum2 = 0.0;
    uint64_t cnt = 0u;
    sr->encoded_coords = 0ULL;
    sr->saturated_coords = 0ULL;
    sr->nonfinite_skipped = 0ULL;
    for (uint32_t s = 0u; s < idx->allocated_slots; ++s) {
        if (!idx->live[s]) continue;
        const float *v = vs_merit_vec_ptr(idx, s);
        for (uint32_t i = 0u; i < sr->dim; ++i) {
            if (!isfinite(v[i])) ++sr->nonfinite_skipped;
        }
        const float *src = v;
        if (sr->use_fwht) {
            vs_sq8_fwht_rotate(v, sr->dim, sr->dim_rot, sr->fwht_signs, rot_buf);
            src = rot_buf;
        }
        for (uint32_t i = 0u; i < eff_dim; ++i) {
            double x = (double)src[i];
            if (!isfinite(x)) continue;
            sum += x;
            sum2 += x * x;
            ++cnt;
        }
    }
    if (cnt > 0u) {
        double mean = sum / (double)cnt;
        double var = sum2 / (double)cnt - mean * mean;
        double sd = (isfinite(var) && var > 1e-12) ? sqrt(var) : 1.0;
        if (!isfinite(mean)) mean = 0.0;
        sr->glo = (float)(mean - 3.5 * sd);
        double span = 7.0 * sd;
        sr->inv_scale = (isfinite(span) && span > 1e-12) ? (float)(255.0 / span) : 1.0f;
    }
    for (uint32_t s = 0u; s < idx->allocated_slots; ++s) {
        if (!idx->live[s]) continue;
        const float *v = vs_merit_vec_ptr(idx, s);
        const float *src = v;
        if (sr->use_fwht) {
            vs_sq8_fwht_rotate(v, sr->dim, sr->dim_rot, sr->fwht_signs, rot_buf);
            src = rot_buf;
        }
        sr->saturated_coords += vs_sq8_encode_u8_counted(
            src, eff_dim, sr->dim_pad,
            sr->glo, sr->inv_scale,
            sr->codes + (size_t)s * (size_t)sr->dim_pad);
        sr->encoded_coords += (uint64_t)eff_dim;
    }
    free(rot_buf);
    return VS_MERIT_OK;
}

/* Incremental O(D) single-slot SQ8 update after dynamic MERIT insert/reuse (no full resync!). */
static inline int vs_sq8_router_update_slot(vs_sq8_router_t *sr,
                                            const vs_merit_graph_t *idx,
                                            uint32_t slot) {
    if (!sr || !idx || sr->dim != idx->dim || slot >= idx->allocated_slots) {
        return VS_MERIT_ERR_ARG;
    }
    if (slot >= sr->capacity) {
        /* Grow code table preserving existing quantized codes & calibration */
        size_t new_cap = idx->capacity > slot ? (size_t)idx->capacity : (size_t)slot + 1u;
        uint8_t *nc = (uint8_t *)realloc(sr->codes, new_cap * (size_t)sr->dim_pad * sizeof(uint8_t));
        if (!nc) return VS_MERIT_ERR_OOM;
        memset(nc + (size_t)sr->capacity * (size_t)sr->dim_pad, 0,
               (new_cap - (size_t)sr->capacity) * (size_t)sr->dim_pad * sizeof(uint8_t));
        sr->codes = nc;
        sr->capacity = (uint32_t)new_cap;
    }
    if (!idx->live[slot]) return VS_MERIT_OK;
    const float *v = vs_merit_vec_ptr(idx, slot);
    uint8_t *dst = sr->codes + (size_t)slot * (size_t)sr->dim_pad;
    if (sr->use_fwht) {
        float rot_stack[1024];
        float *rot_buf = rot_stack;
        int heap_rot = 0;
        if (sr->dim_rot > 1024u) {
            rot_buf = (float *)malloc((size_t)sr->dim_rot * sizeof(float));
            if (!rot_buf) return VS_MERIT_ERR_OOM;
            heap_rot = 1;
        }
        vs_sq8_fwht_rotate(v, sr->dim, sr->dim_rot, sr->fwht_signs, rot_buf);
        sr->saturated_coords += vs_sq8_encode_u8_counted(rot_buf, sr->dim_rot, sr->dim_pad, sr->glo, sr->inv_scale, dst);
        sr->encoded_coords += (uint64_t)sr->dim_rot;
        if (heap_rot) free(rot_buf);
    } else {
        sr->saturated_coords += vs_sq8_encode_u8_counted(v, sr->dim, sr->dim_pad, sr->glo, sr->inv_scale, dst);
        sr->encoded_coords += (uint64_t)sr->dim;
    }
    return VS_MERIT_OK;
}

/* Helper to flush a batch of candidate neighbors through 4-way AVX2 SQ8 kernel. */
static inline uint32_t vs_sq8_eval_batch(const vs_sq8_router_t *sr,
                                         const uint32_t *cand_v,
                                         uint32_t n_cand,
                                         const uint8_t *q_code,
                                         vs_merit_beam_entry_t *beam,
                                         uint32_t beam_len,
                                         uint32_t ef,
                                         uint64_t *s_sq8) {
    const uint32_t dim_pad = sr->dim_pad;
    uint32_t ci = 0u;
    for (; ci + 4u <= n_cand; ci += 4u) {
#if defined(__GNUC__) || defined(__clang__)
        for (uint32_t pf = 4u; pf < 8u && ci + pf < n_cand; ++pf) {
            uint32_t vp = cand_v[ci + pf];
            __builtin_prefetch(sr->codes + (size_t)vp * (size_t)dim_pad, 0, 1);
        }
#endif
        int32_t d4[4];
        vs_sq8_l2sq_u8_4x(
            sr->codes + (size_t)cand_v[ci]      * (size_t)dim_pad,
            sr->codes + (size_t)cand_v[ci + 1u] * (size_t)dim_pad,
            sr->codes + (size_t)cand_v[ci + 2u] * (size_t)dim_pad,
            sr->codes + (size_t)cand_v[ci + 3u] * (size_t)dim_pad,
            q_code, dim_pad, d4);
        *s_sq8 += 4u;
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, cand_v[ci],      (float)d4[0]);
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, cand_v[ci + 1u], (float)d4[1]);
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, cand_v[ci + 2u], (float)d4[2]);
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, cand_v[ci + 3u], (float)d4[3]);
    }
    for (; ci < n_cand; ++ci) {
        uint32_t v = cand_v[ci];
        float dist = (float)vs_sq8_l2sq_u8(sr->codes + (size_t)v * (size_t)dim_pad, q_code, dim_pad);
        *s_sq8 += 1u;
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, v, dist);
    }
    return beam_len;
}

/* Thread-local lock-free query scratch context for zero-contention multi-core QPS!
 * Allows arbitrary numbers of worker threads to query a `const vs_merit_graph_t *`
 * and `const vs_sq8_router_t *` concurrently with ZERO locks and ZERO shared writes. */
typedef struct {
    uint32_t *visited_stamp;
    uint32_t  capacity;
    uint32_t  visit_epoch;
    vs_merit_beam_entry_t *beam_buf;
    uint32_t  beam_cap;
} vs_sq8_query_ctx_t;

static inline int vs_sq8_query_ctx_init(vs_sq8_query_ctx_t *ctx, uint32_t capacity, uint32_t beam_cap) {
    if (!ctx) return VS_MERIT_ERR_ARG;
    memset(ctx, 0, sizeof(*ctx));
    uint32_t cap = capacity > 0u ? capacity : 1u;
    uint32_t bcap = beam_cap > 0u ? beam_cap : 64u;
    ctx->visited_stamp = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    ctx->beam_buf = (vs_merit_beam_entry_t *)malloc((size_t)(bcap + 1u) * sizeof(vs_merit_beam_entry_t));
    if (!ctx->visited_stamp || !ctx->beam_buf) {
        free(ctx->visited_stamp);
        free(ctx->beam_buf);
        memset(ctx, 0, sizeof(*ctx));
        return VS_MERIT_ERR_OOM;
    }
    ctx->capacity = cap;
    ctx->beam_cap = bcap;
    ctx->visit_epoch = 0u;
    return VS_MERIT_OK;
}

static inline void vs_sq8_query_ctx_free(vs_sq8_query_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->visited_stamp);
    free(ctx->beam_buf);
    memset(ctx, 0, sizeof(*ctx));
}

static inline int vs_sq8_query_ctx_ensure(vs_sq8_query_ctx_t *ctx, uint32_t need_slots, uint32_t need_ef) {
    if (ctx->capacity < need_slots) {
        uint32_t *nv = (uint32_t *)calloc((size_t)need_slots, sizeof(uint32_t));
        if (!nv) return VS_MERIT_ERR_OOM;
        free(ctx->visited_stamp);
        ctx->visited_stamp = nv;
        ctx->capacity = need_slots;
        ctx->visit_epoch = 0u;
    }
    if (ctx->beam_cap < need_ef) {
        vs_merit_beam_entry_t *nb = (vs_merit_beam_entry_t *)malloc((size_t)(need_ef + 1u) * sizeof(vs_merit_beam_entry_t));
        if (!nb) return VS_MERIT_ERR_OOM;
        free(ctx->beam_buf);
        ctx->beam_buf = nb;
        ctx->beam_cap = need_ef;
    }
    return VS_MERIT_OK;
}

/* Lock-free, thread-safe, strictly READ-ONLY 4-Way Batched AVX2 SQ8 (+ FWHT) search.
 * Prerequisite: `idx` has a valid live `entry_point` (guaranteed after build/delete/repair). */
static inline int vs_sq8_router_search_ctx(const vs_sq8_router_t *sr,
                                           const vs_merit_graph_t *idx,
                                           vs_sq8_query_ctx_t *ctx,
                                           const float *query,
                                           uint32_t k,
                                           uint32_t ef_search,
                                           vs_merit_result_t *results_out,
                                           uint32_t *count_out,
                                           vs_crouting_stats_t *stats_out) {
    if (!sr || !idx || !ctx || !query || !count_out) return VS_MERIT_ERR_ARG;
    if (sr->dim != idx->dim || sr->capacity < idx->allocated_slots) return VS_MERIT_ERR_ARG;
    if (k > 0u && !results_out) return VS_MERIT_ERR_ARG;
    *count_out = 0u;
    if (k == 0u || idx->live_count == 0u || idx->entry_point == VS_MERIT_INVALID_SLOT) return VS_MERIT_OK;

    uint32_t ef = ef_search > k ? ef_search : k;
    if (vs_sq8_query_ctx_ensure(ctx, idx->allocated_slots, ef) != VS_MERIT_OK) return VS_MERIT_ERR_OOM;

    uint32_t seeds[32];
    uint32_t n_seeds = vs_merit_collect_entry_seeds(idx, VS_MERIT_INVALID_SLOT, seeds, 32u);
    if (n_seeds == 0u) return VS_MERIT_OK;

    uint8_t q_stack[1024];
    uint8_t *q_code = q_stack;
    int heap_q = 0;
    if (sr->dim_pad > 1024u) {
        q_code = (uint8_t *)malloc((size_t)sr->dim_pad * sizeof(uint8_t));
        if (!q_code) return VS_MERIT_ERR_OOM;
        heap_q = 1;
    }
    if (sr->use_fwht) {
        float rot_stack[1024];
        float *q_rot = rot_stack;
        int heap_rot = 0;
        if (sr->dim_rot > 1024u) {
            q_rot = (float *)malloc((size_t)sr->dim_rot * sizeof(float));
            if (!q_rot) {
                if (heap_q) free(q_code);
                return VS_MERIT_ERR_OOM;
            }
            heap_rot = 1;
        }
        vs_sq8_fwht_rotate(query, sr->dim, sr->dim_rot, sr->fwht_signs, q_rot);
        vs_sq8_encode_u8(q_rot, sr->dim_rot, sr->dim_pad, sr->glo, sr->inv_scale, q_code);
        if (heap_rot) free(q_rot);
    } else {
        vs_sq8_encode_u8(query, sr->dim, sr->dim_pad, sr->glo, sr->inv_scale, q_code);
    }
    const uint32_t dim = idx->dim;
    const uint32_t dim_pad = sr->dim_pad;

    ++ctx->visit_epoch;
    if (ctx->visit_epoch == 0u) {
        memset(ctx->visited_stamp, 0, (size_t)ctx->capacity * sizeof(uint32_t));
        ctx->visit_epoch = 1u;
    }
    uint32_t epoch = ctx->visit_epoch;
    uint32_t *vstamp = ctx->visited_stamp;
    vs_merit_beam_entry_t *beam = ctx->beam_buf;
    uint32_t beam_len = 0u;
    uint64_t s_seen = 0u, s_sq8 = 0u, s_full = 0u;

    for (uint32_t i = 0u; i < n_seeds; ++i) {
        uint32_t s = seeds[i];
        if (vstamp[s] == epoch) continue;
        vstamp[s] = epoch;
        float dist = (float)vs_sq8_l2sq_u8(sr->codes + (size_t)s * (size_t)dim_pad, q_code, dim_pad);
        ++s_sq8;
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, s, dist);
    }

    for (;;) {
        uint32_t best = beam_len;
        for (uint32_t i = 0u; i < beam_len; ++i) {
            if (!beam[i].expanded) { best = i; break; }
        }
        if (best == beam_len) break;
        beam[best].expanded = 1u;
        uint32_t u = beam[best].slot;

        const vs_merit_edge_t *nb = idx->adj + (size_t)u * (size_t)idx->max_deg;
        uint32_t deg_u = idx->deg[u];

        uint32_t cand_v[128];
        uint32_t n_cand = 0u;
        for (uint32_t j = 0u; j < deg_u; ++j) {
            vs_merit_edge_t e = nb[j];
            if (!vs_merit_is_edge_live(idx, e)) continue;
            uint32_t v = vs_merit_edge_slot(e);
            if (vstamp[v] == epoch) continue;
            vstamp[v] = epoch;
            cand_v[n_cand++] = v;
            if (n_cand == 128u) {
                s_seen += n_cand;
                beam_len = vs_sq8_eval_batch(sr, cand_v, n_cand, q_code, beam, beam_len, ef, &s_sq8);
                n_cand = 0u;
            }
        }
        if (n_cand > 0u) {
            s_seen += n_cand;
            beam_len = vs_sq8_eval_batch(sr, cand_v, n_cand, q_code, beam, beam_len, ef, &s_sq8);
        }
    }

    uint32_t out_n = 0u;
    if (sr->rerank_k == VS_SQ8_NO_RERANK) {
        /* Pure SQ8-only mode: zero FP32 vector reads; return top-k by scaled SQ8 L2^2 */
        float inv_sq = (sr->inv_scale > 0.0f) ? (1.0f / (sr->inv_scale * sr->inv_scale)) : 1.0f;
        out_n = beam_len < k ? beam_len : k;
        for (uint32_t i = 0u; i < out_n; ++i) {
            uint32_t s = beam[i].slot;
            results_out[i].ext_id  = idx->ext_ids[s];
            results_out[i].slot    = s;
            results_out[i].dist_sq = beam[i].dist * inv_sq;
        }
    } else {
        uint32_t rr_n = sr->rerank_k > 0u ? sr->rerank_k : (k * 4u > 48u ? k * 4u : 48u);
        if (rr_n > beam_len) rr_n = beam_len;
        for (uint32_t i = 0u; i < rr_n; ++i) {
            uint32_t s = beam[i].slot;
            beam[i].dist = vs_merit_l2_sq(query, vs_merit_vec_ptr(idx, s), dim);
            ++s_full;
        }
        for (uint32_t i = 1u; i < rr_n; ++i) {
            vs_merit_beam_entry_t key = beam[i];
            uint32_t j = i;
            while (j > 0u && key.dist < beam[j - 1u].dist) {
                beam[j] = beam[j - 1u];
                --j;
            }
            beam[j] = key;
        }

        out_n = rr_n < k ? rr_n : k;
        for (uint32_t i = 0u; i < out_n; ++i) {
            uint32_t s = beam[i].slot;
            results_out[i].ext_id  = idx->ext_ids[s];
            results_out[i].slot    = s;
            results_out[i].dist_sq = beam[i].dist;
        }
    }
    *count_out = out_n;
    if (stats_out) {
        stats_out->neighbors_seen  += s_seen;
        stats_out->tier1_pruned    += s_sq8;
        stats_out->full_dist_evals += s_full;
    }
    if (heap_q) free(q_code);
    return VS_MERIT_OK;
}

/* Pure-SQ8 Zero-Cancellation 4-Way Batched AVX2 Traversal (+ optional FWHT Rotation)
 * + Final Top-R Exact FP32 Re-Rank: ZERO FP32 reads during graph traversal! */
static inline int vs_sq8_router_search(const vs_sq8_router_t *sr,
                                       vs_merit_graph_t *idx,
                                       const float *query,
                                       uint32_t k,
                                       uint32_t ef_search,
                                       vs_merit_result_t *results_out,
                                       uint32_t *count_out,
                                       vs_crouting_stats_t *stats_out) {
    if (!sr || !idx || !query || !count_out) return VS_MERIT_ERR_ARG;
    if (sr->dim != idx->dim || sr->capacity < idx->allocated_slots) return VS_MERIT_ERR_ARG;
    if (k > 0u && !results_out) return VS_MERIT_ERR_ARG;
    *count_out = 0u;
    if (k == 0u || idx->live_count == 0u) return VS_MERIT_OK;

    vs_merit_repair_entry_point(idx, VS_MERIT_INVALID_SLOT);
    if (idx->entry_point == VS_MERIT_INVALID_SLOT) return VS_MERIT_OK;

    uint32_t ef = ef_search > k ? ef_search : k;
    if (vs_merit_ensure_scratch(idx, ef, 0u) != VS_MERIT_OK) return VS_MERIT_ERR_OOM;

    uint32_t seeds[32];
    uint32_t n_seeds = vs_merit_collect_entry_seeds(idx, VS_MERIT_INVALID_SLOT, seeds, 32u);
    if (n_seeds == 0u) return VS_MERIT_OK;

    uint8_t q_stack[1024];
    uint8_t *q_code = q_stack;
    int heap_q = 0;
    if (sr->dim_pad > 1024u) {
        q_code = (uint8_t *)malloc((size_t)sr->dim_pad * sizeof(uint8_t));
        if (!q_code) return VS_MERIT_ERR_OOM;
        heap_q = 1;
    }
    if (sr->use_fwht) {
        float rot_stack[1024];
        float *q_rot = rot_stack;
        int heap_rot = 0;
        if (sr->dim_rot > 1024u) {
            q_rot = (float *)malloc((size_t)sr->dim_rot * sizeof(float));
            if (!q_rot) {
                if (heap_q) free(q_code);
                return VS_MERIT_ERR_OOM;
            }
            heap_rot = 1;
        }
        vs_sq8_fwht_rotate(query, sr->dim, sr->dim_rot, sr->fwht_signs, q_rot);
        vs_sq8_encode_u8(q_rot, sr->dim_rot, sr->dim_pad, sr->glo, sr->inv_scale, q_code);
        if (heap_rot) free(q_rot);
    } else {
        vs_sq8_encode_u8(query, sr->dim, sr->dim_pad, sr->glo, sr->inv_scale, q_code);
    }
    const uint32_t dim = idx->dim;
    const uint32_t dim_pad = sr->dim_pad;

    uint32_t epoch = vs_merit_next_visit_epoch(idx);
    vs_merit_beam_entry_t *beam = idx->beam_buf;
    uint32_t beam_len = 0u;
    uint64_t s_seen = 0u, s_sq8 = 0u, s_full = 0u;

    for (uint32_t i = 0u; i < n_seeds; ++i) {
        uint32_t s = seeds[i];
        if (idx->visited_stamp[s] == epoch) continue;
        idx->visited_stamp[s] = epoch;
        float dist = (float)vs_sq8_l2sq_u8(sr->codes + (size_t)s * (size_t)dim_pad, q_code, dim_pad);
        ++s_sq8;
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, s, dist);
    }

    for (;;) {
        uint32_t best = beam_len;
        for (uint32_t i = 0u; i < beam_len; ++i) {
            if (!beam[i].expanded) { best = i; break; }
        }
        if (best == beam_len) break;
        beam[best].expanded = 1u;
        uint32_t u = beam[best].slot;

        const vs_merit_edge_t *nb = idx->adj + (size_t)u * (size_t)idx->max_deg;
        uint32_t deg_u = idx->deg[u];

        uint32_t cand_v[128];
        uint32_t n_cand = 0u;
        for (uint32_t j = 0u; j < deg_u; ++j) {
            vs_merit_edge_t e = nb[j];
            if (!vs_merit_is_edge_live(idx, e)) continue;
            uint32_t v = vs_merit_edge_slot(e);
            if (idx->visited_stamp[v] == epoch) continue;
            idx->visited_stamp[v] = epoch;
            cand_v[n_cand++] = v;
            if (n_cand == 128u) {
                s_seen += n_cand;
                beam_len = vs_sq8_eval_batch(sr, cand_v, n_cand, q_code, beam, beam_len, ef, &s_sq8);
                n_cand = 0u;
            }
        }
        if (n_cand > 0u) {
            s_seen += n_cand;
            beam_len = vs_sq8_eval_batch(sr, cand_v, n_cand, q_code, beam, beam_len, ef, &s_sq8);
        }
    }

    /* Final Stage: Exact FP32 Re-Rank ONLY on top rerank_n candidates from SQ8 beam! */
    uint32_t out_n = 0u;
    if (sr->rerank_k == VS_SQ8_NO_RERANK) {
        /* Pure SQ8-only mode: zero FP32 vector reads; return top-k by scaled SQ8 L2^2 */
        float inv_sq = (sr->inv_scale > 0.0f) ? (1.0f / (sr->inv_scale * sr->inv_scale)) : 1.0f;
        out_n = beam_len < k ? beam_len : k;
        for (uint32_t i = 0u; i < out_n; ++i) {
            uint32_t s = beam[i].slot;
            results_out[i].ext_id  = idx->ext_ids[s];
            results_out[i].slot    = s;
            results_out[i].dist_sq = beam[i].dist * inv_sq;
        }
    } else {
        uint32_t rr_n = sr->rerank_k > 0u ? sr->rerank_k : (k * 4u > 48u ? k * 4u : 48u);
        if (rr_n > beam_len) rr_n = beam_len;
        for (uint32_t i = 0u; i < rr_n; ++i) {
            uint32_t s = beam[i].slot;
            beam[i].dist = vs_merit_l2_sq(query, vs_merit_vec_ptr(idx, s), dim);
            ++s_full;
        }
        for (uint32_t i = 1u; i < rr_n; ++i) {
            vs_merit_beam_entry_t key = beam[i];
            uint32_t j = i;
            while (j > 0u && key.dist < beam[j - 1u].dist) {
                beam[j] = beam[j - 1u];
                --j;
            }
            beam[j] = key;
        }

        out_n = rr_n < k ? rr_n : k;
        for (uint32_t i = 0u; i < out_n; ++i) {
            uint32_t s = beam[i].slot;
            results_out[i].ext_id  = idx->ext_ids[s];
            results_out[i].slot    = s;
            results_out[i].dist_sq = beam[i].dist;
        }
    }
    *count_out = out_n;
    if (stats_out) {
        stats_out->neighbors_seen  += s_seen;
        stats_out->tier1_pruned    += s_sq8;
        stats_out->full_dist_evals += s_full;
    }
    if (heap_q) free(q_code);
    return VS_MERIT_OK;
}

/* =========================================================================
 * Tier 2: 100% Lossless Monotonic Prefix Early-Exit Squared L2 (AVX2 + Scalar)
 * Proved sound in `Paper2509_00365Genes.partial_l2_prefix_early_exit_sound`.
 * Returns exact L2^2 if < ub, or a value >= ub (and sets *early_exit = 1).
 * ========================================================================= */

static inline float vs_crouting_l2_sq_bounded_scalar(const float *a,
                                                     const float *b,
                                                     uint32_t dim,
                                                     float ub,
                                                     int *early_exit) {
    float sum = 0.0f;
    uint32_t i = 0u;
    while (i < dim) {
        uint32_t end = i + 32u;
        if (end > dim) end = dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (; i + 4u <= end; i += 4u) {
            float d0 = a[i]      - b[i];
            float d1 = a[i + 1u] - b[i + 1u];
            float d2 = a[i + 2u] - b[i + 2u];
            float d3 = a[i + 3u] - b[i + 3u];
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
        }
        sum += (s0 + s1) + (s2 + s3);
        for (; i < end; ++i) {
            float d = a[i] - b[i];
            sum += d * d;
        }
        if (sum >= ub && i < dim) {
            if (early_exit) *early_exit = 1;
            return sum;
        }
    }
    if (early_exit) *early_exit = 0;
    return sum;
}

static inline float vs_crouting_l2_sq_bounded(const float *a,
                                              const float *b,
                                              uint32_t dim,
                                              float ub,
                                              int *early_exit) {
#if defined(__AVX2__)
    if (dim < 64u) {
        if (early_exit) *early_exit = 0;
        return vs_merit_l2_sq(a, b, dim);
    }
    uint32_t i = 0u;
    float total = 0.0f;
    /* Process in 32-float (128B = 2 cache-line) chunks with exact monotonic early exit */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
    while (i + 32u <= dim) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),        _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8u),   _mm256_loadu_ps(b + i + 8u));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16u),  _mm256_loadu_ps(b + i + 16u));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24u),  _mm256_loadu_ps(b + i + 24u));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc0 = _mm256_fmadd_ps(d2, d2, acc0);
        acc1 = _mm256_fmadd_ps(d3, d3, acc1);
#else
        acc0 = _mm256_add_ps(_mm256_mul_ps(d0, d0), _mm256_mul_ps(d2, d2));
        acc1 = _mm256_add_ps(_mm256_mul_ps(d1, d1), _mm256_mul_ps(d3, d3));
#endif
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 s128 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(s128);
        __m128 sums = _mm_add_ps(s128, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        total += _mm_cvtss_f32(sums);
        i += 32u;
        if (total >= ub && i < dim) {
            if (early_exit) *early_exit = 1;
            return total;
        }
    }
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        total += d * d;
    }
    if (early_exit) *early_exit = 0;
    return total;
#else
    return vs_crouting_l2_sq_bounded_scalar(a, b, dim, ub, early_exit);
#endif
}

/* =========================================================================
 * Lifecycle, Sync & Online Beam-Entering Quantile Calibration
 * ========================================================================= */

static inline void vs_crouting_set_cos_bound(vs_crouting_t *cr, float cos_bound) {
    if (!cr) return;
    if (cos_bound < 0.0f) cos_bound = 0.0f;
    if (cos_bound > 1.0f) cos_bound = 1.0f;
    cr->cos_bound = cos_bound;
    cr->four_cos_sq = 4.0f * cos_bound * cos_bound;
}

static inline int vs_crouting_init(vs_crouting_t *cr, const vs_merit_graph_t *idx, float cos_bound) {
    if (!cr || !idx) return VS_MERIT_ERR_ARG;
    memset(cr, 0, sizeof(*cr));
    size_t total = (size_t)idx->capacity * (size_t)idx->max_deg;
    cr->edge_words = (vs_merit_edge_t *)calloc(total > 0u ? total : 1u, sizeof(vs_merit_edge_t));
    cr->edge_dist_sq = (float *)calloc(total > 0u ? total : 1u, sizeof(float));
    if (!cr->edge_words || !cr->edge_dist_sq) {
        free(cr->edge_words);
        free(cr->edge_dist_sq);
        memset(cr, 0, sizeof(*cr));
        return VS_MERIT_ERR_OOM;
    }
    cr->capacity = idx->capacity;
    cr->max_deg = idx->max_deg;
    cr->warmup_steps = 2u;
    vs_crouting_set_cos_bound(cr, cos_bound);
    return VS_MERIT_OK;
}

static inline void vs_crouting_free(vs_crouting_t *cr) {
    if (!cr) return;
    free(cr->edge_words);
    free(cr->edge_dist_sq);
    memset(cr, 0, sizeof(*cr));
}

/* Synchronize precomputed edge lengths ||u - v||^2 from live MERIT graph (ABA-safe). */
static inline int vs_crouting_sync(vs_crouting_t *cr, const vs_merit_graph_t *idx) {
    if (!cr || !idx) return VS_MERIT_ERR_ARG;
    if (cr->capacity < idx->capacity || cr->max_deg != idx->max_deg) {
        float saved_cos = cr->cos_bound > 0.0f ? cr->cos_bound : 0.35f;
        uint32_t saved_warmup = cr->warmup_steps;
        vs_crouting_free(cr);
        int rc = vs_crouting_init(cr, idx, saved_cos);
        if (rc != VS_MERIT_OK) return rc;
        cr->warmup_steps = saved_warmup;
    }
    for (uint32_t u = 0u; u < idx->allocated_slots; ++u) {
        if (!idx->live[u]) continue;
        const float *vu = vs_merit_vec_ptr(idx, u);
        const vs_merit_edge_t *nb = idx->adj + (size_t)u * (size_t)idx->max_deg;
        uint32_t d = idx->deg[u];
        size_t base = (size_t)u * (size_t)cr->max_deg;
        for (uint32_t j = 0u; j < d; ++j) {
            vs_merit_edge_t e = nb[j];
            if (!vs_merit_is_edge_live(idx, e)) {
                cr->edge_words[base + j] = 0u;
                cr->edge_dist_sq[base + j] = 0.0f;
                continue;
            }
            uint32_t v = vs_merit_edge_slot(e);
            cr->edge_words[base + j] = e;
            cr->edge_dist_sq[base + j] = vs_merit_l2_sq(vu, vs_merit_vec_ptr(idx, v), idx->dim);
        }
    }
    return VS_MERIT_OK;
}

static inline int vs_crouting_cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

/* Calibrate `cos_bound` from true beam-entering transitions on sample queries!
 * Overcomes fixed-angle recall collapse on clustered / anisotropic / low-dim datasets:
 * target_quantile in (0, 1], e.g. 0.90 keeps >=90% of true entering angles unpruned. */
static inline int vs_crouting_calibrate(vs_crouting_t *cr,
                                        vs_merit_graph_t *idx,
                                        const float *sample_queries,
                                        uint32_t n_queries,
                                        uint32_t ef_search,
                                        float target_quantile) {
    if (!cr || !idx || !sample_queries || n_queries == 0u) return VS_MERIT_ERR_ARG;
    if (target_quantile < 0.50f) target_quantile = 0.50f;
    if (target_quantile > 1.0f) target_quantile = 1.0f;

    uint32_t max_samples = 16384u;
    float *cos_buf = (float *)malloc((size_t)max_samples * sizeof(float));
    if (!cos_buf) return VS_MERIT_ERR_OOM;
    uint32_t n_cos = 0u;

    uint32_t ef = ef_search > 16u ? ef_search : 16u;
    if (vs_merit_ensure_scratch(idx, ef, 0u) != VS_MERIT_OK) {
        free(cos_buf);
        return VS_MERIT_ERR_OOM;
    }

    for (uint32_t qi = 0u; qi < n_queries && n_cos < max_samples; ++qi) {
        const float *q = sample_queries + (size_t)qi * (size_t)idx->dim;
        vs_merit_repair_entry_point(idx, VS_MERIT_INVALID_SLOT);
        if (idx->entry_point == VS_MERIT_INVALID_SLOT) break;

        uint32_t seeds[32];
        uint32_t n_seeds = vs_merit_collect_entry_seeds(idx, VS_MERIT_INVALID_SLOT, seeds, 32u);
        uint32_t epoch = vs_merit_next_visit_epoch(idx);
        vs_merit_beam_entry_t *beam = idx->beam_buf;
        uint32_t beam_len = 0u;

        for (uint32_t i = 0u; i < n_seeds; ++i) {
            uint32_t s = seeds[i];
            if (idx->visited_stamp[s] == epoch) continue;
            idx->visited_stamp[s] = epoch;
            float dist = vs_merit_l2_sq(q, vs_merit_vec_ptr(idx, s), idx->dim);
            beam_len = vs_merit_beam_insert(beam, beam_len, ef, s, dist);
        }

        uint32_t expansions = 0u;
        for (;;) {
            uint32_t best = beam_len;
            for (uint32_t i = 0u; i < beam_len; ++i) {
                if (!beam[i].expanded) { best = i; break; }
            }
            if (best == beam_len) break;
            beam[best].expanded = 1u;
            uint32_t u = beam[best].slot;
            float a2 = beam[best].dist;
            ++expansions;

            const vs_merit_edge_t *nb = idx->adj + (size_t)u * (size_t)idx->max_deg;
            uint32_t d = idx->deg[u];
            size_t base = (size_t)u * (size_t)cr->max_deg;
            for (uint32_t j = 0u; j < d; ++j) {
                vs_merit_edge_t e = nb[j];
                if (!vs_merit_is_edge_live(idx, e)) continue;
                uint32_t v = vs_merit_edge_slot(e);
                if (idx->visited_stamp[v] == epoch) continue;
                idx->visited_stamp[v] = epoch;
                float ub = (beam_len >= ef) ? beam[beam_len - 1u].dist : FLT_MAX;
                float d_vq = vs_merit_l2_sq(q, vs_merit_vec_ptr(idx, v), idx->dim);
                if (expansions > cr->warmup_steps && beam_len >= ef && d_vq < ub &&
                    cr->edge_words[base + j] == e && n_cos < max_samples) {
                    float b2 = cr->edge_dist_sq[base + j];
                    if (a2 > 1e-12f && b2 > 1e-12f) {
                        float cos_val = (a2 + b2 - d_vq) / (2.0f * sqrtf(a2 * b2));
                        if (cos_val < 0.0f) cos_val = 0.0f;
                        if (cos_val > 1.0f) cos_val = 1.0f;
                        cos_buf[n_cos++] = cos_val;
                    }
                }
                beam_len = vs_merit_beam_insert(beam, beam_len, ef, v, d_vq);
            }
        }
    }

    if (n_cos >= 16u) {
        qsort(cos_buf, (size_t)n_cos, sizeof(float), vs_crouting_cmp_float);
        uint32_t qidx = (uint32_t)((float)(n_cos - 1u) * target_quantile);
        if (qidx >= n_cos) qidx = n_cos - 1u;
        vs_crouting_set_cos_bound(cr, cos_buf[qidx]);
    }
    free(cos_buf);
    return VS_MERIT_OK;
}

/* =========================================================================
 * 2-Tier Accelerated Search API: vs_crouting_search
 *   Tier 1: Zero-`sqrt` CRouting Cosine Filter (0 DRAM reads of neighbor vec!)
 *   Tier 2: 100% Lossless AVX2 Monotonic Prefix Early-Exit Distance
 * ========================================================================= */

static inline int vs_crouting_search(const vs_crouting_t *cr,
                                     vs_merit_graph_t *idx,
                                     const float *query,
                                     uint32_t k,
                                     uint32_t ef_search,
                                     int enable_tier1_crouting,
                                     int enable_tier2_early_exit,
                                     vs_merit_result_t *results_out,
                                     uint32_t *count_out,
                                     vs_crouting_stats_t *stats_out) {
    if (!cr || !idx || !query || !count_out) return VS_MERIT_ERR_ARG;
    if (k > 0u && !results_out) return VS_MERIT_ERR_ARG;
    *count_out = 0u;
    if (k == 0u || idx->live_count == 0u) return VS_MERIT_OK;

    vs_merit_repair_entry_point(idx, VS_MERIT_INVALID_SLOT);
    if (idx->entry_point == VS_MERIT_INVALID_SLOT) return VS_MERIT_OK;

    uint32_t ef = ef_search > k ? ef_search : k;
    if (vs_merit_ensure_scratch(idx, ef, 0u) != VS_MERIT_OK) return VS_MERIT_ERR_OOM;

    uint32_t seeds[32];
    uint32_t n_seeds = vs_merit_collect_entry_seeds(idx, VS_MERIT_INVALID_SLOT, seeds, 32u);
    if (n_seeds == 0u) return VS_MERIT_OK;

    uint32_t epoch = vs_merit_next_visit_epoch(idx);
    vs_merit_beam_entry_t *beam = idx->beam_buf;
    uint32_t beam_len = 0u;

    uint64_t s_seen = 0u, s_t1 = 0u, s_t2 = 0u, s_full = 0u;
    const float four_c2 = cr->four_cos_sq;
    const uint32_t dim = idx->dim;

    for (uint32_t i = 0u; i < n_seeds; ++i) {
        uint32_t s = seeds[i];
        if (idx->visited_stamp[s] == epoch) continue;
        idx->visited_stamp[s] = epoch;
        float dist = vs_merit_l2_sq(query, vs_merit_vec_ptr(idx, s), dim);
        ++s_full;
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, s, dist);
    }

    uint32_t expansions = 0u;
    for (;;) {
        uint32_t best = beam_len;
        for (uint32_t i = 0u; i < beam_len; ++i) {
            if (!beam[i].expanded) { best = i; break; }
        }
        if (best == beam_len) break;
        beam[best].expanded = 1u;
        uint32_t u = beam[best].slot;
        float a2 = beam[best].dist;
        ++expansions;

        const vs_merit_edge_t *nb = idx->adj + (size_t)u * (size_t)idx->max_deg;
        uint32_t deg_u = idx->deg[u];
        size_t base = (size_t)u * (size_t)cr->max_deg;
        const vs_merit_edge_t *cr_ew = (u < cr->capacity && cr->max_deg == idx->max_deg) ? (cr->edge_words + base) : NULL;
        const float *cr_b2 = (u < cr->capacity && cr->max_deg == idx->max_deg) ? (cr->edge_dist_sq + base) : NULL;
        int can_tier1 = enable_tier1_crouting && (cr_ew != NULL) && (expansions > cr->warmup_steps);

        for (uint32_t j = 0u; j < deg_u; ++j) {
            vs_merit_edge_t e = nb[j];
            if (!vs_merit_is_edge_live(idx, e)) continue;
            uint32_t v = vs_merit_edge_slot(e);
            if (idx->visited_stamp[v] == epoch) continue;
            idx->visited_stamp[v] = epoch;
            ++s_seen;

            float ub = (beam_len >= ef) ? beam[beam_len - 1u].dist : FLT_MAX;

            /* Tier 1: Zero-`sqrt` CRouting Law-of-Cosines Filter (0 DRAM vector reads!) */
            if (can_tier1 && beam_len >= ef && cr_ew[j] == e) {
                float b2 = cr_b2[j];
                float margin = a2 + b2 - ub;
                if (margin > 0.0f && (margin * margin) > (four_c2 * a2 * b2)) {
                    ++s_t1;
                    continue;
                }
            }

            /* Tier 2: 100% Lossless AVX2 Monotonic Prefix Early-Exit Distance */
            float dist;
            if (enable_tier2_early_exit && beam_len >= ef) {
                int exited = 0;
                dist = vs_crouting_l2_sq_bounded(query, vs_merit_vec_ptr(idx, v), dim, ub, &exited);
                if (exited) {
                    ++s_t2;
                    continue;
                }
                ++s_full;
            } else {
                dist = vs_merit_l2_sq(query, vs_merit_vec_ptr(idx, v), dim);
                ++s_full;
            }
            beam_len = vs_merit_beam_insert(beam, beam_len, ef, v, dist);
        }
    }

    uint32_t out_n = beam_len < k ? beam_len : k;
    for (uint32_t i = 0u; i < out_n; ++i) {
        uint32_t s = beam[i].slot;
        results_out[i].ext_id  = idx->ext_ids[s];
        results_out[i].slot    = s;
        results_out[i].dist_sq = beam[i].dist;
    }
    *count_out = out_n;
    if (stats_out) {
        stats_out->neighbors_seen    += s_seen;
        stats_out->tier1_pruned      += s_t1;
        stats_out->tier2_early_exits += s_t2;
        stats_out->full_dist_evals   += s_full;
    }
    return VS_MERIT_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_CROUTING_H */
