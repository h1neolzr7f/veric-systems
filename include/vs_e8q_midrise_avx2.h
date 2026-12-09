/*
 * vs_e8q_midrise_avx2.h — Single-Header C99+AVX2 Mid-Rise One's-Complement
 *                         FastScan Library for E8Q 1-Bit/Dim Lattice Quantization
 *                         with In-Header Orthogonal FWHT Pre-Rotation Synergy.
 *
 * Integrated from e8q-midrise-vpxor-avx2 (Wave 4 Egg 33).
 *
 * Key Properties:
 *   - Eliminates x86 AVX2 VPSIGNB INT8_MIN (-128) silent sign-inversion and
 *     zero-suppression hazards via Mid-Rise uint8 [0, 255] quantization
 *     centered at 127.5 with exact one's-complement VPXOR (u ^ 0xFF).
 *   - Unlocks unsigned-only VPAVGB (_mm256_avg_epu8) fusion, doubling the
 *     single-pass uint16 overflow-free dimension to d <= 2056 (L <= 257),
 *     with automatic uint32 chunk flushing for arbitrary d > 2056.
 *   - Supports both 100% binary-compatible Paper Fig. 4(c) bit layout and the
 *     Port-0-Opt bit layout (zero shifts for idx1, VPADDB for bit-6 flip).
 *   - In-header Orthogonal Fast Walsh-Hadamard Transform (`vs_e8q_fwht_inplace_f32`
 *     & `vs_e8q_rht_inplace_f32`) supporting both power-of-two (e.g. 128D) AND
 *     arbitrary non-power-of-two (e.g. 768D) dimensions via exact 2-pass dyadic
 *     orthogonal block FWHT (Q^T Q = I, <Qx, Qy> == <x, y>), plus authentic
 *     E8Q C_FS 1-bit/dim encoder & query LUT builder (`vs_e8q_cfs_encode_vec`,
 *     `vs_e8q_cfs_build_flut`). Spreading heavy-tailed/axis-aligned spikes
 *     eliminates C_FS's 0.5 axis-cosine bottleneck and dramatically boosts
 *     coarse filtering Recall@10@100!
 *   - Portable scalar C99 fallback bit-identical to the AVX2 fast path.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_E8Q_MIDRISE_AVX2_H
#define VERIC_SYSTEMS_E8Q_MIDRISE_AVX2_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define VS_E8Q_MR_OK            0
#define VS_E8Q_MR_ERR_NULL     -1
#define VS_E8Q_MR_ERR_DIM      -2
#define VS_E8Q_MR_ERR_LEN      -3
#define VS_E8Q_MR_ERR_NAN      -4
#define VS_E8Q_MR_ERR_OVERFLOW -5

/* Exact single-pass 16-bit chunk ceilings (machine-checked in Lean 4) */
#define VS_E8Q_MR_VPAVGB_U16_MAX_L   257u  /* 255 * 257 = 65535 (d <= 2056) */
#define VS_E8Q_MR_EXACT8_U16_MAX_L   128u  /* 510 * 128 = 65280 <= 65535 (d <= 1024) */
#define VS_E8Q_MR_VPSIGNB_I16_MAX_L  128u  /* 254 * 128 = 32512 <= 32767 */
#define VS_E8Q_MR_VPSIGNB7_I16_MAX_L 256u  /* 126 * 256 = 32256 <= 32767 */
#define VS_E8Q_MR_MAX_BLOCKS         65536u /* 524,288 dimensions safety ceiling */

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static inline int vs_e8q_mr_check_scan_args(
    const void *codes,
    const void *lut0,
    const void *lut1,
    const void *out_scores,
    size_t n_batches,
    size_t L
) {
    if (!codes || !lut0 || !lut1 || !out_scores) return VS_E8Q_MR_ERR_NULL;
    if (L == 0u || L > (size_t)VS_E8Q_MR_MAX_BLOCKS) return VS_E8Q_MR_ERR_DIM;
    if (n_batches == 0u) return VS_E8Q_MR_ERR_LEN;
    if (n_batches > (SIZE_MAX / 32u) / L ||
        n_batches > SIZE_MAX / (32u * sizeof(uint32_t))) {
        return VS_E8Q_MR_ERR_OVERFLOW;
    }
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_mr_is_finite_f(float x) {
    return isfinite(x) ? 1 : 0;
}

/* ============================================================================
 * Orthogonal Fast Walsh-Hadamard Transform (FWHT) & Randomized Hadamard
 * Pre-Rotation Synergy (`vs_e8q_fwht_inplace_f32` / `vs_e8q_rht_inplace_f32`)
 *
 * Exact orthogonality (`<Q x, Q y> == <x, y>`) for BOTH power-of-two dims
 * (e.g. 128D, 256D, 512D, 1024D) AND arbitrary non-power-of-two dims
 * (e.g. 768D = 512 + 256, 384D, 1536D) via zero-malloc 2-pass dyadic block
 * Hadamard decomposition:
 *   Pass 1: forward maximal power-of-two blocks covering [0, dim)
 *   Pass 2: backward maximal power-of-two blocks covering [0, dim)
 * Both passes are strictly orthogonal block-diagonal matrices, so Q = Q2 * Q1
 * is exactly orthogonal and mixes coordinate spikes across all `dim` entries.
 * ============================================================================ */

static inline void vs_e8q_fwht_pow2_inplace_f32(float *v, size_t n) {
    if (!v || n <= 1u) return;
    for (size_t h = 1u; h < n; h <<= 1u) {
        size_t step = h << 1u;
        for (size_t i = 0u; i < n; i += step) {
            float *a = v + i;
            float *b = a + h;
            size_t j = 0u;
#if defined(__AVX2__)
            for (; j + 8u <= h; j += 8u) {
                __m256 va = _mm256_loadu_ps(a + j);
                __m256 vb = _mm256_loadu_ps(b + j);
                _mm256_storeu_ps(a + j, _mm256_add_ps(va, vb));
                _mm256_storeu_ps(b + j, _mm256_sub_ps(va, vb));
            }
#endif
            for (; j < h; ++j) {
                float x = a[j];
                float y = b[j];
                a[j] = x + y;
                b[j] = x - y;
            }
        }
    }
    float inv_sqrt = 1.0f / sqrtf((float)n);
    size_t i = 0u;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(inv_sqrt);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vs));
    }
#endif
    for (; i < n; ++i) {
        v[i] *= inv_sqrt;
    }
}

static inline size_t vs_e8q_highest_pow2_le(size_t n) {
    size_t p = 1u;
    while ((p << 1u) <= n && (p << 1u) > p) {
        p <<= 1u;
    }
    return p;
}

static inline int vs_e8q_fwht_inplace_f32(float *vec, size_t dim) {
    if (!vec) return VS_E8Q_MR_ERR_NULL;
    if (dim == 0u) return VS_E8Q_MR_ERR_DIM;
    if (dim == 1u) return VS_E8Q_MR_OK;

    if ((dim & (dim - 1u)) == 0u) {
        vs_e8q_fwht_pow2_inplace_f32(vec, dim);
        return VS_E8Q_MR_OK;
    }

    /* Non-power-of-two exact orthogonal 2-pass dyadic block FWHT (e.g. 768 = 512+256) */
    size_t off = 0u;
    while (off < dim) {
        size_t blk = vs_e8q_highest_pow2_le(dim - off);
        vs_e8q_fwht_pow2_inplace_f32(vec + off, blk);
        off += blk;
    }
    size_t end = dim;
    while (end > 0u) {
        size_t blk = vs_e8q_highest_pow2_le(end);
        vs_e8q_fwht_pow2_inplace_f32(vec + (end - blk), blk);
        end -= blk;
    }
    return VS_E8Q_MR_OK;
}

static inline uint64_t vs_e8q_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void vs_e8q_apply_rademacher_f32(float *vec, size_t dim, uint64_t *st) {
    uint64_t bits = 0ULL;
    for (size_t i = 0u; i < dim; ++i) {
        if ((i & 63u) == 0u) bits = vs_e8q_splitmix64(st);
        if ((bits >> (i & 63u)) & 1ULL) {
            vec[i] = -vec[i];
        }
    }
}

/* Orthogonal Randomized Hadamard Transform (RHT):
 *   - For power-of-two dim: vec <- H_dim * D1 * vec
 *   - For non-power-of-two dim (e.g. 768 = 512 + 256):
 *       vec <- Q_backward * D2 * Q_forward * D1 * vec
 *     where D1, D2 are independent deterministic Rademacher (+/-1) diagonals
 *     and Q_forward, Q_backward are maximal dyadic block-Hadamard transforms.
 * Preserves inner products and Euclidean norms identically (`<R x, R y> == <x, y>`)
 * while preventing phase recombination and spreading heavy-tailed / anisotropic
 * outlier channels uniformly across all 8D E8Q blocks! */
static inline int vs_e8q_rht_inplace_f32(float *vec, size_t dim, uint64_t seed) {
    if (!vec) return VS_E8Q_MR_ERR_NULL;
    if (dim == 0u) return VS_E8Q_MR_ERR_DIM;
    if (dim == 1u) return VS_E8Q_MR_OK;
    uint64_t st = seed ? seed : 0x517cc1b727220a95ULL;
    vs_e8q_apply_rademacher_f32(vec, dim, &st);
    if ((dim & (dim - 1u)) == 0u) {
        vs_e8q_fwht_pow2_inplace_f32(vec, dim);
        return VS_E8Q_MR_OK;
    }
    size_t off = 0u;
    while (off < dim) {
        size_t blk = vs_e8q_highest_pow2_le(dim - off);
        vs_e8q_fwht_pow2_inplace_f32(vec + off, blk);
        off += blk;
    }
    vs_e8q_apply_rademacher_f32(vec, dim, &st);
    size_t end = dim;
    while (end > 0u) {
        size_t blk = vs_e8q_highest_pow2_le(end);
        vs_e8q_fwht_pow2_inplace_f32(vec + (end - blk), blk);
        end -= blk;
    }
    return VS_E8Q_MR_OK;
}

/* ============================================================================
 * Authentic E8Q C_FS (256 Unified 4-Support Unit Codewords in R^8) Encoder &
 * Query Float LUT Builder (Matches Paper Fig. 4(c) Layout Bit-for-Bit)
 *
 * Paper Byte: [f0(7) | d0(6) | r(5) | g0(4) | g1(3) | k(2) | d1(1) | f1(0)]
 *   - g in {0..3} selects one of 4 disjoint partitions of {0..7} into
 *     2 left pairs P[g][r] (r in {0,1}) and 2 right pairs Q[g][k] (k in {0,1}).
 *   - idx0 = (c >> 3) & 0xF = [d0 | r | g0 | g1] indexes LUT0[16].
 *   - idx1 = (c >> 1) & 0xF = [g0 | g1 | k | d1] indexes LUT1[16].
 *   - f0 flips LUT0 sign; f1 flips LUT1 sign.
 * ============================================================================ */

static inline uint8_t vs_e8q_cfs_encode_block8(const float x[8]) {
    static const uint8_t P[4][2][2] = {
        { {0u, 2u}, {1u, 4u} },
        { {0u, 4u}, {1u, 2u} },
        { {0u, 1u}, {5u, 6u} },
        { {0u, 1u}, {4u, 7u} }
    };
    static const uint8_t Q[4][2][2] = {
        { {3u, 5u}, {6u, 7u} },
        { {3u, 6u}, {5u, 7u} },
        { {3u, 7u}, {2u, 4u} },
        { {2u, 3u}, {5u, 6u} }
    };

    float ax[8];
    for (int i = 0; i < 8; ++i) ax[i] = fabsf(x[i]);

    float best_score = -1.0f;
    uint32_t best_g = 0u, best_r = 0u, best_k = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
        float lp0 = ax[P[g][0][0]] + ax[P[g][0][1]];
        float lp1 = ax[P[g][1][0]] + ax[P[g][1][1]];
        uint32_t r = (lp1 > lp0) ? 1u : 0u;
        float best_l = (r == 1u) ? lp1 : lp0;

        float rp0 = ax[Q[g][0][0]] + ax[Q[g][0][1]];
        float rp1 = ax[Q[g][1][0]] + ax[Q[g][1][1]];
        uint32_t k = (rp1 > rp0) ? 1u : 0u;
        float best_r_val = (k == 1u) ? rp1 : rp0;

        float score = best_l + best_r_val;
        if (score > best_score) {
            best_score = score;
            best_g = g;
            best_r = r;
            best_k = k;
        }
    }

    float l0 = x[P[best_g][best_r][0]];
    float l1 = x[P[best_g][best_r][1]];
    float r0 = x[Q[best_g][best_k][0]];
    float r1 = x[Q[best_g][best_k][1]];

    uint32_t f0 = (l0 < 0.0f) ? 1u : 0u;
    uint32_t d0 = ((l0 < 0.0f) != (l1 < 0.0f)) ? 1u : 0u;
    uint32_t f1 = (r0 < 0.0f) ? 1u : 0u;
    uint32_t d1 = ((r0 < 0.0f) != (r1 < 0.0f)) ? 1u : 0u;

    return (uint8_t)((f0 << 7) | (d0 << 6) | (best_r << 5) |
                     (best_g << 3) | (best_k << 2) | (d1 << 1) | f1);
}

static inline void vs_e8q_cfs_build_flut_block8(const float q[8], float flut0[16], float flut1[16]) {
    static const uint8_t P[4][2][2] = {
        { {0u, 2u}, {1u, 4u} },
        { {0u, 4u}, {1u, 2u} },
        { {0u, 1u}, {5u, 6u} },
        { {0u, 1u}, {4u, 7u} }
    };
    static const uint8_t Q[4][2][2] = {
        { {3u, 5u}, {6u, 7u} },
        { {3u, 6u}, {5u, 7u} },
        { {3u, 7u}, {2u, 4u} },
        { {2u, 3u}, {5u, 6u} }
    };

    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t r = 0u; r < 2u; ++r) {
            float qa = q[P[g][r][0]];
            float qb = q[P[g][r][1]];
            uint32_t idx_pos = (0u << 3) | (r << 2) | g;
            uint32_t idx_neg = (1u << 3) | (r << 2) | g;
            flut0[idx_pos] = 0.5f * (qa + qb);
            flut0[idx_neg] = 0.5f * (qa - qb);
        }
        for (uint32_t k = 0u; k < 2u; ++k) {
            float qa = q[Q[g][k][0]];
            float qb = q[Q[g][k][1]];
            uint32_t idx_pos = (g << 2) | (k << 1) | 0u;
            uint32_t idx_neg = (g << 2) | (k << 1) | 1u;
            flut1[idx_pos] = 0.5f * (qa + qb);
            flut1[idx_neg] = 0.5f * (qa - qb);
        }
    }
}

/* Encode a `dim`-D vector (`dim = 8 * L`) into `L` paper-layout C_FS code bytes. */
static inline int vs_e8q_cfs_encode_vec(const float *vec, size_t dim, uint8_t *out_codes_paper) {
    if (!vec || !out_codes_paper) return VS_E8Q_MR_ERR_NULL;
    if (dim == 0u || (dim & 7u) != 0u) return VS_E8Q_MR_ERR_DIM;
    size_t L = dim >> 3;
    for (size_t l = 0u; l < L; ++l) {
        out_codes_paper[l] = vs_e8q_cfs_encode_block8(vec + l * 8u);
    }
    return VS_E8Q_MR_OK;
}

/* Build float query LUTs `flut0[L*16]` and `flut1[L*16]` for a `dim = 8*L` query vector. */
static inline int vs_e8q_cfs_build_flut(
    const float *query, size_t dim, float *flut0, float *flut1
) {
    if (!query || !flut0 || !flut1) return VS_E8Q_MR_ERR_NULL;
    if (dim == 0u || (dim & 7u) != 0u) return VS_E8Q_MR_ERR_DIM;
    size_t L = dim >> 3;
    for (size_t l = 0u; l < L; ++l) {
        vs_e8q_cfs_build_flut_block8(query + l * 8u, flut0 + l * 16u, flut1 + l * 16u);
    }
    return VS_E8Q_MR_OK;
}

/* ============================================================================
 * Bit-Packing Bijection: Paper Fig. 4(c) <-> Port-0-Opt Layout
 *   Paper:     [f0(7) | d0(6) | r(5) | g0(4) | g1(3) | k(2) | d1(1) | f1(0)]
 *   Port0-Opt: [f0(7) | f1(6) | d0(5) | r(4) | g0(3) | g1(2) | k(1) | d1(0)]
 * ============================================================================ */

static inline uint8_t vs_e8q_pack_byte_port0_opt(uint8_t c) {
    return (uint8_t)((c & 0x80u) | ((c & 0x01u) << 6) | ((c >> 1) & 0x3Fu));
}

static inline uint8_t vs_e8q_unpack_byte_port0_opt(uint8_t c) {
    return (uint8_t)((c & 0x80u) | ((c & 0x3Fu) << 1) | ((c >> 6) & 0x01u));
}

static inline int vs_e8q_pack_port0_opt(
    const uint8_t *codes_paper, uint8_t *codes_opt, size_t n_bytes
) {
    if (!codes_paper || !codes_opt) return VS_E8Q_MR_ERR_NULL;
    for (size_t i = 0u; i < n_bytes; ++i) {
        codes_opt[i] = vs_e8q_pack_byte_port0_opt(codes_paper[i]);
    }
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_unpack_port0_opt(
    const uint8_t *codes_opt, uint8_t *codes_paper, size_t n_bytes
) {
    if (!codes_opt || !codes_paper) return VS_E8Q_MR_ERR_NULL;
    for (size_t i = 0u; i < n_bytes; ++i) {
        codes_paper[i] = vs_e8q_unpack_byte_port0_opt(codes_opt[i]);
    }
    return VS_E8Q_MR_OK;
}

/* ============================================================================
 * LUT Builders (Mid-Rise uint8 + Fair Signed int8/int7 Baselines)
 * ============================================================================ */

static inline int vs_e8q_build_midrise_lut(
    const float *flut0, const float *flut1, size_t L,
    uint8_t *ulut0, uint8_t *ulut1, float *out_scale
) {
    if (!flut0 || !flut1 || !ulut0 || !ulut1 || !out_scale) return VS_E8Q_MR_ERR_NULL;
    if (L == 0u || L > (size_t)VS_E8Q_MR_MAX_BLOCKS) return VS_E8Q_MR_ERR_DIM;
    size_t n = L * 16u;
    float max_abs = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
        float a = flut0[i];
        float b = flut1[i];
        if (!vs_e8q_mr_is_finite_f(a) || !vs_e8q_mr_is_finite_f(b)) return VS_E8Q_MR_ERR_NAN;
        if (fabsf(a) > max_abs) max_abs = fabsf(a);
        if (fabsf(b) > max_abs) max_abs = fabsf(b);
    }
    float scale = max_abs / 127.5f;
    if (scale == 0.0f || !isfinite(scale)) {
        for (size_t i = 0u; i < n; ++i) {
            ulut0[i] = 128u;
            ulut1[i] = 128u;
        }
        *out_scale = 0.0f;
        return VS_E8Q_MR_OK;
    }
    for (size_t i = 0u; i < n; ++i) {
        int q0 = (int)floorf(128.0f + flut0[i] / scale);
        int q1 = (int)floorf(128.0f + flut1[i] / scale);
        if (q0 < 0) q0 = 0; else if (q0 > 255) q0 = 255;
        if (q1 < 0) q1 = 0; else if (q1 > 255) q1 = 255;
        ulut0[i] = (uint8_t)q0;
        ulut1[i] = (uint8_t)q1;
    }
    *out_scale = scale;
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_build_signed_lut_safe(
    const float *flut0, const float *flut1, size_t L,
    int8_t *slut0, int8_t *slut1, float *out_scale
) {
    if (!flut0 || !flut1 || !slut0 || !slut1 || !out_scale) return VS_E8Q_MR_ERR_NULL;
    if (L == 0u || L > (size_t)VS_E8Q_MR_MAX_BLOCKS) return VS_E8Q_MR_ERR_DIM;
    size_t n = L * 16u;
    float max_abs = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
        float a = flut0[i], b = flut1[i];
        if (!vs_e8q_mr_is_finite_f(a) || !vs_e8q_mr_is_finite_f(b)) return VS_E8Q_MR_ERR_NAN;
        if (fabsf(a) > max_abs) max_abs = fabsf(a);
        if (fabsf(b) > max_abs) max_abs = fabsf(b);
    }
    float scale = max_abs / 127.0f;
    if (scale == 0.0f || !isfinite(scale)) {
        for (size_t i = 0u; i < n; ++i) { slut0[i] = 0; slut1[i] = 0; }
        *out_scale = 0.0f;
        return VS_E8Q_MR_OK;
    }
    for (size_t i = 0u; i < n; ++i) {
        long q0 = lrintf(flut0[i] / scale);
        long q1 = lrintf(flut1[i] / scale);
        if (q0 < -127L) q0 = -127L; else if (q0 > 127L) q0 = 127L;
        if (q1 < -127L) q1 = -127L; else if (q1 > 127L) q1 = 127L;
        slut0[i] = (int8_t)q0;
        slut1[i] = (int8_t)q1;
    }
    *out_scale = scale;
    return VS_E8Q_MR_OK;
}

static inline double vs_e8q_decode_vpavgb_score(uint32_t raw, size_t L, double scale) {
    return (2.0 * (double)raw - 255.5 * (double)L) * scale;
}

static inline double vs_e8q_decode_exact8_score(uint32_t raw, size_t L, double scale) {
    return ((double)raw - 255.0 * (double)L) * scale;
}

static inline double vs_e8q_decode_signed_score(int32_t raw, double scale) {
    return (double)raw * scale;
}

/* ============================================================================
 * Portable ISO C99 Scalar Reference Implementations
 * ============================================================================ */

static inline int vs_e8q_scan_midrise_vpavgb_dropin_scalar(
    const uint8_t *codes, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    int rc = vs_e8q_mr_check_scan_args(codes, lut0, lut1, out_scores, n_batches, L);
    if (rc != VS_E8Q_MR_OK) return rc;

    for (size_t b = 0u; b < n_batches; ++b) {
        uint32_t acc[32];
        const uint8_t *cb = codes + b * L * 32u;
        for (size_t v = 0u; v < 32u; ++v) acc[v] = 0u;
        for (size_t l = 0u; l < L; ++l) {
            const uint8_t *t0 = lut0 + l * 16u;
            const uint8_t *t1 = lut1 + l * 16u;
            const uint8_t *cl = cb + l * 32u;
            for (size_t v = 0u; v < 32u; ++v) {
                uint8_t c  = cl[v];
                uint8_t m0 = (c & 0x80u) ? 0xFFu : 0x00u;
                uint8_t m1 = (c & 0x01u) ? 0xFFu : 0x00u;
                uint32_t v0 = (uint32_t)(t0[(c >> 3) & 0x0Fu] ^ m0);
                uint32_t v1 = (uint32_t)(t1[(c >> 1) & 0x0Fu] ^ m1);
                acc[v] += (v0 + v1 + 1u) >> 1;
            }
        }
        for (size_t v = 0u; v < 32u; ++v) out_scores[b * 32u + v] = acc[v];
    }
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_scan_midrise_vpavgb_opt_scalar(
    const uint8_t *codes_opt, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    int rc = vs_e8q_mr_check_scan_args(codes_opt, lut0, lut1, out_scores, n_batches, L);
    if (rc != VS_E8Q_MR_OK) return rc;

    for (size_t b = 0u; b < n_batches; ++b) {
        uint32_t acc[32];
        const uint8_t *cb = codes_opt + b * L * 32u;
        for (size_t v = 0u; v < 32u; ++v) acc[v] = 0u;
        for (size_t l = 0u; l < L; ++l) {
            const uint8_t *t0 = lut0 + l * 16u;
            const uint8_t *t1 = lut1 + l * 16u;
            const uint8_t *cl = cb + l * 32u;
            for (size_t v = 0u; v < 32u; ++v) {
                uint8_t c  = cl[v];
                uint8_t m0 = (c & 0x80u) ? 0xFFu : 0x00u;
                uint8_t m1 = (c & 0x40u) ? 0xFFu : 0x00u;
                uint32_t v0 = (uint32_t)(t0[(c >> 2) & 0x0Fu] ^ m0);
                uint32_t v1 = (uint32_t)(t1[c & 0x0Fu] ^ m1);
                acc[v] += (v0 + v1 + 1u) >> 1;
            }
        }
        for (size_t v = 0u; v < 32u; ++v) out_scores[b * 32u + v] = acc[v];
    }
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_scan_midrise_exact8_scalar(
    const uint8_t *codes_opt, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    int rc = vs_e8q_mr_check_scan_args(codes_opt, lut0, lut1, out_scores, n_batches, L);
    if (rc != VS_E8Q_MR_OK) return rc;

    for (size_t b = 0u; b < n_batches; ++b) {
        uint32_t acc[32];
        const uint8_t *cb = codes_opt + b * L * 32u;
        for (size_t v = 0u; v < 32u; ++v) acc[v] = 0u;
        for (size_t l = 0u; l < L; ++l) {
            const uint8_t *t0 = lut0 + l * 16u;
            const uint8_t *t1 = lut1 + l * 16u;
            const uint8_t *cl = cb + l * 32u;
            for (size_t v = 0u; v < 32u; ++v) {
                uint8_t c  = cl[v];
                uint8_t m0 = (c & 0x80u) ? 0xFFu : 0x00u;
                uint8_t m1 = (c & 0x40u) ? 0xFFu : 0x00u;
                uint32_t v0 = (uint32_t)(t0[(c >> 2) & 0x0Fu] ^ m0);
                uint32_t v1 = (uint32_t)(t1[c & 0x0Fu] ^ m1);
                acc[v] += v0 + v1;
            }
        }
        for (size_t v = 0u; v < 32u; ++v) out_scores[b * 32u + v] = acc[v];
    }
    return VS_E8Q_MR_OK;
}

/* ============================================================================
 * AVX2 Fast-Path Kernels (Canonical out[b*32 + v], Zero Overflow for All L)
 * ============================================================================ */

#if defined(__AVX2__)

static inline void vs_e8q_mr_flush_u16_eo_to_u32(
    __m256i ae, __m256i ao, __m256i *a0, __m256i *a1, __m256i *a2, __m256i *a3
) {
    __m256i u_lo = _mm256_unpacklo_epi16(ae, ao);
    __m256i u_hi = _mm256_unpackhi_epi16(ae, ao);
    *a0 = _mm256_add_epi32(*a0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_lo)));
    *a1 = _mm256_add_epi32(*a1, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_hi)));
    *a2 = _mm256_add_epi32(*a2, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_lo, 1)));
    *a3 = _mm256_add_epi32(*a3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_hi, 1)));
}

static inline void vs_e8q_mr_store_u16_eo_to_u32(__m256i ae, __m256i ao, uint32_t *dst) {
    __m256i u_lo = _mm256_unpacklo_epi16(ae, ao);
    __m256i u_hi = _mm256_unpackhi_epi16(ae, ao);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 0u),  _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_lo)));
    _mm256_storeu_si256((__m256i *)(void *)(dst + 8u),  _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_hi)));
    _mm256_storeu_si256((__m256i *)(void *)(dst + 16u), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_lo, 1)));
    _mm256_storeu_si256((__m256i *)(void *)(dst + 24u), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_hi, 1)));
}

static inline int vs_e8q_scan_midrise_vpavgb_dropin(
    const uint8_t *codes, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    const __m256i mask0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask00ff = _mm256_set1_epi16(0x00FF);
    const __m256i zero     = _mm256_setzero_si256();
    int rc = vs_e8q_mr_check_scan_args(codes, lut0, lut1, out_scores, n_batches, L);
    if (rc != VS_E8Q_MR_OK) return rc;

    if (L <= (size_t)VS_E8Q_MR_VPAVGB_U16_MAX_L) {
        for (size_t b = 0u; b < n_batches; ++b) {
            __m256i ae = zero, ao = zero;
            const uint8_t *cb = codes + b * L * 32u;
            for (size_t l = 0u; l < L; ++l) {
                __m256i c  = _mm256_loadu_si256((const __m256i *)(const void *)(cb + l * 32u));
                __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut0 + l * 16u)));
                __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut1 + l * 16u)));
                __m256i v0 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(c, 3), mask0f)),
                    _mm256_cmpgt_epi8(zero, c));
                __m256i v1 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(_mm256_srli_epi16(c, 1), mask0f)),
                    _mm256_cmpgt_epi8(zero, _mm256_slli_epi16(c, 7)));
                __m256i avg = _mm256_avg_epu8(v0, v1);
                ae = _mm256_add_epi16(ae, _mm256_and_si256(avg, mask00ff));
                ao = _mm256_add_epi16(ao, _mm256_srli_epi16(avg, 8));
            }
            vs_e8q_mr_store_u16_eo_to_u32(ae, ao, out_scores + b * 32u);
        }
    } else {
        for (size_t b = 0u; b < n_batches; ++b) {
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            const uint8_t *cb = codes + b * L * 32u;
            size_t l = 0u;
            while (l < L) {
                size_t end = l + (size_t)VS_E8Q_MR_VPAVGB_U16_MAX_L;
                __m256i ae = zero, ao = zero;
                if (end > L) end = L;
                for (; l < end; ++l) {
                    __m256i c  = _mm256_loadu_si256((const __m256i *)(const void *)(cb + l * 32u));
                    __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut0 + l * 16u)));
                    __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut1 + l * 16u)));
                    __m256i v0 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(c, 3), mask0f)),
                        _mm256_cmpgt_epi8(zero, c));
                    __m256i v1 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t1, _mm256_and_si256(_mm256_srli_epi16(c, 1), mask0f)),
                        _mm256_cmpgt_epi8(zero, _mm256_slli_epi16(c, 7)));
                    __m256i avg = _mm256_avg_epu8(v0, v1);
                    ae = _mm256_add_epi16(ae, _mm256_and_si256(avg, mask00ff));
                    ao = _mm256_add_epi16(ao, _mm256_srli_epi16(avg, 8));
                }
                vs_e8q_mr_flush_u16_eo_to_u32(ae, ao, &a0, &a1, &a2, &a3);
            }
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 0u),  a0);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 8u),  a1);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 16u), a2);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 24u), a3);
        }
    }
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_scan_midrise_vpavgb_opt(
    const uint8_t *codes_opt, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    const __m256i mask0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask00ff = _mm256_set1_epi16(0x00FF);
    const __m256i zero     = _mm256_setzero_si256();
    int rc = vs_e8q_mr_check_scan_args(codes_opt, lut0, lut1, out_scores, n_batches, L);
    if (rc != VS_E8Q_MR_OK) return rc;

    if (L <= (size_t)VS_E8Q_MR_VPAVGB_U16_MAX_L) {
        for (size_t b = 0u; b < n_batches; ++b) {
            __m256i ae = zero, ao = zero;
            const uint8_t *cb = codes_opt + b * L * 32u;
            for (size_t l = 0u; l < L; ++l) {
                __m256i c  = _mm256_loadu_si256((const __m256i *)(const void *)(cb + l * 32u));
                __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut0 + l * 16u)));
                __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut1 + l * 16u)));
                __m256i v0 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(c, 2), mask0f)),
                    _mm256_cmpgt_epi8(zero, c));
                __m256i v1 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(c, mask0f)),
                    _mm256_cmpgt_epi8(zero, _mm256_add_epi8(c, c)));
                __m256i avg = _mm256_avg_epu8(v0, v1);
                ae = _mm256_add_epi16(ae, _mm256_and_si256(avg, mask00ff));
                ao = _mm256_add_epi16(ao, _mm256_srli_epi16(avg, 8));
            }
            vs_e8q_mr_store_u16_eo_to_u32(ae, ao, out_scores + b * 32u);
        }
    } else {
        for (size_t b = 0u; b < n_batches; ++b) {
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            const uint8_t *cb = codes_opt + b * L * 32u;
            size_t l = 0u;
            while (l < L) {
                size_t end = l + (size_t)VS_E8Q_MR_VPAVGB_U16_MAX_L;
                __m256i ae = zero, ao = zero;
                if (end > L) end = L;
                for (; l < end; ++l) {
                    __m256i c  = _mm256_loadu_si256((const __m256i *)(const void *)(cb + l * 32u));
                    __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut0 + l * 16u)));
                    __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut1 + l * 16u)));
                    __m256i v0 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(c, 2), mask0f)),
                        _mm256_cmpgt_epi8(zero, c));
                    __m256i v1 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t1, _mm256_and_si256(c, mask0f)),
                        _mm256_cmpgt_epi8(zero, _mm256_add_epi8(c, c)));
                    __m256i avg = _mm256_avg_epu8(v0, v1);
                    ae = _mm256_add_epi16(ae, _mm256_and_si256(avg, mask00ff));
                    ao = _mm256_add_epi16(ao, _mm256_srli_epi16(avg, 8));
                }
                vs_e8q_mr_flush_u16_eo_to_u32(ae, ao, &a0, &a1, &a2, &a3);
            }
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 0u),  a0);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 8u),  a1);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 16u), a2);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 24u), a3);
        }
    }
    return VS_E8Q_MR_OK;
}

static inline int vs_e8q_scan_midrise_exact8(
    const uint8_t *codes_opt, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    const __m256i mask0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask00ff = _mm256_set1_epi16(0x00FF);
    const __m256i zero     = _mm256_setzero_si256();
    int rc = vs_e8q_mr_check_scan_args(codes_opt, lut0, lut1, out_scores, n_batches, L);
    if (rc != VS_E8Q_MR_OK) return rc;

    if (L <= (size_t)VS_E8Q_MR_EXACT8_U16_MAX_L) {
        for (size_t b = 0u; b < n_batches; ++b) {
            __m256i ae = zero, ao = zero;
            const uint8_t *cb = codes_opt + b * L * 32u;
            for (size_t l = 0u; l < L; ++l) {
                __m256i c  = _mm256_loadu_si256((const __m256i *)(const void *)(cb + l * 32u));
                __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut0 + l * 16u)));
                __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut1 + l * 16u)));
                __m256i v0 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(c, 2), mask0f)),
                    _mm256_cmpgt_epi8(zero, c));
                __m256i v1 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(c, mask0f)),
                    _mm256_cmpgt_epi8(zero, _mm256_add_epi8(c, c)));
                ae = _mm256_add_epi16(ae, _mm256_and_si256(v0, mask00ff));
                ao = _mm256_add_epi16(ao, _mm256_srli_epi16(v0, 8));
                ae = _mm256_add_epi16(ae, _mm256_and_si256(v1, mask00ff));
                ao = _mm256_add_epi16(ao, _mm256_srli_epi16(v1, 8));
            }
            vs_e8q_mr_store_u16_eo_to_u32(ae, ao, out_scores + b * 32u);
        }
    } else {
        for (size_t b = 0u; b < n_batches; ++b) {
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            const uint8_t *cb = codes_opt + b * L * 32u;
            size_t l = 0u;
            while (l < L) {
                size_t end = l + (size_t)VS_E8Q_MR_EXACT8_U16_MAX_L;
                __m256i ae = zero, ao = zero;
                if (end > L) end = L;
                for (; l < end; ++l) {
                    __m256i c  = _mm256_loadu_si256((const __m256i *)(const void *)(cb + l * 32u));
                    __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut0 + l * 16u)));
                    __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(lut1 + l * 16u)));
                    __m256i v0 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(c, 2), mask0f)),
                        _mm256_cmpgt_epi8(zero, c));
                    __m256i v1 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t1, _mm256_and_si256(c, mask0f)),
                        _mm256_cmpgt_epi8(zero, _mm256_add_epi8(c, c)));
                    ae = _mm256_add_epi16(ae, _mm256_and_si256(v0, mask00ff));
                    ao = _mm256_add_epi16(ao, _mm256_srli_epi16(v0, 8));
                    ae = _mm256_add_epi16(ae, _mm256_and_si256(v1, mask00ff));
                    ao = _mm256_add_epi16(ao, _mm256_srli_epi16(v1, 8));
                }
                vs_e8q_mr_flush_u16_eo_to_u32(ae, ao, &a0, &a1, &a2, &a3);
            }
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 0u),  a0);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 8u),  a1);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 16u), a2);
            _mm256_storeu_si256((__m256i *)(void *)(out_scores + b * 32u + 24u), a3);
        }
    }
    return VS_E8Q_MR_OK;
}

#else

static inline int vs_e8q_scan_midrise_vpavgb_dropin(
    const uint8_t *codes, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    return vs_e8q_scan_midrise_vpavgb_dropin_scalar(codes, lut0, lut1, n_batches, L, out_scores);
}

static inline int vs_e8q_scan_midrise_vpavgb_opt(
    const uint8_t *codes_opt, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    return vs_e8q_scan_midrise_vpavgb_opt_scalar(codes_opt, lut0, lut1, n_batches, L, out_scores);
}

static inline int vs_e8q_scan_midrise_exact8(
    const uint8_t *codes_opt, const uint8_t *lut0, const uint8_t *lut1,
    size_t n_batches, size_t L, uint32_t *out_scores
) {
    return vs_e8q_scan_midrise_exact8_scalar(codes_opt, lut0, lut1, n_batches, L, out_scores);
}

#endif /* __AVX2__ */

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_E8Q_MIDRISE_AVX2_H */
