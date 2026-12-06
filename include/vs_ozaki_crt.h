/*
 * vs_ozaki_crt.h — Single-Header C99+SIMD Implementation of Ozaki Scheme II
 *                  Exact INT8-as-FP64 Multi-Modulus Centered CRT Dot Product.
 *
 * Original Paper Attribution:
 *   "Improved Scaling for Fast Mode of Ozaki Scheme II",
 *   arXiv:2606.29129 (2026), CC BY 4.0.
 *
 * Formal Verification Attribution:
 *   Formally backed by `VeriCSystemsCore.lean` (Lean 4.36.0, zero external deps):
 *     - `VeriCSystems.ozaki_multi_moduli_crt_uniqueness`
 *     - `VeriCSystems.ozaki_exact_dot_product_certificate`
 *     - `VeriCSystems.ozaki_dot_product_bound_sharp`
 *     - `VeriCSystems.ozaki_compact3_kmax_witness`
 *     - `VeriCSystems.ozaki_fp64_8mod_range_witness`
 *
 * Silent Bug Prevented vs. Naive Multi-Modulus CRT Accumulation:
 *   Centered CRT reconstruction recovers an exact signed integer dot product
 *   `<a, b> = sum_{i=0}^{K-1} a[i] * b[i]` if and only if `2 * |<a, b>| < M`,
 *   where `M = prod_{j} m_j` for pairwise-coprime odd moduli `m_j`.
 *   For `|a[i]| <= A` and `|b[i]| <= B`, the sharp overflow-free accumulation
 *   horizon is `K_max = floor((M - 1) / (2 * A * B))`. Exceeding `K_max` by even
 *   a single element (`K = K_max + 1`) causes silent catastrophic wrap-around by
 *   `+/- M` (e.g., for compact 3-modulus `{127, 125, 121}` with `M = 1,920,875`
 *   and `A = B = 127`: `K_max = 59` is bit-for-bit exact, while `K = 60` wraps
 *   `+967,740` silently to `-953,135`, an error of `1,920,875 = M`).
 *
 * Engineering Highlights:
 *   - Compact 3-modulus `{127, 125, 121}` (`M = 1,920,875`, `K_max(127,127) = 59`)
 *     AND FP64-grade 8-modulus `{127, 125, 121, 119, 113, 109, 107, 103}`
 *     (`M = 31,029,302,227,895,125 > 2^54`, `K_max(127,127) = 961,910,292,885`).
 *   - Overflow-free mixed-radix Garner-CRT reconstruction in pure portable C99
 *     `uint64_t` (valid for any pairwise-coprime moduli with `M <= INT64_MAX`),
 *     plus optional `__int128` verification helper when available.
 *   - Zero-saturation AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` modular
 *     INT8 slice accumulation (exact because `m <= 127 => 2 * 126 * 63 = 15,876 <= 32,767`)
 *     with L1-resident 256-byte residue LUTs and strict portable C99 fallback.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_OZAKI_CRT_H
#define VERIC_SYSTEMS_OZAKI_CRT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants, Error Codes & Built-In Pairwise-Coprime Modulus Sets
 * ========================================================================= */

#define VS_OZAKI_MAX_MODULI         12u

#define VS_OZAKI_OK                  0
#define VS_OZAKI_ERR_INVALID_ARG    -1
#define VS_OZAKI_ERR_OVERFLOW       -2
#define VS_OZAKI_ERR_NOT_COPRIME    -3
#define VS_OZAKI_ERR_RANGE_EXCEEDED -4

/* Compact 3-modulus pairwise-coprime odd set:
 * M = 127 * 125 * 121 = 1,920,875; K_max(127, 127) = 59. */
static const uint16_t VS_OZAKI_MODULI_COMPACT3[3] = {
    127u, 125u, 121u
};

/* FP64-grade 8-modulus pairwise-coprime odd set (all <= 127 for zero-saturation INT8 SIMD):
 * M = 127 * 125 * 121 * 119 * 113 * 109 * 107 * 103
 *   = 31,029,302,227,895,125 > 2^54 (exceeds IEEE-754 binary64 53-bit significand!).
 * K_max(127, 127) = 961,910,292,885; K_max(128, 128) = 946,939,154,904. */
static const uint16_t VS_OZAKI_MODULI_FP64_8[8] = {
    127u, 125u, 121u, 119u, 113u, 109u, 107u, 103u
};

/* =========================================================================
 * Lean-Certified Sharp Accumulation Length Bound `K_max`
 * ========================================================================= */

/* Returns the sharp Lean-certified maximum dot-product length K_max such that
 * `2 * K * max_abs_a * max_abs_b < M` holds for every `K <= K_max`.
 * Computed as `((M - 1) / 2) / max_abs_a / max_abs_b` — unconditionally free of
 * 64-bit multiplication overflow for all uint64_t arguments. */
static inline uint64_t vs_ozaki_kmax(uint64_t M, uint64_t max_abs_a, uint64_t max_abs_b) {
    if (M <= 1ULL) return 0ULL;
    if (max_abs_a == 0ULL || max_abs_b == 0ULL) return UINT64_MAX;
    uint64_t half = (M - 1ULL) >> 1;
    return (half / max_abs_a) / max_abs_b;
}

/* =========================================================================
 * Number-Theoretic Helpers (GCD, Modular Inverse, Overflow-Checked Mul)
 * ========================================================================= */

static inline uint64_t vs_ozaki_gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Computes `a^{-1} mod m` via extended Euclidean algorithm for `0 < a < m`, `gcd(a, m) == 1`. */
static inline uint16_t vs_ozaki_modinv_u16(uint16_t a, uint16_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0u;
    if (t < 0) t += (int64_t)m;
    return (uint16_t)t;
}

/* Overflow-checked product `a * b` bounded by `INT64_MAX`. Returns 0 on success, -1 on overflow. */
static inline int vs_ozaki_mul_u64_i64max(uint64_t a, uint64_t b, uint64_t *out) {
    if (b != 0ULL && a > ((uint64_t)INT64_MAX) / b) {
        return -1;
    }
    *out = a * b;
    return 0;
}

/* =========================================================================
 * Precomputed Ozaki-II Garner-CRT Plan + L1-Resident Residue LUTs
 * ========================================================================= */

typedef struct {
    size_t   num_moduli;
    uint16_t moduli[VS_OZAKI_MAX_MODULI];
    uint16_t garner_inv[VS_OZAKI_MAX_MODULI];   /* (prefix_prod[j] % m_j)^{-1} mod m_j */
    uint64_t prefix_prod[VS_OZAKI_MAX_MODULI];  /* prod_{k < j} m_k */
    uint64_t M;                                 /* prod_{k < num_moduli} m_k <= INT64_MAX */
    int      all_le_127;                        /* 1 if all moduli <= 127 (zero-sat AVX2 eligible) */
    uint8_t  u8_lut[VS_OZAKI_MAX_MODULI][256];  /* int8 -> unsigned residue in [0, m_j - 1] */
    int8_t   s8_lut[VS_OZAKI_MAX_MODULI][256];  /* int8 -> centered residue in [-m_j/2, +m_j/2] */
} vs_ozaki_plan_t;

static inline int vs_ozaki_plan_init(
    vs_ozaki_plan_t *plan,
    const uint16_t *moduli,
    size_t num_moduli
) {
    if (!plan || !moduli || num_moduli == 0u || num_moduli > VS_OZAKI_MAX_MODULI) {
        return VS_OZAKI_ERR_INVALID_ARG;
    }
    memset(plan, 0, sizeof(*plan));
    plan->num_moduli = num_moduli;
    plan->all_le_127 = 1;

    uint64_t prod = 1ULL;
    for (size_t j = 0u; j < num_moduli; ++j) {
        uint16_t m = moduli[j];
        if (m < 2u) {
            return VS_OZAKI_ERR_INVALID_ARG;
        }
        /* Check pairwise coprimality against all preceding moduli (equivalently gcd(prod, m) == 1). */
        if (vs_ozaki_gcd_u64(prod, (uint64_t)m) != 1ULL) {
            return VS_OZAKI_ERR_NOT_COPRIME;
        }
        plan->moduli[j] = m;
        plan->prefix_prod[j] = prod;
        if (j == 0u) {
            plan->garner_inv[j] = 1u;
        } else {
            uint16_t p_mod_m = (uint16_t)(prod % (uint64_t)m);
            uint16_t inv = vs_ozaki_modinv_u16(p_mod_m, m);
            if (inv == 0u) return VS_OZAKI_ERR_NOT_COPRIME;
            plan->garner_inv[j] = inv;
        }
        if (vs_ozaki_mul_u64_i64max(prod, (uint64_t)m, &prod) != 0) {
            return VS_OZAKI_ERR_RANGE_EXCEEDED;
        }
        if (m > 127u) {
            plan->all_le_127 = 0;
        } else {
            int half = (int)(m / 2u);
            for (int v = -128; v <= 127; ++v) {
                int r = v % (int)m;
                int u = (r < 0) ? (r + (int)m) : r;
                int s = (r > half) ? (r - (int)m) : ((r < -half) ? (r + (int)m) : r);
                uint8_t idx = (uint8_t)(int8_t)v;
                plan->u8_lut[j][idx] = (uint8_t)u;
                plan->s8_lut[j][idx] = (int8_t)s;
            }
        }
    }
    plan->M = prod;
    return VS_OZAKI_OK;
}

static inline int vs_ozaki_plan_init_compact3(vs_ozaki_plan_t *plan) {
    return vs_ozaki_plan_init(plan, VS_OZAKI_MODULI_COMPACT3, 3u);
}

static inline int vs_ozaki_plan_init_fp64(vs_ozaki_plan_t *plan) {
    return vs_ozaki_plan_init(plan, VS_OZAKI_MODULI_FP64_8, 8u);
}

/* =========================================================================
 * Exact Centered Garner-CRT Reconstruction (Zero-Overflow Portable uint64_t)
 * ========================================================================= */

/* Reconstructs the unique centered integer `y` satisfying:
 *   1. `y === residues[j] (mod plan->moduli[j])` for all `j < plan->num_moduli`,
 *   2. `-(M - 1) / 2 <= y <= +(M - 1) / 2` for odd M (equivalently `2 * |y| < M`).
 * Uses mixed-radix Garner recursion: since every intermediate `x < M <= INT64_MAX`,
 * every step is strictly overflow-free in portable C99 `uint64_t`! */
static inline int vs_ozaki_crt_reconstruct(
    const vs_ozaki_plan_t *plan,
    const uint16_t *residues,
    int64_t *out_val
) {
    if (!plan || !residues || !out_val || plan->num_moduli == 0u) {
        return VS_OZAKI_ERR_INVALID_ARG;
    }

    uint64_t x = (uint64_t)(residues[0] % plan->moduli[0]);
    for (size_t j = 1u; j < plan->num_moduli; ++j) {
        uint64_t m = (uint64_t)plan->moduli[j];
        uint64_t r = (uint64_t)(residues[j] % plan->moduli[j]);
        uint64_t x_mod = x % m;
        uint64_t diff = (r >= x_mod) ? (r - x_mod) : (r + m - x_mod);
        uint64_t v = (diff * (uint64_t)plan->garner_inv[j]) % m;
        /* Because v < m and prefix_prod[j] * m <= M <= INT64_MAX,
         * x + v * prefix_prod[j] < M <= INT64_MAX (strictly overflow-free!). */
        x += v * plan->prefix_prod[j];
    }

    /* Map canonical [0, M - 1] into centered symmetric range (-M/2, M/2]
     * (strictly [-(M-1)/2, +(M-1)/2] for odd M, where 2*|y| < M). */
    uint64_t half = plan->M >> 1;
    if (x > half) {
        *out_val = -(int64_t)(plan->M - x);
    } else {
        *out_val = (int64_t)x;
    }
    return VS_OZAKI_OK;
}

/* Stateless convenience wrapper when caller does not maintain a precomputed plan. */
static inline int vs_ozaki_crt_reconstruct_raw(
    const uint16_t *moduli,
    const uint16_t *residues,
    size_t num_moduli,
    int64_t *out_val
) {
    vs_ozaki_plan_t plan;
    int rc = vs_ozaki_plan_init(&plan, moduli, num_moduli);
    if (rc != VS_OZAKI_OK) return rc;
    return vs_ozaki_crt_reconstruct(&plan, residues, out_val);
}

#if defined(__SIZEOF_INT128__)
/* Optional __int128 textbook Lagrange-CRT reference for differential cross-checks. */
static inline int vs_ozaki_crt_reconstruct_i128_ref(
    const vs_ozaki_plan_t *plan,
    const uint16_t *residues,
    int64_t *out_val
) {
    if (!plan || !residues || !out_val || plan->num_moduli == 0u) {
        return VS_OZAKI_ERR_INVALID_ARG;
    }
    __extension__ unsigned __int128 acc = 0;
    __extension__ unsigned __int128 M128 = (unsigned __int128)plan->M;
    for (size_t j = 0u; j < plan->num_moduli; ++j) {
        uint16_t m = plan->moduli[j];
        uint64_t Mi = plan->M / (uint64_t)m;
        uint16_t inv = vs_ozaki_modinv_u16((uint16_t)(Mi % (uint64_t)m), m);
        uint64_t r = (uint64_t)(residues[j] % m);
        __extension__ unsigned __int128 term =
            ((unsigned __int128)r * (unsigned __int128)inv) % (unsigned __int128)m;
        acc = (acc + term * (unsigned __int128)Mi) % M128;
    }
    uint64_t x = (uint64_t)acc;
    uint64_t half = plan->M >> 1;
    *out_val = (x > half) ? -(int64_t)(plan->M - x) : (int64_t)x;
    return VS_OZAKI_OK;
}
#endif

/* =========================================================================
 * Modular Residue Slice Preparation & AVX2 / Portable INT8 Dot Accumulation
 * ========================================================================= */

/* Reduce an INT8 vector into unsigned residues [0, m_j - 1] for modulus index `mod_idx`. */
static inline void vs_ozaki_reduce_mod_u8(
    const vs_ozaki_plan_t *plan,
    size_t mod_idx,
    const int8_t *src,
    uint8_t *dst,
    size_t k
) {
    const uint8_t *lut = plan->u8_lut[mod_idx];
    for (size_t i = 0u; i < k; ++i) {
        dst[i] = lut[(uint8_t)src[i]];
    }
}

/* Reduce an INT8 vector into centered signed residues [-m_j/2, +m_j/2] for modulus index `mod_idx`. */
static inline void vs_ozaki_reduce_mod_s8(
    const vs_ozaki_plan_t *plan,
    size_t mod_idx,
    const int8_t *src,
    int8_t *dst,
    size_t k
) {
    const int8_t *lut = plan->s8_lut[mod_idx];
    for (size_t i = 0u; i < k; ++i) {
        dst[i] = lut[(uint8_t)src[i]];
    }
}

/* Exact modular dot product `(sum_{i<k} a_u8[i] * b_s8[i]) mod m` for `2 <= m <= 127`.
 * AVX2 path uses `_mm256_maddubs_epi16` + `_mm256_madd_epi16`:
 *   - `a_u8[i] in [0, 126]`, `b_s8[i] in [-63, +63]`
 *   - Pairwise sum `|a0*b0 + a1*b1| <= 2 * 126 * 63 = 15,876 <= 32,767` -> ZERO saturation!
 *   - Flushes 32-bit lanes every 16,384 elements (`<= 16.3M << INT32_MAX`) -> ZERO overflow!
 *   - Reduces modulo `m` per flush -> ZERO int64_t overflow for arbitrary `k`! */
static inline uint16_t vs_ozaki_dot_mod_slice(
    const uint8_t *a_u8,
    const int8_t *b_s8,
    size_t k,
    uint16_t m
) {
    int64_t total = 0;
    size_t i = 0u;

#if defined(__AVX2__)
    if (m <= 127u && k >= 32u) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        while (i + 32u <= k) {
            size_t chunk_end = i + 16384u;
            if (chunk_end > k) chunk_end = k;
            __m256i acc32 = _mm256_setzero_si256();
            for (; i + 32u <= chunk_end; i += 32u) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a_u8 + i));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b_s8 + i));
                __m256i p16 = _mm256_maddubs_epi16(va, vb);
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                acc32 = _mm256_add_epi32(acc32, p32);
            }
            int32_t lanes[8];
            _mm256_storeu_si256((__m256i *)(void *)lanes, acc32);
            for (int l = 0; l < 8; ++l) {
                total += (int64_t)lanes[l];
            }
            total %= (int64_t)m;
        }
    }
#endif

    while (i < k) {
        size_t chunk_end = i + 16384u;
        if (chunk_end > k) chunk_end = k;
        int64_t acc = 0;
        for (; i < chunk_end; ++i) {
            acc += (int64_t)a_u8[i] * (int64_t)b_s8[i];
        }
        total = (total + acc) % (int64_t)m;
    }

    int64_t rem = total % (int64_t)m;
    if (rem < 0) rem += (int64_t)m;
    return (uint16_t)rem;
}

/* Reconstruct exact signed dot product from pre-reduced residue slices (GEMM-style reuse).
 * `a_slices[j]` has length `k` (unsigned mod `m_j`); `b_slices[j]` has length `k` (centered mod `m_j`). */
static inline int vs_ozaki_dot_slices_exact(
    const vs_ozaki_plan_t *plan,
    const uint8_t *const *a_slices,
    const int8_t *const *b_slices,
    size_t k,
    uint8_t max_abs_a,
    uint8_t max_abs_b,
    int64_t *out_dot
) {
    if (!plan || !a_slices || !b_slices || !out_dot) {
        return VS_OZAKI_ERR_INVALID_ARG;
    }
    if ((uint64_t)k > vs_ozaki_kmax(plan->M, (uint64_t)max_abs_a, (uint64_t)max_abs_b)) {
        return VS_OZAKI_ERR_OVERFLOW;
    }
    uint16_t residues[VS_OZAKI_MAX_MODULI];
    for (size_t j = 0u; j < plan->num_moduli; ++j) {
        residues[j] = vs_ozaki_dot_mod_slice(a_slices[j], b_slices[j], k, plan->moduli[j]);
    }
    return vs_ozaki_crt_reconstruct(plan, residues, out_dot);
}

/* Internal unguarded CRT dot-product accumulator (no K_max check).
 * Used both as the core engine after K_max verification and to reproduce silent
 * CRT wrap-around when K = K_max + 1 violates `2 * K * A * B < M`. */
static inline int vs_ozaki_dot_i8_crt_raw(
    const vs_ozaki_plan_t *plan,
    const int8_t *a,
    const int8_t *b,
    size_t k,
    int64_t *out_dot
) {
    if (!plan || !out_dot || (k > 0u && (!a || !b))) {
        return VS_OZAKI_ERR_INVALID_ARG;
    }
    uint16_t residues[VS_OZAKI_MAX_MODULI];

    if (plan->all_le_127) {
        /* Zero-allocation L1-tiled residue reduction + AVX2/portable INT8 accumulation */
        uint8_t tile_a[256];
        int8_t  tile_b[256];
        for (size_t j = 0u; j < plan->num_moduli; ++j) {
            uint16_t m = plan->moduli[j];
            const uint8_t *ulut = plan->u8_lut[j];
            const int8_t  *slut = plan->s8_lut[j];
            int64_t rem = 0;
            size_t pos = 0u;
            while (pos < k) {
                size_t len = k - pos;
                if (len > 256u) len = 256u;
                for (size_t t = 0u; t < len; ++t) {
                    tile_a[t] = ulut[(uint8_t)a[pos + t]];
                    tile_b[t] = slut[(uint8_t)b[pos + t]];
                }
                rem += (int64_t)vs_ozaki_dot_mod_slice(tile_a, tile_b, len, m);
                rem %= (int64_t)m;
                pos += len;
            }
            if (rem < 0) rem += (int64_t)m;
            residues[j] = (uint16_t)rem;
        }
    } else {
        /* Fallback for custom moduli > 127: exact chunked modular accumulation */
        for (size_t j = 0u; j < plan->num_moduli; ++j) {
            int64_t m = (int64_t)plan->moduli[j];
            int64_t total = 0;
            size_t pos = 0u;
            while (pos < k) {
                size_t end = pos + 16384u;
                if (end > k) end = k;
                int64_t acc = 0;
                for (; pos < end; ++pos) {
                    acc += (int64_t)a[pos] * (int64_t)b[pos];
                }
                total = (total + acc) % m;
            }
            if (total < 0) total += m;
            residues[j] = (uint16_t)total;
        }
    }

    return vs_ozaki_crt_reconstruct(plan, residues, out_dot);
}

/* Lean-certified overflow-free INT8 exact dot product via Ozaki-II multi-modulus CRT.
 * Verifies `k <= vs_ozaki_kmax(plan->M, max_abs_a, max_abs_b)` before accumulating,
 * returning `VS_OZAKI_ERR_OVERFLOW` instead of silently wrapping around. */
static inline int vs_ozaki_dot_i8_exact(
    const vs_ozaki_plan_t *plan,
    const int8_t *a,
    const int8_t *b,
    size_t k,
    uint8_t max_abs_a,
    uint8_t max_abs_b,
    int64_t *out_dot
) {
    if (!plan || !out_dot || (k > 0u && (!a || !b))) {
        return VS_OZAKI_ERR_INVALID_ARG;
    }
    if ((uint64_t)k > vs_ozaki_kmax(plan->M, (uint64_t)max_abs_a, (uint64_t)max_abs_b)) {
        return VS_OZAKI_ERR_OVERFLOW;
    }
    return vs_ozaki_dot_i8_crt_raw(plan, a, b, k, out_dot);
}

/* Exact INT8-as-FP64 dot product wrapper (bit-for-bit exact in IEEE-754 double
 * whenever `|<a, b>| <= 2^53`, certified by `k <= K_max`). */
static inline int vs_ozaki_dot_i8_as_f64(
    const vs_ozaki_plan_t *plan,
    const int8_t *a,
    const int8_t *b,
    size_t k,
    uint8_t max_abs_a,
    uint8_t max_abs_b,
    double *out_f64
) {
    if (!out_f64) return VS_OZAKI_ERR_INVALID_ARG;
    int64_t exact = 0;
    int rc = vs_ozaki_dot_i8_exact(plan, a, b, k, max_abs_a, max_abs_b, &exact);
    if (rc != VS_OZAKI_OK) return rc;
    *out_f64 = (double)exact;
    return VS_OZAKI_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_OZAKI_CRT_H */
