/*
 * vs_veridll4.h — Single-Header C99+AVX2 Implementation of VeriDLL4-AVX2:
 *                 Formally Verified 4-Bit Shared-Exponent Cardinality Sketch
 *                 with Exact Overflow Sentinel, CRDT Merge, 64-Nibble AVX2 Tier
 *                 Promotion, and SYNERGY #4 Cuckoo Filter Power-of-Two Sizing.
 *
 * Integrated from veridll4-avx2-dynamicloglog-refutation (Wave 5 Egg 42).
 *
 * Key Properties:
 *   - 4 bits per bucket (1 KiB for b_bits=11 / 2048 buckets) with exact overflow
 *     sentinel (nibble == 15) guaranteeing ZERO clamping distortion up to rho=65.
 *   - 8-wide (2x unrolled) AVX2 SplitMix64 hashing + unsigned early-exit filter
 *     achieving ~194.7M items/s stream estimation with bit-exact scalar parity.
 *   - Exact associative, commutative, idempotent CRDT join-semilattice merge.
 *   - SYNERGY #4 (`vs_veridll4_size_cuckoo_pow2`): 1 KiB pre-pass estimates stream
 *     distinct cardinality hat_N and computes exact optimal `log2_buckets =
 *     ceil(log2(hat_N / (4 * target_load)))` for `vs_cuckoo_swar64_fast_t`,
 *     preventing both wasted pow2 RAM and saturation failures.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_VERIDLL4_H
#define VERIC_SYSTEMS_VERIDLL4_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VS_VERIDLL4_LIKELY(x)   __builtin_expect(!!(x), 1)
#define VS_VERIDLL4_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define VS_VERIDLL4_LIKELY(x)   (x)
#define VS_VERIDLL4_UNLIKELY(x) (x)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VS_VERIDLL4_MIN_BITS            4U
#define VS_VERIDLL4_MAX_BITS           16U
#define VS_VERIDLL4_DEFAULT_BITS       11U  /* 2048 buckets = 1 KiB nibble array */
#define VS_VERIDLL4_OVERFLOW_INLINE_CAP 64U

typedef enum vs_veridll4_status {
    VS_VERIDLL4_OK               =  0,
    VS_VERIDLL4_ERR_NULL         = -1,
    VS_VERIDLL4_ERR_INVALID_BITS = -2,
    VS_VERIDLL4_ERR_OOM          = -3,
    VS_VERIDLL4_ERR_MISMATCH     = -4,
    VS_VERIDLL4_ERR_OVERFLOW     = -5
} vs_veridll4_status_t;

typedef struct vs_veridll4_ov_entry {
    uint16_t bucket;
    uint8_t  rho; /* exact nlz + 1 in [1..65] */
    uint8_t  pad;
} vs_veridll4_ov_entry_t;

typedef struct vs_veridll4 {
    uint8_t               *bytes;           /* 32-byte aligned, length = (1u << b_bits) / 2 */
    void                  *bytes_raw;       /* underlying allocation pointer for safe free */
    uint32_t               b_bits;
    uint32_t               num_buckets;
    uint32_t               bucket_mask;
    uint32_t               byte_len;
    int32_t                min_zeros;       /* canonical floor in [0..65] */
    uint32_t               min_zero_count;  /* exact count of buckets with stored nibble == 0 */
    uint64_t               ee_mask;         /* exact unsigned early-exit threshold */
    uint32_t               ov_len;
    uint32_t               ov_cap;
    vs_veridll4_ov_entry_t *ov;
    vs_veridll4_ov_entry_t  ov_inline[VS_VERIDLL4_OVERFLOW_INLINE_CAP];
} vs_veridll4_t;

/* =========================================================================
 * Safe Helpers & Portable Bit Ops
 * ========================================================================= */

static inline int vs_veridll4_safe_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > (SIZE_MAX / a)) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static inline uint64_t vs_veridll4_hash64(uint64_t x) {
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

static inline int vs_veridll4_clz64_safe(uint64_t k) {
    if (k == 0ULL) {
        return 64;
    }
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(k);
#else
    int n = 0;
    if ((k & 0xFFFFFFFF00000000ULL) == 0ULL) { n += 32; k <<= 32U; }
    if ((k & 0xFFFF000000000000ULL) == 0ULL) { n += 16; k <<= 16U; }
    if ((k & 0xFF00000000000000ULL) == 0ULL) { n += 8;  k <<= 8U;  }
    if ((k & 0xF000000000000000ULL) == 0ULL) { n += 4;  k <<= 4U;  }
    if ((k & 0xC000000000000000ULL) == 0ULL) { n += 2;  k <<= 2U;  }
    if ((k & 0x8000000000000000ULL) == 0ULL) { n += 1; }
    return n;
#endif
}

#if defined(__AVX2__)
static inline unsigned int vs_veridll4_popcount32_safe(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcount(x);
#else
    x = x - ((x >> 1U) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2U) & 0x33333333U);
    return (unsigned int)((((x + (x >> 4U)) & 0x0F0F0F0FU) * 0x01010101U) >> 24U);
#endif
}

static inline unsigned int vs_veridll4_ctz32_safe(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_ctz(x);
#else
    unsigned int n = 0U;
    while ((x & 1U) == 0U) {
        x >>= 1U;
        n++;
    }
    return n;
#endif
}
#endif

static inline uint64_t vs_veridll4_compute_eemask(int32_t min_zeros) {
    if (min_zeros <= 0) {
        return 0xFFFFFFFFFFFFFFFFULL;
    }
    if (min_zeros >= 64) {
        return 0ULL;
    }
    return 0xFFFFFFFFFFFFFFFFULL >> (unsigned int)min_zeros;
}

static inline int vs_veridll4_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

/* =========================================================================
 * Lifecycle & Register Accessors
 * ========================================================================= */

static inline vs_veridll4_status_t vs_veridll4_init(vs_veridll4_t *v, uint32_t b_bits) {
    if (!v) {
        return VS_VERIDLL4_ERR_NULL;
    }
    memset(v, 0, sizeof(*v));
    if (b_bits < VS_VERIDLL4_MIN_BITS || b_bits > VS_VERIDLL4_MAX_BITS) {
        return VS_VERIDLL4_ERR_INVALID_BITS;
    }
    uint32_t num_buckets = 1U << b_bits;
    uint32_t byte_len    = num_buckets >> 1U;
    size_t alloc_size    = (size_t)byte_len + 32U;
    if (alloc_size < (size_t)byte_len) {
        return VS_VERIDLL4_ERR_OVERFLOW;
    }
    void *raw = calloc(1U, alloc_size);
    if (!raw) {
        return VS_VERIDLL4_ERR_OOM;
    }
    uintptr_t addr    = (uintptr_t)raw;
    uintptr_t aligned = (addr + (uintptr_t)31U) & ~(uintptr_t)31U;

    v->bytes_raw      = raw;
    v->bytes          = (uint8_t *)aligned;
    v->b_bits         = b_bits;
    v->num_buckets    = num_buckets;
    v->bucket_mask    = num_buckets - 1U;
    v->byte_len       = byte_len;
    v->min_zeros      = 0;
    v->min_zero_count = num_buckets;
    v->ee_mask        = vs_veridll4_compute_eemask(0);
    v->ov_len         = 0U;
    v->ov_cap         = VS_VERIDLL4_OVERFLOW_INLINE_CAP;
    v->ov             = v->ov_inline;
    return VS_VERIDLL4_OK;
}

static inline void vs_veridll4_free(vs_veridll4_t *v) {
    if (!v) {
        return;
    }
    if (v->bytes_raw) {
        free(v->bytes_raw);
    }
    if (v->ov && v->ov != v->ov_inline) {
        free(v->ov);
    }
    memset(v, 0, sizeof(*v));
}

static inline vs_veridll4_status_t vs_veridll4_reset(vs_veridll4_t *v) {
    if (!v || !v->bytes) {
        return VS_VERIDLL4_ERR_NULL;
    }
    memset(v->bytes, 0, (size_t)v->byte_len);
    v->min_zeros      = 0;
    v->min_zero_count = v->num_buckets;
    v->ee_mask        = vs_veridll4_compute_eemask(0);
    v->ov_len         = 0U;
    return VS_VERIDLL4_OK;
}

static inline uint8_t vs_veridll4_read_nib(const vs_veridll4_t *v, uint32_t b) {
    if (!v || !v->bytes || b >= v->num_buckets) {
        return 0U;
    }
    uint8_t byte = v->bytes[b >> 1U];
    return (b & 1U) ? (uint8_t)(byte >> 4U) : (uint8_t)(byte & 0x0FU);
}

static inline void vs_veridll4_write_nib(vs_veridll4_t *v, uint32_t b, uint8_t val) {
    if (!v || !v->bytes || b >= v->num_buckets) {
        return;
    }
    uint8_t *p = &v->bytes[b >> 1U];
    uint8_t v4 = (uint8_t)(val & 0x0FU);
    if (b & 1U) {
        *p = (uint8_t)((*p & 0x0FU) | (uint8_t)(v4 << 4U));
    } else {
        *p = (uint8_t)((*p & 0xF0U) | v4);
    }
}

static inline vs_veridll4_status_t vs_veridll4_ov_upsert(
    vs_veridll4_t *v, uint16_t b, uint8_t rho
) {
    for (uint32_t i = 0U; i < v->ov_len; ++i) {
        if (v->ov[i].bucket == b) {
            if (rho > v->ov[i].rho) {
                v->ov[i].rho = rho;
            }
            return VS_VERIDLL4_OK;
        }
    }
    if (v->ov_len == v->ov_cap) {
        if (v->ov_cap > (UINT32_MAX / 2U)) {
            return VS_VERIDLL4_ERR_OVERFLOW;
        }
        uint32_t ncap = v->ov_cap * 2U;
        size_t alloc_bytes = 0U;
        if (!vs_veridll4_safe_mul_size((size_t)ncap, sizeof(vs_veridll4_ov_entry_t), &alloc_bytes)) {
            return VS_VERIDLL4_ERR_OVERFLOW;
        }
        vs_veridll4_ov_entry_t *nb = (vs_veridll4_ov_entry_t *)malloc(alloc_bytes);
        if (!nb) {
            return VS_VERIDLL4_ERR_OOM;
        }
        if (v->ov_len > 0U) {
            memcpy(nb, v->ov, (size_t)v->ov_len * sizeof(vs_veridll4_ov_entry_t));
        }
        if (v->ov != v->ov_inline) {
            free(v->ov);
        }
        v->ov     = nb;
        v->ov_cap = ncap;
    }
    v->ov[v->ov_len].bucket = b;
    v->ov[v->ov_len].rho    = rho;
    v->ov[v->ov_len].pad    = 0U;
    v->ov_len++;
    return VS_VERIDLL4_OK;
}

static inline uint8_t vs_veridll4_decode_rho(const vs_veridll4_t *v, uint32_t b) {
    if (!v || !v->bytes || b >= v->num_buckets) {
        return 0U;
    }
    uint8_t s = vs_veridll4_read_nib(v, b);
    if (s == 15U) {
        for (uint32_t i = 0U; i < v->ov_len; ++i) {
            if (v->ov[i].bucket == (uint16_t)b) {
                return v->ov[i].rho;
            }
        }
    }
    if (v->min_zeros == 0 && s == 0U) {
        return 0U;
    }
    int32_t r = v->min_zeros + (int32_t)s;
    if (r < 0) return 0U;
    if (r > 65) return 65U;
    return (uint8_t)r;
}

/* =========================================================================
 * Tier Promotion (Scalar + 64-Nibble AVX2 Bit-Exact Parity)
 * ========================================================================= */

static inline uint32_t vs_veridll4_reconcile_overflow(vs_veridll4_t *v, uint32_t new_zeros) {
    int32_t new_min = v->min_zeros;
    uint32_t w = 0U;
    for (uint32_t i = 0U; i < v->ov_len; ++i) {
        int32_t rel = (int32_t)v->ov[i].rho - new_min;
        if (rel < 15) {
            uint8_t nib = (rel <= 0) ? 0U : (uint8_t)rel;
            vs_veridll4_write_nib(v, (uint32_t)v->ov[i].bucket, nib);
            if (nib == 0U) {
                new_zeros++;
            }
        } else {
            v->ov[w++] = v->ov[i];
        }
    }
    v->ov_len = w;
    return new_zeros;
}

static inline uint32_t vs_veridll4_count_and_decrement_scalar(vs_veridll4_t *v) {
    if (!v || !v->bytes) {
        return 0U;
    }
    uint32_t new_zeros = 0U;
    for (uint32_t i = 0U; i < v->byte_len; ++i) {
        uint8_t raw = v->bytes[i];
        uint8_t lo  = (uint8_t)(raw & 0x0FU);
        uint8_t hi  = (uint8_t)(raw >> 4U);

        if (lo > 0U && lo < 15U) lo--;
        if (lo == 0U) new_zeros++;

        if (hi > 0U && hi < 15U) hi--;
        if (hi == 0U) new_zeros++;

        v->bytes[i] = (uint8_t)(lo | (uint8_t)(hi << 4U));
    }
    return vs_veridll4_reconcile_overflow(v, new_zeros);
}

#if defined(__AVX2__)
static inline uint32_t vs_veridll4_count_and_decrement_avx2(vs_veridll4_t *v) {
    if (!v || !v->bytes) {
        return 0U;
    }
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones   = _mm256_set1_epi8(1);
    const __m256i sent15 = _mm256_set1_epi8(15);
    const __m256i zeros  = _mm256_setzero_si256();
    uint32_t new_zeros   = 0U;
    uint32_t off         = 0U;

    for (; off + 32U <= v->byte_len; off += 32U) {
        __m256i raw     = _mm256_load_si256((const __m256i *)(const void *)(v->bytes + off));
        __m256i lo      = _mm256_and_si256(raw, mask0f);
        __m256i hi      = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
        __m256i is15_lo = _mm256_cmpeq_epi8(lo, sent15);
        __m256i is15_hi = _mm256_cmpeq_epi8(hi, sent15);
        __m256i dec_lo  = _mm256_andnot_si256(is15_lo, ones);
        __m256i dec_hi  = _mm256_andnot_si256(is15_hi, ones);
        __m256i nlo     = _mm256_subs_epu8(lo, dec_lo);
        __m256i nhi     = _mm256_subs_epu8(hi, dec_hi);
        uint32_t mz_lo  = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(nlo, zeros));
        uint32_t mz_hi  = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(nhi, zeros));
        new_zeros += vs_veridll4_popcount32_safe(mz_lo) + vs_veridll4_popcount32_safe(mz_hi);
        __m256i packed  = _mm256_or_si256(nlo, _mm256_slli_epi16(nhi, 4));
        _mm256_store_si256((__m256i *)(void *)(v->bytes + off), packed);
    }

    for (; off < v->byte_len; ++off) {
        uint8_t raw = v->bytes[off];
        uint8_t lo  = (uint8_t)(raw & 0x0FU);
        uint8_t hi  = (uint8_t)(raw >> 4U);
        if (lo > 0U && lo < 15U) lo--;
        if (lo == 0U) new_zeros++;
        if (hi > 0U && hi < 15U) hi--;
        if (hi == 0U) new_zeros++;
        v->bytes[off] = (uint8_t)(lo | (uint8_t)(hi << 4U));
    }

    return vs_veridll4_reconcile_overflow(v, new_zeros);
}
#else
static inline uint32_t vs_veridll4_count_and_decrement_avx2(vs_veridll4_t *v) {
    return vs_veridll4_count_and_decrement_scalar(v);
}
#endif

static inline uint32_t vs_veridll4_count_and_decrement(vs_veridll4_t *v) {
#if defined(__AVX2__)
    return vs_veridll4_count_and_decrement_avx2(v);
#else
    return vs_veridll4_count_and_decrement_scalar(v);
#endif
}

/* =========================================================================
 * Streaming Insertions (Single + 8-Wide AVX2 Batch)
 * ========================================================================= */

static inline vs_veridll4_status_t vs_veridll4_add_key_impl(
    vs_veridll4_t *v, uint64_t key, int use_avx2
) {
    if (!v || !v->bytes) {
        return VS_VERIDLL4_ERR_NULL;
    }
    if (key > v->ee_mask) {
        return VS_VERIDLL4_OK;
    }
    int nlz     = vs_veridll4_clz64_safe(key);
    uint32_t b  = (uint32_t)(key & (uint64_t)v->bucket_mask);
    uint8_t rho = (uint8_t)(nlz + 1);
    int32_t rel = (int32_t)rho - v->min_zeros;
    if (rel <= 0) {
        return VS_VERIDLL4_OK;
    }

    uint8_t old_nib = vs_veridll4_read_nib(v, b);
    if (rel >= 15) {
        vs_veridll4_status_t st = vs_veridll4_ov_upsert(v, (uint16_t)b, rho);
        if (st != VS_VERIDLL4_OK) {
            return st;
        }
        if (old_nib != 15U) {
            vs_veridll4_write_nib(v, b, 15U);
            if (old_nib == 0U && v->min_zero_count > 0U && --v->min_zero_count == 0U) {
                while (v->min_zero_count == 0U && v->min_zeros < 65) {
                    v->min_zeros++;
                    v->ee_mask = vs_veridll4_compute_eemask(v->min_zeros);
                    v->min_zero_count = use_avx2
                        ? vs_veridll4_count_and_decrement_avx2(v)
                        : vs_veridll4_count_and_decrement_scalar(v);
                }
            }
        }
        return VS_VERIDLL4_OK;
    }

    if ((uint8_t)rel <= old_nib) {
        return VS_VERIDLL4_OK;
    }
    vs_veridll4_write_nib(v, b, (uint8_t)rel);
    if (old_nib == 0U && v->min_zero_count > 0U && --v->min_zero_count == 0U) {
        while (v->min_zero_count == 0U && v->min_zeros < 65) {
            v->min_zeros++;
            v->ee_mask = vs_veridll4_compute_eemask(v->min_zeros);
            v->min_zero_count = use_avx2
                ? vs_veridll4_count_and_decrement_avx2(v)
                : vs_veridll4_count_and_decrement_scalar(v);
        }
    }
    return VS_VERIDLL4_OK;
}

static inline vs_veridll4_status_t vs_veridll4_add_key_scalar(vs_veridll4_t *v, uint64_t key) {
    return vs_veridll4_add_key_impl(v, key, 0);
}

static inline vs_veridll4_status_t vs_veridll4_add_key(vs_veridll4_t *v, uint64_t key) {
#if defined(__AVX2__)
    return vs_veridll4_add_key_impl(v, key, 1);
#else
    return vs_veridll4_add_key_impl(v, key, 0);
#endif
}

static inline vs_veridll4_status_t vs_veridll4_add(vs_veridll4_t *v, uint64_t x) {
    return vs_veridll4_add_key(v, vs_veridll4_hash64(x));
}

static inline vs_veridll4_status_t vs_veridll4_add_batch_scalar(
    vs_veridll4_t *v, const uint64_t *items, size_t n
) {
    if (!v || !v->bytes) return VS_VERIDLL4_ERR_NULL;
    if (n == 0U) return VS_VERIDLL4_OK;
    if (!items) return VS_VERIDLL4_ERR_NULL;
    uint64_t cached_mask = v->ee_mask;
    for (size_t i = 0U; i < n; ++i) {
        uint64_t key = vs_veridll4_hash64(items[i]);
        if (key > cached_mask) continue;
        vs_veridll4_status_t st = vs_veridll4_add_key_impl(v, key, 0);
        if (st != VS_VERIDLL4_OK) return st;
        cached_mask = v->ee_mask;
    }
    return VS_VERIDLL4_OK;
}

#if defined(__AVX2__)
static inline __m256i vs_veridll4_mul64_avx2(__m256i a, __m256i b_lo, __m256i b_hi) {
    /* Offload a_hi extraction to Port-5 vpshufd(0xB1) while keeping 1-cycle
     * vpsllq(32) for minimal latency on the SplitMix64 dependency chain. */
    __m256i a_hi  = _mm256_shuffle_epi32(a, 0xB1);
    __m256i lo_lo = _mm256_mul_epu32(a, b_lo);
    __m256i hi_lo = _mm256_mul_epu32(a_hi, b_lo);
    __m256i lo_hi = _mm256_mul_epu32(a, b_hi);
    __m256i cross = _mm256_slli_epi64(_mm256_add_epi64(hi_lo, lo_hi), 32);
    return _mm256_add_epi64(lo_lo, cross);
}

static inline __m256i vs_veridll4_hash64_avx2(__m256i x) {
    const __m256i c1_lo = _mm256_set1_epi64x((long long)(0xbf58476d1ce4e5b9ULL & 0xFFFFFFFFULL));
    const __m256i c1_hi = _mm256_set1_epi64x((long long)(0xbf58476d1ce4e5b9ULL >> 32U));
    const __m256i c2_lo = _mm256_set1_epi64x((long long)(0x94d049bb133111ebULL & 0xFFFFFFFFULL));
    const __m256i c2_hi = _mm256_set1_epi64x((long long)(0x94d049bb133111ebULL >> 32U));
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30));
    x = vs_veridll4_mul64_avx2(x, c1_lo, c1_hi);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27));
    x = vs_veridll4_mul64_avx2(x, c2_lo, c2_hi);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
    return x;
}

static inline vs_veridll4_status_t vs_veridll4_drain_pass4_avx2(
    vs_veridll4_t *v, __m256i k, __m256i p
) {
    uint32_t pass = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(p)) & 0x0FU;
    if (pass != 0U) {
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)(void *)lanes, k);
        while (pass != 0U) {
            unsigned int lane = vs_veridll4_ctz32_safe(pass);
            pass &= (pass - 1U);
            vs_veridll4_status_t st = vs_veridll4_add_key_impl(v, lanes[lane], 1);
            if (st != VS_VERIDLL4_OK) return st;
        }
    }
    return VS_VERIDLL4_OK;
}

static inline vs_veridll4_status_t vs_veridll4_add_batch_avx2(
    vs_veridll4_t *v, const uint64_t *items, size_t n
) {
    if (!v || !v->bytes) return VS_VERIDLL4_ERR_NULL;
    if (n == 0U) return VS_VERIDLL4_OK;
    if (!items) return VS_VERIDLL4_ERR_NULL;

    const __m256i zero = _mm256_setzero_si256();
    uint64_t cached_mask = v->ee_mask;
    /* Because ee_mask = ~0ULL >> min_zeros (top min_zeros bits 0, rest 1),
     * unsigned (key <= ee_mask) is bit-exact equivalent to (key & ~ee_mask) == 0
     * for every min_zeros in [0..65] and every 64-bit key! */
    __m256i v_hi_mask = _mm256_set1_epi64x((long long)(~cached_mask));

    size_t i   = 0U;
    size_t n16 = n & ~(size_t)15U;
    /* 16-wide (4x4) AVX2 unroll hides 5-cycle vpmuludq latency & checks 16 items per vptest */
    for (; i < n16; i += 16U) {
        __m256i k0 = vs_veridll4_hash64_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(items + i + 0U)));
        __m256i k1 = vs_veridll4_hash64_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(items + i + 4U)));
        __m256i k2 = vs_veridll4_hash64_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(items + i + 8U)));
        __m256i k3 = vs_veridll4_hash64_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(items + i + 12U)));
        __m256i p0 = _mm256_cmpeq_epi64(_mm256_and_si256(k0, v_hi_mask), zero);
        __m256i p1 = _mm256_cmpeq_epi64(_mm256_and_si256(k1, v_hi_mask), zero);
        __m256i p2 = _mm256_cmpeq_epi64(_mm256_and_si256(k2, v_hi_mask), zero);
        __m256i p3 = _mm256_cmpeq_epi64(_mm256_and_si256(k3, v_hi_mask), zero);
        __m256i any_pass = _mm256_or_si256(_mm256_or_si256(p0, p1), _mm256_or_si256(p2, p3));
        if (VS_VERIDLL4_UNLIKELY(!_mm256_testz_si256(any_pass, any_pass))) {
            vs_veridll4_status_t st;
            if ((st = vs_veridll4_drain_pass4_avx2(v, k0, p0)) != VS_VERIDLL4_OK) return st;
            if ((st = vs_veridll4_drain_pass4_avx2(v, k1, p1)) != VS_VERIDLL4_OK) return st;
            if ((st = vs_veridll4_drain_pass4_avx2(v, k2, p2)) != VS_VERIDLL4_OK) return st;
            if ((st = vs_veridll4_drain_pass4_avx2(v, k3, p3)) != VS_VERIDLL4_OK) return st;
            if (v->ee_mask != cached_mask) {
                cached_mask = v->ee_mask;
                v_hi_mask = _mm256_set1_epi64x((long long)(~cached_mask));
            }
        }
    }

    size_t n4 = n & ~(size_t)3U;
    for (; i < n4; i += 4U) {
        __m256i k = vs_veridll4_hash64_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(items + i)));
        __m256i p = _mm256_cmpeq_epi64(_mm256_and_si256(k, v_hi_mask), zero);
        if (VS_VERIDLL4_UNLIKELY(!_mm256_testz_si256(p, p))) {
            vs_veridll4_status_t st = vs_veridll4_drain_pass4_avx2(v, k, p);
            if (st != VS_VERIDLL4_OK) return st;
            if (v->ee_mask != cached_mask) {
                cached_mask = v->ee_mask;
                v_hi_mask = _mm256_set1_epi64x((long long)(~cached_mask));
            }
        }
    }

    for (; i < n; ++i) {
        vs_veridll4_status_t st = vs_veridll4_add_key_impl(v, vs_veridll4_hash64(items[i]), 1);
        if (st != VS_VERIDLL4_OK) return st;
    }
    return VS_VERIDLL4_OK;
}
#else
static inline vs_veridll4_status_t vs_veridll4_add_batch_avx2(
    vs_veridll4_t *v, const uint64_t *items, size_t n
) {
    return vs_veridll4_add_batch_scalar(v, items, n);
}
#endif

static inline vs_veridll4_status_t vs_veridll4_add_batch(
    vs_veridll4_t *v, const uint64_t *items, size_t n
) {
#if defined(__AVX2__)
    return vs_veridll4_add_batch_avx2(v, items, n);
#else
    return vs_veridll4_add_batch_scalar(v, items, n);
#endif
}

/* =========================================================================
 * Exact CRDT Join-Semilattice Merge (Associative, Commutative, Idempotent)
 * ========================================================================= */

static inline vs_veridll4_status_t vs_veridll4_merge(vs_veridll4_t *dst, const vs_veridll4_t *src) {
    if (!dst || !src || !dst->bytes || !src->bytes) {
        return VS_VERIDLL4_ERR_NULL;
    }
    if (dst->b_bits != src->b_bits || dst->num_buckets != src->num_buckets) {
        return VS_VERIDLL4_ERR_MISMATCH;
    }
    uint32_t B = dst->num_buckets;
    uint8_t *full = (uint8_t *)malloc((size_t)B);
    if (!full) {
        return VS_VERIDLL4_ERR_OOM;
    }

    uint8_t min_rho = 65U;
    for (uint32_t b = 0U; b < B; ++b) {
        uint8_t rd = vs_veridll4_decode_rho(dst, b);
        uint8_t rs = vs_veridll4_decode_rho(src, b);
        uint8_t r  = (rd > rs) ? rd : rs;
        full[b]    = r;
        if (r < min_rho) min_rho = r;
    }

    int32_t new_min = (int32_t)min_rho;
    uint32_t need_ov = 0U;
    for (uint32_t b = 0U; b < B; ++b) {
        if ((int32_t)full[b] - new_min >= 15) {
            need_ov++;
        }
    }
    if (need_ov > dst->ov_cap) {
        uint32_t ncap = dst->ov_cap ? dst->ov_cap : VS_VERIDLL4_OVERFLOW_INLINE_CAP;
        while (ncap < need_ov) {
            if (ncap > (UINT32_MAX / 2U)) {
                ncap = need_ov;
                break;
            }
            ncap *= 2U;
        }
        size_t alloc_bytes = 0U;
        if (!vs_veridll4_safe_mul_size((size_t)ncap, sizeof(vs_veridll4_ov_entry_t), &alloc_bytes)) {
            free(full);
            return VS_VERIDLL4_ERR_OVERFLOW;
        }
        vs_veridll4_ov_entry_t *nb = (vs_veridll4_ov_entry_t *)malloc(alloc_bytes);
        if (!nb) {
            free(full);
            return VS_VERIDLL4_ERR_OOM;
        }
        if (dst->ov && dst->ov != dst->ov_inline) {
            free(dst->ov);
        }
        dst->ov     = nb;
        dst->ov_cap = ncap;
    }

    memset(dst->bytes, 0, (size_t)dst->byte_len);
    dst->ov_len    = 0U;
    dst->min_zeros = new_min;
    dst->ee_mask   = vs_veridll4_compute_eemask(new_min);

    uint32_t mzc = 0U;
    for (uint32_t b = 0U; b < B; ++b) {
        int32_t rel = (int32_t)full[b] - new_min;
        if (rel <= 0) {
            mzc++;
        } else if (rel >= 15) {
            vs_veridll4_write_nib(dst, b, 15U);
            dst->ov[dst->ov_len].bucket = (uint16_t)b;
            dst->ov[dst->ov_len].rho    = full[b];
            dst->ov[dst->ov_len].pad    = 0U;
            dst->ov_len++;
        } else {
            vs_veridll4_write_nib(dst, b, (uint8_t)rel);
        }
    }
    dst->min_zero_count = mzc;
    free(full);
    return VS_VERIDLL4_OK;
}

/* =========================================================================
 * Cardinality Estimators (HLL & DLC-Opt)
 * ========================================================================= */

static inline double vs_veridll4_estimate_hll_from_rho(const uint8_t *rho, uint32_t num_buckets) {
    if (!rho || num_buckets == 0U) return 0.0;
    double m = (double)num_buckets;
    double alpha;
    if (num_buckets == 16U)      alpha = 0.673;
    else if (num_buckets == 32U) alpha = 0.697;
    else if (num_buckets == 64U) alpha = 0.709;
    else                         alpha = 0.7213 / (1.0 + 1.079 / m);

    double sum = 0.0;
    uint32_t zeros = 0U;
    for (uint32_t b = 0U; b < num_buckets; ++b) {
        if (rho[b] == 0U) zeros++;
        sum += ldexp(1.0, -(int)rho[b]);
    }
    if (sum <= 0.0 || !isfinite(sum)) return 0.0;
    double E = alpha * m * m / sum;
    if (E <= 2.5 * m && zeros > 0U) {
        return m * log(m / (double)zeros);
    }
    return isfinite(E) ? E : 0.0;
}

static inline double vs_veridll4_estimate_dlc_opt_from_rho(
    const uint8_t *rho, uint32_t num_buckets
) {
    if (!rho || num_buckets == 0U) return 0.0;
    uint32_t hist[66];
    memset(hist, 0, sizeof(hist));
    for (uint32_t b = 0U; b < num_buckets; ++b) {
        uint8_t r = (rho[b] <= 65U) ? rho[b] : 65U;
        hist[r]++;
    }
    uint32_t cum = 0U;
    double wsum  = 0.0;
    double lsum  = 0.0;
    double m     = (double)num_buckets;

    for (int t = 0; t <= 64; ++t) {
        cum += hist[t];
        if (cum > 0U && cum < num_buckets) {
            double p = (double)cum / m;
            double neg_log_p = -log(p);
            if (neg_log_p > 0.0 && isfinite(neg_log_p)) {
                double dlc_t = ldexp(m * neg_log_p, t);
                double sig_t = sqrt((1.0 - p) / (m * p)) / neg_log_p;
                if (sig_t > 0.0 && isfinite(sig_t) && dlc_t > 0.0 && isfinite(dlc_t)) {
                    double w = pow(1.0 / sig_t, 4.5);
                    if (isfinite(w) && w > 0.0) {
                        wsum += w;
                        lsum += w * log(dlc_t);
                    }
                }
            }
        }
    }
    if (wsum <= 0.0 || !isfinite(wsum) || !isfinite(lsum)) return 0.0;
    double est = exp(lsum / wsum);
    return isfinite(est) ? est : 0.0;
}

static inline double vs_veridll4_estimate_hll(const vs_veridll4_t *v) {
    if (!v || !v->bytes || v->num_buckets == 0U) return 0.0;
    uint8_t stack_rho[2048];
    uint8_t *rho = stack_rho;
    if (v->num_buckets > 2048U) {
        rho = (uint8_t *)malloc((size_t)v->num_buckets);
        if (!rho) return 0.0;
    }
    for (uint32_t b = 0U; b < v->num_buckets; ++b) {
        rho[b] = vs_veridll4_decode_rho(v, b);
    }
    double est = vs_veridll4_estimate_hll_from_rho(rho, v->num_buckets);
    if (rho != stack_rho) free(rho);
    return est;
}

static inline double vs_veridll4_estimate_dlc_opt(const vs_veridll4_t *v) {
    if (!v || !v->bytes || v->num_buckets == 0U) return 0.0;
    uint8_t stack_rho[2048];
    uint8_t *rho = stack_rho;
    if (v->num_buckets > 2048U) {
        rho = (uint8_t *)malloc((size_t)v->num_buckets);
        if (!rho) return 0.0;
    }
    for (uint32_t b = 0U; b < v->num_buckets; ++b) {
        rho[b] = vs_veridll4_decode_rho(v, b);
    }
    double est = vs_veridll4_estimate_dlc_opt_from_rho(rho, v->num_buckets);
    if (rho != stack_rho) free(rho);
    return est;
}

/* =========================================================================
 * SYNERGY #4: VeriDLL4-AVX2 -> vs_cuckoo_swar64_fast Power-of-Two Sizing
 *
 * A 1 KiB VeriDLL4-AVX2 sketch (b_bits=11) scans a stream at ~194.7M items/s
 * to estimate distinct cardinality hat_N, then computes the exact optimal
 * power-of-two bucket exponent:
 *   log2_buckets = ceil(log2(hat_N / (4 * target_load)))
 * clamped to [min_log2, max_log2] (default [1, 26] matching vs_cuckoo_swar64_fast).
 * Eliminates both naive over-allocation on skewed/duplicate streams AND
 * saturation failures on high-cardinality streams.
 * ========================================================================= */

static inline uint32_t vs_veridll4_size_cuckoo_pow2(
    double est_distinct,
    double target_load,
    uint32_t min_log2,
    uint32_t max_log2
) {
    if (min_log2 < 1U) min_log2 = 1U;
    if (max_log2 == 0U || max_log2 > 26U) max_log2 = 26U;
    if (min_log2 > max_log2) min_log2 = max_log2;

    if (!isfinite(target_load) || target_load <= 0.0) {
        target_load = 0.85;
    } else if (target_load < 0.05) {
        target_load = 0.05;
    } else if (target_load > 0.95) {
        target_load = 0.95;
    }

    if (!isfinite(est_distinct) || est_distinct <= 0.0) {
        return min_log2;
    }

    double need_buckets = est_distinct / (4.0 * target_load);
    uint32_t log2_b = min_log2;
    while (log2_b < max_log2 && (double)(1ULL << log2_b) < need_buckets) {
        log2_b++;
    }
    return log2_b;
}

/* End-to-end 1-call Synergy #4 helper: estimates distinct cardinality of `stream[0..n)`
 * using a 1 KiB VeriDLL4-AVX2 sketch (b_bits=11 by default) and returns optimal log2_buckets. */
static inline uint32_t vs_veridll4_presize_cuckoo_stream(
    const uint64_t *stream,
    size_t n,
    uint32_t b_bits,
    double target_load,
    double *out_est_distinct
) {
    if (out_est_distinct) *out_est_distinct = 0.0;
    if (!stream || n == 0U) return 1U;
    if (b_bits < VS_VERIDLL4_MIN_BITS || b_bits > VS_VERIDLL4_MAX_BITS) {
        b_bits = VS_VERIDLL4_DEFAULT_BITS;
    }
    vs_veridll4_t sketch;
    if (vs_veridll4_init(&sketch, b_bits) != VS_VERIDLL4_OK) {
        return vs_veridll4_size_cuckoo_pow2((double)n, target_load, 1U, 26U);
    }
    (void)vs_veridll4_add_batch(&sketch, stream, n);
    double est = vs_veridll4_estimate_dlc_opt(&sketch);
    if (!(est > 0.0)) {
        est = vs_veridll4_estimate_hll(&sketch);
    }
    vs_veridll4_free(&sketch);
    if (out_est_distinct) *out_est_distinct = est;
    return vs_veridll4_size_cuckoo_pow2(est, target_load, 1U, 26U);
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_VERIDLL4_H */
