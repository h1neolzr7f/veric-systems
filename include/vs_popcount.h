/*
 * vs_popcount.h — Single-Header C99+AVX2 Implementation of Harley-Seal CSA,
 *                 Muła AVX2 Nibble-LUT, and Repaired Lauradoux12 Popcount.
 *
 * Original Paper Attribution:
 *   Wojciech Muła, Nathan Kurz, and Daniel Lemire,
 *   "Faster Population Counts Using AVX2 Instructions",
 *   arXiv:1611.07612 (The Computer Journal, 2018), DOI: 10.1093/comjnl/bxx046, CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_1611_07612.ScalarAlgorithms & SimdAlgorithms),
 *   Lean 4.36 counterexamples `lauradoux12Raw_counterexample` and `avx2MulaBatch_overflow_at_32`.
 *
 * Silent Bugs & Sharp Bounds Enforced:
 *   1. Lauradoux Fig. 5 missing final 32-bit mask (main.tex:373-374):
 *      Omitting `& 0x00000000FFFFFFFFULL` leaves the upper-half count in bits 32..63
 *      (on `[0x8000000000000000ULL, 0, ..., 0]`, returns 2^32 + 1 instead of 1!).
 *      `vs_popcount_lauradoux12` applies the sharp mask unconditionally.
 *   2. Muła AVX2 8-bit lane accumulator overflow bound (Fig. 10):
 *      Strictly flushes every <= 31 vectors (specifically 30 vectors max per batch)
 *      before `vpsadbw` horizontal sum, preventing silent mod-256 wraparound at 32.
 *   3. 16-vector AVX2 Harley-Seal CSA tree (Fig. 12) + 16-word Scalar Harley-Seal (Fig. 8)
 *      + Jaccard similarity (Fig. 13).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_POPCOUNT_H
#define VERIC_SYSTEMS_POPCOUNT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Wilkes-Wheeler-Gill 64-bit SWAR Popcount (Fig. 3)
 * ========================================================================= */

static inline uint64_t vs_popcount_u64_swar(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (x * 0x0101010101010101ULL) >> 56;
}

static inline uint64_t vs_popcount_u64_fast(uint64_t x) {
#if defined(__POPCNT__) && (defined(__GNUC__) || defined(__clang__))
    return (uint64_t)__builtin_popcountll(x);
#else
    return vs_popcount_u64_swar(x);
#endif
}

/* =========================================================================
 * Lauradoux 12-Word Popcount (Fig. 5) — Repaired + Bug Reproduction Helper
 * ========================================================================= */

static inline uint64_t vs_popcount_lauradoux12_raw_core(const uint64_t buf[12]) {
    const uint64_t m1 = 0x5555555555555555ULL;
    const uint64_t m2 = 0x3333333333333333ULL;
    const uint64_t m4 = 0x0F0F0F0F0F0F0F0FULL;
    const uint64_t m8 = 0x00FF00FF00FF00FFULL;
    const uint64_t m16 = 0x0000FFFF0000FFFFULL;

    uint64_t acc = 0ULL;
    for (int i = 0; i < 12; i += 3) {
        uint64_t c1 = buf[i];
        uint64_t c2 = buf[i + 1];
        uint64_t half1 = buf[i + 2] & m1;
        uint64_t half2 = (buf[i + 2] >> 1) & m1;

        c1 -= (c1 >> 1) & m1;
        c2 -= (c2 >> 1) & m1;
        c1 += half1;
        c2 += half2;

        c1 = (c1 & m2) + ((c1 >> 2) & m2);
        c1 += (c2 & m2) + ((c2 >> 2) & m2);
        acc += (c1 & m4) + ((c1 >> 4) & m4);
    }

    acc = (acc & m8) + ((acc >> 8) & m8);
    acc = (acc + (acc >> 16)) & m16;
    acc = acc + (acc >> 32);
    return acc;
}

/* Bug-reproduction helper: literal Fig. 5 (main.tex:373-374) WITHOUT final 32-bit mask.
 * On `[0x8000000000000000ULL, 0, ..., 0]`, returns `4294967297` (2^32 + 1) instead of 1! */
static inline uint64_t vs_popcount_lauradoux12_buggy_paper(const uint64_t buf[12]) {
    return vs_popcount_lauradoux12_raw_core(buf);
}

/* Repaired Lauradoux12: applies sharp 32-bit mask `& 0x00000000FFFFFFFFULL`. */
static inline uint64_t vs_popcount_lauradoux12(const uint64_t buf[12]) {
    return vs_popcount_lauradoux12_raw_core(buf) & 0x00000000FFFFFFFFULL;
}

/* =========================================================================
 * 16-Word Scalar Harley-Seal CSA Popcount (Fig. 6 & Fig. 8)
 * ========================================================================= */

static inline void vs_csa_u64(uint64_t *h, uint64_t *l, uint64_t a, uint64_t b, uint64_t c) {
    uint64_t u = a ^ b;
    *h = (a & b) | (u & c);
    *l = u ^ c;
}

static inline uint64_t vs_popcount_harley_seal_scalar(const uint64_t *data, size_t n_words) {
    uint64_t total = 0ULL;
    uint64_t ones = 0ULL, twos = 0ULL, fours = 0ULL, eights = 0ULL;
    size_t i = 0u;

    for (; i + 16u <= n_words; i += 16u) {
        uint64_t twosA, twosB, foursA, foursB, eightsA, eightsB, sixteens;
        vs_csa_u64(&twosA, &ones, ones, data[i + 0],  data[i + 1]);
        vs_csa_u64(&twosB, &ones, ones, data[i + 2],  data[i + 3]);
        vs_csa_u64(&foursA, &twos, twos, twosA, twosB);

        vs_csa_u64(&twosA, &ones, ones, data[i + 4],  data[i + 5]);
        vs_csa_u64(&twosB, &ones, ones, data[i + 6],  data[i + 7]);
        vs_csa_u64(&foursB, &twos, twos, twosA, twosB);
        vs_csa_u64(&eightsA, &fours, fours, foursA, foursB);

        vs_csa_u64(&twosA, &ones, ones, data[i + 8],  data[i + 9]);
        vs_csa_u64(&twosB, &ones, ones, data[i + 10], data[i + 11]);
        vs_csa_u64(&foursA, &twos, twos, twosA, twosB);

        vs_csa_u64(&twosA, &ones, ones, data[i + 12], data[i + 13]);
        vs_csa_u64(&twosB, &ones, ones, data[i + 14], data[i + 15]);
        vs_csa_u64(&foursB, &twos, twos, twosA, twosB);
        vs_csa_u64(&eightsB, &fours, fours, foursA, foursB);

        vs_csa_u64(&sixteens, &eights, eights, eightsA, eightsB);
        total += vs_popcount_u64_fast(sixteens);
    }

    total = 16ULL * total +
            8ULL * vs_popcount_u64_fast(eights) +
            4ULL * vs_popcount_u64_fast(fours) +
            2ULL * vs_popcount_u64_fast(twos) +
            vs_popcount_u64_fast(ones);

    for (; i < n_words; ++i) {
        total += vs_popcount_u64_fast(data[i]);
    }
    return total;
}

/* =========================================================================
 * AVX2 Muła Nibble-LUT (Fig. 10) & 16-Vector AVX2 Harley-Seal CSA (Fig. 12)
 * ========================================================================= */

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))

static inline __m256i vs_avx2_popcnt_bytes(__m256i v) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    __m256i lo = _mm256_and_si256(v, low_mask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
}

static inline uint64_t vs_avx2_hsum_u64(__m256i v) {
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

/* AVX2 Muła popcount enforcing the strict <= 31 iteration flush bound (batch = 31 max)! */
static inline uint64_t vs_popcount_avx2_mula(const uint8_t *data, size_t n_bytes) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i total = zero;
    size_t i = 0u;

    /* Batch size strictly <= 31 (max byte value 31 * 8 = 248 <= 255; 32 * 8 = 256 overflows!). */
    while (i + 32u <= n_bytes) {
        __m256i local = zero;
        size_t limit = i + 31u * 32u;
        if (limit > n_bytes) limit = n_bytes - ((n_bytes - i) % 32u);
        for (; i < limit; i += 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(data + i));
            local = _mm256_add_epi8(local, vs_avx2_popcnt_bytes(v));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(local, zero));
    }

    uint64_t res = vs_avx2_hsum_u64(total);
    while (i + 8u <= n_bytes) {
        uint64_t w;
        memcpy(&w, data + i, 8u);
        res += vs_popcount_u64_fast(w);
        i += 8u;
    }
    while (i < n_bytes) {
        res += vs_popcount_u64_fast((uint64_t)data[i++]);
    }
    return res;
}

static inline void vs_csa_avx2(__m256i *h, __m256i *l, __m256i a, __m256i b, __m256i c) {
    __m256i u = _mm256_xor_si256(a, b);
    *h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    *l = _mm256_xor_si256(u, c);
}

static inline __m256i vs_avx2_popcnt_u64_lanes(__m256i v) {
    return _mm256_sad_epu8(vs_avx2_popcnt_bytes(v), _mm256_setzero_si256());
}

/* 16-Vector AVX2 Harley-Seal CSA Popcount (Fig. 12): 512 bytes per CSA tree! */
static inline uint64_t vs_popcount_avx2_harley_seal(const uint8_t *data, size_t n_bytes) {
    __m256i total = _mm256_setzero_si256();
    __m256i ones = _mm256_setzero_si256();
    __m256i twos = _mm256_setzero_si256();
    __m256i fours = _mm256_setzero_si256();
    __m256i eights = _mm256_setzero_si256();

    size_t i = 0u;
    for (; i + 512u <= n_bytes; i += 512u) {
        const __m256i *p = (const __m256i *)(data + i);
        __m256i twosA, twosB, foursA, foursB, eightsA, eightsB, sixteens;

        vs_csa_avx2(&twosA, &ones, ones, _mm256_loadu_si256(p + 0),  _mm256_loadu_si256(p + 1));
        vs_csa_avx2(&twosB, &ones, ones, _mm256_loadu_si256(p + 2),  _mm256_loadu_si256(p + 3));
        vs_csa_avx2(&foursA, &twos, twos, twosA, twosB);

        vs_csa_avx2(&twosA, &ones, ones, _mm256_loadu_si256(p + 4),  _mm256_loadu_si256(p + 5));
        vs_csa_avx2(&twosB, &ones, ones, _mm256_loadu_si256(p + 6),  _mm256_loadu_si256(p + 7));
        vs_csa_avx2(&foursB, &twos, twos, twosA, twosB);
        vs_csa_avx2(&eightsA, &fours, fours, foursA, foursB);

        vs_csa_avx2(&twosA, &ones, ones, _mm256_loadu_si256(p + 8),  _mm256_loadu_si256(p + 9));
        vs_csa_avx2(&twosB, &ones, ones, _mm256_loadu_si256(p + 10), _mm256_loadu_si256(p + 11));
        vs_csa_avx2(&foursA, &twos, twos, twosA, twosB);

        vs_csa_avx2(&twosA, &ones, ones, _mm256_loadu_si256(p + 12), _mm256_loadu_si256(p + 13));
        vs_csa_avx2(&twosB, &ones, ones, _mm256_loadu_si256(p + 14), _mm256_loadu_si256(p + 15));
        vs_csa_avx2(&foursB, &twos, twos, twosA, twosB);
        vs_csa_avx2(&eightsB, &fours, fours, foursA, foursB);

        vs_csa_avx2(&sixteens, &eights, eights, eightsA, eightsB);
        total = _mm256_add_epi64(total, vs_avx2_popcnt_u64_lanes(sixteens));
    }

    total = _mm256_slli_epi64(total, 4);
    total = _mm256_add_epi64(total, _mm256_slli_epi64(vs_avx2_popcnt_u64_lanes(eights), 3));
    total = _mm256_add_epi64(total, _mm256_slli_epi64(vs_avx2_popcnt_u64_lanes(fours), 2));
    total = _mm256_add_epi64(total, _mm256_slli_epi64(vs_avx2_popcnt_u64_lanes(twos), 1));
    total = _mm256_add_epi64(total, vs_avx2_popcnt_u64_lanes(ones));

    uint64_t res = vs_avx2_hsum_u64(total);
    if (i < n_bytes) {
        res += vs_popcount_avx2_mula(data + i, n_bytes - i);
    }
    return res;
}

#endif /* __AVX2__ */

/* Unified auto-dispatched high-throughput byte-array popcount */
static inline uint64_t vs_popcount_bytes(const uint8_t *data, size_t n_bytes) {
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
    return vs_popcount_avx2_harley_seal(data, n_bytes);
#else
    size_t n_words = n_bytes / 8u;
    uint64_t res = 0ULL;
    /* Copy-safe scalar Harley-Seal in 16-word blocks to avoid unaligned UB */
    uint64_t blk[16];
    size_t w = 0u;
    uint64_t total = 0ULL, ones = 0ULL, twos = 0ULL, fours = 0ULL, eights = 0ULL;
    for (; w + 16u <= n_words; w += 16u) {
        memcpy(blk, data + w * 8u, sizeof(blk));
        uint64_t twosA, twosB, foursA, foursB, eightsA, eightsB, sixteens;
        vs_csa_u64(&twosA, &ones, ones, blk[0], blk[1]);
        vs_csa_u64(&twosB, &ones, ones, blk[2], blk[3]);
        vs_csa_u64(&foursA, &twos, twos, twosA, twosB);
        vs_csa_u64(&twosA, &ones, ones, blk[4], blk[5]);
        vs_csa_u64(&twosB, &ones, ones, blk[6], blk[7]);
        vs_csa_u64(&foursB, &twos, twos, twosA, twosB);
        vs_csa_u64(&eightsA, &fours, fours, foursA, foursB);
        vs_csa_u64(&twosA, &ones, ones, blk[8], blk[9]);
        vs_csa_u64(&twosB, &ones, ones, blk[10], blk[11]);
        vs_csa_u64(&foursA, &twos, twos, twosA, twosB);
        vs_csa_u64(&twosA, &ones, ones, blk[12], blk[13]);
        vs_csa_u64(&twosB, &ones, ones, blk[14], blk[15]);
        vs_csa_u64(&foursB, &twos, twos, twosA, twosB);
        vs_csa_u64(&eightsB, &fours, fours, foursA, foursB);
        vs_csa_u64(&sixteens, &eights, eights, eightsA, eightsB);
        total += vs_popcount_u64_fast(sixteens);
    }
    res = 16ULL * total + 8ULL * vs_popcount_u64_fast(eights) +
          4ULL * vs_popcount_u64_fast(fours) + 2ULL * vs_popcount_u64_fast(twos) +
          vs_popcount_u64_fast(ones);
    size_t off = w * 8u;
    for (; off + 8u <= n_bytes; off += 8u) {
        uint64_t v;
        memcpy(&v, data + off, 8u);
        res += vs_popcount_u64_fast(v);
    }
    for (; off < n_bytes; ++off) {
        res += vs_popcount_u64_fast((uint64_t)data[off]);
    }
    return res;
#endif
}

/* Jaccard similarity |A ∩ B| / |A ∪ B| over n_words bitset words (Fig. 13). */
static inline double vs_jaccard_u64(const uint64_t *a, const uint64_t *b, size_t n_words) {
    uint64_t inter = 0ULL, uni = 0ULL;
    for (size_t i = 0u; i < n_words; ++i) {
        inter += vs_popcount_u64_fast(a[i] & b[i]);
        uni += vs_popcount_u64_fast(a[i] | b[i]);
    }
    return (uni == 0ULL) ? 1.0 : ((double)inter / (double)uni);
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_POPCOUNT_H */
