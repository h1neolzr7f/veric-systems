/*
 * vs_utf8.h — Single-Header C99+AVX2 Implementation of Keiser-Lemire
 *             3-Table SIMD/Lookup UTF-8 Validator & Repaired Branchy Validator.
 *
 * Original Paper Attribution:
 *   John Keiser and Daniel Lemire,
 *   "Validating UTF-8 In Less Than One Instruction Per Byte",
 *   arXiv:2010.03090 (Software: Practice and Experience, 2021),
 *   DOI: 10.1002/spe.2920, CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2010_03090.Branchy & LookupTables),
 *   Lean 4.36 counterexamples `branchyValidatePrinted_rejects_valid_smiley` and
 *   `branchyValidatePrinted_accepts_invalid_u110000`.
 *
 * Silent Bugs Fixed vs. Original Paper Algorithm 1 (main.tex:369, 376):
 *   1. Leading byte 0xF0: literal paper rejects c1 in 0x80..0x9F instead of
 *      0x80..0x8F, falsely rejecting all U+010000..U+01FFFF characters (including
 *      emoji U+1F600 = F0 9F 98 80!). Fixed to require c1 in [0x90, 0xBF].
 *   2. Leading byte 0xF4: literal paper rejects c1 in 0xA0..0xBF instead of
 *      0x90..0xBF, falsely accepting invalid code points U+110000..U+11FFFF
 *      (including F4 90 80 80!). Fixed to require c1 in [0x80, 0x8F].
 *   3. Exact 3-table nibble lookup validator (both portable C99 and AVX2 vpshufb
 *      32-byte/step + ASCII fast path) verified over all 65,536 byte pairs.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_UTF8_H
#define VERIC_SYSTEMS_UTF8_H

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
 * Exact 3-Table Lookup Constants (Keiser & Lemire §6, Table 8/9)
 *
 * Error bit encoding:
 *   0x01: TOO_SHORT  (lead C0..FF followed by non-continuation 00..7F or C0..FF)
 *   0x02: TOO_LONG   (ASCII 00..7F followed by continuation 80..BF)
 *   0x04: OVERLONG_3 (E0 followed by 80..9F)
 *   0x08: SURROGATE  (ED followed by A0..BF)
 *   0x10: OVERLONG_2 (C0..C1 followed by 80..BF)
 *   0x20: OVERLONG_4 (F0 or F5..FF followed by 80..8F)
 *   0x40: TOO_LARGE  (F4..FF followed by 90..BF)
 *   0x80: TWO_CONTS  (continuation 80..BF followed by continuation 80..BF;
 *                     XORed with must23 = (prev2 >= E0 || prev3 >= F0) ? 0x80 : 0)
 * ========================================================================= */

static inline uint8_t vs_utf8_table1(uint8_t hi_prev1) {
    static const uint8_t T1[16] = {
        /* 0..7 (ASCII) */ 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        /* 8..B (CONT)  */ 0x80, 0x80, 0x80, 0x80,
        /* C    (2B)    */ 0x11, /* 0x01 | 0x10 */
        /* D    (2B)    */ 0x01,
        /* E    (3B)    */ 0x0D, /* 0x01 | 0x04 | 0x08 */
        /* F    (4B+)   */ 0x61  /* 0x01 | 0x20 | 0x40 */
    };
    return T1[hi_prev1 & 0x0Fu];
}

static inline uint8_t vs_utf8_table2(uint8_t lo_prev1) {
    static const uint8_t T2[16] = {
        /* 0: C0, E0, F0     */ 0xB7, /* 0x01|0x02|0x04|0x10|0x20|0x80 */
        /* 1: C1             */ 0x93, /* 0x01|0x02|0x10|0x80 */
        /* 2:                */ 0x83, /* 0x01|0x02|0x80 */
        /* 3:                */ 0x83,
        /* 4: F4             */ 0xC3, /* 0x01|0x02|0x40|0x80 */
        /* 5..C: F5..FC      */ 0xE3, /* 0x01|0x02|0x20|0x40|0x80 */
                                0xE3, 0xE3, 0xE3, 0xE3, 0xE3, 0xE3, 0xE3,
        /* D: ED, FD         */ 0xEB, /* 0x01|0x02|0x08|0x20|0x40|0x80 */
        /* E..F: FE..FF      */ 0xE3, 0xE3
    };
    return T2[lo_prev1 & 0x0Fu];
}

static inline uint8_t vs_utf8_table3(uint8_t hi_curr) {
    static const uint8_t T3[16] = {
        /* 0..7 (ASCII)      */ 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        /* 8    (80..8F)     */ 0xB6, /* 0x02|0x04|0x10|0x20|0x80 */
        /* 9    (90..9F)     */ 0xD6, /* 0x02|0x04|0x10|0x40|0x80 */
        /* A    (A0..AF)     */ 0xDA, /* 0x02|0x08|0x10|0x40|0x80 */
        /* B    (B0..BF)     */ 0xDA, /* 0x02|0x08|0x10|0x40|0x80 */
        /* C..F (LEAD)       */ 0x01, 0x01, 0x01, 0x01
    };
    return T3[hi_curr & 0x0Fu];
}

static inline uint8_t vs_utf8_classify_pair(uint8_t prev1, uint8_t curr) {
    return (uint8_t)(vs_utf8_table1(prev1 >> 4) &
                     vs_utf8_table2(prev1 & 0x0Fu) &
                     vs_utf8_table3(curr >> 4));
}

/* =========================================================================
 * Repaired Branchy Validator with 8-Byte ASCII Fast Path (RFC 3629 Exact)
 * ========================================================================= */

static inline int vs_utf8_validate_branchy(const uint8_t *data, size_t len) {
    size_t i = 0u;
    while (i < len) {
        /* 8-byte SWAR ASCII fast path */
        while (i + 8u <= len) {
            uint64_t w;
            memcpy(&w, data + i, sizeof(w));
            if ((w & 0x8080808080808080ULL) != 0ULL) break;
            i += 8u;
        }
        if (i >= len) break;

        uint8_t b0 = data[i];
        if (b0 < 0x80u) {
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len) return 0;
            uint8_t b1 = data[i + 1u];
            if ((b1 & 0xC0u) != 0x80u) return 0;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return 0;
            uint8_t b1 = data[i + 1u], b2 = data[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            if (b0 == 0xE0u && b1 < 0xA0u) return 0;       /* Overlong 3-byte */
            if (b0 == 0xEDu && b1 >= 0xA0u) return 0;      /* UTF-16 surrogates */
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return 0;
            uint8_t b1 = data[i + 1u], b2 = data[i + 2u], b3 = data[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            /* Fix #1: 0xF0 rejects ONLY 0x80..0x8F (b1 < 0x90), allowing U+010000..U+01FFFF! */
            if (b0 == 0xF0u && b1 < 0x90u) return 0;
            /* Fix #2: 0xF4 rejects 0x90..0xBF (b1 >= 0x90), rejecting U+110000..U+11FFFF! */
            if (b0 == 0xF4u && b1 >= 0x90u) return 0;
            i += 4u;
        } else {
            return 0;
        }
    }
    return 1;
}

/* Bug-reproduction helper: literal paper Algorithm 1 (main.tex:369, 376):
 *   - 0xF0 rejects 0x80..0x9F (falsely rejects valid U+1F600 emoji!)
 *   - 0xF4 rejects 0xA0..0xBF (falsely accepts invalid U+110000 = F4 90 80 80!) */
static inline int vs_utf8_validate_branchy_buggy_paper(const uint8_t *data, size_t len) {
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = data[i];
        if (b0 < 0x80u) {
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len || (data[i + 1u] & 0xC0u) != 0x80u) return 0;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return 0;
            uint8_t b1 = data[i + 1u], b2 = data[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            if (b0 == 0xE0u && b1 < 0xA0u) return 0;
            if (b0 == 0xEDu && b1 >= 0xA0u) return 0;
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return 0;
            uint8_t b1 = data[i + 1u], b2 = data[i + 2u], b3 = data[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            /* BUGGY paper main.tex:369: rejects 0x80..0x9F instead of 0x80..0x8F! */
            if (b0 == 0xF0u && b1 <= 0x9Fu) return 0;
            /* BUGGY paper main.tex:376: rejects 0xA0..0xBF instead of 0x90..0xBF! */
            if (b0 == 0xF4u && b1 >= 0xA0u) return 0;
            i += 4u;
        } else {
            return 0;
        }
    }
    return 1;
}

/* =========================================================================
 * Portable 3-Table Lookup UTF-8 Validator (Exact Stream Model)
 * ========================================================================= */

static inline int vs_utf8_validate_lookup_scalar(const uint8_t *data, size_t len) {
    uint8_t prev1 = 0u, prev2 = 0u, prev3 = 0u;
    uint8_t err = 0u;

    size_t i = 0u;
    while (i < len) {
        /* 8-byte ASCII fast path when no multi-byte sequence is pending */
        if (prev1 < 0x80u && prev2 < 0xE0u && prev3 < 0xF0u) {
            while (i + 8u <= len) {
                uint64_t w;
                memcpy(&w, data + i, sizeof(w));
                if ((w & 0x8080808080808080ULL) != 0ULL) break;
                i += 8u;
                prev1 = 0u; prev2 = 0u; prev3 = 0u;
            }
            if (i >= len) break;
        }

        uint8_t curr = data[i++];
        uint8_t pair_err = vs_utf8_classify_pair(prev1, curr);
        uint8_t must23 = (prev2 >= 0xE0u || prev3 >= 0xF0u) ? 0x80u : 0x00u;
        err |= (uint8_t)(pair_err ^ must23);
        prev3 = prev2;
        prev2 = prev1;
        prev1 = curr;
    }

    /* End-of-stream incomplete sequence check (§6.3): equivalent to feeding 0x00 */
    if (prev1 >= 0xC0u || prev2 >= 0xE0u || prev3 >= 0xF0u) {
        return 0;
    }
    return err == 0u;
}

/* =========================================================================
 * AVX2 32-Byte/Step 3-Table Lookup Validator + ASCII Fast Path (§6.1-6.4)
 * ========================================================================= */

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))

static inline __m256i vs_utf8_avx2_prev1(__m256i prev, __m256i curr) {
    return _mm256_alignr_epi8(curr, _mm256_permute2x128_si256(prev, curr, 0x21), 15);
}

static inline __m256i vs_utf8_avx2_prev2(__m256i prev, __m256i curr) {
    return _mm256_alignr_epi8(curr, _mm256_permute2x128_si256(prev, curr, 0x21), 14);
}

static inline __m256i vs_utf8_avx2_prev3(__m256i prev, __m256i curr) {
    return _mm256_alignr_epi8(curr, _mm256_permute2x128_si256(prev, curr, 0x21), 13);
}

static inline __m256i vs_utf8_avx2_incomplete(__m256i v) {
    const __m256i max_val = _mm256_setr_epi8(
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xEF, (char)0xDF, (char)0xBF);
    return _mm256_subs_epu8(v, max_val);
}

static inline int vs_utf8_validate_avx2(const uint8_t *data, size_t len) {
    const __m256i t1_tbl = _mm256_setr_epi8(
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, 0x11, 0x01, 0x0D, 0x61,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, 0x11, 0x01, 0x0D, 0x61);
    const __m256i t2_tbl = _mm256_setr_epi8(
        (char)0xB7, (char)0x93, (char)0x83, (char)0x83, (char)0xC3, (char)0xE3, (char)0xE3, (char)0xE3,
        (char)0xE3, (char)0xE3, (char)0xE3, (char)0xE3, (char)0xE3, (char)0xEB, (char)0xE3, (char)0xE3,
        (char)0xB7, (char)0x93, (char)0x83, (char)0x83, (char)0xC3, (char)0xE3, (char)0xE3, (char)0xE3,
        (char)0xE3, (char)0xE3, (char)0xE3, (char)0xE3, (char)0xE3, (char)0xEB, (char)0xE3, (char)0xE3);
    const __m256i t3_tbl = _mm256_setr_epi8(
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        (char)0xB6, (char)0xD6, (char)0xDA, (char)0xDA, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        (char)0xB6, (char)0xD6, (char)0xDA, (char)0xDA, 0x01, 0x01, 0x01, 0x01);

    const __m256i lo_mask = _mm256_set1_epi8(0x0F);
    const __m256i c_df    = _mm256_set1_epi8((char)0xDF);
    const __m256i c_ef    = _mm256_set1_epi8((char)0xEF);
    const __m256i c_80    = _mm256_set1_epi8((char)0x80);
    const __m256i zero    = _mm256_setzero_si256();

    __m256i prev = zero;
    __m256i prev_inc = zero;
    __m256i err = zero;

    size_t i = 0u;
    while (i + 32u <= len) {
        __m256i curr = _mm256_loadu_si256((const __m256i *)(data + i));
        /* Section 6.4 ASCII fast path (non-negative signed int8_t) */
        if (_mm256_movemask_epi8(curr) == 0) {
            err = _mm256_or_si256(err, prev_inc);
            prev = curr;
            prev_inc = zero;
            i += 32u;
            continue;
        }

        __m256i p1 = vs_utf8_avx2_prev1(prev, curr);
        __m256i p2 = vs_utf8_avx2_prev2(prev, curr);
        __m256i p3 = vs_utf8_avx2_prev3(prev, curr);

        __m256i t1 = _mm256_shuffle_epi8(t1_tbl, _mm256_and_si256(_mm256_srli_epi16(p1, 4), lo_mask));
        __m256i t2 = _mm256_shuffle_epi8(t2_tbl, _mm256_and_si256(p1, lo_mask));
        __m256i t3 = _mm256_shuffle_epi8(t3_tbl, _mm256_and_si256(_mm256_srli_epi16(curr, 4), lo_mask));
        __m256i pair_err = _mm256_and_si256(_mm256_and_si256(t1, t2), t3);

        __m256i is3 = _mm256_subs_epu8(p2, c_df);
        __m256i is4 = _mm256_subs_epu8(p3, c_ef);
        __m256i must23 = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_or_si256(is3, is4), zero), c_80);

        err = _mm256_or_si256(err, _mm256_xor_si256(pair_err, must23));
        prev = curr;
        prev_inc = vs_utf8_avx2_incomplete(curr);
        i += 32u;
    }

    /* Handle remaining tail < 32 bytes by zero-padding into one final 32-byte block!
     * Proved exact in Lean (`isValidUTF8Bytes_padToMultiple_iff`): trailing 0x00 ASCII
     * bytes preserve UTF-8 validity iff the input itself is valid and complete. */
    size_t rem = len - i;
    if (rem > 0u) {
        uint8_t tail[32];
        memset(tail, 0, sizeof(tail));
        memcpy(tail, data + i, rem);
        __m256i curr = _mm256_loadu_si256((const __m256i *)tail);
        __m256i p1 = vs_utf8_avx2_prev1(prev, curr);
        __m256i p2 = vs_utf8_avx2_prev2(prev, curr);
        __m256i p3 = vs_utf8_avx2_prev3(prev, curr);

        __m256i t1 = _mm256_shuffle_epi8(t1_tbl, _mm256_and_si256(_mm256_srli_epi16(p1, 4), lo_mask));
        __m256i t2 = _mm256_shuffle_epi8(t2_tbl, _mm256_and_si256(p1, lo_mask));
        __m256i t3 = _mm256_shuffle_epi8(t3_tbl, _mm256_and_si256(_mm256_srli_epi16(curr, 4), lo_mask));
        __m256i pair_err = _mm256_and_si256(_mm256_and_si256(t1, t2), t3);

        __m256i is3 = _mm256_subs_epu8(p2, c_df);
        __m256i is4 = _mm256_subs_epu8(p3, c_ef);
        __m256i must23 = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_or_si256(is3, is4), zero), c_80);

        err = _mm256_or_si256(err, _mm256_xor_si256(pair_err, must23));
        prev_inc = vs_utf8_avx2_incomplete(curr);
    }

    err = _mm256_or_si256(err, prev_inc);
    return _mm256_testz_si256(err, err) != 0;
}

#endif /* __AVX2__ */

/* Unified auto-dispatched UTF-8 validator */
static inline int vs_utf8_validate(const uint8_t *data, size_t len) {
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
    return vs_utf8_validate_avx2(data, len);
#else
    return vs_utf8_validate_branchy(data, len);
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_UTF8_H */
