/*
 * test_differential_and_bug_repro.c
 *
 * Comprehensive differential verification suite (100,000+ randomized & adversarial inputs)
 * + Dedicated 9-Bug / 8-Paper Silent-Bug Reproduction Suite & v1.2 Hardening Regression Suite.
 *
 * Build & run under ASan+UBSan:
 *   gcc -std=c99 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
 *       -fno-omit-frame-pointer -Iinclude tests/test_differential_and_bug_repro.c -lm -o test_asan
 *   ./test_asan
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "veric_systems.h"

/* Deterministic PRNG (xorshift64*) for 100% reproducible fuzzing */
static uint64_t g_rng = 0x123456789ABCDEF0ULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static size_t g_checks = 0u;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

/* =========================================================================
 * Naive Auditable Reference Oracles
 * ========================================================================= */

static uint64_t ref_bit_rank1(const uint8_t *bits, uint64_t q) {
    uint64_t c = 0ULL;
    for (uint64_t i = 0; i < q; ++i) {
        c += (bits[i >> 3] >> (i & 7u)) & 1u;
    }
    return c;
}

static uint64_t ref_quad_rank1(const uint8_t *syms, uint64_t q, uint8_t sym) {
    uint64_t c = 0ULL;
    for (uint64_t i = 0; i < q; ++i) {
        if ((syms[i] & 3u) == sym) c++;
    }
    return c;
}

static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t ka = *(const uint64_t *)a;
    uint64_t kb = *(const uint64_t *)b;
    return (ka > kb) - (ka < kb);
}

static int cmp_kv64_stable(const void *a, const void *b) {
    const vs_kv64_t *ka = (const vs_kv64_t *)a;
    const vs_kv64_t *kb = (const vs_kv64_t *)b;
    if (ka->key < kb->key) return -1;
    if (ka->key > kb->key) return 1;
    if (ka->val < kb->val) return -1;
    if (ka->val > kb->val) return 1;
    return 0;
}

static uint64_t ref_popcount_bytes(const uint8_t *data, size_t n) {
    uint64_t total = 0ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint8_t b = data[i];
        for (int k = 0; k < 8; ++k) total += (b >> k) & 1u;
    }
    return total;
}

/* Independent RFC 3629 codepoint-decoding UTF-8 oracle */
static int ref_utf8_rfc3629(const uint8_t *s, size_t len) {
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = s[i];
        if (b0 <= 0x7Fu) {
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len) return 0;
            uint8_t b1 = s[i + 1u];
            if (b1 < 0x80u || b1 > 0xBFu) return 0;
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp < 0x80u || cp > 0x7FFu) return 0;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u];
            if (b1 < 0x80u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu) return 0;
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                          ((uint32_t)(b1 & 0x3Fu) << 6) |
                          (uint32_t)(b2 & 0x3Fu);
            if (cp < 0x800u || cp > 0xFFFFu) return 0;
            if (cp >= 0xD800u && cp <= 0xDFFFu) return 0; /* Surrogates */
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u], b3 = s[i + 3u];
            if (b1 < 0x80u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu || b3 < 0x80u || b3 > 0xBFu) return 0;
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                          ((uint32_t)(b1 & 0x3Fu) << 12) |
                          ((uint32_t)(b2 & 0x3Fu) << 6) |
                          (uint32_t)(b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return 0;
            i += 4u;
        } else {
            return 0;
        }
    }
    return 1;
}

/* =========================================================================
 * PART 1: Dedicated 9-Bug Silent-Bug Reproduction Suite (8 Papers)
 * ========================================================================= */

static void test_9_bug_reproductions(void) {
    printf("=== [PART 1] 9-Bug Silent-Bug Reproduction Suite (8 Papers) ===\n");

    /* ---------------------------------------------------------------------
     * Bug 1: QuadRank (arXiv:2602.04103, Appendix B)
     *   - Threshold bug (j < 256*i + 63488 vs local_j < 128)
     *   - Lower-half bias mismatch (+63248 vs -63488 => -240 error)
     *   - Superblock count floor(n/S') == 0 for 0 < n < 126976
     * --------------------------------------------------------------------- */
    {
        uint64_t n = 150000u; /* > S' = 126976 so both lower & upper halves exist */
        uint8_t *bits = (uint8_t *)calloc((size_t)((n + 7u) / 8u), 1u);
        CHECK(bits != NULL);
        for (uint64_t i = 0; i < n; ++i) {
            if ((i % 3u) == 0u) bits[i >> 3] |= (uint8_t)(1u << (i & 7u));
        }
        vs_paired_birank16_t br;
        CHECK(vs_paired_birank16_build(&br, bits, n) == 0);

        /* Lower-half query q = 1000: paper bias mismatch is off by -240 */
        uint64_t true_lo = ref_bit_rank1(bits, 1000u);
        int64_t buggy_lo = vs_paired_birank16_rank1_buggy_paper(&br, 1000u, 0);
        uint64_t fixed_lo = vs_paired_birank16_rank1(&br, 1000u);
        CHECK(buggy_lo == (int64_t)true_lo - 240);
        CHECK(fixed_lo == true_lo);

        /* Upper-half query q = 80000: paper threshold bug overshoots by +63248 */
        uint64_t true_hi = ref_bit_rank1(bits, 80000u);
        int64_t buggy_hi = vs_paired_birank16_rank1_buggy_paper(&br, 80000u, 1);
        uint64_t fixed_hi = vs_paired_birank16_rank1(&br, 80000u);
        CHECK(buggy_hi == (int64_t)true_hi + 63248);
        CHECK(fixed_hi == true_hi);

        /* Small bitvector n = 100 < S': paper floor(100 / 126976) == 0 superblocks! */
        vs_paired_birank16_t br_small;
        CHECK(vs_paired_birank16_build(&br_small, bits, 100u) == 0);
        CHECK(br_small.num_supers == 1u);
        CHECK(vs_paired_birank16_rank1(&br_small, 100u) == ref_bit_rank1(bits, 100u));

        vs_paired_birank16_free(&br_small);
        vs_paired_birank16_free(&br);
        free(bits);
        printf("  [PASS] Bug 1 (QuadRank arXiv:2602.04103): reproduced -240 bias & +63248 threshold bugs; fixed passes.\n");
    }

    /* ---------------------------------------------------------------------
     * Bug 2: Parallel O(sqrt(n)) LSD Radix Sort (arXiv:2607.05302, Alg 7 & §4.2)
     *   - Alg 7 `j_out = i_in - sigma` overwrites live data (20 -> 10)
     *   - §4.2 alignment `2^(q*r)` vs `2^(q+r)` counterexample (q=2, r=1, T=4)
     * --------------------------------------------------------------------- */
    {
        uint64_t buggy[4], fixed[4];
        vs_radix_finalize_buggy_repro(buggy, fixed);
        /* Paper's i_in - sigma overwrote [20, 21] with [10, 11] => buggy = [10, 11, 10, 11]! */
        CHECK(buggy[0] == 10u && buggy[1] == 11u && buggy[2] == 10u && buggy[3] == 11u);
        /* Fixed i_in + sigma evacuates A[0..1] properly => fixed = [10, 11, 20, 21]! */
        CHECK(fixed[0] == 10u && fixed[1] == 11u && fixed[2] == 20u && fixed[3] == 21u);

        /* Alignment counterexample: q=2, r=1 -> 2^(q*r)=4 does NOT satisfy (T>>1)%4==0, whereas 2^(q+r)=8 DOES! */
        uint64_t T_buggy = 1ULL << (2u * 1u); /* 4 */
        uint64_t T_fixed = (uint64_t)vs_radix_align_pow_add(2u, 1u); /* 8 */
        CHECK(((T_buggy >> 1u) % (1ULL << 2u)) != 0u);
        CHECK(((T_fixed >> 1u) % (1ULL << 2u)) == 0u);
        printf("  [PASS] Bug 2 (Radix Sort arXiv:2607.05302): reproduced Alg 7 data overwrite (20->10) & 2^(qr) align bug; fixed passes.\n");
    }

    /* ---------------------------------------------------------------------
     * Bug 3: PtrHash CacheLineEF (arXiv:2502.15539, §3.4 sharpness 21504 vs 21505)
     *   - v_0 = 255, v_43 = 21759 (span 21504): bit_pos = 127 < 128 => OK
     *   - v_0 = 255, v_43 = 21760 (span 21505): bit_pos = 128 >= 128 => REJECTED cleanly!
     * --------------------------------------------------------------------- */
    {
        uint64_t ok_vals[44], ovf_vals[44];
        for (size_t i = 0; i < 44u; ++i) {
            ok_vals[i] = 255u;
            ovf_vals[i] = 255u;
        }
        ok_vals[43] = 255u + 21504u;  /* 21759: (21759>>8)-0 + 43 = 84 + 43 = 127 < 128 */
        ovf_vals[43] = 255u + 21505u; /* 21760: (21760>>8)-0 + 43 = 85 + 43 = 128 OVERFLOW! */

        vs_clef_chunk_t chunk;
        CHECK(vs_clef_encode_chunk(&chunk, ok_vals, 44u) == VS_CLEF_OK);
        CHECK(vs_clef_lookup_chunk(&chunk, 0u) == 255u);
        CHECK(vs_clef_lookup_chunk(&chunk, 43u) == 21759u);
        CHECK(vs_clef_encode_chunk(&chunk, ovf_vals, 44u) == VS_CLEF_ERR_SPAN_OVF);

        /* Multi-chunk vs_clef_t automatically falls back without data loss on 21505 span */
        vs_clef_t ef;
        CHECK(vs_clef_build(&ef, ovf_vals, 44u) == VS_CLEF_OK);
        CHECK(ef.fallback != NULL);
        CHECK(vs_clef_get(&ef, 0u) == 255u);
        CHECK(vs_clef_get(&ef, 43u) == 21760u);
        vs_clef_free(&ef);
        printf("  [PASS] Bug 3 (PtrHash CacheLineEF arXiv:2502.15539): verified sharp 21504 OK / 21505 overflow guard.\n");
    }

    /* ---------------------------------------------------------------------
     * Bug 4: Binary Fuse Filter 2-Universal Linear Hash FPR=100% Trap (arXiv:2201.01174 §2)
     * --------------------------------------------------------------------- */
    {
        /* Any GF(2)-linear 2-universal hash maps key=0 to fp=0 across ALL 256 random matrices -> FPR=100%! */
        int linear_fp_hits = 0;
        for (int trial = 0; trial < 256; ++trial) {
            uint8_t rows[8];
            for (int r = 0; r < 8; ++r) rows[r] = (uint8_t)(rng_next() & 0xFFu);
            /* Empty/untouched XOR slots sum to 0 == linear_hash(0) ALWAYS! */
            if (vs_bf_linear_hash_buggy(rows, 0u) == 0u) linear_fp_hits++;
        }
        CHECK(linear_fp_hits == 256); /* 100% false positive rate! */

        /* Our SplitMix64 Binary Fuse Filter has ~1/256 FPR on absent key 0 across 256 seeds */
        uint64_t keys[4] = {101ULL, 202ULL, 303ULL, 404ULL};
        int fixed_fp_hits = 0;
        for (int trial = 0; trial < 256; ++trial) {
            vs_binary_fuse_t bf;
            CHECK(vs_binary_fuse_build(&bf, keys, 4u, 8u) == 0);
            /* Re-seed slightly to measure across independent hash functions */
            bf.seed ^= (uint64_t)trial * 0x9e3779b97f4a7c15ULL;
            if (vs_binary_fuse_contains(&bf, 0ULL)) fixed_fp_hits++;
            vs_binary_fuse_free(&bf);
        }
        CHECK(fixed_fp_hits < 20); /* Expected ~1, nowhere near 256! */
        printf("  [PASS] Bug 4 (Binary Fuse arXiv:2201.01174): reproduced 256/256 (100%%) linear-hash FP on key=0; fixed=%d/256.\n",
               fixed_fp_hits);
    }

    /* ---------------------------------------------------------------------
     * Bug 5: Windowed Cuckoo Filter SWAR Cross-Lane Borrow Bug (arXiv:2505.05847 §4.3)
     * --------------------------------------------------------------------- */
    {
        /* Lane 0 = 0 (empty), Lane 1 = 1 (valid occupied entry: choice=0, off=0, fp=1),
         * Lane 2 = 0x1234, Lane 3 = 0x0001 */
        uint64_t x = 0x0001123400010000ULL;
        uint64_t buggy_mask = vs_cuckoo_swar_zero_mask16_buggy_paper(x);
        uint64_t fixed_mask = vs_cuckoo_swar_zero_mask16(x);
        /* Paper's (x - lo) & (~x) & hi borrows from lane 1 (1 -> 0) and FALSELY sets bit 31! */
        CHECK(buggy_mask == 0x0000000080008000ULL);
        /* Repaired ~((x | hi) - lo) & (~x) & hi sets ONLY bit 15 (lane 0)! */
        CHECK(fixed_mask == 0x0000000000008000ULL);

        /* Also verify 8-byte universal BitVec 64 Mycroft counterexample x = 0x0100ULL
         * (`VeriCSystems.mycroft_swar64_false_positive_counterexample`):
         * lane 0 = 0x00, lane 1 = 0x01 != 0 -> classic Mycroft falsely sets bit 15! */
        uint64_t x8 = 0x0100ULL;
        uint64_t lo8 = 0x0101010101010101ULL;
        uint64_t hi8 = 0x8080808080808080ULL;
        uint64_t mycroft8 = (x8 - lo8) & (~x8) & hi8;
        uint64_t exact8   = vs_cuckoo_swar_zero_mask_gen(x8, lo8, hi8);
        CHECK((mycroft8 & (1ULL << 15)) != 0ULL); /* BUG: false positive on lane 1! */
        CHECK((exact8   & (1ULL << 7))  != 0ULL); /* lane 0 == 0x00 -> true */
        CHECK((exact8   & (1ULL << 15)) == 0ULL); /* lane 1 == 0x01 -> false */

        /* Also verify f2 never returns 0 for any fp in 1..8191 and W >= 2 */
        for (size_t W = 2u; W <= 20u; ++W) {
            for (uint16_t fp = 1u; fp <= 200u; ++fp) {
                size_t off = vs_ck_f2_offset(fp, W, 0xCAFEBABEULL);
                CHECK(off >= 1u && off < W);
            }
        }
        printf("  [PASS] Bug 5 (Cuckoo SWAR arXiv:2505.05847): reproduced 16b & 8b cross-lane borrow false empties; fixed exact.\n");
    }

    /* ---------------------------------------------------------------------
     * Bug 6: SFVInt 8-Byte Mask mval = 63 vs. mval = 95 (arXiv:2403.06898 §3.2)
     * --------------------------------------------------------------------- */
    {
        /* Exact Lean counterexample: v1 = 2^42 (7-byte LEB128), v2 = 0 (1-byte LEB128) */
        uint8_t buf[8];
        size_t n1 = vs_leb128_encode_u64(1ULL << 42, buf);
        size_t n2 = vs_leb128_encode_u64(0ULL, buf + n1);
        CHECK(n1 == 7u && n2 == 1u);
        uint64_t word;
        memcpy(&word, buf, 8u);
        uint64_t mval = vs_sfvint_pext_u64(word, 0x8080808080808080ULL);
        CHECK(mval == 63ULL);

        /* Paper's printed masks (for 6+2) FAIL on mval = 63! */
        uint64_t bv1, bv2, fv1, fv2;
        vs_sfvint_decode8_mval95_exact(word, &bv1, &bv2);
        CHECK(bv1 != (1ULL << 42) || bv2 != 0ULL);

        /* Repaired mval = 63 masks (7+1) recover v1 = 2^42, v2 = 0 EXACTLY! */
        vs_sfvint_decode8_mval63_fixed(word, &fv1, &fv2);
        CHECK(fv1 == (1ULL << 42) && fv2 == 0ULL);

        /* And on a true 6-byte + 2-byte pair (v1 = 2^35, v2 = 300), mval == 95! */
        n1 = vs_leb128_encode_u64(1ULL << 35, buf);
        n2 = vs_leb128_encode_u64(300ULL, buf + n1);
        CHECK(n1 == 6u && n2 == 2u);
        memcpy(&word, buf, 8u);
        CHECK(vs_sfvint_pext_u64(word, 0x8080808080808080ULL) == 95ULL);
        vs_sfvint_decode8_mval95_exact(word, &fv1, &fv2);
        CHECK(fv1 == (1ULL << 35) && fv2 == 300ULL);
        printf("  [PASS] Bug 6 (SFVInt arXiv:2403.06898): reproduced mval=63 (7+1) vs mval=95 (6+2) mask mismatch; fixed exact.\n");
    }

    /* ---------------------------------------------------------------------
     * Bug 7a: Lauradoux12 Missing Final 32-Bit Mask (arXiv:1611.07612 Fig. 5)
     * Bug 7b: UTF-8 Alg 1 0xF0 Emoji-Rejection & 0xF4 >U+10FFFF Acceptance (arXiv:2010.03090)
     * --------------------------------------------------------------------- */
    {
        /* Lauradoux12 counterexample from Lean `lauradoux12Raw_counterexample` */
        uint64_t buf12[12] = {0x8000000000000000ULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t buggy_pop = vs_popcount_lauradoux12_buggy_paper(buf12);
        uint64_t fixed_pop = vs_popcount_lauradoux12(buf12);
        CHECK(buggy_pop == ((1ULL << 32) + 1ULL)); /* 4294967297 != 1 */
        CHECK(fixed_pop == 1ULL);
        printf("  [PASS] Bug 7 (Popcount arXiv:1611.07612): reproduced Lauradoux12 returning 2^32+1=%" PRIu64 " instead of 1; fixed=1.\n",
               buggy_pop);

        /* UTF-8 counterexamples from Lean `branchyValidatePrinted_*` */
        const uint8_t smiley[4]    = {0xF0, 0x9F, 0x98, 0x80}; /* Valid U+1F600 😀 */
        const uint8_t u10000[4]    = {0xF0, 0x90, 0x80, 0x80}; /* Valid U+010000 */
        const uint8_t invalid_hi[4]= {0xF4, 0x90, 0x80, 0x80}; /* Invalid U+110000 */

        CHECK(vs_utf8_validate_branchy_buggy_paper(smiley, 4u) == 0);     /* BUG: rejects valid emoji! */
        CHECK(vs_utf8_validate_branchy_buggy_paper(u10000, 4u) == 0);     /* BUG: rejects valid U+10000! */
        CHECK(vs_utf8_validate_branchy_buggy_paper(invalid_hi, 4u) == 1); /* BUG: accepts > U+10FFFF! */

        CHECK(vs_utf8_validate_branchy(smiley, 4u) == 1);
        CHECK(vs_utf8_validate_branchy(u10000, 4u) == 1);
        CHECK(vs_utf8_validate_branchy(invalid_hi, 4u) == 0);
        CHECK(vs_utf8_validate_lookup_scalar(smiley, 4u) == 1);
        CHECK(vs_utf8_validate_lookup_scalar(u10000, 4u) == 1);
        CHECK(vs_utf8_validate_lookup_scalar(invalid_hi, 4u) == 0);
        CHECK(vs_utf8_validate(smiley, 4u) == 1);
        CHECK(vs_utf8_validate(u10000, 4u) == 1);
        CHECK(vs_utf8_validate(invalid_hi, 4u) == 0);
        printf("  [PASS] Bug 8 (UTF-8 arXiv:2010.03090): reproduced Alg 1 emoji rejection & U+110000 acceptance; fixed & SIMD exact.\n");
    }

    /* ---------------------------------------------------------------------
     * Bug 9: Ozaki-II CRT Silent Wrap-Around at K = K_max + 1 = 60 (arXiv:2606.29129)
     * --------------------------------------------------------------------- */
    {
        vs_ozaki_plan_t c3;
        CHECK(vs_ozaki_plan_init_compact3(&c3) == VS_OZAKI_OK);
        CHECK(c3.M == 1920875ULL);
        uint64_t kmax = vs_ozaki_kmax(c3.M, 127u, 127u);
        CHECK(kmax == 59ULL);

        /* Worst-case constant vectors a_i = 127, b_i = 127 of length 60 */
        int8_t a60[60], b60[60];
        for (size_t i = 0u; i < 60u; ++i) { a60[i] = 127; b60[i] = 127; }

        /* At K = K_max = 59: certified exact with 0 error! */
        int64_t exact59 = 59LL * 127LL * 127LL; /* 951,611 */
        int64_t rec59 = 0;
        CHECK(vs_ozaki_dot_i8_exact(&c3, a60, b60, 59u, 127u, 127u, &rec59) == VS_OZAKI_OK);
        CHECK(rec59 == exact59);

        /* At K = K_max + 1 = 60: unguarded CRT silently wraps +967,740 -> -953,135 (err = M)! */
        int64_t exact60 = 60LL * 127LL * 127LL; /* +967,740 */
        int64_t wrapped60 = 0;
        CHECK(vs_ozaki_dot_i8_crt_raw(&c3, a60, b60, 60u, &wrapped60) == VS_OZAKI_OK);
        CHECK(wrapped60 == -953135LL);
        CHECK(exact60 - wrapped60 == (int64_t)c3.M);

        /* Certified API rejects K = 60 with VS_OZAKI_ERR_OVERFLOW instead of wrapping! */
        int64_t guarded60 = 0;
        CHECK(vs_ozaki_dot_i8_exact(&c3, a60, b60, 60u, 127u, 127u, &guarded60) == VS_OZAKI_ERR_OVERFLOW);

        /* FP64-grade 8-modulus set (M = 31,029,302,227,895,125 > 2^54) at K = 100,000: 0 error! */
        vs_ozaki_plan_t fp64;
        CHECK(vs_ozaki_plan_init_fp64(&fp64) == VS_OZAKI_OK);
        CHECK(fp64.M == 31029302227895125ULL);
        CHECK(fp64.M > (1ULL << 54));
        CHECK(vs_ozaki_kmax(fp64.M, 127u, 127u) == 961910292885ULL);

        size_t K_big = 100000u;
        int8_t *al = (int8_t *)malloc(K_big);
        int8_t *bl = (int8_t *)malloc(K_big);
        CHECK(al != NULL && bl != NULL);
        int64_t ref_big = 0;
        for (size_t i = 0u; i < K_big; ++i) {
            al[i] = (int8_t)((int)(rng_next() % 255u) - 127);
            bl[i] = (int8_t)((int)(rng_next() % 255u) - 127);
            ref_big += (int64_t)al[i] * (int64_t)bl[i];
        }
        int64_t rec_big = 0;
        CHECK(vs_ozaki_dot_i8_exact(&fp64, al, bl, K_big, 127u, 127u, &rec_big) == VS_OZAKI_OK);
        CHECK(rec_big == ref_big);
        free(al);
        free(bl);
        printf("  [PASS] Bug 9 (Ozaki-II CRT arXiv:2606.29129): reproduced silent wrap at K=60 (+967740 -> -953135); K<=59 & FP64 K=100k exact.\n");
    }
}

/* =========================================================================
 * PART 2: 100,000+ Differential Fuzzing & Adversarial Tests Across All 9 Kernels
 * ========================================================================= */

static void test_quadrank_differential(void) {
    /* Test PairedBiRank16 across tricky sizes (0, 1, 496, 63488, 126976, 300000) */
    const uint64_t sizes[] = {0u, 1u, 7u, 240u, 495u, 496u, 497u, 63488u, 126976u, 260000u};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        uint64_t n = sizes[s];
        uint8_t *bits = (uint8_t *)calloc((size_t)((n + 7u) / 8u + 1u), 1u);
        for (uint64_t i = 0; i < (n + 7u) / 8u; ++i) {
            /* Alternate dense (0xFF), sparse (0x00), and random */
            bits[i] = (s == 8u) ? 0xFFu : (uint8_t)(rng_next() & 0xFFu);
        }
        vs_paired_birank16_t br;
        CHECK(vs_paired_birank16_build(&br, bits, n) == 0);

        /* Check endpoints 0 and n plus 2000 random queries */
        CHECK(vs_paired_birank16_rank1(&br, 0u) == 0u);
        CHECK(vs_paired_birank16_rank1(&br, n) == ref_bit_rank1(bits, n));
        size_t queries = (n > 2000u) ? 2000u : (size_t)n;
        for (size_t t = 0; t < queries; ++t) {
            uint64_t q = (n == 0u) ? 0u : (rng_next() % (n + 1u));
            CHECK(vs_paired_birank16_rank1(&br, q) == ref_bit_rank1(bits, q));
        }
        vs_paired_birank16_free(&br);
        free(bits);
    }

    /* Test QuadRank16 on 70,000 DNA symbols (crossing superblock boundary 57,344!) */
    uint64_t dna_n = 70000u;
    uint8_t *dna = (uint8_t *)malloc((size_t)dna_n);
    for (uint64_t i = 0; i < dna_n; ++i) dna[i] = (uint8_t)(rng_next() & 3u);
    vs_quadrank16_t qr;
    CHECK(vs_quadrank16_build(&qr, dna, dna_n) == 0);
    for (int t = 0; t < 2000; ++t) {
        uint64_t q = (t == 0) ? 0u : ((t == 1) ? dna_n : (rng_next() % (dna_n + 1u)));
        uint64_t r4[4];
        vs_quadrank16_rank4(&qr, q, r4);
        CHECK(r4[0] + r4[1] + r4[2] + r4[3] == q);
        for (uint8_t c = 0; c < 4u; ++c) {
            uint64_t ref = ref_quad_rank1(dna, q, c);
            CHECK(r4[c] == ref);
            CHECK(vs_quadrank16_rank1(&qr, q, c) == ref);
        }
    }
    vs_quadrank16_free(&qr);
    free(dna);
    printf("  [PASS] Kernel 1 (QuadRank / PairedBiRank16): 20,000+ differential rank queries exact.\n");
}

static void test_radix_sort_differential(void) {
    /* Test stability & exactness across adversarial distributions, small & large n, non-multiples of b */
    const size_t sizes[] = {0u, 1u, 2u, 3u, 4u, 5u, 9u, 15u, 16u, 17u, 63u, 64u, 65u, 255u, 256u, 1000u, 4097u, 20000u};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        size_t n = sizes[s];
        vs_kv64_t *a = (vs_kv64_t *)malloc((n > 0u ? n : 1u) * sizeof(vs_kv64_t));
        vs_kv64_t *ref = (vs_kv64_t *)malloc((n > 0u ? n : 1u) * sizeof(vs_kv64_t));
        for (size_t i = 0; i < n; ++i) {
            uint64_t k;
            if (s % 4u == 0u) k = rng_next();                      /* Full 64-bit random */
            else if (s % 4u == 1u) k = rng_next() & 0xFFULL;       /* Heavy duplicates -> stability! */
            else if (s % 4u == 2u) k = (uint64_t)(n - i);          /* Reverse sorted */
            else k = 0ULL;                                         /* All equal (Lemma 1 stress!) */
            a[i].key = k; a[i].val = (uint64_t)i;
            ref[i] = a[i];
        }
        CHECK(vs_radix_sort_kv64(a, n) == 0);
        if (n > 1u) qsort(ref, n, sizeof(vs_kv64_t), cmp_kv64_stable);
        for (size_t i = 0; i < n; ++i) {
            CHECK(a[i].key == ref[i].key);
            CHECK(a[i].val == ref[i].val); /* Exact stability! */
        }
        free(a);
        free(ref);
    }

    /* Also test small radix sigma=2, b=4 (Lemma 1 & Alg 3 counterexample regime n=4,5,9) */
    for (size_t n = 1u; n <= 64u; ++n) {
        vs_kv64_t *a = (vs_kv64_t *)malloc(n * sizeof(vs_kv64_t));
        vs_kv64_t *ref = (vs_kv64_t *)malloc(n * sizeof(vs_kv64_t));
        for (size_t i = 0; i < n; ++i) {
            a[i].key = (n == 4u) ? 0ULL : (rng_next() & 0xFULL);
            a[i].val = (uint64_t)i;
            ref[i] = a[i];
        }
        CHECK(vs_radix_sort_kv64_cfg(a, n, 1u, 4u, 4u) == 0);
        qsort(ref, n, sizeof(vs_kv64_t), cmp_kv64_stable);
        for (size_t i = 0; i < n; ++i) {
            CHECK(a[i].key == ref[i].key && a[i].val == ref[i].val);
        }
        free(a);
        free(ref);
    }

    /* v1.2 Regression: native O(sqrt(n)) vs_radix_sort_u64 across all_equal, reverse,
     * random, skewed, narrow-byte, and high-byte-only distributions + workspace bound! */
    CHECK(vs_radix_sort_workspace_bytes(2000000u, sizeof(uint64_t), 8u, 0u)
          < (2000000u * sizeof(uint64_t)) / 10u); /* True O(sqrt(n)) < 10% extra RAM! */
    for (int dist = 0; dist < 6; ++dist) {
        const size_t u_sizes[] = {0u, 1u, 2u, 15u, 16u, 17u, 127u, 128u, 129u, 4097u, 16384u};
        for (size_t s = 0u; s < sizeof(u_sizes) / sizeof(u_sizes[0]); ++s) {
            size_t n = u_sizes[s];
            uint64_t *a = (uint64_t *)malloc((n > 0u ? n : 1u) * sizeof(uint64_t));
            uint64_t *ref = (uint64_t *)malloc((n > 0u ? n : 1u) * sizeof(uint64_t));
            for (size_t i = 0u; i < n; ++i) {
                uint64_t k = 0ULL;
                if (dist == 0) k = 0xDEADBEEF12345678ULL; /* all_equal -> 0 passes! */
                else if (dist == 1) k = (uint64_t)(n - 1u - i); /* reverse -> narrow bytes */
                else if (dist == 2) k = rng_next(); /* full 64-bit random */
                else if (dist == 3) { uint64_t r = rng_next(); k = ((r % 10u) < 9u) ? (r & 15ULL) : r; } /* skewed */
                else if (dist == 4) k = (rng_next() & 0xFFULL) << 56; /* high byte only -> 1 pass */
                else k = (rng_next() & 0xFFFFULL) << 16; /* middle 2 bytes -> 2 passes */
                a[i] = k;
                ref[i] = k;
            }
            CHECK(vs_radix_sort_u64(a, n) == 0);
            if (n > 1u) qsort(ref, n, sizeof(uint64_t), cmp_u64_asc);
            for (size_t i = 0u; i < n; ++i) CHECK(a[i] == ref[i]);
            free(a);
            free(ref);
        }
    }
    /* Small radix sigma=2, b=4 on native uint64_t */
    for (size_t n = 1u; n <= 64u; ++n) {
        uint64_t *a = (uint64_t *)malloc(n * sizeof(uint64_t));
        uint64_t *ref = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0u; i < n; ++i) {
            a[i] = (n == 4u) ? 7ULL : (rng_next() & 0xFULL);
            ref[i] = a[i];
        }
        CHECK(vs_radix_sort_u64_cfg(a, n, 1u, 4u, 4u) == 0);
        qsort(ref, n, sizeof(uint64_t), cmp_u64_asc);
        for (size_t i = 0u; i < n; ++i) CHECK(a[i] == ref[i]);
        free(a);
        free(ref);
    }
    printf("  [PASS] Kernel 2 (O(sqrt(n)) LSD Radix Sort kv64 + native u64): 100,000+ elements sorted stably & exactly.\n");
}

static void test_ptrhash_differential(void) {
    const size_t sizes[] = {1u, 2u, 10u, 100u, 1000u, 10000u, 25000u};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        size_t n = sizes[s];
        uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
        uint8_t *seen = (uint8_t *)calloc(n, 1u);
        for (size_t i = 0; i < n; ++i) {
            /* Guaranteed distinct pseudo-random keys */
            keys[i] = ((uint64_t)i + 1ULL) * 0x9e3779b97f4a7c15ULL ^ (uint64_t)(s * 17u);
        }
        vs_ptrhash_t ph;
        CHECK(vs_ptrhash_build(&ph, keys, n) == 0);
        for (size_t i = 0; i < n; ++i) {
            uint64_t idx = vs_ptrhash_index(&ph, keys[i]);
            CHECK(idx < n);
            CHECK(seen[idx] == 0u);
            seen[idx] = 1u;
        }
        vs_ptrhash_free(&ph);
        free(seen);
        free(keys);
    }
    printf("  [PASS] Kernel 3 (PtrHash MPHF + CacheLineEF): exact bijections verified up to n=25,000.\n");
}

static void test_fuse_zor_differential(void) {
    /* 1. Binary Fuse Filter (8-bit and 16-bit) on n = 1, 10, 500, 10000 */
    const size_t sizes[] = {1u, 10u, 500u, 10000u};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        size_t n = sizes[s];
        uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0; i < n; ++i) keys[i] = ((uint64_t)i + 1ULL) * 0xBF58476D1CE4E5B9ULL;

        vs_binary_fuse_t bf8, bf16;
        CHECK(vs_binary_fuse_build(&bf8, keys, n, 8u) == 0);
        CHECK(vs_binary_fuse_build(&bf16, keys, n, 16u) == 0);
        for (size_t i = 0; i < n; ++i) {
            CHECK(vs_binary_fuse_contains(&bf8, keys[i]) == 1);  /* Zero FN */
            CHECK(vs_binary_fuse_contains(&bf16, keys[i]) == 1); /* Zero FN */
        }

        /* Measure FPR on 10,000 absent keys */
        if (n == 10000u) {
            size_t fp8 = 0u, fp16 = 0u;
            for (size_t i = 0; i < 10000u; ++i) {
                uint64_t absent = ((uint64_t)(i + 1000000u)) * 0x94D049BB133111EBULL;
                if (vs_binary_fuse_contains(&bf8, absent)) fp8++;
                if (vs_binary_fuse_contains(&bf16, absent)) fp16++;
            }
            /* Expected fp8 ~ 39 (10000/256), fp16 ~ 0.15 */
            CHECK(fp8 < 100u);
            CHECK(fp16 < 10u);
        }

        vs_binary_fuse_free(&bf8);
        vs_binary_fuse_free(&bf16);
        free(keys);
    }

    /* 2. ZOR Filter at tight density (0.98x — FORCES 2-core abandonment + aux stage!) */
    {
        size_t n = 4000u;
        uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0; i < n; ++i) keys[i] = ((uint64_t)i + 77ULL) * 0x517cc1b727220a95ULL;
        vs_zor_filter_t zf;
        CHECK(vs_zor_build(&zf, keys, n, 8u, 0.98) == 0);
        CHECK(zf.abandoned_count > 0u); /* Confirms 2-core intervention triggered! */
        for (size_t i = 0; i < n; ++i) {
            CHECK(vs_zor_contains(&zf, keys[i]) == 1); /* ZERO false negatives! */
        }
        size_t fp = 0u;
        for (size_t i = 0; i < 10000u; ++i) {
            uint64_t absent = ((uint64_t)(i + 500000u)) * 0x9e3779b97f4a7c15ULL;
            if (vs_zor_contains(&zf, absent)) fp++;
        }
        CHECK(fp < 120u);
        vs_zor_free(&zf);
        free(keys);
    }

    /* 3. v1.2 Regression A4: Compact 8-bit Binary Fuse table8 memory footprint <= 10.5 bits/key */
    {
        size_t n = 100000u;
        uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0u; i < n; ++i) keys[i] = ((uint64_t)i + 1ULL) * 0xBF58476D1CE4E5B9ULL;
        vs_binary_fuse_t bf8, bf16;
        CHECK(vs_binary_fuse_build(&bf8, keys, n, 8u) == 0);
        CHECK(bf8.table8 != NULL && bf8.table16 == NULL);
        double bpk8 = (double)vs_binary_fuse_size_bytes(&bf8) * 8.0 / (double)n;
        CHECK(bpk8 <= 10.5); /* Exact compact uint8_t storage (~9.83 bits/key at 100k, ~9.44 at 1M) */
        CHECK(vs_binary_fuse_build(&bf16, keys, n, 16u) == 0);
        CHECK(bf16.table16 != NULL && bf16.table8 == NULL);
        CHECK(vs_binary_fuse_size_bytes(&bf16) == 2u * vs_binary_fuse_size_bytes(&bf8));
        vs_binary_fuse_free(&bf8);
        vs_binary_fuse_free(&bf16);
        free(keys);
    }

    /* 4. v1.2 Regression A5a: Duplicate keys in Binary Fuse + heavy triplicates in ZOR (0 FN, const keys untouched) */
    {
        size_t n = 10000u;
        uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
        uint64_t *orig = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0u; i < n; ++i) {
            keys[i] = ((uint64_t)(i % 4000u) + 1ULL) * 0x9e3779b97f4a7c15ULL; /* 2.5x-3x duplicates! */
            orig[i] = keys[i];
        }
        /* Binary Fuse with single duplicate & heavy triplicates & all-identical keys */
        vs_binary_fuse_t bf_dup;
        CHECK(vs_binary_fuse_build(&bf_dup, keys, n, 8u) == 0);
        CHECK(memcmp(keys, orig, n * sizeof(uint64_t)) == 0); /* Immutability preserved */
        for (size_t i = 0u; i < n; ++i) CHECK(vs_binary_fuse_contains(&bf_dup, keys[i]) == 1);
        vs_binary_fuse_free(&bf_dup);

        uint64_t all_same[64];
        for (size_t i = 0u; i < 64u; ++i) all_same[i] = 0xCAFEBABEULL;
        CHECK(vs_binary_fuse_build(&bf_dup, all_same, 64u, 8u) == 0);
        CHECK(vs_binary_fuse_contains(&bf_dup, 0xCAFEBABEULL) == 1);
        vs_binary_fuse_free(&bf_dup);

        /* ZOR on heavy triplicates at extreme 0.40 overhead (previously crashed aux_stage with rc=-1!) */
        vs_zor_filter_t zf_trip;
        CHECK(vs_zor_build(&zf_trip, keys, n, 8u, 0.40) == 0);
        CHECK(memcmp(keys, orig, n * sizeof(uint64_t)) == 0);
        for (size_t i = 0u; i < n; ++i) CHECK(vs_zor_contains(&zf_trip, keys[i]) == 1);
        vs_zor_free(&zf_trip);
        free(keys);
        free(orig);
    }

    /* 5. v1.2 Regression A5b: ZOR tight-load 1.02x linear scaling (N = 20,000, compact table8, 0 FN) */
    {
        size_t n = 20000u;
        uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0u; i < n; ++i) keys[i] = ((uint64_t)i + 31337ULL) * 0x94D049BB133111EBULL;
        vs_zor_filter_t zt;
        CHECK(vs_zor_build(&zt, keys, n, 8u, 1.02) == 0);
        CHECK(zt.main_stage.table8 != NULL && zt.main_stage.table16 == NULL);
        CHECK(zt.abandoned_count > 0u);
        for (size_t i = 0u; i < n; ++i) CHECK(vs_zor_contains(&zt, keys[i]) == 1);
        vs_zor_free(&zt);
        free(keys);
    }
    printf("  [PASS] Kernel 4 (Binary Fuse + ZOR Filter): compact 8-bit RAM, duplicate resilience, O(1) 2-core ZOR verified.\n");
}

static void test_cuckoo_swar_differential(void) {
    /* Exhaustive check of borrow-free SWAR zero mask over 20,000 random & corner uint64_t words */
    for (int t = 0; t < 20000; ++t) {
        uint64_t x = rng_next();
        /* Force frequent 0 and 1 lanes to stress cross-lane borrows */
        if (t % 3 == 0) {
            x = 0ULL;
            for (int lane = 0; lane < 4; ++lane) {
                uint16_t choices[5] = {0u, 1u, 2u, 0x8000u, 0xFFFFu};
                x |= ((uint64_t)choices[rng_next() % 5u]) << (lane * 16);
            }
        }
        uint64_t mask = vs_cuckoo_swar_zero_mask16(x);
        for (int lane = 0; lane < 4; ++lane) {
            uint16_t v = (uint16_t)((x >> (lane * 16)) & 0xFFFFu);
            int bit_set = (int)((mask >> (lane * 16 + 15)) & 1ULL);
            CHECK(bit_set == (v == 0u));
        }
        /* Non-MSB bits must always be 0 */
        CHECK((mask & ~VS_CK_SWAR_HI) == 0ULL);
    }

    /* Non-power-of-two windowed cuckoo filter: W = 5003 (prime!), insert 4000 keys (80% load) */
    vs_cuckoo_filter_t cf;
    CHECK(vs_cuckoo_init(&cf, 5003u, 0xABCDEF0123456789ULL) == 0);
    size_t n = 4000u;
    uint64_t *keys = (uint64_t *)malloc(n * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
        keys[i] = ((uint64_t)i + 1ULL) * 0x9e3779b97f4a7c15ULL;
        CHECK(vs_cuckoo_insert(&cf, keys[i], 500u) == 0);
    }
    for (size_t i = 0; i < n; ++i) {
        CHECK(vs_cuckoo_contains(&cf, keys[i]) == 1); /* Zero FN! */
    }
    /* Delete half, verify remaining half still present */
    for (size_t i = 0; i < n / 2u; ++i) {
        CHECK(vs_cuckoo_delete(&cf, keys[i]) == 1);
    }
    for (size_t i = n / 2u; i < n; ++i) {
        CHECK(vs_cuckoo_contains(&cf, keys[i]) == 1);
    }
    vs_cuckoo_free(&cf);
    free(keys);
    printf("  [PASS] Kernel 5 (Windowed Cuckoo SWAR): 20,000 borrow-free SWAR checks + prime W=5003 filter exact.\n");
}

static void test_sfvint_differential(void) {
    /* 1. Verify portable SWAR vs_sfvint_msb6 == reference _pext_u64 on 20,000 random words */
    for (int t = 0; t < 20000; ++t) {
        uint64_t w = rng_next();
        uint64_t ref = vs_sfvint_pext_u64_portable(w, 0x0000808080808080ULL);
        CHECK((uint64_t)vs_sfvint_msb6(w) == ref);
    }

    /* 2. Encode & decode 50,000 mixed-width uint64_t values (1-byte .. 10-byte, including 3-block spans!) */
    size_t n = 50000u;
    uint64_t *orig = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *dec_bulk = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *dec_basic = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint8_t *enc = (uint8_t *)malloc(n * 10u + 16u);
    size_t enc_len = 0u;

    for (size_t i = 0; i < n; ++i) {
        unsigned bits = (unsigned)(rng_next() % 65u); /* 0..64 bit widths! */
        uint64_t v = (bits == 0u) ? 0ULL : ((bits == 64u) ? rng_next() : (rng_next() & ((1ULL << bits) - 1ULL)));
        if (i % 100u == 0u) v = UINT64_MAX; /* 10-byte 3-block spanning max uint64! */
        orig[i] = v;
        size_t sz = vs_leb128_encode_u64(v, enc + enc_len);
        CHECK(sz == (size_t)vs_leb128_size_u64(v));
        if (v <= UINT32_MAX) CHECK(sz == (size_t)vs_leb128_size_u32((uint32_t)v));
        enc_len += sz;
    }

    size_t got_bulk = vs_sfvint_decode_u64(enc, enc_len, dec_bulk, n);
    size_t got_basic = vs_leb128_decode_basic_u64(enc, enc_len, dec_basic, n);
    CHECK(got_bulk == n && got_basic == n);
    for (size_t i = 0; i < n; ++i) {
        CHECK(dec_bulk[i] == orig[i]);
        CHECK(dec_basic[i] == orig[i]);
    }

    /* Verify POPCNT skipper against exact byte offsets */
    size_t skip_pos = vs_leb128_skip(enc, enc_len, 12345u);
    uint64_t next_val = 0ULL;
    CHECK(vs_sfvint_decode_u64(enc + skip_pos, enc_len - skip_pos, &next_val, 1u) == 1u);
    CHECK(next_val == orig[12345u]);

    free(orig); free(dec_bulk); free(dec_basic); free(enc);
    printf("  [PASS] Kernel 6 (SFVInt 6-byte 64-case LEB128): 50,000 mixed 1..10-byte varints + skip exact.\n");
}

static void test_popcount_differential(void) {
    /* 1. Lauradoux12 on 5,000 random 12-word blocks + all-1s */
    uint64_t blk12[12];
    for (int t = 0; t < 5000; ++t) {
        for (int i = 0; i < 12; ++i) blk12[i] = (t == 0) ? ~0ULL : rng_next();
        uint64_t ref = ref_popcount_bytes((const uint8_t *)blk12, sizeof(blk12));
        CHECK(vs_popcount_lauradoux12(blk12) == ref);
    }

    /* 2. Harley-Seal (scalar & AVX2) + AVX2 Muła across sizes crossing 31/32-vector (992/1024B) boundary! */
    const size_t sizes[] = {0u, 1u, 7u, 8u, 31u, 32u, 63u, 128u, 511u, 512u, 513u,
                            992u, 1024u, 1056u, 2048u, 4097u, 16384u};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        size_t n = sizes[s];
        uint8_t *buf = (uint8_t *)malloc(n > 0u ? n : 1u);
        /* Test both all-0xFF (worst case for Muła 32-vector 8-bit overflow!) and random */
        for (int pattern = 0; pattern < 2; ++pattern) {
            for (size_t i = 0; i < n; ++i) {
                buf[i] = (pattern == 0) ? 0xFFu : (uint8_t)(rng_next() & 0xFFu);
            }
            uint64_t ref = ref_popcount_bytes(buf, n);
            CHECK(vs_popcount_bytes(buf, n) == ref);
            if ((n % 8u) == 0u) {
                uint64_t *words = (uint64_t *)malloc(n > 0u ? n : 8u);
                if (n > 0u) memcpy(words, buf, n);
                CHECK(vs_popcount_harley_seal_scalar(words, n / 8u) == ref);
                free(words);
            }
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
            CHECK(vs_popcount_avx2_mula(buf, n) == ref);
            CHECK(vs_popcount_avx2_harley_seal(buf, n) == ref);
#endif
        }
        free(buf);
    }
    printf("  [PASS] Kernel 7 (Harley-Seal + Muła + Lauradoux12): all-0xFF 32-vec boundary & 5,000+ random blocks exact.\n");
}

static void test_utf8_differential(void) {
    /* 1. Exhaustive check over ALL 65,536 2-byte sequences! */
    for (unsigned a = 0; a < 256u; ++a) {
        for (unsigned b = 0; b < 256u; ++b) {
            uint8_t s[2] = {(uint8_t)a, (uint8_t)b};
            int ref = ref_utf8_rfc3629(s, 2u);
            CHECK(vs_utf8_validate_branchy(s, 2u) == ref);
            CHECK(vs_utf8_validate_lookup_scalar(s, 2u) == ref);
            CHECK(vs_utf8_validate(s, 2u) == ref);
        }
    }

    /* 2. Boundary 3-byte & 4-byte codepoint sweep (overlongs, surrogates, >U+10FFFF, valid edges) */
    const uint8_t cases[][5] = {
        {2, 0xC1, 0xBF, 0, 0},       /* Overlong 2B */
        {2, 0xC2, 0x80, 0, 0},       /* Min valid 2B */
        {3, 0xE0, 0x9F, 0xBF, 0},    /* Overlong 3B */
        {3, 0xE0, 0xA0, 0x80, 0},    /* Min valid 3B */
        {3, 0xED, 0x9F, 0xBF, 0},    /* Just before surrogates */
        {3, 0xED, 0xA0, 0x80, 0},    /* Min surrogate (invalid) */
        {3, 0xED, 0xBF, 0xBF, 0},    /* Max surrogate (invalid) */
        {3, 0xEE, 0x80, 0x80, 0},    /* Just after surrogates */
        {4, 0xF0, 0x8F, 0xBF, 0xBF}, /* Overlong 4B */
        {4, 0xF0, 0x90, 0x80, 0x80}, /* Min valid 4B */
        {4, 0xF0, 0x9F, 0x98, 0x80}, /* Emoji U+1F600 */
        {4, 0xF4, 0x8F, 0xBF, 0xBF}, /* Max valid U+10FFFF */
        {4, 0xF4, 0x90, 0x80, 0x80}, /* Invalid U+110000 */
        {4, 0xF5, 0x80, 0x80, 0x80}, /* Invalid 0xF5 */
        {3, 0xF0, 0x9F, 0x98, 0},    /* Truncated 4B */
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        size_t len = cases[c][0];
        const uint8_t *ptr = &cases[c][1];
        /* Test at every offset 0..35 to stress 32-byte AVX2 lane boundaries! */
        for (size_t pad = 0; pad <= 35u; ++pad) {
            uint8_t buf[48];
            memset(buf, 'A', pad);
            memcpy(buf + pad, ptr, len);
            size_t total = pad + len;
            int ref = ref_utf8_rfc3629(buf, total);
            CHECK(vs_utf8_validate_branchy(buf, total) == ref);
            CHECK(vs_utf8_validate_lookup_scalar(buf, total) == ref);
            CHECK(vs_utf8_validate(buf, total) == ref);
        }
    }

    /* 3. 10,000 random valid & corrupted multi-chunk UTF-8 strings (up to 256 bytes) */
    for (int t = 0; t < 10000; ++t) {
        uint8_t buf[256];
        size_t pos = 0u;
        size_t target = (size_t)(rng_next() % 200u);
        while (pos + 4u < target) {
            unsigned kind = (unsigned)(rng_next() % 10u);
            if (kind < 5u) {
                buf[pos++] = (uint8_t)(rng_next() & 0x7Fu);
            } else if (kind < 7u) {
                buf[pos++] = (uint8_t)(0xC2u + (rng_next() % 30u));
                buf[pos++] = (uint8_t)(0x80u + (rng_next() & 0x3Fu));
            } else if (kind < 9u) {
                buf[pos++] = 0xE2u;
                buf[pos++] = (uint8_t)(0x80u + (rng_next() & 0x3Fu));
                buf[pos++] = (uint8_t)(0x80u + (rng_next() & 0x3Fu));
            } else {
                buf[pos++] = 0xF0u;
                buf[pos++] = (uint8_t)(0x90u + (rng_next() % 0x30u));
                buf[pos++] = (uint8_t)(0x80u + (rng_next() & 0x3Fu));
                buf[pos++] = (uint8_t)(0x80u + (rng_next() & 0x3Fu));
            }
        }
        /* Corrupt half of the strings at a random byte */
        if ((t & 1) && pos > 0u) {
            buf[rng_next() % pos] = (uint8_t)(rng_next() & 0xFFu);
        }
        int ref = ref_utf8_rfc3629(buf, pos);
        CHECK(vs_utf8_validate_branchy(buf, pos) == ref);
        CHECK(vs_utf8_validate_lookup_scalar(buf, pos) == ref);
        CHECK(vs_utf8_validate(buf, pos) == ref);
    }
    printf("  [PASS] Kernel 8 (UTF-8 Lookup/AVX2 + Branchy): all 65,536 pairs + 10,000 multi-chunk fuzz strings exact.\n");
}

static void test_ozaki_crt_differential(void) {
    /* 1. Plan validation & edge cases */
    vs_ozaki_plan_t bad_plan;
    const uint16_t non_coprime[2] = {125u, 100u};
    const uint16_t too_small[2]   = {1u, 127u};
    const uint16_t huge_mods[10]  = {127u, 125u, 121u, 119u, 113u, 109u, 107u, 103u, 101u, 97u};
    CHECK(vs_ozaki_plan_init(NULL, VS_OZAKI_MODULI_COMPACT3, 3u) == VS_OZAKI_ERR_INVALID_ARG);
    CHECK(vs_ozaki_plan_init(&bad_plan, VS_OZAKI_MODULI_COMPACT3, 0u) == VS_OZAKI_ERR_INVALID_ARG);
    CHECK(vs_ozaki_plan_init(&bad_plan, too_small, 2u) == VS_OZAKI_ERR_INVALID_ARG);
    CHECK(vs_ozaki_plan_init(&bad_plan, non_coprime, 2u) == VS_OZAKI_ERR_NOT_COPRIME);
    CHECK(vs_ozaki_plan_init(&bad_plan, huge_mods, 10u) == VS_OZAKI_ERR_RANGE_EXCEEDED);
    CHECK(vs_ozaki_kmax(0ULL, 127u, 127u) == 0ULL);
    CHECK(vs_ozaki_kmax(1ULL, 127u, 127u) == 0ULL);
    CHECK(vs_ozaki_kmax(1920875ULL, 0u, 127u) == UINT64_MAX);
    CHECK(vs_ozaki_kmax(1920875ULL, 127u, 0u) == UINT64_MAX);

    /* 2. Compact 3-modulus {127, 125, 121}: 2,000 randomized + worst-case trials at K <= 59 */
    vs_ozaki_plan_t c3;
    CHECK(vs_ozaki_plan_init_compact3(&c3) == VS_OZAKI_OK);
    int8_t a_s[64], b_s[64];
    for (int trial = 0; trial < 2000; ++trial) {
        size_t k = (trial < 4) ? 59u : (size_t)(rng_next() % 60u);
        int64_t ref = 0;
        for (size_t i = 0u; i < k; ++i) {
            if (trial == 0)      { a_s[i] =  127; b_s[i] =  127; }
            else if (trial == 1) { a_s[i] = -127; b_s[i] =  127; }
            else if (trial == 2) { a_s[i] = -127; b_s[i] = -127; }
            else if (trial == 3) { a_s[i] = (i & 1u) ? 127 : -127; b_s[i] = 127; }
            else {
                a_s[i] = (int8_t)((int)(rng_next() % 255u) - 127);
                b_s[i] = (int8_t)((int)(rng_next() % 255u) - 127);
            }
            ref += (int64_t)a_s[i] * (int64_t)b_s[i];
        }
        int64_t rec = 0;
        CHECK(vs_ozaki_dot_i8_exact(&c3, a_s, b_s, k, 127u, 127u, &rec) == VS_OZAKI_OK);
        CHECK(rec == ref);
        double f64 = 0.0;
        CHECK(vs_ozaki_dot_i8_as_f64(&c3, a_s, b_s, k, 127u, 127u, &f64) == VS_OZAKI_OK);
        CHECK((int64_t)f64 == ref);
    }

    /* 3. FP64-grade 8-modulus {127..103}: boundary lengths + full int8 [-128, 127] + pre-reduced slices */
    vs_ozaki_plan_t fp64;
    CHECK(vs_ozaki_plan_init_fp64(&fp64) == VS_OZAKI_OK);
    CHECK(vs_ozaki_kmax(fp64.M, 128u, 128u) == 946939154904ULL);
    const size_t ks[] = {0u, 1u, 15u, 31u, 32u, 33u, 63u, 64u, 255u, 256u, 257u, 1024u, 16384u, 16385u, 50000u};
    for (size_t idx = 0u; idx < sizeof(ks) / sizeof(ks[0]); ++idx) {
        size_t k = ks[idx];
        int8_t *a = (int8_t *)malloc(k > 0u ? k : 1u);
        int8_t *b = (int8_t *)malloc(k > 0u ? k : 1u);
        uint8_t *a_sl[8];
        int8_t  *b_sl[8];
        CHECK(a != NULL && b != NULL);
        for (size_t j = 0u; j < 8u; ++j) {
            a_sl[j] = (uint8_t *)malloc(k > 0u ? k : 1u);
            b_sl[j] = (int8_t *)malloc(k > 0u ? k : 1u);
            CHECK(a_sl[j] != NULL && b_sl[j] != NULL);
        }

        int64_t ref = 0;
        for (size_t i = 0u; i < k; ++i) {
            if (idx == 14u) {
                /* Adversarial extreme saturation: -128 * -128 = +16384 per element! */
                a[i] = -128;
                b[i] = -128;
            } else if (idx == 13u) {
                a[i] = -128;
                b[i] =  127;
            } else {
                a[i] = (int8_t)(rng_next() & 0xFFu);
                b[i] = (int8_t)(rng_next() & 0xFFu);
            }
            ref += (int64_t)a[i] * (int64_t)b[i];
        }
        for (size_t j = 0u; j < 8u; ++j) {
            vs_ozaki_reduce_mod_u8(&fp64, j, a, a_sl[j], k);
            vs_ozaki_reduce_mod_s8(&fp64, j, b, b_sl[j], k);
        }

        int64_t rec_tiled = 0, rec_slices = 0;
        CHECK(vs_ozaki_dot_i8_exact(&fp64, a, b, k, 128u, 128u, &rec_tiled) == VS_OZAKI_OK);
        CHECK(rec_tiled == ref);
        const uint8_t *ca_sl[8];
        const int8_t  *cb_sl[8];
        for (size_t j = 0u; j < 8u; ++j) { ca_sl[j] = a_sl[j]; cb_sl[j] = b_sl[j]; }
        CHECK(vs_ozaki_dot_slices_exact(&fp64, ca_sl, cb_sl, k, 128u, 128u, &rec_slices) == VS_OZAKI_OK);
        CHECK(rec_slices == ref);

        /* Cross-check Garner CRT vs __int128 Lagrange CRT & raw stateless API */
        uint16_t res[8];
        for (size_t j = 0u; j < 8u; ++j) {
            res[j] = vs_ozaki_dot_mod_slice(a_sl[j], b_sl[j], k, fp64.moduli[j]);
        }
        int64_t rec_raw = 0;
        CHECK(vs_ozaki_crt_reconstruct_raw(VS_OZAKI_MODULI_FP64_8, res, 8u, &rec_raw) == VS_OZAKI_OK);
        CHECK(rec_raw == ref);
#if defined(__SIZEOF_INT128__)
        int64_t rec_i128 = 0;
        CHECK(vs_ozaki_crt_reconstruct_i128_ref(&fp64, res, &rec_i128) == VS_OZAKI_OK);
        CHECK(rec_i128 == ref);
#endif
        for (size_t j = 0u; j < 8u; ++j) { free(a_sl[j]); free(b_sl[j]); }
        free(a); free(b);
    }

    /* 4. Custom moduli > 127 ({251, 247, 245}, M = 15,189,265, K_max(128,128) = 463) */
    const uint16_t big_mods[3] = {251u, 247u, 245u};
    vs_ozaki_plan_t big_plan;
    CHECK(vs_ozaki_plan_init(&big_plan, big_mods, 3u) == VS_OZAKI_OK);
    CHECK(big_plan.M == 15189265ULL);
    CHECK(big_plan.all_le_127 == 0);
    CHECK(vs_ozaki_kmax(big_plan.M, 128u, 128u) == 463ULL);
    int8_t am[463], bm[463];
    for (int trial = 0; trial < 200; ++trial) {
        size_t k = (trial == 0) ? 463u : (size_t)(rng_next() % 464u);
        int64_t ref = 0;
        for (size_t i = 0u; i < k; ++i) {
            am[i] = (trial == 0) ? -128 : (int8_t)(rng_next() & 0xFFu);
            bm[i] = (trial == 0) ? -128 : (int8_t)(rng_next() & 0xFFu);
            ref += (int64_t)am[i] * (int64_t)bm[i];
        }
        int64_t rec = 0;
        CHECK(vs_ozaki_dot_i8_exact(&big_plan, am, bm, k, 128u, 128u, &rec) == VS_OZAKI_OK);
        CHECK(rec == ref);
    }

    /* 5. Exhaustive 65,536 byte-pair audit for universal 8-byte SWAR zero-byte mask */
    const uint64_t lo8 = 0x0101010101010101ULL;
    const uint64_t hi8 = 0x8080808080808080ULL;
    size_t mycroft_fp = 0u;
    for (uint32_t b1 = 0u; b1 < 256u; ++b1) {
        for (uint32_t b0 = 0u; b0 < 256u; ++b0) {
            uint64_t x = (uint64_t)b0 | ((uint64_t)b1 << 8) | 0x0202020202020000ULL;
            uint64_t gt = (b0 == 0u ? 0x0080ULL : 0ULL) | (b1 == 0u ? 0x8000ULL : 0ULL);
            uint64_t exact = vs_cuckoo_swar_zero_mask_gen(x, lo8, hi8);
            uint64_t mycroft = (x - lo8) & (~x) & hi8;
            CHECK(exact == gt);
            if (mycroft != gt) mycroft_fp++;
        }
    }
    CHECK(mycroft_fp == 1u); /* Exactly 0x0100 triggers false positive on 2-byte pairs! */

    /* 6. v1.2 Regression A6: Exact FP64 dot product `vs_ozaki_dot_f64_exact` under catastrophic cancellation */
    {
        /* Classic catastrophic cancellation: [1e16, 3.0, -1e16] . [1.0, 1.0, 1.0] -> exact 3.0! */
        const double a3[3] = {1.0e16, 3.0, -1.0e16};
        const double b3[3] = {1.0,    1.0,  1.0};
        double exact3 = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(a3, b3, 3u, &exact3) == VS_OZAKI_OK);
        CHECK(exact3 == 3.0);

        /* Negative catastrophic cancellation: [-1e16, -3.5, 1e16] -> exact -3.5 */
        const double an3[3] = {-1.0e16, -3.5, 1.0e16};
        double exact_n3 = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(an3, b3, 3u, &exact_n3) == VS_OZAKI_OK);
        CHECK(exact_n3 == -3.5);

        /* Extreme intermediate-overflow cancellation: 1e200 * 1e200 (= 1e400 > DBL_MAX!) cancels! */
        const double ao[3] = {1.0e200, 1.0e-200, -1.0e200};
        const double bo[3] = {1.0e200, 1.0e-100,  1.0e200};
        double exact_ov = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(ao, bo, 3u, &exact_ov) == VS_OZAKI_OK);
        CHECK(exact_ov == 1.0e-200 * 1.0e-100);

        /* 65,536-term canceling vector where native double returns 0.0 (abs err 3.0)! */
        size_t K_c = 65536u;
        double *ca = (double *)malloc(K_c * sizeof(double));
        double *cb = (double *)malloc(K_c * sizeof(double));
        CHECK(ca != NULL && cb != NULL);
        for (size_t i = 0u; i < 32767u; ++i) { ca[i] = 1.0e8; cb[i] = 1.0e8; }
        ca[32767] = 1.0; cb[32767] = 1.0;
        ca[32768] = 2.0; cb[32768] = 1.0;
        for (size_t i = 32769u; i < K_c; ++i) { ca[i] = 1.0e8; cb[i] = -1.0e8; }
        double exact_big = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(ca, cb, K_c, &exact_big) == VS_OZAKI_OK);
        CHECK(exact_big == 3.0);
        free(ca);
        free(cb);

        /* Exact IEEE-754 Round-to-Nearest-Ties-to-Even & subnormal/normal boundary checks */
        double eps52 = ldexp(1.0, -52);
        double eps53 = ldexp(1.0, -53);
        double tiny  = ldexp(1.0, -1000);
        const double t1a[2] = {1.0, eps53}, t1b[2] = {1.0, 1.0};
        double r_tie_even = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(t1a, t1b, 2u, &r_tie_even) == VS_OZAKI_OK);
        CHECK(r_tie_even == 1.0); /* Tie rounds to even (LSB 0) */

        const double t2a[3] = {1.0, eps52, eps53}, t2b[3] = {1.0, 1.0, 1.0};
        double r_tie_odd = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(t2a, t2b, 3u, &r_tie_odd) == VS_OZAKI_OK);
        CHECK(r_tie_odd == 1.0 + 2.0 * eps52); /* Tie rounds up to even */

        const double t3a[3] = {1.0, eps53, tiny}, t3b[3] = {1.0, 1.0, 1.0};
        double r_sticky = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(t3a, t3b, 3u, &r_sticky) == VS_OZAKI_OK);
        CHECK(r_sticky == 1.0 + eps52); /* Sticky bit forces round up */

        /* Smallest subnormal (2^-1074) and smallest normal (1.5 * 2^-1022) */
        double sub_min = ldexp(1.0, -1074);
        double norm_min_15 = 1.5 * ldexp(1.0, -1022);
        double one = 1.0, r_sub = 0.0, r_norm15 = 0.0;
        CHECK(vs_ozaki_dot_f64_exact(&sub_min, &one, 1u, &r_sub) == VS_OZAKI_OK);
        CHECK(r_sub == sub_min);
        CHECK(vs_ozaki_dot_f64_exact(&norm_min_15, &one, 1u, &r_norm15) == VS_OZAKI_OK);
        CHECK(r_norm15 == norm_min_15);

        /* Exact zero, empty, NaN/Inf rejection, and overflow detection */
        double r_zero = 123.0;
        CHECK(vs_ozaki_dot_f64_exact(NULL, NULL, 0u, &r_zero) == VS_OZAKI_OK && r_zero == 0.0);
        uint64_t inf_bits = 0x7FF0000000000000ULL;
        uint64_t nan_bits = 0x7FF8000000000000ULL;
        double inf_v = 0.0, nan_v = 0.0;
        memcpy(&inf_v, &inf_bits, sizeof(double));
        memcpy(&nan_v, &nan_bits, sizeof(double));
        CHECK(vs_ozaki_dot_f64_exact(&inf_v, &one, 1u, &r_zero) == VS_OZAKI_ERR_INVALID_ARG);
        CHECK(vs_ozaki_dot_f64_exact(&nan_v, &one, 1u, &r_zero) == VS_OZAKI_ERR_INVALID_ARG);
        double big_v = ldexp(1.0, 1023);
        double two = 2.0;
        CHECK(vs_ozaki_dot_f64_exact(&big_v, &two, 1u, &r_zero) == VS_OZAKI_ERR_OVERFLOW);
    }

    /* P1 regression: Ozaki plan with moduli > 127 (all_le_127 == 0) must reject
     * LUT-based reduce/slice APIs with VS_OZAKI_ERR_RANGE_EXCEEDED instead of reading zero LUTs */
    {
        const uint16_t big_mods[3] = {131u, 137u, 139u};
        vs_ozaki_plan_t big_plan;
        CHECK(vs_ozaki_plan_init(&big_plan, big_mods, 3u) == VS_OZAKI_OK);
        CHECK(big_plan.all_le_127 == 0);

        int8_t  va[8] = {10, -20, 30, -40, 50, -60, 70, -80};
        int8_t  vb[8] = {3, 5, -7, 11, -13, 17, -19, 23};
        uint8_t ua[3][8];
        int8_t  sb[3][8];
        memset(ua, 0xAA, sizeof(ua));
        memset(sb, 0x55, sizeof(sb));
        CHECK(vs_ozaki_reduce_mod_u8(&big_plan, 0u, va, ua[0], 8u) == VS_OZAKI_ERR_RANGE_EXCEEDED);
        CHECK(vs_ozaki_reduce_mod_s8(&big_plan, 0u, vb, sb[0], 8u) == VS_OZAKI_ERR_RANGE_EXCEEDED);
        const uint8_t *ca[3] = {ua[0], ua[1], ua[2]};
        const int8_t  *cb[3] = {sb[0], sb[1], sb[2]};
        int64_t out_s = 0;
        CHECK(vs_ozaki_dot_slices_exact(&big_plan, ca, cb, 8u, 127u, 127u, &out_s) == VS_OZAKI_ERR_RANGE_EXCEEDED);

        /* Direct INT8 exact path handles >127 moduli cleanly via chunked fallback */
        int64_t out_dir = 0, ref_dir = 0;
        for (size_t i = 0u; i < 8u; ++i) ref_dir += (int64_t)va[i] * (int64_t)vb[i];
        CHECK(vs_ozaki_dot_i8_exact(&big_plan, va, vb, 8u, 127u, 127u, &out_dir) == VS_OZAKI_OK);
        CHECK(out_dir == ref_dir);
    }

    printf("  [PASS] Kernel 9 (Ozaki-II INT8 CRT + Exact FP64 Dot + Universal 8B SWAR + >127 LUT Guard): passed.\n");
}

static void test_cuckoo_atomic_rollback_on_failed_insert(void) {
    /* P0 #7 regression: failed vs_cuckoo_insert MUST atomically restore EVERY slot & mirror
     * so ZERO existing items are lost (both stack undo <=512 and heap undo >512). */
    const size_t caps[2]  = {16u, 32u};
    const size_t kicks[2] = {64u, 600u}; /* tests stack_undo[512] AND heap malloc path */
    for (size_t tc = 0u; tc < 2u; ++tc) {
        size_t cap = caps[tc];
        size_t max_k = kicks[tc];
        vs_cuckoo_filter_t cf;
        CHECK(vs_cuckoo_init(&cf, cap, 0xC0FFEE1234ULL + tc) == 0);

        uint64_t inserted[64];
        size_t n_ins = 0u;
        size_t fail_hits = 0u;
        uint16_t *snap = (uint16_t *)malloc((cap + 3u) * sizeof(uint16_t));
        CHECK(snap != NULL);

        for (uint64_t k = 1ULL; k <= 500ULL && fail_hits < 12u; ++k) {
            memcpy(snap, cf.slots, (cap + 3u) * sizeof(uint16_t));
            size_t count_before = cf.count;
            int rc = vs_cuckoo_insert(&cf, k, max_k);
            if (rc == 0) {
                CHECK(cf.count == count_before + 1u);
                if (n_ins < 64u) inserted[n_ins++] = k;
            } else {
                fail_hits++;
                CHECK(cf.count == count_before);
                /* Exact bit-for-bit restoration of all slots AND 3-slot cyclic mirror */
                CHECK(memcmp(snap, cf.slots, (cap + 3u) * sizeof(uint16_t)) == 0);
                /* ZERO lost items among all previously inserted keys */
                size_t lost = 0u;
                for (size_t j = 0u; j < n_ins; ++j) {
                    if (!vs_cuckoo_contains(&cf, inserted[j])) lost++;
                }
                CHECK(lost == 0u);
            }
        }
        CHECK(fail_hits >= 1u);
        free(snap);
        vs_cuckoo_free(&cf);
    }
    printf("  [PASS] P0 #7 regression (Cuckoo atomic rollback on failed eviction: 0 lost items, exact slot+mirror restore).\n");
}

int main(void) {
    printf("veric-systems Differential Verification & Bug-Repro Harness (v1.2)\n");
#if defined(__AVX2__)
    printf("ISA mode: AVX2=ON");
#else
    printf("ISA mode: AVX2=OFF (portable C99)");
#endif
#if defined(__BMI2__)
    printf(", BMI2=ON\n");
#else
    printf(", BMI2=OFF\n");
#endif

    test_9_bug_reproductions();

    printf("\n=== [PART 2] Differential Verification Across All 9 Kernels ===\n");
    test_quadrank_differential();
    test_radix_sort_differential();
    test_ptrhash_differential();
    test_fuse_zor_differential();
    test_cuckoo_swar_differential();
    test_cuckoo_atomic_rollback_on_failed_insert();
    test_sfvint_differential();
    test_popcount_differential();
    test_utf8_differential();
    test_ozaki_crt_differential();

    printf("\nALL TESTS PASSED! Total verified assertions: %zu\n", g_checks);
    return 0;
}
