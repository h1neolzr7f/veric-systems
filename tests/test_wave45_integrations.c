/*
 * test_wave45_integrations.c — Comprehensive Verification Suite for Wave 1–5
 * Verified Integrations, P0 Security/Hardening Patches, SYNERGY #4
 * (VeriDLL4-AVX2 -> Cuckoo64-Fast), and FWHT + E8Q Mid-Rise Recall Boost.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "veric_systems.h"

static uint64_t g_checks_passed = 0u;
static uint64_t g_checks_failed = 0u;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            g_checks_passed++;                                                        \
        } else {                                                                      \
            g_checks_failed++;                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
        }                                                                             \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_next(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rng_uniform_f(uint64_t *st) {
    return (float)(rng_next(st) >> 40) * (1.0f / 16777216.0f);
}

static float rng_gauss_f(uint64_t *st) {
    float u1 = rng_uniform_f(st);
    float u2 = rng_uniform_f(st);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

/* =========================================================================
 * 1. Egg 3: vs_cspq.h P0 Bounds-Check ASan Fix (K=16, M=16, code=255) &
 *    Trusted Fast Path + Top-k Stats
 * ========================================================================= */

static void test_cspq_p0_security_and_trusted(void) {
    const size_t N = 512u;
    const size_t M = 16u;
    const size_t K = 16u;

    float *lut = (float *)calloc(M * K, sizeof(float));
    uint8_t *codes = (uint8_t *)calloc(N * M, sizeof(uint8_t));
    float *dists_safe = (float *)calloc(N, sizeof(float));
    float *dists_trusted = (float *)calloc(N, sizeof(float));
    CHECK(lut && codes && dists_safe && dists_trusted, "cspq alloc");

    uint64_t st = 0xC59012345678ULL;
    for (size_t i = 0u; i < M * K; ++i) lut[i] = 0.05f + rng_uniform_f(&st) * 2.0f;
    for (size_t i = 0u; i < N * M; ++i) codes[i] = (uint8_t)(rng_next(&st) % K);

    /* Exact live ASan regression payload: K=16, M=16, code=255 */
    uint8_t *bad_codes = (uint8_t *)malloc(N * M);
    CHECK(bad_codes != NULL, "cspq bad_codes alloc");
    memcpy(bad_codes, codes, N * M);
    bad_codes[7u * M + 3u] = 255u;

    CHECK(vs_cspq_validate_codes(bad_codes, N, M, K) == VS_CSPQ_ERR_ARG,
          "cspq_validate_codes rejects code=255 for K=16");
    CHECK(isnan(vs_cspq_adc_dist_exact(bad_codes + 7u * M, M, K, lut)),
          "cspq_adc_dist_exact returns NAN on code=255 for K=16");
    CHECK(vs_cspq_adc_scan_batch_scalar(bad_codes, N, M, K, lut, VS_CSPQ_NO_EARLY_EXIT, dists_safe) == VS_CSPQ_ERR_ARG,
          "cspq_adc_scan_batch_scalar rejects code=255 without heap-buffer-overflow");
    CHECK(vs_cspq_adc_scan_batch(bad_codes, N, M, K, lut, VS_CSPQ_NO_EARLY_EXIT, dists_safe) == VS_CSPQ_ERR_ARG,
          "cspq_adc_scan_batch rejects code=255 without heap-buffer-overflow");
    CHECK(vs_cspq_adc_scan_batch(bad_codes, N, M, K, lut, 10.0f, dists_safe) == VS_CSPQ_ERR_ARG,
          "cspq_adc_scan_batch early-exit rejects code=255");

    size_t idx_safe[10], idx_trusted[10], idx_stats[10], idx_stats_tr[10];
    float d_safe[10], d_trusted[10], d_stats[10], d_stats_tr[10];
    size_t cnt1 = 0u, cnt2 = 0u, cnt3 = 0u, cnt4 = 0u;
    vs_cspq_adc_stats_t stats1, stats2;

    CHECK(vs_cspq_adc_topk(bad_codes, N, M, K, lut, 10u, idx_safe, d_safe, &cnt1) == VS_CSPQ_ERR_ARG,
          "cspq_adc_topk rejects code=255");
    CHECK(vs_cspq_adc_topk_with_stats(bad_codes, N, M, K, lut, 10u, idx_stats, d_stats, &cnt3, &stats1) == VS_CSPQ_ERR_ARG,
          "cspq_adc_topk_with_stats rejects code=255");
    free(bad_codes);

    /* Valid codes: validate once on load, verify bit-exact parity across safe & trusted paths */
    CHECK(vs_cspq_validate_codes(codes, N, M, K) == VS_CSPQ_OK, "valid K=16 codes pass validation");
    CHECK(vs_cspq_adc_scan_batch(codes, N, M, K, lut, VS_CSPQ_NO_EARLY_EXIT, dists_safe) == VS_CSPQ_OK,
          "safe batch scan ok");
    CHECK(vs_cspq_adc_scan_batch_trusted(codes, N, M, K, lut, VS_CSPQ_NO_EARLY_EXIT, dists_trusted) == VS_CSPQ_OK,
          "trusted batch scan ok");
    for (size_t i = 0u; i < N; ++i) {
        CHECK(dists_safe[i] == dists_trusted[i], "safe vs trusted batch dist bit-exact");
    }

    CHECK(vs_cspq_adc_topk(codes, N, M, K, lut, 10u, idx_safe, d_safe, &cnt1) == VS_CSPQ_OK, "topk safe ok");
    CHECK(vs_cspq_adc_topk_trusted(codes, N, M, K, lut, 10u, idx_trusted, d_trusted, &cnt2) == VS_CSPQ_OK, "topk trusted ok");
    CHECK(vs_cspq_adc_topk_with_stats(codes, N, M, K, lut, 10u, idx_stats, d_stats, &cnt3, &stats1) == VS_CSPQ_OK,
          "topk_with_stats safe ok");
    CHECK(vs_cspq_adc_topk_with_stats_trusted(codes, N, M, K, lut, 10u, idx_stats_tr, d_stats_tr, &cnt4, &stats2) == VS_CSPQ_OK,
          "topk_with_stats trusted ok");

    CHECK(cnt1 == 10u && cnt2 == 10u && cnt3 == 10u && cnt4 == 10u, "topk count == 10");
    for (size_t k = 0u; k < 10u; ++k) {
        CHECK(idx_safe[k] == idx_trusted[k] && idx_safe[k] == idx_stats[k] && idx_safe[k] == idx_stats_tr[k],
              "topk index parity across all 4 variants");
        CHECK(d_safe[k] == d_trusted[k] && d_safe[k] == d_stats[k] && d_safe[k] == d_stats_tr[k],
              "topk dist parity across all 4 variants");
    }
    CHECK(stats1.max_possible_evals == (uint64_t)N * (uint64_t)M, "stats max_possible_evals exact");
    CHECK(stats1.total_subspace_evals < stats1.max_possible_evals, "early pruning reduced subspace evals");
    CHECK(stats1.vectors_pruned_early > 0u, "early pruning pruned vectors");
    CHECK(stats1.total_subspace_evals == stats2.total_subspace_evals, "stats parity safe vs trusted");

    free(lut);
    free(codes);
    free(dists_safe);
    free(dists_trusted);

    /* AVX2 32B/64B boundary fuzz for vs_cspq_validate_codes across lengths & K values */
    {
        const size_t lens[] = { 1u, 15u, 16u, 31u, 32u, 33u, 63u, 64u, 65u, 95u, 96u, 127u, 128u, 129u };
        const size_t ks[]   = { 1u, 16u, 127u, 128u, 129u, 255u, 256u };
        uint8_t buf[256];
        for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); ++li) {
            size_t len = lens[li];
            for (size_t ki = 0u; ki < sizeof(ks) / sizeof(ks[0]); ++ki) {
                size_t kv = ks[ki];
                for (size_t j = 0u; j < len; ++j) buf[j] = (uint8_t)(j % kv);
                CHECK(vs_cspq_validate_codes(buf, 1u, len, kv) == VS_CSPQ_OK,
                      "validate_codes accepts valid boundary buffer");
                if (kv < 256u) {
                    const size_t bad_pos[3] = { 0u, len / 2u, len - 1u };
                    for (int bp = 0; bp < 3; ++bp) {
                        uint8_t saved = buf[bad_pos[bp]];
                        buf[bad_pos[bp]] = (uint8_t)kv;
                        CHECK(vs_cspq_validate_codes(buf, 1u, len, kv) == VS_CSPQ_ERR_ARG,
                              "validate_codes rejects exact K boundary OOB byte");
                        buf[bad_pos[bp]] = 255u;
                        CHECK(vs_cspq_validate_codes(buf, 1u, len, kv) == VS_CSPQ_ERR_ARG,
                              "validate_codes rejects 255 OOB byte");
                        buf[bad_pos[bp]] = saved;
                    }
                }
            }
        }
    }

    /* P2 Hardening: size_t overflow guards in init / init_rowmajor & K==256 N*M checks */
    {
        vs_cspq_codebook_t cb_ovf;
        float dummy_f = 0.0f;
        uint8_t dummy_u = 0u;
        size_t dummy_idx = 0u;
        size_t dummy_cnt = 0u;
        size_t big_d = ((size_t)-1) / 16u;
        CHECK(vs_cspq_init(&cb_ovf, big_d, 4u, 256u, &dummy_f) == VS_CSPQ_ERR_OOM,
              "cspq_init detects D*K_pad*sizeof(float) size_t overflow");
        CHECK(vs_cspq_init_rowmajor(&cb_ovf, big_d, 4u, 256u, &dummy_f) == VS_CSPQ_ERR_OOM,
              "cspq_init_rowmajor detects K*D*sizeof(float) size_t overflow");
        size_t big_n = ((size_t)-1) / 4u;
        CHECK(vs_cspq_adc_scan_batch(&dummy_u, big_n, 16u, 256u, &dummy_f, VS_CSPQ_NO_EARLY_EXIT, &dummy_f) == VS_CSPQ_ERR_ARG,
              "cspq_adc_scan_batch checks N*M overflow even when K==256");
        CHECK(vs_cspq_adc_scan_batch_trusted(&dummy_u, big_n, 16u, 256u, &dummy_f, VS_CSPQ_NO_EARLY_EXIT, &dummy_f) == VS_CSPQ_ERR_ARG,
              "cspq_adc_scan_batch_trusted checks N*M overflow even when K==256");
        CHECK(vs_cspq_adc_topk(&dummy_u, big_n, 16u, 256u, &dummy_f, 1u, &dummy_idx, &dummy_f, &dummy_cnt) == VS_CSPQ_ERR_ARG,
              "cspq_adc_topk checks N*M overflow even when K==256");
        CHECK(vs_cspq_adc_topk_trusted(&dummy_u, big_n, 16u, 256u, &dummy_f, 1u, &dummy_idx, &dummy_f, &dummy_cnt) == VS_CSPQ_ERR_ARG,
              "cspq_adc_topk_trusted checks N*M overflow even when K==256");
    }

    printf("  [PASS] Egg 3 (vs_cspq.h): K=16 code=255 ASan guard + AVX2 boundary validate + P2 overflow guards + trusted fast path + stats (%llu/%llu evals)\n",
           (unsigned long long)stats1.total_subspace_evals,
           (unsigned long long)stats1.max_possible_evals);
}

/* =========================================================================
 * 2. Egg 2: vs_ozaki_crt.h NULL-Slice Pointer Guard
 * ========================================================================= */

static void test_ozaki_null_slice_guard(void) {
    vs_ozaki_plan_t plan;
    CHECK(vs_ozaki_plan_init(&plan, VS_OZAKI_MODULI_COMPACT3, 3u) == VS_OZAKI_OK, "ozaki plan init");

    uint8_t a0[32], a1[32], a2[32];
    int8_t  b0[32], b1[32], b2[32];
    memset(a0, 1, sizeof(a0)); memset(a1, 1, sizeof(a1)); memset(a2, 1, sizeof(a2));
    memset(b0, 1, sizeof(b0)); memset(b1, 1, sizeof(b1)); memset(b2, 1, sizeof(b2));

    const uint8_t *a_bad[3] = { a0, NULL, a2 };
    const int8_t  *b_ok[3]  = { b0, b1,   b2 };
    const uint8_t *a_ok[3]  = { a0, a1,   a2 };
    const int8_t  *b_bad[3] = { b0, b1,   NULL };

    int64_t dot = 0;
    CHECK(vs_ozaki_dot_slices_exact(&plan, a_bad, b_ok, 32u, 127u, 127u, &dot) == VS_OZAKI_ERR_INVALID_ARG,
          "ozaki rejects NULL a_slices[1]");
    CHECK(vs_ozaki_dot_slices_exact(&plan, a_ok, b_bad, 32u, 127u, 127u, &dot) == VS_OZAKI_ERR_INVALID_ARG,
          "ozaki rejects NULL b_slices[2]");
    CHECK(vs_ozaki_dot_slices_exact(&plan, a_ok, b_ok, 32u, 127u, 127u, &dot) == VS_OZAKI_OK && dot == 32,
          "ozaki valid slices exact dot == 32");
    CHECK(vs_ozaki_dot_slices_exact(&plan, a_bad, b_bad, 0u, 127u, 127u, &dot) == VS_OZAKI_OK && dot == 0,
          "ozaki k==0 allows NULL slice entries");

    printf("  [PASS] Egg 2 (vs_ozaki_crt.h): NULL-slice guard verified\n");
}

/* =========================================================================
 * 3. Egg 21: vs_merit_graph.h Overflow Guard + 64-Bit Generation Handles
 * ========================================================================= */

static void test_merit_overflow_and_handles(void) {
    size_t prod = 0u;
    CHECK(vs_merit_mul3_overflow_sz((size_t)UINT32_MAX, (size_t)UINT32_MAX, sizeof(float), &prod) == 1,
          "mul3 detects UINT32_MAX * UINT32_MAX * 4 overflow");
    CHECK(vs_merit_mul3_overflow_sz(1024u, 128u, sizeof(float), &prod) == 0 && prod == 524288u,
          "mul3 exact on safe product");

    /* Init overflow protection: UINT32_MAX x UINT32_MAX must fail cleanly with VS_MERIT_ERR_OOM */
    vs_merit_graph_t g_bad;
    vs_merit_config_t cfg_bad = vs_merit_default_config(UINT32_MAX, UINT32_MAX);
    CHECK(vs_merit_init(&g_bad, &cfg_bad) == VS_MERIT_ERR_OOM,
          "vs_merit_init(UINT32_MAX, UINT32_MAX) cleanly returns OOM");

    vs_merit_config_t cfg_bad2 = vs_merit_default_config(64u, UINT32_MAX);
    cfg_bad2.max_deg = UINT32_MAX;
    CHECK(vs_merit_init(&g_bad, &cfg_bad2) == VS_MERIT_ERR_OOM,
          "vs_merit_init(max_deg=UINT32_MAX) cleanly returns OOM");

    /* 64-bit generation-tagged handle lifecycle & ABA reuse safety */
    vs_merit_graph_t g;
    vs_merit_config_t cfg = vs_merit_default_config(16u, 32u);
    cfg.max_deg = 8u;
    cfg.ef_construction = 16u;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "merit init ok");

    float v1[16], v2[16], v3[16];
    for (int i = 0; i < 16; ++i) {
        v1[i] = (float)i * 0.1f;
        v2[i] = (float)i * 0.2f + 1.0f;
        v3[i] = (float)i * 0.3f - 1.0f;
    }

    uint32_t s1 = VS_MERIT_INVALID_SLOT, s2 = VS_MERIT_INVALID_SLOT, s3 = VS_MERIT_INVALID_SLOT;
    CHECK(vs_merit_insert(&g, 1001ULL, v1, &s1) == VS_MERIT_OK, "insert 1");
    CHECK(vs_merit_insert(&g, 1002ULL, v2, &s2) == VS_MERIT_OK, "insert 2");

    vs_merit_handle_t h1 = vs_merit_slot_handle(&g, s1);
    vs_merit_handle_t h2 = vs_merit_slot_handle(&g, s2);
    CHECK(h1 != VS_MERIT_INVALID_HANDLE && h2 != VS_MERIT_INVALID_HANDLE, "valid handles nonzero");
    CHECK(vs_merit_handle_slot(h1) == s1, "handle slot matches");
    CHECK(vs_merit_is_handle_live(&g, h1) == 1, "h1 live");

    /* Delete via handle */
    CHECK(vs_merit_delete_handle(&g, h1) == VS_MERIT_OK, "delete h1 ok");
    CHECK(vs_merit_is_handle_live(&g, h1) == 0, "h1 no longer live");
    CHECK(vs_merit_delete_handle(&g, h1) == VS_MERIT_ERR_STALE_HANDLE, "double delete h1 returns STALE_HANDLE");
    CHECK(vs_merit_delete_handle(&g, VS_MERIT_INVALID_HANDLE) == VS_MERIT_ERR_STALE_HANDLE, "invalid handle rejected");

    /* Re-insert reuses freed physical slot s1 with bumped odd generation */
    CHECK(vs_merit_insert(&g, 1003ULL, v3, &s3) == VS_MERIT_OK, "insert 3 reuses slot");
    CHECK(s3 == s1, "FIFO reused slot s1");
    vs_merit_handle_t h3 = vs_merit_slot_handle(&g, s3);
    CHECK(h3 != h1 && vs_merit_handle_version(h3) > vs_merit_handle_version(h1), "generation bumped");
    CHECK(vs_merit_delete_handle(&g, h1) == VS_MERIT_ERR_STALE_HANDLE, "stale h1 cannot delete reused slot");
    CHECK(vs_merit_is_handle_live(&g, h3) == 1, "new occupant h3 still live");
    CHECK(vs_merit_delete_handle(&g, h3) == VS_MERIT_OK, "delete h3 succeeds");

    vs_merit_free(&g);
    printf("  [PASS] Egg 21 (vs_merit_graph.h): 64-bit mul3 overflow guard + generation-tagged handles\n");
}

/* =========================================================================
 * 4. Egg 19: vs_s3fifo_stream.h (S3-FIFO + Ring Stream + DoD+ZigZag+LEB128)
 * ========================================================================= */

static void test_s3fifo_stream(void) {
    vs_s3fifo_cache_t s3;
    vs_lru_cache_t lru;
    CHECK(vs_s3fifo_init(&s3, 200u) == VS_S3RC_OK, "s3fifo init");
    CHECK(vs_lru_init(&lru, 200u) == VS_S3RC_OK, "lru init");

    /* Warm 100 hot keys (accessed 3x each), then run a 500-key one-hit scan, then re-probe hot keys */
    for (int pass = 0; pass < 3; ++pass) {
        for (uint64_t k = 1ULL; k <= 100ULL; ++k) {
            int hit = 0;
            CHECK(vs_s3fifo_access(&s3, k, k * 10ULL, NULL, &hit) == VS_S3RC_OK, "s3 warm");
            CHECK(vs_lru_access(&lru, k, k * 10ULL, NULL, &hit) == VS_S3RC_OK, "lru warm");
        }
    }
    for (uint64_t k = 10000ULL; k < 10500ULL; ++k) {
        int hit = 0;
        CHECK(vs_s3fifo_access(&s3, k, k, NULL, &hit) == VS_S3RC_OK, "s3 scan");
        CHECK(vs_lru_access(&lru, k, k, NULL, &hit) == VS_S3RC_OK, "lru scan");
    }
    uint64_t s3_hot_hits = 0u, lru_hot_hits = 0u;
    for (uint64_t k = 1ULL; k <= 100ULL; ++k) {
        int h_s3 = 0, h_lru = 0;
        uint64_t out_v = 0u;
        CHECK(vs_s3fifo_get(&s3, k, &out_v, &h_s3) == VS_S3RC_OK, "s3 probe");
        if (h_s3) { s3_hot_hits++; CHECK(out_v == k * 10ULL, "s3 value match"); }
        CHECK(vs_lru_access(&lru, k, k * 10ULL, NULL, &h_lru) == VS_S3RC_OK, "lru probe");
        if (h_lru) lru_hot_hits++;
    }
    CHECK(s3_hot_hits > lru_hot_hits, "S3-FIFO scan resistance beats LRU on hot-set retention");
    CHECK(vs_s3fifo_check_invariant(&s3) == 1, "s3fifo invariant holds");
    CHECK(vs_lru_check_invariant(&lru) == 1, "lru invariant holds");
    vs_s3fifo_free(&s3);
    vs_lru_free(&lru);

    /* Bounded ring stream: backpressure + drop-oldest */
    vs_ring_stream_t rb_bp, rb_do;
    CHECK(vs_ring_stream_init(&rb_bp, 16u, VS_RING_MODE_BACKPRESSURE) == VS_S3RC_OK, "ring bp init");
    CHECK(vs_ring_stream_init(&rb_do, 16u, VS_RING_MODE_DROP_OLDEST) == VS_S3RC_OK, "ring do init");
    for (uint64_t i = 0u; i < 16u; ++i) {
        CHECK(vs_ring_stream_push(&rb_bp, i) == VS_S3RC_OK, "bp push");
        CHECK(vs_ring_stream_push(&rb_do, i) == VS_S3RC_OK, "do push");
    }
    CHECK(vs_ring_stream_push(&rb_bp, 99u) == VS_S3RC_ERR_FULL, "bp full rejected");
    CHECK(vs_ring_stream_push(&rb_do, 16u) == VS_S3RC_OK, "do overwrites oldest");
    CHECK(vs_ring_stream_push(&rb_do, 17u) == VS_S3RC_OK, "do overwrites second oldest");
    uint64_t val = 0u;
    CHECK(vs_ring_stream_pop(&rb_do, &val) == VS_S3RC_OK && val == 2u, "do oldest remaining is 2");
    CHECK(vs_ring_stream_check_invariant(&rb_bp) == 1, "bp invariant");
    CHECK(vs_ring_stream_check_invariant(&rb_do) == 1, "do invariant");
    vs_ring_stream_free(&rb_bp);
    vs_ring_stream_free(&rb_do);

    /* Columnar DoD + ZigZag + LEB128 codec */
    const size_t N_TS = 1024u;
    int64_t ts[1024], dec[1024];
    ts[0] = 1700000000000LL;
    for (size_t i = 1u; i < N_TS; ++i) {
        ts[i] = ts[i - 1u] + 1000LL + (int64_t)((i * 7u) % 5u) - 2LL;
    }
    ts[500] = INT64_MAX;
    ts[501] = INT64_MIN;
    size_t max_b = vs_dod_varint_max_encoded_bytes(N_TS);
    uint8_t *enc = (uint8_t *)malloc(max_b);
    CHECK(enc != NULL, "dod enc buf");
    size_t enc_bytes = 0u, dec_cnt = 0u;
    CHECK(vs_dod_varint_encode_i64(ts, N_TS, enc, max_b, &enc_bytes) == VS_S3RC_OK, "dod encode ok");
    CHECK(enc_bytes < N_TS * 2u, "dod achieves >4x compression on smooth telemetry");
    CHECK(vs_dod_varint_decode_i64(enc, enc_bytes, dec, N_TS, &dec_cnt) == VS_S3RC_OK, "dod decode ok");
    CHECK(dec_cnt == N_TS && memcmp(ts, dec, sizeof(ts)) == 0, "dod bit-exact roundtrip incl INT64_MIN/MAX");
    CHECK(vs_dod_varint_decode_i64(enc, enc_bytes - 1u, dec, N_TS, &dec_cnt) == VS_S3RC_ERR_CORRUPT_VARINT,
          "dod rejects truncated stream");
    free(enc);

    printf("  [PASS] Egg 19 (vs_s3fifo_stream.h): S3-FIFO (%llu vs LRU %llu hot hits), ring, DoD (%zu B / 8192 B)\n",
           (unsigned long long)s3_hot_hits, (unsigned long long)lru_hot_hits, enc_bytes);
}

/* =========================================================================
 * 5. Egg 34 (vs_cuckoo_swar64_fast.h): Track 1 Fix #1 (Borrow-Free SWAR) &
 *    Track 1 Fix #2 (Atomic Rollback, lost_on_fail == 0)
 * ========================================================================= */

static void test_cuckoo_swar64_fast_fixes(void) {
    /* Fix #1: Exact counterexample 0x0000000000010000ULL (lanes 0,2,3 == 0, lane 1 == 1) */
    const uint64_t ce = 0x0000000000010000ULL;
    uint64_t zmask = vs_ck64_zero_mask16(ce);
    CHECK(zmask == 0x8000800000008000ULL,
          "borrow-free SWAR sets lanes 0,2,3 and leaves lane 1 CLEAR on 0x0000000000010000ULL (no borrow!)");
    /* Verify with lanes 2,3 occupied too: lane 0 == 0, lane 1 == 1, lane 2 == 2, lane 3 == 3 */
    const uint64_t ce_occ = 0x0003000200010000ULL;
    CHECK(vs_ck64_zero_mask16(ce_occ) == 0x0000000000008000ULL,
          "borrow-free SWAR sets ONLY lane 0 on 0x0003000200010000ULL (no borrow into lane 1!)");
    /* Put fp=1 in lane 1, fp=2 in lane 2, fp=3 in lane 3, lane 0 empty: */
    uint64_t w_edge = (0x0001ULL << 16) | (0x0002ULL << 32) | (0x0003ULL << 48);
    CHECK(vs_ck64_find_empty(w_edge) == 0, "find_empty finds lane 0");
    CHECK(vs_ck64_find_fp(w_edge, 1u) == 1, "find_fp finds lane 1 (fp=1)");
    /* Put fp=1 in lane 1, fp=5 in lane 0 -> lane 0 matches fp=5 (d=0), lane 1 has d=1^5=4;
     * test lane 0 == fp=2, lane 1 == fp=3 -> XOR with target=2 gives lane 0 == 0, lane 1 == 1! */
    uint64_t w_xor = (0x0002ULL << 0) | (0x0003ULL << 16) | (0x0004ULL << 32) | (0x0005ULL << 48);
    uint64_t d_xor = (w_xor & VS_CK64_SWAR_FP_MASK) ^ (2ULL * VS_CK64_SWAR_LO);
    CHECK(vs_ck64_zero_mask16(d_xor) == 0x0000000000008000ULL,
          "borrow-free SWAR eq mask has zero false match on lane 1 when d = 0x...00010000");

    /* 10,000 random 64-bit words differential vs scalar reference */
    uint64_t st = 0xC0C0054321ULL;
    for (int t = 0; t < 10000; ++t) {
        uint64_t w = rng_next(&st);
        if ((t & 3) == 0) w &= ~0xFFFFULL; /* frequently make lane 0 empty to stress borrows */
        if ((t & 7) == 0) w = (w & ~0xFFFFFFFFULL) | 0x00010000ULL;
        int got_e = vs_ck64_find_empty(w);
        int ref_e = -1;
        for (int l = 0; l < 4; ++l) {
            if (((w >> (l * 16)) & 0x7FFFu) == 0u) { ref_e = l; break; }
        }
        CHECK(got_e == ref_e, "SWAR find_empty matches scalar ref");

        uint16_t qfp = (uint16_t)(1u + (rng_next(&st) % 32767u));
        int got_f = vs_ck64_find_fp(w, qfp);
        int ref_f = -1;
        for (int l = 0; l < 4; ++l) {
            if (((w >> (l * 16)) & 0x7FFFu) == qfp) { ref_f = l; break; }
        }
        CHECK(got_f == ref_f, "SWAR find_fp matches scalar ref");
    }

    /* Fix #2: Atomic kick-rollback saturation test (lost_on_fail == 0) */
    vs_cuckoo_swar64_fast_t cf;
    CHECK(vs_cuckoo_swar64_fast_init(&cf, 5u, 64u, 0x12345ULL), "fast cuckoo init 32 buckets (128 slots)");
    uint64_t inserted_keys[256];
    size_t n_ins = 0u;
    uint64_t snapshot[32];
    int saw_failure = 0;

    for (uint64_t k = 1ULL; k <= 250ULL; ++k) {
        memcpy(snapshot, cf.buckets, sizeof(snapshot));
        if (vs_cuckoo_swar64_fast_insert(&cf, k * 0x9e3779b97f4a7c15ULL)) {
            inserted_keys[n_ins++] = k * 0x9e3779b97f4a7c15ULL;
        } else {
            saw_failure = 1;
            /* Verify bucket state is BIT-FOR-BIT identical to pre-insert snapshot! */
            CHECK(memcmp(snapshot, cf.buckets, sizeof(snapshot)) == 0,
                  "atomic rollback restored all buckets bit-for-bit on saturation");
            break;
        }
    }
    CHECK(saw_failure == 1 && cf.stats.rollbacks == 1u && cf.stats.failed_inserts == 1u,
          "saturation rollback triggered cleanly");

    size_t lost_on_fail = 0u;
    for (size_t i = 0u; i < n_ins; ++i) {
        if (!vs_cuckoo_swar64_fast_contains(&cf, inserted_keys[i])) {
            lost_on_fail++;
        }
    }
    CHECK(lost_on_fail == 0u, "lost_on_fail == 0 after saturation rollback");
    CHECK(cf.stats.inserted == n_ins, "inserted counter exact");

    /* Delete check */
    CHECK(vs_cuckoo_swar64_fast_delete(&cf, inserted_keys[0]) == true, "fast cuckoo delete ok");
    vs_cuckoo_swar64_fast_free(&cf);

    printf("  [PASS] Egg 34 (vs_cuckoo_swar64_fast.h): borrow-free SWAR (10k fuzz) + atomic rollback (n=%zu, lost_on_fail=%zu)\n",
           n_ins, lost_on_fail);
}

/* =========================================================================
 * 6. Egg 42 (vs_veridll4.h) + SYNERGY #4 (VeriDLL4-AVX2 -> Cuckoo64-Fast)
 * ========================================================================= */

static void test_veridll4_and_synergy4(void) {
    /* Part A: Bit-exact AVX2 vs scalar parity + CRDT merge */
    const size_t N_PAR = 100000u;
    uint64_t *items = (uint64_t *)malloc(N_PAR * sizeof(uint64_t));
    CHECK(items != NULL, "veridll4 items alloc");
    uint64_t st = 0xD1142026ULL;
    for (size_t i = 0u; i < N_PAR; ++i) items[i] = rng_next(&st);

    vs_veridll4_t v_avx, v_sca, v_a, v_b;
    CHECK(vs_veridll4_init(&v_avx, 11u) == VS_VERIDLL4_OK, "veridll4 init avx");
    CHECK(vs_veridll4_init(&v_sca, 11u) == VS_VERIDLL4_OK, "veridll4 init scalar");
    CHECK(vs_veridll4_init(&v_a, 11u) == VS_VERIDLL4_OK, "veridll4 init a");
    CHECK(vs_veridll4_init(&v_b, 11u) == VS_VERIDLL4_OK, "veridll4 init b");

    CHECK(vs_veridll4_add_batch(&v_avx, items, N_PAR) == VS_VERIDLL4_OK, "add_batch avx2");
    CHECK(vs_veridll4_add_batch_scalar(&v_sca, items, N_PAR) == VS_VERIDLL4_OK, "add_batch scalar");
    CHECK(v_avx.min_zeros == v_sca.min_zeros && v_avx.min_zero_count == v_sca.min_zero_count,
          "AVX2 vs scalar metadata parity");
    for (uint32_t b = 0u; b < v_avx.num_buckets; ++b) {
        CHECK(vs_veridll4_decode_rho(&v_avx, b) == vs_veridll4_decode_rho(&v_sca, b),
              "AVX2 vs scalar decoded rho parity");
    }

    /* CRDT merge: merge(split1, split2) == full */
    CHECK(vs_veridll4_add_batch(&v_a, items, N_PAR / 2u) == VS_VERIDLL4_OK, "split a");
    CHECK(vs_veridll4_add_batch(&v_b, items + N_PAR / 2u, N_PAR - N_PAR / 2u) == VS_VERIDLL4_OK, "split b");
    CHECK(vs_veridll4_merge(&v_a, &v_b) == VS_VERIDLL4_OK, "merge a+b");
    for (uint32_t b = 0u; b < v_avx.num_buckets; ++b) {
        CHECK(vs_veridll4_decode_rho(&v_a, b) == vs_veridll4_decode_rho(&v_avx, b),
              "CRDT merge matches full stream bit-for-bit");
    }
    /* Idempotence: merge(v_a, v_a) == v_a */
    CHECK(vs_veridll4_merge(&v_a, &v_a) == VS_VERIDLL4_OK, "merge idempotent");
    for (uint32_t b = 0u; b < v_avx.num_buckets; ++b) {
        CHECK(vs_veridll4_decode_rho(&v_a, b) == vs_veridll4_decode_rho(&v_avx, b),
              "CRDT merge idempotence exact");
    }
    /* P2 Hardening: merge exceeding inline overflow cap (>64 buckets) preserves exact state & min_zero_count */
    {
        vs_veridll4_t ma, mb;
        CHECK(vs_veridll4_init(&ma, 8u) == VS_VERIDLL4_OK, "veridll4 merge-ov init a");
        CHECK(vs_veridll4_init(&mb, 8u) == VS_VERIDLL4_OK, "veridll4 merge-ov init b");
        /* Inject 80 high-rho overflow entries into mb (bucket 0 stays 0 so min_zeros == 0) */
        for (uint32_t b = 1u; b <= 80u; ++b) {
            vs_veridll4_write_nib(&mb, b, 15U);
            CHECK(vs_veridll4_ov_upsert(&mb, (uint16_t)b, (uint8_t)(20u + (b % 10u))) == VS_VERIDLL4_OK,
                  "veridll4 seed high-rho overflow bucket");
        }
        mb.min_zero_count = mb.num_buckets - 80u;
        CHECK(vs_veridll4_merge(&ma, &mb) == VS_VERIDLL4_OK, "veridll4 merge >64 overflow entries ok");
        CHECK(ma.ov_len == 80u && ma.ov_cap >= 80u, "veridll4 merge expanded overflow capacity");
        CHECK(ma.min_zero_count == ma.num_buckets - 80u, "veridll4 merge min_zero_count exact");
        for (uint32_t b = 0u; b < ma.num_buckets; ++b) {
            CHECK(vs_veridll4_decode_rho(&ma, b) == vs_veridll4_decode_rho(&mb, b),
                  "veridll4 merge >64 overflow rho bit-exact");
        }
        vs_veridll4_free(&ma);
        vs_veridll4_free(&mb);
    }

    vs_veridll4_free(&v_avx);
    vs_veridll4_free(&v_sca);
    vs_veridll4_free(&v_a);
    vs_veridll4_free(&v_b);
    free(items);

    /* Part B: SYNERGY #4 Real-Stream Demo (1,000,000-item skewed dedup stream, 30,000 distinct) */
    const size_t N_STREAM   = 1000000u;
    const size_t N_DISTINCT = 30000u;
    uint64_t *stream = (uint64_t *)malloc(N_STREAM * sizeof(uint64_t));
    uint64_t *uniq   = (uint64_t *)malloc(N_DISTINCT * sizeof(uint64_t));
    CHECK(stream && uniq, "synergy4 alloc");

    for (size_t i = 0u; i < N_DISTINCT; ++i) {
        uniq[i] = vs_veridll4_hash64((uint64_t)(i + 1u) * 0x517cc1b727220a95ULL);
    }
    /* Skewed Zipf-like stream: first pass ensures all 30k distinct appear, remainder heavily skewed */
    for (size_t i = 0u; i < N_DISTINCT; ++i) stream[i] = uniq[i];
    for (size_t i = N_DISTINCT; i < N_STREAM; ++i) {
        uint64_t r = rng_next(&st);
        /* 80% hot-set (top 500 keys), 20% uniform across all 30k keys */
        size_t idx = ((r & 7u) < 6u) ? (size_t)((r >> 8) % 500u) : (size_t)((r >> 8) % N_DISTINCT);
        stream[i] = uniq[idx];
    }

    double t0 = now_sec();
    double est_n = 0.0;
    uint32_t opt_log2 = vs_veridll4_presize_cuckoo_stream(stream, N_STREAM, 11u, 0.85, &est_n);
    double dt = now_sec() - t0;
    double mitems_s = (dt > 0.0) ? ((double)N_STREAM / dt / 1e6) : 0.0;

    double rel_err = fabs(est_n - (double)N_DISTINCT) / (double)N_DISTINCT;
    CHECK(rel_err < 0.08, "VeriDLL4-AVX2 1 KiB sketch cardinality error < 8%");

    uint32_t naive_log2 = vs_veridll4_size_cuckoo_pow2((double)N_STREAM, 0.85, 1u, 26u);
    CHECK(opt_log2 < naive_log2, "Synergy #4 pow2 buckets strictly smaller than naive stream-length sizing");

    /* Insert all 30,000 distinct keys into Synergy #4 sized vs_cuckoo_swar64_fast_t */
    vs_cuckoo_swar64_fast_t cf_opt;
    CHECK(vs_cuckoo_swar64_fast_init(&cf_opt, opt_log2, 500u, 0xCAFEULL), "synergy4 cuckoo init");
    size_t opt_fails = 0u;
    for (size_t i = 0u; i < N_DISTINCT; ++i) {
        if (!vs_cuckoo_swar64_fast_insert(&cf_opt, uniq[i])) opt_fails++;
    }
    CHECK(opt_fails == 0u, "Synergy #4 sized Cuckoo64-Fast achieves ZERO saturation failures");
    size_t missing = 0u;
    for (size_t i = 0u; i < N_DISTINCT; ++i) {
        if (!vs_cuckoo_swar64_fast_contains(&cf_opt, uniq[i])) missing++;
    }
    CHECK(missing == 0u, "Synergy #4 sized Cuckoo64-Fast retains 100% of distinct keys");

    /* Verify undersized filter (opt_log2 - 1 or -2) saturates */
    uint32_t under_log2 = (opt_log2 > 2u) ? (opt_log2 - 2u) : 1u;
    vs_cuckoo_swar64_fast_t cf_under;
    CHECK(vs_cuckoo_swar64_fast_init(&cf_under, under_log2, 500u, 0xCAFEULL), "undersized cuckoo init");
    size_t under_fails = 0u;
    for (size_t i = 0u; i < N_DISTINCT; ++i) {
        if (!vs_cuckoo_swar64_fast_insert(&cf_under, uniq[i])) under_fails++;
    }
    CHECK(under_fails > 0u, "undersized cuckoo confirms saturation without Synergy #4 sizing");

    size_t opt_bytes   = (size_t)(1ULL << opt_log2) * sizeof(uint64_t);
    size_t naive_bytes = (size_t)(1ULL << naive_log2) * sizeof(uint64_t);
    double ram_saved_x = (double)naive_bytes / (double)opt_bytes;

    vs_cuckoo_swar64_fast_free(&cf_opt);
    vs_cuckoo_swar64_fast_free(&cf_under);
    free(stream);
    free(uniq);

    printf("  [PASS] Egg 42 + SYNERGY #4: VeriDLL4-AVX2 est=%.0f (true=%zu, err=%.2f%%, %.1fM items/s) -> "
           "log2=%u (%zu KiB vs naive log2=%u %zu KiB = %.1fx RAM saved, 0 fails; undersized=%zu fails)\n",
           est_n, N_DISTINCT, rel_err * 100.0, mitems_s,
           opt_log2, opt_bytes / 1024u, naive_log2, naive_bytes / 1024u, ram_saved_x, under_fails);
}

/* =========================================================================
 * 7. Egg 41 (vs_exclip_avx2.h): Scoped 128D Low-Rank Exact IVF-Flat Check
 * ========================================================================= */

static void test_exclip_avx2(void) {
    const uint32_t N = 2048u;
    const uint32_t D = 128u;
    const uint32_t NLIST = 16u;
    const uint32_t SUB_M = 16u;
    const uint32_t K = 10u;
    const uint32_t NPROBE = 8u;

    float *centroids = (float *)malloc((size_t)NLIST * D * sizeof(float));
    float *vecs      = (float *)malloc((size_t)N * D * sizeof(float));
    CHECK(centroids && vecs, "exclip alloc");

    uint64_t st = 0xE8C119ULL;
    /* Clustered + low-rank (rank-12 dominant signal + small noise) inside verified 64D-256D envelope */
    for (uint32_t c = 0u; c < NLIST; ++c) {
        for (uint32_t d = 0u; d < D; ++d) {
            centroids[(size_t)c * D + d] = rng_gauss_f(&st) * (d < 12u ? 2.5f : 0.25f);
        }
    }
    for (uint32_t i = 0u; i < N; ++i) {
        uint32_t c = i % NLIST;
        for (uint32_t d = 0u; d < D; ++d) {
            vecs[(size_t)i * D + d] = centroids[(size_t)c * D + d] +
                                      rng_gauss_f(&st) * (d < 12u ? 0.6f : 0.08f);
        }
    }

    vs_exclip_index_t idx;
    memset(&idx, 0, sizeof(idx));
    CHECK(vs_exclip_index_build(&idx, vecs, N, D, centroids, NLIST, SUB_M, 42ULL) == VS_EXCLIP_OK,
          "exclip build ok");

    /* NaN rejection */
    float bad_q[128];
    memcpy(bad_q, vecs, sizeof(bad_q));
    bad_q[5] = (float)NAN;
    vs_exclip_topk_item_t tmp_res[10];
    uint32_t tmp_cnt = 0u;
    CHECK(vs_exclip_search_topk(&idx, bad_q, NPROBE, K, tmp_res, &tmp_cnt, NULL, 0) == VS_EXCLIP_ERR_NONFINITE,
          "exclip rejects NaN query");

    uint64_t total_exclip_evals = 0u, total_flat_evals = 0u;
    for (uint32_t q_i = 0u; q_i < 24u; ++q_i) {
        float q[128];
        uint32_t c = q_i % NLIST;
        for (uint32_t d = 0u; d < D; ++d) {
            q[d] = centroids[(size_t)c * D + d] + rng_gauss_f(&st) * (d < 12u ? 0.5f : 0.08f);
        }
        vs_exclip_topk_item_t res_avx[10], res_sca[10], res_flat[10];
        uint32_t cnt_avx = 0u, cnt_sca = 0u, cnt_flat = 0u;
        vs_exclip_search_stats_t s_avx, s_sca;
        memset(&s_avx, 0, sizeof(s_avx));
        memset(&s_sca, 0, sizeof(s_sca));
        uint64_t flat_evals = 0u;

        CHECK(vs_exclip_search_topk(&idx, q, NPROBE, K, res_avx, &cnt_avx, &s_avx, 0) == VS_EXCLIP_OK, "exclip avx ok");
        CHECK(vs_exclip_search_topk(&idx, q, NPROBE, K, res_sca, &cnt_sca, &s_sca, 1) == VS_EXCLIP_OK, "exclip sca ok");
        CHECK(vs_exclip_search_flat(&idx, q, NPROBE, K, res_flat, &cnt_flat, &flat_evals, 0) == VS_EXCLIP_OK, "flat ok");
        CHECK(cnt_avx == K && cnt_sca == K && cnt_flat == K, "exclip topk count == K");
        for (uint32_t k = 0u; k < K; ++k) {
            CHECK(res_avx[k].id == res_flat[k].id && res_avx[k].id == res_sca[k].id,
                  "exclip 0% false prunes & AVX2/scalar exact parity");
            CHECK(res_avx[k].dist == res_sca[k].dist, "exclip 0-ULP AVX2 vs scalar distance parity");
        }
        total_exclip_evals += s_avx.full_evals;
        total_flat_evals   += flat_evals;
    }
    double prune_pct = 100.0 * (1.0 - (double)total_exclip_evals / (double)total_flat_evals);
    CHECK(total_exclip_evals < total_flat_evals / 2u, "exclip prunes >50% of full L2 evals in 128D low-rank envelope");

    /* Verify auto-dispatch helpers: vs_exclip_should_use(dim), _index, _search_auto */
    CHECK(vs_exclip_should_use(16u) == 0, "exclip_should_use(16) == 0");
    CHECK(vs_exclip_should_use(64u) == 1, "exclip_should_use(64) == 1");
    CHECK(vs_exclip_should_use(128u) == 1, "exclip_should_use(128) == 1");
    CHECK(vs_exclip_should_use(256u) == 1, "exclip_should_use(256) == 1");
    CHECK(vs_exclip_should_use(512u) == 0, "exclip_should_use(512) == 0");
    CHECK(vs_exclip_should_use(768u) == 0, "exclip_should_use(768) == 0");
    CHECK(vs_exclip_should_use_index(&idx) == 1, "128D low-rank index selects ExCLIP pruning");
    {
        vs_exclip_topk_item_t res_auto[10], res_flat[10];
        uint32_t cnt_auto = 0u, cnt_flat = 0u;
        vs_exclip_search_stats_t s_auto;
        memset(&s_auto, 0, sizeof(s_auto));
        CHECK(vs_exclip_search_auto(&idx, vecs, NPROBE, K, res_auto, &cnt_auto, &s_auto, 0) == VS_EXCLIP_OK,
              "exclip_search_auto ok");
        CHECK(vs_exclip_search_flat(&idx, vecs, NPROBE, K, res_flat, &cnt_flat, NULL, 0) == VS_EXCLIP_OK,
              "exclip_search_flat ok");
        CHECK(cnt_auto == K && cnt_flat == K, "exclip_search_auto count == K");
        for (uint32_t k = 0u; k < K; ++k) {
            CHECK(res_auto[k].id == res_flat[k].id && res_auto[k].dist == res_flat[k].dist,
                  "exclip_search_auto exact parity with flat");
        }
    }

    vs_exclip_index_free(&idx);
    free(centroids);
    free(vecs);
    printf("  [PASS] Egg 41 (vs_exclip_avx2.h): 128D exact IVF-Flat 0%% false prunes, 0-ULP parity, %.1f%% evals pruned\n",
           prune_pct);
}

/* =========================================================================
 * 7b. P0-3 Red-Team Regression (vs_exclip_avx2.h): FP32 Catastrophic
 *     Cancellation in r_perp / q_perp for Large-Magnitude Subspace Vectors
 * ========================================================================= */

static void test_exclip_p0_3_cancellation_regression(void) {
    const uint32_t N     = 64u;
    const uint32_t D     = 64u;
    const uint32_t NLIST = 1u;
    const uint32_t SUB_M = 8u;
    const float scales[2] = { 1e4f, 1e5f };
    const float perp_limits[2] = { 1e-2f, 1e-1f };
    float r_perp_seen[2] = { 0.0f, 0.0f };

    for (int si = 0; si < 2; ++si) {
        float scale = scales[si];
        float centroid[64];
        memset(centroid, 0, sizeof(centroid));
        float *vecs = (float *)calloc((size_t)N * D, sizeof(float));
        CHECK(vecs != NULL, "p0-3 vecs alloc");

        uint64_t rng = 0xDEADBEEF1234ULL ^ (uint64_t)(si + 1);
        float basis4[4][64];
        for (int b = 0; b < 4; ++b) {
            float n2 = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                basis4[b][d] = rng_gauss_f(&rng);
                n2 += basis4[b][d] * basis4[b][d];
            }
            float inv = 1.0f / sqrtf(n2);
            for (uint32_t d = 0u; d < D; ++d) basis4[b][d] *= inv;
        }
        /* All 64 vectors lie strictly inside span(basis4) at magnitude ~scale
         * with O(1) intra-cluster spread — prior r2 - par2 yielded r_perp~5.66
         * and 7-16/64 false prunes! */
        for (uint32_t i = 0u; i < N; ++i) {
            float c0 = scale + rng_gauss_f(&rng) * 0.5f;
            float c1 = rng_gauss_f(&rng) * 0.5f;
            float c2 = rng_gauss_f(&rng) * 0.5f;
            float c3 = rng_gauss_f(&rng) * 0.5f;
            for (uint32_t d = 0u; d < D; ++d) {
                vecs[(size_t)i * D + d] = c0 * basis4[0][d] + c1 * basis4[1][d] +
                                          c2 * basis4[2][d] + c3 * basis4[3][d];
            }
        }

        vs_exclip_index_t idx;
        memset(&idx, 0, sizeof(idx));
        CHECK(vs_exclip_index_build(&idx, vecs, N, D, centroid, NLIST, SUB_M, 77ULL) == VS_EXCLIP_OK,
              "p0-3 exclip build ok");
        r_perp_seen[si] = idx.clusters[0].r_perp_max;
        CHECK(idx.clusters[0].r_perp_max < perp_limits[si],
              "p0-3 direct residual deflation eliminates catastrophic cancellation in r_perp_max");

        uint32_t false_prunes_avx = 0u;
        uint32_t false_prunes_sca = 0u;
        for (uint32_t qi = 0u; qi < N; ++qi) {
            float q[64];
            for (uint32_t d = 0u; d < D; ++d) q[d] = vecs[(size_t)qi * D + d] + 5e-4f;

            /* k = 1 exactness check (AVX2 & Scalar vs Flat) */
            vs_exclip_topk_item_t r_avx[5], r_sca[5], r_flt[5];
            uint32_t ca = 0u, cs = 0u, cf = 0u;
            CHECK(vs_exclip_search_topk(&idx, q, 1u, 1u, r_avx, &ca, NULL, 0) == VS_EXCLIP_OK, "p0-3 k=1 avx ok");
            CHECK(vs_exclip_search_topk(&idx, q, 1u, 1u, r_sca, &cs, NULL, 1) == VS_EXCLIP_OK, "p0-3 k=1 sca ok");
            CHECK(vs_exclip_search_flat(&idx, q, 1u, 1u, r_flt, &cf, NULL, 0) == VS_EXCLIP_OK, "p0-3 k=1 flt ok");
            CHECK(ca == 1u && cs == 1u && cf == 1u, "p0-3 k=1 count == 1");
            if (r_avx[0].id != r_flt[0].id || r_avx[0].dist != r_flt[0].dist) false_prunes_avx++;
            if (r_sca[0].id != r_flt[0].id || r_sca[0].dist != r_flt[0].dist) false_prunes_sca++;
            CHECK(r_avx[0].id == r_sca[0].id && r_avx[0].dist == r_sca[0].dist,
                  "p0-3 k=1 AVX2 vs scalar 0-ULP parity");

            /* k = 5 exactness check (AVX2 & Scalar vs Flat) */
            CHECK(vs_exclip_search_topk(&idx, q, 1u, 5u, r_avx, &ca, NULL, 0) == VS_EXCLIP_OK, "p0-3 k=5 avx ok");
            CHECK(vs_exclip_search_topk(&idx, q, 1u, 5u, r_sca, &cs, NULL, 1) == VS_EXCLIP_OK, "p0-3 k=5 sca ok");
            CHECK(vs_exclip_search_flat(&idx, q, 1u, 5u, r_flt, &cf, NULL, 0) == VS_EXCLIP_OK, "p0-3 k=5 flt ok");
            CHECK(ca == 5u && cs == 5u && cf == 5u, "p0-3 k=5 count == 5");
            for (uint32_t k = 0u; k < 5u; ++k) {
                if (r_avx[k].id != r_flt[k].id) false_prunes_avx++;
                if (r_sca[k].id != r_flt[k].id) false_prunes_sca++;
                CHECK(r_avx[k].id == r_sca[k].id && r_avx[k].dist == r_sca[k].dist,
                      "p0-3 k=5 AVX2 vs scalar 0-ULP parity");
            }
        }
        CHECK(false_prunes_avx == 0u, "p0-3 0/64 false prunes (AVX2)");
        CHECK(false_prunes_sca == 0u, "p0-3 0/64 false prunes (Scalar)");

        vs_exclip_index_free(&idx);
        free(vecs);
    }

    printf("  [PASS] P0-3 (vs_exclip_avx2.h): 0/64 false prunes at 1e4 (r_perp_max=%.2e) & 1e5 (r_perp_max=%.2e)\n",
           r_perp_seen[0], r_perp_seen[1]);
}

/* =========================================================================
 * 8. Egg 33 (vs_e8q_midrise_avx2.h) + FWHT Pre-Rotation Synergy Recall Boost
 * ========================================================================= */

typedef struct {
    float    score;
    uint32_t id;
} score_item_t;

static int cmp_score_desc(const void *a, const void *b) {
    const score_item_t *pa = (const score_item_t *)a;
    const score_item_t *pb = (const score_item_t *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return 1;
    return (pa->id < pb->id) ? -1 : (pa->id > pb->id ? 1 : 0);
}

static double eval_e8q_recall_r10_at_100(size_t D, int use_fwht, uint64_t seed) {
    const size_t N  = 2048u; /* 64 batches of 32 */
    const size_t NB = N / 32u;
    const size_t Q  = 48u;
    const size_t L  = D / 8u;

    float *db_raw  = (float *)malloc(N * D * sizeof(float));
    float *q_raw   = (float *)malloc(Q * D * sizeof(float));
    float *db_work = (float *)malloc(N * D * sizeof(float));
    float *q_work  = (float *)malloc(Q * D * sizeof(float));
    uint8_t *codes_p = (uint8_t *)calloc(NB * L * 32u, 1u);
    uint8_t *codes_o = (uint8_t *)calloc(NB * L * 32u, 1u);
    float *fl0 = (float *)malloc(L * 16u * sizeof(float));
    float *fl1 = (float *)malloc(L * 16u * sizeof(float));
    uint8_t *ul0 = (uint8_t *)malloc(L * 16u);
    uint8_t *ul1 = (uint8_t *)malloc(L * 16u);
    uint32_t *u32_scores = (uint32_t *)malloc(N * sizeof(uint32_t));
    score_item_t *gt  = (score_item_t *)malloc(N * sizeof(score_item_t));
    score_item_t *est = (score_item_t *)malloc(N * sizeof(score_item_t));

    /* Generate realistic anisotropic / heavy-tailed LLM/Transformer embeddings:
     * power-law PCA spectrum (sigma_d ~ (d+1)^-0.75) + global outlier channels,
     * where early 8D blocks carry much higher variance than tail blocks.
     * Without FWHT, E8Q unit-norm 8D block quantization & global LUT scaling
     * distort block weights and crush tail-block precision; FWHT equalizes
     * energy across all L blocks while preserving exact inner products! */
    float *col_scale = (float *)malloc(D * sizeof(float));
    for (size_t d = 0u; d < D; ++d) {
        col_scale[d] = powf((float)(d + 1u), -0.75f);
        if (d < 4u) col_scale[d] *= 3.0f; /* global LLM outlier channels */
    }
    uint64_t st = seed;
    for (size_t i = 0u; i < N; ++i) {
        float *v = db_raw + i * D;
        float nrm2 = 0.0f;
        for (size_t d = 0u; d < D; ++d) {
            float g = rng_gauss_f(&st) * col_scale[d];
            v[d] = g;
            nrm2 += g * g;
        }
        float inv = 1.0f / sqrtf(nrm2);
        for (size_t d = 0u; d < D; ++d) v[d] *= inv;
    }
    for (size_t qi = 0u; qi < Q; ++qi) {
        size_t base_id = (size_t)(rng_next(&st) % N);
        float *qv = q_raw + qi * D;
        const float *bv = db_raw + base_id * D;
        float nrm2 = 0.0f;
        for (size_t d = 0u; d < D; ++d) {
            float g = bv[d] + rng_gauss_f(&st) * col_scale[d] * 0.25f;
            qv[d] = g;
            nrm2 += g * g;
        }
        float inv = 1.0f / sqrtf(nrm2);
        for (size_t d = 0u; d < D; ++d) qv[d] *= inv;
    }
    free(col_scale);

    memcpy(db_work, db_raw, N * D * sizeof(float));
    memcpy(q_work, q_raw, Q * D * sizeof(float));

    if (use_fwht) {
        for (size_t i = 0u; i < N; ++i) {
            CHECK(vs_e8q_rht_inplace_f32(db_work + i * D, D, 0xF00DCAFEULL) == VS_E8Q_MR_OK, "rht db ok");
        }
        for (size_t qi = 0u; qi < Q; ++qi) {
            CHECK(vs_e8q_rht_inplace_f32(q_work + qi * D, D, 0xF00DCAFEULL) == VS_E8Q_MR_OK, "rht q ok");
        }
    }

    /* Encode DB into FastScan [batch][L][32] layout */
    uint8_t *tmp_c = (uint8_t *)malloc(L);
    for (size_t i = 0u; i < N; ++i) {
        CHECK(vs_e8q_cfs_encode_vec(db_work + i * D, D, tmp_c) == VS_E8Q_MR_OK, "cfs encode ok");
        size_t b = i / 32u;
        size_t lane = i % 32u;
        for (size_t l = 0u; l < L; ++l) {
            codes_p[b * L * 32u + l * 32u + lane] = tmp_c[l];
        }
    }
    free(tmp_c);
    CHECK(vs_e8q_pack_port0_opt(codes_p, codes_o, NB * L * 32u) == VS_E8Q_MR_OK, "pack port0 opt ok");

    double total_hits = 0.0;
    for (size_t qi = 0u; qi < Q; ++qi) {
        const float *qr = q_raw + qi * D;
        const float *qw = q_work + qi * D;

        /* Ground truth exact FP32 inner products */
        for (size_t i = 0u; i < N; ++i) {
            float dot = 0.0f;
            const float *dr = db_raw + i * D;
            for (size_t d = 0u; d < D; ++d) dot += qr[d] * dr[d];
            gt[i].score = dot;
            gt[i].id    = (uint32_t)i;
        }
        qsort(gt, N, sizeof(score_item_t), cmp_score_desc);

        /* E8Q Mid-Rise FastScan */
        float scale = 0.0f;
        CHECK(vs_e8q_cfs_build_flut(qw, D, fl0, fl1) == VS_E8Q_MR_OK, "build flut ok");
        CHECK(vs_e8q_build_midrise_lut(fl0, fl1, L, ul0, ul1, &scale) == VS_E8Q_MR_OK, "build midrise lut ok");
        CHECK(vs_e8q_scan_midrise_vpavgb_opt(codes_o, ul0, ul1, NB, L, u32_scores) == VS_E8Q_MR_OK, "midrise scan ok");

        for (size_t i = 0u; i < N; ++i) {
            est[i].score = (float)vs_e8q_decode_vpavgb_score(u32_scores[i], L, (double)scale);
            est[i].id    = (uint32_t)i;
        }
        qsort(est, N, sizeof(score_item_t), cmp_score_desc);

        int hits = 0;
        for (int t = 0; t < 10; ++t) {
            for (int c = 0; c < 100; ++c) {
                if (est[c].id == gt[t].id) { hits++; break; }
            }
        }
        total_hits += (double)hits / 10.0;
    }

    free(db_raw); free(q_raw); free(db_work); free(q_work);
    free(codes_p); free(codes_o); free(fl0); free(fl1);
    free(ul0); free(ul1); free(u32_scores); free(gt); free(est);
    return total_hits / (double)Q;
}

static void test_e8q_midrise_and_fwht_synergy(void) {
    /* Part A: Exact orthogonality of FWHT/RHT on 128D (pow2) and 768D (non-pow2 = 512+256) */
    const size_t dims[2] = { 128u, 768u };
    uint64_t st = 0xE8AF0123ULL;
    for (int di = 0; di < 2; ++di) {
        size_t D = dims[di];
        float *x = (float *)malloc(D * sizeof(float));
        float *y = (float *)malloc(D * sizeof(float));
        float *rx = (float *)malloc(D * sizeof(float));
        float *ry = (float *)malloc(D * sizeof(float));
        for (size_t i = 0u; i < D; ++i) {
            x[i] = rng_gauss_f(&st);
            y[i] = rng_gauss_f(&st);
        }
        memcpy(rx, x, D * sizeof(float));
        memcpy(ry, y, D * sizeof(float));
        double dot_before = 0.0, nx_before = 0.0;
        for (size_t i = 0u; i < D; ++i) {
            dot_before += (double)x[i] * (double)y[i];
            nx_before  += (double)x[i] * (double)x[i];
        }
        CHECK(vs_e8q_rht_inplace_f32(rx, D, 0x99887766ULL) == VS_E8Q_MR_OK, "rht x ok");
        CHECK(vs_e8q_rht_inplace_f32(ry, D, 0x99887766ULL) == VS_E8Q_MR_OK, "rht y ok");
        double dot_after = 0.0, nx_after = 0.0;
        for (size_t i = 0u; i < D; ++i) {
            dot_after += (double)rx[i] * (double)ry[i];
            nx_after  += (double)rx[i] * (double)rx[i];
        }
        CHECK(fabs(dot_after - dot_before) < 1e-3, "RHT preserves inner product <Rx, Ry> == <x, y>");
        CHECK(fabs(nx_after - nx_before) < 1e-3, "RHT preserves L2 norm ||Rx|| == ||x||");
        free(x); free(y); free(rx); free(ry);
    }

    /* Part B: AVX2 vs Scalar bit-exact parity across L=16, L=96, and L=300 (> 257 chunk flush!) */
    const size_t test_Ls[3] = { 16u, 96u, 300u };
    for (int li = 0; li < 3; ++li) {
        size_t L = test_Ls[li];
        size_t NB = 4u;
        uint8_t *cp = (uint8_t *)malloc(NB * L * 32u);
        uint8_t *co = (uint8_t *)malloc(NB * L * 32u);
        uint8_t *u0 = (uint8_t *)malloc(L * 16u);
        uint8_t *u1 = (uint8_t *)malloc(L * 16u);
        uint32_t out_a[128], out_s[128], out_d[128], out_e_a[128], out_e_s[128];

        for (size_t i = 0u; i < NB * L * 32u; ++i) cp[i] = (uint8_t)(rng_next(&st) & 0xFFu);
        for (size_t i = 0u; i < L * 16u; ++i) {
            u0[i] = (uint8_t)(rng_next(&st) & 0xFFu);
            u1[i] = (uint8_t)(rng_next(&st) & 0xFFu);
        }
        CHECK(vs_e8q_pack_port0_opt(cp, co, NB * L * 32u) == VS_E8Q_MR_OK, "pack opt");
        CHECK(vs_e8q_scan_midrise_vpavgb_opt(co, u0, u1, NB, L, out_a) == VS_E8Q_MR_OK, "opt avx2");
        CHECK(vs_e8q_scan_midrise_vpavgb_opt_scalar(co, u0, u1, NB, L, out_s) == VS_E8Q_MR_OK, "opt scalar");
        CHECK(vs_e8q_scan_midrise_vpavgb_dropin(cp, u0, u1, NB, L, out_d) == VS_E8Q_MR_OK, "dropin avx2");
        CHECK(vs_e8q_scan_midrise_exact8(co, u0, u1, NB, L, out_e_a) == VS_E8Q_MR_OK, "exact8 avx2");
        CHECK(vs_e8q_scan_midrise_exact8_scalar(co, u0, u1, NB, L, out_e_s) == VS_E8Q_MR_OK, "exact8 scalar");

        for (size_t i = 0u; i < 128u; ++i) {
            CHECK(out_a[i] == out_s[i] && out_a[i] == out_d[i], "vpavgb opt/dropin/scalar bit-exact");
            CHECK(out_e_a[i] == out_e_s[i], "exact8 avx2 vs scalar bit-exact");
        }
        free(cp); free(co); free(u0); free(u1);
    }

    /* Part B2: Bit-exact differential verification of AVX2 vs_e8q_build_midrise_lut */
    {
        const size_t L_lut = 16u;
        const size_t n_lut = L_lut * 16u;
        float fl0[256], fl1[256];
        uint8_t ul0[256], ul1[256];
        for (size_t i = 0u; i < n_lut; ++i) {
            fl0[i] = rng_gauss_f(&st) * 3.5f;
            fl1[i] = rng_gauss_f(&st) * 3.5f;
        }
        float sc = 0.0f;
        CHECK(vs_e8q_build_midrise_lut(fl0, fl1, L_lut, ul0, ul1, &sc) == VS_E8Q_MR_OK,
              "build_midrise_lut ok");
        float max_abs = 0.0f;
        for (size_t i = 0u; i < n_lut; ++i) {
            if (fabsf(fl0[i]) > max_abs) max_abs = fabsf(fl0[i]);
            if (fabsf(fl1[i]) > max_abs) max_abs = fabsf(fl1[i]);
        }
        float ref_sc = max_abs / 127.5f;
        CHECK(sc == ref_sc, "build_midrise_lut scale bit-exact");
        for (size_t i = 0u; i < n_lut; ++i) {
            int r0 = (int)floorf(128.0f + fl0[i] / ref_sc);
            int r1 = (int)floorf(128.0f + fl1[i] / ref_sc);
            if (r0 < 0) r0 = 0; else if (r0 > 255) r0 = 255;
            if (r1 < 0) r1 = 0; else if (r1 > 255) r1 = 255;
            CHECK(ul0[i] == (uint8_t)r0 && ul1[i] == (uint8_t)r1,
                  "build_midrise_lut AVX2 matches scalar bit-for-bit");
        }
        fl0[13] = (float)NAN;
        CHECK(vs_e8q_build_midrise_lut(fl0, fl1, L_lut, ul0, ul1, &sc) == VS_E8Q_MR_ERR_NAN,
              "build_midrise_lut rejects NaN");
        fl0[13] = (float)INFINITY;
        CHECK(vs_e8q_build_midrise_lut(fl0, fl1, L_lut, ul0, ul1, &sc) == VS_E8Q_MR_ERR_NAN,
              "build_midrise_lut rejects Inf");
    }

    /* Part C: FWHT + E8Q Mid-Rise Recall@10@100 Boost on Heavy-Tailed 128D & 768D Corpora */
    double r128_raw  = eval_e8q_recall_r10_at_100(128u, 0, 0x128128ULL);
    double r128_fwht = eval_e8q_recall_r10_at_100(128u, 1, 0x128128ULL);
    double r768_raw  = eval_e8q_recall_r10_at_100(768u, 0, 0x768768ULL);
    double r768_fwht = eval_e8q_recall_r10_at_100(768u, 1, 0x768768ULL);

    CHECK(r128_fwht > r128_raw + 0.05, "FWHT pre-rotation measurably boosts 128D E8Q R@10@100");
    CHECK(r768_fwht > r768_raw + 0.05, "FWHT pre-rotation measurably boosts 768D E8Q R@10@100");

    printf("  [PASS] Egg 33 (vs_e8q_midrise_avx2.h + FWHT): L=16/96/300 bit-exact; "
           "128D R@10@100 %.3f -> %.3f (+%.1f pp); 768D R@10@100 %.3f -> %.3f (+%.1f pp)\n",
           r128_raw, r128_fwht, (r128_fwht - r128_raw) * 100.0,
           r768_raw, r768_fwht, (r768_fwht - r768_raw) * 100.0);
}

int main(void) {
    printf("=== veric-systems v1.6 Wave 1-5 Verified Integrations & Synergy #4 Suite ===\n");
    test_cspq_p0_security_and_trusted();
    test_ozaki_null_slice_guard();
    test_merit_overflow_and_handles();
    test_s3fifo_stream();
    test_cuckoo_swar64_fast_fixes();
    test_veridll4_and_synergy4();
    test_exclip_avx2();
    test_exclip_p0_3_cancellation_regression();
    test_e8q_midrise_and_fwht_synergy();

    printf("\nSUMMARY: %llu checks passed, %llu failed.\n",
           (unsigned long long)g_checks_passed,
           (unsigned long long)g_checks_failed);
    return (g_checks_failed == 0u) ? 0 : 1;
}
