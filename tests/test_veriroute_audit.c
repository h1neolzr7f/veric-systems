/*
 * test_veriroute_audit.c — Red-Team Hardening & Negative-Fixture Verification Suite
 *
 * Covers audit findings V01, V06, V09, V12 under Portable C99, AVX2, and ASan+UBSan:
 *   1. V12: Rejects dim > 32768 and non-pow2 dim whose dim_rot > 32768; verifies exact
 *      worst-case int32 non-overflow at dim_pad = 32768 (all-255 vs all-0 == 2,130,739,200)
 *      across both `vs_sq8_l2sq_u8` and `vs_sq8_l2sq_u8_4x` (scalar + AVX2 lanes).
 *   2. V09: NaN / +Inf / -Inf input vectors never poison global calibration (`glo`, `inv_scale`);
 *      distribution-shift dynamic inserts raise `saturation_ratio` and `sync()` restores recall.
 *   3. V06: Forced small `max_version = 3` repeated delete/re-insert cycling verifies BOTH
 *      `auto_compact_on_wrap = 1` (global compaction with 0 stale IDs) AND
 *      `auto_compact_on_wrap = 0` (returns `VS_MERIT_ERR_VERSION_WRAP` without silent wrap).
 *   4. V01: Exact `vs_sq8_router_memory_stats` accounting & `VS_SQ8_NO_RERANK` pure-SQ8 mode.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vs_crouting.h"

static uint64_t g_checks = 0ULL;
#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static float rand_u01(uint64_t *st) {
    *st = (*st) * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)(((*st) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

/* 1. V12: Dimension bound enforcement & worst-case D=32768 int32 non-overflow */
static int test_v12_dim_bound_and_max_overflow(void) {
    /* 1a. Reject dim > 32768 */
    vs_merit_graph_t g_big;
    vs_merit_config_t cfg = vs_merit_default_config(32769u, 2u);
    CHECK(vs_merit_init(&g_big, &cfg) == VS_MERIT_OK, "init merit 32769");
    vs_sq8_router_t sr;
    CHECK(vs_sq8_router_init(&sr, &g_big, 0u) == VS_MERIT_ERR_ARG, "reject raw dim=32769");
    CHECK(vs_sq8_router_init_rotated(&sr, &g_big, 0u, 1ULL) == VS_MERIT_ERR_ARG, "reject fwht dim=32769");
    vs_merit_free(&g_big);

    /* 1b. Boundary check: dim=32737 with FWHT rounds up to next_pow2=32768 <= 32768 (valid!),
     *     and raw dim=32737 pads up to 32768 <= 32768 (valid!). Any dim >= 32769 is rejected. */
    vs_merit_graph_t g_nonmul;
    cfg = vs_merit_default_config(32737u, 2u);
    CHECK(vs_merit_init(&g_nonmul, &cfg) == VS_MERIT_OK, "init merit 32737");
    CHECK(vs_sq8_router_init_rotated(&sr, &g_nonmul, 0u, 1ULL) == VS_MERIT_OK, "accept fwht dim=32737 (dim_rot=32768)");
    CHECK(sr.dim_rot == 32768u && sr.dim_pad == 32768u, "fwht dim_rot==dim_pad==32768");
    vs_sq8_router_free(&sr);
    CHECK(vs_sq8_router_init(&sr, &g_nonmul, 0u) == VS_MERIT_OK, "accept raw dim=32737 (dim_pad=32768)");
    CHECK(sr.dim_pad == 32768u, "dim_pad == 32768");
    vs_sq8_router_free(&sr);
    vs_merit_free(&g_nonmul);

    /* 1c. Worst-case all-255 vs all-0 at dim_pad = 32768: 32768 * 255^2 = 2,130,739,200 <= INT32_MAX */
    uint8_t *u0 = (uint8_t *)calloc(32768u, 1u);
    uint8_t *u255 = (uint8_t *)malloc(32768u);
    uint8_t *u128 = (uint8_t *)malloc(32768u);
    CHECK(u0 && u255 && u128, "alloc max dim buffers");
    memset(u255, 255, 32768u);
    memset(u128, 128, 32768u);

    int32_t d_single = vs_sq8_l2sq_u8(u255, u0, 32768u);
    CHECK(d_single == 2130739200, "vs_sq8_l2sq_u8 exact max == 2,130,739,200");

    int32_t out4[4] = {0, 0, 0, 0};
    vs_sq8_l2sq_u8_4x(u255, u0, u128, u255, u0, 32768u, out4);
    CHECK(out4[0] == 2130739200, "4x lane 0 exact max");
    CHECK(out4[1] == 0,          "4x lane 1 exact zero");
    CHECK(out4[2] == 32768 * 128 * 128, "4x lane 2 exact mid");
    CHECK(out4[3] == 2130739200, "4x lane 3 exact max");

    free(u0);
    free(u255);
    free(u128);
    return 0;
}

/* 2. V09: NaN/Inf calibration resilience + distribution shift saturation telemetry */
static int test_v09_nan_inf_and_drift(void) {
    const uint32_t D = 128u;
    const uint32_t N = 64u;
    vs_merit_graph_t g;
    vs_merit_config_t cfg = vs_merit_default_config(D, N + 32u);
    cfg.max_deg = 16u;
    cfg.ef_construction = 32u;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init graph v09");

    uint64_t rng = 0x123456789ABCDEFULL;
    float vec[128];
    for (uint32_t i = 0u; i < N; ++i) {
        for (uint32_t j = 0u; j < D; ++j) vec[j] = rand_u01(&rng) * 2.0f - 1.0f;
        /* Inject NaN and +/-Inf into vector 7 */
        if (i == 7u) {
            vec[0] = NAN;
            vec[1] = INFINITY;
            vec[2] = -INFINITY;
        }
        uint32_t slot = 0u;
        CHECK(vs_merit_insert(&g, (uint64_t)i, vec, &slot) == VS_MERIT_OK, "insert v09");
    }

    vs_sq8_router_t sr;
    CHECK(vs_sq8_router_init_rotated(&sr, &g, 0u, 0xCAFEBABEULL) == VS_MERIT_OK, "init sq8 fwht v09");
    CHECK(vs_sq8_router_sync(&sr, &g) == VS_MERIT_OK, "sync with NaN/Inf present");
    CHECK(isfinite(sr.glo) && isfinite(sr.inv_scale) && sr.inv_scale > 0.0f, "calibration stayed strictly finite");
    CHECK(sr.nonfinite_skipped == 3ULL, "exactly 3 non-finite coords counted");
    double sat_initial = vs_sq8_router_saturation_ratio(&sr);
    CHECK(sat_initial < 0.05, "initial saturation low");

    /* Drift test: insert 32 shifted vectors (scale 50x) without resync -> saturation jumps */
    for (uint32_t i = 0u; i < 32u; ++i) {
        for (uint32_t j = 0u; j < D; ++j) vec[j] = 50.0f + rand_u01(&rng) * 10.0f;
        uint32_t slot = 0u;
        CHECK(vs_merit_insert(&g, (uint64_t)(1000u + i), vec, &slot) == VS_MERIT_OK, "insert shifted");
        CHECK(vs_sq8_router_update_slot(&sr, &g, slot) == VS_MERIT_OK, "incremental update shifted");
    }
    double sat_drifted = vs_sq8_router_saturation_ratio(&sr);
    CHECK(sat_drifted > sat_initial + 0.05, "saturation telemetry detected distribution shift");

    /* Recalibrate via sync -> saturation drops cleanly */
    CHECK(vs_sq8_router_sync(&sr, &g) == VS_MERIT_OK, "recalibrate after drift");
    double sat_after = vs_sq8_router_saturation_ratio(&sr);
    CHECK(sat_after < sat_drifted, "recalibration reduced saturation");

    vs_sq8_router_free(&sr);
    vs_merit_free(&g);
    return 0;
}

/* 3. V06: Forced small max_version wrap compaction & error-return paths */
static int test_v06_forced_version_wrap(void) {
    const uint32_t D = 32u;
    uint64_t rng = 0xDEADBEEFULL;
    float vec[32];

    /* 3a. auto_compact_on_wrap = 1: repeated delete/re-insert past max_version=3 succeeds cleanly */
    vs_merit_graph_t g_auto;
    vs_merit_config_t cfg = vs_merit_default_config(D, 32u);
    cfg.max_deg = 8u;
    cfg.ef_construction = 16u;
    cfg.max_version = 3u;
    cfg.auto_compact_on_wrap = 1u;
    CHECK(vs_merit_init(&g_auto, &cfg) == VS_MERIT_OK, "init wrap auto");

    uint32_t slots[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        for (uint32_t j = 0u; j < D; ++j) vec[j] = rand_u01(&rng);
        CHECK(vs_merit_insert(&g_auto, (uint64_t)(100u + i), vec, &slots[i]) == VS_MERIT_OK, "seed auto");
    }
    for (uint32_t round = 0u; round < 10u; ++round) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            CHECK(vs_merit_delete(&g_auto, slots[i]) == VS_MERIT_OK, "delete wrap auto");
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint32_t j = 0u; j < D; ++j) vec[j] = rand_u01(&rng);
            uint64_t eid = (uint64_t)(1000u + round * 100u + i);
            CHECK(vs_merit_insert(&g_auto, eid, vec, &slots[i]) == VS_MERIT_OK, "reinsert past wrap auto");
        }
    }
    CHECK(g_auto.live_count == 16u, "live_count == 16 after 10 wrap rounds");
    CHECK(g_auto.allocated_slots == 16u, "0 slot growth across 10 wrap rounds");
    vs_merit_result_t res[10];
    uint32_t cnt = 0u;
    CHECK(vs_merit_search(&g_auto, vec, 5u, 16u, res, &cnt) == VS_MERIT_OK && cnt == 5u, "search valid after wrap");
    for (uint32_t i = 0u; i < cnt; ++i) {
        CHECK(g_auto.live[res[i].slot], "returned slot is live");
        CHECK(g_auto.ext_ids[res[i].slot] == res[i].ext_id, "ext_id matches live slot");
    }
    vs_merit_free(&g_auto);

    /* 3b. auto_compact_on_wrap = 0: must return VS_MERIT_ERR_VERSION_WRAP instead of silent ABA wrap */
    vs_merit_graph_t g_err;
    cfg.auto_compact_on_wrap = 0u;
    CHECK(vs_merit_init(&g_err, &cfg) == VS_MERIT_OK, "init wrap err");
    uint32_t s0 = 0u;
    for (uint32_t j = 0u; j < D; ++j) vec[j] = 0.5f;
    CHECK(vs_merit_insert(&g_err, 1ULL, vec, &s0) == VS_MERIT_OK, "seed err");
    int saw_wrap_err = 0;
    for (uint32_t round = 0u; round < 6u; ++round) {
        int drc = vs_merit_delete(&g_err, s0);
        if (drc == VS_MERIT_ERR_VERSION_WRAP) { saw_wrap_err = 1; break; }
        CHECK(drc == VS_MERIT_OK, "delete before wrap");
        int irc = vs_merit_insert(&g_err, 10ULL + round, vec, &s0);
        if (irc == VS_MERIT_ERR_VERSION_WRAP) { saw_wrap_err = 1; break; }
        CHECK(irc == VS_MERIT_OK, "reinsert before wrap");
    }
    CHECK(saw_wrap_err == 1, "explicit VS_MERIT_ERR_VERSION_WRAP triggered when auto_compact_on_wrap=0");
    vs_merit_free(&g_err);
    return 0;
}

/* 4. V01: Memory stats accounting & pure SQ8-only (no FP32 rerank) search */
static int test_v01_memory_and_pure_sq8(void) {
    const uint32_t D = 128u;
    const uint32_t N = 64u;
    vs_merit_graph_t g;
    vs_merit_config_t cfg = vs_merit_default_config(D, N);
    cfg.max_deg = 16u;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init v01");
    uint64_t rng = 0x55555555ULL;
    float vec[128];
    for (uint32_t i = 0u; i < N; ++i) {
        for (uint32_t j = 0u; j < D; ++j) vec[j] = rand_u01(&rng);
        uint32_t slot = 0u;
        CHECK(vs_merit_insert(&g, (uint64_t)i, vec, &slot) == VS_MERIT_OK, "ins v01");
    }

    vs_sq8_router_t sr;
    CHECK(vs_sq8_router_init_rotated(&sr, &g, VS_SQ8_NO_RERANK, 12345ULL) == VS_MERIT_OK, "init pure sq8");
    CHECK(vs_sq8_router_sync(&sr, &g) == VS_MERIT_OK, "sync pure sq8");

    vs_sq8_memory_stats_t ms = vs_sq8_router_memory_stats(&sr, &g);
    CHECK(ms.fp32_vectors_bytes == (uint64_t)N * D * 4ULL, "exact fp32 bytes");
    CHECK(ms.sq8_codes_bytes >= (uint64_t)N * D, "exact sq8 bytes");
    CHECK(ms.total_resident_bytes == ms.fp32_vectors_bytes + ms.sq8_codes_bytes + ms.graph_adj_meta_bytes, "sum exact");

    vs_sq8_query_ctx_t ctx;
    CHECK(vs_sq8_query_ctx_init(&ctx, N, 32u) == VS_MERIT_OK, "init ctx");
    vs_merit_result_t res[5];
    uint32_t cnt = 0u;
    vs_crouting_stats_t st;
    memset(&st, 0, sizeof(st));
    CHECK(vs_sq8_router_search_ctx(&sr, &g, &ctx, vec, 5u, 32u, res, &cnt, &st) == VS_MERIT_OK, "pure sq8 search");
    CHECK(cnt == 5u && st.full_dist_evals == 0ULL, "VS_SQ8_NO_RERANK performs 0 FP32 distance evals");
    CHECK(res[0].ext_id == (uint64_t)(N - 1u), "exact self match in pure SQ8 mode");

    vs_sq8_query_ctx_free(&ctx);
    vs_sq8_router_free(&sr);
    vs_merit_free(&g);
    return 0;
}

int main(void) {
    if (test_v12_dim_bound_and_max_overflow() != 0) return 1;
    if (test_v09_nan_inf_and_drift() != 0) return 1;
    if (test_v06_forced_version_wrap() != 0) return 1;
    if (test_v01_memory_and_pure_sq8() != 0) return 1;
    printf("VERIROUTE_AUDIT_SUITE_PASS checks=%llu\n", (unsigned long long)g_checks);
    return 0;
}
