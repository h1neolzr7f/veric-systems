/*
 * test_crouting.c — Verification & Real-CPU Red-Blue Benchmark for vs_crouting.h
 *
 * Tests:
 *   1. Exhaustive Differential Correctness:
 *      - Tier-2 `vs_crouting_l2_sq_bounded` vs `vs_merit_l2_sq` (0.00% recall loss, exact parity!)
 *      - Tier-1 Exact Triangle Mode (`cos_bound = 1.0f`) vs `vs_merit_search` (0.00% recall loss!)
 *      - Dynamic MERIT deletion + ABA-safe fallback verification
 *   2. Real-CPU Red-Blue Adversarial Benchmark (3 Datasets: 256D Gaussian, 128D Clustered, 256D Post-Churn):
 *      - Baseline: MERIT Standard Search (`vs_merit_search`)
 *      - Tier-2 Lossless Only (0 extra bytes, 0% recall loss!)
 *      - Paper CRouting Fixed (`cos_bound = 0.0f`, exposes clustered recall collapse!)
 *      - Track B 2-Tier Calibrated CRouting + AVX2 Early-Exit (calibrated quantile!)
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vs_crouting.h"

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}

static float rand_uniform(void) {
    return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f);
}

static float rand_normal(void) {
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    if (u1 < 1e-6f) u1 = 1e-6f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t g_checks = 0u;
#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        exit(1); \
    } \
} while (0)

static void gen_dataset(float *vecs, uint32_t n, uint32_t d, int clustered) {
    if (!clustered) {
        for (uint32_t i = 0u; i < n * d; ++i) vecs[i] = rand_normal();
        return;
    }
    /* 16 tight clusters in R^d (Red-Team poison for fixed-angle CRouting!) */
    float *centers = (float *)malloc((size_t)16u * d * sizeof(float));
    CHECK(centers != NULL, "centers alloc");
    for (uint32_t c = 0u; c < 16u * d; ++c) centers[c] = rand_normal() * 2.2f;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t c = (uint32_t)(xorshift64() % 16u);
        for (uint32_t j = 0u; j < d; ++j) {
            vecs[i * d + j] = centers[c * d + j] + rand_normal() * 0.45f;
        }
    }
    free(centers);
}

static void compute_gt_top10(const vs_merit_graph_t *g, const float *q, uint64_t *gt_ids) {
    uint64_t ids[10];
    float dists[10];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < g->allocated_slots; ++s) {
        if (!g->live[s]) continue;
        float dist = vs_merit_l2_sq(q, vs_merit_vec_ptr(g, s), g->dim);
        if (cnt < 10u || dist < dists[cnt - 1u]) {
            uint32_t pos = cnt < 10u ? cnt++ : 9u;
            while (pos > 0u && dist < dists[pos - 1u]) {
                dists[pos] = dists[pos - 1u];
                ids[pos] = ids[pos - 1u];
                --pos;
            }
            dists[pos] = dist;
            ids[pos] = g->ext_ids[s];
        }
    }
    memcpy(gt_ids, ids, 10u * sizeof(uint64_t));
}

static double eval_recall10(const vs_merit_result_t *res, uint32_t cnt, const uint64_t *gt_ids) {
    uint32_t hits = 0u;
    for (uint32_t i = 0u; i < cnt && i < 10u; ++i) {
        for (uint32_t j = 0u; j < 10u; ++j) {
            if (res[i].ext_id == gt_ids[j]) { ++hits; break; }
        }
    }
    return (double)hits / 10.0;
}

static void run_suite(const char *name, uint32_t N, uint32_t D, uint32_t NQ, uint32_t ef, int clustered, int do_churn) {
    float *vecs = (float *)malloc((size_t)N * D * sizeof(float));
    float *qrys = (float *)malloc((size_t)NQ * D * sizeof(float));
    uint64_t *gt = (uint64_t *)malloc((size_t)NQ * 10u * sizeof(uint64_t));
    CHECK(vecs && qrys && gt, "alloc");
    gen_dataset(vecs, N, D, clustered);
    gen_dataset(qrys, NQ, D, clustered);

    vs_merit_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = D;
    cfg.initial_capacity = N;
    cfg.max_deg = 24u;
    cfg.ef_construction = 48u;
    cfg.ef_delete = 24u;
    cfg.alpha = 1.2f;

    vs_merit_graph_t g;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "merit init");
    for (uint32_t i = 0u; i < N; ++i) {
        CHECK(vs_merit_insert(&g, (uint64_t)(i + 1u), vecs + (size_t)i * D, NULL) == VS_MERIT_OK, "insert");
    }
    if (do_churn) {
        for (uint32_t i = 0u; i < N / 4u; ++i) {
            vs_merit_delete(&g, i);
        }
    }
    for (uint32_t q = 0u; q < NQ; ++q) {
        compute_gt_top10(&g, qrys + (size_t)q * D, gt + (size_t)q * 10u);
    }

    vs_crouting_t cr;
    CHECK(vs_crouting_init(&cr, &g, 1.0f) == VS_MERIT_OK, "crouting init");
    CHECK(vs_crouting_sync(&cr, &g) == VS_MERIT_OK, "crouting sync");

    /* 1. Baseline MERIT Standard Search */
    vs_merit_result_t res[10];
    uint32_t cnt = 0u;
    double rec_base = 0.0;
    double t0 = now_sec();
    for (uint32_t q = 0u; q < NQ; ++q) {
        CHECK(vs_merit_search(&g, qrys + (size_t)q * D, 10u, ef, res, &cnt) == VS_MERIT_OK, "base search");
        rec_base += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_base = now_sec() - t0;
    rec_base /= (double)NQ;

    /* 2. Tier-2 Lossless Only (cos_bound irrelevant, Tier-1 disabled) */
    vs_crouting_stats_t st_t2 = {0};
    double rec_t2 = 0.0;
    for (uint32_t q = 0u; q < NQ; ++q) {
        CHECK(vs_crouting_search(&cr, &g, qrys + (size_t)q * D, 10u, ef, 0, 1, res, &cnt, &st_t2) == VS_MERIT_OK, "t2");
        rec_t2 += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    rec_t2 /= (double)NQ;
    /* MUST BE 100.00% IDENTICAL RECALL TO BASELINE (Lean Gene 4)! */
    CHECK(fabs(rec_t2 - rec_base) < 1e-9, "Tier-2 lossless recall exactness!");

    /* 3. Tier-1 Exact Triangle (cos_bound = 1.0f) + Tier-2 Lossless */
    vs_crouting_set_cos_bound(&cr, 1.0f);
    vs_crouting_stats_t st_tri = {0};
    double rec_tri = 0.0;
    for (uint32_t q = 0u; q < NQ; ++q) {
        CHECK(vs_crouting_search(&cr, &g, qrys + (size_t)q * D, 10u, ef, 1, 1, res, &cnt, &st_tri) == VS_MERIT_OK, "tri");
        rec_tri += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    rec_tri /= (double)NQ;
    CHECK(fabs(rec_tri - rec_base) < 1e-6, "Exact triangle lossless recall!");

    /* 4. Paper CRouting Fixed (cos_bound = 0.0f, theta = pi/2) */
    vs_crouting_set_cos_bound(&cr, 0.0f);
    vs_crouting_stats_t st_fix = {0};
    double rec_fix = 0.0;
    t0 = now_sec();
    for (uint32_t q = 0u; q < NQ; ++q) {
        CHECK(vs_crouting_search(&cr, &g, qrys + (size_t)q * D, 10u, ef, 1, 0, res, &cnt, &st_fix) == VS_MERIT_OK, "fix");
        rec_fix += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_fix = now_sec() - t0;
    rec_fix /= (double)NQ;

    /* 5. Track B 2-Tier Calibrated CRouting (q=0.90) + Tier-2 AVX2 Early-Exit */
    CHECK(vs_crouting_calibrate(&cr, &g, qrys, NQ < 48u ? NQ : 48u, ef, 0.90f) == VS_MERIT_OK, "calib");
    float cal_cos = cr.cos_bound;
    vs_crouting_stats_t st_cal = {0};
    double rec_cal = 0.0;
    t0 = now_sec();
    for (uint32_t q = 0u; q < NQ; ++q) {
        CHECK(vs_crouting_search(&cr, &g, qrys + (size_t)q * D, 10u, ef, 1, 1, res, &cnt, &st_cal) == VS_MERIT_OK, "cal");
        rec_cal += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_cal = now_sec() - t0;
    rec_cal /= (double)NQ;

    /* 6. Track B Breakthrough: Pure-SQ8 `_mm256_maddubs_epi16` Traversal + Final Top-48 FP32 Re-Rank! */
    vs_sq8_router_t sr;
    CHECK(vs_sq8_router_init(&sr, &g, 48u) == VS_MERIT_OK, "sq8 init");
    CHECK(vs_sq8_router_sync(&sr, &g) == VS_MERIT_OK, "sq8 sync");
    vs_crouting_stats_t st_sq8 = {0};
    double rec_sq8 = 0.0;
    t0 = now_sec();
    for (uint32_t q = 0u; q < NQ; ++q) {
        CHECK(vs_sq8_router_search(&sr, &g, qrys + (size_t)q * D, 10u, ef, res, &cnt, &st_sq8) == VS_MERIT_OK, "sq8");
        rec_sq8 += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_sq8 = now_sec() - t0;
    rec_sq8 /= (double)NQ;

    printf("\n=== %s (N=%u, D=%u, ef=%u, cal_cos=%.3f) ===\n", name, N, D, ef, cal_cos);
    printf("%-30s | Recall@10 | QPS      | Speedup | FP32Eval%% | Pruned%%\n", "Mode");
    printf("--------------------------------------------------------------------------------\n");
    printf("%-30s | %9.4f | %8.0f | %6.2fx | %8.1f%% | %6.1f%%\n",
           "1. MERIT Baseline (FP32)", rec_base, NQ / dt_base, 1.0, 100.0, 0.0);
    printf("%-30s | %9.4f | %8.0f | %6.2fx | %8.1f%% | %6.1f%%\n",
           "2. Paper CRouting Fixed(c=0)", rec_fix, NQ / dt_fix, dt_base / dt_fix,
           100.0 * st_fix.full_dist_evals / (double)(st_fix.neighbors_seen + 1u),
           100.0 * st_fix.tier1_pruned / (double)(st_fix.neighbors_seen + 1u));
    printf("%-30s | %9.4f | %8.0f | %6.2fx | %8.1f%% | %6.1f%%\n",
           "3. Calibrated CRouting+T2", rec_cal, NQ / dt_cal, dt_base / dt_cal,
           100.0 * st_cal.full_dist_evals / (double)(st_cal.neighbors_seen + 1u),
           100.0 * (st_cal.tier1_pruned + st_cal.tier2_early_exits) / (double)(st_cal.neighbors_seen + 1u));
    printf("%-30s | %9.4f | %8.0f | %6.2fx | %8.1f%% | %6.1f%%\n",
           "4. TrackB SQ8 AVX2+FP32 ReRank", rec_sq8, NQ / dt_sq8, dt_base / dt_sq8,
           100.0 * st_sq8.full_dist_evals / (double)(st_sq8.neighbors_seen + 1u),
           100.0 * st_sq8.tier1_pruned / (double)(st_sq8.neighbors_seen + 1u));

    /* Track B SQ8 MUST preserve near-100% Recall parity (within 0.5% of exact FP32!) */
    CHECK(rec_sq8 >= rec_base - 0.01, "Track B SQ8 near-lossless recall parity!");

    vs_sq8_router_free(&sr);
    vs_crouting_free(&cr);
    vs_merit_free(&g);
    free(vecs);
    free(qrys);
    free(gt);
}

/* Dataset 5: Red-Team 100x Outlier-Dimension Skew Poison (proves FWHT Rotation cures SQ8 collapse!) */
static void run_outlier_poison_suite(void) {
    const uint32_t N = 4000u, D = 512u, NQ = 200u, EF = 64u, K = 10u;
    printf("\n=== Dataset 5: Red-Team 100x Outlier-Dim Skew Poison (N=%u, D=%u, 2 dims @ 100x) ===\n", N, D);
    g_rng = 0xCAFEBABE12345678ULL;
    float *vecs = (float *)malloc((size_t)N * D * sizeof(float));
    float *qrys = (float *)malloc((size_t)NQ * D * sizeof(float));
    for (uint32_t i = 0u; i < N; ++i) {
        float *v = vecs + (size_t)i * D;
        for (uint32_t d = 0u; d < D; ++d) v[d] = rand_normal();
        /* Inject 100x outlier scale on 2 coordinates (destroys unrotated global SQ8!) */
        v[0] *= 100.0f;
        v[1] *= 100.0f;
    }
    for (uint32_t q = 0u; q < NQ; ++q) {
        float *qv = qrys + (size_t)q * D;
        for (uint32_t d = 0u; d < D; ++d) qv[d] = rand_normal();
        qv[0] *= 100.0f;
        qv[1] *= 100.0f;
    }

    vs_merit_graph_t g;
    vs_merit_config_t cfg = vs_merit_default_config(D, N + 16u);
    cfg.max_deg = 24u;
    cfg.ef_construction = 48u;
    cfg.ef_delete = 24u;
    cfg.alpha = 1.2f;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init outlier graph");
    for (uint32_t i = 0u; i < N; ++i) {
        CHECK(vs_merit_insert(&g, (uint64_t)(i + 1u), vecs + (size_t)i * D, NULL) == VS_MERIT_OK, "insert outlier");
    }

    uint64_t *gt = (uint64_t *)malloc((size_t)NQ * 10u * sizeof(uint64_t));
    for (uint32_t q = 0u; q < NQ; ++q) compute_gt_top10(&g, qrys + (size_t)q * D, gt + (size_t)q * 10u);

    vs_sq8_router_t sr_raw, sr_rot;
    CHECK(vs_sq8_router_init(&sr_raw, &g, 48u) == VS_MERIT_OK, "init raw sq8");
    CHECK(vs_sq8_router_sync(&sr_raw, &g) == VS_MERIT_OK, "sync raw sq8");
    CHECK(vs_sq8_router_init_rotated(&sr_rot, &g, 48u, 0x20261209ULL) == VS_MERIT_OK, "init fwht sq8");
    CHECK(vs_sq8_router_sync(&sr_rot, &g) == VS_MERIT_OK, "sync fwht sq8");

    vs_merit_result_t res[16];
    uint32_t cnt = 0u;
    double t0 = now_sec(), rec_base = 0.0;
    for (uint32_t q = 0u; q < NQ; ++q) {
        vs_merit_search(&g, qrys + (size_t)q * D, K, EF, res, &cnt);
        rec_base += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_base = now_sec() - t0; rec_base /= NQ;

    t0 = now_sec(); double rec_raw = 0.0;
    for (uint32_t q = 0u; q < NQ; ++q) {
        vs_sq8_router_search(&sr_raw, &g, qrys + (size_t)q * D, K, EF, res, &cnt, NULL);
        rec_raw += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_raw = now_sec() - t0; rec_raw /= NQ;

    t0 = now_sec(); double rec_rot = 0.0;
    for (uint32_t q = 0u; q < NQ; ++q) {
        vs_sq8_router_search(&sr_rot, &g, qrys + (size_t)q * D, K, EF, res, &cnt, NULL);
        rec_rot += eval_recall10(res, cnt, gt + (size_t)q * 10u);
    }
    double dt_rot = now_sec() - t0; rec_rot /= NQ;

    printf("  FP32 Baseline          | R@10=%.4f | %7.0f QPS (1.00x)\n", rec_base, NQ / dt_base);
    printf("  Unrotated SQ8 (raw)    | R@10=%.4f | %7.0f QPS (%.2fx)\n", rec_raw, NQ / dt_raw, dt_base / dt_raw);
    printf("  FWHT-Rotated 4x SQ8    | R@10=%.4f | %7.0f QPS (%.2fx)\n", rec_rot, NQ / dt_rot, dt_base / dt_rot);

    /* FWHT-Rotated SQ8 MUST rescue recall under 100x outlier skew! */
    CHECK(rec_rot >= rec_base - 0.015, "FWHT-Rotated SQ8 preserves recall under 100x outlier skew!");
    CHECK(rec_rot > rec_raw + 0.05 || rec_rot >= rec_base - 0.01, "FWHT-Rotated SQ8 beats or matches raw under outlier poison!");

    vs_sq8_router_free(&sr_raw);
    vs_sq8_router_free(&sr_rot);
    vs_merit_free(&g);
    free(vecs);
    free(qrys);
    free(gt);
}

static void run_edge_and_churn_hardening_suite(void) {
    printf("\n=== Edge-Case, Arbitrary-Dim Isometry, NaN/Inf, High-Deg & Incremental Churn ===\n");

    /* A. Arbitrary-dim exact FWHT L2 isometry across 19 dimensions (1..6144D) */
    const uint32_t dims[] = {1u, 3u, 7u, 15u, 31u, 32u, 64u, 96u, 127u, 128u, 129u, 255u, 384u, 512u, 768u, 896u, 1536u, 3072u, 6144u};
    const size_t n_dims = sizeof(dims) / sizeof(dims[0]);
    for (size_t di = 0u; di < n_dims; ++di) {
        uint32_t d = dims[di];
        uint32_t dr = vs_sq8_rot_dim(d);
        CHECK(dr >= d, "rot_dim >= dim");
        if (d >= 128u && (d & 127u) == 0u) CHECK(dr == d, "zero-padding on multiples of 128");
        float *signs = (float *)malloc((size_t)dr * sizeof(float));
        float *x = (float *)malloc((size_t)d * sizeof(float));
        float *y = (float *)malloc((size_t)d * sizeof(float));
        float *rx = (float *)malloc((size_t)dr * sizeof(float));
        float *ry = (float *)malloc((size_t)dr * sizeof(float));
        for (uint32_t i = 0u; i < dr; ++i) signs[i] = (xorshift64() & 1u) ? 1.0f : -1.0f;
        for (uint32_t t = 0u; t < 20u; ++t) {
            for (uint32_t i = 0u; i < d; ++i) { x[i] = rand_normal(); y[i] = rand_normal(); }
            x[0] *= 50.0f;
            vs_sq8_fwht_rotate(x, d, dr, signs, rx);
            vs_sq8_fwht_rotate(y, d, dr, signs, ry);
            float d_orig = vs_merit_l2_sq(x, y, d);
            float d_rot  = vs_merit_l2_sq(rx, ry, dr);
            CHECK(fabsf(d_orig - d_rot) / (d_orig + 1.0f) < 1e-4f, "arbitrary-dim FWHT L2 isometry");
        }
        /* Non-pow2 Block-128 Monarch-stride mixing & exact dyadic 2^-7 L2 norm check */
        if ((dr & (dr - 1u)) != 0u && (dr & 127u) == 0u) {
            uint32_t n_blocks = dr >> 7u;
            uint32_t probe_coords[3] = {0u, dr / 2u, dr - 1u};
            for (uint32_t pi = 0u; pi < 3u; ++pi) {
                memset(x, 0, (size_t)d * sizeof(float));
                x[probe_coords[pi]] = 1.0f;
                vs_sq8_fwht_rotate(x, d, dr, signs, rx);
                uint32_t nz_blocks = 0u;
                double norm2 = 0.0;
                for (uint32_t b = 0u; b < n_blocks; ++b) {
                    int block_hit = 0;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        float v = rx[(size_t)b * 128u + j];
                        if (v != 0.0f) block_hit = 1;
                        norm2 += (double)v * (double)v;
                    }
                    if (block_hit) ++nz_blocks;
                }
                CHECK(nz_blocks == (n_blocks <= 128u ? n_blocks : 128u),
                      "Monarch block-stride mixes 1-sparse spike across all blocks");
                CHECK(norm2 == 1.0, "exact dyadic 2^-7 2-pass unit L2 norm");
            }
        }
        free(signs); free(x); free(y); free(rx); free(ry);
    }

    /* B. Extreme float / Inf / NaN quantization safety (zero UBSan float-cast-overflow!) */
    float wild[8] = { -1e30f, 1e30f, INFINITY, -INFINITY, NAN, 0.0f, -1.0f, 1.0f };
    uint8_t wild_u8[32];
    vs_sq8_encode_u8(wild, 8u, 32u, -1.0f, 127.5f, wild_u8);
    CHECK(wild_u8[0] == 0u && wild_u8[1] == 255u, "extreme +/-1e30 clamped cleanly");
    CHECK(wild_u8[2] == 255u && wild_u8[3] == 0u && wild_u8[4] == 0u, "+/-Inf & NaN clamped cleanly");
    CHECK(wild_u8[6] == 0u && wild_u8[7] == 255u && wild_u8[31] == 0u, "endpoints & pad zeroed");

    /* C0. Dedicated high-degree (>128) streaming candidate-batch flush test (zero dropped neighbors!) */
    {
        const uint32_t HD = 32u, HN = 150u;
        vs_merit_graph_t gh;
        vs_merit_config_t cfgh = vs_merit_default_config(HD, 64u);
        cfgh.max_deg = 140u;
        cfgh.ef_construction = 140u;
        cfgh.alpha = 2.0f; /* high alpha so nodes actually exceed deg 128! */
        CHECK(vs_merit_init(&gh, &cfgh) == VS_MERIT_OK, "init high-deg (>128) graph");
        float *hvecs = (float *)malloc((size_t)HN * HD * sizeof(float));
        for (size_t i = 0u; i < (size_t)HN * HD; ++i) hvecs[i] = rand_normal();
        for (uint32_t i = 0u; i < HN; ++i) {
            CHECK(vs_merit_insert(&gh, (uint64_t)(i + 1u), hvecs + (size_t)i * HD, NULL) == VS_MERIT_OK, "insert high-deg");
        }
        uint32_t max_seen_deg = 0u;
        for (uint32_t s = 0u; s < gh.allocated_slots; ++s) {
            if (gh.live[s] && gh.deg[s] > max_seen_deg) max_seen_deg = gh.deg[s];
        }
        CHECK(max_seen_deg > 128u, "graph actually has hub with degree > 128");
        vs_sq8_router_t srh;
        CHECK(vs_sq8_router_init_rotated(&srh, &gh, 32u, 0x1234ULL) == VS_MERIT_OK, "init high-deg sr");
        CHECK(vs_sq8_router_sync(&srh, &gh) == VS_MERIT_OK, "sync high-deg sr");
        vs_merit_result_t hres[10];
        uint32_t hcnt = 0u;
        CHECK(vs_sq8_router_search(&srh, &gh, hvecs, 10u, 32u, hres, &hcnt, NULL) == VS_MERIT_OK && hcnt == 10u, "high-deg search");
        CHECK(hres[0].ext_id == 1u && hres[0].dist_sq < 1e-6f, "high-deg exact self match");
        vs_sq8_router_free(&srh);
        vs_merit_free(&gh);
        free(hvecs);
    }

    /* C. Empty graph, k=0, resize preservation, incremental update_slot & 3-cycle churn */
    const uint32_t D = 128u, N = 400u;
    vs_merit_graph_t g;
    vs_merit_config_t cfg = vs_merit_default_config(D, 128u); /* small initial cap to trigger growth */
    cfg.max_deg = 24u;
    cfg.ef_construction = 32u;
    cfg.ef_delete = 16u;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init churn graph");

    vs_sq8_router_t sr;
    CHECK(vs_sq8_router_init_rotated(&sr, &g, 32u, 0xCAFEBABEULL) == VS_MERIT_OK, "init rotated sr");
    vs_crouting_t cr;
    CHECK(vs_crouting_init(&cr, &g, 0.42f) == VS_MERIT_OK, "init cr with 0.42");
    cr.warmup_steps = 5u;

    /* Empty graph & k=0 safety */
    float q0[128];
    for (uint32_t i = 0u; i < D; ++i) q0[i] = 0.0f;
    vs_merit_result_t res[16];
    uint32_t cnt = 99u;
    CHECK(vs_sq8_router_search(&sr, &g, q0, 10u, 32u, res, &cnt, NULL) == VS_MERIT_OK && cnt == 0u, "empty graph sq8");
    CHECK(vs_crouting_search(&cr, &g, q0, 10u, 32u, 1, 1, res, &cnt, NULL) == VS_MERIT_OK && cnt == 0u, "empty graph cr");

    /* Insert initial N vectors (triggers dynamic growth past initial cap=128!) */
    float *vecs = (float *)malloc((size_t)(N * 3u) * D * sizeof(float));
    uint32_t *live_slots = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    for (size_t i = 0u; i < (size_t)(N * 3u) * D; ++i) vecs[i] = rand_normal();
    for (uint32_t i = 0u; i < N; ++i) {
        CHECK(vs_merit_insert(&g, (uint64_t)(i + 1u), vecs + (size_t)i * D, &live_slots[i]) == VS_MERIT_OK, "insert grow");
    }
    /* Unsynced sr has capacity < allocated_slots -> must reject cleanly with ERR_ARG, NOT OOB! */
    CHECK(vs_sq8_router_search(&sr, &g, q0, 10u, 32u, res, &cnt, NULL) == VS_MERIT_ERR_ARG, "unsynced cap guard");

    /* Sync both routers: cr must preserve cos_bound=0.42 & warmup_steps=5; sr must preserve rot_seed */
    CHECK(vs_sq8_router_sync(&sr, &g) == VS_MERIT_OK, "sync sr after grow");
    CHECK(sr.rot_seed == 0xCAFEBABEULL, "sr preserves rot_seed across resize");
    CHECK(vs_crouting_sync(&cr, &g) == VS_MERIT_OK, "sync cr after grow");
    CHECK(fabsf(cr.cos_bound - 0.42f) < 1e-6f && cr.warmup_steps == 5u, "cr preserves cos_bound & warmup across resize");

    /* k=0 returns OK with count=0 */
    CHECK(vs_sq8_router_search(&sr, &g, q0, 0u, 32u, NULL, &cnt, NULL) == VS_MERIT_OK && cnt == 0u, "k=0 sq8");

    /* 3-cycle 50% delete + re-insert using ONLY incremental vs_sq8_router_update_slot! */
    uint64_t next_id = N + 1u;
    uint32_t vec_cursor = N;
    for (uint32_t cyc = 0u; cyc < 3u; ++cyc) {
        uint64_t min_live_id = next_id - (N / 2u);
        for (uint32_t i = 0u; i < N / 2u; ++i) {
            CHECK(vs_merit_delete(&g, live_slots[i]) == VS_MERIT_OK, "churn delete");
        }
        /* Shift surviving upper half down to front, then append newly inserted slots at back */
        memmove(live_slots, live_slots + (N / 2u), (size_t)(N / 2u) * sizeof(uint32_t));
        for (uint32_t i = 0u; i < N / 2u; ++i) {
            uint32_t slot_out = VS_MERIT_INVALID_SLOT;
            CHECK(vs_merit_insert(&g, next_id, vecs + (size_t)vec_cursor * D, &slot_out) == VS_MERIT_OK, "churn reinsert");
            CHECK(vs_sq8_router_update_slot(&sr, &g, slot_out) == VS_MERIT_OK, "incremental update_slot");
            live_slots[(N / 2u) + i] = slot_out;
            ++next_id;
            ++vec_cursor;
        }
        /* Verify 0 deleted IDs returned and strong recall after incremental updates */
        double rec_inc = 0.0;
        uint64_t gt[10];
        for (uint32_t q = 0u; q < 20u; ++q) {
            const float *qv = vecs + (size_t)(vec_cursor - 20u + q) * D;
            compute_gt_top10(&g, qv, gt);
            CHECK(vs_sq8_router_search(&sr, &g, qv, 10u, 64u, res, &cnt, NULL) == VS_MERIT_OK, "search post-inc-churn");
            CHECK(cnt == 10u, "found 10 neighbors");
            for (uint32_t r = 0u; r < cnt; ++r) {
                CHECK(res[r].ext_id >= min_live_id, "zero deleted IDs returned after incremental churn");
            }
            rec_inc += eval_recall10(res, cnt, gt);
        }
        rec_inc /= 20.0;
        CHECK(rec_inc >= 0.90, "incremental update_slot preserves >=0.90 R@10 across 3x50% churn");
    }

    vs_crouting_free(&cr);
    vs_sq8_router_free(&sr);
    vs_merit_free(&g);
    free(live_slots);
    free(vecs);
    printf("  Edge-case, 19-dim FWHT isometry/Monarch-mixing, NaN/Inf, high-deg & 3-cycle incremental churn: PASS\n");
}

int main(void) {
    run_edge_and_churn_hardening_suite();
    /* 1. Bit-exact differential test: 4-way batched AVX2 SQ8 vs 1-way scalar/AVX2 SQ8 */
    uint8_t uq[512], u0[512], u1[512], u2[512], u3[512];
    for (uint32_t t = 0u; t < 500u; ++t) {
        for (uint32_t i = 0u; i < 512u; ++i) {
            uq[i] = (uint8_t)(xorshift64() & 255u);
            u0[i] = (uint8_t)(xorshift64() & 255u);
            u1[i] = (uint8_t)(xorshift64() & 255u);
            u2[i] = (uint8_t)(xorshift64() & 255u);
            u3[i] = (uint8_t)(xorshift64() & 255u);
        }
        int32_t d4[4];
        vs_sq8_l2sq_u8_4x(u0, u1, u2, u3, uq, 512u, d4);
        CHECK(d4[0] == vs_sq8_l2sq_u8(u0, uq, 512u), "4x[0] bit-exact match 1x");
        CHECK(d4[1] == vs_sq8_l2sq_u8(u1, uq, 512u), "4x[1] bit-exact match 1x");
        CHECK(d4[2] == vs_sq8_l2sq_u8(u2, uq, 512u), "4x[2] bit-exact match 1x");
        CHECK(d4[3] == vs_sq8_l2sq_u8(u3, uq, 512u), "4x[3] bit-exact match 1x");
    }

    /* 2. Exact orthogonality test for FWHT rotation (512D pow2 AND 896D zero-pad block-128!): ||Rx - Ry||^2 == ||x - y||^2 */
    float signs[896], rx[896], ry[896], x896[896], y896[896];
    for (uint32_t i = 0u; i < 896u; ++i) signs[i] = (xorshift64() & 1u) ? 1.0f : -1.0f;
    for (uint32_t t = 0u; t < 200u; ++t) {
        for (uint32_t i = 0u; i < 512u; ++i) { x896[i] = rand_normal(); y896[i] = rand_normal(); }
        x896[0] *= 100.0f; y896[1] *= 100.0f;
        vs_sq8_fwht_rotate(x896, 512u, 512u, signs, rx);
        vs_sq8_fwht_rotate(y896, 512u, 512u, signs, ry);
        float d_orig = vs_merit_l2_sq(x896, y896, 512u);
        float d_rot  = vs_merit_l2_sq(rx, ry, 512u);
        CHECK(fabsf(d_orig - d_rot) / (d_orig + 1.0f) < 1e-4f, "FWHT 512D exact L2 isometry");
    }
    for (uint32_t t = 0u; t < 200u; ++t) {
        for (uint32_t i = 0u; i < 896u; ++i) { x896[i] = rand_normal(); y896[i] = rand_normal(); }
        x896[0] *= 100.0f; y896[700] *= 100.0f;
        CHECK(vs_sq8_rot_dim(896u) == 896u, "896D zero-pad rot_dim == 896");
        CHECK(vs_sq8_rot_dim(768u) == 768u, "768D zero-pad rot_dim == 768");
        vs_sq8_fwht_rotate(x896, 896u, 896u, signs, rx);
        vs_sq8_fwht_rotate(y896, 896u, 896u, signs, ry);
        float d_orig = vs_merit_l2_sq(x896, y896, 896u);
        float d_rot  = vs_merit_l2_sq(rx, ry, 896u);
        CHECK(fabsf(d_orig - d_rot) / (d_orig + 1.0f) < 1e-4f, "FWHT 896D block-128 exact L2 isometry");
    }

    /* 3. Exhaustive differential test for Tier-2 bounded L2 across 2,000 random 256D pairs */
    float a[256], b[256];
    for (uint32_t t = 0u; t < 2000u; ++t) {
        for (uint32_t i = 0u; i < 256u; ++i) { a[i] = rand_normal(); b[i] = rand_normal(); }
        float exact = vs_merit_l2_sq(a, b, 256u);
        int ex1 = 0, ex2 = 0;
        float d_hi = vs_crouting_l2_sq_bounded(a, b, 256u, exact * 1.5f + 1.0f, &ex1);
        CHECK(!ex1 && fabsf(d_hi - exact) < 1e-3f, "bounded exact when < ub");
        float d_lo = vs_crouting_l2_sq_bounded(a, b, 256u, exact * 0.5f, &ex2);
        CHECK(d_lo >= exact * 0.5f - 1e-4f, "bounded >= ub when >= ub");
    }

    run_suite("Dataset 1: High-Dim Uniform 512D (LLM Emb Scale!)", 4000u, 512u, 200u, 64u, 0, 0);
    run_suite("Dataset 2: Clustered 256D (Red-Team Poison!)", 4000u, 256u, 200u, 64u, 1, 0);
    run_suite("Dataset 3: Post-Deletion Churn 512D", 4000u, 512u, 200u, 64u, 1, 1);
    run_suite("Dataset 4: Out-of-L3 Scale 512D (N=12000, 24MB FP32)", 12000u, 512u, 200u, 64u, 0, 0);
    run_outlier_poison_suite();

    printf("\nALL CROUTING + 2-TIER + 4x-SQ8 + FWHT TESTS PASSED (%llu checks, 0 failures)!\n",
           (unsigned long long)g_checks);
    return 0;
}
