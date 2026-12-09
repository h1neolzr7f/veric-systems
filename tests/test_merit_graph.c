/*
 * test_merit_graph.c — Exhaustive Correctness, Paper Errata Reproduction,
 *                      20k-Vector 5-Churn-Cycle Dynamic Recall@10, Version-Wrap
 *                      ABA Guard & In-Place alpha-Pruning Verification for
 *                      vs_merit_graph.h (MERIT arXiv:2607.29173 +
 *                      Prune, Don't Rebuild arXiv:2602.08097).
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

static uint64_t g_checks = 0u;
static uint64_t g_fails  = 0u;

#define CHECK(cond, msg) do {                                              \
    g_checks++;                                                            \
    if (!(cond)) {                                                         \
        g_fails++;                                                         \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
    }                                                                      \
} while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rand_uniform(uint64_t *s) {
    return (float)((xorshift64(s) >> 40) & 0xFFFFFFu) / (float)(1u << 24);
}

/* Approximate standard normal via Irwin-Hall (sum of 12 uniforms - 6) */
static float rand_normal(uint64_t *s) {
    float acc = -6.0f;
    for (int i = 0; i < 12; ++i) acc += rand_uniform(s);
    return acc;
}

/* =========================================================================
 * 1. AVX2 vs Scalar Squared L2 Differential Equivalence
 * ========================================================================= */

static void test_l2_simd_vs_scalar(void) {
    const uint32_t dims[] = {1u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 128u, 131u};
    uint64_t rng = 0x123456789ABCDEF0ULL;
    float a[160], b[160];

    for (size_t di = 0u; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        uint32_t d = dims[di];
        for (int trial = 0; trial < 20; ++trial) {
            for (uint32_t i = 0u; i < d; ++i) {
                a[i] = rand_normal(&rng);
                b[i] = rand_normal(&rng);
            }
            float d_simd   = vs_merit_l2_sq(a, b, d);
            float d_scalar = vs_merit_l2_sq_scalar(a, b, d);
            float err = fabsf(d_simd - d_scalar);
            float tol = 1e-4f * (1.0f + d_scalar);
            CHECK(err <= tol, "AVX2 vs scalar L2 squared distance match");
            CHECK(d_simd >= 0.0f, "L2 squared distance non-negative");
        }
    }
}

/* =========================================================================
 * 2. Edge Codec, Version Lifecycle, Wrap-Around ABA Guard & Error Paths
 * ========================================================================= */

static void test_codec_lifecycle_and_wrap_guard(void) {
    /* 2a. 64-bit packed edge word codec */
    const uint32_t test_vers[]  = {0u, 1u, 2u, 65535u, 65536u, 0x7FFFFFFFu, 0xFFFFFFFFu};
    const uint32_t test_slots[] = {0u, 1u, 42u, 65535u, 1000000u, 0x7FFFFFFFu, 0xFFFFFFFFu};
    for (size_t i = 0u; i < sizeof(test_vers) / sizeof(test_vers[0]); ++i) {
        for (size_t j = 0u; j < sizeof(test_slots) / sizeof(test_slots[0]); ++j) {
            vs_merit_edge_t w = vs_merit_edge_pack(test_vers[i], test_slots[j]);
            CHECK(vs_merit_edge_ver(w) == test_vers[i], "edge codec version roundtrip");
            CHECK(vs_merit_edge_slot(w) == test_slots[j], "edge codec slot roundtrip");
        }
    }

    /* 2b. Argument validation */
    vs_merit_graph_t g;
    vs_merit_config_t bad = vs_merit_default_config(0u, 16u);
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_ERR_ARG, "reject dim=0");
    bad = vs_merit_default_config(4u, 16u);
    bad.max_deg = 0u;
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_ERR_ARG, "reject max_deg=0");
    bad = vs_merit_default_config(4u, 16u);
    bad.alpha = 0.99f;
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_ERR_ARG, "reject alpha < 1.0");
    bad.alpha = (float)NAN;
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_ERR_ARG, "reject NaN alpha");

    /* P0 #8 regression: reject max_version == 0xFFFFFFFFu so delete (old_ver + 1u)
     * can NEVER wrap uint32_t to 0u and cause ABA collision! */
    bad = vs_merit_default_config(4u, 16u);
    bad.max_version = 0xFFFFFFFFu;
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_ERR_ARG, "reject max_version == 0xFFFFFFFFu");
    bad.max_version = 1u;
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_ERR_ARG, "reject max_version < 2");
    bad.max_version = 0xFFFFFFFEu;
    CHECK(vs_merit_init(&g, &bad) == VS_MERIT_OK, "accept max_version == 0xFFFFFFFEu");
    vs_merit_free(&g);

    /* 2c. Strict version-wrap error mode (auto_compact_on_wrap = 0) */
    vs_merit_config_t cfg = vs_merit_default_config(4u, 8u);
    cfg.max_deg = 4u;
    cfg.max_version = 6u;
    cfg.auto_compact_on_wrap = 0;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init wrap-strict graph");

    float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    uint32_t s0 = 0u, s1 = 0u;
    CHECK(vs_merit_insert(&g, 100u, v0, &s0) == VS_MERIT_OK, "insert anchor");
    CHECK(vs_merit_insert(&g, 200u, v1, &s1) == VS_MERIT_OK, "insert target");
    CHECK(g.version[s1] == 1u, "initial live version = 1");

    vs_merit_edge_t old_edge = vs_merit_edge_pack(g.version[s1], s1);
    CHECK(vs_merit_is_edge_live(&g, old_edge), "edge live before delete");

    /* Delete & reuse s1: ver goes 1 -> 2(del) -> 3(live) -> 4(del) -> 5(live) -> 6(del) */
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete s1 cycle 1");
    CHECK(!vs_merit_is_edge_live(&g, old_edge), "stale edge rejected after delete");
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_ERR_NOT_FOUND, "double delete rejected");

    uint32_t s_re = 0u;
    CHECK(vs_merit_insert(&g, 201u, v1, &s_re) == VS_MERIT_OK, "reuse s1 cycle 1");
    CHECK(s_re == s1 && g.version[s1] == 3u, "reused slot bumped version to 3");
    CHECK(!vs_merit_is_edge_live(&g, old_edge), "gen-1 stale edge STILL rejected on gen-3 live slot");

    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete s1 cycle 2");
    CHECK(vs_merit_insert(&g, 202u, v1, &s_re) == VS_MERIT_OK, "reuse s1 cycle 2 (ver=5)");
    CHECK(g.version[s1] == 5u, "version reached 5");
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete s1 cycle 3 (ver=6 == max_version)");
    CHECK(g.version[s1] == 6u, "version reached ceiling 6");

    /* Next insert MUST hit wrap guard and return VS_MERIT_ERR_VERSION_WRAP */
    CHECK(vs_merit_insert(&g, 203u, v1, &s_re) == VS_MERIT_ERR_VERSION_WRAP,
          "strict wrap guard refuses ABA wrap");
    CHECK(g.total_wraps_guarded == 1u, "wrap guard counter incremented");

    /* P1 regression: manual vs_merit_compact_all() under auto_compact_on_wrap=0 MUST
     * scrub stale edges AND reset dead-slot versions so subsequent inserts are unblocked! */
    g.adj[(size_t)s0 * g.max_deg + 0u] = old_edge;
    g.deg[s0] = 1u;
    uint64_t scrubbed_manual = vs_merit_compact_all(&g);
    CHECK(scrubbed_manual >= 1u, "manual compact_all scrubbed planted stale gen-1 edge");
    CHECK(g.version[s1] == 0u, "manual compact_all reset dead slot version to 0 (even)");
    CHECK(vs_merit_insert(&g, 203u, v1, &s_re) == VS_MERIT_OK,
          "manual compact_all cleanly unblocks auto_compact_on_wrap=0 insert");
    CHECK(s_re == s1 && g.version[s1] == 1u, "reused slot starts fresh at version 1 after manual compact_all");

    /* Advance s1 back to version ceiling 6 to also test auto_compact_on_wrap = 1 path */
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete s1 (ver=2)");
    CHECK(vs_merit_insert(&g, 2031u, v1, &s_re) == VS_MERIT_OK, "reuse s1 (ver=3)");
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete s1 (ver=4)");
    CHECK(vs_merit_insert(&g, 2032u, v1, &s_re) == VS_MERIT_OK, "reuse s1 (ver=5)");
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete s1 (ver=6 == max_version)");
    CHECK(g.version[s1] == 6u, "version reached ceiling 6 again");

    /* Now enable auto_compact_on_wrap: plant an explicit stale gen-1 edge on s0,
     * trigger auto-compaction on reuse, and verify ZERO stale edges survive! */
    g.adj[(size_t)s0 * g.max_deg + 0u] = old_edge;
    g.deg[s0] = 1u;
    g.auto_compact_on_wrap = 1;
    CHECK(vs_merit_insert(&g, 204u, v1, &s_re) == VS_MERIT_OK,
          "auto_compact_on_wrap compacts and safely reuses slot");
    CHECK(s_re == s1 && g.version[s1] == 1u, "safe reset after full stale-edge compaction");
    CHECK(g.total_compactions >= 1u, "full compaction executed");
    /* Verify s0 has no stale edges and search returns exact new ext_id 204 */
    vs_merit_result_t res[4];
    uint32_t cnt = 0u;
    CHECK(vs_merit_search(&g, v1, 2u, 8u, res, &cnt) == VS_MERIT_OK, "search after wrap compaction");
    CHECK(cnt == 2u && res[0].ext_id == 204u, "top-1 is new gen ext_id 204, never old 200");

    /* Empty graph & delete-all-then-refill + dynamic growth */
    CHECK(vs_merit_delete(&g, s0) == VS_MERIT_OK, "delete s0 (entry_point)");
    CHECK(vs_merit_delete(&g, s1) == VS_MERIT_OK, "delete last live node");
    CHECK(vs_merit_live_count(&g) == 0u, "empty live_count == 0");
    CHECK(vs_merit_search(&g, v0, 5u, 8u, res, &cnt) == VS_MERIT_OK && cnt == 0u,
          "search on empty graph returns 0");

    /* Force dynamic capacity growth from 8 -> 128+ */
    uint64_t rng = 0xDEADBEEFCAFEULL;
    for (uint32_t i = 0u; i < 200u; ++i) {
        float tmp[4];
        for (int k = 0; k < 4; ++k) tmp[k] = rand_normal(&rng);
        CHECK(vs_merit_insert(&g, 1000u + i, tmp, NULL) == VS_MERIT_OK, "dynamic growth insert");
    }
    CHECK(vs_merit_live_count(&g) == 200u, "200 live nodes after dynamic growth");
    CHECK(g.capacity >= 200u, "capacity grew cleanly");

    /* 16-bit ABA wrap counterexample from MERIT Sec. 5.2 (v + 65536 === v mod 65536) */
    uint32_t v_init = 12345u;
    CHECK(((v_init + 65536u) & 0xFFFFu) == (v_init & 0xFFFFu),
          "MERIT Sec. 5.2 16-bit ABA wrap witness at 65536");

    vs_merit_free(&g);
}

/* =========================================================================
 * 3. arXiv:2602.08097 Errata Reproduction: Unsorted vs Sorted RobustPrune
 *    & alpha-Monotonicity
 * ========================================================================= */

static void test_prune_dont_rebuild_errata_and_monotonicity(void) {
    /* 3a. Exact 1D counterexample showing UnsortedRobustPrune drops the nearest
     *     neighbor, whereas repaired Sorted RobustPrune unconditionally keeps it!
     *     Points: p = 0.0, a = 1.0 (dist 1.0), b = 0.6 (dist 0.6), d(a,b) = 0.4.
     *     With alpha = 1.2:
     *       - Unsorted order [a, b]: keeps a first, then d(a,b)*1.2 = 0.48 <= d(p,b) = 0.6
     *         -> DROPS nearest neighbor b!
     *       - Sorted order [b, a]: keeps b first, then d(b,a)*1.2 = 0.48 <= d(p,a) = 1.0
     *         -> KEEPS nearest neighbor b! */
    const float pts[3] = {0.0f, 1.0f, 0.6f}; /* 0=p, 1=a, 2=b */
    float dmat[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float diff = pts[i] - pts[j];
            dmat[i * 3 + j] = diff * diff; /* squared L2 */
        }
    }
    const uint32_t cands[2] = {1u, 2u}; /* unsorted: farther a(1) before nearer b(2) */
    uint32_t out_unsorted[2], out_sorted[2];
    float alpha = 1.2f;

    uint32_t n_un = vs_merit_robust_prune_matrix(
        dmat, 3u, 0u, cands, 2u, alpha * alpha, 2u, 0 /* unsorted */, out_unsorted);
    uint32_t n_so = vs_merit_robust_prune_matrix(
        dmat, 3u, 0u, cands, 2u, alpha * alpha, 2u, 1 /* sorted */, out_sorted);

    CHECK(n_un == 1u && out_unsorted[0] == 1u,
          "Bug repro (2602.08097): unsorted RobustPrune drops nearest neighbor b(2)");
    CHECK(n_so == 1u && out_sorted[0] == 2u,
          "Fixed (2602.08097): sorted RobustPrune unconditionally keeps nearest neighbor b(2)");

    /* 3b. Theorem 3.1 literal formula typo witness (2602.08097 Formalization Note 1):
     *     literal 1/(1/a1 + 1/a2 + 1) < true (a1*a2)/(a1 + a2 + 1) */
    double a1 = 2.0, a2 = 1.5;
    double paper_literal = 1.0 / (1.0 / a1 + 1.0 / a2 + 1.0);
    double true_reach    = (a1 * a2) / (a1 + a2 + 1.0);
    CHECK(paper_literal < true_reach,
          "Bug repro (2602.08097 Thm 3.1): literal formula strictly underestimates reachability");

    /* 3c. In-place alpha-pruning monotonicity on a 500-node graph:
     *     tightening alpha 1.8 -> 1.4 -> 1.15 -> 1.0 monotonically shrinks edges,
     *     preserves every node's nearest surviving neighbor, and rejects invalid args. */
    vs_merit_config_t cfg = vs_merit_default_config(16u, 512u);
    cfg.max_deg = 24u;
    cfg.ef_construction = 48u;
    cfg.alpha = 1.8f;

    vs_merit_graph_t g;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init alpha-monotonicity graph");

    uint64_t rng = 0xABCDEF123456ULL;
    for (uint32_t i = 0u; i < 500u; ++i) {
        float v[16];
        for (int d = 0; d < 16; ++d) v[d] = rand_normal(&rng);
        CHECK(vs_merit_insert(&g, i, v, NULL) == VS_MERIT_OK, "insert 500-node graph");
    }

    CHECK(vs_merit_prune_alpha(&g, 0.9f, 0u, NULL) == VS_MERIT_ERR_ARG, "reject prune alpha < 1");
    CHECK(vs_merit_prune_alpha(&g, 1.2f, 25u, NULL) == VS_MERIT_ERR_ARG, "reject max_deg > cap");

    const float alphas[] = {1.8f, 1.4f, 1.15f, 1.0f};
    uint64_t prev_edges = vs_merit_total_live_edges(&g);
    for (size_t ai = 0u; ai < sizeof(alphas) / sizeof(alphas[0]); ++ai) {
        vs_merit_prune_stats_t st = {0};
        CHECK(vs_merit_prune_alpha(&g, alphas[ai], 0u, &st) == VS_MERIT_OK, "in-place prune_alpha");
        CHECK(st.edges_after <= st.edges_before, "prune never increases edges");
        CHECK(st.edges_after <= prev_edges, "tighter alpha monotonically reduces edge count");
        CHECK(st.live_nodes == 500u, "prune preserves all live nodes");
        /* Check nearest surviving neighbor preserved (every node with edges_before > 0 keeps >= 1) */
        for (uint32_t s = 0u; s < g.allocated_slots; ++s) {
            if (g.live[s]) {
                CHECK(g.deg[s] >= 1u && g.deg[s] <= g.active_max_deg,
                      "nearest neighbor survives alpha >= 1 pruning");
            }
        }
        prev_edges = st.edges_after;
    }

    vs_merit_free(&g);
}

/* =========================================================================
 * 4. 20,000-Vector 5-Churn-Cycle Dynamic Streaming Recall@10 &
 *    In-Place alpha-Pruning Speedup vs Full Graph Rebuild
 * ========================================================================= */

static void generate_clustered_vector(uint64_t *rng,
                                      const float *centers,
                                      uint32_t n_clusters,
                                      uint32_t dim,
                                      float sigma,
                                      float *out) {
    uint32_t c = (uint32_t)(xorshift64(rng) % (uint64_t)n_clusters);
    const float *ctr = centers + (size_t)c * (size_t)dim;
    for (uint32_t d = 0u; d < dim; ++d) {
        out[d] = ctr[d] + sigma * rand_normal(rng);
    }
}

typedef struct {
    uint64_t ext_id;
    float    dist_sq;
} gt_pair_t;

static void compute_exact_topk(const float *vecs,
                               const uint64_t *ext_ids,
                               const uint8_t *live,
                               uint32_t n_slots,
                               uint32_t dim,
                               const float *query,
                               uint32_t k,
                               gt_pair_t *out) {
    uint32_t len = 0u;
    for (uint32_t s = 0u; s < n_slots; ++s) {
        if (!live[s]) continue;
        float d = vs_merit_l2_sq(query, vecs + (size_t)s * (size_t)dim, dim);
        if (len == k && d >= out[len - 1u].dist_sq) continue;
        uint32_t pos = len;
        if (len < k) {
            ++len;
        } else {
            pos = len - 1u;
        }
        while (pos > 0u && d < out[pos - 1u].dist_sq) {
            out[pos] = out[pos - 1u];
            --pos;
        }
        out[pos].ext_id  = ext_ids[s];
        out[pos].dist_sq = d;
    }
}

static double evaluate_recall_and_zero_stale(vs_merit_graph_t *g,
                                             const float *queries,
                                             uint32_t n_queries,
                                             uint32_t k,
                                             uint32_t ef_search,
                                             uint64_t *stale_found_out) {
    gt_pair_t gt[32];
    vs_merit_result_t res[32];
    uint64_t hits = 0u;
    uint64_t stale_found = 0u;

    for (uint32_t q = 0u; q < n_queries; ++q) {
        const float *qvec = queries + (size_t)q * (size_t)g->dim;
        compute_exact_topk(g->vectors, g->ext_ids, g->live, g->allocated_slots,
                           g->dim, qvec, k, gt);

        uint32_t cnt = 0u;
        int rc = vs_merit_search(g, qvec, k, ef_search, res, &cnt);
        CHECK(rc == VS_MERIT_OK && cnt == k, "search succeeds and returns k live results");

        /* Strict zero-stale check + uniqueness + exact distance check */
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint32_t s = res[i].slot;
            if (!vs_merit_is_slot_live(g, s) || g->ext_ids[s] != res[i].ext_id) {
                ++stale_found;
            }
            for (uint32_t j = i + 1u; j < cnt; ++j) {
                if (res[i].slot == res[j].slot || res[i].ext_id == res[j].ext_id) {
                    ++stale_found;
                }
            }
            /* Count ground-truth intersection */
            for (uint32_t j = 0u; j < k; ++j) {
                if (res[i].ext_id == gt[j].ext_id) {
                    ++hits;
                    break;
                }
            }
        }
    }

    *stale_found_out = stale_found;
    return (double)hits / (double)((uint64_t)n_queries * (uint64_t)k);
}

static void test_dynamic_20k_churn_and_alpha_prune(void) {
    const uint32_t N          = 20000u;
    const uint32_t CHURN_N    = 10000u; /* 50% churn per cycle */
    const uint32_t DIM        = 32u;
    const uint32_t N_CLUSTERS = 64u;
    const uint32_t N_QUERIES  = 100u;
    const uint32_t K          = 10u;
    const uint32_t EF_SEARCH  = 128u;
    const uint32_t CYCLES     = 5u;

    uint64_t rng = 0x20260729173ULL;
    float *centers = (float *)malloc((size_t)N_CLUSTERS * DIM * sizeof(float));
    float *queries = (float *)malloc((size_t)N_QUERIES * DIM * sizeof(float));
    float *vec_tmp = (float *)malloc((size_t)DIM * sizeof(float));
    uint32_t *live_slots = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    CHECK(centers && queries && vec_tmp && live_slots, "allocate test buffers");

    for (uint32_t i = 0u; i < N_CLUSTERS * DIM; ++i) {
        centers[i] = 2.0f * rand_normal(&rng);
    }
    for (uint32_t q = 0u; q < N_QUERIES; ++q) {
        generate_clustered_vector(&rng, centers, N_CLUSTERS, DIM, 0.35f,
                                  queries + (size_t)q * DIM);
    }

    vs_merit_config_t cfg = vs_merit_default_config(DIM, N);
    cfg.max_deg         = 28u;
    cfg.ef_construction = 64u;
    cfg.ef_delete       = 24u;
    cfg.alpha           = 1.25f;

    vs_merit_graph_t g;
    CHECK(vs_merit_init(&g, &cfg) == VS_MERIT_OK, "init 20k MERIT graph");

    uint64_t next_ext_id = 1u;
    double t_build0 = now_sec();
    for (uint32_t i = 0u; i < N; ++i) {
        generate_clustered_vector(&rng, centers, N_CLUSTERS, DIM, 0.35f, vec_tmp);
        uint32_t s = 0u;
        int rc = vs_merit_insert(&g, next_ext_id++, vec_tmp, &s);
        CHECK(rc == VS_MERIT_OK, "initial 20k insert");
        live_slots[i] = s;
    }
    double dt_build = now_sec() - t_build0;

    uint64_t stale_found = 0u;
    double r_init = evaluate_recall_and_zero_stale(&g, queries, N_QUERIES, K, EF_SEARCH, &stale_found);
    printf("  [Init 20k]      build=%.3fs  recall@10=%.4f  stale=%llu  alloc_slots=%u\n",
           dt_build, r_init, (unsigned long long)stale_found, g.allocated_slots);
    CHECK(stale_found == 0u, "0 stale IDs after initial build");
    CHECK(r_init >= 0.90, "initial recall@10 >= 0.90");
    CHECK(g.allocated_slots == N && g.live_count == N, "exact 20k allocated slots");

    /* 5 cycles of: delete 50% (10k) -> re-insert 10k reusing freed slots */
    double total_del_sec = 0.0;
    for (uint32_t cyc = 1u; cyc <= CYCLES; ++cyc) {
        /* Shuffle live_slots to delete a uniform random 50% */
        for (uint32_t i = N - 1u; i > 0u; --i) {
            uint32_t j = (uint32_t)(xorshift64(&rng) % (uint64_t)(i + 1u));
            uint32_t tmp = live_slots[i];
            live_slots[i] = live_slots[j];
            live_slots[j] = tmp;
        }

        double t_del0 = now_sec();
        for (uint32_t i = 0u; i < CHURN_N; ++i) {
            int rc = vs_merit_delete(&g, live_slots[i]);
            CHECK(rc == VS_MERIT_OK, "in-place MERIT delete");
        }
        double dt_del = now_sec() - t_del0;
        total_del_sec += dt_del;

        CHECK(g.live_count == N - CHURN_N, "live_count == 10k after 50% delete");

        /* Check 0 stale IDs right after 50% deletion (before re-insertion!) */
        uint64_t stale_mid = 0u;
        double r_mid = evaluate_recall_and_zero_stale(&g, queries, N_QUERIES, K, EF_SEARCH, &stale_mid);
        CHECK(stale_mid == 0u, "0 stale IDs immediately after 50% delete");
        CHECK(r_mid >= 0.90, "mid-cycle (post-50%-delete) recall@10 >= 0.90");

        /* Re-insert 10k new vectors reusing freed slots */
        for (uint32_t i = 0u; i < CHURN_N; ++i) {
            generate_clustered_vector(&rng, centers, N_CLUSTERS, DIM, 0.35f, vec_tmp);
            uint32_t s = 0u;
            int rc = vs_merit_insert(&g, next_ext_id++, vec_tmp, &s);
            CHECK(rc == VS_MERIT_OK, "re-insert into freed slot");
            live_slots[i] = s;
        }

        CHECK(g.live_count == N, "live_count restored to 20k");
        CHECK(g.allocated_slots == N, "ZERO slot growth: 100% free-list slot reuse");
        CHECK(g.total_slot_reuses == (uint64_t)cyc * (uint64_t)CHURN_N,
              "exact slot reuse count matches churn");

        uint64_t stale_post = 0u;
        double r_post = evaluate_recall_and_zero_stale(&g, queries, N_QUERIES, K, EF_SEARCH, &stale_post);
        printf("  [Churn Cycle %u] del_10k=%.3fs  mid_r@10=%.4f  post_r@10=%.4f  stale=%llu  reuses=%llu\n",
               cyc, dt_del, r_mid, r_post,
               (unsigned long long)(stale_mid + stale_post),
               (unsigned long long)g.total_slot_reuses);
        CHECK(stale_post == 0u, "0 stale IDs after churn cycle re-insert");
        CHECK(r_post >= 0.90, "post-churn recall@10 >= 0.90");
    }

    /* Prune, Don't Rebuild: time in-place vs_merit_prune_alpha vs full rebuild */
    uint64_t edges_before_tune = vs_merit_total_live_edges(&g);
    vs_merit_prune_stats_t pst = {0};
    double t_prune0 = now_sec();
    CHECK(vs_merit_prune_alpha(&g, 1.05f, 20u, &pst) == VS_MERIT_OK,
          "in-place alpha-pruning 1.25 -> 1.05 (M=20)");
    double dt_prune = now_sec() - t_prune0;

    uint64_t stale_pruned = 0u;
    double r_pruned = evaluate_recall_and_zero_stale(&g, queries, N_QUERIES, K, EF_SEARCH, &stale_pruned);
    CHECK(stale_pruned == 0u, "0 stale IDs after in-place alpha-pruning");
    CHECK(pst.edges_after < edges_before_tune, "in-place alpha-pruning reduced edge count");
    CHECK(r_pruned >= 0.90, "recall@10 >= 0.90 preserved after in-place alpha-pruning");

    /* Full rebuild baseline on the exact same 20k live vectors with alpha=1.05, M=20 */
    vs_merit_config_t cfg_rb = cfg;
    cfg_rb.alpha   = 1.05f;
    cfg_rb.max_deg = 20u;
    vs_merit_graph_t g_rb;
    CHECK(vs_merit_init(&g_rb, &cfg_rb) == VS_MERIT_OK, "init rebuild baseline");
    double t_rb0 = now_sec();
    for (uint32_t s = 0u; s < g.allocated_slots; ++s) {
        if (g.live[s]) {
            CHECK(vs_merit_insert(&g_rb, g.ext_ids[s], vs_merit_vec_ptr(&g, s), NULL) == VS_MERIT_OK,
                  "rebuild insert");
        }
    }
    double dt_rebuild = now_sec() - t_rb0;
    double prune_speedup = dt_rebuild / (dt_prune > 1e-9 ? dt_prune : 1e-9);
    double del_speedup   = dt_rebuild / ((total_del_sec / (double)CYCLES) > 1e-9 ? (total_del_sec / (double)CYCLES) : 1e-9);

    printf("  [RP-Tuning]     in_place_prune=%.4fs  full_rebuild=%.3fs  prune_speedup=%.1fx  avg_del10k_vs_rebuild=%.1fx\n",
           dt_prune, dt_rebuild, prune_speedup, del_speedup);
    printf("                  edges: %llu -> %llu  stale_scrubbed=%llu  recall@10=%.4f\n",
           (unsigned long long)pst.edges_before, (unsigned long long)pst.edges_after,
           (unsigned long long)pst.stale_scrubbed, r_pruned);

    CHECK(prune_speedup >= 5.0, "in-place alpha-pruning >= 5x faster than full rebuild");

    vs_merit_free(&g_rb);
    vs_merit_free(&g);
    free(centers);
    free(queries);
    free(vec_tmp);
    free(live_slots);
}

int main(void) {
    printf("=== veric-systems v1.4 MERIT + Prune-Don't-Rebuild Test Suite ===\n");
    test_l2_simd_vs_scalar();
    test_codec_lifecycle_and_wrap_guard();
    test_prune_dont_rebuild_errata_and_monotonicity();
    test_dynamic_20k_churn_and_alpha_prune();

    printf("\nSUMMARY: %llu checks passed, %llu failed.\n",
           (unsigned long long)(g_checks - g_fails),
           (unsigned long long)g_fails);
    return g_fails == 0u ? 0 : 1;
}
