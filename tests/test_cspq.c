/*
 * test_cspq.c — Comprehensive Verification Suite for vs_cspq.h (CS-PQ, arXiv:2605.25521)
 *               & E-Graph 5-Op SWAR Zero-Lane Optimization (vs_cuckoo_swar.h).
 *
 * Tests:
 *   1. Argument validation & lifecycle safety (null, zero, out-of-range, double-free).
 *   2. Bit-exact equivalence between AVX2 FMA and portable C99 scalar paths across
 *      non-multiple-of-8 D, uneven D/M splits, odd K & K_blocks, large d_m > 32,
 *      minimal D=M=K=1, row-major init, and deterministic lowest-index tie-breaking.
 *   3. Exact LUT construction vs FP64 direct ||q_m - c_{m,k}||^2 oracle & non-negativity
 *      clamping on exact-match cancellation cases (q == c_{m,k}).
 *   4. ADC scanning equivalence (AVX2 vs scalar vs naive), exact partial-sum lower-bound
 *      early termination (zero false negatives across 0 / 1% / 10% / 50% / INF thresholds),
 *      and exact vs_cspq_adc_topk matching brute-force full sorted ADC scan.
 *   5. Full 100,000 x 128-D (M=16, K=256) large-scale encoding (1.6M PQ codes),
 *      LUT construction, ADC full/pruned scan, and Top-10 verification.
 *   6. Exhaustive 5-op E-graph SWAR zero-lane equivalence over all 65,536 8-bit byte
 *      pairs, all 65,536 16-bit lane patterns + cross-lane borrow boundaries, and 100k fuzz.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "veric_systems.h"

static uint64_t g_rng = 0xA1B2C3D4E5F60718ULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static float rng_float(void) {
    /* Uniform in [-1.0, 1.0] */
    int32_t v = (int32_t)((rng_next() >> 40) & 0xFFFFFFULL) - (1 << 23);
    return (float)v / (float)(1 << 23);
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
 * Naive Direct FP64 Reference Oracles (No Distance Rewriting, No SIMD)
 * ========================================================================= */

static void ref_encode_direct_f64(
    const vs_cspq_codebook_t *cb,
    const float *centroids_submajor,
    const float *vectors,
    size_t N,
    uint8_t *out_codes
) {
    for (size_t i = 0u; i < N; ++i) {
        const float *x = vectors + i * cb->D;
        for (size_t m = 0u; m < cb->M; ++m) {
            size_t off = cb->sub_offsets[m];
            size_t dm  = cb->sub_dims[m];
            const float *xm = x + off;
            const float *cm = centroids_submajor + off * cb->K;
            double best_d = INFINITY;
            uint8_t best_k = 0u;
            for (size_t k = 0u; k < cb->K; ++k) {
                const float *ck = cm + k * dm;
                double d2 = 0.0;
                for (size_t d = 0u; d < dm; ++d) {
                    double diff = (double)xm[d] - (double)ck[d];
                    d2 += diff * diff;
                }
                if (d2 < best_d) {
                    best_d = d2;
                    best_k = (uint8_t)k;
                }
            }
            out_codes[i * cb->M + m] = best_k;
        }
    }
}

static void ref_build_lut_direct_f64(
    const vs_cspq_codebook_t *cb,
    const float *centroids_submajor,
    const float *query,
    double *out_lut
) {
    for (size_t m = 0u; m < cb->M; ++m) {
        size_t off = cb->sub_offsets[m];
        size_t dm  = cb->sub_dims[m];
        const float *qm = query + off;
        const float *cm = centroids_submajor + off * cb->K;
        for (size_t k = 0u; k < cb->K; ++k) {
            const float *ck = cm + k * dm;
            double d2 = 0.0;
            for (size_t d = 0u; d < dm; ++d) {
                double diff = (double)qm[d] - (double)ck[d];
                d2 += diff * diff;
            }
            out_lut[m * cb->K + k] = d2;
        }
    }
}

typedef struct {
    size_t idx;
    float  dist;
} pair_t;

static int cmp_pair_asc(const void *a, const void *b) {
    const pair_t *pa = (const pair_t *)a;
    const pair_t *pb = (const pair_t *)b;
    if (pa->dist < pb->dist) return -1;
    if (pa->dist > pb->dist) return 1;
    if (pa->idx < pb->idx) return -1;
    if (pa->idx > pb->idx) return 1;
    return 0;
}

/* =========================================================================
 * Test 1: Argument Validation & Lifecycle Safety
 * ========================================================================= */

static void test_arg_validation(void) {
    vs_cspq_codebook_t cb;
    float dummy[8] = {0.0f};
    uint8_t code[8] = {0u};
    float lut[8] = {0.0f};
    float dist[8] = {0.0f};

    CHECK(vs_cspq_init(NULL, 8u, 2u, 4u, dummy) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init(&cb, 0u, 2u, 4u, dummy) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init(&cb, 8u, 0u, 4u, dummy) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init(&cb, 8u, 9u, 4u, dummy) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init(&cb, 8u, 2u, 0u, dummy) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init(&cb, 8u, 2u, 257u, dummy) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init(&cb, 8u, 2u, 4u, NULL) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_init_rowmajor(&cb, 8u, 2u, 0u, dummy) == VS_CSPQ_ERR_ARG);

    CHECK(vs_cspq_init(&cb, 4u, 2u, 2u, dummy) == VS_CSPQ_OK);
    CHECK(vs_cspq_encode_batch(&cb, NULL, 0u, NULL) == VS_CSPQ_OK);
    CHECK(vs_cspq_encode_batch(&cb, NULL, 1u, code) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_encode_batch(&cb, dummy, 1u, NULL) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_build_lut(&cb, NULL, lut) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_build_lut(&cb, dummy, NULL) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_adc_scan_batch(NULL, 0u, 2u, 2u, lut, VS_CSPQ_NO_EARLY_EXIT, NULL) == VS_CSPQ_OK);
    CHECK(vs_cspq_adc_scan_batch(code, 1u, 0u, 2u, lut, VS_CSPQ_NO_EARLY_EXIT, dist) == VS_CSPQ_ERR_ARG);
    CHECK(vs_cspq_adc_scan_batch(code, 1u, 2u, 257u, lut, VS_CSPQ_NO_EARLY_EXIT, dist) == VS_CSPQ_ERR_ARG);
    vs_cspq_free(&cb);
    vs_cspq_free(&cb); /* Idempotent double-free check */
    vs_cspq_free(NULL);
}

/* =========================================================================
 * Test 2 & 3 & 4: Differential Suite Across Tricky (D, M, K, N) Configs
 * ========================================================================= */

static void test_config_differential(size_t D, size_t M, size_t K, size_t N, int use_rowmajor) {
    float *C = (float *)malloc(K * D * sizeof(float));
    float *X = (float *)malloc(N * D * sizeof(float));
    float *Q = (float *)malloc(D * sizeof(float));
    CHECK(C && X && Q);

    for (size_t i = 0u; i < K * D; ++i) C[i] = rng_float();
    for (size_t i = 0u; i < N * D; ++i) X[i] = rng_float();
    for (size_t i = 0u; i < D; ++i)     Q[i] = rng_float();

    vs_cspq_codebook_t cb;
    float *C_sub = NULL;
    if (use_rowmajor) {
        CHECK(vs_cspq_init_rowmajor(&cb, D, M, K, C) == VS_CSPQ_OK);
        /* Build subspace-major copy for reference oracle */
        C_sub = (float *)malloc(K * D * sizeof(float));
        CHECK(C_sub != NULL);
        for (size_t m = 0u; m < M; ++m) {
            size_t off = cb.sub_offsets[m];
            size_t dm  = cb.sub_dims[m];
            for (size_t k = 0u; k < K; ++k) {
                memcpy(C_sub + off * K + k * dm, C + k * D + off, dm * sizeof(float));
            }
        }
    } else {
        CHECK(vs_cspq_init(&cb, D, M, K, C) == VS_CSPQ_OK);
        C_sub = C;
    }

    uint8_t *codes_simd   = (uint8_t *)malloc(N * M);
    uint8_t *codes_scalar = (uint8_t *)malloc(N * M);
    uint8_t *codes_ref    = (uint8_t *)malloc(N * M);
    CHECK(codes_simd && codes_scalar && codes_ref);

    CHECK(vs_cspq_encode_batch(&cb, X, N, codes_simd) == VS_CSPQ_OK);
    CHECK(vs_cspq_encode_batch_scalar(&cb, X, N, codes_scalar) == VS_CSPQ_OK);
    ref_encode_direct_f64(&cb, C_sub, X, N, codes_ref);

    /* Bit-exact equivalence between AVX2 and scalar C99 */
    for (size_t i = 0u; i < N * M; ++i) {
        CHECK(codes_simd[i] == codes_scalar[i]);
        CHECK(codes_simd[i] < K);
    }

    /* Agreement with direct FP64 ||x - c||^2 (allow tie only within FP32 ULP) */
    for (size_t i = 0u; i < N; ++i) {
        for (size_t m = 0u; m < M; ++m) {
            uint8_t ks = codes_simd[i * M + m];
            uint8_t kr = codes_ref[i * M + m];
            if (ks != kr) {
                /* Verify near-tie within 1e-5 */
                size_t off = cb.sub_offsets[m];
                size_t dm  = cb.sub_dims[m];
                const float *xm = X + i * D + off;
                const float *cs = C_sub + off * K + (size_t)ks * dm;
                const float *cr = C_sub + off * K + (size_t)kr * dm;
                double ds = 0.0, dr = 0.0;
                for (size_t d = 0u; d < dm; ++d) {
                    double a = (double)xm[d] - (double)cs[d];
                    double b = (double)xm[d] - (double)cr[d];
                    ds += a * a;
                    dr += b * b;
                }
                CHECK(fabs(ds - dr) <= 1e-5 * (1.0 + dr));
            } else {
                g_checks++;
            }
        }
    }

    /* LUT construction: AVX2 vs scalar (bit-exact!) vs direct FP64 */
    float *lut_simd   = (float *)malloc(M * K * sizeof(float));
    float *lut_scalar = (float *)malloc(M * K * sizeof(float));
    double *lut_ref   = (double *)malloc(M * K * sizeof(double));
    CHECK(lut_simd && lut_scalar && lut_ref);

    CHECK(vs_cspq_build_lut(&cb, Q, lut_simd) == VS_CSPQ_OK);
    CHECK(vs_cspq_build_lut_scalar(&cb, Q, lut_scalar) == VS_CSPQ_OK);
    ref_build_lut_direct_f64(&cb, C_sub, Q, lut_ref);

    for (size_t i = 0u; i < M * K; ++i) {
        CHECK(lut_simd[i] >= 0.0f);
        CHECK(lut_scalar[i] >= 0.0f);
        CHECK(lut_simd[i] == lut_scalar[i]);
        CHECK(fabs((double)lut_simd[i] - lut_ref[i]) <= 1e-4 * (1.0 + lut_ref[i]));
    }

    /* Exact-match cancellation clamping check: query == centroid 0 of every subspace */
    {
        float *Q_exact = (float *)malloc(D * sizeof(float));
        float *lut_ex  = (float *)malloc(M * K * sizeof(float));
        CHECK(Q_exact && lut_ex);
        for (size_t m = 0u; m < M; ++m) {
            size_t off = cb.sub_offsets[m];
            size_t dm  = cb.sub_dims[m];
            memcpy(Q_exact + off, C_sub + off * K, dm * sizeof(float));
        }
        CHECK(vs_cspq_build_lut(&cb, Q_exact, lut_ex) == VS_CSPQ_OK);
        for (size_t m = 0u; m < M; ++m) {
            CHECK(lut_ex[m * K + 0u] >= 0.0f);
            CHECK(lut_ex[m * K + 0u] <= 1e-4f);
        }
        free(Q_exact);
        free(lut_ex);
    }

    /* ADC scanning: full scan + early termination + top-k */
    float *d_full_simd   = (float *)malloc(N * sizeof(float));
    float *d_full_scalar = (float *)malloc(N * sizeof(float));
    float *d_early_simd  = (float *)malloc(N * sizeof(float));
    float *d_early_scal  = (float *)malloc(N * sizeof(float));
    CHECK(d_full_simd && d_full_scalar && d_early_simd && d_early_scal);

    CHECK(vs_cspq_adc_scan_batch(codes_simd, N, M, K, lut_simd, VS_CSPQ_NO_EARLY_EXIT, d_full_simd) == VS_CSPQ_OK);
    CHECK(vs_cspq_adc_scan_batch_scalar(codes_simd, N, M, K, lut_simd, -1.0f, d_full_scalar) == VS_CSPQ_OK);

    pair_t *sorted = (pair_t *)malloc(N * sizeof(pair_t));
    CHECK(sorted != NULL);
    for (size_t i = 0u; i < N; ++i) {
        CHECK(fabsf(d_full_simd[i] - d_full_scalar[i]) <= 1e-5f * (1.0f + d_full_scalar[i]));
        CHECK(d_full_simd[i] >= 0.0f);
        sorted[i].idx  = i;
        sorted[i].dist = d_full_simd[i];
    }
    qsort(sorted, N, sizeof(pair_t), cmp_pair_asc);

    /* Test early termination at 0.0f, 1st pct, 10th pct, 50th pct thresholds */
    float thresholds[4];
    thresholds[0] = 0.0f;
    thresholds[1] = sorted[N / 100u].dist;
    thresholds[2] = sorted[N / 10u].dist;
    thresholds[3] = sorted[N / 2u].dist;

    for (int t = 0; t < 4; ++t) {
        float thr = thresholds[t];
        CHECK(vs_cspq_adc_scan_batch(codes_simd, N, M, K, lut_simd, thr, d_early_simd) == VS_CSPQ_OK);
        CHECK(vs_cspq_adc_scan_batch_scalar(codes_simd, N, M, K, lut_simd, thr, d_early_scal) == VS_CSPQ_OK);
        for (size_t i = 0u; i < N; ++i) {
            if (d_full_simd[i] <= thr) {
                /* ZERO false negatives: every true <= threshold vector has exact distance */
                CHECK(fabsf(d_early_simd[i] - d_full_simd[i]) <= 1e-5f * (1.0f + d_full_simd[i]));
                CHECK(fabsf(d_early_scal[i] - d_full_simd[i]) <= 1e-5f * (1.0f + d_full_simd[i]));
            } else {
                /* Certified lower bound strictly above threshold and <= true distance */
                CHECK(d_early_simd[i] > thr);
                CHECK(d_early_simd[i] <= d_full_simd[i] + 1e-4f * (1.0f + d_full_simd[i]));
                CHECK(d_early_scal[i] > thr);
                CHECK(d_early_scal[i] <= d_full_simd[i] + 1e-4f * (1.0f + d_full_simd[i]));
            }
        }
    }

    /* Exact Top-k verification (k = 1, 10, N+5) */
    size_t ks_test[3] = {1u, 10u, N + 5u};
    for (int kt = 0; kt < 3; ++kt) {
        size_t req_k = ks_test[kt];
        size_t exp_k = (req_k < N) ? req_k : N;
        size_t *top_idx  = (size_t *)malloc(exp_k * sizeof(size_t));
        float  *top_dist = (float *)malloc(exp_k * sizeof(float));
        size_t out_cnt = 0u;
        CHECK(top_idx && top_dist);
        CHECK(vs_cspq_adc_topk(codes_simd, N, M, K, lut_simd, req_k, top_idx, top_dist, &out_cnt) == VS_CSPQ_OK);
        CHECK(out_cnt == exp_k);
        for (size_t r = 0u; r < exp_k; ++r) {
            /* Distance must match brute-force sorted distance within 1e-5 */
            CHECK(fabsf(top_dist[r] - sorted[r].dist) <= 1e-5f * (1.0f + sorted[r].dist));
            if (r > 0u) CHECK(top_dist[r - 1u] <= top_dist[r] + 1e-6f);
        }
        free(top_idx);
        free(top_dist);
    }

    if (use_rowmajor) free(C_sub);
    free(sorted);
    free(d_full_simd); free(d_full_scalar); free(d_early_simd); free(d_early_scal);
    free(lut_simd); free(lut_scalar); free(lut_ref);
    free(codes_simd); free(codes_scalar); free(codes_ref);
    free(C); free(X); free(Q);
    vs_cspq_free(&cb);
}

/* =========================================================================
 * Test 2b: Deterministic Lowest-Index Tie-Breaking
 * ========================================================================= */

static void test_tie_breaking(void) {
    /* 16 identical centroids in 1 subspace -> both AVX2 & scalar must choose index 0.
     * Then make centroids 5 and 13 identically closer -> both must choose index 5. */
    size_t D = 6u, M = 1u, K = 16u;
    float C[16 * 6];
    for (size_t k = 0u; k < K; ++k) {
        for (size_t d = 0u; d < D; ++d) C[k * D + d] = 10.0f;
    }
    for (size_t d = 0u; d < D; ++d) {
        C[5u * D + d]  = 1.0f;
        C[13u * D + d] = 1.0f;
    }
    vs_cspq_codebook_t cb;
    CHECK(vs_cspq_init(&cb, D, M, K, C) == VS_CSPQ_OK);

    float X[5 * 6];
    for (size_t i = 0u; i < 5u * D; ++i) X[i] = 1.0f;
    uint8_t c_simd[5], c_scal[5];
    CHECK(vs_cspq_encode_batch(&cb, X, 5u, c_simd) == VS_CSPQ_OK);
    CHECK(vs_cspq_encode_batch_scalar(&cb, X, 5u, c_scal) == VS_CSPQ_OK);
    for (size_t i = 0u; i < 5u; ++i) {
        CHECK(c_simd[i] == 5u);
        CHECK(c_scal[i] == 5u);
    }
    vs_cspq_free(&cb);

    /* P1 regression: identical PQ codes across Phase 1, Phase 2, and tail of vs_cspq_adc_topk
     * MUST NOT suffer FP32 reassociation tie-break reversal (must return lowest indices [0, 1]). */
    {
        const size_t N_eq = 8u, M_eq = 16u, K_eq = 4u;
        uint8_t codes_eq[8 * 16];
        memset(codes_eq, 0, sizeof(codes_eq));
        float lut_eq[16 * 4];
        memset(lut_eq, 0, sizeof(lut_eq));
        /* Non-associative IEEE-754 float32 summands:
         * Sequential (((1.0f + 5e-8f) + 5e-8f) + 5e-8f) == 1.0f (each 5e-8f < ULP(1)/2 rounds away!),
         * whereas pairwise ((1.0f + 5e-8f) + (5e-8f + 5e-8f)) == 1.0f + 1e-7f > 1.0f!
         * Also reverse order: 5e-8f first, 1.0f later makes sequential > pairwise! */
        lut_eq[0u * K_eq + 0u] = 1.0f;
        for (size_t m = 1u; m < M_eq; ++m) {
            lut_eq[m * K_eq + 0u] = 5.0e-8f;
        }
        size_t idxs[2] = {99u, 99u};
        float  dists[2] = {0.0f, 0.0f};
        size_t cnt = 0u;
        CHECK(vs_cspq_adc_topk(codes_eq, N_eq, M_eq, K_eq, lut_eq, 2u, idxs, dists, &cnt) == VS_CSPQ_OK);
        CHECK(cnt == 2u);
        CHECK(idxs[0] == 0u && idxs[1] == 1u);
        CHECK(dists[0] == dists[1]);

        /* Reverse order: small values first, 1.0f at subspace 15 (where old sequential > pairwise!) */
        for (size_t m = 0u; m < M_eq; ++m) lut_eq[m * K_eq + 0u] = 5.0e-8f;
        lut_eq[15u * K_eq + 0u] = 1.0f;
        CHECK(vs_cspq_adc_topk(codes_eq, N_eq, M_eq, K_eq, lut_eq, 2u, idxs, dists, &cnt) == VS_CSPQ_OK);
        CHECK(cnt == 2u);
        CHECK(idxs[0] == 0u && idxs[1] == 1u);
        CHECK(dists[0] == dists[1]);

        /* Also verify bit-exact parity across scan_batch (AVX2/unrolled) and scan_batch_scalar */
        float d_b[8], d_s[8];
        CHECK(vs_cspq_adc_scan_batch(codes_eq, N_eq, M_eq, K_eq, lut_eq, VS_CSPQ_NO_EARLY_EXIT, d_b) == VS_CSPQ_OK);
        CHECK(vs_cspq_adc_scan_batch_scalar(codes_eq, N_eq, M_eq, K_eq, lut_eq, VS_CSPQ_NO_EARLY_EXIT, d_s) == VS_CSPQ_OK);
        for (size_t i = 0u; i < N_eq; ++i) {
            CHECK(d_b[i] == d_s[i]);
            CHECK(d_b[i] == dists[0]);
        }
    }
}

/* =========================================================================
 * Test 5: 100,000 x 128-D (M=16, K=256) Production-Scale Stress Test
 * ========================================================================= */

static void test_100k_scale(void) {
    const size_t N = 100000u, D = 128u, M = 16u, K = 256u;
    float *C = (float *)malloc(K * D * sizeof(float));
    float *X = (float *)malloc(N * D * sizeof(float));
    float *Q = (float *)malloc(D * sizeof(float));
    uint8_t *codes_simd   = (uint8_t *)malloc(N * M);
    uint8_t *codes_scalar = (uint8_t *)malloc(N * M);
    float *lut_simd   = (float *)malloc(M * K * sizeof(float));
    float *lut_scalar = (float *)malloc(M * K * sizeof(float));
    float *d_full     = (float *)malloc(N * sizeof(float));
    float *d_early    = (float *)malloc(N * sizeof(float));
    CHECK(C && X && Q && codes_simd && codes_scalar && lut_simd && lut_scalar && d_full && d_early);

    for (size_t i = 0u; i < K * D; ++i) C[i] = rng_float();
    for (size_t i = 0u; i < N * D; ++i) X[i] = rng_float();
    for (size_t i = 0u; i < D; ++i)     Q[i] = rng_float();

    vs_cspq_codebook_t cb;
    CHECK(vs_cspq_init(&cb, D, M, K, C) == VS_CSPQ_OK);

    CHECK(vs_cspq_encode_batch(&cb, X, N, codes_simd) == VS_CSPQ_OK);
    CHECK(vs_cspq_encode_batch_scalar(&cb, X, N, codes_scalar) == VS_CSPQ_OK);

    /* Bit-exact match across all 1,600,000 PQ codes! */
    for (size_t i = 0u; i < N * M; ++i) {
        CHECK(codes_simd[i] == codes_scalar[i]);
    }

    /* Cross-check first 256 vectors against direct FP64 ||x - c||^2 oracle */
    uint8_t *codes_ref = (uint8_t *)malloc(256u * M);
    CHECK(codes_ref != NULL);
    ref_encode_direct_f64(&cb, C, X, 256u, codes_ref);
    for (size_t i = 0u; i < 256u * M; ++i) {
        CHECK(codes_simd[i] == codes_ref[i]);
    }
    free(codes_ref);

    /* LUT + full ADC + early-terminated ADC + Top-10 */
    CHECK(vs_cspq_build_lut(&cb, Q, lut_simd) == VS_CSPQ_OK);
    CHECK(vs_cspq_build_lut_scalar(&cb, Q, lut_scalar) == VS_CSPQ_OK);
    for (size_t i = 0u; i < M * K; ++i) {
        CHECK(lut_simd[i] == lut_scalar[i]);
        CHECK(lut_simd[i] >= 0.0f);
    }

    CHECK(vs_cspq_adc_scan_batch(codes_simd, N, M, K, lut_simd, VS_CSPQ_NO_EARLY_EXIT, d_full) == VS_CSPQ_OK);

    size_t top_idx[10];
    float  top_dist[10];
    size_t top_cnt = 0u;
    CHECK(vs_cspq_adc_topk(codes_simd, N, M, K, lut_simd, 10u, top_idx, top_dist, &top_cnt) == VS_CSPQ_OK);
    CHECK(top_cnt == 10u);

    /* Use the 10th-best distance as threshold and verify 0 false negatives across 100k vectors */
    float thr10 = top_dist[9];
    CHECK(vs_cspq_adc_scan_batch(codes_simd, N, M, K, lut_simd, thr10, d_early) == VS_CSPQ_OK);

    size_t count_le = 0u;
    for (size_t i = 0u; i < N; ++i) {
        if (d_full[i] <= thr10) {
            CHECK(fabsf(d_early[i] - d_full[i]) <= 1e-5f * (1.0f + d_full[i]));
            count_le++;
        } else {
            CHECK(d_early[i] > thr10);
        }
    }
    CHECK(count_le >= 10u);

    /* Verify each Top-10 entry matches d_full[top_idx[r]] */
    for (size_t r = 0u; r < 10u; ++r) {
        CHECK(fabsf(d_full[top_idx[r]] - top_dist[r]) <= 1e-5f * (1.0f + top_dist[r]));
        if (r > 0u) CHECK(top_dist[r - 1u] <= top_dist[r] + 1e-6f);
    }

    free(C); free(X); free(Q);
    free(codes_simd); free(codes_scalar);
    free(lut_simd); free(lut_scalar);
    free(d_full); free(d_early);
    vs_cspq_free(&cb);
}

/* =========================================================================
 * Test 6: Exhaustive 5-Op E-Graph SWAR Zero-Lane Verification
 * ========================================================================= */

static uint64_t ref_swar_zero_mask8(uint64_t x) {
    uint64_t m = 0ULL;
    for (unsigned k = 0u; k < 8u; ++k) {
        if (((x >> (k * 8u)) & 0xFFULL) == 0ULL) {
            m |= (0x80ULL << (k * 8u));
        }
    }
    return m;
}

static uint64_t ref_swar_zero_mask16(uint64_t x) {
    uint64_t m = 0ULL;
    for (unsigned k = 0u; k < 4u; ++k) {
        if (((x >> (k * 16u)) & 0xFFFFULL) == 0ULL) {
            m |= (0x8000ULL << (k * 16u));
        }
    }
    return m;
}

static void test_egraph_swar_exhaustive(void) {
    const uint64_t lo8 = 0x0101010101010101ULL;
    const uint64_t hi8 = 0x8080808080808080ULL;

    /* 1. Exhaustive over all 256 x 256 = 65,536 adjacent 8-bit byte pairs (cross-byte borrow boundaries) */
    for (uint32_t b0 = 0u; b0 < 256u; ++b0) {
        for (uint32_t b1 = 0u; b1 < 256u; ++b1) {
            uint64_t x = (uint64_t)b0 |
                         ((uint64_t)b1 << 8) |
                         ((uint64_t)(b0 == 0u ? 1u : 0u) << 16) |
                         ((uint64_t)(b1 ^ 0x80u) << 24) |
                         ((uint64_t)b0 << 48) |
                         ((uint64_t)b1 << 56);
            uint64_t got5 = vs_cuckoo_swar_zero_mask_gen(x, lo8, hi8);
            uint64_t old6 = (~((x | hi8) - lo8)) & (~x) & hi8;
            uint64_t ref  = ref_swar_zero_mask8(x);
            CHECK(got5 == old6);
            CHECK(got5 == ref);
        }
    }

    /* 2. Exhaustive over all 65,536 16-bit lane values + cross-lane borrow neighbors */
    for (uint32_t v = 0u; v < 65536u; ++v) {
        uint64_t x = (uint64_t)v |
                     ((uint64_t)((v + 1u) & 0xFFFFu) << 16) |
                     ((uint64_t)(v ^ 0x8000u) << 32) |
                     ((uint64_t)(v == 0u ? 1u : 0u) << 48);
        uint64_t got5 = vs_cuckoo_swar_zero_mask16(x);
        uint64_t old6 = (~((x | VS_CK_SWAR_HI) - VS_CK_SWAR_LO)) & (~x) & VS_CK_SWAR_HI;
        uint64_t ref  = ref_swar_zero_mask16(x);
        CHECK(got5 == old6);
        CHECK(got5 == ref);
    }

    /* 3. Explicit cross-lane borrow counterexamples (paper buggy mask fails, 5-op succeeds) */
    {
        uint64_t x16 = 0x0001123400010000ULL;
        CHECK(vs_cuckoo_swar_zero_mask16_buggy_paper(x16) == 0x0000000080008000ULL);
        CHECK(vs_cuckoo_swar_zero_mask16(x16) == 0x0000000000008000ULL);
        CHECK(vs_cuckoo_swar_zero_mask_gen(0x0100ULL, lo8, hi8) == 0x8080808080800080ULL);
    }

    /* 4. 100,000 random 64-bit fuzz words for both 8-bit and 16-bit lanes */
    for (size_t i = 0u; i < 100000u; ++i) {
        uint64_t x = rng_next();
        /* Inject sparse zero lanes frequently */
        if ((i & 3u) == 0u) x &= ~(0xFFFFULL << ((i & 3u) * 16u));
        if ((i & 3u) == 1u) x &= ~(0xFFULL << ((i & 7u) * 8u));
        CHECK(vs_cuckoo_swar_zero_mask16(x) == ref_swar_zero_mask16(x));
        CHECK(vs_cuckoo_swar_zero_mask_gen(x, lo8, hi8) == ref_swar_zero_mask8(x));
    }
}

int main(void) {
    printf("Running veric-systems CS-PQ & E-Graph SWAR Verification Suite...\n");

    test_arg_validation();
    printf("  [PASS] 1. CS-PQ argument validation & lifecycle safety\n");

    /* Edge cases: D not multiple of 8, uneven D/M, odd K & K_blocks, large d_m > 32, minimal */
    test_config_differential(1u,   1u,  1u,   16u, 0);
    test_config_differential(1u,   1u,  7u,  100u, 0);
    test_config_differential(13u,  3u, 11u,  500u, 0); /* d_m = [5,4,4], K=11 */
    test_config_differential(37u,  5u, 29u,  800u, 1); /* row-major, d_m=[8,8,7,7,7], K=29 */
    test_config_differential(100u, 10u, 256u, 1000u, 0); /* d_m = 10 (non-mult-of-8), K=256 */
    test_config_differential(127u, 16u, 17u,  600u, 1); /* K_blocks=3 (odd!), uneven d_m */
    test_config_differential(70u,  2u, 64u,  300u, 0); /* d_m = 35 > VS_CSPQ_STACK_MAX_DM */
    test_tie_breaking();
    printf("  [PASS] 2-4. CS-PQ AVX2/Scalar/FP64 differential, LUT, early-exit ADC, Top-k & tie-breaking\n");

    test_100k_scale();
    printf("  [PASS] 5. CS-PQ 100,000 x 128-D (M=16, K=256) full 1.6M-code & Top-10 stress test\n");

    test_egraph_swar_exhaustive();
    printf("  [PASS] 6. E-graph 5-op SWAR exhaustive 8-bit/16-bit & 100k fuzz verification\n");

    printf("\nALL CS-PQ + SWAR CHECKS PASSED (%zu assertions, 0 failures)!\n", g_checks);
    return 0;
}
