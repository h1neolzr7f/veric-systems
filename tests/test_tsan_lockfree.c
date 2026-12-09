/*
 * test_tsan_lockfree.c — 8-Thread ThreadSanitizer (-fsanitize=thread) Verification
 * of Lock-Free `vs_sq8_router_search_ctx` (Zero Data Races, Zero Result Mismatches).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "vs_crouting.h"

#define N_VEC     1024u
#define DIM_VEC   768u
#define N_QUERIES 64u
#define TOP_K     10u
#define N_THREADS 8u

typedef struct {
    const vs_merit_graph_t *g;
    const vs_sq8_router_t  *sr;
    const float            *queries;
    const uint64_t         *ref_ids;
    uint32_t                tid;
    uint32_t                mismatches;
} tsan_arg_t;

static float fast_f32(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)((int32_t)(z & 0xFFFFu) - 32768) / 16384.0f;
}

static void *worker_fn(void *arg) {
    tsan_arg_t *a = (tsan_arg_t *)arg;
    vs_sq8_query_ctx_t ctx;
    if (vs_sq8_query_ctx_init(&ctx, a->g->allocated_slots, 64u) != VS_MERIT_OK) {
        a->mismatches = 9999u;
        return NULL;
    }
    vs_merit_result_t res[TOP_K];
    uint32_t mismatches = 0u;
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t q = 0u; q < N_QUERIES; ++q) {
            uint32_t cnt = 0u;
            int rc = vs_sq8_router_search_ctx(
                a->sr, a->g, &ctx, a->queries + (size_t)q * DIM_VEC, TOP_K, 48u, res, &cnt, NULL);
            if (rc != VS_MERIT_OK || cnt != TOP_K || res[0].ext_id != a->ref_ids[q]) {
                mismatches++;
            }
        }
    }
    vs_sq8_query_ctx_free(&ctx);
    a->mismatches = mismatches;
    return NULL;
}

int main(void) {
    vs_merit_config_t cfg = vs_merit_default_config(DIM_VEC, N_VEC);
    cfg.max_deg = 16u;
    cfg.ef_construction = 32u;
    vs_merit_graph_t g;
    if (vs_merit_init(&g, &cfg) != VS_MERIT_OK) return 1;

    uint64_t rng = 0x5453414E3854ULL;
    float *vec = (float *)malloc(DIM_VEC * sizeof(float));
    float *queries = (float *)malloc((size_t)N_QUERIES * DIM_VEC * sizeof(float));
    uint64_t *ref_ids = (uint64_t *)malloc(N_QUERIES * sizeof(uint64_t));
    if (!vec || !queries || !ref_ids) return 2;

    for (uint32_t i = 0u; i < N_VEC; ++i) {
        for (uint32_t d = 0u; d < DIM_VEC; ++d) vec[d] = fast_f32(&rng);
        vec[0] *= 12.0f; /* 12x outlier channel */
        if (vs_merit_insert(&g, (uint64_t)(10000u + i), vec, NULL) != VS_MERIT_OK) return 3;
    }
    for (uint32_t q = 0u; q < N_QUERIES; ++q) {
        for (uint32_t d = 0u; d < DIM_VEC; ++d) queries[(size_t)q * DIM_VEC + d] = fast_f32(&rng);
        queries[(size_t)q * DIM_VEC] *= 12.0f;
    }

    vs_sq8_router_t sr;
    if (vs_sq8_router_init_rotated(&sr, &g, 32u, 0xABCDEF123456ULL) != VS_MERIT_OK) return 4;
    if (vs_sq8_router_sync(&sr, &g) != VS_MERIT_OK) return 5;
    if (sr.dim_rot != DIM_VEC) {
        fprintf(stderr, "Expected dim_rot==768, got %u\n", sr.dim_rot);
        return 6;
    }

    /* Single-thread reference top-1 IDs */
    vs_sq8_query_ctx_t ref_ctx;
    if (vs_sq8_query_ctx_init(&ref_ctx, g.allocated_slots, 64u) != VS_MERIT_OK) return 7;
    for (uint32_t q = 0u; q < N_QUERIES; ++q) {
        vs_merit_result_t res[TOP_K];
        uint32_t cnt = 0u;
        if (vs_sq8_router_search_ctx(&sr, &g, &ref_ctx, queries + (size_t)q * DIM_VEC, TOP_K, 48u, res, &cnt, NULL) != VS_MERIT_OK || cnt != TOP_K)
            return 8;
        ref_ids[q] = res[0].ext_id;
    }
    vs_sq8_query_ctx_free(&ref_ctx);

    pthread_t th[N_THREADS];
    tsan_arg_t args[N_THREADS];
    for (uint32_t t = 0u; t < N_THREADS; ++t) {
        args[t].g = &g;
        args[t].sr = &sr;
        args[t].queries = queries;
        args[t].ref_ids = ref_ids;
        args[t].tid = t;
        args[t].mismatches = 0u;
        if (pthread_create(&th[t], NULL, worker_fn, &args[t]) != 0) return 9;
    }
    uint32_t total_mm = 0u;
    for (uint32_t t = 0u; t < N_THREADS; ++t) {
        pthread_join(th[t], NULL);
        total_mm += args[t].mismatches;
    }

    printf("TSAN_8T_LOCKFREE_PASS | dim_rot=%u | threads=%u | queries=%u | mismatches=%u\n",
           sr.dim_rot, N_THREADS, N_QUERIES * 2u * N_THREADS, total_mm);
    vs_sq8_router_free(&sr);
    vs_merit_free(&g);
    free(vec);
    free(queries);
    free(ref_ids);
    return total_mm == 0u ? 0 : 10;
}
