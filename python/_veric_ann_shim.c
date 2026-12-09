/*
 * _veric_ann_shim.c — Thin C99 Shared-Library Shim for Python `veric_ann.py`
 *
 * Exposes `vs_merit_graph.h` + `vs_crouting.h` (4-Way Batched AVX2 SQ8 +
 * Zero-Padding Block-128 FWHT + Lock-Free Multi-Core Query Context) via a flat C ABI.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vs_crouting.h"

typedef struct {
    vs_merit_graph_t   graph;
    vs_sq8_router_t    router;
    vs_sq8_query_ctx_t ctx;
    int                synced;
    int                use_fwht;
    uint32_t           rerank_k;
    uint64_t           rot_seed;
} veric_ann_handle_t;

void *veric_ann_create(uint32_t dim,
                       uint32_t initial_capacity,
                       uint32_t max_deg,
                       uint32_t ef_construction,
                       float alpha,
                       int use_fwht,
                       uint32_t rerank_k,
                       uint64_t rot_seed) {
    veric_ann_handle_t *h = (veric_ann_handle_t *)calloc(1u, sizeof(veric_ann_handle_t));
    if (!h) return NULL;
    vs_merit_config_t cfg = vs_merit_default_config(dim, initial_capacity > 0u ? initial_capacity : 1024u);
    if (max_deg > 0u) cfg.max_deg = max_deg;
    if (ef_construction > 0u) cfg.ef_construction = ef_construction;
    if (alpha >= 1.0f) cfg.alpha = alpha;
    if (vs_merit_init(&h->graph, &cfg) != VS_MERIT_OK) {
        free(h);
        return NULL;
    }
    int rc = use_fwht
        ? vs_sq8_router_init_rotated(&h->router, &h->graph, rerank_k, rot_seed ? rot_seed : 0x56455249433135ULL)
        : vs_sq8_router_init(&h->router, &h->graph, rerank_k);
    if (rc != VS_MERIT_OK) {
        vs_merit_free(&h->graph);
        free(h);
        return NULL;
    }
    if (vs_sq8_query_ctx_init(&h->ctx, h->graph.capacity, 128u) != VS_MERIT_OK) {
        vs_sq8_router_free(&h->router);
        vs_merit_free(&h->graph);
        free(h);
        return NULL;
    }
    h->synced = 0;
    h->use_fwht = use_fwht ? 1 : 0;
    h->rerank_k = rerank_k;
    h->rot_seed = rot_seed ? rot_seed : 0x56455249433135ULL;
    return (void *)h;
}

void veric_ann_free(void *ptr) {
    if (!ptr) return;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    vs_sq8_query_ctx_free(&h->ctx);
    vs_sq8_router_free(&h->router);
    vs_merit_free(&h->graph);
    free(h);
}

int veric_ann_add(void *ptr, uint64_t ext_id, const float *vec, uint32_t *slot_out) {
    if (!ptr || !vec) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    uint32_t slot = 0u;
    int rc = vs_merit_insert(&h->graph, ext_id, vec, &slot);
    if (rc != VS_MERIT_OK) return rc;
    if (slot_out) *slot_out = slot;
    if (h->synced) {
        rc = vs_sq8_router_update_slot(&h->router, &h->graph, slot);
        if (rc != VS_MERIT_OK) return rc;
    }
    return 0;
}

int veric_ann_add_batch(void *ptr, uint32_t n, const uint64_t *ext_ids, const float *vecs, uint32_t *slots_out) {
    if (!ptr || !vecs) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    uint32_t d = h->graph.dim;
    for (uint32_t i = 0u; i < n; ++i) {
        uint64_t eid = ext_ids ? ext_ids[i] : (uint64_t)i;
        uint32_t slot = 0u;
        int rc = veric_ann_add(ptr, eid, vecs + (size_t)i * (size_t)d, &slot);
        if (rc != 0) return rc;
        if (slots_out) slots_out[i] = slot;
    }
    return 0;
}

int veric_ann_delete_slot(void *ptr, uint32_t slot) {
    if (!ptr) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    return vs_merit_delete(&h->graph, slot);
}

int veric_ann_sync(void *ptr) {
    if (!ptr) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    int rc = vs_sq8_router_sync(&h->router, &h->graph);
    if (rc == VS_MERIT_OK) h->synced = 1;
    return rc;
}

int veric_ann_search(void *ptr,
                     const float *query,
                     uint32_t k,
                     uint32_t ef_search,
                     uint64_t *ids_out,
                     float *dists_out,
                     uint32_t *count_out) {
    if (!ptr || !query || !ids_out || !dists_out || !count_out) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    if (!h->synced) {
        int src = veric_ann_sync(ptr);
        if (src != 0) return src;
    }
    vs_merit_result_t *res = (vs_merit_result_t *)malloc((size_t)(k > 0u ? k : 1u) * sizeof(vs_merit_result_t));
    if (!res) return -2;
    uint32_t cnt = 0u;
    int rc = vs_sq8_router_search_ctx(&h->router, &h->graph, &h->ctx, query, k, ef_search, res, &cnt, NULL);
    if (rc == VS_MERIT_OK) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            ids_out[i] = res[i].ext_id;
            dists_out[i] = res[i].dist_sq;
        }
        *count_out = cnt;
    }
    free(res);
    return rc;
}

int veric_ann_search_batch(void *ptr,
                           uint32_t nq,
                           const float *queries,
                           uint32_t k,
                           uint32_t ef_search,
                           uint64_t *ids_out,
                           float *dists_out,
                           uint32_t *counts_out) {
    if (!ptr || !queries || !ids_out || !dists_out || !counts_out) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    if (!h->synced) {
        int src = veric_ann_sync(ptr);
        if (src != 0) return src;
    }
    const uint32_t d = h->graph.dim;
    int err = 0;
#ifdef _OPENMP
#pragma omp parallel
    {
        vs_sq8_query_ctx_t tctx;
        vs_merit_result_t *res = (vs_merit_result_t *)malloc((size_t)(k > 0u ? k : 1u) * sizeof(vs_merit_result_t));
        int ok = (res != NULL) && (vs_sq8_query_ctx_init(&tctx, h->graph.allocated_slots, ef_search > k ? ef_search : k) == VS_MERIT_OK);
#pragma omp for schedule(dynamic, 16)
        for (int64_t qi = 0; qi < (int64_t)nq; ++qi) {
            if (!ok) {
                counts_out[qi] = 0u;
#pragma omp atomic write
                err = -2;
                continue;
            }
            uint32_t cnt = 0u;
            int rc = vs_sq8_router_search_ctx(
                &h->router, &h->graph, &tctx,
                queries + (size_t)qi * (size_t)d, k, ef_search, res, &cnt, NULL);
            if (rc == VS_MERIT_OK) {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    ids_out[(size_t)qi * (size_t)k + j] = res[j].ext_id;
                    dists_out[(size_t)qi * (size_t)k + j] = res[j].dist_sq;
                }
                counts_out[qi] = cnt;
            } else {
                counts_out[qi] = 0u;
#pragma omp atomic write
                err = rc;
            }
        }
        if (ok) vs_sq8_query_ctx_free(&tctx);
        free(res);
    }
#else
    for (uint32_t qi = 0u; qi < nq; ++qi) {
        uint32_t cnt = 0u;
        int rc = veric_ann_search(
            ptr, queries + (size_t)qi * (size_t)d, k, ef_search,
            ids_out + (size_t)qi * (size_t)k, dists_out + (size_t)qi * (size_t)k, &cnt);
        counts_out[qi] = cnt;
        if (rc != 0) err = rc;
    }
#endif
    return err;
}

uint32_t veric_ann_live_count(void *ptr) {
    return ptr ? ((veric_ann_handle_t *)ptr)->graph.live_count : 0u;
}

uint32_t veric_ann_allocated_slots(void *ptr) {
    return ptr ? ((veric_ann_handle_t *)ptr)->graph.allocated_slots : 0u;
}

uint32_t veric_ann_rot_dim(void *ptr) {
    return ptr ? ((veric_ann_handle_t *)ptr)->router.dim_rot : 0u;
}

int veric_ann_search_fp32(void *ptr,
                          const float *query,
                          uint32_t k,
                          uint32_t ef_search,
                          uint64_t *ids_out,
                          float *dists_out,
                          uint32_t *count_out) {
    if (!ptr || !query || !ids_out || !dists_out || !count_out) return -1;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    vs_merit_result_t *res = (vs_merit_result_t *)malloc((size_t)(k > 0u ? k : 1u) * sizeof(vs_merit_result_t));
    if (!res) return -2;
    uint32_t cnt = 0u;
    int rc = vs_merit_search(&h->graph, query, k, ef_search, res, &cnt);
    if (rc == VS_MERIT_OK) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            ids_out[i] = res[i].ext_id;
            dists_out[i] = res[i].dist_sq;
        }
        *count_out = cnt;
    }
    free(res);
    return rc;
}

void veric_ann_memory_stats(void *ptr,
                            uint64_t *fp32_out,
                            uint64_t *sq8_out,
                            uint64_t *graph_out,
                            uint64_t *total_out) {
    if (!ptr) return;
    veric_ann_handle_t *h = (veric_ann_handle_t *)ptr;
    vs_sq8_memory_stats_t m = vs_sq8_router_memory_stats(&h->router, &h->graph);
    if (fp32_out) *fp32_out = m.fp32_vectors_bytes;
    if (sq8_out) *sq8_out = m.sq8_codes_bytes;
    if (graph_out) *graph_out = m.graph_adj_meta_bytes;
    if (total_out) *total_out = m.total_resident_bytes;
}

double veric_ann_saturation_ratio(void *ptr) {
    return ptr ? vs_sq8_router_saturation_ratio(&((veric_ann_handle_t *)ptr)->router) : 0.0;
}

uint64_t veric_ann_nonfinite_skipped(void *ptr) {
    return ptr ? ((veric_ann_handle_t *)ptr)->router.nonfinite_skipped : 0ULL;
}
