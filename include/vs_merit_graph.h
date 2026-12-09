/*
 * vs_merit_graph.h — Single-Header C99+AVX2 Implementation of:
 *   1. MERIT: Efficient In-Place Deletion for Dynamic Graph-Based ANN (arXiv:2607.29173)
 *   2. Prune, Don't Rebuild: Efficiently Tuning alpha-Reachable Graphs (arXiv:2602.08097)
 *
 * Original Paper Attributions:
 *   - Z. Wu, J. Jin, P. Cheng, W. Ni, H. Li, L. Chen, J. Yao, J. Song, H. T. Shen,
 *     "MERIT: Efficient In-Place Deletion for Dynamic Graph-Based Approximate Nearest
 *      Neighbor Indexes", arXiv:2607.29173 (2026), CC BY 4.0.
 *   - T. Zhang, A. Padaki, J. Liang, Z. Ives, E. Waingarten,
 *     "Prune, Don't Rebuild: Efficiently Tuning alpha-Reachable Graphs for Nearest
 *      Neighbor Search", arXiv:2602.08097 (2026), CC BY 4.0.
 *
 * Key Verified Algorithmic Components & Lean-Guided Bug Fixes:
 *   1. 64-Bit Versioned Edge Codec & ABA Wrap-Around Guard (arXiv:2607.29173 Sec. 4.3, 5.2):
 *      - Every adjacency entry packs (version << 32) | slot_id.
 *      - Live slots hold odd versions; deleting a slot marks live[s] = 0 and bumps
 *        version[s]++ (even), immediately invalidating all incoming stale edges without
 *        global graph scans. Reusing slot s from the FIFO free-list bumps version[s]++
 *        (next odd), guaranteeing stale edges from previous generations are never accepted.
 *      - Explicit version-wrap safety check prevents ABA collision at max_version by
 *        running full stale-edge compaction (or returning VS_MERIT_ERR_VERSION_WRAP if
 *        auto-compaction is disabled).
 *   2. Local In-Place Neighborhood Repair with Scoped MST+RNG (arXiv:2607.29173 Alg. 2 & 3):
 *      - Recovers live out-neighbors and in-neighbors of the deleted vertex v_d via
 *        1/2-hop inspection plus local greedy beam search around v_d.
 *      - Builds an exact Prim MST backbone on the candidate set C (Toussaint's theorem:
 *        MST subseteq RNG(C)), applies alpha-RNG pruning SCOPED strictly to C (fixing
 *        Formalization Note 1: external vertices z notin C must not occlude C-MST edges),
 *        and reconnects orphaned in-neighbors in-place without rebuilding the graph.
 *   3. Sorted alpha-Reachable In-Place Tuning ("Prune, Don't Rebuild", arXiv:2602.08097):
 *      - ALWAYS sorts candidate lists by ascending distance d(p, v) before RobustPrune
 *        (fixing Formalization Notes 2 & 4: unsorted inputs refute Theorem 3.2's tighter
 *        general/Euclidean reachability bounds and Theorem 2.3's Euclidean search bound).
 *      - Exact alpha-RNG occlusion test: d(u, w) * alpha <= d(p, w) (evaluated without
 *        sqrt via d^2(u, w) * alpha^2 <= d^2(p, w) for alpha >= 1.0f), guaranteeing the
 *        nearest surviving candidate is never pruned.
 *      - vs_merit_prune_alpha() retunes degree/recall trade-offs in-place in O(N * M^2)
 *        with zero global search and zero index rebuild.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_MERIT_GRAPH_H
#define VERIC_SYSTEMS_MERIT_GRAPH_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status Codes & Constants
 * ========================================================================= */

#define VS_MERIT_OK                0
#define VS_MERIT_ERR_ARG          -1
#define VS_MERIT_ERR_OOM          -2
#define VS_MERIT_ERR_NOT_FOUND    -3
#define VS_MERIT_ERR_VERSION_WRAP -4
#define VS_MERIT_ERR_STALE_HANDLE -5

#define VS_MERIT_INVALID_SLOT     0xFFFFFFFFu
#define VS_MERIT_INVALID_HANDLE   ((uint64_t)0ULL)
#define VS_MERIT_DEFAULT_MAX_VER  0xFFFFFFFEu
#define VS_MERIT_REPAIR_MAX_CAND  64u

/* =========================================================================
 * 64-Bit Versioned Edge Word & Generation-Tagged External Handle Codec
 *   Upper 32 bits: monotonic slot version (odd = live, even = deleted)
 *   Lower 32 bits: physical slot ID
 * ========================================================================= */

typedef uint64_t vs_merit_edge_t;
typedef uint64_t vs_merit_handle_t;

static inline vs_merit_edge_t vs_merit_edge_pack(uint32_t ver, uint32_t slot) {
    return (((uint64_t)ver) << 32) | (uint64_t)slot;
}

static inline uint32_t vs_merit_edge_ver(vs_merit_edge_t edge) {
    return (uint32_t)(edge >> 32);
}

static inline uint32_t vs_merit_edge_slot(vs_merit_edge_t edge) {
    return (uint32_t)(edge & 0xFFFFFFFFu);
}

static inline vs_merit_handle_t vs_merit_make_handle(uint32_t slot, uint32_t version) {
    return (((uint64_t)version) << 32) | (uint64_t)slot;
}

static inline uint32_t vs_merit_handle_slot(vs_merit_handle_t h) {
    return (uint32_t)(h & 0xFFFFFFFFu);
}

static inline uint32_t vs_merit_handle_version(vs_merit_handle_t h) {
    return (uint32_t)(h >> 32);
}

static inline int vs_merit_mul_overflow_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int vs_merit_mul3_overflow_sz(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0u;
    if (vs_merit_mul_overflow_sz(a, b, &ab)) return 1;
    return vs_merit_mul_overflow_sz(ab, c, out);
}

/* =========================================================================
 * Public Types
 * ========================================================================= */

typedef struct {
    uint32_t dim;                  /* Vector dimensionality (>= 1)               */
    uint32_t initial_capacity;     /* Initial slot capacity (0 -> 1024)          */
    uint32_t max_deg;              /* Maximum out-degree M (default 32)          */
    uint32_t ef_construction;      /* Insert greedy beam width L (default 64)    */
    uint32_t ef_delete;            /* Delete local recovery beam (default 32)    */
    float    alpha;                /* alpha-RNG occlusion param >= 1.0 (def 1.2) */
    uint32_t max_version;          /* Wrap-guard ceiling (0 -> 0xFFFFFFFEu)      */
    int      auto_compact_on_wrap; /* 1: compact & reset on wrap; 0: return err  */
} vs_merit_config_t;

typedef struct {
    uint64_t ext_id;               /* Caller-provided external ID                */
    uint32_t slot;                 /* Internal physical slot index               */
    float    dist_sq;              /* Squared Euclidean L2 distance              */
} vs_merit_result_t;

typedef struct {
    uint64_t edges_before;
    uint64_t edges_after;
    uint64_t stale_scrubbed;
    uint32_t live_nodes;
} vs_merit_prune_stats_t;

typedef struct {
    uint32_t slot;
    float    dist;
    uint8_t  expanded;
} vs_merit_beam_entry_t;

typedef struct {
    uint32_t slot;
    float    dist;
} vs_merit_cand_t;

typedef struct {
    /* Parameters */
    uint32_t dim;
    uint32_t capacity;
    uint32_t max_deg;
    uint32_t active_max_deg;
    uint32_t ef_construction;
    uint32_t ef_delete;
    float    alpha;
    uint32_t max_version;
    int      auto_compact_on_wrap;

    /* Live graph state */
    uint32_t live_count;
    uint32_t allocated_slots;
    uint32_t entry_point;

    /* Slot arrays (length = capacity) */
    float           *vectors;       /* [capacity * dim]                          */
    vs_merit_edge_t *adj;           /* [capacity * max_deg]                      */
    uint32_t        *deg;           /* [capacity]                                */
    uint32_t        *version;       /* [capacity] (0=unused, odd=live, even=del) */
    uint8_t         *live;          /* [capacity] (0 or 1)                       */
    uint64_t        *ext_ids;       /* [capacity]                                */

    /* FIFO free-list ring buffer (spreads slot reuse evenly across deletions) */
    uint32_t *free_ring;
    uint32_t  free_head;
    uint32_t  free_tail;
    uint32_t  free_count;

    /* Zero-memset epoch-stamped visited table & reusable search scratch */
    uint32_t *visited_stamp;
    uint32_t  visit_epoch;

    vs_merit_beam_entry_t *beam_buf;
    uint32_t               beam_cap;
    vs_merit_cand_t       *cand_buf;
    uint32_t               cand_cap;

    /* Telemetry counters */
    uint64_t total_inserts;
    uint64_t total_deletes;
    uint64_t total_slot_reuses;
    uint64_t total_stale_filtered;
    uint64_t total_compactions;
    uint64_t total_wraps_guarded;
} vs_merit_graph_t;

/* =========================================================================
 * Fast AVX2+FMA Squared L2 Distance with Portable C99 Scalar Fallback
 * ========================================================================= */

static inline float vs_merit_l2_sq_scalar(const float *a, const float *b, uint32_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t i = 0u;
    for (; i + 4u <= dim; i += 4u) {
        float d0 = a[i]      - b[i];
        float d1 = a[i + 1u] - b[i + 1u];
        float d2 = a[i + 2u] - b[i + 2u];
        float d3 = a[i + 3u] - b[i + 3u];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

static inline float vs_merit_l2_sq(const float *a, const float *b, uint32_t dim) {
#if defined(__AVX2__)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
    uint32_t i = 0u;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= dim; i += 16u) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 diff0 = _mm256_sub_ps(va0, vb0);
        __m256 va1 = _mm256_loadu_ps(a + i + 8u);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8u);
        __m256 diff1 = _mm256_sub_ps(va1, vb1);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(diff0, diff0, acc0);
        acc1 = _mm256_fmadd_ps(diff1, diff1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(diff0, diff0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(diff1, diff1));
#endif
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= dim; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(diff, diff, acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(diff, diff));
#endif
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 sum128 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float total = _mm_cvtss_f32(sums);
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        total += d * d;
    }
    return total;
#else
    return vs_merit_l2_sq_scalar(a, b, dim);
#endif
}

/* =========================================================================
 * Internal Helpers: Slot Liveness, Visited Epoch, Sorting, Memory Growth
 * ========================================================================= */

static inline int vs_merit_is_edge_live(const vs_merit_graph_t *idx, vs_merit_edge_t edge) {
    uint32_t s = vs_merit_edge_slot(edge);
    uint32_t v = vs_merit_edge_ver(edge);
    return (s < idx->allocated_slots) && (idx->live[s] != 0u) && (idx->version[s] == v);
}

static inline const float *vs_merit_vec_ptr(const vs_merit_graph_t *idx, uint32_t slot) {
    return idx->vectors + (size_t)slot * (size_t)idx->dim;
}

static inline vs_merit_edge_t *vs_merit_adj_ptr(vs_merit_graph_t *idx, uint32_t slot) {
    return idx->adj + (size_t)slot * (size_t)idx->max_deg;
}

static inline const vs_merit_edge_t *vs_merit_adj_cptr(const vs_merit_graph_t *idx, uint32_t slot) {
    return idx->adj + (size_t)slot * (size_t)idx->max_deg;
}

static inline uint32_t vs_merit_next_visit_epoch(vs_merit_graph_t *idx) {
    if (idx->visit_epoch == 0xFFFFFFFFu) {
        memset(idx->visited_stamp, 0, (size_t)idx->capacity * sizeof(uint32_t));
        idx->visit_epoch = 1u;
    } else {
        idx->visit_epoch += 1u;
    }
    return idx->visit_epoch;
}

static inline int vs_merit_ensure_scratch(vs_merit_graph_t *idx,
                                          uint32_t need_beam,
                                          uint32_t need_cand) {
    if (need_beam > idx->beam_cap) {
        uint32_t new_cap = idx->beam_cap ? idx->beam_cap : 64u;
        while (new_cap < need_beam) {
            if (new_cap > 0x3FFFFFFFu) return VS_MERIT_ERR_OOM;
            new_cap *= 2u;
        }
        vs_merit_beam_entry_t *p = (vs_merit_beam_entry_t *)realloc(
            idx->beam_buf, (size_t)new_cap * sizeof(vs_merit_beam_entry_t));
        if (!p) return VS_MERIT_ERR_OOM;
        idx->beam_buf = p;
        idx->beam_cap = new_cap;
    }
    if (need_cand > idx->cand_cap) {
        uint32_t new_cap = idx->cand_cap ? idx->cand_cap : 128u;
        while (new_cap < need_cand) {
            if (new_cap > 0x3FFFFFFFu) return VS_MERIT_ERR_OOM;
            new_cap *= 2u;
        }
        vs_merit_cand_t *p = (vs_merit_cand_t *)realloc(
            idx->cand_buf, (size_t)new_cap * sizeof(vs_merit_cand_t));
        if (!p) return VS_MERIT_ERR_OOM;
        idx->cand_buf = p;
        idx->cand_cap = new_cap;
    }
    return VS_MERIT_OK;
}

/* Deterministic ascending sort by (dist, slot) for small/medium candidate lists.
 * Uses insertion sort for n <= 32 and bottom-up heapsort/shellsort for larger n
 * (zero recursion, zero malloc, deterministic tie-breaking). */
static inline int vs_merit_cand_less(vs_merit_cand_t a, vs_merit_cand_t b) {
    if (a.dist < b.dist) return 1;
    if (a.dist > b.dist) return 0;
    return a.slot < b.slot;
}

static inline void vs_merit_sort_cands(vs_merit_cand_t *arr, uint32_t n) {
    if (n <= 1u) return;
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; ++i) {
            vs_merit_cand_t key = arr[i];
            uint32_t j = i;
            while (j > 0u && vs_merit_cand_less(key, arr[j - 1u])) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = key;
        }
        return;
    }
    /* Ciura gap sequence Shellsort: fast, in-place, zero recursion */
    static const uint32_t gaps[] = {701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t gap = gaps[g];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; ++i) {
            vs_merit_cand_t key = arr[i];
            uint32_t j = i;
            while (j >= gap && vs_merit_cand_less(key, arr[j - gap])) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = key;
        }
    }
}

/* Remove stale edges from a single node's adjacency list in-place.
 * Returns number of stale edges removed. */
static inline uint32_t vs_merit_compact_node(vs_merit_graph_t *idx, uint32_t slot) {
    vs_merit_edge_t *nb = vs_merit_adj_ptr(idx, slot);
    uint32_t d = idx->deg[slot];
    uint32_t out = 0u;
    uint32_t scrubbed = 0u;
    for (uint32_t i = 0u; i < d; ++i) {
        if (vs_merit_is_edge_live(idx, nb[i])) {
            nb[out++] = nb[i];
        } else {
            ++scrubbed;
        }
    }
    idx->deg[slot] = out;
    idx->total_stale_filtered += scrubbed;
    return scrubbed;
}

/* Full graph stale-edge compaction (arXiv:2607.29173 Sec. 4.3).
 * Guarantees that after return, ZERO edges anywhere in the graph point to any
 * deleted slot or outdated version, making version reset unconditionally ABA-safe. */
static inline uint64_t vs_merit_compact_all(vs_merit_graph_t *idx) {
    if (!idx) return 0u;
    uint64_t total_scrubbed = 0u;
    for (uint32_t s = 0u; s < idx->allocated_slots; ++s) {
        if (idx->live[s]) {
            total_scrubbed += (uint64_t)vs_merit_compact_node(idx, s);
        } else {
            idx->deg[s] = 0u;
        }
    }
    /* After scrubbing all live nodes, ZERO edges in the graph can reference any
     * dead slot. Resetting dead slots' version counters to 0 (even/deleted) is
     * unconditionally ABA-safe and unblocks manual recovery under
     * auto_compact_on_wrap == 0. */
    for (uint32_t s = 0u; s < idx->allocated_slots; ++s) {
        if (!idx->live[s]) {
            idx->version[s] = 0u;
        }
    }
    idx->total_compactions += 1u;
    return total_scrubbed;
}

/* =========================================================================
 * Lifecycle: Config, Init, Grow, Free
 * ========================================================================= */

static inline vs_merit_config_t vs_merit_default_config(uint32_t dim, uint32_t initial_capacity) {
    vs_merit_config_t cfg;
    cfg.dim                  = dim;
    cfg.initial_capacity     = initial_capacity ? initial_capacity : 1024u;
    cfg.max_deg              = 32u;
    cfg.ef_construction      = 64u;
    cfg.ef_delete            = 32u;
    cfg.alpha                = 1.2f;
    cfg.max_version          = VS_MERIT_DEFAULT_MAX_VER;
    cfg.auto_compact_on_wrap = 1;
    return cfg;
}

static inline void vs_merit_free(vs_merit_graph_t *idx) {
    if (!idx) return;
    free(idx->vectors);
    free(idx->adj);
    free(idx->deg);
    free(idx->version);
    free(idx->live);
    free(idx->ext_ids);
    free(idx->free_ring);
    free(idx->visited_stamp);
    free(idx->beam_buf);
    free(idx->cand_buf);
    memset(idx, 0, sizeof(*idx));
    idx->entry_point = VS_MERIT_INVALID_SLOT;
}

static inline int vs_merit_init(vs_merit_graph_t *idx, const vs_merit_config_t *cfg) {
    if (!idx || !cfg) return VS_MERIT_ERR_ARG;
    if (cfg->dim == 0u || cfg->max_deg == 0u) return VS_MERIT_ERR_ARG;
    if (!(cfg->alpha >= 1.0f)) return VS_MERIT_ERR_ARG; /* rejects < 1.0 and NaN */

    memset(idx, 0, sizeof(*idx));
    uint32_t cap = cfg->initial_capacity ? cfg->initial_capacity : 1024u;
    uint32_t max_ver = cfg->max_version ? cfg->max_version : VS_MERIT_DEFAULT_MAX_VER;
    /* Reject max_ver >= 0xFFFFFFFFu so odd live version <= 0xFFFFFFFDu and
     * delete bump (old_ver + 1u) <= 0xFFFFFFFEu NEVER wraps uint32_t to 0u! */
    if (max_ver < 2u || max_ver > VS_MERIT_DEFAULT_MAX_VER) return VS_MERIT_ERR_ARG;

    idx->dim                  = cfg->dim;
    idx->capacity             = cap;
    idx->max_deg              = cfg->max_deg;
    idx->active_max_deg       = cfg->max_deg;
    idx->ef_construction      = cfg->ef_construction ? cfg->ef_construction : 64u;
    idx->ef_delete            = cfg->ef_delete;
    idx->alpha                = cfg->alpha;
    idx->max_version          = max_ver;
    idx->auto_compact_on_wrap = cfg->auto_compact_on_wrap ? 1 : 0;
    idx->entry_point          = VS_MERIT_INVALID_SLOT;

    size_t vec_bytes = 0u, adj_bytes = 0u;
    size_t u32_bytes = 0u, u64_bytes = 0u;
    if (vs_merit_mul3_overflow_sz((size_t)cap, (size_t)idx->dim, sizeof(float), &vec_bytes) ||
        vs_merit_mul3_overflow_sz((size_t)cap, (size_t)idx->max_deg, sizeof(vs_merit_edge_t), &adj_bytes) ||
        vs_merit_mul_overflow_sz((size_t)cap, sizeof(uint32_t), &u32_bytes) ||
        vs_merit_mul_overflow_sz((size_t)cap, sizeof(uint64_t), &u64_bytes)) {
        vs_merit_free(idx);
        return VS_MERIT_ERR_OOM;
    }
    (void)u32_bytes;
    (void)u64_bytes;

    uint32_t init_beam = idx->ef_construction > 64u ? idx->ef_construction : 64u;
    if (init_beam > 0x3FFFFFFFu / 4u || idx->max_deg > 0x3FFFFFFFu / 4u) {
        vs_merit_free(idx);
        return VS_MERIT_ERR_OOM;
    }
    uint32_t init_cand = init_beam * 4u + idx->max_deg * 2u;

    idx->vectors       = (float *)malloc(vec_bytes);
    idx->adj           = (vs_merit_edge_t *)malloc(adj_bytes);
    idx->deg           = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    idx->version       = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    idx->live          = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
    idx->ext_ids       = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    idx->free_ring     = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    idx->visited_stamp = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));

    if (!idx->vectors || !idx->adj || !idx->deg || !idx->version ||
        !idx->live || !idx->ext_ids || !idx->free_ring || !idx->visited_stamp) {
        vs_merit_free(idx);
        return VS_MERIT_ERR_OOM;
    }

    if (vs_merit_ensure_scratch(idx, init_beam, init_cand) != VS_MERIT_OK) {
        vs_merit_free(idx);
        return VS_MERIT_ERR_OOM;
    }

    return VS_MERIT_OK;
}

static inline int vs_merit_grow_capacity(vs_merit_graph_t *idx) {
    if (idx->capacity > 0x3FFFFFFFu) return VS_MERIT_ERR_OOM;
    uint32_t old_cap = idx->capacity;
    uint32_t new_cap = old_cap * 2u;

    size_t vec_bytes = 0u, adj_bytes = 0u;
    size_t u32_bytes = 0u, u64_bytes = 0u;
    if (vs_merit_mul3_overflow_sz((size_t)new_cap, (size_t)idx->dim, sizeof(float), &vec_bytes) ||
        vs_merit_mul3_overflow_sz((size_t)new_cap, (size_t)idx->max_deg, sizeof(vs_merit_edge_t), &adj_bytes) ||
        vs_merit_mul_overflow_sz((size_t)new_cap, sizeof(uint32_t), &u32_bytes) ||
        vs_merit_mul_overflow_sz((size_t)new_cap, sizeof(uint64_t), &u64_bytes)) {
        return VS_MERIT_ERR_OOM;
    }
    (void)u32_bytes;
    (void)u64_bytes;

    float           *n_vec = (float *)malloc(vec_bytes);
    vs_merit_edge_t *n_adj = (vs_merit_edge_t *)malloc(adj_bytes);
    uint32_t        *n_deg = (uint32_t *)calloc((size_t)new_cap, sizeof(uint32_t));
    uint32_t        *n_ver = (uint32_t *)calloc((size_t)new_cap, sizeof(uint32_t));
    uint8_t         *n_liv = (uint8_t *)calloc((size_t)new_cap, sizeof(uint8_t));
    uint64_t        *n_ext = (uint64_t *)calloc((size_t)new_cap, sizeof(uint64_t));
    uint32_t        *n_frg = (uint32_t *)calloc((size_t)new_cap, sizeof(uint32_t));
    uint32_t        *n_vis = (uint32_t *)calloc((size_t)new_cap, sizeof(uint32_t));

    if (!n_vec || !n_adj || !n_deg || !n_ver || !n_liv || !n_ext || !n_frg || !n_vis) {
        free(n_vec); free(n_adj); free(n_deg); free(n_ver);
        free(n_liv); free(n_ext); free(n_frg); free(n_vis);
        return VS_MERIT_ERR_OOM;
    }

    memcpy(n_vec, idx->vectors, (size_t)old_cap * (size_t)idx->dim * sizeof(float));
    memcpy(n_adj, idx->adj, (size_t)old_cap * (size_t)idx->max_deg * sizeof(vs_merit_edge_t));
    memcpy(n_deg, idx->deg, (size_t)old_cap * sizeof(uint32_t));
    memcpy(n_ver, idx->version, (size_t)old_cap * sizeof(uint32_t));
    memcpy(n_liv, idx->live, (size_t)old_cap * sizeof(uint8_t));
    memcpy(n_ext, idx->ext_ids, (size_t)old_cap * sizeof(uint64_t));
    memcpy(n_vis, idx->visited_stamp, (size_t)old_cap * sizeof(uint32_t));

    /* Linearize existing FIFO ring into [0 .. free_count - 1] */
    for (uint32_t i = 0u; i < idx->free_count; ++i) {
        n_frg[i] = idx->free_ring[(idx->free_head + i) % old_cap];
    }

    free(idx->vectors);       idx->vectors       = n_vec;
    free(idx->adj);           idx->adj           = n_adj;
    free(idx->deg);           idx->deg           = n_deg;
    free(idx->version);       idx->version       = n_ver;
    free(idx->live);          idx->live          = n_liv;
    free(idx->ext_ids);       idx->ext_ids       = n_ext;
    free(idx->free_ring);     idx->free_ring     = n_frg;
    free(idx->visited_stamp); idx->visited_stamp = n_vis;

    idx->free_head = 0u;
    idx->free_tail = idx->free_count;
    idx->capacity  = new_cap;
    return VS_MERIT_OK;
}

/* =========================================================================
 * Core Sorted alpha-RNG RobustPrune (arXiv:2602.08097 Algorithm 1 Repaired)
 *
 * CRITICAL FIX (Formalization Notes 2 & 4 of arXiv:2602.08097):
 *   Candidates MUST be sorted by ascending distance d(p, v) before occlusion
 *   pruning. Without sorting, Theorem 3.2 (general & Euclidean RP-Tuning
 *   reachability) and Theorem 2.3 (Euclidean GreedySearch bound) FAIL!
 *
 * Occlusion condition (squared L2):
 *   u occludes w  <=>  d^2(u, w) * alpha^2 <= d^2(p, w)
 * ========================================================================= */

static inline uint32_t vs_merit_robust_prune_sorted_slots(
    const vs_merit_graph_t *idx,
    uint32_t p_slot,
    vs_merit_cand_t *cands,
    uint32_t n_cands,
    float alpha,
    uint32_t max_out,
    uint32_t *out_slots) {
    if (n_cands == 0u || max_out == 0u) return 0u;

    /* Step 1: Enforce ascending distance order d(p, c) */
    vs_merit_sort_cands(cands, n_cands);

    float alpha_sq = alpha * alpha;
    uint32_t selected = 0u;

    for (uint32_t i = 0u; i < n_cands && selected < max_out; ++i) {
        uint32_t w = cands[i].slot;
        if (w == p_slot) continue;
        /* Deduplicate consecutive identical slots */
        int dup = 0;
        for (uint32_t k = 0u; k < selected; ++k) {
            if (out_slots[k] == w) { dup = 1; break; }
        }
        if (dup) continue;

        float d_pw = cands[i].dist;
        const float *vec_w = vs_merit_vec_ptr(idx, w);
        int occluded = 0;
        for (uint32_t k = 0u; k < selected; ++k) {
            const float *vec_u = vs_merit_vec_ptr(idx, out_slots[k]);
            float d_uw = vs_merit_l2_sq(vec_u, vec_w, idx->dim);
            if (d_uw * alpha_sq <= d_pw) {
                occluded = 1;
                break;
            }
        }
        if (!occluded) {
            out_slots[selected++] = w;
        }
    }
    return selected;
}

/* Standalone generic RobustPrune over precomputed distance matrix (used for
 * MERIT local repair scoped strictly to C, and for paper errata verification).
 *   dist_mat[i * n_pts + j] = d(i, j)  (or d^2(i, j) if alpha_is_sq=1).
 *   If sort_by_dist != 0: sorts candidates ascending by d(p, c) (repaired Alg. 1).
 *   If sort_by_dist == 0: preserves input order (UnsortedRobustPrune / Thm 3.1). */
static inline uint32_t vs_merit_robust_prune_matrix(
    const float *dist_mat,
    uint32_t n_pts,
    uint32_t p_idx,
    const uint32_t *cand_indices,
    uint32_t n_cands,
    float alpha_factor, /* alpha if dist_mat holds L2, alpha*alpha if L2^2 */
    uint32_t max_out,
    int sort_by_dist,
    uint32_t *out_indices) {
    if (n_cands == 0u || max_out == 0u) return 0u;
    vs_merit_cand_t local_buf[VS_MERIT_REPAIR_MAX_CAND];
    vs_merit_cand_t *work = local_buf;
    int heap_alloc = 0;
    if (n_cands > VS_MERIT_REPAIR_MAX_CAND) {
        work = (vs_merit_cand_t *)malloc((size_t)n_cands * sizeof(vs_merit_cand_t));
        if (!work) return 0u;
        heap_alloc = 1;
    }

    uint32_t m = 0u;
    for (uint32_t i = 0u; i < n_cands; ++i) {
        uint32_t c = cand_indices[i];
        if (c == p_idx || c >= n_pts) continue;
        work[m].slot = c;
        work[m].dist = dist_mat[(size_t)p_idx * (size_t)n_pts + (size_t)c];
        ++m;
    }

    if (sort_by_dist) {
        vs_merit_sort_cands(work, m);
    }

    uint32_t selected = 0u;
    for (uint32_t i = 0u; i < m && selected < max_out; ++i) {
        uint32_t w = work[i].slot;
        int dup = 0;
        for (uint32_t k = 0u; k < selected; ++k) {
            if (out_indices[k] == w) { dup = 1; break; }
        }
        if (dup) continue;

        float d_pw = work[i].dist;
        int occluded = 0;
        for (uint32_t k = 0u; k < selected; ++k) {
            uint32_t u = out_indices[k];
            float d_uw = dist_mat[(size_t)u * (size_t)n_pts + (size_t)w];
            if (d_uw * alpha_factor <= d_pw) {
                occluded = 1;
                break;
            }
        }
        if (!occluded) {
            out_indices[selected++] = w;
        }
    }

    if (heap_alloc) free(work);
    return selected;
}

/* Write pruned slot list into node p's version-stamped adjacency list */
static inline void vs_merit_write_adj(vs_merit_graph_t *idx,
                                      uint32_t p_slot,
                                      const uint32_t *nb_slots,
                                      uint32_t n_nb) {
    vs_merit_edge_t *adj = vs_merit_adj_ptr(idx, p_slot);
    if (n_nb > idx->max_deg) n_nb = idx->max_deg;
    for (uint32_t i = 0u; i < n_nb; ++i) {
        uint32_t v = nb_slots[i];
        adj[i] = vs_merit_edge_pack(idx->version[v], v);
    }
    idx->deg[p_slot] = n_nb;
}

/* =========================================================================
 * Version-Filtered Greedy Beam Search (arXiv:2607.29173 Alg. 1 + Sec. 4.3)
 * ========================================================================= */

static inline uint32_t vs_merit_beam_insert(vs_merit_beam_entry_t *beam,
                                            uint32_t beam_len,
                                            uint32_t beam_cap,
                                            uint32_t slot,
                                            float dist) {
    if (beam_len == beam_cap && dist >= beam[beam_len - 1u].dist) {
        return beam_len;
    }
    uint32_t pos = beam_len;
    if (beam_len < beam_cap) {
        ++beam_len;
    } else {
        pos = beam_len - 1u;
    }
    while (pos > 0u && dist < beam[pos - 1u].dist) {
        beam[pos] = beam[pos - 1u];
        --pos;
    }
    beam[pos].slot     = slot;
    beam[pos].dist     = dist;
    beam[pos].expanded = 0u;
    return beam_len;
}

/* Internal greedy beam search starting from seed_slots[0..n_seeds-1].
 * - Lazily filters & progressively swap-removes stale edges encountered on expansion.
 * - Optionally records all visited live nodes into idx->cand_buf[0..*out_visited-1].
 * - Returns the final beam length in idx->beam_buf[0..beam_len-1]. */
static inline uint32_t vs_merit_greedy_search_seeded(
    vs_merit_graph_t *idx,
    const float *query,
    const uint32_t *seed_slots,
    uint32_t n_seeds,
    uint32_t ef,
    uint32_t exclude_slot,
    int collect_visited,
    uint32_t max_visited,
    uint32_t *out_visited) {
    if (out_visited) *out_visited = 0u;
    if (idx->live_count == 0u || ef == 0u) return 0u;

    if (vs_merit_ensure_scratch(idx, ef, collect_visited ? max_visited : 0u) != VS_MERIT_OK) {
        return 0u;
    }

    uint32_t epoch = vs_merit_next_visit_epoch(idx);
    if (exclude_slot < idx->capacity) {
        idx->visited_stamp[exclude_slot] = epoch;
    }

    vs_merit_beam_entry_t *beam = idx->beam_buf;
    uint32_t beam_len = 0u;
    uint32_t vis_cnt  = 0u;

    for (uint32_t i = 0u; i < n_seeds; ++i) {
        uint32_t s = seed_slots[i];
        if (s >= idx->allocated_slots || !idx->live[s]) continue;
        if (idx->visited_stamp[s] == epoch) continue;
        idx->visited_stamp[s] = epoch;
        float d = vs_merit_l2_sq(query, vs_merit_vec_ptr(idx, s), idx->dim);
        beam_len = vs_merit_beam_insert(beam, beam_len, ef, s, d);
        if (collect_visited && vis_cnt < max_visited) {
            idx->cand_buf[vis_cnt].slot = s;
            idx->cand_buf[vis_cnt].dist = d;
            ++vis_cnt;
        }
    }

    if (beam_len == 0u) return 0u;

    for (;;) {
        /* Find closest unexpanded candidate in beam */
        uint32_t best = beam_len;
        for (uint32_t i = 0u; i < beam_len; ++i) {
            if (!beam[i].expanded) {
                best = i;
                break;
            }
        }
        if (best == beam_len) break;
        beam[best].expanded = 1u;
        uint32_t u = beam[best].slot;

        /* Expand u's adjacency list with lazy stale-edge filtering & O(1) swap compaction */
        vs_merit_edge_t *nb = vs_merit_adj_ptr(idx, u);
        uint32_t d = idx->deg[u];
        uint32_t j = 0u;
        while (j < d) {
            vs_merit_edge_t e = nb[j];
            if (!vs_merit_is_edge_live(idx, e)) {
                /* Progressive O(1) stale-edge swap-remove */
                nb[j] = nb[--d];
                idx->total_stale_filtered += 1u;
                continue;
            }
            uint32_t v = vs_merit_edge_slot(e);
            if (idx->visited_stamp[v] != epoch) {
                idx->visited_stamp[v] = epoch;
                float dist = vs_merit_l2_sq(query, vs_merit_vec_ptr(idx, v), idx->dim);
                beam_len = vs_merit_beam_insert(beam, beam_len, ef, v, dist);
                if (collect_visited && vis_cnt < max_visited) {
                    idx->cand_buf[vis_cnt].slot = v;
                    idx->cand_buf[vis_cnt].dist = dist;
                    ++vis_cnt;
                }
            }
            ++j;
        }
        idx->deg[u] = d;
    }

    if (out_visited) *out_visited = vis_cnt;
    return beam_len;
}

/* Ensure entry_point refers to a live slot whenever live_count > 0 */
static inline void vs_merit_repair_entry_point(vs_merit_graph_t *idx, uint32_t hint_slot) {
    if (idx->live_count == 0u) {
        idx->entry_point = VS_MERIT_INVALID_SLOT;
        return;
    }
    if (idx->entry_point < idx->allocated_slots && idx->live[idx->entry_point]) {
        return;
    }
    if (hint_slot < idx->allocated_slots && idx->live[hint_slot]) {
        idx->entry_point = hint_slot;
        return;
    }
    for (uint32_t s = 0u; s < idx->allocated_slots; ++s) {
        if (idx->live[s]) {
            idx->entry_point = s;
            return;
        }
    }
    idx->entry_point = VS_MERIT_INVALID_SLOT;
}

/* Collect up to max_seeds live entry seeds: entry_point plus deterministically
 * strided live slots across [0, allocated_slots). Eliminates single-cluster
 * local-optima traps in multi-cluster / high-churn dynamic graphs in O(1) time. */
static inline uint32_t vs_merit_collect_entry_seeds(const vs_merit_graph_t *idx,
                                                    uint32_t exclude_slot,
                                                    uint32_t *seeds_out,
                                                    uint32_t max_seeds) {
    uint32_t n = 0u;
    if (idx->live_count == 0u || max_seeds == 0u) return 0u;

    if (idx->entry_point < idx->allocated_slots &&
        idx->live[idx->entry_point] &&
        idx->entry_point != exclude_slot) {
        seeds_out[n++] = idx->entry_point;
    }

    uint32_t alloc = idx->allocated_slots;
    if (alloc <= 1u || n >= max_seeds) return n;

    uint32_t stride = alloc / max_seeds;
    if (stride == 0u) stride = 1u;

    for (uint32_t k = 0u; k < max_seeds && n < max_seeds; ++k) {
        uint32_t start = (k * stride) % alloc;
        /* Probe a short bounded window around start to find a live slot */
        uint32_t probe_lim = stride < 8u ? stride : 8u;
        for (uint32_t off = 0u; off < probe_lim; ++off) {
            uint32_t s = (start + off) % alloc;
            if (s == exclude_slot || !idx->live[s]) continue;
            int dup = 0;
            for (uint32_t j = 0u; j < n; ++j) {
                if (seeds_out[j] == s) { dup = 1; break; }
            }
            if (!dup) {
                seeds_out[n++] = s;
                break;
            }
        }
    }
    return n;
}

/* =========================================================================
 * Public Search API: vs_merit_search
 * ========================================================================= */

static inline int vs_merit_search(vs_merit_graph_t *idx,
                                  const float *query,
                                  uint32_t k,
                                  uint32_t ef_search,
                                  vs_merit_result_t *results_out,
                                  uint32_t *count_out) {
    if (!idx || !query || !count_out) return VS_MERIT_ERR_ARG;
    if (k > 0u && !results_out) return VS_MERIT_ERR_ARG;
    *count_out = 0u;
    if (k == 0u || idx->live_count == 0u) return VS_MERIT_OK;

    vs_merit_repair_entry_point(idx, VS_MERIT_INVALID_SLOT);
    if (idx->entry_point == VS_MERIT_INVALID_SLOT) return VS_MERIT_OK;

    uint32_t ef = ef_search > k ? ef_search : k;
    uint32_t seeds[32];
    uint32_t n_seeds = vs_merit_collect_entry_seeds(idx, VS_MERIT_INVALID_SLOT, seeds, 32u);
    if (n_seeds == 0u) return VS_MERIT_OK;

    uint32_t beam_len = vs_merit_greedy_search_seeded(
        idx, query, seeds, n_seeds, ef, VS_MERIT_INVALID_SLOT, 0, 0u, NULL);

    uint32_t out_n = beam_len < k ? beam_len : k;
    for (uint32_t i = 0u; i < out_n; ++i) {
        uint32_t s = idx->beam_buf[i].slot;
        results_out[i].ext_id  = idx->ext_ids[s];
        results_out[i].slot    = s;
        results_out[i].dist_sq = idx->beam_buf[i].dist;
    }
    *count_out = out_n;
    return VS_MERIT_OK;
}

/* =========================================================================
 * Internal Helpers: Add / Merge Directed Edges with Sorted RobustPrune
 * ========================================================================= */

/* Batch-merge a set of live candidate targets into u's adjacency list with at most
 * ONE sorted RobustPrune call (avoids O(deg^2) repeated pruning per repair edge). */
static inline void vs_merit_merge_edges_and_prune(vs_merit_graph_t *idx,
                                                  uint32_t u,
                                                  const uint32_t *add_slots,
                                                  uint32_t n_add,
                                                  uint32_t deg_limit) {
    if (n_add == 0u || !idx->live[u]) return;

    /* Compact stale edges from u first */
    vs_merit_edge_t *nb = vs_merit_adj_ptr(idx, u);
    uint32_t d = idx->deg[u];
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < d; ++i) {
        if (vs_merit_is_edge_live(idx, nb[i])) {
            nb[out++] = nb[i];
        } else {
            idx->total_stale_filtered += 1u;
        }
    }
    idx->deg[u] = out;

    /* Collect unique new live targets not already present in u's adj list */
    uint32_t uniq_add[VS_MERIT_REPAIR_MAX_CAND + 4u];
    uint32_t n_uniq = 0u;
    uint32_t cap_uniq = (uint32_t)(sizeof(uniq_add) / sizeof(uniq_add[0]));
    for (uint32_t i = 0u; i < n_add && n_uniq < cap_uniq; ++i) {
        uint32_t v = add_slots[i];
        if (v == u || v >= idx->allocated_slots || !idx->live[v]) continue;
        int dup = 0;
        for (uint32_t j = 0u; j < out; ++j) {
            if (vs_merit_edge_slot(nb[j]) == v) { dup = 1; break; }
        }
        if (dup) continue;
        for (uint32_t j = 0u; j < n_uniq; ++j) {
            if (uniq_add[j] == v) { dup = 1; break; }
        }
        if (!dup) uniq_add[n_uniq++] = v;
    }

    if (n_uniq == 0u) return;

    if (out + n_uniq <= deg_limit) {
        for (uint32_t i = 0u; i < n_uniq; ++i) {
            uint32_t v = uniq_add[i];
            nb[out++] = vs_merit_edge_pack(idx->version[v], v);
        }
        idx->deg[u] = out;
        return;
    }

    uint32_t n_cands = out + n_uniq;
    if (vs_merit_ensure_scratch(idx, 0u, n_cands) != VS_MERIT_OK) return;
    vs_merit_cand_t *cands = idx->cand_buf;
    const float *vec_u = vs_merit_vec_ptr(idx, u);
    for (uint32_t i = 0u; i < out; ++i) {
        uint32_t s = vs_merit_edge_slot(nb[i]);
        cands[i].slot = s;
        cands[i].dist = vs_merit_l2_sq(vec_u, vs_merit_vec_ptr(idx, s), idx->dim);
    }
    for (uint32_t i = 0u; i < n_uniq; ++i) {
        uint32_t s = uniq_add[i];
        cands[out + i].slot = s;
        cands[out + i].dist = vs_merit_l2_sq(vec_u, vs_merit_vec_ptr(idx, s), idx->dim);
    }

    uint32_t stack_out[128];
    uint32_t *pruned = stack_out;
    int heap_out = 0;
    if (deg_limit > 128u) {
        pruned = (uint32_t *)malloc((size_t)deg_limit * sizeof(uint32_t));
        if (!pruned) return;
        heap_out = 1;
    }

    uint32_t n_pruned = vs_merit_robust_prune_sorted_slots(
        idx, u, cands, n_cands, idx->alpha, deg_limit, pruned);
    vs_merit_write_adj(idx, u, pruned, n_pruned);

    if (heap_out) free(pruned);
}

static inline void vs_merit_add_edge_and_prune(vs_merit_graph_t *idx,
                                               uint32_t u,
                                               uint32_t v,
                                               uint32_t deg_limit) {
    vs_merit_merge_edges_and_prune(idx, u, &v, 1u, deg_limit);
}

/* =========================================================================
 * Public Insert API: vs_merit_insert (Free-List Slot Reuse + Wrap Safety)
 * ========================================================================= */

static inline int vs_merit_insert(vs_merit_graph_t *idx,
                                  uint64_t ext_id,
                                  const float *vec,
                                  uint32_t *slot_out) {
    if (!idx || !vec) return VS_MERIT_ERR_ARG;

    uint32_t slot = VS_MERIT_INVALID_SLOT;
    int reused = 0;

    if (idx->free_count > 0u) {
        slot = idx->free_ring[idx->free_head];
        /* Version-wrap safety check (arXiv:2607.29173 Sec. 5.2):
         * Before reusing slot, ensure incrementing version[slot] will NOT wrap! */
        if (idx->version[slot] >= idx->max_version) {
            idx->total_wraps_guarded += 1u;
            if (!idx->auto_compact_on_wrap) {
                return VS_MERIT_ERR_VERSION_WRAP;
            }
            /* Scrub ALL stale edges across the entire graph. Since slot is currently
             * dead (live[slot] == 0), ZERO edges in the graph can reference slot after
             * compaction, so resetting version[slot] to 0 before bumping to 1 is 100%
             * ABA-safe! */
            vs_merit_compact_all(idx);
            idx->version[slot] = 0u;
        }
        idx->free_head = (idx->free_head + 1u) % idx->capacity;
        idx->free_count -= 1u;
        reused = 1;
    } else {
        if (idx->allocated_slots >= idx->capacity) {
            int rc = vs_merit_grow_capacity(idx);
            if (rc != VS_MERIT_OK) return rc;
        }
        slot = idx->allocated_slots++;
        idx->version[slot] = 0u;
    }

    /* Bump monotonic version to next odd (live) generation */
    idx->version[slot] += 1u;
    if ((idx->version[slot] & 1u) == 0u) {
        idx->version[slot] += 1u;
    }
    idx->live[slot]    = 1u;
    idx->ext_ids[slot] = ext_id;
    idx->deg[slot]     = 0u;
    memcpy(idx->vectors + (size_t)slot * (size_t)idx->dim, vec, (size_t)idx->dim * sizeof(float));

    idx->live_count += 1u;
    idx->total_inserts += 1u;
    if (reused) idx->total_slot_reuses += 1u;
    if (slot_out) *slot_out = slot;

    if (idx->live_count == 1u) {
        idx->entry_point = slot;
        return VS_MERIT_OK;
    }

    vs_merit_repair_entry_point(idx, slot);
    uint32_t deg_lim = idx->active_max_deg;
    uint32_t max_vis = idx->ef_construction * 4u + deg_lim;
    uint32_t n_vis   = 0u;
    uint32_t seeds[32];
    uint32_t n_seeds = vs_merit_collect_entry_seeds(idx, slot, seeds, 32u);

    (void)vs_merit_greedy_search_seeded(
        idx, vec, seeds, n_seeds, idx->ef_construction, slot, 1, max_vis, &n_vis);

    if (n_vis == 0u) {
        /* Fallback: connect directly to entry point if distinct */
        uint32_t ep = idx->entry_point;
        if (ep != slot && ep < idx->allocated_slots && idx->live[ep]) {
            vs_merit_add_edge_and_prune(idx, slot, ep, deg_lim);
            vs_merit_add_edge_and_prune(idx, ep, slot, deg_lim);
        }
        return VS_MERIT_OK;
    }

    uint32_t stack_nb[128];
    uint32_t *new_nb = stack_nb;
    int heap_nb = 0;
    if (deg_lim > 128u) {
        new_nb = (uint32_t *)malloc((size_t)deg_lim * sizeof(uint32_t));
        if (!new_nb) return VS_MERIT_ERR_OOM;
        heap_nb = 1;
    }

    /* Sorted RobustPrune for outgoing edges of newly inserted slot */
    uint32_t n_sel = vs_merit_robust_prune_sorted_slots(
        idx, slot, idx->cand_buf, n_vis, idx->alpha, deg_lim, new_nb);
    vs_merit_write_adj(idx, slot, new_nb, n_sel);

    /* Add reverse edges (nb -> slot) using sorted RobustPrune when over degree cap */
    for (uint32_t i = 0u; i < n_sel; ++i) {
        vs_merit_add_edge_and_prune(idx, new_nb[i], slot, deg_lim);
    }

    if (heap_nb) free(new_nb);
    return VS_MERIT_OK;
}

/* =========================================================================
 * MERIT In-Place Deletion with Scoped Prim-MST + alpha-RNG Local Repair
 * (arXiv:2607.29173 Algorithm 2 & Algorithm 3)
 * ========================================================================= */

/* Check whether u's adjacency list currently references (old_ver, target_slot);
 * if found, swap-remove it immediately and return 1. */
static inline int vs_merit_scrub_edge_to(vs_merit_graph_t *idx,
                                         uint32_t u,
                                         uint32_t target_slot,
                                         uint32_t old_ver) {
    vs_merit_edge_t target_edge = vs_merit_edge_pack(old_ver, target_slot);
    vs_merit_edge_t *nb = vs_merit_adj_ptr(idx, u);
    uint32_t d = idx->deg[u];
    int found = 0;
    uint32_t j = 0u;
    while (j < d) {
        if (nb[j] == target_edge || vs_merit_edge_slot(nb[j]) == target_slot) {
            nb[j] = nb[--d];
            idx->total_stale_filtered += 1u;
            found = 1;
            continue;
        }
        ++j;
    }
    idx->deg[u] = d;
    return found;
}

static inline int vs_merit_delete(vs_merit_graph_t *idx, uint32_t slot) {
    if (!idx) return VS_MERIT_ERR_ARG;
    if (slot >= idx->allocated_slots || !idx->live[slot]) {
        return VS_MERIT_ERR_NOT_FOUND;
    }

    uint32_t old_ver = idx->version[slot];
    uint32_t deg_lim = idx->active_max_deg;

    /* Step 1: Snapshot live out-neighbors of v_d before invalidation */
    uint32_t out_nb[VS_MERIT_REPAIR_MAX_CAND];
    uint32_t n_out = 0u;
    {
        vs_merit_edge_t *nb = vs_merit_adj_ptr(idx, slot);
        uint32_t d = idx->deg[slot];
        for (uint32_t i = 0u; i < d && n_out < VS_MERIT_REPAIR_MAX_CAND; ++i) {
            if (vs_merit_is_edge_live(idx, nb[i])) {
                uint32_t s = vs_merit_edge_slot(nb[i]);
                if (s != slot) out_nb[n_out++] = s;
            }
        }
    }

    /* Step 2: Logical invalidation (MERIT Alg. 2) — atomic live=0 & version++ */
    idx->live[slot] = 0u;
    idx->version[slot] = old_ver + 1u; /* odd -> even (deleted) */
    idx->deg[slot] = 0u;
    idx->live_count -= 1u;
    idx->total_deletes += 1u;

    /* Reassign entry point immediately if we just deleted it */
    if (idx->entry_point == slot) {
        idx->entry_point = VS_MERIT_INVALID_SLOT;
        vs_merit_repair_entry_point(idx, n_out > 0u ? out_nb[0] : VS_MERIT_INVALID_SLOT);
    }

    /* Step 3: Local candidate recovery C (live out-neighbors + recovered in-neighbors) */
    if (idx->live_count >= 2u && n_out > 0u) {
        uint32_t c_slots[VS_MERIT_REPAIR_MAX_CAND];
        uint8_t  c_is_in[VS_MERIT_REPAIR_MAX_CAND];
        uint32_t n_c = 0u;

        uint32_t cap_c = deg_lim < VS_MERIT_REPAIR_MAX_CAND ? deg_lim : VS_MERIT_REPAIR_MAX_CAND;
        if (cap_c < 8u) cap_c = 8u;
        if (cap_c > VS_MERIT_REPAIR_MAX_CAND) cap_c = VS_MERIT_REPAIR_MAX_CAND;

        /* 3a: Epoch-deduplicated 1-hop live out-neighbors of v_d + scrub back-edges */
        uint32_t ep_scan = vs_merit_next_visit_epoch(idx);
        idx->visited_stamp[slot] = ep_scan;

        for (uint32_t i = 0u; i < n_out && n_c < cap_c; ++i) {
            uint32_t u = out_nb[i];
            if (idx->visited_stamp[u] == ep_scan) continue;
            idx->visited_stamp[u] = ep_scan;
            c_slots[n_c] = u;
            c_is_in[n_c] = (uint8_t)vs_merit_scrub_edge_to(idx, u, slot, old_ver);
            ++n_c;
        }

        /* 3b: Epoch-deduplicated 2-hop scan for additional live in-neighbors of v_d */
        uint32_t hop1_lim = n_out < 12u ? n_out : 12u;
        for (uint32_t i = 0u; i < hop1_lim && n_c < cap_c; ++i) {
            uint32_t w = out_nb[i];
            const vs_merit_edge_t *wnb = vs_merit_adj_cptr(idx, w);
            uint32_t wd = idx->deg[w];
            for (uint32_t j = 0u; j < wd && n_c < cap_c; ++j) {
                if (!vs_merit_is_edge_live(idx, wnb[j])) continue;
                uint32_t u = vs_merit_edge_slot(wnb[j]);
                if (idx->visited_stamp[u] == ep_scan) continue;
                idx->visited_stamp[u] = ep_scan;
                if (vs_merit_scrub_edge_to(idx, u, slot, old_ver)) {
                    c_slots[n_c] = u;
                    c_is_in[n_c] = 1u;
                    ++n_c;
                }
            }
        }

        /* 3c: Short local beam search ONLY if 1/2-hop recovery yielded few candidates */
        if (idx->ef_delete > 0u && n_c < 8u && n_c < cap_c) {
            const float *vec_vd = vs_merit_vec_ptr(idx, slot);
            uint32_t beam_len = vs_merit_greedy_search_seeded(
                idx, vec_vd, out_nb, n_out, idx->ef_delete, slot, 0, 0u, NULL);
            for (uint32_t i = 0u; i < beam_len && n_c < cap_c; ++i) {
                uint32_t u = idx->beam_buf[i].slot;
                if (!idx->live[u] || u == slot) continue;
                int dup = 0;
                for (uint32_t k = 0u; k < n_c; ++k) {
                    if (c_slots[k] == u) { dup = 1; break; }
                }
                if (dup) continue;
                int has_edge = vs_merit_scrub_edge_to(idx, u, slot, old_ver);
                if (has_edge || n_c < 8u) {
                    c_slots[n_c] = u;
                    c_is_in[n_c] = (uint8_t)has_edge;
                    ++n_c;
                }
            }
        }

        /* Step 4: MERIT Alg. 3 Local Repair on C:
         *   4a. Pairwise squared L2 distance matrix D_C on C (size n_c x n_c).
         *   4b. Prim MST backbone T on C (guarantees connectivity via Toussaint's Thm).
         *   4c. Scoped sorted alpha-RNG pruning strictly within C (Formalization Note 1:
         *       external nodes z notin C cannot occlude C-MST backbone edges!).
         *   4d. Batched single-prune merge into ambient graph (one RobustPrune per node). */
        if (n_c >= 2u) {
            float dmat[VS_MERIT_REPAIR_MAX_CAND * VS_MERIT_REPAIR_MAX_CAND];
            for (uint32_t i = 0u; i < n_c; ++i) {
                dmat[(size_t)i * n_c + i] = 0.0f;
                const float *vi = vs_merit_vec_ptr(idx, c_slots[i]);
                for (uint32_t j = i + 1u; j < n_c; ++j) {
                    float d = vs_merit_l2_sq(vi, vs_merit_vec_ptr(idx, c_slots[j]), idx->dim);
                    dmat[(size_t)i * n_c + j] = d;
                    dmat[(size_t)j * n_c + i] = d;
                }
            }

            /* Prim's MST on C */
            uint8_t  in_mst[VS_MERIT_REPAIR_MAX_CAND];
            float    min_w[VS_MERIT_REPAIR_MAX_CAND];
            uint32_t parent[VS_MERIT_REPAIR_MAX_CAND];
            for (uint32_t i = 0u; i < n_c; ++i) {
                in_mst[i] = 0u;
                min_w[i]  = FLT_MAX;
                parent[i] = 0u;
            }
            min_w[0] = 0.0f;
            for (uint32_t step = 0u; step < n_c; ++step) {
                uint32_t u = n_c;
                float best = FLT_MAX;
                for (uint32_t i = 0u; i < n_c; ++i) {
                    if (!in_mst[i] && min_w[i] <= best) {
                        best = min_w[i];
                        u = i;
                    }
                }
                if (u == n_c) break;
                in_mst[u] = 1u;
                for (uint32_t v = 0u; v < n_c; ++v) {
                    if (!in_mst[v]) {
                        float w = dmat[(size_t)u * n_c + v];
                        if (w < min_w[v]) {
                            min_w[v]  = w;
                            parent[v] = u;
                        }
                    }
                }
            }

            /* 4c+4d: For each node i in C, batch its MST backbone neighbors plus
             * scoped sorted alpha-RNG repair neighbors (for orphaned in-neighbors)
             * into a single merge-and-prune call! */
            uint32_t all_idx[VS_MERIT_REPAIR_MAX_CAND];
            for (uint32_t i = 0u; i < n_c; ++i) all_idx[i] = i;

            uint32_t repair_cap = deg_lim < 6u ? deg_lim : 6u;
            float alpha_sq = idx->alpha * idx->alpha;

            for (uint32_t i = 0u; i < n_c; ++i) {
                uint32_t batch[VS_MERIT_REPAIR_MAX_CAND];
                uint32_t nb_cnt = 0u;

                /* Collect incident MST backbone edges of i */
                if (i > 0u) {
                    batch[nb_cnt++] = c_slots[parent[i]];
                }
                for (uint32_t j = 1u; j < n_c && nb_cnt < VS_MERIT_REPAIR_MAX_CAND; ++j) {
                    if (parent[j] == i) {
                        batch[nb_cnt++] = c_slots[j];
                    }
                }

                /* Add scoped sorted alpha-RNG bypasses for orphaned in-neighbors */
                if (c_is_in[i] || idx->deg[c_slots[i]] < (deg_lim / 2u)) {
                    uint32_t local_out[VS_MERIT_REPAIR_MAX_CAND];
                    uint32_t n_rep = vs_merit_robust_prune_matrix(
                        dmat, n_c, i, all_idx, n_c, alpha_sq, repair_cap, 1, local_out);
                    for (uint32_t r = 0u; r < n_rep && nb_cnt < VS_MERIT_REPAIR_MAX_CAND; ++r) {
                        batch[nb_cnt++] = c_slots[local_out[r]];
                    }
                }

                if (nb_cnt > 0u) {
                    vs_merit_merge_edges_and_prune(idx, c_slots[i], batch, nb_cnt, deg_lim);
                }
            }
        }
    }

    /* Step 5: Push freed slot into FIFO free-list ring for balanced reuse */
    idx->free_ring[idx->free_tail] = slot;
    idx->free_tail = (idx->free_tail + 1u) % idx->capacity;
    idx->free_count += 1u;
    return VS_MERIT_OK;
}

/* =========================================================================
 * Prune, Don't Rebuild: In-Place alpha-Reachable Graph Tuning (arXiv:2602.08097)
 *
 * Retunes graph sparsity / recall-latency operating point IN-PLACE by running
 * distance-sorted RobustPrune(p, live_N_out(p), new_alpha, target_max_deg) on
 * every live vertex p, without performing any search or rebuilding the index.
 * ========================================================================= */

static inline int vs_merit_prune_alpha(vs_merit_graph_t *idx,
                                       float new_alpha,
                                       uint32_t new_max_deg,
                                       vs_merit_prune_stats_t *stats_out) {
    if (!idx) return VS_MERIT_ERR_ARG;
    if (!(new_alpha >= 1.0f)) return VS_MERIT_ERR_ARG;
    if (new_max_deg > idx->max_deg) return VS_MERIT_ERR_ARG;

    uint32_t target_deg = (new_max_deg == 0u) ? idx->active_max_deg : new_max_deg;
    if (target_deg == 0u) return VS_MERIT_ERR_ARG;

    if (vs_merit_ensure_scratch(idx, 0u, idx->max_deg) != VS_MERIT_OK) {
        return VS_MERIT_ERR_OOM;
    }

    uint32_t stack_out[128];
    uint32_t *pruned = stack_out;
    int heap_out = 0;
    if (target_deg > 128u) {
        pruned = (uint32_t *)malloc((size_t)target_deg * sizeof(uint32_t));
        if (!pruned) return VS_MERIT_ERR_OOM;
        heap_out = 1;
    }

    vs_merit_prune_stats_t st;
    memset(&st, 0, sizeof(st));

    vs_merit_cand_t *cands = idx->cand_buf;

    for (uint32_t p = 0u; p < idx->allocated_slots; ++p) {
        if (!idx->live[p]) continue;
        st.live_nodes += 1u;

        vs_merit_edge_t *nb = vs_merit_adj_ptr(idx, p);
        uint32_t d = idx->deg[p];
        const float *vec_p = vs_merit_vec_ptr(idx, p);
        uint32_t n_live = 0u;

        for (uint32_t i = 0u; i < d; ++i) {
            if (!vs_merit_is_edge_live(idx, nb[i])) {
                st.stale_scrubbed += 1u;
                idx->total_stale_filtered += 1u;
                continue;
            }
            uint32_t v = vs_merit_edge_slot(nb[i]);
            if (v == p) continue;
            cands[n_live].slot = v;
            cands[n_live].dist = vs_merit_l2_sq(vec_p, vs_merit_vec_ptr(idx, v), idx->dim);
            ++n_live;
        }

        st.edges_before += (uint64_t)n_live;
        uint32_t n_kept = vs_merit_robust_prune_sorted_slots(
            idx, p, cands, n_live, new_alpha, target_deg, pruned);
        vs_merit_write_adj(idx, p, pruned, n_kept);
        st.edges_after += (uint64_t)n_kept;
    }

    idx->alpha          = new_alpha;
    idx->active_max_deg = target_deg;

    if (heap_out) free(pruned);
    if (stats_out) *stats_out = st;
    return VS_MERIT_OK;
}

/* =========================================================================
 * Inspection Helpers
 * ========================================================================= */

static inline uint32_t vs_merit_live_count(const vs_merit_graph_t *idx) {
    return idx ? idx->live_count : 0u;
}

static inline int vs_merit_is_slot_live(const vs_merit_graph_t *idx, uint32_t slot) {
    return idx && (slot < idx->allocated_slots) && (idx->live[slot] != 0u);
}

/* Return generation-tagged 64-bit external handle for a live slot, or VS_MERIT_INVALID_HANDLE. */
static inline vs_merit_handle_t vs_merit_slot_handle(const vs_merit_graph_t *idx, uint32_t slot) {
    if (!vs_merit_is_slot_live(idx, slot)) return VS_MERIT_INVALID_HANDLE;
    return vs_merit_make_handle(slot, idx->version[slot]);
}

/* Check whether a 64-bit generation-tagged handle currently refers to a live slot of the exact same generation. */
static inline int vs_merit_is_handle_live(const vs_merit_graph_t *idx, vs_merit_handle_t h) {
    if (!idx || h == VS_MERIT_INVALID_HANDLE) return 0;
    uint32_t slot = vs_merit_handle_slot(h);
    uint32_t ver  = vs_merit_handle_version(h);
    return (slot < idx->allocated_slots) && (idx->live[slot] != 0u) && (idx->version[slot] == ver);
}

/* Generation-safe deletion: rejects stale, already-deleted, or slot-reused handles
 * with VS_MERIT_ERR_STALE_HANDLE instead of deleting a newer occupant of the same slot. */
static inline int vs_merit_delete_handle(vs_merit_graph_t *idx, vs_merit_handle_t h) {
    if (!idx) return VS_MERIT_ERR_ARG;
    if (h == VS_MERIT_INVALID_HANDLE) return VS_MERIT_ERR_STALE_HANDLE;
    uint32_t slot = vs_merit_handle_slot(h);
    uint32_t ver  = vs_merit_handle_version(h);
    if (slot >= idx->allocated_slots || !idx->live[slot] || idx->version[slot] != ver) {
        return VS_MERIT_ERR_STALE_HANDLE;
    }
    return vs_merit_delete(idx, slot);
}

static inline uint64_t vs_merit_total_live_edges(const vs_merit_graph_t *idx) {
    if (!idx) return 0u;
    uint64_t total = 0u;
    for (uint32_t s = 0u; s < idx->allocated_slots; ++s) {
        if (!idx->live[s]) continue;
        const vs_merit_edge_t *nb = vs_merit_adj_cptr(idx, s);
        uint32_t d = idx->deg[s];
        for (uint32_t i = 0u; i < d; ++i) {
            if (vs_merit_is_edge_live(idx, nb[i])) ++total;
        }
    }
    return total;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_MERIT_GRAPH_H */
