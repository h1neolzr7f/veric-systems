/*
 * vs_s3fifo_stream.h — Single-Header C99+AVX2 Implementation of S3-FIFO Cache,
 *                      Bounded Power-of-Two Ring Stream, and Columnar DoD+ZigZag+LEB128 Codec.
 *
 * Integrated from verified-s3fifo-veristream-c99 (Wave 2 Egg 19).
 *
 * Key Verified Components:
 *   1. vs_s3fifo_cache_t / vs_lru_cache_t: O(1) hash-indexed S3-FIFO (10% Small,
 *      90% Main, 90% Ghost, 2-bit saturating freq) with backward-shift open addressing
 *      (zero tombstone accumulation) and fair O(1) LRU baseline.
 *   2. vs_ring_stream_t: Bounded power-of-two ring buffer supporting both
 *      VS_RING_MODE_BACKPRESSURE (zero-drop) and VS_RING_MODE_DROP_OLDEST (non-blocking)
 *      with exact conservation invariants (pushed == popped + dropped + len).
 *   3. vs_dod_varint_encode_i64 / vs_dod_varint_decode_i64: Bit-exact Delta-of-Delta
 *      + ZigZag + LEB128 columnar int64 codec with strict bounds/corruption checks
 *      and optional AVX2 batch residual computation.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_S3FIFO_STREAM_H
#define VERIC_SYSTEMS_S3FIFO_STREAM_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VS_S3RC_LIKELY(x)   __builtin_expect(!!(x), 1)
#define VS_S3RC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define VS_S3RC_LIKELY(x)   (x)
#define VS_S3RC_UNLIKELY(x) (x)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Typed Status Codes
 * ========================================================================= */

typedef enum vs_s3rc_status {
    VS_S3RC_OK                 =  0,
    VS_S3RC_ERR_NULL           = -1,
    VS_S3RC_ERR_INVALID_ARG    = -2,
    VS_S3RC_ERR_NOMEM          = -3,
    VS_S3RC_ERR_FULL           = -4,
    VS_S3RC_ERR_EMPTY          = -5,
    VS_S3RC_ERR_BUF_TOO_SMALL  = -6,
    VS_S3RC_ERR_CORRUPT_VARINT = -7,
    VS_S3RC_ERR_OVERFLOW       = -8
} vs_s3rc_status_t;

#define VS_S3RC_NONE_IDX 0xFFFFFFFFU

/* =========================================================================
 * Internal Open-Addressing Backward-Shift Hash Table (Zero Tombstones)
 * ========================================================================= */

typedef struct vs_s3rc_ht_slot {
    uint64_t key;
    uint32_t val;
    uint8_t  used;
} vs_s3rc_ht_slot_t;

typedef struct vs_s3rc_ht {
    vs_s3rc_ht_slot_t *slots;
    size_t             cap;   /* power of two */
    size_t             mask;
    size_t             len;
} vs_s3rc_ht_t;

static inline uint64_t vs_s3rc_hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline size_t vs_s3rc_next_pow2(size_t n) {
    if (n <= 8U) return 8U;
    size_t p = 1U;
    while (p < n) {
        if (p > (SIZE_MAX >> 1)) return 0U;
        p <<= 1;
    }
    return p;
}

static inline vs_s3rc_status_t vs_s3rc_ht_init(vs_s3rc_ht_t *ht, size_t expected_max) {
    memset(ht, 0, sizeof(*ht));
    if (expected_max > (SIZE_MAX / 4U)) return VS_S3RC_ERR_OVERFLOW;
    /* Keep <= 50% load without rounding power-of-two capacities up by 2x
     * (e.g., 4096 -> 8192 slots = 128 KiB L2-resident instead of 16384 = 256 KiB). */
    size_t cap = vs_s3rc_next_pow2(expected_max * 2U);
    if (cap == 0U || cap > (SIZE_MAX / sizeof(vs_s3rc_ht_slot_t))) return VS_S3RC_ERR_OVERFLOW;
    ht->slots = (vs_s3rc_ht_slot_t *)calloc(cap, sizeof(vs_s3rc_ht_slot_t));
    if (!ht->slots) return VS_S3RC_ERR_NOMEM;
    ht->cap  = cap;
    ht->mask = cap - 1U;
    ht->len  = 0U;
    return VS_S3RC_OK;
}

static inline void vs_s3rc_ht_free(vs_s3rc_ht_t *ht) {
    free(ht->slots);
    memset(ht, 0, sizeof(*ht));
}

static inline int vs_s3rc_ht_find_h(
    const vs_s3rc_ht_t *ht, uint64_t key, uint64_t h, uint32_t *out_val
) {
    const size_t mask = ht->mask;
    const vs_s3rc_ht_slot_t *slots = ht->slots;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0U; step < ht->cap; ++step) {
        const vs_s3rc_ht_slot_t *s = &slots[idx];
        if (!s->used) return 0;
        if (s->key == key) {
            if (out_val) *out_val = s->val;
            return 1;
        }
        idx = (idx + 1U) & mask;
    }
    return 0;
}

static inline int vs_s3rc_ht_find(const vs_s3rc_ht_t *ht, uint64_t key, uint32_t *out_val) {
    return vs_s3rc_ht_find_h(ht, key, vs_s3rc_hash64(key), out_val);
}

static inline int vs_s3rc_ht_insert_h(
    vs_s3rc_ht_t *ht, uint64_t key, uint64_t h, uint32_t val
) {
    const size_t mask = ht->mask;
    vs_s3rc_ht_slot_t *slots = ht->slots;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0U; step < ht->cap; ++step) {
        vs_s3rc_ht_slot_t *s = &slots[idx];
        if (!s->used) {
            s->key  = key;
            s->val  = val;
            s->used = 1U;
            ht->len++;
            return 1;
        }
        if (s->key == key) {
            s->val = val;
            return 0;
        }
        idx = (idx + 1U) & mask;
    }
    return -1;
}

static inline int vs_s3rc_ht_insert(vs_s3rc_ht_t *ht, uint64_t key, uint32_t val) {
    return vs_s3rc_ht_insert_h(ht, key, vs_s3rc_hash64(key), val);
}

static inline void vs_s3rc_ht_erase_at(vs_s3rc_ht_t *ht, size_t hole) {
    const size_t mask = ht->mask;
    vs_s3rc_ht_slot_t *slots = ht->slots;
    size_t cur = (hole + 1U) & mask;
    while (slots[cur].used) {
        size_t home      = (size_t)vs_s3rc_hash64(slots[cur].key) & mask;
        size_t dist_cur  = (cur  - home) & mask;
        size_t dist_hole = (hole - home) & mask;
        if (dist_hole < dist_cur) {
            slots[hole] = slots[cur];
            hole = cur;
        }
        cur = (cur + 1U) & mask;
    }
    slots[hole].used = 0U;
    ht->len--;
}

static inline int vs_s3rc_ht_delete_h(vs_s3rc_ht_t *ht, uint64_t key, uint64_t h) {
    const size_t mask = ht->mask;
    const vs_s3rc_ht_slot_t *slots = ht->slots;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0U; step < ht->cap; ++step) {
        if (!slots[idx].used) return 0;
        if (slots[idx].key == key) {
            vs_s3rc_ht_erase_at(ht, idx);
            return 1;
        }
        idx = (idx + 1U) & mask;
    }
    return 0;
}

static inline int vs_s3rc_ht_delete(vs_s3rc_ht_t *ht, uint64_t key) {
    return vs_s3rc_ht_delete_h(ht, key, vs_s3rc_hash64(key));
}

/* Single-probe conditional delete: erases key iff present AND val == expected_val. */
static inline int vs_s3rc_ht_delete_if_val_h(
    vs_s3rc_ht_t *ht, uint64_t key, uint64_t h, uint32_t expected_val
) {
    const size_t mask = ht->mask;
    const vs_s3rc_ht_slot_t *slots = ht->slots;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0U; step < ht->cap; ++step) {
        if (!slots[idx].used) return 0;
        if (slots[idx].key == key) {
            if (slots[idx].val == expected_val) {
                vs_s3rc_ht_erase_at(ht, idx);
                return 1;
            }
            return 0;
        }
        idx = (idx + 1U) & mask;
    }
    return 0;
}

/* =========================================================================
 * 1. S3-FIFO Cache & Fair O(1) LRU Baseline
 * ========================================================================= */

typedef struct vs_s3fifo_node {
    uint64_t key;
    uint64_t val;
    uint8_t  freq;
    uint8_t  in_main;
} vs_s3fifo_node_t;

typedef struct vs_s3fifo_cache {
    size_t            cap_total;
    size_t            cap_s;
    size_t            cap_m;
    size_t            cap_g;

    vs_s3fifo_node_t *nodes;
    uint32_t         *free_stack;
    size_t            free_top;

    uint32_t         *s_ring;
    size_t            s_head;
    size_t            s_tail;
    size_t            s_len;

    uint32_t         *m_ring;
    size_t            m_head;
    size_t            m_tail;
    size_t            m_len;

    uint64_t         *g_ring;
    size_t            g_head;
    size_t            g_tail;
    size_t            g_len;

    vs_s3rc_ht_t      live_ht;
    vs_s3rc_ht_t      ghost_ht;

    uint64_t          hits;
    uint64_t          misses;
    uint64_t          ghost_hits;
    uint64_t          evictions;
} vs_s3fifo_cache_t;

static inline void vs_s3fifo_free(vs_s3fifo_cache_t *c) {
    if (!c) return;
    free(c->nodes);
    free(c->free_stack);
    free(c->s_ring);
    free(c->m_ring);
    free(c->g_ring);
    vs_s3rc_ht_free(&c->live_ht);
    vs_s3rc_ht_free(&c->ghost_ht);
    memset(c, 0, sizeof(*c));
}

static inline vs_s3rc_status_t vs_s3fifo_init(vs_s3fifo_cache_t *c, size_t capacity) {
    if (!c) return VS_S3RC_ERR_NULL;
    memset(c, 0, sizeof(*c));
    if (capacity < 2U || capacity > (size_t)0x3FFFFFFFU) return VS_S3RC_ERR_INVALID_ARG;

    size_t cap_s = capacity / 10U;
    if (cap_s < 1U) cap_s = 1U;
    size_t cap_m = capacity - cap_s;
    size_t cap_g = cap_m;

    c->cap_total = capacity;
    c->cap_s     = cap_s;
    c->cap_m     = cap_m;
    c->cap_g     = cap_g;

    if (capacity > (SIZE_MAX / sizeof(vs_s3fifo_node_t))) return VS_S3RC_ERR_OVERFLOW;

    c->nodes      = (vs_s3fifo_node_t *)calloc(capacity, sizeof(vs_s3fifo_node_t));
    c->free_stack = (uint32_t *)malloc(capacity * sizeof(uint32_t));
    c->s_ring     = (uint32_t *)malloc(cap_s * sizeof(uint32_t));
    c->m_ring     = (uint32_t *)malloc(cap_m * sizeof(uint32_t));
    c->g_ring     = (uint64_t *)malloc(cap_g * sizeof(uint64_t));

    if (!c->nodes || !c->free_stack || !c->s_ring || !c->m_ring || !c->g_ring) {
        vs_s3fifo_free(c);
        return VS_S3RC_ERR_NOMEM;
    }

    vs_s3rc_status_t st1 = vs_s3rc_ht_init(&c->live_ht, capacity);
    vs_s3rc_status_t st2 = vs_s3rc_ht_init(&c->ghost_ht, cap_g);
    if (st1 != VS_S3RC_OK || st2 != VS_S3RC_OK) {
        vs_s3fifo_free(c);
        return (st1 != VS_S3RC_OK) ? st1 : st2;
    }

    for (size_t i = 0U; i < capacity; ++i) {
        c->free_stack[i] = (uint32_t)(capacity - 1U - i);
    }
    c->free_top = capacity;
    return VS_S3RC_OK;
}

static inline void vs_s3fifo_push_ghost_h(vs_s3fifo_cache_t *c, uint64_t key, uint64_t key_h) {
    if (c->g_len == c->cap_g) {
        uint32_t old_pos = (uint32_t)c->g_head;
        uint64_t oldest  = c->g_ring[old_pos];
        c->g_head++;
        if (VS_S3RC_UNLIKELY(c->g_head == c->cap_g)) c->g_head = 0U;
        c->g_len--;
        (void)vs_s3rc_ht_delete_if_val_h(&c->ghost_ht, oldest, vs_s3rc_hash64(oldest), old_pos);
    }
    uint32_t pos = (uint32_t)c->g_tail;
    c->g_ring[c->g_tail] = key;
    c->g_tail++;
    if (VS_S3RC_UNLIKELY(c->g_tail == c->cap_g)) c->g_tail = 0U;
    c->g_len++;
    (void)vs_s3rc_ht_insert_h(&c->ghost_ht, key, key_h, pos);
}

static inline void vs_s3fifo_push_ghost(vs_s3fifo_cache_t *c, uint64_t key) {
    vs_s3fifo_push_ghost_h(c, key, vs_s3rc_hash64(key));
}

static inline uint32_t vs_s3fifo_evict_main_one(vs_s3fifo_cache_t *c) {
    for (;;) {
        uint32_t idx = c->m_ring[c->m_head];
        c->m_head++;
        if (VS_S3RC_UNLIKELY(c->m_head == c->cap_m)) c->m_head = 0U;
        c->m_len--;

        if (c->nodes[idx].freq > 0U) {
            c->nodes[idx].freq--;
            c->m_ring[c->m_tail] = idx;
            c->m_tail++;
            if (VS_S3RC_UNLIKELY(c->m_tail == c->cap_m)) c->m_tail = 0U;
            c->m_len++;
        } else {
            (void)vs_s3rc_ht_delete(&c->live_ht, c->nodes[idx].key);
            c->evictions++;
            return idx;
        }
    }
}

static inline void vs_s3fifo_push_main_idx(vs_s3fifo_cache_t *c, uint32_t idx) {
    if (c->m_len == c->cap_m) {
        uint32_t evicted_idx = vs_s3fifo_evict_main_one(c);
        c->free_stack[c->free_top++] = evicted_idx;
    }
    c->nodes[idx].freq    = 0U;
    c->nodes[idx].in_main = 1U;
    c->m_ring[c->m_tail]  = idx;
    c->m_tail++;
    if (VS_S3RC_UNLIKELY(c->m_tail == c->cap_m)) c->m_tail = 0U;
    c->m_len++;
}

static inline void vs_s3fifo_evict_small_one(vs_s3fifo_cache_t *c) {
    uint32_t idx = c->s_ring[c->s_head];
    c->s_head++;
    if (VS_S3RC_UNLIKELY(c->s_head == c->cap_s)) c->s_head = 0U;
    c->s_len--;

    if (c->nodes[idx].freq > 0U) {
        vs_s3fifo_push_main_idx(c, idx);
    } else {
        uint64_t ev_key = c->nodes[idx].key;
        uint64_t ev_h   = vs_s3rc_hash64(ev_key);
        (void)vs_s3rc_ht_delete_h(&c->live_ht, ev_key, ev_h);
        c->evictions++;
        vs_s3fifo_push_ghost_h(c, ev_key, ev_h);
        c->free_stack[c->free_top++] = idx;
    }
}

static inline vs_s3rc_status_t vs_s3fifo_get(
    vs_s3fifo_cache_t *c, uint64_t key, uint64_t *out_val, int *out_hit
) {
    if (VS_S3RC_UNLIKELY(!c || !c->nodes)) return VS_S3RC_ERR_NULL;
    uint32_t idx = 0U;
    if (VS_S3RC_LIKELY(vs_s3rc_ht_find(&c->live_ht, key, &idx))) {
        if (c->nodes[idx].freq < 3U) c->nodes[idx].freq++;
        c->hits++;
        if (out_val) *out_val = c->nodes[idx].val;
        if (out_hit) *out_hit = 1;
        return VS_S3RC_OK;
    }
    if (out_hit) *out_hit = 0;
    return VS_S3RC_OK;
}

static inline vs_s3rc_status_t vs_s3fifo_access(
    vs_s3fifo_cache_t *c, uint64_t key, uint64_t val, uint64_t *out_val, int *out_hit
) {
    if (VS_S3RC_UNLIKELY(!c || !c->nodes)) return VS_S3RC_ERR_NULL;

    const uint64_t key_h = vs_s3rc_hash64(key);
    uint32_t idx = 0U;
    if (VS_S3RC_LIKELY(vs_s3rc_ht_find_h(&c->live_ht, key, key_h, &idx))) {
        if (c->nodes[idx].freq < 3U) c->nodes[idx].freq++;
        c->hits++;
        if (out_val) *out_val = c->nodes[idx].val;
        if (out_hit) *out_hit = 1;
        return VS_S3RC_OK;
    }

    c->misses++;
    if (out_hit) *out_hit = 0;
    if (out_val) *out_val = val;

    if (vs_s3rc_ht_delete_h(&c->ghost_ht, key, key_h)) {
        c->ghost_hits++;
        if (c->m_len == c->cap_m) {
            uint32_t ev = vs_s3fifo_evict_main_one(c);
            c->free_stack[c->free_top++] = ev;
        }
        uint32_t nidx = c->free_stack[--c->free_top];
        c->nodes[nidx].key     = key;
        c->nodes[nidx].val     = val;
        c->nodes[nidx].freq    = 0U;
        c->nodes[nidx].in_main = 1U;
        (void)vs_s3rc_ht_insert_h(&c->live_ht, key, key_h, nidx);
        c->m_ring[c->m_tail] = nidx;
        c->m_tail++;
        if (VS_S3RC_UNLIKELY(c->m_tail == c->cap_m)) c->m_tail = 0U;
        c->m_len++;
    } else {
        if (c->s_len == c->cap_s) {
            vs_s3fifo_evict_small_one(c);
        }
        uint32_t nidx = c->free_stack[--c->free_top];
        c->nodes[nidx].key     = key;
        c->nodes[nidx].val     = val;
        c->nodes[nidx].freq    = 0U;
        c->nodes[nidx].in_main = 0U;
        (void)vs_s3rc_ht_insert_h(&c->live_ht, key, key_h, nidx);
        c->s_ring[c->s_tail] = nidx;
        c->s_tail++;
        if (VS_S3RC_UNLIKELY(c->s_tail == c->cap_s)) c->s_tail = 0U;
        c->s_len++;
    }
    return VS_S3RC_OK;
}

static inline int vs_s3fifo_check_invariant(const vs_s3fifo_cache_t *c) {
    if (!c || !c->nodes) return 0;
    if (c->cap_s + c->cap_m != c->cap_total) return 0;
    if (c->s_len > c->cap_s) return 0;
    if (c->m_len > c->cap_m) return 0;
    if (c->g_len > c->cap_g) return 0;
    if (c->s_len + c->m_len != c->live_ht.len) return 0;
    if (c->s_len + c->m_len + c->free_top != c->cap_total) return 0;
    if (c->ghost_ht.len > c->cap_g) return 0;
    for (size_t i = 0U; i < c->s_len; ++i) {
        size_t pos = (c->s_head + i) % c->cap_s;
        uint32_t idx = c->s_ring[pos];
        if (idx >= c->cap_total || c->nodes[idx].freq > 3U) return 0;
    }
    for (size_t i = 0U; i < c->m_len; ++i) {
        size_t pos = (c->m_head + i) % c->cap_m;
        uint32_t idx = c->m_ring[pos];
        if (idx >= c->cap_total || c->nodes[idx].freq > 3U) return 0;
    }
    return 1;
}

/* Fair O(1) LRU Baseline */

typedef struct vs_lru_node {
    uint64_t key;
    uint64_t val;
    uint32_t prev;
    uint32_t next;
} vs_lru_node_t;

typedef struct vs_lru_cache {
    size_t         cap;
    size_t         len;
    vs_lru_node_t *nodes;
    uint32_t      *free_stack;
    size_t         free_top;
    uint32_t       head;
    uint32_t       tail;
    vs_s3rc_ht_t   live_ht;
    uint64_t       hits;
    uint64_t       misses;
    uint64_t       evictions;
} vs_lru_cache_t;

static inline void vs_lru_free(vs_lru_cache_t *c) {
    if (!c) return;
    free(c->nodes);
    free(c->free_stack);
    vs_s3rc_ht_free(&c->live_ht);
    memset(c, 0, sizeof(*c));
}

static inline vs_s3rc_status_t vs_lru_init(vs_lru_cache_t *c, size_t capacity) {
    if (!c) return VS_S3RC_ERR_NULL;
    memset(c, 0, sizeof(*c));
    if (capacity < 1U || capacity > (size_t)0x3FFFFFFFU) return VS_S3RC_ERR_INVALID_ARG;
    if (capacity > (SIZE_MAX / sizeof(vs_lru_node_t))) return VS_S3RC_ERR_OVERFLOW;

    c->cap        = capacity;
    c->head       = VS_S3RC_NONE_IDX;
    c->tail       = VS_S3RC_NONE_IDX;
    c->nodes      = (vs_lru_node_t *)calloc(capacity, sizeof(vs_lru_node_t));
    c->free_stack = (uint32_t *)malloc(capacity * sizeof(uint32_t));
    if (!c->nodes || !c->free_stack) {
        vs_lru_free(c);
        return VS_S3RC_ERR_NOMEM;
    }
    vs_s3rc_status_t st = vs_s3rc_ht_init(&c->live_ht, capacity);
    if (st != VS_S3RC_OK) {
        vs_lru_free(c);
        return st;
    }
    for (size_t i = 0U; i < capacity; ++i) {
        c->free_stack[i] = (uint32_t)(capacity - 1U - i);
    }
    c->free_top = capacity;
    return VS_S3RC_OK;
}

static inline void vs_lru_unlink(vs_lru_cache_t *c, uint32_t idx) {
    uint32_t p = c->nodes[idx].prev;
    uint32_t n = c->nodes[idx].next;
    if (p != VS_S3RC_NONE_IDX) c->nodes[p].next = n; else c->head = n;
    if (n != VS_S3RC_NONE_IDX) c->nodes[n].prev = p; else c->tail = p;
    c->nodes[idx].prev = VS_S3RC_NONE_IDX;
    c->nodes[idx].next = VS_S3RC_NONE_IDX;
}

static inline void vs_lru_push_front(vs_lru_cache_t *c, uint32_t idx) {
    c->nodes[idx].prev = VS_S3RC_NONE_IDX;
    c->nodes[idx].next = c->head;
    if (c->head != VS_S3RC_NONE_IDX) {
        c->nodes[c->head].prev = idx;
    } else {
        c->tail = idx;
    }
    c->head = idx;
}

static inline vs_s3rc_status_t vs_lru_access(
    vs_lru_cache_t *c, uint64_t key, uint64_t val, uint64_t *out_val, int *out_hit
) {
    if (VS_S3RC_UNLIKELY(!c || !c->nodes)) return VS_S3RC_ERR_NULL;
    const uint64_t key_h = vs_s3rc_hash64(key);
    uint32_t idx = 0U;
    if (VS_S3RC_LIKELY(vs_s3rc_ht_find_h(&c->live_ht, key, key_h, &idx))) {
        if (idx != c->head) {
            vs_lru_unlink(c, idx);
            vs_lru_push_front(c, idx);
        }
        c->hits++;
        if (out_val) *out_val = c->nodes[idx].val;
        if (out_hit) *out_hit = 1;
        return VS_S3RC_OK;
    }

    c->misses++;
    if (out_hit) *out_hit = 0;
    if (out_val) *out_val = val;

    uint32_t nidx = 0U;
    if (c->len == c->cap) {
        nidx = c->tail;
        vs_lru_unlink(c, nidx);
        (void)vs_s3rc_ht_delete(&c->live_ht, c->nodes[nidx].key);
        c->evictions++;
        c->len--;
    } else {
        nidx = c->free_stack[--c->free_top];
    }

    c->nodes[nidx].key = key;
    c->nodes[nidx].val = val;
    (void)vs_s3rc_ht_insert_h(&c->live_ht, key, key_h, nidx);
    vs_lru_push_front(c, nidx);
    c->len++;
    return VS_S3RC_OK;
}

static inline int vs_lru_check_invariant(const vs_lru_cache_t *c) {
    if (!c || !c->nodes) return 0;
    if (c->len > c->cap) return 0;
    if (c->len != c->live_ht.len) return 0;
    if (c->len + c->free_top != c->cap) return 0;
    return 1;
}

/* =========================================================================
 * 2. Bounded Power-of-Two Ring-Buffer Stream
 * ========================================================================= */

typedef enum vs_ring_mode {
    VS_RING_MODE_BACKPRESSURE = 0,
    VS_RING_MODE_DROP_OLDEST  = 1
} vs_ring_mode_t;

typedef struct vs_ring_stream {
    uint64_t       *buf;
    size_t          cap;
    size_t          mask;
    size_t          head;
    size_t          tail;
    size_t          len;
    uint64_t        pushed;
    uint64_t        popped;
    uint64_t        dropped;
    vs_ring_mode_t  mode;
} vs_ring_stream_t;

static inline vs_s3rc_status_t vs_ring_stream_init(
    vs_ring_stream_t *r, size_t capacity_pow2, vs_ring_mode_t mode
) {
    if (!r) return VS_S3RC_ERR_NULL;
    memset(r, 0, sizeof(*r));
    if (capacity_pow2 == 0U || (capacity_pow2 & (capacity_pow2 - 1U)) != 0U) {
        return VS_S3RC_ERR_INVALID_ARG;
    }
    if (mode != VS_RING_MODE_BACKPRESSURE && mode != VS_RING_MODE_DROP_OLDEST) {
        return VS_S3RC_ERR_INVALID_ARG;
    }
    if (capacity_pow2 > (SIZE_MAX / sizeof(uint64_t))) return VS_S3RC_ERR_OVERFLOW;

    r->buf = (uint64_t *)calloc(capacity_pow2, sizeof(uint64_t));
    if (!r->buf) return VS_S3RC_ERR_NOMEM;
    r->cap  = capacity_pow2;
    r->mask = capacity_pow2 - 1U;
    r->mode = mode;
    return VS_S3RC_OK;
}

static inline void vs_ring_stream_free(vs_ring_stream_t *r) {
    if (!r) return;
    free(r->buf);
    memset(r, 0, sizeof(*r));
}

static inline vs_s3rc_status_t vs_ring_stream_push(vs_ring_stream_t *r, uint64_t value) {
    if (!r || !r->buf) return VS_S3RC_ERR_NULL;
    if (r->len < r->cap) {
        r->buf[r->tail] = value;
        r->tail = (r->tail + 1U) & r->mask;
        r->len++;
        r->pushed++;
        return VS_S3RC_OK;
    }
    if (r->mode == VS_RING_MODE_BACKPRESSURE) {
        return VS_S3RC_ERR_FULL;
    }
    r->head = (r->head + 1U) & r->mask;
    r->buf[r->tail] = value;
    r->tail = (r->tail + 1U) & r->mask;
    r->pushed++;
    r->dropped++;
    return VS_S3RC_OK;
}

static inline vs_s3rc_status_t vs_ring_stream_pop(vs_ring_stream_t *r, uint64_t *out_value) {
    if (!r || !r->buf || !out_value) return VS_S3RC_ERR_NULL;
    if (r->len == 0U) return VS_S3RC_ERR_EMPTY;
    *out_value = r->buf[r->head];
    r->head = (r->head + 1U) & r->mask;
    r->len--;
    r->popped++;
    return VS_S3RC_OK;
}

static inline int vs_ring_stream_check_invariant(const vs_ring_stream_t *r) {
    if (!r || !r->buf || r->cap == 0U) return 0;
    if ((r->cap & (r->cap - 1U)) != 0U) return 0;
    if (r->len > r->cap) return 0;
    if (r->head >= r->cap || r->tail >= r->cap) return 0;
    if (((r->head + r->len) & r->mask) != r->tail) return 0;
    if (r->pushed != r->popped + r->dropped + (uint64_t)r->len) return 0;
    if (r->mode == VS_RING_MODE_BACKPRESSURE && r->dropped != 0ULL) return 0;
    return 1;
}

/* =========================================================================
 * 3. Columnar Delta-of-Delta + ZigZag + LEB128 Codec
 * ========================================================================= */

static inline uint64_t vs_s3rc_zigzag_encode_u64(uint64_t x) {
    return (x << 1) ^ (0ULL - (x >> 63));
}

static inline uint64_t vs_s3rc_zigzag_decode_u64(uint64_t u) {
    return (u >> 1) ^ (0ULL - (u & 1ULL));
}

static inline vs_s3rc_status_t vs_s3rc_write_leb128(
    uint64_t v, uint8_t *out, size_t out_cap, size_t *pos
) {
    size_t p = *pos;
    if (v < 0x80ULL) {
        if (p >= out_cap) return VS_S3RC_ERR_BUF_TOO_SMALL;
        out[p] = (uint8_t)v;
        *pos = p + 1U;
        return VS_S3RC_OK;
    }
    if (v < 0x4000ULL) {
        if (p + 2U > out_cap) return VS_S3RC_ERR_BUF_TOO_SMALL;
        out[p]      = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        out[p + 1U] = (uint8_t)(v >> 7);
        *pos = p + 2U;
        return VS_S3RC_OK;
    }
    while (v >= 0x80ULL) {
        if (p >= out_cap) return VS_S3RC_ERR_BUF_TOO_SMALL;
        out[p++] = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        v >>= 7;
    }
    if (p >= out_cap) return VS_S3RC_ERR_BUF_TOO_SMALL;
    out[p++] = (uint8_t)v;
    *pos = p;
    return VS_S3RC_OK;
}

static inline vs_s3rc_status_t vs_s3rc_read_leb128(
    const uint8_t *in, size_t in_bytes, size_t *pos, uint64_t *out_val
) {
    size_t p = *pos;
    if (p >= in_bytes) return VS_S3RC_ERR_CORRUPT_VARINT;
    uint8_t b0 = in[p];
    if (b0 < 0x80U) {
        *out_val = (uint64_t)b0;
        *pos = p + 1U;
        return VS_S3RC_OK;
    }
    if (p + 1U >= in_bytes) return VS_S3RC_ERR_CORRUPT_VARINT;
    uint8_t b1 = in[p + 1U];
    if (b1 < 0x80U) {
        *out_val = (uint64_t)(b0 & 0x7FU) | (((uint64_t)b1) << 7);
        *pos = p + 2U;
        return VS_S3RC_OK;
    }
    uint64_t acc = (uint64_t)(b0 & 0x7FU) | (((uint64_t)(b1 & 0x7FU)) << 7);
    p += 2U;
    unsigned shift = 14U;
    for (;;) {
        if (p >= in_bytes) return VS_S3RC_ERR_CORRUPT_VARINT;
        uint8_t b = in[p++];
        if (shift == 63U) {
            if (b > 1U) return VS_S3RC_ERR_CORRUPT_VARINT;
            acc |= ((uint64_t)b) << 63;
            *out_val = acc;
            *pos = p;
            return VS_S3RC_OK;
        }
        acc |= ((uint64_t)(b & 0x7FU)) << shift;
        if (b < 0x80U) {
            *out_val = acc;
            *pos = p;
            return VS_S3RC_OK;
        }
        shift += 7U;
    }
}

static inline size_t vs_dod_varint_max_encoded_bytes(size_t count) {
    if (count > ((SIZE_MAX - 10U) / 10U)) return 0U;
    return 10U + count * 10U;
}

static inline vs_s3rc_status_t vs_dod_varint_encode_i64(
    const int64_t *in, size_t count, uint8_t *out, size_t out_cap, size_t *out_bytes
) {
    if (!out || !out_bytes) return VS_S3RC_ERR_NULL;
    if (count > 0U && !in) return VS_S3RC_ERR_NULL;

    size_t pos = 0U;
    vs_s3rc_status_t st = vs_s3rc_write_leb128((uint64_t)count, out, out_cap, &pos);
    if (st != VS_S3RC_OK) return st;

    if (count == 0U) {
        *out_bytes = pos;
        return VS_S3RC_OK;
    }

    uint64_t prev = (uint64_t)in[0];
    st = vs_s3rc_write_leb128(vs_s3rc_zigzag_encode_u64(prev), out, out_cap, &pos);
    if (st != VS_S3RC_OK) return st;

    if (count == 1U) {
        *out_bytes = pos;
        return VS_S3RC_OK;
    }

    uint64_t cur = (uint64_t)in[1];
    uint64_t prev_delta = cur - prev;
    st = vs_s3rc_write_leb128(vs_s3rc_zigzag_encode_u64(prev_delta), out, out_cap, &pos);
    if (st != VS_S3RC_OK) return st;
    prev = cur;

    size_t i = 2U;

#if defined(__AVX2__)
    while (i + 4U <= count) {
        __m256i v_cur   = _mm256_loadu_si256((const __m256i *)(const void *)(in + i));
        __m256i v_prev1 = _mm256_loadu_si256((const __m256i *)(const void *)(in + i - 1U));
        __m256i v_prev2 = _mm256_loadu_si256((const __m256i *)(const void *)(in + i - 2U));
        __m256i v_d1    = _mm256_sub_epi64(v_cur, v_prev1);
        __m256i v_d0    = _mm256_sub_epi64(v_prev1, v_prev2);
        __m256i v_dd    = _mm256_sub_epi64(v_d1, v_d0);
        uint64_t dd_buf[4];
        _mm256_storeu_si256((__m256i *)(void *)dd_buf, v_dd);
        for (size_t k = 0U; k < 4U; ++k) {
            st = vs_s3rc_write_leb128(vs_s3rc_zigzag_encode_u64(dd_buf[k]), out, out_cap, &pos);
            if (st != VS_S3RC_OK) return st;
        }
        prev       = (uint64_t)in[i + 3U];
        prev_delta = prev - (uint64_t)in[i + 2U];
        i += 4U;
    }
#endif

    for (; i < count; ++i) {
        cur = (uint64_t)in[i];
        uint64_t delta = cur - prev;
        uint64_t dd    = delta - prev_delta;
        st = vs_s3rc_write_leb128(vs_s3rc_zigzag_encode_u64(dd), out, out_cap, &pos);
        if (st != VS_S3RC_OK) return st;
        prev       = cur;
        prev_delta = delta;
    }

    *out_bytes = pos;
    return VS_S3RC_OK;
}

static inline vs_s3rc_status_t vs_dod_varint_decode_i64(
    const uint8_t *in, size_t in_bytes, int64_t *out, size_t out_cap, size_t *out_count
) {
    if (!in || !out_count) return VS_S3RC_ERR_NULL;

    size_t pos = 0U;
    uint64_t count64 = 0ULL;
    vs_s3rc_status_t st = vs_s3rc_read_leb128(in, in_bytes, &pos, &count64);
    if (st != VS_S3RC_OK) return st;

    if (count64 > (uint64_t)SIZE_MAX) return VS_S3RC_ERR_OVERFLOW;
    size_t count = (size_t)count64;
    if (count > out_cap) return VS_S3RC_ERR_BUF_TOO_SMALL;
    if (count > 0U && !out) return VS_S3RC_ERR_NULL;

    if (count == 0U) {
        if (pos != in_bytes) return VS_S3RC_ERR_CORRUPT_VARINT;
        *out_count = 0U;
        return VS_S3RC_OK;
    }

    uint64_t zz0 = 0ULL;
    st = vs_s3rc_read_leb128(in, in_bytes, &pos, &zz0);
    if (st != VS_S3RC_OK) return st;
    uint64_t prev = vs_s3rc_zigzag_decode_u64(zz0);
    out[0] = (int64_t)prev;

    if (count == 1U) {
        if (pos != in_bytes) return VS_S3RC_ERR_CORRUPT_VARINT;
        *out_count = 1U;
        return VS_S3RC_OK;
    }

    uint64_t zz1 = 0ULL;
    st = vs_s3rc_read_leb128(in, in_bytes, &pos, &zz1);
    if (st != VS_S3RC_OK) return st;
    uint64_t prev_delta = vs_s3rc_zigzag_decode_u64(zz1);
    prev += prev_delta;
    out[1] = (int64_t)prev;

    size_t i = 2U;
    while (i + 4U <= count && pos + 4U <= in_bytes) {
        uint32_t w = 0U;
        memcpy(&w, in + pos, 4U);
        if ((w & 0x80808080U) == 0U) {
            uint64_t d0 = prev_delta + vs_s3rc_zigzag_decode_u64((uint64_t)(in[pos + 0U]));
            uint64_t x0 = prev + d0;
            uint64_t d1 = d0 + vs_s3rc_zigzag_decode_u64((uint64_t)(in[pos + 1U]));
            uint64_t x1 = x0 + d1;
            uint64_t d2 = d1 + vs_s3rc_zigzag_decode_u64((uint64_t)(in[pos + 2U]));
            uint64_t x2 = x1 + d2;
            uint64_t d3 = d2 + vs_s3rc_zigzag_decode_u64((uint64_t)(in[pos + 3U]));
            uint64_t x3 = x2 + d3;
            out[i + 0U] = (int64_t)x0;
            out[i + 1U] = (int64_t)x1;
            out[i + 2U] = (int64_t)x2;
            out[i + 3U] = (int64_t)x3;
            prev       = x3;
            prev_delta = d3;
            pos       += 4U;
            i         += 4U;
            continue;
        }
        uint64_t zz = 0ULL;
        st = vs_s3rc_read_leb128(in, in_bytes, &pos, &zz);
        if (st != VS_S3RC_OK) return st;
        prev_delta += vs_s3rc_zigzag_decode_u64(zz);
        prev       += prev_delta;
        out[i++]    = (int64_t)prev;
    }

    while (i < count) {
        uint64_t zz = 0ULL;
        st = vs_s3rc_read_leb128(in, in_bytes, &pos, &zz);
        if (st != VS_S3RC_OK) return st;
        prev_delta += vs_s3rc_zigzag_decode_u64(zz);
        prev       += prev_delta;
        out[i++]    = (int64_t)prev;
    }

    if (pos != in_bytes) return VS_S3RC_ERR_CORRUPT_VARINT;
    *out_count = count;
    return VS_S3RC_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_S3FIFO_STREAM_H */
