/*
 * vs_cuckoo_swar64_fast.h — Complementary Power-of-Two Fast 64-Bit Packed SWAR
 *                           Cuckoo Filter (4 x [15-bit fp | 1-bit true_fresh])
 *                           with Borrow-Free SWAR Mask & Atomic Rollback.
 *
 * Complementary to `vs_cuckoo_swar.h` (which supports arbitrary non-power-of-two
 * cyclic window sizes W >= 2). Use `vs_cuckoo_swar64_fast_t` when power-of-two
 * bucket addressing (1-cycle XOR alternate bucket) and fresh-priority kick
 * reduction are preferred, ideally sized via SYNERGY #4 (`vs_veridll4_size_cuckoo_pow2`).
 *
 * Integrated from vericuckoo-swar-livelock-refutation (Wave 4 Egg 34) with
 * BOTH mandatory Track 1 hardening fixes applied:
 *   1. Truly Borrow-Free SWAR Zero-Lane Mask (identical to `vs_cuckoo_swar.h`):
 *        `~(((x | hi) - lo) | x) & hi`
 *      Eliminates cross-lane borrow corruption on e.g. `0x0000000000010000ULL`
 *      where raw `(x - lo) & (~x) & hi` falsely flags occupied lane 1 (fp=1) as empty!
 *   2. Atomic Kick-Rollback Stack on Saturation Failure (`lost_on_fail == 0`):
 *      Records every modified `(bucket, prev_word)` during the eviction walk and
 *      restores all buckets in strict reverse order if `max_kicks` is exhausted,
 *      guaranteeing ZERO silently evicted existing items on insert failure.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_CUCKOO_SWAR64_FAST_H
#define VERIC_SYSTEMS_CUCKOO_SWAR64_FAST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VS_CK64_BUCKET_SLOTS       4u
#define VS_CK64_DEFAULT_MAX_KICKS  500u
#define VS_CK64_MIN_LOG2_BUCKETS   1u
#define VS_CK64_MAX_LOG2_BUCKETS   26u

#define VS_CK64_SWAR_FP_MASK       0x7FFF7FFF7FFF7FFFULL
#define VS_CK64_SWAR_HI            0x8000800080008000ULL
#define VS_CK64_SWAR_LO            0x0001000100010001ULL

#if defined(__GNUC__) || defined(__clang__)
#define VS_CK64_LIKELY(x)   __builtin_expect(!!(x), 1)
#define VS_CK64_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define VS_CK64_NOINLINE    __attribute__((noinline))
#else
#define VS_CK64_LIKELY(x)   (x)
#define VS_CK64_UNLIKELY(x) (x)
#define VS_CK64_NOINLINE
#endif

static inline uint64_t vs_ck64_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t vs_ck64_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int vs_ck64_ctz64(uint64_t x) {
    if (!x) return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    if ((x & 0xFFFFFFFFULL) == 0ULL) { n += 32; x >>= 32; }
    if ((x & 0xFFFFULL) == 0ULL)     { n += 16; x >>= 16; }
    if ((x & 0xFFULL) == 0ULL)       { n += 8;  x >>= 8;  }
    if ((x & 0xFULL) == 0ULL)        { n += 4;  x >>= 4;  }
    if ((x & 0x3ULL) == 0ULL)        { n += 2;  x >>= 2;  }
    if ((x & 0x1ULL) == 0ULL)        { n += 1; }
    return n;
#endif
}

/* Track 1 Fix #1: Truly borrow-free 16-bit SWAR zero-lane mask.
 * Bit (16*i + 15) is 1 IFF 16-bit lane i == 0. Immune to cross-lane borrows
 * (e.g. x = 0x0000000000010000ULL sets ONLY bit 15, NOT bit 31). */
static inline uint64_t vs_ck64_zero_mask16(uint64_t x) {
    return (~(((x | VS_CK64_SWAR_HI) - VS_CK64_SWAR_LO) | x)) & VS_CK64_SWAR_HI;
}

/* Power-of-two nonzero XOR offset (eliminates self-loops unconditionally).
 * Fast full-avalanche 32-bit Murmur3 finalizer for 15-bit fingerprint. */
static inline uint32_t vs_ck64_fp_offset(uint16_t fp, uint32_t bucket_mask) {
    uint32_t x = (uint32_t)fp * 0x5bd1e995u;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    uint32_t h = x & bucket_mask;
    return h ? h : 1u;
}

static inline uint16_t vs_ck64_make_fp15_from_hash(uint64_t h) {
    /* Upper 15 bits [49..63] are completely disjoint from bucket index [0..25]. */
    uint16_t fp = (uint16_t)((h >> 49) & 0x7FFFu);
    return fp ? fp : 1u;
}

static inline uint16_t vs_ck64_make_fp15(uint64_t key) {
    return vs_ck64_make_fp15_from_hash(vs_ck64_hash64(key));
}

/* Branchless borrow-free SWAR: fast boolean presence check using pre-broadcast fp15. */
static inline bool vs_ck64_has_fp_bcast(uint64_t w, uint64_t fp_bcast) {
    uint64_t d = (w & VS_CK64_SWAR_FP_MASK) ^ fp_bcast;
    return vs_ck64_zero_mask16(d) != 0ULL;
}

/* Branchless borrow-free SWAR: find first empty 16-bit lane (fp15 == 0); returns -1 if full. */
static inline int vs_ck64_find_empty(uint64_t w) {
    uint64_t fps = w & VS_CK64_SWAR_FP_MASK;
    uint64_t z   = vs_ck64_zero_mask16(fps);
    return z ? (vs_ck64_ctz64(z) >> 4) : -1;
}

/* Branchless borrow-free SWAR: find first lane with 15-bit fp == fp15; returns -1 if absent. */
static inline int vs_ck64_find_fp(uint64_t w, uint16_t fp15) {
    fp15 &= 0x7FFFu;
    uint64_t fps = w & VS_CK64_SWAR_FP_MASK;
    uint64_t d   = fps ^ ((uint64_t)fp15 * VS_CK64_SWAR_LO);
    uint64_t m   = vs_ck64_zero_mask16(d);
    return m ? (vs_ck64_ctz64(m) >> 4) : -1;
}

typedef struct {
    uint64_t inserted;
    uint64_t deleted;
    uint64_t total_kicks;
    uint64_t true_fresh_tagged;
    uint64_t failed_inserts;
    uint64_t rollbacks;
    size_t   bytes_allocated;
} vs_cuckoo_swar64_stats_t;

typedef struct {
    uint64_t                *buckets;
    uint32_t                 num_buckets;
    uint32_t                 bucket_mask;
    uint32_t                 max_kicks;
    uint64_t                 rng_state;
    vs_cuckoo_swar64_stats_t stats;
} vs_cuckoo_swar64_fast_t;

typedef struct {
    uint32_t bucket;
    uint64_t prev_word;
} vs_ck64_undo_t;

static inline bool vs_cuckoo_swar64_fast_init(
    vs_cuckoo_swar64_fast_t *cf,
    uint32_t log2_buckets,
    uint32_t max_kicks,
    uint64_t seed
) {
    if (!cf) return false;
    memset(cf, 0, sizeof(*cf));
    if (log2_buckets < VS_CK64_MIN_LOG2_BUCKETS || log2_buckets > VS_CK64_MAX_LOG2_BUCKETS) {
        return false;
    }
    uint32_t m = 1u << log2_buckets;
    uint64_t *buf = (uint64_t *)calloc((size_t)m, sizeof(uint64_t));
    if (!buf) return false;
    cf->buckets               = buf;
    cf->num_buckets           = m;
    cf->bucket_mask           = m - 1u;
    cf->max_kicks             = max_kicks ? max_kicks : VS_CK64_DEFAULT_MAX_KICKS;
    cf->rng_state             = seed ? seed : 0x243F6A8885A308D3ULL;
    cf->stats.bytes_allocated = (size_t)m * sizeof(uint64_t);
    return true;
}

static inline void vs_cuckoo_swar64_fast_free(vs_cuckoo_swar64_fast_t *cf) {
    if (!cf) return;
    free(cf->buckets);
    memset(cf, 0, sizeof(*cf));
}

/* Cold eviction walk kept out-of-line so Rule 1/2 fast-path inserts avoid
 * allocating the 8 KiB stack undo trail on every call frame. */
static VS_CK64_NOINLINE bool vs_ck64_insert_evict_walk(
    vs_cuckoo_swar64_fast_t *cf,
    uint32_t b1,
    uint32_t b2,
    uint16_t fp
) {
    const uint32_t mask = cf->bucket_mask;
    const uint32_t max_kicks = cf->max_kicks;
    vs_ck64_undo_t stack_undo[512];
    vs_ck64_undo_t *undo = stack_undo;
    if (VS_CK64_UNLIKELY(max_kicks > 512u)) {
        size_t mk = (size_t)max_kicks;
        if (VS_CK64_UNLIKELY(mk > SIZE_MAX / sizeof(vs_ck64_undo_t))) {
            cf->stats.failed_inserts++;
            return false;
        }
        undo = (vs_ck64_undo_t *)malloc(mk * sizeof(vs_ck64_undo_t));
        if (!undo) {
            cf->stats.failed_inserts++;
            return false;
        }
    }

    uint64_t rng = cf->rng_state;
    uint32_t b = (vs_ck64_splitmix64(&rng) & 1ULL) ? b1 : b2;
    uint16_t cur_fp = fp;
    uint64_t *buckets = cf->buckets;
    for (uint32_t k = 0u; k < max_kicks; ++k) {
        uint64_t wb = buckets[b];
        undo[k].bucket    = b;
        undo[k].prev_word = wb;

        uint64_t fresh_bits = wb & VS_CK64_SWAR_HI;
        int s = fresh_bits
                    ? (vs_ck64_ctz64(fresh_bits) >> 4)
                    : (int)(vs_ck64_splitmix64(&rng) & 3ULL);
        uint16_t victim = (uint16_t)((wb >> (s * 16)) & 0x7FFFu);
        uint64_t lane_mask = 0xFFFFULL << (s * 16);
        buckets[b] = (wb & ~lane_mask) | ((uint64_t)cur_fp << (s * 16));
        cur_fp = victim;
        b ^= vs_ck64_fp_offset(cur_fp, mask);

        uint64_t wn = buckets[b];
        int es = vs_ck64_find_empty(wn);
        if (es >= 0) {
            buckets[b] = wn | ((uint64_t)cur_fp << (es * 16));
            cf->rng_state = rng;
            cf->stats.total_kicks += (uint64_t)(k + 1u);
            cf->stats.inserted++;
            if (VS_CK64_UNLIKELY(undo != stack_undo)) free(undo);
            return true;
        }
    }

    /* Saturation: atomically restore every mutated bucket in strict reverse order
     * so ZERO previously inserted items are ever lost (lost_on_fail == 0). */
    for (uint32_t r = max_kicks; r > 0u; --r) {
        buckets[undo[r - 1u].bucket] = undo[r - 1u].prev_word;
    }
    if (VS_CK64_UNLIKELY(undo != stack_undo)) free(undo);
    cf->rng_state = rng;
    cf->stats.total_kicks += (uint64_t)max_kicks;
    cf->stats.failed_inserts++;
    cf->stats.rollbacks++;
    return false;
}

/* Insert key into fast power-of-two SWAR Cuckoo Filter.
 * Track 1 Fix #2: Atomic on saturation failure — rolls back all kicked buckets
 * in strict reverse order if `max_kicks` is exhausted, guaranteeing lost_on_fail == 0! */
static inline bool vs_cuckoo_swar64_fast_insert(vs_cuckoo_swar64_fast_t *cf, uint64_t key) {
    if (VS_CK64_UNLIKELY(!cf || !cf->buckets)) return false;
    uint32_t mask = cf->bucket_mask;
    uint64_t h    = vs_ck64_hash64(key);
    uint16_t fp   = vs_ck64_make_fp15_from_hash(h);
    uint32_t b1   = (uint32_t)h & mask;

    /* Rule 1: Try b1 first without reading b2 -> true latent randomness (fresh=1). */
    uint64_t w1 = cf->buckets[b1];
    int slot = vs_ck64_find_empty(w1);
    if (VS_CK64_LIKELY(slot >= 0)) {
        cf->buckets[b1] = w1 | ((uint64_t)(fp | 0x8000u) << (slot * 16));
        cf->stats.true_fresh_tagged++;
        cf->stats.inserted++;
        return true;
    }

    /* Rule 2: b1 is known full -> try b2 with fresh=0 (zero false-fresh!). */
    uint32_t b2 = b1 ^ vs_ck64_fp_offset(fp, mask);
    uint64_t w2 = cf->buckets[b2];
    slot = vs_ck64_find_empty(w2);
    if (VS_CK64_LIKELY(slot >= 0)) {
        cf->buckets[b2] = w2 | ((uint64_t)fp << (slot * 16));
        cf->stats.inserted++;
        return true;
    }

    /* Rule 3: Both b1 and b2 full -> bounded kick walk with atomic rollback trail. */
    return vs_ck64_insert_evict_walk(cf, b1, b2, fp);
}

static inline bool vs_cuckoo_swar64_fast_contains(const vs_cuckoo_swar64_fast_t *cf, uint64_t key) {
    if (VS_CK64_UNLIKELY(!cf || !cf->buckets)) return false;
    uint32_t mask     = cf->bucket_mask;
    uint64_t h        = vs_ck64_hash64(key);
    uint16_t fp       = vs_ck64_make_fp15_from_hash(h);
    uint32_t b1       = (uint32_t)h & mask;
    uint64_t fp_bcast = (uint64_t)fp * VS_CK64_SWAR_LO;
    if (vs_ck64_has_fp_bcast(cf->buckets[b1], fp_bcast)) return true;
    uint32_t b2 = b1 ^ vs_ck64_fp_offset(fp, mask);
    return vs_ck64_has_fp_bcast(cf->buckets[b2], fp_bcast);
}

static inline bool vs_cuckoo_swar64_fast_delete(vs_cuckoo_swar64_fast_t *cf, uint64_t key) {
    if (VS_CK64_UNLIKELY(!cf || !cf->buckets)) return false;
    uint32_t mask = cf->bucket_mask;
    uint64_t h    = vs_ck64_hash64(key);
    uint16_t fp   = vs_ck64_make_fp15_from_hash(h);
    uint32_t b1   = (uint32_t)h & mask;
    int s = vs_ck64_find_fp(cf->buckets[b1], fp);
    if (s >= 0) {
        cf->buckets[b1] &= ~(0xFFFFULL << (s * 16));
        if (cf->stats.inserted > 0u) cf->stats.inserted--;
        cf->stats.deleted++;
        return true;
    }
    uint32_t b2 = b1 ^ vs_ck64_fp_offset(fp, mask);
    s = vs_ck64_find_fp(cf->buckets[b2], fp);
    if (s >= 0) {
        cf->buckets[b2] &= ~(0xFFFFULL << (s * 16));
        if (cf->stats.inserted > 0u) cf->stats.inserted--;
        cf->stats.deleted++;
        return true;
    }
    return false;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_CUCKOO_SWAR64_FAST_H */
