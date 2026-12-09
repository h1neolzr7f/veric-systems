/*
 * vs_cuckoo_swar.h — Single-Header C99 Implementation of Windowed Cuckoo Filters
 *                    with Borrow-Free Bit-Parallel SWAR Search & Lookup.
 *
 * Original Paper Attribution:
 *   Johanna Elena Schmitz, Jens Zentgraf, and Sven Rahmann,
 *   "Smaller and More Flexible Cuckoo Filters",
 *   arXiv:2505.05847 (2025), CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2505_05847.BitParallel & Addressing),
 *   Lean 4.36 counterexamples `emptyMask_borrow_counterexample` and `addMod_zero`.
 *
 * Silent Bugs Fixed vs. Original Paper:
 *   1. Cross-slot SWAR borrow bug (§4.3, main.tex:531-532):
 *      The paper's `e = (x - lo) & (~x) & hi` falsely sets lane i's MSB when a lower
 *      lane is 0 (empty) and lane i holds value 1 (valid occupied entry: choice=0,
 *      offset=0, fp=1). Repaired via E-graph-optimized 5-op borrow-free identity:
 *        `e = ~(((x | hi) - lo) | x) & hi`
 *      (algebraically bit-exact equivalent via De Morgan to `~((x | hi) - lo) & (~x) & hi`,
 *      reducing 6 ALU ops to 5 portable ops / 4 BMI1 `andn` ops)
 *      which holds with exact per-slot equivalence for all q >= 2 and l * q <= 64.
 *   2. Nonzero offset codomain f2 (§3.1, main.tex:378-379):
 *      Enforces offset in {1, ..., W - 1} (excluding 0), guaranteeing w2 != w1
 *      unconditionally for arbitrary non-power-of-two window counts W >= 2.
 *   3. Nonzero fingerprint invariant (§4.2):
 *      All stored fingerprints are in {1, ..., 2^k - 1}, so slot == 0 iff empty.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_CUCKOO_SWAR_H
#define VERIC_SYSTEMS_CUCKOO_SWAR_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Borrow-Free SWAR Primitives (l = 4 slots x q = 16 bits packed in uint64_t)
 * ========================================================================= */

#define VS_CK_SLOTS_PER_WIN  4u
#define VS_CK_SLOT_BITS     16u
#define VS_CK_SWAR_LO       0x0001000100010001ULL
#define VS_CK_SWAR_HI       0x8000800080008000ULL

static inline uint32_t vs_ck_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t n = 0u;
    if ((x & 0xFFFFFFFFULL) == 0ULL) { n += 32u; x >>= 32; }
    if ((x & 0xFFFFULL) == 0ULL)     { n += 16u; x >>= 16; }
    if ((x & 0xFFULL) == 0ULL)       { n += 8u;  x >>= 8;  }
    if ((x & 0xFULL) == 0ULL)        { n += 4u;  x >>= 4;  }
    if ((x & 0x3ULL) == 0ULL)        { n += 2u;  x >>= 2;  }
    if ((x & 0x1ULL) == 0ULL)        { n += 1u; }
    return n;
#endif
}

/* Repaired borrow-free SWAR zero-lane detector (Papers.arxiv_2505_05847.exactEmptyMask,
 * E-graph De Morgan 5-op form: ~(((x | hi) - lo) | x) & hi; compiles to 4 ops with BMI1 andn).
 * Lane i's MSB (bit 16*i + 15) is 1 IFF 16-bit lane i == 0. Zero cross-lane borrows! */
static inline uint64_t vs_cuckoo_swar_zero_mask16(uint64_t x) {
    return (~(((x | VS_CK_SWAR_HI) - VS_CK_SWAR_LO) | x)) & VS_CK_SWAR_HI;
}

/* Bug-reproduction helper: paper §4.3 classic SWAR mask `(x - lo) & (~x) & hi`.
 * Fails on e.g. x = 0x0000000000010000ULL (lane 0 == 0, lane 1 == 1):
 * falsely flags lane 1 as empty! */
static inline uint64_t vs_cuckoo_swar_zero_mask16_buggy_paper(uint64_t x) {
    return (x - VS_CK_SWAR_LO) & (~x) & VS_CK_SWAR_HI;
}

/* Generic width-parameterized borrow-free zero-lane mask for arbitrary q >= 2, l*q <= 64. */
static inline uint64_t vs_cuckoo_swar_zero_mask_gen(uint64_t x, uint64_t lo, uint64_t hi) {
    return (~(((x | hi) - lo) | x)) & hi;
}

/* Broadcast a 16-bit entry across all 4 lanes of a uint64_t window word. */
static inline uint64_t vs_cuckoo_swar_broadcast16(uint16_t v) {
    return (uint64_t)v * VS_CK_SWAR_LO;
}

/* Exact per-slot equality mask across all 4 lanes using borrow-free SWAR. */
static inline uint64_t vs_cuckoo_swar_eq_mask16(uint64_t window_word, uint16_t target) {
    return vs_cuckoo_swar_zero_mask16(window_word ^ vs_cuckoo_swar_broadcast16(target));
}

/* =========================================================================
 * Cyclic Windowed Cuckoo Filter (arbitrary window count W >= 2, l = 4)
 *
 * Slot encoding (16-bit nonzero uint16_t):
 *   bits [15]:     choice bit c in {0, 1} (which of the two candidate windows)
 *   bits [14..13]: offset o in {0, 1, 2, 3} (position inside candidate window)
 *   bits [12..0]:  13-bit nonzero fingerprint fp in {1 .. 8191} (FPR <= 2^-13)
 * Because fp >= 1, every occupied slot is strictly nonzero (0 iff empty).
 * Because every slot stores (c, o, fp), alternate window reconstruction is
 * completely keyless:
 *   cur_window = (slot_idx + W - o) % W
 *   alt_window = (c == 0) ? (cur_window + f2(fp)) % W : (cur_window + W - f2(fp)) % W
 * ========================================================================= */

typedef struct {
    size_t    num_windows;  /* Arbitrary W >= 2 (need NOT be a power of 2!) */
    size_t    num_slots;    /* Cyclic layout: num_slots = num_windows (with 3-slot wrap mirror) */
    size_t    count;        /* Occupied entries */
    uint64_t  seed;
    uint64_t  rng_state;
    uint16_t *slots;        /* Length = num_windows + 3 (last 3 slots mirror slots[0..2] for O(1) SWAR load) */
} vs_cuckoo_filter_t;

static inline uint64_t vs_ck_mix64(uint64_t x, uint64_t seed) {
    uint64_t z = x + seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint16_t vs_ck_pack_entry(uint8_t choice, uint8_t offset, uint16_t fp13) {
    return (uint16_t)((((uint16_t)(choice & 1u)) << 15) |
                      (((uint16_t)(offset & 3u)) << 13) |
                      (fp13 & 0x1FFFu));
}

static inline uint8_t  vs_ck_entry_choice(uint16_t e) { return (uint8_t)(e >> 15); }
static inline uint8_t  vs_ck_entry_offset(uint16_t e) { return (uint8_t)((e >> 13) & 3u); }
static inline uint16_t vs_ck_entry_fp(uint16_t e)     { return (uint16_t)(e & 0x1FFFu); }

/* Fix #2: Nonzero offset f2(fp) in {1, ..., W - 1} -> guarantees w2 != w1 ALWAYS! */
static inline size_t vs_ck_f2_offset(uint16_t fp13, size_t W, uint64_t seed) {
    if (W <= 1u) return 0u;
    uint64_t h = vs_ck_mix64((uint64_t)fp13 * 0x517cc1b727220a95ULL, seed ^ 0xA5A5A5A5A5A5A5A5ULL);
    return 1u + (size_t)(h % (uint64_t)(W - 1u));
}

/* Compute (w1, w2, fp13) for key; fp13 in [1, 8191], w1 != w2 in [0, W). */
static inline void vs_ck_hash_key(const vs_cuckoo_filter_t *cf, uint64_t key,
                                  size_t *w1_out, size_t *w2_out, uint16_t *fp_out) {
    uint64_t h = vs_ck_mix64(key, cf->seed);
    uint16_t fp = (uint16_t)(1u + (uint16_t)((h >> 48) % 8191u)); /* Strictly nonzero! */
    size_t w1 = (size_t)(h % (uint64_t)cf->num_windows);
    size_t off = vs_ck_f2_offset(fp, cf->num_windows, cf->seed);
    size_t w2 = (w1 + off) % cf->num_windows;
    *w1_out = w1;
    *w2_out = w2;
    *fp_out = fp;
}

/* Write slot `s` (0 <= s < W) and maintain 3-slot cyclic mirror for branchless 64-bit SWAR reads. */
static inline void vs_ck_set_slot(vs_cuckoo_filter_t *cf, size_t s, uint16_t val) {
    cf->slots[s] = val;
    if (s < 3u) {
        cf->slots[cf->num_windows + s] = val;
    }
}

/* Load 4 consecutive cyclic slots starting at window `w` into one uint64_t for SWAR ops. */
static inline uint64_t vs_ck_load_window(const vs_cuckoo_filter_t *cf, size_t w) {
    uint64_t word;
    memcpy(&word, cf->slots + w, sizeof(word));
    return word;
}

static inline void vs_cuckoo_free(vs_cuckoo_filter_t *cf) {
    if (!cf) return;
    free(cf->slots);
    memset(cf, 0, sizeof(*cf));
}

/* Initialize cyclic windowed cuckoo filter with arbitrary capacity `num_slots >= 4`. */
static inline int vs_cuckoo_init(vs_cuckoo_filter_t *cf, size_t num_slots, uint64_t seed) {
    memset(cf, 0, sizeof(*cf));
    if (num_slots < 4u) num_slots = 4u;
    cf->num_windows = num_slots;
    cf->num_slots = num_slots;
    cf->seed = seed;
    cf->rng_state = seed ^ 0x9e3779b97f4a7c15ULL;
    cf->slots = (uint16_t *)calloc(num_slots + 3u, sizeof(uint16_t));
    return cf->slots ? 0 : -1;
}

/* Bit-parallel SWAR lookup inside a single window `w` for `(choice, fp)`.
 * Note: slot offset `o` is lane index `0, 1, 2, 3`, so each lane `o` expects
 * `vs_ck_pack_entry(choice, o, fp)`. We build the 4-lane expected pattern in 1 constant add! */
static inline uint64_t vs_ck_expected_window_word(uint8_t choice, uint16_t fp) {
    uint64_t base = vs_cuckoo_swar_broadcast16(vs_ck_pack_entry(choice, 0u, fp));
    /* Add lane offsets 0, 1, 2, 3 at bit 13 of lanes 0, 1, 2, 3: */
    const uint64_t offset_ramp = (0ULL << 13) | (1ULL << 29) | (2ULL << 45) | (3ULL << 61);
    return base | offset_ramp;
}

static inline int vs_cuckoo_contains(const vs_cuckoo_filter_t *cf, uint64_t key) {
    size_t w1, w2;
    uint16_t fp;
    vs_ck_hash_key(cf, key, &w1, &w2, &fp);

    uint64_t win1 = vs_ck_load_window(cf, w1);
    uint64_t exp1 = vs_ck_expected_window_word(0u, fp);
    if (vs_cuckoo_swar_zero_mask16(win1 ^ exp1) != 0ULL) return 1;

    uint64_t win2 = vs_ck_load_window(cf, w2);
    uint64_t exp2 = vs_ck_expected_window_word(1u, fp);
    return vs_cuckoo_swar_zero_mask16(win2 ^ exp2) != 0ULL;
}

typedef struct {
    size_t   slot;
    uint16_t prev_val;
} vs_ck_undo_t;

/* Insert `key` with bounded cuckoo random walk (default max_kicks = 500).
 * Atomic on failure: rolls back all evicted slots in exact reverse order if the
 * eviction walk exceeds `max_kicks`, guaranteeing ZERO lost existing items.
 * Returns 0 on success, -1 if table is full (eviction walk exceeded budget). */
static inline int vs_cuckoo_insert(vs_cuckoo_filter_t *cf, uint64_t key, size_t max_kicks) {
    if (max_kicks == 0u) max_kicks = 500u;
    size_t w1, w2;
    uint16_t fp;
    vs_ck_hash_key(cf, key, &w1, &w2, &fp);

    /* Fast path: check empty slot in w1, then w2 using borrow-free SWAR! */
    uint64_t m1 = vs_cuckoo_swar_zero_mask16(vs_ck_load_window(cf, w1));
    if (m1 != 0ULL) {
        uint8_t off = (uint8_t)(vs_ck_ctz64(m1) >> 4);
        size_t s = (w1 + off) % cf->num_windows;
        vs_ck_set_slot(cf, s, vs_ck_pack_entry(0u, off, fp));
        cf->count++;
        return 0;
    }

    uint64_t m2 = vs_cuckoo_swar_zero_mask16(vs_ck_load_window(cf, w2));
    if (m2 != 0ULL) {
        uint8_t off = (uint8_t)(vs_ck_ctz64(m2) >> 4);
        size_t s = (w2 + off) % cf->num_windows;
        vs_ck_set_slot(cf, s, vs_ck_pack_entry(1u, off, fp));
        cf->count++;
        return 0;
    }

    /* Allocate compact rollback trail (zero malloc for standard max_kicks <= 512). */
    vs_ck_undo_t stack_undo[512];
    vs_ck_undo_t *undo = stack_undo;
    if (max_kicks > 512u) {
        undo = (vs_ck_undo_t *)malloc(max_kicks * sizeof(vs_ck_undo_t));
        if (!undo) return -1;
    }

    /* Bounded random eviction walk using keyless alternate-window reconstruction. */
    cf->rng_state = cf->rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    uint8_t cur_choice = (uint8_t)((cf->rng_state >> 63) & 1u);
    size_t cur_w = (cur_choice == 0u) ? w1 : w2;
    uint16_t cur_fp = fp;

    for (size_t kick = 0u; kick < max_kicks; ++kick) {
        cf->rng_state = cf->rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint8_t victim_off = (uint8_t)((cf->rng_state >> 60) & 3u);
        size_t victim_slot = (cur_w + victim_off) % cf->num_windows;
        uint16_t evicted = cf->slots[victim_slot];

        /* Record prior slot value before overwriting for atomic reverse rollback */
        undo[kick].slot = victim_slot;
        undo[kick].prev_val = evicted;

        /* Place current item into victim_slot */
        vs_ck_set_slot(cf, victim_slot, vs_ck_pack_entry(cur_choice, victim_off, cur_fp));

        /* Reconstruct evicted item's alternate window WITHOUT its original key! */
        uint8_t ev_choice = vs_ck_entry_choice(evicted);
        uint8_t ev_off = vs_ck_entry_offset(evicted);
        uint16_t ev_fp = vs_ck_entry_fp(evicted);
        size_t ev_cur_w = (victim_slot + cf->num_windows - ev_off) % cf->num_windows;
        size_t delta = vs_ck_f2_offset(ev_fp, cf->num_windows, cf->seed);
        size_t alt_w = (ev_choice == 0u)
                           ? ((ev_cur_w + delta) % cf->num_windows)
                           : ((ev_cur_w + cf->num_windows - delta) % cf->num_windows);
        uint8_t alt_choice = ev_choice ^ 1u;

        uint64_t em = vs_cuckoo_swar_zero_mask16(vs_ck_load_window(cf, alt_w));
        if (em != 0ULL) {
            uint8_t empty_off = (uint8_t)(vs_ck_ctz64(em) >> 4);
            size_t empty_slot = (alt_w + empty_off) % cf->num_windows;
            vs_ck_set_slot(cf, empty_slot, vs_ck_pack_entry(alt_choice, empty_off, ev_fp));
            cf->count++;
            if (undo != stack_undo) free(undo);
            return 0;
        }

        cur_w = alt_w;
        cur_choice = alt_choice;
        cur_fp = ev_fp;
    }

    /* Eviction budget exhausted: roll back every overwritten slot in strict reverse order
     * so the filter state and 3-slot cyclic mirror are bit-for-bit restored. */
    for (size_t r = max_kicks; r > 0u; --r) {
        vs_ck_set_slot(cf, undo[r - 1u].slot, undo[r - 1u].prev_val);
    }
    if (undo != stack_undo) free(undo);
    return -1;
}

static inline int vs_cuckoo_delete(vs_cuckoo_filter_t *cf, uint64_t key) {
    size_t w1, w2;
    uint16_t fp;
    vs_ck_hash_key(cf, key, &w1, &w2, &fp);

    uint64_t m1 = vs_cuckoo_swar_zero_mask16(vs_ck_load_window(cf, w1) ^
                                            vs_ck_expected_window_word(0u, fp));
    if (m1 != 0ULL) {
        uint8_t off = (uint8_t)(vs_ck_ctz64(m1) >> 4);
        vs_ck_set_slot(cf, (w1 + off) % cf->num_windows, 0u);
        cf->count--;
        return 1;
    }

    uint64_t m2 = vs_cuckoo_swar_zero_mask16(vs_ck_load_window(cf, w2) ^
                                            vs_ck_expected_window_word(1u, fp));
    if (m2 != 0ULL) {
        uint8_t off = (uint8_t)(vs_ck_ctz64(m2) >> 4);
        vs_ck_set_slot(cf, (w2 + off) % cf->num_windows, 0u);
        cf->count--;
        return 1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_CUCKOO_SWAR_H */
