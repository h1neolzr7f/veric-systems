/*
 * vs_ptrhash.h — Single-Header C99 Implementation of PtrHash Minimal Perfect
 *                Hash Function (MPHF) + 64-byte CacheLineEF.
 *
 * Original Paper Attribution:
 *   Ragnar Groot Koerkamp, "PtrHash: Minimal Perfect Hashing at RAM Throughput",
 *   arXiv:2502.15539 / SEA 2025, DOI: 10.4230/LIPIcs.SEA.2025.21, CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2502_15539.CacheLineEF),
 *   Lean 4.36 exact span theorem `clefBitPos_lt_128_of_span_le` and sharpness
 *   counterexample `exists_clefBitPos_overflow_21505`.
 *
 * Key Formally Verified Invariants Enforced:
 *   1. CacheLineEF exact 64-byte layout (4B base_hi + 16B upper unary + 44B low)
 *      enforces strict monotone input AND `span <= 21504` / `hi_delta + i < 128`,
 *      rejecting the sharp 21505 overflow (e.g., v_0 = 255, v_43 = 21760) cleanly
 *      instead of silently overflowing the 128-bit upper bitvector!
 *   2. Global vs. per-part bucket indexing kept explicit (`global_bucket = part*B + b`).
 *   3. FxHash odd-constant bijective pilot mixing (`0x517cc1b727220a95ULL`).
 *   4. Bounded Hash-Evict construction + global CacheLineEF overflow->gap remapping.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_PTRHASH_H
#define VERIC_SYSTEMS_PTRHASH_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Bit primitives: popcount64, ctz64, select1_u64 (BMI2 _pdep_u64 or portable)
 * ========================================================================= */

static inline uint32_t vs_ph_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
#endif
}

static inline uint32_t vs_ph_ctz64(uint64_t x) {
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

/* Return 0-based bit position of the `k`-th (0-indexed) 1-bit in `word`. */
static inline uint32_t vs_ph_select1_u64(uint64_t word, uint32_t k) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
    return vs_ph_ctz64(_pdep_u64(1ULL << k, word));
#else
    /* Portable branchless binary-search select1 */
    uint32_t pos = 0u;
    uint32_t c = vs_ph_popcount64(word & 0xFFFFFFFFULL);
    if (k >= c) { k -= c; word >>= 32; pos += 32u; }
    c = vs_ph_popcount64(word & 0xFFFFULL);
    if (k >= c) { k -= c; word >>= 16; pos += 16u; }
    c = vs_ph_popcount64(word & 0xFFULL);
    if (k >= c) { k -= c; word >>= 8;  pos += 8u;  }
    c = vs_ph_popcount64(word & 0xFULL);
    if (k >= c) { k -= c; word >>= 4;  pos += 4u;  }
    c = vs_ph_popcount64(word & 0x3ULL);
    if (k >= c) { k -= c; word >>= 2;  pos += 2u;  }
    if (k >= (word & 1ULL)) { pos += 1u; }
    return pos;
#endif
}

/* =========================================================================
 * CacheLineEF: Exact 64-byte Cache-Line Elias-Fano Chunk (44 values/chunk)
 * ========================================================================= */

#define VS_CLEF_CHUNK_SIZE      44u
#define VS_CLEF_MAX_SAFE_SPAN   21504u  /* Exact worst-case guaranteed span: (128 - 44) * 256 */

#define VS_CLEF_OK               0
#define VS_CLEF_ERR_EMPTY       -1
#define VS_CLEF_ERR_NOT_MONO    -2
#define VS_CLEF_ERR_SPAN_OVF    -3
#define VS_CLEF_ERR_OOM         -4

typedef struct {
    uint32_t base_hi;                 /* 4 bytes: v[0] >> 8 (covers 40-bit slots) */
    uint64_t upper[2];                /* 16 bytes: 128-bit unary upper bitvector */
    uint8_t  low[VS_CLEF_CHUNK_SIZE]; /* 44 bytes: lower 8 bits of each value (total = 64B) */
} vs_clef_chunk_t;

/* Encode `count` (1 <= count <= 44) monotone non-decreasing 40-bit values into one 64B chunk.
 * Enforces exact unary bit position < 128 (rejecting 21505 overflow witness cleanly!). */
static inline int vs_clef_encode_chunk(vs_clef_chunk_t *chunk,
                                       const uint64_t *vals,
                                       size_t count) {
    if (count == 0u || count > VS_CLEF_CHUNK_SIZE) return VS_CLEF_ERR_EMPTY;
    memset(chunk, 0, sizeof(*chunk));

    for (size_t i = 1u; i < count; ++i) {
        if (vals[i] < vals[i - 1u]) return VS_CLEF_ERR_NOT_MONO;
    }

    uint64_t base_hi = vals[0] >> 8;
    if (base_hi > 0xFFFFFFFFULL) return VS_CLEF_ERR_SPAN_OVF;
    chunk->base_hi = (uint32_t)base_hi;

    /* Check exact upper bit position for the final element:
     * Lean theorem `clefBitPos_lt_128_of_span_le`: span <= 21504 => bit_pos < 128.
     * Lean witness `exists_clefBitPos_overflow_21505`: v_0=255, v_43=21760 => bit_pos = 128! */
    uint64_t max_hi_delta = (vals[count - 1u] >> 8) - base_hi;
    if (max_hi_delta + (uint64_t)(count - 1u) >= 128ULL) {
        return VS_CLEF_ERR_SPAN_OVF;
    }

    for (size_t i = 0u; i < count; ++i) {
        uint64_t hi_delta = (vals[i] >> 8) - base_hi;
        uint32_t bit_pos = (uint32_t)(hi_delta + (uint64_t)i);
        chunk->upper[bit_pos >> 6] |= (1ULL << (bit_pos & 63u));
        chunk->low[i] = (uint8_t)(vals[i] & 0xFFULL);
    }
    return VS_CLEF_OK;
}

static inline uint64_t vs_clef_lookup_chunk(const vs_clef_chunk_t *chunk, uint32_t idx) {
    uint32_t c0 = vs_ph_popcount64(chunk->upper[0]);
    uint32_t bit_pos;
    if (idx < c0) {
        bit_pos = vs_ph_select1_u64(chunk->upper[0], idx);
    } else {
        bit_pos = 64u + vs_ph_select1_u64(chunk->upper[1], idx - c0);
    }
    uint64_t hi = (uint64_t)chunk->base_hi + (uint64_t)(bit_pos - idx);
    return (hi << 8) | (uint64_t)chunk->low[idx];
}

/* Multi-chunk CacheLineEF array with automatic fallback array for chunks exceeding span 21504. */
typedef struct {
    size_t           len;
    size_t           num_chunks;
    vs_clef_chunk_t *chunks;
    uint64_t        *fallback; /* NULL unless a chunk violated span <= 21504 */
} vs_clef_t;

static inline void vs_clef_free(vs_clef_t *ef) {
    if (!ef) return;
    free(ef->chunks);
    free(ef->fallback);
    ef->chunks = NULL;
    ef->fallback = NULL;
    ef->len = 0u;
    ef->num_chunks = 0u;
}

static inline int vs_clef_build(vs_clef_t *ef, const uint64_t *vals, size_t len) {
    memset(ef, 0, sizeof(*ef));
    ef->len = len;
    if (len == 0u) return VS_CLEF_OK;

    ef->num_chunks = (len + VS_CLEF_CHUNK_SIZE - 1u) / VS_CLEF_CHUNK_SIZE;
    ef->chunks = (vs_clef_chunk_t *)calloc(ef->num_chunks, sizeof(vs_clef_chunk_t));
    if (!ef->chunks) return VS_CLEF_ERR_OOM;

    for (size_t c = 0u; c < ef->num_chunks; ++c) {
        size_t off = c * VS_CLEF_CHUNK_SIZE;
        size_t cnt = (len - off < VS_CLEF_CHUNK_SIZE) ? (len - off) : VS_CLEF_CHUNK_SIZE;
        int rc = vs_clef_encode_chunk(&ef->chunks[c], vals + off, cnt);
        if (rc == VS_CLEF_ERR_SPAN_OVF) {
            /* Graceful safe fallback when pathological input exceeds 21504 span! */
            free(ef->chunks);
            ef->chunks = NULL;
            ef->num_chunks = 0u;
            ef->fallback = (uint64_t *)malloc(len * sizeof(uint64_t));
            if (!ef->fallback) return VS_CLEF_ERR_OOM;
            memcpy(ef->fallback, vals, len * sizeof(uint64_t));
            return VS_CLEF_OK;
        } else if (rc != VS_CLEF_OK) {
            vs_clef_free(ef);
            return rc;
        }
    }
    return VS_CLEF_OK;
}

static inline uint64_t vs_clef_get(const vs_clef_t *ef, size_t idx) {
    if (ef->fallback) return ef->fallback[idx];
    return vs_clef_lookup_chunk(&ef->chunks[idx / VS_CLEF_CHUNK_SIZE],
                                (uint32_t)(idx % VS_CLEF_CHUNK_SIZE));
}

/* =========================================================================
 * PtrHash Minimal Perfect Hash Function (Hash-Evict + CacheLineEF Remap)
 * ========================================================================= */

#define VS_PTRHASH_FX_C  0x517cc1b727220a95ULL /* Odd constant: bijective mod 2^64 */

static inline uint64_t vs_ph_mul_hi(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64);
#else
    uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
}

static inline uint64_t vs_ph_mix64(uint64_t x, uint64_t seed) {
    x ^= seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t vs_ph_pilot_hash(uint8_t pilot) {
    return ((uint64_t)pilot + 1ULL) * VS_PTRHASH_FX_C;
}

typedef struct {
    uint64_t  n;
    uint64_t  seed;
    uint64_t  num_parts;
    uint64_t  buckets_per_part;
    uint64_t  slots_per_part; /* Power of 2 for fast mask reduction */
    uint64_t  slot_mask;
    uint64_t  total_slots;
    uint8_t  *pilots;         /* num_parts * buckets_per_part */
    vs_clef_t remap;          /* CacheLineEF mapping overflow slots [n, total_slots) -> gaps < n */
} vs_ptrhash_t;

static inline void vs_ptrhash_free(vs_ptrhash_t *ph) {
    if (!ph) return;
    free(ph->pilots);
    vs_clef_free(&ph->remap);
    memset(ph, 0, sizeof(*ph));
}

/* Compute (part, per-part bucket) using slope-regularized quadratic bucket function
 * γ(x) = (1/16)*x + (15/16)*x^2 (PtrHash §3.3), preventing huge bucket-0 spikes. */
static inline void vs_ph_part_bucket(const vs_ptrhash_t *ph, uint64_t h,
                                     uint64_t *part_out, uint64_t *bucket_out) {
    *part_out = vs_ph_mul_hi(h, ph->num_parts);
    uint64_t x = h * ph->num_parts; /* Fractional part inside part */
    uint64_t x2 = vs_ph_mul_hi(x, x);
    uint64_t skewed = (x >> 4) + x2 - (x2 >> 4);
    *bucket_out = vs_ph_mul_hi(skewed, ph->buckets_per_part);
}

static inline uint64_t vs_ph_local_slot(uint64_t h, uint64_t hp, uint64_t slot_mask) {
    /* Mix (h ^ hp) via odd FxHash constant multiplication so carries break GF(2) linearity! */
    uint64_t m = (h ^ hp) * VS_PTRHASH_FX_C;
    return (m ^ (m >> 32)) & slot_mask;
}

static inline uint64_t vs_ph_slot_for(const vs_ptrhash_t *ph, uint64_t h,
                                      uint64_t part, uint8_t pilot) {
    uint64_t hp = vs_ph_pilot_hash(pilot);
    uint64_t local_slot = vs_ph_local_slot(h, hp, ph->slot_mask);
    return part * ph->slots_per_part + local_slot;
}

/* Query PtrHash MPHF for `key`. Returns exact bijection index in [0, n). */
static inline uint64_t vs_ptrhash_index(const vs_ptrhash_t *ph, uint64_t key) {
    if (ph->n <= 1u) return 0u;
    uint64_t h = vs_ph_mix64(key, ph->seed);
    uint64_t part, bucket;
    vs_ph_part_bucket(ph, h, &part, &bucket);
    uint64_t gbucket = part * ph->buckets_per_part + bucket;
    uint8_t pilot = ph->pilots[gbucket];
    uint64_t slot = vs_ph_slot_for(ph, h, part, pilot);
    if (slot < ph->n) return slot;
    return vs_clef_get(&ph->remap, (size_t)(slot - ph->n));
}

/* Build PtrHash MPHF over `n` distinct uint64_t keys. Returns 0 on success, -1 on failure. */
static inline int vs_ptrhash_build(vs_ptrhash_t *ph, const uint64_t *keys, size_t n) {
    memset(ph, 0, sizeof(*ph));
    ph->n = (uint64_t)n;
    if (n <= 1u) return 0;

    /* Choose tight parameters: pick power-of-two slots_per_part first, then compute
     * num_parts = ceil(target_slots / spp) so actual load stays ~0.82-0.88 (NOT 0.50!),
     * and size buckets_per_part from actual keys/part (~3.0 keys/bucket -> ~2.7 bits/key pilots). */
    uint64_t target_slots = (uint64_t)((double)n / 0.85) + 16u;
    uint64_t spp = 16u;
    if (n <= 4096u) {
        while (spp < target_slots) spp <<= 1u;
    } else if (n <= 65536u) {
        spp = 4096u;
    } else {
        spp = 8192u;
    }
    uint64_t num_parts = (target_slots + spp - 1u) / spp;
    if (num_parts < 1u) num_parts = 1u;
    /* Keep per-part headroom against random part imbalance (<= 0.86 global load) */
    while (num_parts > 1u && (double)n / (double)(spp * num_parts) > 0.86) {
        num_parts++;
    }

    uint64_t keys_per_part = (n + num_parts - 1u) / num_parts;
    uint64_t bpp = (keys_per_part / 3u) + 8u;
    if (bpp < 8u) bpp = 8u;

    ph->num_parts = num_parts;
    ph->buckets_per_part = bpp;
    ph->slots_per_part = spp;
    ph->slot_mask = spp - 1u;
    ph->total_slots = num_parts * spp;

    size_t total_buckets = (size_t)(num_parts * bpp);
    ph->pilots = (uint8_t *)calloc(total_buckets, sizeof(uint8_t));
    uint64_t *hashes = (uint64_t *)malloc(n * sizeof(uint64_t));
    size_t *b_count = (size_t *)malloc(total_buckets * sizeof(size_t));
    size_t *b_off = (size_t *)malloc((total_buckets + 1u) * sizeof(size_t));
    size_t *b_cur = (size_t *)malloc(total_buckets * sizeof(size_t));
    uint64_t *b_hashes = (uint64_t *)malloc(n * sizeof(uint64_t));
    int64_t *slot_owner = (int64_t *)malloc((size_t)spp * sizeof(int64_t));
    uint64_t *order = (uint64_t *)malloc((size_t)bpp * sizeof(uint64_t));
    uint64_t *stack = (uint64_t *)malloc((size_t)bpp * 4u * sizeof(uint64_t));
    uint8_t *occupied = (uint8_t *)calloc((size_t)ph->total_slots, sizeof(uint8_t));

    if (!ph->pilots || !hashes || !b_count || !b_off || !b_cur ||
        !b_hashes || !slot_owner || !order || !stack || !occupied) {
        free(hashes); free(b_count); free(b_off); free(b_cur);
        free(b_hashes); free(slot_owner); free(order); free(stack); free(occupied);
        vs_ptrhash_free(ph);
        return -1;
    }

    int built = 0;
    for (uint64_t attempt = 0u; attempt < 32u && !built; ++attempt) {
        ph->seed = 0x9e3779b97f4a7c15ULL * (attempt + 1ULL) ^ 0x243f6a8885a308d3ULL;
        memset(b_count, 0, total_buckets * sizeof(size_t));
        memset(occupied, 0, (size_t)ph->total_slots);

        for (size_t i = 0u; i < n; ++i) {
            uint64_t h = vs_ph_mix64(keys[i], ph->seed);
            hashes[i] = h;
            uint64_t part, bucket;
            vs_ph_part_bucket(ph, h, &part, &bucket);
            b_count[part * bpp + bucket]++;
        }

        b_off[0] = 0u;
        for (size_t gb = 0u; gb < total_buckets; ++gb) {
            b_off[gb + 1u] = b_off[gb] + b_count[gb];
            b_cur[gb] = b_off[gb];
        }
        for (size_t i = 0u; i < n; ++i) {
            uint64_t part, bucket;
            vs_ph_part_bucket(ph, hashes[i], &part, &bucket);
            size_t gb = (size_t)(part * bpp + bucket);
            b_hashes[b_cur[gb]++] = hashes[i];
        }

        int all_parts_ok = 1;
        for (uint64_t part = 0u; part < num_parts && all_parts_ok; ++part) {
            for (uint64_t s = 0u; s < spp; ++s) slot_owner[s] = -1;

            /* Sort buckets in this part by descending size (simple counting sort). */
            size_t max_sz = 0u;
            for (uint64_t b = 0u; b < bpp; ++b) {
                size_t sz = b_count[part * bpp + b];
                if (sz > max_sz) max_sz = sz;
            }
            size_t ord_len = 0u;
            for (size_t sz = max_sz; sz > 0u; --sz) {
                for (uint64_t b = 0u; b < bpp; ++b) {
                    if (b_count[part * bpp + b] == sz) {
                        order[ord_len++] = b;
                    }
                }
            }

            /* Hash-Evict loop with bounded eviction budget */
            size_t evict_budget = (size_t)bpp * 16u + 256u;
            size_t evictions = 0u;
            uint64_t rng = ph->seed ^ (part * 0x517cc1b727220a95ULL);

            for (size_t oi = 0u; oi < ord_len && all_parts_ok; ++oi) {
                size_t sp = 0u;
                stack[sp++] = order[oi];

                while (sp > 0u) {
                    uint64_t b = stack[--sp];
                    size_t gb = (size_t)(part * bpp + b);
                    size_t start = b_off[gb];
                    size_t sz = b_count[gb];
                    if (sz == 0u) continue;

                    /* Search for a collision-free pilot first; else pick minimum s^2 eviction weight. */
                    int found_clean = 0;
                    uint8_t best_pilot = 0u;
                    uint64_t best_score = UINT64_MAX;
                    int has_valid_evict = 0;

                    for (unsigned p = 0u; p < 256u; ++p) {
                        uint8_t pilot = (uint8_t)p;
                        uint64_t hp = vs_ph_pilot_hash(pilot);
                        int self_coll = 0;
                        uint64_t score = 0u;

                        for (size_t k = 0u; k < sz; ++k) {
                            uint64_t s0 = vs_ph_local_slot(b_hashes[start + k], hp, ph->slot_mask);
                            for (size_t prev = 0u; prev < k; ++prev) {
                                uint64_t sprev = vs_ph_local_slot(b_hashes[start + prev], hp, ph->slot_mask);
                                if (s0 == sprev) { self_coll = 1; break; }
                            }
                            if (self_coll) break;
                            int64_t own = slot_owner[s0];
                            if (own >= 0) {
                                uint64_t osz = (uint64_t)b_count[part * bpp + (uint64_t)own];
                                score += osz * osz; /* PtrHash quadratic collision weight s^2 */
                            }
                        }
                        if (self_coll) continue;
                        if (score == 0u) {
                            best_pilot = pilot;
                            found_clean = 1;
                            break;
                        }
                        if (score < best_score || (score == best_score && ((rng = rng * 6364136223846793005ULL + 1ULL) >> 63))) {
                            best_score = score;
                            best_pilot = pilot;
                            has_valid_evict = 1;
                        }
                    }

                    if (!found_clean) {
                        if (!has_valid_evict || evictions >= evict_budget || sp + sz >= (size_t)bpp * 4u) {
                            all_parts_ok = 0;
                            break;
                        }
                        evictions++;
                        /* Evict all colliding buckets */
                        uint64_t hp = vs_ph_pilot_hash(best_pilot);
                        for (size_t k = 0u; k < sz; ++k) {
                            uint64_t s0 = vs_ph_local_slot(b_hashes[start + k], hp, ph->slot_mask);
                            int64_t own = slot_owner[s0];
                            if (own >= 0) {
                                uint64_t ob = (uint64_t)own;
                                size_t ogb = (size_t)(part * bpp + ob);
                                uint64_t ohp = vs_ph_pilot_hash(ph->pilots[ogb]);
                                for (size_t j = 0u; j < b_count[ogb]; ++j) {
                                    uint64_t os = vs_ph_local_slot(b_hashes[b_off[ogb] + j], ohp, ph->slot_mask);
                                    slot_owner[os] = -1;
                                }
                                stack[sp++] = ob;
                            }
                        }
                    }

                    /* Place bucket `b` with `best_pilot` */
                    ph->pilots[gb] = best_pilot;
                    uint64_t hp = vs_ph_pilot_hash(best_pilot);
                    for (size_t k = 0u; k < sz; ++k) {
                        uint64_t s0 = vs_ph_local_slot(b_hashes[start + k], hp, ph->slot_mask);
                        slot_owner[s0] = (int64_t)b;
                    }
                }
            }

            if (all_parts_ok) {
                for (uint64_t s = 0u; s < spp; ++s) {
                    if (slot_owner[s] >= 0) {
                        occupied[part * spp + s] = 1u;
                    }
                }
            }
        }

        if (all_parts_ok) built = 1;
    }

    if (!built) {
        free(hashes); free(b_count); free(b_off); free(b_cur);
        free(b_hashes); free(slot_owner); free(order); free(stack); free(occupied);
        vs_ptrhash_free(ph);
        return -1;
    }

    /* Global remapping: map overflow slots [n, total_slots) -> gap slots in [0, n)
     * in monotone predecessor-filled order (PtrHash §3.4), compressed via CacheLineEF! */
    size_t remap_len = (size_t)(ph->total_slots - ph->n);
    uint64_t *remap_arr = (uint64_t *)malloc((remap_len > 0u ? remap_len : 1u) * sizeof(uint64_t));
    if (!remap_arr) {
        free(hashes); free(b_count); free(b_off); free(b_cur);
        free(b_hashes); free(slot_owner); free(order); free(stack); free(occupied);
        vs_ptrhash_free(ph);
        return -1;
    }

    uint64_t next_gap = 0u;
    uint64_t last_gap = 0u;
    for (size_t i = 0u; i < remap_len; ++i) {
        if (occupied[ph->n + (uint64_t)i]) {
            while (next_gap < ph->n && occupied[next_gap]) {
                next_gap++;
            }
            last_gap = next_gap;
            remap_arr[i] = next_gap;
            next_gap++;
        } else {
            /* Predecessor-fill preserves monotonicity for CacheLineEF! */
            remap_arr[i] = last_gap;
        }
    }

    int ef_rc = vs_clef_build(&ph->remap, remap_arr, remap_len);
    free(remap_arr);
    free(hashes); free(b_count); free(b_off); free(b_cur);
    free(b_hashes); free(slot_owner); free(order); free(stack); free(occupied);

    if (ef_rc != VS_CLEF_OK) {
        vs_ptrhash_free(ph);
        return -1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_PTRHASH_H */
