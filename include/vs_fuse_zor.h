/*
 * vs_fuse_zor.h — Single-Header C99 Implementation of 3-Wise Binary Fuse Filters
 *                 and Deterministic Zero-Retry ZOR Filters.
 *
 * Original Paper Attribution:
 *   1. Thomas Mueller Graf and Daniel Lemire,
 *      "Binary Fuse Filters: Fast and Smaller Than Xor Filters",
 *      arXiv:2201.01174 / ACM JEA 2022, DOI: 10.1145/3510449, CC BY 4.0.
 *   2. Antoine Limasset,
 *      "ZOR filters: fast and smaller than fuse filters",
 *      arXiv:2602.03525v1 (2026), CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2201_01174 & Papers.arxiv_2602_03525).
 *
 * Silent Bugs & Subtle Traps Fixed:
 *   1. 2-universal linear hash FPR = 100% trap (arXiv:2201.01174 §2, main.tex:176,
 *      witness `witness_twoUniversal_linearHash_fp_one`):
 *      Uses full nonlinear SplitMix64 mixing for fingerprints (NOT GF(2)-linear hashes
 *      which map key 0 to fingerprint 0 and collide with every empty/linear combination!).
 *   2. Segment-length exponent clamping at n = 1 (arXiv:2201.01174 Table 1):
 *      clamps exponent >= 0 so segment_length >= 1 for all n >= 1.
 *   3. ZOR deterministic 2-core intervention (arXiv:2602.03525 §2.2-2.6):
 *      never fails construction even on dense 2-cores — picks minimal-degree active cell
 *      (d_min >= 2), keeps one key and abandons the rest to unlock degree-1 cascades,
 *      and stores opportunistic remainder A' with optimal auxiliary width G* = F + ceil(log2(1/alpha)).
 *
 * Production Hardening (v1.2):
 *   - Compact byte-addressed `table8` storage for `fp_bits <= 8` (~9.44 bits/key instead of 18.87).
 *   - Automatic non-mutating key deduplication so duplicate/triplicate keys never cause build failure.
 *   - O(1) amortized degree-bucket + circular-cursor 2-core selection (eliminating O(N^2) scaling cliff).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_FUSE_ZOR_H
#define VERIC_SYSTEMS_FUSE_ZOR_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t vs_fz_mix64(uint64_t x, uint64_t seed) {
    uint64_t z = x + seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t vs_fz_mul_hi(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64);
#else
    uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo, p1 = a_lo * b_hi, p2 = a_hi * b_lo, p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
}

/* Self-contained O(n) non-mutating deduplication of `keys[0..n-1]`.
 * Uses 1-pass strictly-increasing fast path + constant-byte-skipping 8-bit LSD radix sort.
 * Returns freshly allocated deduplicated buffer (caller frees), setting `*out_n`. */
static inline uint64_t *vs_fz_dedup_keys(const uint64_t *keys, size_t n, size_t *out_n) {
    if (n == 0u) {
        *out_n = 0u;
        return NULL;
    }
    uint64_t *a = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!a) return NULL;

    uint64_t first = keys[0];
    uint64_t diff_mask = 0ULL;
    int strictly_inc = 1;
    a[0] = first;
    for (size_t i = 1u; i < n; ++i) {
        uint64_t v = keys[i];
        a[i] = v;
        diff_mask |= (v ^ first);
        if (v <= keys[i - 1u]) strictly_inc = 0;
    }
    if (strictly_inc) {
        *out_n = n;
        return a;
    }
    if (diff_mask == 0ULL) {
        *out_n = 1u;
        return a;
    }

    uint64_t *b = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!b) {
        free(a);
        return NULL;
    }

    uint64_t *src = a;
    uint64_t *dst = b;
    for (unsigned pass = 0u; pass < 8u; ++pass) {
        unsigned shift = pass * 8u;
        if (((diff_mask >> shift) & 0xFFULL) == 0ULL) continue;
        size_t counts[256];
        memset(counts, 0, sizeof(counts));
        for (size_t i = 0u; i < n; ++i) {
            counts[(src[i] >> shift) & 0xFFu]++;
        }
        size_t sum = 0u;
        for (size_t c = 0u; c < 256u; ++c) {
            size_t cnt = counts[c];
            counts[c] = sum;
            sum += cnt;
        }
        for (size_t i = 0u; i < n; ++i) {
            uint64_t v = src[i];
            dst[counts[(v >> shift) & 0xFFu]++] = v;
        }
        uint64_t *tmp = src;
        src = dst;
        dst = tmp;
    }

    size_t u = 1u;
    for (size_t i = 1u; i < n; ++i) {
        if (src[i] != src[u - 1u]) {
            src[u++] = src[i];
        }
    }
    free(dst);
    *out_n = u;
    return src;
}

/* =========================================================================
 * 3-Wise Binary Fuse Filter (8-bit compact uint8_t or 16-bit uint16_t)
 * ========================================================================= */

typedef struct {
    uint64_t seed;
    uint32_t seg_len;
    uint32_t seg_len_mask;
    uint32_t seg_count;
    uint32_t seg_count_len;
    uint32_t array_len;
    uint8_t  fp_bits;  /* 8 or 16 */
    uint8_t  *table8;  /* Allocated when fp_bits <= 8 (1 byte/slot -> ~9.44 bits/key) */
    uint16_t *table16; /* Allocated when fp_bits > 8 (2 bytes/slot -> ~18.87 bits/key) */
} vs_binary_fuse_t;

static inline size_t vs_binary_fuse_size_bytes(const vs_binary_fuse_t *bf) {
    if (!bf) return 0u;
    if (bf->table8) return (size_t)bf->array_len * sizeof(uint8_t);
    if (bf->table16) return (size_t)bf->array_len * sizeof(uint16_t);
    return 0u;
}

static inline void vs_binary_fuse_free(vs_binary_fuse_t *bf) {
    if (!bf) return;
    free(bf->table8);
    free(bf->table16);
    memset(bf, 0, sizeof(*bf));
}

static inline void vs_bf_locations(const vs_binary_fuse_t *bf, uint64_t hash,
                                   uint32_t *h0, uint32_t *h1, uint32_t *h2) {
    /* Pick starting segment index in [0, seg_count - 3] so consecutive segments
     * [seg0, seg1, seg2] are guaranteed strictly distinct AND within [0, array_len). */
    uint32_t seg_idx = (uint32_t)vs_fz_mul_hi(hash, (uint64_t)(bf->seg_count - 2u));
    uint32_t seg0 = seg_idx * bf->seg_len;
    uint32_t seg1 = seg0 + bf->seg_len;
    uint32_t seg2 = seg1 + bf->seg_len;
    uint64_t hh = hash;
    *h0 = seg0 + ((uint32_t)(hh) & bf->seg_len_mask);
    *h1 = seg1 + ((uint32_t)(hh >> 16) & bf->seg_len_mask);
    *h2 = seg2 + ((uint32_t)(hh >> 32) & bf->seg_len_mask);
}

static inline uint16_t vs_bf_fingerprint(uint64_t hash, uint8_t fp_bits) {
    uint64_t f = hash ^ (hash >> 32);
    return (fp_bits <= 8u) ? (uint16_t)(f & 0xFFULL) : (uint16_t)(f & 0xFFFFULL);
}

static inline uint32_t vs_bf_calc_seg_len(size_t n) {
    if (n <= 1u) return 4u; /* Clamped safe segment length >= 1 */
    double lg = log((double)n) / log(3.33) + 2.25;
    int exp = (int)floor(lg);
    if (exp < 2) exp = 2;
    if (exp > 18) exp = 18;
    return 1u << (unsigned)exp;
}

/* Internal core builder assuming `keys[0..n-1]` are either unique (`is_unique != 0`)
 * or deduplicated automatically on first peeling failure (`is_unique == 0`). */
static inline int vs_binary_fuse_build_internal(vs_binary_fuse_t *bf,
                                                const uint64_t *keys,
                                                size_t n,
                                                uint8_t fp_bits,
                                                int is_unique) {
    memset(bf, 0, sizeof(*bf));
    bf->fp_bits = (fp_bits <= 8u) ? 8u : 16u;
    if (n == 0u) {
        bf->seg_len = 1u;
        bf->seg_len_mask = 0u;
        bf->seg_count = 3u;
        bf->seg_count_len = 1u;
        bf->array_len = 3u;
        if (bf->fp_bits <= 8u) {
            bf->table8 = (uint8_t *)calloc(3u, sizeof(uint8_t));
            return bf->table8 ? 0 : -1;
        }
        bf->table16 = (uint16_t *)calloc(3u, sizeof(uint16_t));
        return bf->table16 ? 0 : -1;
    }

    double factor = (n < 100u) ? 1.50 : ((n < 10000u) ? 1.25 : 1.15);
    uint32_t seg_len = vs_bf_calc_seg_len(n);
    uint32_t cap = (uint32_t)ceil((double)n * factor) + 3u * seg_len;
    uint32_t seg_count = (cap + seg_len - 1u) / seg_len;
    if (seg_count < 3u) seg_count = 3u;
    uint32_t array_len = seg_count * seg_len;

    bf->seg_len = seg_len;
    bf->seg_len_mask = seg_len - 1u;
    bf->seg_count = seg_count;
    bf->seg_count_len = (seg_count - 2u) * seg_len;
    bf->array_len = array_len;

    /* Workspace for counter+XOR-mask peeling */
    uint64_t *xor_mask = (uint64_t *)malloc(array_len * sizeof(uint64_t));
    uint32_t *counts = (uint32_t *)malloc(array_len * sizeof(uint32_t));
    uint32_t *alone = (uint32_t *)malloc(array_len * sizeof(uint32_t));
    uint64_t *rev_hash = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint32_t *rev_slot = (uint32_t *)malloc(n * sizeof(uint32_t));
    int table_ok = 0;
    if (bf->fp_bits <= 8u) {
        bf->table8 = (uint8_t *)calloc(array_len, sizeof(uint8_t));
        table_ok = (bf->table8 != NULL);
    } else {
        bf->table16 = (uint16_t *)calloc(array_len, sizeof(uint16_t));
        table_ok = (bf->table16 != NULL);
    }

    if (!xor_mask || !counts || !alone || !rev_hash || !rev_slot || !table_ok) {
        free(xor_mask); free(counts); free(alone); free(rev_hash); free(rev_slot);
        vs_binary_fuse_free(bf);
        return -1;
    }

    int success = 0;
    for (uint64_t attempt = 0u; attempt < 64u && !success; ++attempt) {
        bf->seed = 0x517cc1b727220a95ULL * (attempt + 1ULL) ^ 0x9e3779b97f4a7c15ULL;
        memset(xor_mask, 0, array_len * sizeof(uint64_t));
        memset(counts, 0, array_len * sizeof(uint32_t));

        for (size_t i = 0u; i < n; ++i) {
            uint64_t h = vs_fz_mix64(keys[i], bf->seed);
            uint32_t h0, h1, h2;
            vs_bf_locations(bf, h, &h0, &h1, &h2);
            xor_mask[h0] ^= h; counts[h0]++;
            xor_mask[h1] ^= h; counts[h1]++;
            xor_mask[h2] ^= h; counts[h2]++;
        }

        size_t alone_len = 0u;
        for (uint32_t s = 0u; s < array_len; ++s) {
            if (counts[s] == 1u) alone[alone_len++] = s;
        }

        size_t peeled = 0u;
        while (alone_len > 0u) {
            uint32_t s = alone[--alone_len];
            if (counts[s] != 1u) continue;
            uint64_t h = xor_mask[s];
            uint32_t h0, h1, h2;
            vs_bf_locations(bf, h, &h0, &h1, &h2);

            rev_hash[peeled] = h;
            rev_slot[peeled] = s;
            peeled++;

            uint32_t locs[3] = {h0, h1, h2};
            for (int t = 0; t < 3; ++t) {
                uint32_t u = locs[t];
                xor_mask[u] ^= h;
                counts[u]--;
                if (counts[u] == 1u) alone[alone_len++] = u;
            }
        }

        if (peeled == n) {
            if (bf->table8) {
                memset(bf->table8, 0, array_len * sizeof(uint8_t));
                for (size_t idx = n; idx > 0u; --idx) {
                    uint64_t h = rev_hash[idx - 1u];
                    uint32_t primary = rev_slot[idx - 1u];
                    uint32_t h0, h1, h2;
                    vs_bf_locations(bf, h, &h0, &h1, &h2);
                    uint8_t fp = (uint8_t)((h ^ (h >> 32)) & 0xFFULL);
                    bf->table8[primary] = (uint8_t)(fp ^ bf->table8[h0] ^ bf->table8[h1] ^ bf->table8[h2]);
                }
            } else {
                memset(bf->table16, 0, array_len * sizeof(uint16_t));
                for (size_t idx = n; idx > 0u; --idx) {
                    uint64_t h = rev_hash[idx - 1u];
                    uint32_t primary = rev_slot[idx - 1u];
                    uint32_t h0, h1, h2;
                    vs_bf_locations(bf, h, &h0, &h1, &h2);
                    uint16_t fp = (uint16_t)((h ^ (h >> 32)) & 0xFFFFULL);
                    bf->table16[primary] = (uint16_t)(fp ^ bf->table16[h0] ^ bf->table16[h1] ^ bf->table16[h2]);
                }
            }
            success = 1;
        } else if (attempt == 0u && !is_unique) {
            /* Duplicate keys form unpeelable 2-cores on every seed! Deduplicate once
             * on the first failure (zero overhead on clean unique key sets). */
            size_t u_n = 0u;
            uint64_t *uniq = vs_fz_dedup_keys(keys, n, &u_n);
            if (!uniq) {
                free(xor_mask); free(counts); free(alone); free(rev_hash); free(rev_slot);
                vs_binary_fuse_free(bf);
                return -1;
            }
            if (u_n < n) {
                free(xor_mask); free(counts); free(alone); free(rev_hash); free(rev_slot);
                vs_binary_fuse_free(bf);
                int rc = vs_binary_fuse_build_internal(bf, uniq, u_n, fp_bits, 1);
                free(uniq);
                return rc;
            }
            free(uniq);
            is_unique = 1;
        }
    }

    free(xor_mask); free(counts); free(alone); free(rev_hash); free(rev_slot);
    if (!success) {
        vs_binary_fuse_free(bf);
        return -1;
    }
    return 0;
}

/* Build 3-wise Binary Fuse Filter over `keys[0..n-1]` (safely tolerates duplicate keys).
 * `fp_bits` must be 8 or 16. Returns 0 on success, -1 on failure. */
static inline int vs_binary_fuse_build(vs_binary_fuse_t *bf,
                                       const uint64_t *keys,
                                       size_t n,
                                       uint8_t fp_bits) {
    return vs_binary_fuse_build_internal(bf, keys, n, fp_bits, 0);
}

static inline int vs_binary_fuse_contains(const vs_binary_fuse_t *bf, uint64_t key) {
    uint64_t h = vs_fz_mix64(key, bf->seed);
    uint32_t h0, h1, h2;
    vs_bf_locations(bf, h, &h0, &h1, &h2);
    if (bf->table8) {
        uint8_t fp = (uint8_t)((h ^ (h >> 32)) & 0xFFULL);
        uint8_t got = (uint8_t)(bf->table8[h0] ^ bf->table8[h1] ^ bf->table8[h2]);
        return got == fp;
    }
    if (bf->table16) {
        uint16_t fp = (uint16_t)((h ^ (h >> 32)) & 0xFFFFULL);
        uint16_t got = (uint16_t)(bf->table16[h0] ^ bf->table16[h1] ^ bf->table16[h2]);
        return got == fp;
    }
    return 0;
}

/* =========================================================================
 * ZOR Filter (arXiv:2602.03525 — Zero-Retry Deterministic Peeling + Aux)
 *
 * Works even at tight load factors (e.g. m = 1.02 * n or m <= n!) where
 * standard Binary Fuse peeling stalls on a 2-core: deterministically breaks
 * 2-cores by keeping one key at a minimal-degree active cell and abandoning
 * its co-incident keys into an opportunistic auxiliary filter of width
 * G* = F + ceil(log2(1/alpha)).
 * ========================================================================= */

typedef struct {
    vs_binary_fuse_t main_stage;
    vs_binary_fuse_t aux_stage;
    size_t           abandoned_count;
    size_t           opportunistic_count;
    int              has_aux;
} vs_zor_filter_t;

static inline size_t vs_zor_size_bytes(const vs_zor_filter_t *zf) {
    if (!zf) return 0u;
    size_t sz = vs_binary_fuse_size_bytes(&zf->main_stage);
    if (zf->has_aux) sz += vs_binary_fuse_size_bytes(&zf->aux_stage);
    return sz;
}

static inline void vs_zor_free(vs_zor_filter_t *zf) {
    if (!zf) return;
    vs_binary_fuse_free(&zf->main_stage);
    vs_binary_fuse_free(&zf->aux_stage);
    memset(zf, 0, sizeof(*zf));
}

/* Compute optimal auxiliary fingerprint width G* = F + ceil(log2(1/alpha)) (App. A). */
static inline uint8_t vs_zor_optimal_aux_bits(uint8_t main_bits, double alpha) {
    if (alpha <= 0.0 || alpha >= 1.0) return (uint8_t)(main_bits + 7u);
    int delta = (int)ceil(log2(1.0 / alpha));
    if (delta < 1) delta = 1;
    int g = (int)main_bits + delta;
    return (g > 16) ? 16u : (uint8_t)g;
}

/* Build deterministic zero-retry ZOR filter at caller-specified density `overhead_ratio`
 * (e.g., 1.05 or even 0.98 to force 2-core intervention!). Safely deduplicates input keys
 * without mutating `keys`, uses compact `table8` for 8-bit fingerprints, and selects 2-core
 * intervention vertices in O(1) amortized time. Guarantees ZERO false negatives! */
static inline int vs_zor_build(vs_zor_filter_t *zf,
                               const uint64_t *keys,
                               size_t n,
                               uint8_t main_fp_bits,
                               double overhead_ratio) {
    memset(zf, 0, sizeof(*zf));
    if (n == 0u) return 0;

    /* Safely deduplicate input keys (preserves const `keys`, prevents duplicate 2-cores
     * and guarantees strictly distinct keys passed into `aux_stage`). */
    size_t u_n = 0u;
    uint64_t *uniq = vs_fz_dedup_keys(keys, n, &u_n);
    if (!uniq || u_n == 0u) {
        free(uniq);
        return -1;
    }

    vs_binary_fuse_t *bf = &zf->main_stage;
    bf->fp_bits = (main_fp_bits <= 8u) ? 8u : 16u;
    bf->seed = 0x243f6a8885a308d3ULL;

    uint32_t seg_len = vs_bf_calc_seg_len(u_n);
    if (seg_len > 64u && u_n < 2000u) seg_len = 16u;
    uint32_t target = (uint32_t)ceil((double)u_n * overhead_ratio);
    uint32_t seg_count = (target + seg_len - 1u) / seg_len;
    if (seg_count < 3u) seg_count = 3u;
    uint32_t array_len = seg_count * seg_len;

    bf->seg_len = seg_len;
    bf->seg_len_mask = seg_len - 1u;
    bf->seg_count = seg_count;
    bf->seg_count_len = (seg_count - 2u) * seg_len;
    bf->array_len = array_len;

    int table_ok = 0;
    if (bf->fp_bits <= 8u) {
        bf->table8 = (uint8_t *)calloc(array_len, sizeof(uint8_t));
        table_ok = (bf->table8 != NULL);
    } else {
        bf->table16 = (uint16_t *)calloc(array_len, sizeof(uint16_t));
        table_ok = (bf->table16 != NULL);
    }
    if (!table_ok) {
        free(uniq);
        return -1;
    }

    /* Explicit incidence lists for deterministic 2-core intervention (required by §2.8:
     * count+XOR cannot identify incident keys when degree >= 2). */
    uint64_t *hashes = (uint64_t *)malloc(u_n * sizeof(uint64_t));
    uint32_t *k_loc = (uint32_t *)malloc(u_n * 3u * sizeof(uint32_t));
    uint32_t *deg = (uint32_t *)calloc(array_len, sizeof(uint32_t));
    uint32_t *cell_off = (uint32_t *)malloc((array_len + 1u) * sizeof(uint32_t));
    uint32_t *cell_cur = (uint32_t *)malloc(array_len * sizeof(uint32_t));
    uint32_t *adj = (uint32_t *)malloc(u_n * 3u * sizeof(uint32_t));
    uint8_t  *key_state = (uint8_t *)calloc(u_n, sizeof(uint8_t)); /* 0=active, 1=peeled, 2=abandoned */
    uint32_t *deg1_q = (uint32_t *)malloc(array_len * sizeof(uint32_t));
    uint32_t *deg3_q = (uint32_t *)malloc(array_len * sizeof(uint32_t));
    uint32_t *rev_key = (uint32_t *)malloc(u_n * sizeof(uint32_t));
    uint32_t *rev_slot = (uint32_t *)malloc(u_n * sizeof(uint32_t));
    uint64_t *abandoned = (uint64_t *)malloc(u_n * sizeof(uint64_t));

    if (!hashes || !k_loc || !deg || !cell_off || !cell_cur ||
        !adj || !key_state || !deg1_q || !deg3_q || !rev_key || !rev_slot || !abandoned) {
        free(uniq);
        free(hashes); free(k_loc); free(deg); free(cell_off); free(cell_cur);
        free(adj); free(key_state); free(deg1_q); free(deg3_q);
        free(rev_key); free(rev_slot); free(abandoned);
        vs_zor_free(zf);
        return -1;
    }

    for (size_t i = 0u; i < u_n; ++i) {
        hashes[i] = vs_fz_mix64(uniq[i], bf->seed);
        uint32_t h0, h1, h2;
        vs_bf_locations(bf, hashes[i], &h0, &h1, &h2);
        k_loc[3u * i + 0u] = h0;
        k_loc[3u * i + 1u] = h1;
        k_loc[3u * i + 2u] = h2;
        deg[h0]++; deg[h1]++; deg[h2]++;
    }

    cell_off[0] = 0u;
    for (uint32_t u = 0u; u < array_len; ++u) {
        cell_off[u + 1u] = cell_off[u] + deg[u];
        cell_cur[u] = cell_off[u];
    }
    for (size_t i = 0u; i < u_n; ++i) {
        for (int t = 0; t < 3; ++t) {
            uint32_t u = k_loc[3u * i + (size_t)t];
            adj[cell_cur[u]++] = (uint32_t)i;
        }
    }

    /* `cell_cur` is dead after CSR construction: reuse it as `deg2_q` (0 extra bytes!).
     * Because degrees only ever decrement by 1, each cell enters deg1_q, deg2_q, deg3_q
     * at most once -> strictly O(array_len) total pushes & pops across the entire build! */
    uint32_t *deg2_q = cell_cur;
    size_t q1_len = 0u;
    size_t q2_len = 0u;
    size_t q3_len = 0u;
    for (uint32_t u = 0u; u < array_len; ++u) {
        uint32_t d = deg[u];
        if (d == 1u) deg1_q[q1_len++] = u;
        else if (d == 2u) deg2_q[q2_len++] = u;
        else if (d == 3u) deg3_q[q3_len++] = u;
    }

    size_t peeled = 0u;
    size_t ab_len = 0u;
    size_t active_remaining = u_n;
    uint32_t scan_cur = 0u; /* Circular cursor for deg >= 4 fallback (O(1) amortized) */

    while (active_remaining > 0u) {
        /* Standard peeling cascade while degree-1 cells exist */
        while (q1_len > 0u) {
            uint32_t u = deg1_q[--q1_len];
            if (deg[u] != 1u) continue;
            /* Find the unique active key incident to u */
            uint32_t found_k = UINT32_MAX;
            for (uint32_t p = cell_off[u]; p < cell_off[u + 1u]; ++p) {
                uint32_t k = adj[p];
                if (key_state[k] == 0u) { found_k = k; break; }
            }
            if (found_k == UINT32_MAX) continue;

            key_state[found_k] = 1u;
            active_remaining--;
            rev_key[peeled] = found_k;
            rev_slot[peeled] = u;
            peeled++;

            for (int t = 0; t < 3; ++t) {
                uint32_t v = k_loc[3u * found_k + (size_t)t];
                uint32_t nd = --deg[v];
                if (nd <= 3u) {
                    if (nd == 1u) deg1_q[q1_len++] = v;
                    else if (nd == 2u) deg2_q[q2_len++] = v;
                    else if (nd == 3u) deg3_q[q3_len++] = v;
                }
            }
        }

        if (active_remaining == 0u) break;

        /* O(1) amortized deterministic ZOR 2-core intervention:
         * 1. Prefer deg == 2 bucket (O(1) amortized pop).
         * 2. Else prefer deg == 3 bucket (O(1) amortized pop).
         * 3. Else advance circular cursor scan_cur (deg >= 4) with bounded 32-cell min-degree lookahead. */
        uint32_t best_u = UINT32_MAX;
        while (q2_len > 0u) {
            uint32_t u = deg2_q[--q2_len];
            if (deg[u] == 2u) { best_u = u; break; }
        }
        if (best_u == UINT32_MAX) {
            while (q3_len > 0u) {
                uint32_t u = deg3_q[--q3_len];
                if (deg[u] == 3u) { best_u = u; break; }
            }
        }
        if (best_u == UINT32_MAX) {
            uint32_t best_d = UINT32_MAX;
            uint32_t found_live = 0u;
            for (uint32_t steps = 0u; steps < array_len; ++steps) {
                uint32_t u = scan_cur;
                scan_cur++;
                if (scan_cur == array_len) scan_cur = 0u;
                uint32_t d = deg[u];
                if (d >= 2u) {
                    if (d < best_d) {
                        best_d = d;
                        best_u = u;
                        if (best_d <= 4u) break;
                    }
                    found_live++;
                    if (found_live >= 32u) break;
                }
            }
        }
        if (best_u == UINT32_MAX) break;

        /* Keep the first active key at best_u, abandon the other (deg - 1) active keys. */
        int kept_one = 0;
        for (uint32_t p = cell_off[best_u]; p < cell_off[best_u + 1u]; ++p) {
            uint32_t k = adj[p];
            if (key_state[k] != 0u) continue;
            if (!kept_one) {
                kept_one = 1;
                continue;
            }
            key_state[k] = 2u;
            active_remaining--;
            abandoned[ab_len++] = uniq[k];
            for (int t = 0; t < 3; ++t) {
                uint32_t v = k_loc[3u * k + (size_t)t];
                uint32_t nd = --deg[v];
                if (nd <= 3u) {
                    if (nd == 1u) deg1_q[q1_len++] = v;
                    else if (nd == 2u) deg2_q[q2_len++] = v;
                    else if (nd == 3u) deg3_q[q3_len++] = v;
                }
            }
        }
    }

    /* Reverse back-substitution for all peeled keys (exact zero FN on S \ A). */
    if (bf->table8) {
        for (size_t idx = peeled; idx > 0u; --idx) {
            uint32_t k = rev_key[idx - 1u];
            uint32_t primary = rev_slot[idx - 1u];
            uint64_t h = hashes[k];
            uint32_t h0 = k_loc[3u * k + 0u];
            uint32_t h1 = k_loc[3u * k + 1u];
            uint32_t h2 = k_loc[3u * k + 2u];
            uint8_t fp = (uint8_t)((h ^ (h >> 32)) & 0xFFULL);
            bf->table8[primary] = (uint8_t)(fp ^ bf->table8[h0] ^ bf->table8[h1] ^ bf->table8[h2]);
        }
    } else {
        for (size_t idx = peeled; idx > 0u; --idx) {
            uint32_t k = rev_key[idx - 1u];
            uint32_t primary = rev_slot[idx - 1u];
            uint64_t h = hashes[k];
            uint32_t h0 = k_loc[3u * k + 0u];
            uint32_t h1 = k_loc[3u * k + 1u];
            uint32_t h2 = k_loc[3u * k + 2u];
            uint16_t fp = (uint16_t)((h ^ (h >> 32)) & 0xFFFFULL);
            bf->table16[primary] = (uint16_t)(fp ^ bf->table16[h0] ^ bf->table16[h1] ^ bf->table16[h2]);
        }
    }

    /* Opportunistic skip (§2.4): only insert abandoned keys that fail main_stage query! */
    zf->abandoned_count = ab_len;
    size_t opp_len = 0u;
    for (size_t i = 0u; i < ab_len; ++i) {
        if (!vs_binary_fuse_contains(&zf->main_stage, abandoned[i])) {
            abandoned[opp_len++] = abandoned[i];
        }
    }
    zf->opportunistic_count = opp_len;

    int rc = 0;
    if (opp_len > 0u) {
        double alpha = (double)opp_len / (double)u_n;
        uint8_t aux_bits = vs_zor_optimal_aux_bits(bf->fp_bits, alpha);
        rc = vs_binary_fuse_build_internal(&zf->aux_stage, abandoned, opp_len, aux_bits, 1);
        if (rc == 0) zf->has_aux = 1;
    }

    free(uniq);
    free(hashes); free(k_loc); free(deg); free(cell_off); free(cell_cur);
    free(adj); free(key_state); free(deg1_q); free(deg3_q);
    free(rev_key); free(rev_slot); free(abandoned);

    if (rc != 0) {
        vs_zor_free(zf);
        return -1;
    }
    return 0;
}

static inline int vs_zor_contains(const vs_zor_filter_t *zf, uint64_t key) {
    if (vs_binary_fuse_contains(&zf->main_stage, key)) return 1;
    if (zf->has_aux) return vs_binary_fuse_contains(&zf->aux_stage, key);
    return 0;
}

/* Bug-reproduction helper: 2-universal linear hash over GF(2)^k (arXiv:2201.01174 §2,
 * `witness_twoUniversal_linearHash_fp_one`) maps absent key 0 to fingerprint 0 ALWAYS,
 * giving FPR = 100% whenever its 3 slots are untouched/zero! */
static inline uint8_t vs_bf_linear_hash_buggy(uint8_t matrix_rows[8], uint8_t key) {
    uint8_t out = 0u;
    for (int i = 0; i < 8; ++i) {
        uint8_t prod = (uint8_t)(matrix_rows[i] & key);
        /* Parity of prod */
        prod ^= (uint8_t)(prod >> 4);
        prod ^= (uint8_t)(prod >> 2);
        prod ^= (uint8_t)(prod >> 1);
        out |= (uint8_t)((prod & 1u) << i);
    }
    return out; /* Note: for key == 0, out == 0 for EVERY matrix_rows! */
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_FUSE_ZOR_H */
