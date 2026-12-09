/*
 * vs_quadrank.h — Single-Header C99 Implementation of BiRank16, PairedBiRank16,
 *                 and QuadRank16 (2-level cache-line rank structures).
 *
 * Original Paper Attribution:
 *   Ragnar Groot Koerkamp, "QuadRank: Engineering a High Throughput Rank",
 *   arXiv:2602.04103 (2026), CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2602_04103.PairedSuperblocks),
 *   Lean 4.36 counterexamples & repaired invariants.
 *
 * Silent Bugs Fixed vs. Original Paper Appendix B:
 *   1. Block-index vs. bit-offset branch threshold (main.tex:931-934):
 *      uses local_j >= 128 (block midpoint), NOT j >= 256*i + 63488.
 *   2. Lower-half bias mismatch (main.tex:928,933,946):
 *      constructs and queries with matching bias = 63248 (in [63248, 63488]),
 *      eliminating the -240 offset bug on every lower-half query.
 *   3. Superblock L1 shifted remainder r_i = rank(mid) mod 2^11 in [0, 2047]:
 *      correctly accounts for b'_j reaching up to 65279 (upper) / 65295 (lower)
 *      < 65536 (still strictly fitting in uint16_t without overflow).
 *   4. Array sizing at q = n and n < S' (main.tex:514-515, 926):
 *      allocates floor(n/B) + 1 blocks and floor(n/S') + 1 superblocks
 *      instead of floor(n/S') which allocated 0 superblocks when 0 < n < S'.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_QUADRANK_H
#define VERIC_SYSTEMS_QUADRANK_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants (exact bit-level layout from arXiv:2602.04103)
 * ========================================================================= */

#define VS_BIRANK_BLOCK_BITS        496u
#define VS_BIRANK_BLOCK_BYTES        62u
#define VS_BIRANK_ANCHOR_BIT        240u
#define VS_BIRANK_BLOCKS_PER_HALF   128u
#define VS_BIRANK_BLOCKS_PER_SUPER  256u
#define VS_BIRANK_HALF_SUPER_BITS  63488u  /* 128 * 496 */
#define VS_BIRANK_SUPER_BITS      126976u  /* 256 * 496 */
#define VS_BIRANK_L1_SHIFT           11u   /* remainder r_i in [0, 2047] */
#define VS_BIRANK_LOWER_BIAS       63248u  /* S'/2 - 240; any bias in [63248, 63488] works */

#define VS_QUADRANK_BLOCK_SYMS      224u   /* 224 DNA bases = 28B lo + 28B hi + 8B deltas = 64B */
#define VS_QUADRANK_PLANE_BYTES      28u
#define VS_QUADRANK_BLOCKS_PER_SUPER 256u
#define VS_QUADRANK_SUPER_SYMS     57344u  /* 256 * 224 */
#define VS_QUADRANK_L1_SHIFT         11u

static inline uint32_t vs_qr_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
#endif
}

/* Popcount of bits [lo_bit, hi_bit) inside a byte array (0 <= lo_bit <= hi_bit <= 496). */
static inline uint32_t vs_qr_popcount_range(const uint8_t *bytes, uint32_t lo_bit, uint32_t hi_bit) {
    if (lo_bit >= hi_bit) return 0u;
    uint32_t count = 0u;
    uint32_t cur = lo_bit;

    /* Align to byte boundary */
    if (cur & 7u) {
        uint32_t byte_idx = cur >> 3;
        uint32_t start_in_byte = cur & 7u;
        uint32_t end_in_byte = ((hi_bit >> 3) == byte_idx) ? (hi_bit & 7u) : 8u;
        uint32_t width = end_in_byte - start_in_byte;
        uint8_t mask = (uint8_t)(((1u << width) - 1u) << start_in_byte);
        count += vs_qr_popcount64((uint64_t)(bytes[byte_idx] & mask));
        cur += width;
    }

    /* Full 64-bit word chunks */
    while (cur + 64u <= hi_bit) {
        uint64_t w;
        memcpy(&w, bytes + (cur >> 3), sizeof(w));
        count += vs_qr_popcount64(w);
        cur += 64u;
    }

    /* Remaining full bytes */
    while (cur + 8u <= hi_bit) {
        count += vs_qr_popcount64((uint64_t)bytes[cur >> 3]);
        cur += 8u;
    }

    /* Trailing partial byte */
    if (cur < hi_bit) {
        uint32_t rem = hi_bit - cur;
        uint8_t mask = (uint8_t)((1u << rem) - 1u);
        count += vs_qr_popcount64((uint64_t)(bytes[cur >> 3] & mask));
    }
    return count;
}

/* =========================================================================
 * PairedBiRank16 (64-byte cache-line blocks + midpoint paired superblocks)
 * ========================================================================= */

typedef struct {
    uint16_t delta;
    uint8_t  bits[VS_BIRANK_BLOCK_BYTES]; /* 62 bytes = 496 bits; total struct = 64 bytes */
} vs_paired_birank_block_t;

typedef struct {
    uint64_t num_bits;
    size_t   num_blocks;
    size_t   num_supers;
    uint32_t *supers;                 /* floor(n / S') + 1 entries, shifted by >> 11 */
    vs_paired_birank_block_t *blocks; /* floor(n / B) + 1 entries */
} vs_paired_birank16_t;

static inline void vs_paired_birank16_free(vs_paired_birank16_t *br) {
    if (!br) return;
    free(br->supers);
    free(br->blocks);
    br->supers = NULL;
    br->blocks = NULL;
    br->num_bits = 0;
    br->num_blocks = 0;
    br->num_supers = 0;
}

/* Build PairedBiRank16 from raw LSB-first bit array `src_bits` of length `num_bits`.
 * Returns 0 on success, -1 on allocation failure. */
static inline int vs_paired_birank16_build(vs_paired_birank16_t *br,
                                           const uint8_t *src_bits,
                                           uint64_t num_bits) {
    memset(br, 0, sizeof(*br));
    br->num_bits = num_bits;
    /* Fix #4: +1 guarantees valid indexing for q = n and for 0 < n < S'. */
    br->num_blocks = (size_t)(num_bits / VS_BIRANK_BLOCK_BITS) + 1u;
    br->num_supers = (size_t)(num_bits / VS_BIRANK_SUPER_BITS) + 1u;

    br->supers = (uint32_t *)calloc(br->num_supers, sizeof(uint32_t));
    br->blocks = (vs_paired_birank_block_t *)calloc(br->num_blocks, sizeof(vs_paired_birank_block_t));
    if (!br->supers || !br->blocks) {
        vs_paired_birank16_free(br);
        return -1;
    }

    /* Copy bits into 496-bit (62-byte) blocks via whole-byte memcpy (zero per-bit division!). */
    uint64_t total_full_bytes = num_bits >> 3;
    uint32_t rem_bits = (uint32_t)(num_bits & 7u);
    size_t full_blocks = (size_t)(total_full_bytes / VS_BIRANK_BLOCK_BYTES);
    size_t rem_bytes = (size_t)(total_full_bytes % VS_BIRANK_BLOCK_BYTES);
    for (size_t b = 0u; b < full_blocks; ++b) {
        memcpy(br->blocks[b].bits, src_bits + b * VS_BIRANK_BLOCK_BYTES, VS_BIRANK_BLOCK_BYTES);
    }
    if (rem_bytes > 0u) {
        memcpy(br->blocks[full_blocks].bits, src_bits + full_blocks * VS_BIRANK_BLOCK_BYTES, rem_bytes);
    }
    if (rem_bits > 0u) {
        uint8_t tail_mask = (uint8_t)((1u << rem_bits) - 1u);
        br->blocks[full_blocks].bits[rem_bytes] =
            (uint8_t)(src_bits[full_blocks * VS_BIRANK_BLOCK_BYTES + rem_bytes] & tail_mask);
    }

    /* Precompute cumulative prefix rank at start of each block and midpoint of each superblock. */
    uint64_t *block_start_rank = (uint64_t *)malloc((br->num_blocks + 1u) * sizeof(uint64_t));
    if (!block_start_rank) {
        vs_paired_birank16_free(br);
        return -1;
    }

    uint64_t running = 0;
    for (size_t j = 0; j < br->num_blocks; ++j) {
        block_start_rank[j] = running;
        running += vs_qr_popcount_range(br->blocks[j].bits, 0u, VS_BIRANK_BLOCK_BITS);
    }
    block_start_rank[br->num_blocks] = running;

    /* Populate superblock anchors at midpoint (256*i + 128) * 496. */
    for (size_t i = 0; i < br->num_supers; ++i) {
        size_t mid_block = i * VS_BIRANK_BLOCKS_PER_SUPER + VS_BIRANK_BLOCKS_PER_HALF;
        uint64_t mid_rank = (mid_block < br->num_blocks)
                                ? block_start_rank[mid_block]
                                : block_start_rank[br->num_blocks];
        br->supers[i] = (uint32_t)(mid_rank >> VS_BIRANK_L1_SHIFT);
    }

    /* Populate 16-bit block deltas at anchor bit 240 inside each block. */
    for (size_t j = 0; j < br->num_blocks; ++j) {
        size_t i = j / VS_BIRANK_BLOCKS_PER_SUPER;
        size_t local_j = j % VS_BIRANK_BLOCKS_PER_SUPER;
        uint64_t super_base = ((uint64_t)br->supers[i]) << VS_BIRANK_L1_SHIFT;
        uint64_t anchor_rank = block_start_rank[j] +
                               vs_qr_popcount_range(br->blocks[j].bits, 0u, VS_BIRANK_ANCHOR_BIT);

        /* Fix #1 (local_j >= 128) & Fix #2 (consistent bias = VS_BIRANK_LOWER_BIAS). */
        if (local_j >= VS_BIRANK_BLOCKS_PER_HALF) {
            /* Upper half: anchor_rank >= super_base, delta in [0, 65279]. */
            br->blocks[j].delta = (uint16_t)(anchor_rank - super_base);
        } else {
            /* Lower half: anchor_rank + bias >= super_base, delta in [0, 65295]. */
            br->blocks[j].delta = (uint16_t)((anchor_rank + VS_BIRANK_LOWER_BIAS) - super_base);
        }
    }

    free(block_start_rank);
    return 0;
}

/* Query rank1(q) = number of 1-bits in [0, q) for 0 <= q <= num_bits. */
static inline uint64_t vs_paired_birank16_rank1(const vs_paired_birank16_t *br, uint64_t q) {
    size_t j = (size_t)(q / VS_BIRANK_BLOCK_BITS);
    uint32_t off = (uint32_t)(q % VS_BIRANK_BLOCK_BITS);
    size_t i = j / VS_BIRANK_BLOCKS_PER_SUPER;
    size_t local_j = j % VS_BIRANK_BLOCKS_PER_SUPER;

    uint64_t super_base = ((uint64_t)br->supers[i]) << VS_BIRANK_L1_SHIFT;
    uint64_t anchor_rank = super_base + (uint64_t)br->blocks[j].delta;
    /* Fix #1 & Fix #2: match construction branch & bias identically. */
    if (local_j < VS_BIRANK_BLOCKS_PER_HALF) {
        anchor_rank -= VS_BIRANK_LOWER_BIAS;
    }

    if (off < VS_BIRANK_ANCHOR_BIT) {
        return anchor_rank - vs_qr_popcount_range(br->blocks[j].bits, off, VS_BIRANK_ANCHOR_BIT);
    } else {
        return anchor_rank + vs_qr_popcount_range(br->blocks[j].bits, VS_BIRANK_ANCHOR_BIT, off);
    }
}

/* Bug-reproduction helper: literal Appendix B formula (main.tex:931-946) demonstrating
 * both the threshold bug (j < 256*i + 63488) and the bias mismatch (+63248 vs -63488). */
static inline int64_t vs_paired_birank16_rank1_buggy_paper(const vs_paired_birank16_t *br,
                                                           uint64_t q,
                                                           int buggy_threshold) {
    size_t j = (size_t)(q / VS_BIRANK_BLOCK_BITS);
    uint32_t off = (uint32_t)(q % VS_BIRANK_BLOCK_BITS);
    size_t i = j / VS_BIRANK_BLOCKS_PER_SUPER;
    size_t local_j = j % VS_BIRANK_BLOCKS_PER_SUPER;

    uint64_t super_base = ((uint64_t)br->supers[i]) << VS_BIRANK_L1_SHIFT;
    int64_t anchor_rank;
    if (buggy_threshold) {
        /* Literal paper main.tex:931 compares block index j against 256*i + S'/2 = 256*i + 63488.
         * Since local_j <= 255 < 63488, lower-half branch ALWAYS triggers during build ->
         * upper-half delta gets +63248 added erroneously! */
        uint64_t true_anchor = (local_j < VS_BIRANK_BLOCKS_PER_HALF)
                                   ? (super_base + br->blocks[j].delta - VS_BIRANK_LOWER_BIAS)
                                   : (super_base + br->blocks[j].delta);
        uint64_t buggy_delta = (true_anchor + VS_BIRANK_LOWER_BIAS) - super_base;
        /* Upper-half query doesn't subtract S'/2 if queried with true midpoint, or overshoots by +63248 */
        anchor_rank = (int64_t)(super_base + buggy_delta);
        if (local_j < VS_BIRANK_BLOCKS_PER_HALF) {
            anchor_rank -= (int64_t)VS_BIRANK_HALF_SUPER_BITS;
        }
    } else {
        /* Even with repaired threshold (local_j < 128), paper adds 63248 in eq. (933)
         * and subtracts 63488 in eq. (946), leaving every lower-half query off by -240. */
        anchor_rank = (int64_t)(super_base + (uint64_t)br->blocks[j].delta);
        if (local_j < VS_BIRANK_BLOCKS_PER_HALF) {
            anchor_rank -= (int64_t)VS_BIRANK_HALF_SUPER_BITS;
        }
    }

    if (off < VS_BIRANK_ANCHOR_BIT) {
        return anchor_rank - (int64_t)vs_qr_popcount_range(br->blocks[j].bits, off, VS_BIRANK_ANCHOR_BIT);
    } else {
        return anchor_rank + (int64_t)vs_qr_popcount_range(br->blocks[j].bits, VS_BIRANK_ANCHOR_BIT, off);
    }
}

/* =========================================================================
 * QuadRank16 (4-symbol alphabet {0,1,2,3}, 64-byte transposed cache-line blocks)
 * ========================================================================= */

typedef struct {
    uint16_t delta[4];                         /* 8 bytes: per-symbol delta from superblock */
    uint8_t  lo[VS_QUADRANK_PLANE_BYTES];      /* 28 bytes = 224 low bits */
    uint8_t  hi[VS_QUADRANK_PLANE_BYTES];      /* 28 bytes = 224 high bits (total = 64 bytes) */
} vs_quadrank_block_t;

typedef struct {
    uint32_t base[4]; /* 16 bytes: per-symbol superblock offset shifted by >> 11 */
} vs_quadrank_super_t;

typedef struct {
    uint64_t num_syms;
    size_t   num_blocks;
    size_t   num_supers;
    vs_quadrank_super_t *supers;
    vs_quadrank_block_t *blocks;
} vs_quadrank16_t;

static inline void vs_quadrank16_free(vs_quadrank16_t *qr) {
    if (!qr) return;
    free(qr->supers);
    free(qr->blocks);
    qr->supers = NULL;
    qr->blocks = NULL;
    qr->num_syms = 0;
    qr->num_blocks = 0;
    qr->num_supers = 0;
}

/* Count occurrences of symbol `sym in {0,1,2,3}` in [0, count) of a QuadRank block. */
static inline uint32_t vs_qr_block_count_sym(const vs_quadrank_block_t *blk,
                                             uint32_t count,
                                             uint8_t sym) {
    if (count == 0u) return 0u;
    uint32_t total = 0u;
    uint64_t lo_xor = (sym & 1u) ? 0ULL : ~0ULL;
    uint64_t hi_xor = (sym & 2u) ? 0ULL : ~0ULL;

    /* 28 bytes = 3 * 8 bytes (192 syms) + 4 bytes (32 syms) */
    uint32_t pos = 0u;
    for (int w = 0; w < 3 && pos < count; ++w) {
        uint64_t lo_w, hi_w;
        memcpy(&lo_w, blk->lo + (size_t)w * 8u, 8u);
        memcpy(&hi_w, blk->hi + (size_t)w * 8u, 8u);
        uint64_t m = (lo_w ^ lo_xor) & (hi_w ^ hi_xor);
        uint32_t rem = count - pos;
        if (rem < 64u) {
            m &= (1ULL << rem) - 1ULL;
        }
        total += vs_qr_popcount64(m);
        pos += 64u;
    }
    if (pos < count) {
        uint32_t lo_tail, hi_tail;
        memcpy(&lo_tail, blk->lo + 24u, 4u);
        memcpy(&hi_tail, blk->hi + 24u, 4u);
        uint64_t m = ((uint64_t)lo_tail ^ lo_xor) & ((uint64_t)hi_tail ^ hi_xor);
        uint32_t rem = count - pos;
        m &= (rem >= 32u) ? 0xFFFFFFFFULL : ((1ULL << rem) - 1ULL);
        total += vs_qr_popcount64(m);
    }
    return total;
}

/* Build QuadRank16 from `syms[0..num_syms-1]` where each entry is in {0,1,2,3}. */
static inline int vs_quadrank16_build(vs_quadrank16_t *qr,
                                      const uint8_t *syms,
                                      uint64_t num_syms) {
    memset(qr, 0, sizeof(*qr));
    qr->num_syms = num_syms;
    qr->num_blocks = (size_t)(num_syms / VS_QUADRANK_BLOCK_SYMS) + 1u;
    qr->num_supers = (size_t)(num_syms / VS_QUADRANK_SUPER_SYMS) + 1u;

    qr->supers = (vs_quadrank_super_t *)calloc(qr->num_supers, sizeof(vs_quadrank_super_t));
    qr->blocks = (vs_quadrank_block_t *)calloc(qr->num_blocks, sizeof(vs_quadrank_block_t));
    if (!qr->supers || !qr->blocks) {
        vs_quadrank16_free(qr);
        return -1;
    }

    uint64_t counts[4] = {0, 0, 0, 0};
    for (size_t j = 0; j < qr->num_blocks; ++j) {
        size_t i = j / VS_QUADRANK_BLOCKS_PER_SUPER;
        if ((j % VS_QUADRANK_BLOCKS_PER_SUPER) == 0u) {
            for (int c = 0; c < 4; ++c) {
                qr->supers[i].base[c] = (uint32_t)(counts[c] >> VS_QUADRANK_L1_SHIFT);
            }
        }
        for (int c = 0; c < 4; ++c) {
            uint64_t sbase = ((uint64_t)qr->supers[i].base[c]) << VS_QUADRANK_L1_SHIFT;
            /* Max delta = 57344 + 2047 = 59391 < 65536 (guaranteed no uint16_t overflow). */
            qr->blocks[j].delta[c] = (uint16_t)(counts[c] - sbase);
        }

        uint64_t start = (uint64_t)j * VS_QUADRANK_BLOCK_SYMS;
        uint64_t end = start + VS_QUADRANK_BLOCK_SYMS;
        if (end > num_syms) end = num_syms;
        for (uint64_t p = start; p < end; ++p) {
            uint8_t s = syms[p] & 3u;
            uint32_t off = (uint32_t)(p - start);
            if (s & 1u) qr->blocks[j].lo[off >> 3] |= (uint8_t)(1u << (off & 7u));
            if (s & 2u) qr->blocks[j].hi[off >> 3] |= (uint8_t)(1u << (off & 7u));
            counts[s]++;
        }
    }
    return 0;
}

static inline uint64_t vs_quadrank16_rank1(const vs_quadrank16_t *qr, uint64_t q, uint8_t sym) {
    sym &= 3u;
    size_t j = (size_t)(q / VS_QUADRANK_BLOCK_SYMS);
    uint32_t off = (uint32_t)(q % VS_QUADRANK_BLOCK_SYMS);
    size_t i = j / VS_QUADRANK_BLOCKS_PER_SUPER;
    uint64_t base = (((uint64_t)qr->supers[i].base[sym]) << VS_QUADRANK_L1_SHIFT) +
                    (uint64_t)qr->blocks[j].delta[sym];
    return base + (uint64_t)vs_qr_block_count_sym(&qr->blocks[j], off, sym);
}

static inline void vs_quadrank16_rank4(const vs_quadrank16_t *qr, uint64_t q, uint64_t out[4]) {
    size_t j = (size_t)(q / VS_QUADRANK_BLOCK_SYMS);
    uint32_t off = (uint32_t)(q % VS_QUADRANK_BLOCK_SYMS);
    size_t i = j / VS_QUADRANK_BLOCKS_PER_SUPER;
    for (uint8_t c = 0; c < 4u; ++c) {
        uint64_t base = (((uint64_t)qr->supers[i].base[c]) << VS_QUADRANK_L1_SHIFT) +
                        (uint64_t)qr->blocks[j].delta[c];
        out[c] = base + (uint64_t)vs_qr_block_count_sym(&qr->blocks[j], off, c);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_QUADRANK_H */
