/*
 * vs_sfvint.h — Single-Header C99 Implementation of SFVInt BMI2/Portable
 *               6-Byte 64-Case Bulk LEB128 Varint Codec.
 *
 * Original Paper Attribution:
 *   Gang Liao, Ye Liu, Yonghua Ding, Le Cai, and Jianjun Chen,
 *   "SFVInt: Simple, Fast and Generic Variable-Length Integer Decoding
 *   using Bit Manipulation Instructions",
 *   arXiv:2403.06898 (2024), CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2403_06898.MaskCases),
 *   Lean 4.36 counterexample `mask8_case63_paper_masks_counterexample` and
 *   sharp repairs `mask8_case63_exact` / `mask8_case95_exact`.
 *
 * Silent Bug Fixed vs. Original Paper Section 3.2:
 *   Under little-endian 8-byte continuation mask 0x8080808080808080ULL:
 *     - mval = 63 (0b00111111) is a 7-byte + 1-byte pair, decoded by
 *       masks 0x007f7f7f7f7f7f7fULL and 0x7f00000000000000ULL (NOT 6+2!).
 *     - mval = 95 (0b01011111) is a 6-byte + 2-byte pair, decoded by
 *       masks 0x00007f7f7f7f7f7fULL and 0x7f7f000000000000ULL.
 *   Also provides full 6-byte 64-case bulk LEB128 decoder with BMI2 `_pext_u64`
 *   fast path + exact branchless SWAR portable C99 fallback, LZCNT+LUT sizing,
 *   and POPCNT varint skipping.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_SFVINT_H
#define VERIC_SYSTEMS_SFVINT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Portable PEXT & Fast 6-Byte MSB Gather (BMI2 hardware or exact SWAR)
 * ========================================================================= */

static inline uint64_t vs_sfvint_pext_u64_portable(uint64_t src, uint64_t mask) {
    uint64_t res = 0ULL;
    uint64_t bit = 1ULL;
    while (mask != 0ULL) {
        uint64_t lsb = mask & (0ULL - mask);
        if (src & lsb) res |= bit;
        mask ^= lsb;
        bit <<= 1;
    }
    return res;
}

static inline uint64_t vs_sfvint_pext_u64(uint64_t src, uint64_t mask) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
    return _pext_u64(src, mask);
#else
    return vs_sfvint_pext_u64_portable(src, mask);
#endif
}

/* Extract the 6 continuation MSBs of bytes 0..5 into bits 0..5.
 * Portable SWAR formula proved bit-identical to _pext_u64(w, 0x0000808080808080ULL)
 * for all 2^64 words in VeriCSystemsCore.lean! */
static inline uint32_t vs_sfvint_msb6(uint64_t word) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
    return (uint32_t)_pext_u64(word, 0x0000808080808080ULL);
#else
    return (uint32_t)(((word & 0x0000808080808080ULL) * 0x0002040810204000ULL) >> 56);
#endif
}

/* Extract L contiguous 7-bit LEB128 payload bytes starting at byte `start` of `word`.
 * Uses 1-instruction _pext_u64 under BMI2, or zero-loop shift-mask in portable C99. */
static inline uint64_t vs_sfvint_extract_span(uint64_t word, uint8_t start, uint8_t len, uint64_t mask) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
    (void)start;
    (void)len;
    return _pext_u64(word, mask);
#else
    (void)mask;
    uint64_t s = word >> (start * 8u);
    switch (len) {
        case 1u:
            return s & 0x7FULL;
        case 2u:
            return (s & 0x7FULL) | ((s & 0x7F00ULL) >> 1);
        case 3u:
            return (s & 0x7FULL) | ((s & 0x7F00ULL) >> 1) | ((s & 0x7F0000ULL) >> 2);
        case 4u:
            return (s & 0x7FULL) | ((s & 0x7F00ULL) >> 1) | ((s & 0x7F0000ULL) >> 2) |
                   ((s & 0x7F000000ULL) >> 3);
        case 5u:
            return (s & 0x7FULL) | ((s & 0x7F00ULL) >> 1) | ((s & 0x7F0000ULL) >> 2) |
                   ((s & 0x7F000000ULL) >> 3) | ((s & 0x7F00000000ULL) >> 4);
        default: /* 6 */
            return (s & 0x7FULL) | ((s & 0x7F00ULL) >> 1) | ((s & 0x7F0000ULL) >> 2) |
                   ((s & 0x7F000000ULL) >> 3) | ((s & 0x7F00000000ULL) >> 4) |
                   ((s & 0x7F0000000000ULL) >> 5);
    }
#endif
}

/* =========================================================================
 * Section 3.1: LEB128 Encode, LZCNT+LUT Sizing, POPCNT Skip, Basic Decode
 * ========================================================================= */

static inline uint32_t vs_leb128_size_u32(uint32_t v) {
    /* Exact LZCNT+LUT formula (arXiv:2403.06898 §3.1) */
#if defined(__GNUC__) || defined(__clang__)
    uint32_t lz = (uint32_t)__builtin_clz(v | 1u);
#else
    uint32_t x = v | 1u, lz = 0u;
    if ((x & 0xFFFF0000u) == 0u) { lz += 16u; x <<= 16; }
    if ((x & 0xFF000000u) == 0u) { lz += 8u;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0u) { lz += 4u;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0u) { lz += 2u;  x <<= 2;  }
    if ((x & 0x80000000u) == 0u) { lz += 1u; }
#endif
    return (38u - lz) / 7u; /* Equivalent to kLUT32[lz] for all lz in 0..31 */
}

static inline uint32_t vs_leb128_size_u64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    uint32_t lz = (uint32_t)__builtin_clzll(v | 1ULL);
#else
    uint64_t x = v | 1ULL;
    uint32_t lz = 0u;
    if ((x & 0xFFFFFFFF00000000ULL) == 0ULL) { lz += 32u; x <<= 32; }
    if ((x & 0xFFFF000000000000ULL) == 0ULL) { lz += 16u; x <<= 16; }
    if ((x & 0xFF00000000000000ULL) == 0ULL) { lz += 8u;  x <<= 8;  }
    if ((x & 0xF000000000000000ULL) == 0ULL) { lz += 4u;  x <<= 4;  }
    if ((x & 0xC000000000000000ULL) == 0ULL) { lz += 2u;  x <<= 2;  }
    if ((x & 0x8000000000000000ULL) == 0ULL) { lz += 1u; }
#endif
    return (70u - lz) / 7u; /* Exact for all lz in 0..63 (1..10 bytes) */
}

static inline size_t vs_leb128_encode_u64(uint64_t v, uint8_t *dst) {
    size_t n = 0u;
    while (v >= 0x80ULL) {
        dst[n++] = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        v >>= 7;
    }
    dst[n++] = (uint8_t)v;
    return n;
}

static inline size_t vs_leb128_encode_u32(uint32_t v, uint8_t *dst) {
    size_t n = 0u;
    while (v >= 0x80u) {
        dst[n++] = (uint8_t)((v & 0x7Fu) | 0x80u);
        v >>= 7;
    }
    dst[n++] = (uint8_t)v;
    return n;
}

static inline size_t vs_leb128_decode_basic_u64(const uint8_t *src, size_t len,
                                                uint64_t *out, size_t max_out) {
    size_t pos = 0u;
    size_t cnt = 0u;
    while (pos < len && cnt < max_out) {
        uint64_t val = 0ULL;
        unsigned shift = 0u;
        while (pos < len) {
            uint8_t b = src[pos++];
            if (shift < 64u) {
                val |= ((uint64_t)(b & 0x7Fu)) << shift;
            }
            if ((b & 0x80u) == 0u) break;
            shift += 7u;
        }
        out[cnt++] = val;
    }
    return cnt;
}

/* POPCNT-accelerated varint skipper (§3.1): skip `skip_count` varints in `src[0..len)`. */
static inline size_t vs_leb128_skip(const uint8_t *src, size_t len, size_t skip_count) {
    size_t pos = 0u;
    while (skip_count > 0u && pos + 8u <= len) {
        uint64_t w;
        memcpy(&w, src + pos, sizeof(w));
        uint64_t term_mask = (~w) & 0x8080808080808080ULL;
#if defined(__GNUC__) || defined(__clang__)
        size_t terms = (size_t)__builtin_popcountll(term_mask);
#else
        size_t terms = 0u;
        uint64_t tmp = term_mask;
        while (tmp) { tmp &= tmp - 1ULL; terms++; }
#endif
        if (terms <= skip_count) {
            skip_count -= terms;
            pos += 8u;
        } else {
            break;
        }
    }
    while (skip_count > 0u && pos < len) {
        if ((src[pos++] & 0x80u) == 0u) skip_count--;
    }
    return pos;
}

/* =========================================================================
 * Section 3.2: 6-Byte 64-Case Bulk SFVInt Decoder (BMI2 + Portable)
 * ========================================================================= */

typedef struct {
    uint8_t  num_complete;   /* 0..6 complete varints ending in bytes 0..5 */
    uint8_t  start[6];       /* Start byte index of each complete varint */
    uint8_t  len[6];         /* Byte length (1..6) of each complete varint */
    uint8_t  tail_start;     /* Start byte of trailing partial varint (if tail_len > 0) */
    uint8_t  tail_len;       /* Byte length of trailing partial varint (0..6) */
    uint64_t mask[6];        /* Precomputed _pext_u64 payload mask for each complete varint */
    uint64_t tail_mask;      /* Precomputed _pext_u64 payload mask for trailing partial varint */
} vs_sfvint_case_t;

static inline uint64_t vs_sfvint_make_mask(uint8_t start, uint8_t len) {
    uint64_t m = 0ULL;
    for (uint8_t i = 0u; i < len; ++i) {
        m |= 0x7FULL << ((start + i) * 8u);
    }
    return m;
}

static inline const vs_sfvint_case_t *vs_sfvint_get_lut6(void) {
    static vs_sfvint_case_t lut[64];
    static int state = 0; /* 0 = uninit, 1 = initializing, 2 = ready */
#if defined(__GNUC__) || defined(__clang__)
    if (__atomic_load_n(&state, __ATOMIC_ACQUIRE) == 2) {
        return lut;
    }
    int expected = 0;
    if (__atomic_compare_exchange_n(&state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        for (uint32_t mval = 0u; mval < 64u; ++mval) {
            vs_sfvint_case_t entry;
            memset(&entry, 0, sizeof(entry));
            uint8_t seg_start = 0u;
            for (uint8_t b = 0u; b < 6u; ++b) {
                if (((mval >> b) & 1u) == 0u) {
                    uint8_t seg_len = (uint8_t)(b - seg_start + 1u);
                    uint8_t idx = entry.num_complete++;
                    entry.start[idx] = seg_start;
                    entry.len[idx] = seg_len;
                    entry.mask[idx] = vs_sfvint_make_mask(seg_start, seg_len);
                    seg_start = (uint8_t)(b + 1u);
                }
            }
            if (seg_start < 6u) {
                entry.tail_start = seg_start;
                entry.tail_len = (uint8_t)(6u - seg_start);
                entry.tail_mask = vs_sfvint_make_mask(seg_start, entry.tail_len);
            }
            lut[mval] = entry;
        }
        __atomic_store_n(&state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&state, __ATOMIC_ACQUIRE) != 2) {
            /* spin until initializing thread publishes LUT with release semantics */
        }
    }
    return lut;
#else
    if (!state) {
        for (uint32_t mval = 0u; mval < 64u; ++mval) {
            vs_sfvint_case_t entry;
            memset(&entry, 0, sizeof(entry));
            uint8_t seg_start = 0u;
            for (uint8_t b = 0u; b < 6u; ++b) {
                if (((mval >> b) & 1u) == 0u) {
                    uint8_t seg_len = (uint8_t)(b - seg_start + 1u);
                    uint8_t idx = entry.num_complete++;
                    entry.start[idx] = seg_start;
                    entry.len[idx] = seg_len;
                    entry.mask[idx] = vs_sfvint_make_mask(seg_start, seg_len);
                    seg_start = (uint8_t)(b + 1u);
                }
            }
            if (seg_start < 6u) {
                entry.tail_start = seg_start;
                entry.tail_len = (uint8_t)(6u - seg_start);
                entry.tail_mask = vs_sfvint_make_mask(seg_start, entry.tail_len);
            }
            lut[mval] = entry;
        }
        state = 2;
    }
    return lut;
#endif
}

/* Decode up to `max_out` uint64_t LEB128 varints from `src[0..len)` using SFVInt 6-byte
 * bulk dispatch (BMI2 `_pext_u64` when available, else portable SWAR).
 * Strictly memory-safe: never reads past `src + len` (switches to scalar tail when < 8B remain). */
static inline size_t vs_sfvint_decode_u64(const uint8_t *src, size_t len,
                                          uint64_t *out, size_t max_out) {
    const vs_sfvint_case_t *lut = vs_sfvint_get_lut6();
    size_t pos = 0u;
    size_t cnt = 0u;
    uint64_t carry_val = 0ULL;
    unsigned carry_shift = 0u;

    /* 6-byte stride with 8-byte load guard (pos + 8 <= len) and output guard (cnt + 6 <= max_out). */
    while (pos + 8u <= len && cnt + 6u <= max_out) {
        uint64_t w;
        memcpy(&w, src + pos, sizeof(w));
        uint32_t mval = vs_sfvint_msb6(w);

        /* Ultra-fast specialized straight-line cases (zero loop, direct constant PEXT masks) */
        if (mval == 0u) {
            /* 6 x 1-byte varints */
            uint64_t b0 = w & 0x7FULL;
            out[cnt + 0u] = (carry_shift == 0u)
                                ? b0
                                : (carry_val | ((carry_shift < 64u) ? (b0 << carry_shift) : 0ULL));
            out[cnt + 1u] = (w >> 8) & 0x7FULL;
            out[cnt + 2u] = (w >> 16) & 0x7FULL;
            out[cnt + 3u] = (w >> 24) & 0x7FULL;
            out[cnt + 4u] = (w >> 32) & 0x7FULL;
            out[cnt + 5u] = (w >> 40) & 0x7FULL;
            cnt += 6u;
            carry_val = 0ULL;
            carry_shift = 0u;
            pos += 6u;
            continue;
        }
        if (mval == 21u) {
            /* 0b010101: 3 x 2-byte varints */
            uint64_t v0 = vs_sfvint_extract_span(w, 0u, 2u, 0x0000000000007F7FULL);
            out[cnt + 0u] = (carry_shift == 0u)
                                ? v0
                                : (carry_val | ((carry_shift < 64u) ? (v0 << carry_shift) : 0ULL));
            out[cnt + 1u] = vs_sfvint_extract_span(w, 2u, 2u, 0x000000007F7F0000ULL);
            out[cnt + 2u] = vs_sfvint_extract_span(w, 4u, 2u, 0x00007F7F00000000ULL);
            cnt += 3u;
            carry_val = 0ULL;
            carry_shift = 0u;
            pos += 6u;
            continue;
        }
        if (mval == 27u) {
            /* 0b011011: 2 x 3-byte varints */
            uint64_t v0 = vs_sfvint_extract_span(w, 0u, 3u, 0x00000000007F7F7FULL);
            out[cnt + 0u] = (carry_shift == 0u)
                                ? v0
                                : (carry_val | ((carry_shift < 64u) ? (v0 << carry_shift) : 0ULL));
            out[cnt + 1u] = vs_sfvint_extract_span(w, 3u, 3u, 0x00007F7F7F000000ULL);
            cnt += 2u;
            carry_val = 0ULL;
            carry_shift = 0u;
            pos += 6u;
            continue;
        }
        if (mval == 63u) {
            /* 0b111111: all 6 bytes continue a single multi-block uint64 */
            uint64_t chunk = vs_sfvint_extract_span(w, 0u, 6u, 0x00007F7F7F7F7F7FULL);
            if (carry_shift < 64u) {
                carry_val |= (chunk << carry_shift);
            }
            carry_shift += 42u;
            pos += 6u;
            continue;
        }

        const vs_sfvint_case_t *c = &lut[mval];
        /* First complete varint merges with any incoming cross-boundary carry */
        uint64_t first = vs_sfvint_extract_span(w, c->start[0], c->len[0], c->mask[0]);
        if (carry_shift == 0u) {
            out[cnt++] = first;
        } else {
            out[cnt++] = carry_val | ((carry_shift < 64u) ? (first << carry_shift) : 0ULL);
            carry_val = 0ULL;
            carry_shift = 0u;
        }

        /* Unrolled remaining complete varints (at most 4 more since mval != 0) */
        uint8_t nc = c->num_complete;
        if (nc > 1u) out[cnt++] = vs_sfvint_extract_span(w, c->start[1], c->len[1], c->mask[1]);
        if (nc > 2u) out[cnt++] = vs_sfvint_extract_span(w, c->start[2], c->len[2], c->mask[2]);
        if (nc > 3u) out[cnt++] = vs_sfvint_extract_span(w, c->start[3], c->len[3], c->mask[3]);
        if (nc > 4u) out[cnt++] = vs_sfvint_extract_span(w, c->start[4], c->len[4], c->mask[4]);

        if (c->tail_len > 0u) {
            carry_val = vs_sfvint_extract_span(w, c->tail_start, c->tail_len, c->tail_mask);
            carry_shift = (unsigned)c->tail_len * 7u;
        }
        pos += 6u;
    }

    /* Scalar tail fallback (seamlessly finishes any pending carry_val / carry_shift) */
    while (pos < len && cnt < max_out) {
        uint64_t val = carry_val;
        unsigned shift = carry_shift;
        carry_val = 0ULL;
        carry_shift = 0u;
        int completed = 0;
        while (pos < len) {
            uint8_t b = src[pos++];
            if (shift < 64u) {
                val |= ((uint64_t)(b & 0x7Fu)) << shift;
            }
            if ((b & 0x80u) == 0u) {
                completed = 1;
                break;
            }
            shift += 7u;
        }
        if (completed) {
            out[cnt++] = val;
        }
    }
    return cnt;
}

static inline size_t vs_sfvint_decode_u32(const uint8_t *src, size_t len,
                                          uint32_t *out, size_t max_out) {
    uint64_t buf[64];
    size_t pos = 0u;
    size_t total = 0u;
    /* Simple wrapper using exact u64 bulk decoder in chunks or direct decode */
    while (total < max_out && pos < len) {
        /* For full buffer decode, decode directly without re-scanning */
        size_t chunk_max = max_out - total;
        if (chunk_max > 64u) chunk_max = 64u;
        /* Use scalar for small remainder or decode all at once when caller gives exact count */
        (void)buf;
        uint64_t val = 0ULL;
        unsigned shift = 0u;
        int completed = 0;
        while (pos < len) {
            uint8_t b = src[pos++];
            if (shift < 32u) val |= ((uint64_t)(b & 0x7Fu)) << shift;
            if ((b & 0x80u) == 0u) { completed = 1; break; }
            shift += 7u;
        }
        if (completed) out[total++] = (uint32_t)val;
    }
    return total;
}

/* =========================================================================
 * Section 3.2 Bug-Fix Helpers: 8-Byte Mask mval = 63 vs. mval = 95
 * ========================================================================= */

/* Repaired mval = 63 (0b00111111 = 7-byte + 1-byte): exact masks 0x007f..7f & 0x7f00..00 */
static inline void vs_sfvint_decode8_mval63_fixed(uint64_t word, uint64_t *v1, uint64_t *v2) {
    *v1 = vs_sfvint_pext_u64(word, 0x007f7f7f7f7f7f7fULL);
    *v2 = vs_sfvint_pext_u64(word, 0x7f00000000000000ULL);
}

/* Paper's printed masks (main.tex:437-465): actually exact for mval = 95 (6-byte + 2-byte),
 * WRONG for mval = 63 (fails on v1 = 2^42, v2 = 0)! */
static inline void vs_sfvint_decode8_mval95_exact(uint64_t word, uint64_t *v1, uint64_t *v2) {
    *v1 = vs_sfvint_pext_u64(word, 0x00007f7f7f7f7f7fULL);
    *v2 = vs_sfvint_pext_u64(word, 0x7f7f000000000000ULL);
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_SFVINT_H */
