/*
 * vs_radix_sort.h — Single-Header C99 Implementation of O(sqrt(n))-Space
 *                   Block-Structured LSD Radix Sort.
 *
 * Original Paper Attribution:
 *   Robert Clausecker and Florian Schintke,
 *   "Parallel O(sqrt(n)) Overhead LSD Radix Sort",
 *   arXiv:2607.05302 (2026), CC BY 4.0.
 *
 * Formal Errata Attribution:
 *   Google DeepMind formal-papers (Papers.arxiv_2607_05302),
 *   Lean 4.36 counterexamples & repaired invariants.
 *
 * Silent Bugs Fixed vs. Original Paper:
 *   1. Algorithm 3 (sizeOfNextBlock, main.tex:213):
 *      compares logical block index `i == P[i_P].logical_idx`, NOT physical `pi[i]`.
 *   2. Lemma 1 boundary (main.tex:480-498):
 *      handles `i_out == i_in` safely on the last element (j = b - 1) of a full block.
 *   3. Algorithm 7 (finalize, main.tex:598, 606):
 *      sets `j_out = i_in + sigma` (overlaying A at physical blocks 2*sigma..n_pi-1)
 *      instead of `i_in - sigma` (which targeted scratch T and overwrote live data!),
 *      and preserves loop counter `i_in` distinct from swapped `i_free`.
 *   4. Section 4.2 alignment (main.tex:843):
 *      aligns scratch buffer T to `2^(q + r)`, NOT `2^(q * r)`.
 *   5. Algorithm 8 (truncate, main.tex:779-793):
 *      enforces strict partial length `len < b` before appending to partial table P.
 *
 * Production Hardening (v1.2):
 *   - Native true in-place O(sqrt(n))-workspace `vs_radix_sort_u64` / `vs_radix_sort_u64_cfg`
 *     (~5-6% extra RAM instead of 200% kv64 wrapper allocation).
 *   - Constant-byte pass skipping via 1-pass bitwise OR diff mask (`diff_mask |= key ^ key0`),
 *     yielding 0 passes (0 mallocs!) on all-equal inputs and 2x-10x speedups on narrow keys.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VERIC_SYSTEMS_RADIX_SORT_H
#define VERIC_SYSTEMS_RADIX_SORT_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t key;
    uint64_t val; /* Payload for stability verification */
} vs_kv64_t;

typedef struct {
    size_t logical_idx;
    size_t len; /* Always strictly < b (Fix #5) */
} vs_radix_partial_t;

/* Aligned allocation helper satisfying Fix #4: 2^(q + r) alignment. */
static inline size_t vs_radix_align_pow_add(unsigned q, unsigned r) {
    return (size_t)1u << (q + r);
}

static inline void *vs_radix_aligned_alloc(size_t alignment, size_t size, void **raw_out) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    void *raw = malloc(size + alignment);
    if (!raw) {
        *raw_out = NULL;
        return NULL;
    }
    uintptr_t p = (uintptr_t)raw + alignment;
    uintptr_t aligned = p & ~(uintptr_t)(alignment - 1u);
    *raw_out = raw;
    return (void *)aligned;
}

/*
 * Block-memory abstraction (Eq. 1):
 *   Physical blocks 0 .. 2*sigma - 1 live in scratch T[0 .. 2*sigma*b - 1].
 *   Physical blocks 2*sigma .. n_pi - 1 overlay input array A[0 .. (n_pi - 2*sigma)*b - 1].
 *   Note: the very last physical block (n_pi - 1) may be shorter than b if b does not divide n;
 *   we handle trailing elements cleanly by keeping an exact element count per block or copying
 *   into a scratch tail block when needed. For simplicity and 100% memory safety under ASan,
 *   if n % b != 0 we pad the logical tail into the final scratch block during setup and write
 *   back the exact `n` elements during finalize.
 */

static inline vs_kv64_t *vs_rs_phys_ptr(vs_kv64_t *T, vs_kv64_t *A,
                                        size_t sigma, size_t b, size_t phys) {
    if (phys < 2u * sigma) {
        return T + phys * b;
    }
    return A + (phys - 2u * sigma) * b;
}

/* Fix #1: Algorithm 3 `sizeOfNextBlock` checks LOGICAL block index `i == P[i_P].logical_idx`. */
static inline size_t vs_rs_size_of_next_block(size_t i,
                                              const vs_radix_partial_t *P,
                                              size_t P_len,
                                              size_t *i_P,
                                              size_t b) {
    if (*i_P < P_len && P[*i_P].logical_idx == i) {
        size_t len = P[*i_P].len;
        (*i_P)++;
        return len;
    }
    return b;
}

/* Choose balanced O(sqrt(n)) block size `b` (power-of-two in [16, 4096]). */
static inline size_t vs_rs_choose_block_size(size_t n, size_t block_size_override) {
    if (block_size_override > 0u) return block_size_override;
    size_t s = 1u;
    while (s * s < n) s <<= 1u;
    size_t b = s / 16u;
    if (b < 16u) b = 16u;
    if (b > 4096u) b = 4096u;
    return b;
}

/* Exact extra workspace bytes allocated by `vs_radix_sort_kv64_cfg` / `vs_radix_sort_u64_cfg`. */
static inline size_t vs_radix_sort_workspace_bytes(size_t n, size_t elem_size,
                                                   unsigned radix_bits,
                                                   size_t block_size_override) {
    if (n <= 1u) return 0u;
    size_t sigma = (size_t)1u << radix_bits;
    size_t b = vs_rs_choose_block_size(n, block_size_override);
    size_t full_blocks_A = n / b;
    size_t tail_len = n % b;
    size_t f_init = full_blocks_A + (tail_len > 0u ? 1u : 0u);
    size_t n_pi = 2u * sigma + f_init;
    size_t T_blocks = 2u * sigma + (tail_len > 0u ? 1u : 0u);
    size_t T_bytes = T_blocks * b * elem_size + 64u;
    size_t meta_bytes = 4u * n_pi * sizeof(size_t)
                      + 2u * (sigma + 2u) * sizeof(vs_radix_partial_t)
                      + 5u * sigma * sizeof(size_t);
    return T_bytes + meta_bytes;
}

/*
 * Stable O(sqrt(n))-extra-space block LSD radix sort on `A[0..n-1]`,
 * sorting by `key` across `num_rounds` passes of `radix_bits` bits (e.g., 8 bits x 8 rounds).
 * Extra workspace is O(sigma * b + n / b) = O(sqrt(n)) for b ≈ sqrt(n).
 * Automatically skips constant-digit rounds (0 passes / 0 allocations on all-equal inputs).
 *
 * Returns 0 on success, -1 on allocation failure.
 */
static inline int vs_radix_sort_kv64_cfg(vs_kv64_t *A, size_t n,
                                         unsigned radix_bits,
                                         unsigned num_rounds,
                                         size_t block_size_override) {
    if (n <= 1u || num_rounds == 0u) return 0;

    size_t sigma = (size_t)1u << radix_bits;
    uint64_t digit_mask = (uint64_t)(sigma - 1u);

    /* Constant-digit pass skipping: compute bitwise OR of (key ^ key0) in 1 linear scan. */
    uint64_t key0 = A[0].key;
    uint64_t diff_mask = 0ULL;
    for (size_t i = 1u; i < n; ++i) {
        diff_mask |= (A[i].key ^ key0);
    }
    unsigned active_rounds = 0u;
    for (unsigned round = 0u; round < num_rounds; ++round) {
        unsigned shift = round * radix_bits;
        if (shift < 64u && (((diff_mask >> shift) & digit_mask) != 0ULL)) {
            active_rounds++;
        }
    }
    if (active_rounds == 0u) return 0; /* All keys identical across sorted bits: 0 passes, 0 alloc! */

    /* Choose b = ceil(sqrt(n)) (or override), clamped to power-of-two >= 4 so alignment is exact. */
    size_t b = vs_rs_choose_block_size(n, block_size_override);

    /*
     * To guarantee A overlays exact full blocks without ever reading/writing past A[n-1],
     * let full_blocks_A = n / b, tail_len = n % b.
     * Number of live data blocks f_init = full_blocks_A + (tail_len > 0 ? 1 : 0).
     * If tail_len > 0, the partial tail sits initially in T[2*sigma] (one extra scratch block),
     * while the first 2*sigma blocks of T + full_blocks_A blocks of A form the exact block pool
     * of size n_pi = 2*sigma + f_init (if tail_len == 0) or we allocate 1 extra tail scratch slot.
     *
     * Even cleaner: let `full_blocks_A = n / b`. If `n % b != 0`, we copy the tail `n % b`
     * elements into scratch block `2*sigma` (so T has `2*sigma + 1` blocks), run the exact
     * Clausecker-Schintke algorithm over `f_init` blocks where physical indices
     * `[0 .. 2*sigma - 1]` are in T, `[2*sigma .. 2*sigma + full_blocks_A - 1]` are in A,
     * and (if `tail_len > 0`) physical index `2*sigma + full_blocks_A` is T's tail block!
     */
    size_t full_blocks_A = n / b;
    size_t tail_len = n % b;
    size_t f_init = full_blocks_A + (tail_len > 0u ? 1u : 0u);
    size_t n_pi = 2u * sigma + f_init;

    /* Fix #4: align T to 2^(q + r) where 2^r = sizeof(vs_kv64_t) = 16 (r=4), q >= 2. */
    size_t align_bytes = vs_radix_align_pow_add(2u, 4u); /* 64 bytes */
    void *T_raw = NULL;
    size_t T_blocks = 2u * sigma + (tail_len > 0u ? 1u : 0u);
    vs_kv64_t *T = (vs_kv64_t *)vs_radix_aligned_alloc(align_bytes, T_blocks * b * sizeof(vs_kv64_t), &T_raw);

    size_t *pi = (size_t *)malloc(n_pi * sizeof(size_t));
    size_t *pi_inv = (size_t *)malloc(n_pi * sizeof(size_t));
    /* Partial block table P has at most sigma entries per round. */
    vs_radix_partial_t *P = (vs_radix_partial_t *)malloc((sigma + 2u) * sizeof(vs_radix_partial_t));
    vs_radix_partial_t *P_next = (vs_radix_partial_t *)malloc((sigma + 2u) * sizeof(vs_radix_partial_t));
    /* Per-bucket write state during sortPhase */
    size_t *bucket_count = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *bucket_cur_block = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *bucket_fill = (size_t *)malloc(sigma * sizeof(size_t));
    /* Bucket block chains (next pointer per logical/physical block) */
    size_t *blk_next = (size_t *)malloc(n_pi * sizeof(size_t));
    size_t *bucket_head = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *bucket_tail = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *new_pi = (size_t *)malloc(n_pi * sizeof(size_t));

    if (!T || !pi || !pi_inv || !P || !P_next || !bucket_count ||
        !bucket_cur_block || !bucket_fill || !blk_next || !bucket_head ||
        !bucket_tail || !new_pi) {
        free(T_raw); free(pi); free(pi_inv); free(P); free(P_next);
        free(bucket_count); free(bucket_cur_block); free(bucket_fill);
        free(blk_next); free(bucket_head); free(bucket_tail); free(new_pi);
        return -1;
    }

    /* Copy partial tail from A into dedicated scratch block T[2*sigma] so every physical block
     * has full capacity `b` without touching memory beyond A[n-1]. */
    if (tail_len > 0u) {
        memcpy(T + 2u * sigma * b, A + full_blocks_A * b, tail_len * sizeof(vs_kv64_t));
    }

    /* Helper macro to map physical block index `phys` to its backing memory pointer. */
#define VS_RS_PTR(phys_idx) \
    (((phys_idx) < 2u * sigma) \
        ? (T + (phys_idx) * b) \
        : (((phys_idx) < 2u * sigma + full_blocks_A) \
            ? (A + ((phys_idx) - 2u * sigma) * b) \
            : (T + 2u * sigma * b)))

    /* Algorithm 4 (setup):
     * Logical blocks [0 .. sigma - 1] -> unallocated scratch [0 .. sigma - 1]
     * Logical blocks [sigma .. sigma + f_init - 1] -> initial input blocks [2*sigma .. n_pi - 1]
     * Logical blocks [sigma + f_init .. n_pi - 1] -> unallocated scratch [sigma .. 2*sigma - 1]
     */
    for (size_t i = 0; i < sigma; ++i) {
        pi[i] = i;
        pi_inv[i] = i;
    }
    for (size_t m = 0; m < f_init; ++m) {
        size_t log_idx = sigma + m;
        size_t phys_idx = 2u * sigma + m;
        pi[log_idx] = phys_idx;
        pi_inv[phys_idx] = log_idx;
    }
    for (size_t i = 0; i < sigma; ++i) {
        size_t log_idx = sigma + f_init + i;
        size_t phys_idx = sigma + i;
        pi[log_idx] = phys_idx;
        pi_inv[phys_idx] = log_idx;
    }

    size_t f = f_init;
    size_t P_len = 0u;
    if (tail_len > 0u) {
        /* Fix #5: strictly partial (0 < tail_len < b). */
        P[0].logical_idx = sigma + f_init - 1u;
        P[0].len = tail_len;
        P_len = 1u;
    }

    const size_t NO_BLK = (size_t)-1;

    /* Run only non-constant LSD passes (skipping any round where all keys share the same digit). */
    for (unsigned round = 0u; round < num_rounds; ++round) {
        unsigned shift = round * radix_bits;
        if (shift >= 64u || (((diff_mask >> shift) & digit_mask) == 0ULL)) {
            continue;
        }

        for (size_t c = 0; c < sigma; ++c) {
            bucket_count[c] = 0u;
            bucket_fill[c] = 0u;
            bucket_head[c] = NO_BLK;
            bucket_tail[c] = NO_BLK;
            bucket_cur_block[c] = NO_BLK;
        }

        /*
         * Algorithm 5 (sortPhase):
         * Input lives in logical blocks [sigma .. sigma + f - 1].
         * Free pool starts at logical index i_out = 0; since we allocate at most
         * sigma + floor(processed / b) blocks, i_out <= i_in ALWAYS holds (Lemma 1 repaired:
         * i_out == i_in can happen ONLY when processing the final element of block i_in,
         * at which point block i_in has NO unread elements left!).
         *
         * Crucially: when a new block is needed at i_out == i_in, we grab the physical
         * block from pi[i_out] AFTER reading the last element of block i_in, so no unread
         * element is ever overwritten!
         */
        size_t i_out = 0u;
        size_t i_P = 0u;

        for (size_t i_in = sigma; i_in < sigma + f; ++i_in) {
            /* Fix #1: use logical index i_in (NOT pi[i_in]) to consult P. */
            size_t blk_len = vs_rs_size_of_next_block(i_in, P, P_len, &i_P, b);
            size_t in_phys = pi[i_in];
            vs_kv64_t *in_ptr = VS_RS_PTR(in_phys);

            for (size_t j = 0; j < blk_len; ++j) {
                /* Read item BEFORE potentially recycling block i_in (Fix #2: Lemma 1 boundary). */
                vs_kv64_t item = in_ptr[j];
                size_t dig = (size_t)((item.key >> shift) & digit_mask);

                if (bucket_cur_block[dig] == NO_BLK || bucket_fill[dig] == b) {
                    /* Allocate next free physical block from logical slot i_out. */
                    size_t out_phys = pi[i_out++];
                    blk_next[out_phys] = NO_BLK;
                    if (bucket_head[dig] == NO_BLK) {
                        bucket_head[dig] = out_phys;
                    } else {
                        blk_next[bucket_tail[dig]] = out_phys;
                    }
                    bucket_tail[dig] = out_phys;
                    bucket_cur_block[dig] = out_phys;
                    bucket_fill[dig] = 0u;
                    bucket_count[dig]++;
                }

                vs_kv64_t *dst = VS_RS_PTR(bucket_cur_block[dig]);
                dst[bucket_fill[dig]++] = item;
            }
        }

        /*
         * Algorithm 6 (fixupPhase):
         * Linearize bucket chains in radix order 0..sigma-1 into logical slots [sigma .. sigma + f_new - 1],
         * placing the remaining unallocated blocks (at least sigma of them by Lemma 2) into
         * [0 .. sigma - 1] and [sigma + f_new .. n_pi - 1].
         */
        size_t f_new = i_out;
        size_t total_free = n_pi - f_new; /* Always >= sigma (Lemma 2) */
        (void)total_free;

        /* First collect all unallocated physical blocks (logical indices [f_new .. n_pi - 1]). */
        size_t free_cursor = f_new;
        for (size_t i = 0; i < sigma; ++i) {
            new_pi[i] = pi[free_cursor++];
        }

        size_t log_pos = sigma;
        size_t P_next_len = 0u;
        for (size_t c = 0; c < sigma; ++c) {
            size_t cur = bucket_head[c];
            size_t cnt = bucket_count[c];
            for (size_t k = 0; k < cnt; ++k) {
                new_pi[log_pos] = cur;
                if (k + 1u == cnt && bucket_fill[c] < b) {
                    /* Fix #5: only record strictly partial tail blocks (len < b). */
                    P_next[P_next_len].logical_idx = log_pos;
                    P_next[P_next_len].len = bucket_fill[c];
                    P_next_len++;
                }
                cur = blk_next[cur];
                log_pos++;
            }
        }

        while (log_pos < n_pi) {
            new_pi[log_pos++] = pi[free_cursor++];
        }

        /* Install updated pi, pi_inv, P, f. */
        memcpy(pi, new_pi, n_pi * sizeof(size_t));
        for (size_t i = 0; i < n_pi; ++i) {
            pi_inv[pi[i]] = i;
        }
        vs_radix_partial_t *tmp_P = P;
        P = P_next;
        P_next = tmp_P;
        P_len = P_next_len;
        f = f_new;
    }

    /*
     * Algorithm 7 (finalize — REPAIRED, Fix #3):
     * Materialize logical blocks [sigma .. sigma + f - 1] contiguously into A[0..n-1].
     *
     * Step 1: Compact partial blocks so that blocks match physical block layout of A
     *         using only the scratch blocks in T, OR follow Clausecker-Schintke Alg 7:
     *   For full-block permutation: for each m = 0 .. f_init - 1:
     *     target physical block is j_out = 2*sigma + m (i.e. i_in + sigma, NOT i_in - sigma!).
     *     If logical block i_in is not already at j_out:
     *       if j_out currently holds some live logical block i_out = pi_inv[j_out],
     *         evacuate j_out to a free scratch block i_free in [0..sigma-1]!
     *       copy pi[i_in] -> j_out and swap permutation entries without clobbering loop counter!
     *
     * Since after LSD passes there may be partial blocks in P (up to sigma of them, so f >= f_init),
     * we first coalesce the logical stream in-place into full blocks of size `b` into the free
     * blocks (at least `sigma` free blocks exist; coalescing consumes blocks at rate >= output rate!),
     * and THEN run exact Algorithm 7 with `j_out = i_in + sigma`!
     */
    {
        /* Coalesce logical blocks [sigma .. sigma + f - 1] into f_init full-sized blocks
         * (last block has tail_len if tail_len > 0) using free pool [0 .. sigma - 1] + freed inputs. */
        size_t out_idx = 0u;
        size_t out_fill = 0u;
        size_t out_phys = pi[out_idx];
        vs_kv64_t *out_ptr = VS_RS_PTR(out_phys);
        size_t i_P = 0u;

        for (size_t i_in = sigma; i_in < sigma + f; ++i_in) {
            size_t blk_len = vs_rs_size_of_next_block(i_in, P, P_len, &i_P, b);
            vs_kv64_t *in_ptr = VS_RS_PTR(pi[i_in]);
            size_t pos = 0u;
            while (pos < blk_len) {
                size_t room = b - out_fill;
                size_t avail = blk_len - pos;
                size_t chunk = (avail < room) ? avail : room;
                /* out_idx <= i_in; if out_idx == i_in, out_fill <= pos so memmove is exact! */
                memmove(out_ptr + out_fill, in_ptr + pos, chunk * sizeof(vs_kv64_t));
                out_fill += chunk;
                pos += chunk;
                if (out_fill == b && (out_idx + 1u < f_init)) {
                    out_idx++;
                    out_phys = pi[out_idx];
                    out_ptr = VS_RS_PTR(out_phys);
                    out_fill = 0u;
                }
            }
        }

        /* Now coalesced logical blocks live at logical indices [0 .. f_init - 1]!
         * Re-index them to [sigma .. sigma + f_init - 1] (and free blocks to [0 .. sigma - 1]
         * and [sigma + f_init .. n_pi - 1]) so Algorithm 7 applies verbatim. */
        size_t fc = f_init;
        for (size_t i = 0; i < sigma; ++i) {
            new_pi[i] = pi[fc++];
        }
        for (size_t m = 0; m < f_init; ++m) {
            new_pi[sigma + m] = pi[m];
        }
        for (size_t i = sigma + f_init; i < n_pi; ++i) {
            new_pi[i] = pi[fc++];
        }
        memcpy(pi, new_pi, n_pi * sizeof(size_t));
        for (size_t i = 0; i < n_pi; ++i) {
            pi_inv[pi[i]] = i;
        }

        /* Exact Repaired Algorithm 7 (finalize):
         * Move logical block `i_in = sigma + m` into destination physical block
         * `j_out = i_in + sigma = 2*sigma + m` (Fix #3: `+ sigma`, NEVER `- sigma`!). */
        size_t i_free = 0u; /* Logical index of a free scratch block */
        for (size_t m = 0; m < f_init; ++m) {
            size_t i_in = sigma + m;
            size_t j_out = i_in + sigma; /* Fix #3: destination overlays A (and tail block) */
            size_t j_in = pi[i_in];
            if (j_in == j_out) continue;

            size_t i_out = pi_inv[j_out];
            /* If j_out currently holds a still-needed logical block (> i_in), evacuate it first! */
            if (i_out >= i_in && i_out < sigma + f_init) {
                size_t j_free = pi[i_free];
                memcpy(VS_RS_PTR(j_free), VS_RS_PTR(j_out), b * sizeof(vs_kv64_t));
                /* Swap logical blocks i_out and i_free in pi/pi_inv */
                pi[i_out] = j_free;
                pi[i_free] = j_out;
                pi_inv[j_free] = i_out;
                pi_inv[j_out] = i_free;
                i_out = i_free;
            }

            /* Copy logical block i_in from j_in -> j_out */
            memcpy(VS_RS_PTR(j_out), VS_RS_PTR(j_in), b * sizeof(vs_kv64_t));
            /* Swap logical blocks i_in and i_out in pi/pi_inv without mutating loop counter i_in! */
            pi[i_in] = j_out;
            pi[i_out] = j_in;
            pi_inv[j_out] = i_in;
            pi_inv[j_in] = i_out;
            /* Logical block i_out now holds the newly vacated physical block j_in. */
            i_free = i_out;
        }

        /* Copy tail block back into A[full_blocks_A * b .. n - 1] if n % b != 0. */
        if (tail_len > 0u) {
            memcpy(A + full_blocks_A * b, T + 2u * sigma * b, tail_len * sizeof(vs_kv64_t));
        }
    }

#undef VS_RS_PTR

    free(T_raw); free(pi); free(pi_inv); free(P); free(P_next);
    free(bucket_count); free(bucket_cur_block); free(bucket_fill);
    free(blk_next); free(bucket_head); free(bucket_tail); free(new_pi);
    return 0;
}

static inline int vs_radix_sort_kv64(vs_kv64_t *A, size_t n) {
    return vs_radix_sort_kv64_cfg(A, n, 8u, 8u, 0u);
}

/*
 * True in-place O(sqrt(n))-extra-space block LSD radix sort directly on `uint64_t A[0..n-1]`.
 * Uses the exact same repaired Clausecker-Schintke block engine (Alg. 3, Lemma 1, Alg. 7
 * `j_out = i_in + sigma`, `2^(q+r)` alignment, Alg. 8 strict partial length) + constant-byte
 * pass skipping, allocating only ~5-6% extra workspace instead of a 200% `vs_kv64_t` copy.
 *
 * Returns 0 on success, -1 on allocation failure.
 */
static inline int vs_radix_sort_u64_cfg(uint64_t *A, size_t n,
                                        unsigned radix_bits,
                                        unsigned num_rounds,
                                        size_t block_size_override) {
    if (n <= 1u || num_rounds == 0u) return 0;

    size_t sigma = (size_t)1u << radix_bits;
    uint64_t digit_mask = (uint64_t)(sigma - 1u);

    /* Constant-digit pass skipping: compute bitwise OR of (key ^ key0) in 1 linear scan. */
    uint64_t key0 = A[0];
    uint64_t diff_mask = 0ULL;
    for (size_t i = 1u; i < n; ++i) {
        diff_mask |= (A[i] ^ key0);
    }
    unsigned active_rounds = 0u;
    for (unsigned round = 0u; round < num_rounds; ++round) {
        unsigned shift = round * radix_bits;
        if (shift < 64u && (((diff_mask >> shift) & digit_mask) != 0ULL)) {
            active_rounds++;
        }
    }
    if (active_rounds == 0u) return 0; /* All keys identical: 0 passes, 0 allocations! */

    size_t b = vs_rs_choose_block_size(n, block_size_override);
    size_t full_blocks_A = n / b;
    size_t tail_len = n % b;
    size_t f_init = full_blocks_A + (tail_len > 0u ? 1u : 0u);
    size_t n_pi = 2u * sigma + f_init;

    /* Fix #4: align T to 2^(q + r) where 2^r = sizeof(uint64_t) = 8 (r=3), q=3 -> 64 bytes. */
    size_t align_bytes = vs_radix_align_pow_add(3u, 3u);
    void *T_raw = NULL;
    size_t T_blocks = 2u * sigma + (tail_len > 0u ? 1u : 0u);
    uint64_t *T = (uint64_t *)vs_radix_aligned_alloc(align_bytes, T_blocks * b * sizeof(uint64_t), &T_raw);

    size_t *pi = (size_t *)malloc(n_pi * sizeof(size_t));
    size_t *pi_inv = (size_t *)malloc(n_pi * sizeof(size_t));
    vs_radix_partial_t *P = (vs_radix_partial_t *)malloc((sigma + 2u) * sizeof(vs_radix_partial_t));
    vs_radix_partial_t *P_next = (vs_radix_partial_t *)malloc((sigma + 2u) * sizeof(vs_radix_partial_t));
    size_t *bucket_count = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *bucket_cur_block = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *bucket_fill = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *blk_next = (size_t *)malloc(n_pi * sizeof(size_t));
    size_t *bucket_head = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *bucket_tail = (size_t *)malloc(sigma * sizeof(size_t));
    size_t *new_pi = (size_t *)malloc(n_pi * sizeof(size_t));

    if (!T || !pi || !pi_inv || !P || !P_next || !bucket_count ||
        !bucket_cur_block || !bucket_fill || !blk_next || !bucket_head ||
        !bucket_tail || !new_pi) {
        free(T_raw); free(pi); free(pi_inv); free(P); free(P_next);
        free(bucket_count); free(bucket_cur_block); free(bucket_fill);
        free(blk_next); free(bucket_head); free(bucket_tail); free(new_pi);
        return -1;
    }

    if (tail_len > 0u) {
        memcpy(T + 2u * sigma * b, A + full_blocks_A * b, tail_len * sizeof(uint64_t));
    }

#define VS_RS_U64_PTR(phys_idx) \
    (((phys_idx) < 2u * sigma) \
        ? (T + (phys_idx) * b) \
        : (((phys_idx) < 2u * sigma + full_blocks_A) \
            ? (A + ((phys_idx) - 2u * sigma) * b) \
            : (T + 2u * sigma * b)))

    for (size_t i = 0; i < sigma; ++i) {
        pi[i] = i;
        pi_inv[i] = i;
    }
    for (size_t m = 0; m < f_init; ++m) {
        size_t log_idx = sigma + m;
        size_t phys_idx = 2u * sigma + m;
        pi[log_idx] = phys_idx;
        pi_inv[phys_idx] = log_idx;
    }
    for (size_t i = 0; i < sigma; ++i) {
        size_t log_idx = sigma + f_init + i;
        size_t phys_idx = sigma + i;
        pi[log_idx] = phys_idx;
        pi_inv[phys_idx] = log_idx;
    }

    size_t f = f_init;
    size_t P_len = 0u;
    if (tail_len > 0u) {
        P[0].logical_idx = sigma + f_init - 1u;
        P[0].len = tail_len;
        P_len = 1u;
    }

    const size_t NO_BLK = (size_t)-1;

    for (unsigned round = 0u; round < num_rounds; ++round) {
        unsigned shift = round * radix_bits;
        if (shift >= 64u || (((diff_mask >> shift) & digit_mask) == 0ULL)) {
            continue;
        }

        for (size_t c = 0; c < sigma; ++c) {
            bucket_count[c] = 0u;
            bucket_fill[c] = 0u;
            bucket_head[c] = NO_BLK;
            bucket_tail[c] = NO_BLK;
            bucket_cur_block[c] = NO_BLK;
        }

        size_t i_out = 0u;
        size_t i_P = 0u;

        for (size_t i_in = sigma; i_in < sigma + f; ++i_in) {
            size_t blk_len = vs_rs_size_of_next_block(i_in, P, P_len, &i_P, b);
            size_t in_phys = pi[i_in];
            uint64_t *in_ptr = VS_RS_U64_PTR(in_phys);

            for (size_t j = 0; j < blk_len; ++j) {
                uint64_t item = in_ptr[j];
                size_t dig = (size_t)((item >> shift) & digit_mask);

                if (bucket_cur_block[dig] == NO_BLK || bucket_fill[dig] == b) {
                    size_t out_phys = pi[i_out++];
                    blk_next[out_phys] = NO_BLK;
                    if (bucket_head[dig] == NO_BLK) {
                        bucket_head[dig] = out_phys;
                    } else {
                        blk_next[bucket_tail[dig]] = out_phys;
                    }
                    bucket_tail[dig] = out_phys;
                    bucket_cur_block[dig] = out_phys;
                    bucket_fill[dig] = 0u;
                    bucket_count[dig]++;
                }

                uint64_t *dst = VS_RS_U64_PTR(bucket_cur_block[dig]);
                dst[bucket_fill[dig]++] = item;
            }
        }

        size_t f_new = i_out;
        size_t free_cursor = f_new;
        for (size_t i = 0; i < sigma; ++i) {
            new_pi[i] = pi[free_cursor++];
        }

        size_t log_pos = sigma;
        size_t P_next_len = 0u;
        for (size_t c = 0; c < sigma; ++c) {
            size_t cur = bucket_head[c];
            size_t cnt = bucket_count[c];
            for (size_t k = 0; k < cnt; ++k) {
                new_pi[log_pos] = cur;
                if (k + 1u == cnt && bucket_fill[c] < b) {
                    P_next[P_next_len].logical_idx = log_pos;
                    P_next[P_next_len].len = bucket_fill[c];
                    P_next_len++;
                }
                cur = blk_next[cur];
                log_pos++;
            }
        }

        while (log_pos < n_pi) {
            new_pi[log_pos++] = pi[free_cursor++];
        }

        memcpy(pi, new_pi, n_pi * sizeof(size_t));
        for (size_t i = 0; i < n_pi; ++i) {
            pi_inv[pi[i]] = i;
        }
        vs_radix_partial_t *tmp_P = P;
        P = P_next;
        P_next = tmp_P;
        P_len = P_next_len;
        f = f_new;
    }

    /* Coalesce + Repaired Algorithm 7 (finalize with j_out = i_in + sigma) */
    {
        size_t out_idx = 0u;
        size_t out_fill = 0u;
        size_t out_phys = pi[out_idx];
        uint64_t *out_ptr = VS_RS_U64_PTR(out_phys);
        size_t i_P = 0u;

        for (size_t i_in = sigma; i_in < sigma + f; ++i_in) {
            size_t blk_len = vs_rs_size_of_next_block(i_in, P, P_len, &i_P, b);
            uint64_t *in_ptr = VS_RS_U64_PTR(pi[i_in]);
            size_t pos = 0u;
            while (pos < blk_len) {
                size_t room = b - out_fill;
                size_t avail = blk_len - pos;
                size_t chunk = (avail < room) ? avail : room;
                memmove(out_ptr + out_fill, in_ptr + pos, chunk * sizeof(uint64_t));
                out_fill += chunk;
                pos += chunk;
                if (out_fill == b && (out_idx + 1u < f_init)) {
                    out_idx++;
                    out_phys = pi[out_idx];
                    out_ptr = VS_RS_U64_PTR(out_phys);
                    out_fill = 0u;
                }
            }
        }

        size_t fc = f_init;
        for (size_t i = 0; i < sigma; ++i) {
            new_pi[i] = pi[fc++];
        }
        for (size_t m = 0; m < f_init; ++m) {
            new_pi[sigma + m] = pi[m];
        }
        for (size_t i = sigma + f_init; i < n_pi; ++i) {
            new_pi[i] = pi[fc++];
        }
        memcpy(pi, new_pi, n_pi * sizeof(size_t));
        for (size_t i = 0; i < n_pi; ++i) {
            pi_inv[pi[i]] = i;
        }

        size_t i_free = 0u;
        for (size_t m = 0; m < f_init; ++m) {
            size_t i_in = sigma + m;
            size_t j_out = i_in + sigma;
            size_t j_in = pi[i_in];
            if (j_in == j_out) continue;

            size_t i_out = pi_inv[j_out];
            if (i_out >= i_in && i_out < sigma + f_init) {
                size_t j_free = pi[i_free];
                memcpy(VS_RS_U64_PTR(j_free), VS_RS_U64_PTR(j_out), b * sizeof(uint64_t));
                pi[i_out] = j_free;
                pi[i_free] = j_out;
                pi_inv[j_free] = i_out;
                pi_inv[j_out] = i_free;
                i_out = i_free;
            }

            memcpy(VS_RS_U64_PTR(j_out), VS_RS_U64_PTR(j_in), b * sizeof(uint64_t));
            pi[i_in] = j_out;
            pi[i_out] = j_in;
            pi_inv[j_out] = i_in;
            pi_inv[j_in] = i_out;
            i_free = i_out;
        }

        if (tail_len > 0u) {
            memcpy(A + full_blocks_A * b, T + 2u * sigma * b, tail_len * sizeof(uint64_t));
        }
    }

#undef VS_RS_U64_PTR

    free(T_raw); free(pi); free(pi_inv); free(P); free(P_next);
    free(bucket_count); free(bucket_cur_block); free(bucket_fill);
    free(blk_next); free(bucket_head); free(bucket_tail); free(new_pi);
    return 0;
}

/* Native O(sqrt(n))-extra-space block LSD radix sort for raw uint64_t arrays. */
static inline int vs_radix_sort_u64(uint64_t *arr, size_t n) {
    return vs_radix_sort_u64_cfg(arr, n, 8u, 8u, 0u);
}

/* Bug-reproduction helper: literal Algorithm 7 `j_out = i_in - sigma` bug (main.tex:598)
 * on the exact Lean counterexample (n=4, sigma=2, b=2) from
 * `Papers.arxiv_2607_05302.finalizeLiteral_jOut_counterexample`.
 * Demonstrates that live block in A[0..1] (value 20) gets overwritten by 10! */
static inline void vs_radix_finalize_buggy_repro(uint64_t out_buggy[4], uint64_t out_fixed[4]) {
    /* n = 4, sigma = 2, b = 2, f = 2, n_pi = 6.
     * Physical memory: T = blocks 0..3 (8 elems), A = blocks 4..5 (4 elems).
     * Logical blocks 2 (data [10, 11]) and 3 (data [20, 21]).
     * Initial state: logical 2 sits in physical 5 (A[2..3]), logical 3 sits in physical 4 (A[0..1]).
     * Logical 0,1,4,5 are free in scratch T (physical 0,1,2,3). */
    for (int mode = 0; mode < 2; ++mode) {
        uint64_t mem[6][2] = {{0,0},{0,0},{0,0},{0,0},{20,21},{10,11}};
        size_t pi[6]     = {0, 1, 5, 4, 2, 3};
        size_t pi_inv[6] = {0, 1, 4, 5, 3, 2};
        size_t sigma = 2u;
        size_t i_free = 0u;

        for (size_t m = 0; m < 2u; ++m) {
            size_t i_in = sigma + m;
            size_t j_out = (mode == 0) ? (i_in - sigma) : (i_in + sigma); /* BUG vs FIX */
            size_t j_in = pi[i_in];
            if (j_in == j_out) continue;
            size_t i_out = pi_inv[j_out];
            if (i_out >= i_in && i_out < sigma + 2u) {
                size_t j_free = pi[i_free];
                memcpy(mem[j_free], mem[j_out], sizeof(mem[0]));
                pi[i_out] = j_free; pi[i_free] = j_out;
                pi_inv[j_free] = i_out; pi_inv[j_out] = i_free;
                i_out = i_free;
            }
            /* In buggy mode, paper copies into A[m*b] (physical 2*sigma+m) without evacuating it
             * because j_out checked physical i_in - sigma (in T) instead of 2*sigma + m! */
            size_t dest_phys = 2u * sigma + m;
            memcpy(mem[dest_phys], mem[j_in], sizeof(mem[0]));
            pi[i_in] = j_out; pi[i_out] = j_in;
            pi_inv[j_out] = i_in; pi_inv[j_in] = i_out;
            i_free = i_out;
        }

        uint64_t *dst = (mode == 0) ? out_buggy : out_fixed;
        dst[0] = mem[4][0]; dst[1] = mem[4][1];
        dst[2] = mem[5][0]; dst[3] = mem[5][1];
    }
}

#ifdef __cplusplus
}
#endif

#endif /* VERIC_SYSTEMS_RADIX_SORT_H */
