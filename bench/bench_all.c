/*
 * bench_all.c — Throughput & Latency Benchmarks for all 11 veric-systems Headers
 *               (12 SOTA Papers) vs. Naive Reference Baselines.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "veric_systems.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t bench_rng(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static int cmp_kv64(const void *a, const void *b) {
    uint64_t ka = ((const vs_kv64_t *)a)->key;
    uint64_t kb = ((const vs_kv64_t *)b)->key;
    return (ka > kb) - (ka < kb);
}

static uint64_t naive_popcount_bytes(const uint8_t *data, size_t n) {
    uint64_t c = 0ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint8_t b = data[i];
        while (b) { b &= (uint8_t)(b - 1u); c++; }
    }
    return c;
}

static uint64_t naive_utf8_branchy_no_ascii(const uint8_t *s, size_t len) {
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = s[i];
        if (b0 < 0x80u) i += 1u;
        else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len || (s[i + 1u] & 0xC0u) != 0x80u) return 0u;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len || (s[i + 1u] & 0xC0u) != 0x80u || (s[i + 2u] & 0xC0u) != 0x80u) return 0u;
            if ((b0 == 0xE0u && s[i + 1u] < 0xA0u) || (b0 == 0xEDu && s[i + 1u] >= 0xA0u)) return 0u;
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len || (s[i + 1u] & 0xC0u) != 0x80u || (s[i + 2u] & 0xC0u) != 0x80u || (s[i + 3u] & 0xC0u) != 0x80u) return 0u;
            if ((b0 == 0xF0u && s[i + 1u] < 0x90u) || (b0 == 0xF4u && s[i + 1u] >= 0x90u)) return 0u;
            i += 4u;
        } else return 0u;
    }
    return 1u;
}

static int64_t naive_ozaki_crt_scalar(
    const vs_ozaki_plan_t *plan,
    const int8_t *a,
    const int8_t *b,
    size_t k
) {
    uint16_t res[VS_OZAKI_MAX_MODULI];
    for (size_t j = 0u; j < plan->num_moduli; ++j) {
        int64_t m = (int64_t)plan->moduli[j];
        int64_t acc = 0;
        for (size_t i = 0u; i < k; ++i) {
            int64_t ra = ((int64_t)a[i]) % m;
            int64_t rb = ((int64_t)b[i]) % m;
            acc += ra * rb;
        }
        acc %= m;
        if (acc < 0) acc += m;
        res[j] = (uint16_t)acc;
    }
    int64_t out = 0;
    vs_ozaki_crt_reconstruct(plan, res, &out);
    return out;
}

static void naive_pq_encode_f32(
    const float *X,
    const float *C,
    size_t N,
    size_t D,
    size_t M,
    size_t K,
    uint8_t *out
) {
    size_t ds = D / M;
    for (size_t i = 0u; i < N; ++i) {
        const float *x = X + i * D;
        for (size_t m = 0u; m < M; ++m) {
            const float *xm = x + m * ds;
            const float *cm = C + m * K * ds;
            float best_d = (float)INFINITY;
            uint8_t best_k = 0u;
            for (size_t k = 0u; k < K; ++k) {
                const float *ck = cm + k * ds;
                float d2 = 0.0f;
                for (size_t d = 0u; d < ds; ++d) {
                    float diff = xm[d] - ck[d];
                    d2 += diff * diff;
                }
                if (d2 < best_d) {
                    best_d = d2;
                    best_k = (uint8_t)k;
                }
            }
            out[i * M + m] = best_k;
        }
    }
}

static void naive_adc_scan_f32(
    const uint8_t *codes,
    size_t N,
    size_t M,
    size_t K,
    const float *lut,
    float *out
) {
    for (size_t i = 0u; i < N; ++i) {
        const uint8_t *c = codes + i * M;
        float s = 0.0f;
        for (size_t m = 0u; m < M; ++m) s += lut[m * K + c[m]];
        out[i] = s;
    }
}

static volatile uint64_t g_sink = 0ULL;

int main(void) {
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    printf("veric-systems Benchmark Suite\n");
#if defined(__AVX2__)
    printf("Compiled with: AVX2");
#else
    printf("Compiled with: Portable C99");
#endif
#if defined(__FMA__)
    printf(" + FMA");
#endif
#if defined(__BMI__)
    printf(" + BMI1");
#endif
#if defined(__BMI2__)
    printf(" + BMI2\n\n");
#else
    printf("\n\n");
#endif

    printf("%-28s | %-18s | %-18s | %-10s\n", "Kernel", "veric-systems", "Baseline", "Speedup");
    printf("------------------------------------------------------------------------------------\n");

    /* 1. QuadRank / PairedBiRank16 (10M bits, 2M random rank queries) */
    {
        uint64_t nbits = 10000000ULL;
        uint8_t *bits = (uint8_t *)malloc((size_t)(nbits / 8u));
        for (size_t i = 0; i < nbits / 8u; ++i) bits[i] = (uint8_t)(bench_rng(&rng) & 0xFFu);
        vs_paired_birank16_t br;
        vs_paired_birank16_build(&br, bits, nbits);

        size_t Q = 2000000u;
        uint64_t *qs = (uint64_t *)malloc(Q * sizeof(uint64_t));
        for (size_t i = 0; i < Q; ++i) qs[i] = bench_rng(&rng) % (nbits + 1u);

        double t0 = now_sec();
        uint64_t acc = 0ULL;
        for (size_t i = 0; i < Q; ++i) acc += vs_paired_birank16_rank1(&br, qs[i]);
        double dt_vs = now_sec() - t0;
        g_sink ^= acc;

        /* Naive linear word-popcount scan baseline (scaled over 2000 queries) */
        size_t Q_ref = 2000u;
        t0 = now_sec();
        uint64_t acc_ref = 0ULL;
        for (size_t i = 0; i < Q_ref; ++i) {
            uint64_t q = qs[i];
            size_t full_w = (size_t)(q / 64u);
            uint64_t c = 0ULL;
            for (size_t w = 0; w < full_w; ++w) {
                uint64_t v; memcpy(&v, bits + w * 8u, 8u);
                c += vs_popcount_u64_fast(v);
            }
            acc_ref += c;
        }
        double dt_ref = (now_sec() - t0) * ((double)Q / (double)Q_ref);
        g_sink ^= acc_ref;

        double mops = (double)Q / dt_vs / 1e6;
        double ns_op = dt_vs / (double)Q * 1e9;
        printf("%-28s | %6.1f M/s (%4.1fns) | %7.2f M/s        | %7.1fx\n",
               "1. PairedBiRank16 rank1", mops, ns_op, (double)Q / dt_ref / 1e6, dt_ref / dt_vs);

        vs_paired_birank16_free(&br);
        free(qs); free(bits);
    }

    /* 2. O(sqrt(n)) LSD Radix Sort (500,000 kv64 pairs vs qsort) */
    {
        size_t N = 500000u;
        vs_kv64_t *a = (vs_kv64_t *)malloc(N * sizeof(vs_kv64_t));
        vs_kv64_t *b = (vs_kv64_t *)malloc(N * sizeof(vs_kv64_t));
        for (size_t i = 0; i < N; ++i) {
            a[i].key = bench_rng(&rng);
            a[i].val = (uint64_t)i;
            b[i] = a[i];
        }
        double t0 = now_sec();
        vs_radix_sort_kv64(a, N);
        double dt_vs = now_sec() - t0;

        t0 = now_sec();
        qsort(b, N, sizeof(vs_kv64_t), cmp_kv64);
        double dt_ref = now_sec() - t0;
        g_sink ^= a[N / 2u].key ^ b[N / 2u].key;

        printf("%-28s | %6.2f M keys/s    | %6.2f M keys/s    | %7.2fx\n",
               "2. O(sqrt(n)) LSD RadixSort",
               (double)N / dt_vs / 1e6, (double)N / dt_ref / 1e6, dt_ref / dt_vs);
        free(a); free(b);
    }

    /* 3. PtrHash MPHF + CacheLineEF (100,000 keys, 5M lookups vs binary search) */
    {
        size_t N = 100000u;
        uint64_t *keys = (uint64_t *)malloc(N * sizeof(uint64_t));
        for (size_t i = 0; i < N; ++i) keys[i] = ((uint64_t)i + 1ULL) * 0x9e3779b97f4a7c15ULL;
        vs_ptrhash_t ph;
        vs_ptrhash_build(&ph, keys, N);

        /* Prepare sorted array for binary search baseline */
        uint64_t *sorted = (uint64_t *)malloc(N * sizeof(uint64_t));
        memcpy(sorted, keys, N * sizeof(uint64_t));
        vs_radix_sort_u64(sorted, N);

        size_t Q = 5000000u;
        double t0 = now_sec();
        uint64_t acc = 0ULL;
        for (size_t i = 0; i < Q; ++i) acc += vs_ptrhash_index(&ph, keys[i % N]);
        double dt_vs = now_sec() - t0;

        t0 = now_sec();
        uint64_t acc_ref = 0ULL;
        for (size_t i = 0; i < Q; ++i) {
            uint64_t k = keys[i % N];
            size_t lo = 0u, hi = N;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (sorted[mid] < k) lo = mid + 1u; else hi = mid;
            }
            acc_ref += lo;
        }
        double dt_ref = now_sec() - t0;
        g_sink ^= acc ^ acc_ref;

        printf("%-28s | %6.1f M/s (%4.1fns) | %6.1f M/s (bsearch)| %7.2fx\n",
               "3. PtrHash MPHF + CLEF",
               (double)Q / dt_vs / 1e6, dt_vs / (double)Q * 1e9,
               (double)Q / dt_ref / 1e6, dt_ref / dt_vs);
        vs_ptrhash_free(&ph);
        free(keys); free(sorted);
    }

    /* 4. Binary Fuse / ZOR Filter (100,000 keys, 10M queries) */
    {
        size_t N = 100000u;
        uint64_t *keys = (uint64_t *)malloc(N * sizeof(uint64_t));
        for (size_t i = 0; i < N; ++i) keys[i] = ((uint64_t)i + 1ULL) * 0xBF58476D1CE4E5B9ULL;
        vs_binary_fuse_t bf;
        vs_binary_fuse_build(&bf, keys, N, 8u);

        size_t Q = 10000000u;
        double t0 = now_sec();
        uint64_t acc = 0ULL;
        for (size_t i = 0; i < Q; ++i) acc += (uint64_t)vs_binary_fuse_contains(&bf, keys[i % N]);
        double dt_vs = now_sec() - t0;
        g_sink ^= acc;

        printf("%-28s | %6.1f M/s (%4.1fns) | %.2f bits/key      | (static)\n",
               "4. Binary Fuse 8-bit",
               (double)Q / dt_vs / 1e6, dt_vs / (double)Q * 1e9,
               (double)vs_binary_fuse_size_bytes(&bf) * 8.0 / (double)N);
        vs_binary_fuse_free(&bf);
        free(keys);
    }

    /* 5. Windowed Cuckoo SWAR (50,000 keys, 5M SWAR lookups) */
    {
        size_t W = 70001u; /* Non-power-of-two prime! */
        size_t N = 50000u;
        uint64_t *keys = (uint64_t *)malloc(N * sizeof(uint64_t));
        vs_cuckoo_filter_t cf;
        vs_cuckoo_init(&cf, W, 0x13579BDF2468ACE0ULL);
        for (size_t i = 0; i < N; ++i) {
            keys[i] = ((uint64_t)i + 1ULL) * 0x517cc1b727220a95ULL;
            vs_cuckoo_insert(&cf, keys[i], 500u);
        }

        size_t Q = 5000000u;
        double t0 = now_sec();
        uint64_t acc = 0ULL;
        for (size_t i = 0; i < Q; ++i) acc += (uint64_t)vs_cuckoo_contains(&cf, keys[i % N]);
        double dt_vs = now_sec() - t0;
        g_sink ^= acc;

        printf("%-28s | %6.1f M/s (%4.1fns) | prime W=%zu       | (SWAR)\n",
               "5. Windowed Cuckoo SWAR",
               (double)Q / dt_vs / 1e6, dt_vs / (double)Q * 1e9, W);
        vs_cuckoo_free(&cf);
        free(keys);
    }

    /* 6. SFVInt Bulk LEB128 Decoder (2,000,000 realistic 1..4-byte varints vs byte-by-byte) */
    {
        size_t N = 2000000u;
        uint8_t *enc = (uint8_t *)malloc(N * 5u + 16u);
        uint64_t *out = (uint64_t *)malloc(N * sizeof(uint64_t));
        size_t enc_len = 0u;
        for (size_t i = 0; i < N; ++i) {
            uint64_t r = bench_rng(&rng);
            /* Uniformly mixed 1/2/3/4-byte varints (realistic posting-list / delta stream) */
            unsigned width = (unsigned)(r & 3u);
            uint64_t v = (width == 0u) ? (r & 0x7Fu) :
                         (width == 1u) ? (0x80ULL + (r & 0x3F00u)) :
                         (width == 2u) ? (0x4000ULL + (r & 0x1F0000u)) :
                                         (0x200000ULL + (r & 0x0F000000u));
            enc_len += vs_leb128_encode_u64(v, enc + enc_len);
        }

        int reps = 15;
        double t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&enc[0] = enc[0];
            g_sink ^= vs_sfvint_decode_u64(enc, enc_len, out, N);
        }
        double dt_vs = now_sec() - t0;

        t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&enc[0] = enc[0];
            g_sink ^= vs_leb128_decode_basic_u64(enc, enc_len, out, N);
        }
        double dt_ref = now_sec() - t0;

        printf("%-28s | %6.1f M ints/s    | %6.1f M ints/s    | %7.2fx\n",
               "6. SFVInt LEB128 Decode",
               (double)N * reps / dt_vs / 1e6,
               (double)N * reps / dt_ref / 1e6,
               dt_ref / dt_vs);
        free(enc); free(out);
    }

    /* 7. Harley-Seal AVX2/SWAR Popcount (4 MiB buffer x 200 reps vs Wegner loop) */
    {
        size_t N = 4u * 1024u * 1024u;
        uint8_t *buf = (uint8_t *)malloc(N);
        for (size_t i = 0; i < N; ++i) buf[i] = (uint8_t)(bench_rng(&rng) & 0xFFu);

        int reps = 200;
        double t0 = now_sec();
        uint64_t acc = 0ULL;
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&buf[0] = buf[0];
            acc += vs_popcount_bytes(buf, N);
        }
        double dt_vs = now_sec() - t0;

        int ref_reps = 10;
        t0 = now_sec();
        uint64_t acc_ref = 0ULL;
        for (int r = 0; r < ref_reps; ++r) {
            *(volatile uint8_t *)&buf[0] = buf[0];
            acc_ref += naive_popcount_bytes(buf, N);
        }
        double dt_ref = (now_sec() - t0) * ((double)reps / (double)ref_reps);
        g_sink ^= acc ^ acc_ref;

        double gbps_vs = ((double)N * reps) / dt_vs / 1e9;
        double gbps_ref = ((double)N * reps) / dt_ref / 1e9;
        printf("%-28s | %6.2f GB/s        | %6.2f GB/s        | %7.1fx\n",
               "7. Harley-Seal Popcount", gbps_vs, gbps_ref, dt_ref / dt_vs);
        free(buf);
    }

    /* 8. SIMD/Lookup UTF-8 Validator (4 MiB mixed UTF-8+Emoji+ASCII x 100 reps) */
    {
        size_t N = 4u * 1024u * 1024u;
        uint8_t *buf = (uint8_t *)malloc(N + 8u);
        size_t pos = 0u;
        while (pos + 4u < N) {
            uint64_t r = bench_rng(&rng) % 10u;
            if (r < 6u) {
                buf[pos++] = (uint8_t)('a' + (r % 26u));
            } else if (r < 8u) {
                buf[pos++] = 0xC3u; buf[pos++] = 0xA9u; /* é */
            } else if (r < 9u) {
                buf[pos++] = 0xE4u; buf[pos++] = 0xB8u; buf[pos++] = 0xADu; /* 中 */
            } else {
                buf[pos++] = 0xF0u; buf[pos++] = 0x9Fu; buf[pos++] = 0x98u; buf[pos++] = 0x80u; /* 😀 */
            }
        }

        int reps = 100;
        double t0 = now_sec();
        uint64_t acc = 0ULL;
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&buf[0] = buf[0];
            acc += (uint64_t)vs_utf8_validate(buf, pos);
        }
        double dt_vs = now_sec() - t0;

        int ref_reps = 20;
        t0 = now_sec();
        uint64_t acc_ref = 0ULL;
        for (int r = 0; r < ref_reps; ++r) {
            *(volatile uint8_t *)&buf[0] = buf[0];
            acc_ref += naive_utf8_branchy_no_ascii(buf, pos);
        }
        double dt_ref = (now_sec() - t0) * ((double)reps / (double)ref_reps);
        g_sink ^= acc ^ acc_ref;

        double gbps_vs = ((double)pos * reps) / dt_vs / 1e9;
        double gbps_ref = ((double)pos * reps) / dt_ref / 1e9;
        printf("%-28s | %6.2f GB/s        | %6.2f GB/s        | %7.2fx\n",
               "8. SIMD Lookup UTF-8", gbps_vs, gbps_ref, dt_ref / dt_vs);
        free(buf);
    }

    /* 9. Ozaki-II INT8-as-FP64 8-Modulus CRT Dot Product (K=65,536, M > 2^54) */
    {
        size_t K = 65536u;
        vs_ozaki_plan_t fp64;
        vs_ozaki_plan_init_fp64(&fp64);
        int8_t *a = (int8_t *)malloc(K);
        int8_t *b = (int8_t *)malloc(K);
        uint8_t *a_sl[8];
        int8_t  *b_sl[8];
        const uint8_t *ca_sl[8];
        const int8_t  *cb_sl[8];
        for (size_t i = 0u; i < K; ++i) {
            a[i] = (int8_t)((int)(bench_rng(&rng) % 255u) - 127);
            b[i] = (int8_t)((int)(bench_rng(&rng) % 255u) - 127);
        }
        for (size_t j = 0u; j < 8u; ++j) {
            a_sl[j] = (uint8_t *)malloc(K);
            b_sl[j] = (int8_t *)malloc(K);
            vs_ozaki_reduce_mod_u8(&fp64, j, a, a_sl[j], K);
            vs_ozaki_reduce_mod_s8(&fp64, j, b, b_sl[j], K);
            ca_sl[j] = a_sl[j];
            cb_sl[j] = b_sl[j];
        }

        int reps = 1500;
        double t0 = now_sec();
        int64_t acc = 0;
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&a_sl[0][0] = a_sl[0][0];
            int64_t out = 0;
            vs_ozaki_dot_slices_exact(&fp64, ca_sl, cb_sl, K, 127u, 127u, &out);
            acc ^= out;
        }
        double dt_vs = now_sec() - t0;

        int ref_reps = 20;
        t0 = now_sec();
        int64_t acc_ref = 0;
        for (int r = 0; r < ref_reps; ++r) {
            *(volatile int8_t *)&a[0] = a[0];
            acc_ref ^= naive_ozaki_crt_scalar(&fp64, a, b, K);
        }
        double dt_ref = (now_sec() - t0) * ((double)reps / (double)ref_reps);
        g_sink ^= (uint64_t)acc ^ (uint64_t)acc_ref;

        /* Effective exact FP64-grade dot-product elements/sec (GOPS = 10^9 MACs/s) */
        double gops_vs  = ((double)K * reps) / dt_vs / 1e9;
        double gops_ref = ((double)K * reps) / dt_ref / 1e9;
        printf("%-28s | %6.2f GOPS (FP64) | %6.3f GOPS       | %7.1fx\n",
               "9. Ozaki-II 8-Mod CRT Dot", gops_vs, gops_ref, dt_ref / dt_vs);
        for (size_t j = 0u; j < 8u; ++j) { free(a_sl[j]); free(b_sl[j]); }
        free(a); free(b);
    }

    /* 10. CS-PQ: 100k x 128-D (M=16, K=256) Encoding & ADC Scanning */
    {
        const size_t N = 100000u, D = 128u, M = 16u, K = 256u;
        float *X = (float *)malloc(N * D * sizeof(float));
        float *C = (float *)malloc(K * D * sizeof(float));
        float *Q = (float *)malloc(D * sizeof(float));
        uint8_t *codes = (uint8_t *)malloc(N * M);
        uint8_t *codes_ref = (uint8_t *)malloc(10000u * M);
        float *lut = (float *)malloc(M * K * sizeof(float));
        float *dists = (float *)malloc(N * sizeof(float));

        for (size_t i = 0u; i < N * D; ++i) {
            X[i] = (float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFFFULL) - (1 << 23)) / (float)(1 << 23);
        }
        for (size_t i = 0u; i < K * D; ++i) {
            C[i] = (float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFFFULL) - (1 << 23)) / (float)(1 << 23);
        }
        for (size_t i = 0u; i < D; ++i) {
            Q[i] = (float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFFFULL) - (1 << 23)) / (float)(1 << 23);
        }

        vs_cspq_codebook_t cb;
        vs_cspq_init(&cb, D, M, K, C);

        /* 10a. CS-PQ Encoding (100k x 128-D) vs Naive scalar (scaled from 10k) */
        double t0 = now_sec();
        vs_cspq_encode_batch(&cb, X, N, codes);
        double dt_enc = now_sec() - t0;
        g_sink ^= codes[N * M / 2u];

        const size_t N_ref = 10000u;
        t0 = now_sec();
        naive_pq_encode_f32(X, C, N_ref, D, M, K, codes_ref);
        double dt_enc_ref = (now_sec() - t0) * ((double)N / (double)N_ref);
        g_sink ^= codes_ref[N_ref * M / 2u];

        printf("%-28s | %6.3f M vec/s     | %6.3f M vec/s     | %7.2fx\n",
               "10a. CS-PQ Encode (100kx128)",
               (double)N / dt_enc / 1e6,
               (double)N / dt_enc_ref / 1e6,
               dt_enc_ref / dt_enc);

        /* 10b. CS-PQ Full ADC Scan (100k x M=16 x 200 reps) */
        vs_cspq_build_lut(&cb, Q, lut);
        int reps = 200;
        t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&codes[0] = codes[0];
            vs_cspq_adc_scan_batch(codes, N, M, K, lut, VS_CSPQ_NO_EARLY_EXIT, dists);
            g_sink ^= (uint64_t)(dists[r] * 1000.0f);
        }
        double dt_adc = now_sec() - t0;

        t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&codes[0] = codes[0];
            naive_adc_scan_f32(codes, N, M, K, lut, dists);
            g_sink ^= (uint64_t)(dists[r] * 1000.0f);
        }
        double dt_adc_ref = now_sec() - t0;

        printf("%-28s | %6.1f M vec/s     | %6.1f M vec/s     | %7.2fx\n",
               "10b. CS-PQ ADC Scan (full)",
               (double)N * reps / dt_adc / 1e6,
               (double)N * reps / dt_adc_ref / 1e6,
               dt_adc_ref / dt_adc);

        /* 10c. CS-PQ Early-Exit Top-10 ADC Scan (100k x M=16 x 200 reps) */
        size_t top_idx[10];
        float  top_dist[10];
        size_t top_cnt = 0u;
        t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            *(volatile uint8_t *)&codes[0] = codes[0];
            vs_cspq_adc_topk(codes, N, M, K, lut, 10u, top_idx, top_dist, &top_cnt);
            g_sink ^= top_idx[0];
        }
        double dt_topk = now_sec() - t0;

        printf("%-28s | %6.1f M vec/s     | %6.1f M vec/s     | %7.2fx\n",
               "10c. CS-PQ ADC Top-10 Pruned",
               (double)N * reps / dt_topk / 1e6,
               (double)N * reps / dt_adc_ref / 1e6,
               dt_adc_ref / dt_topk);

        vs_cspq_free(&cb);
        free(X); free(C); free(Q); free(codes); free(codes_ref); free(lut); free(dists);
    }

    /* 11. MERIT In-Place Dynamic Delete + RP-Tuning In-Place alpha-Prune + Search (20k x 32-D) */
    {
        const uint32_t N = 20000u, DEL_N = 5000u, D = 32u, NCL = 64u, NQ = 500u;
        float *ctrs = (float *)malloc((size_t)NCL * D * sizeof(float));
        float *vecs = (float *)malloc((size_t)N * D * sizeof(float));
        float *qrys = (float *)malloc((size_t)NQ * D * sizeof(float));
        uint32_t *slots = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));

        for (uint32_t i = 0u; i < NCL * D; ++i) {
            ctrs[i] = 2.0f * ((float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFu) - 32768) / 16384.0f);
        }
        for (uint32_t i = 0u; i < N; ++i) {
            uint32_t c = (uint32_t)(bench_rng(&rng) % NCL);
            for (uint32_t d = 0u; d < D; ++d) {
                float noise = 0.35f * ((float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFu) - 32768) / 16384.0f);
                vecs[(size_t)i * D + d] = ctrs[(size_t)c * D + d] + noise;
            }
        }
        for (uint32_t q = 0u; q < NQ; ++q) {
            uint32_t c = (uint32_t)(bench_rng(&rng) % NCL);
            for (uint32_t d = 0u; d < D; ++d) {
                float noise = 0.35f * ((float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFu) - 32768) / 16384.0f);
                qrys[(size_t)q * D + d] = ctrs[(size_t)c * D + d] + noise;
            }
        }

        vs_merit_config_t cfg = vs_merit_default_config(D, N);
        cfg.max_deg = 28u;
        cfg.ef_construction = 64u;
        cfg.ef_delete = 24u;
        cfg.alpha = 1.35f;

        vs_merit_graph_t g;
        vs_merit_init(&g, &cfg);
        for (uint32_t i = 0u; i < N; ++i) {
            vs_merit_insert(&g, (uint64_t)(i + 1u), vecs + (size_t)i * D, &slots[i]);
        }

        /* 11a. MERIT In-Place Delete (5,000 vectors) vs Full Rebuild of surviving 15,000 */
        double t0 = now_sec();
        for (uint32_t i = 0u; i < DEL_N; ++i) {
            vs_merit_delete(&g, slots[i]);
        }
        double dt_del = now_sec() - t0;

        vs_merit_graph_t g_rb;
        vs_merit_config_t cfg_rb = cfg;
        cfg_rb.alpha = 1.05f;
        cfg_rb.max_deg = 20u;
        vs_merit_init(&g_rb, &cfg_rb);
        t0 = now_sec();
        for (uint32_t i = DEL_N; i < N; ++i) {
            vs_merit_insert(&g_rb, (uint64_t)(i + 1u), vecs + (size_t)i * D, NULL);
        }
        double dt_rb = now_sec() - t0;
        vs_merit_free(&g_rb);

        printf("%-28s | %6.1f k del/s     | %6.2f s rebuild  | %7.2fx\n",
               "11a. MERIT In-Place Del (5k)",
               (double)DEL_N / dt_del / 1e3,
               dt_rb,
               dt_rb / dt_del);

        /* 11b. Prune, Don't Rebuild: In-Place alpha-Tuning (1.35 -> 1.05, M=20) vs Rebuild */
        vs_merit_prune_stats_t pst = {0};
        t0 = now_sec();
        vs_merit_prune_alpha(&g, 1.05f, 20u, &pst);
        double dt_prune = now_sec() - t0;
        g_sink ^= pst.edges_after;

        printf("%-28s | %6.1f ms in-place | %6.1f ms rebuild | %7.1fx\n",
               "11b. RP-Tuning alpha-Prune",
               dt_prune * 1e3,
               dt_rb * 1e3,
               dt_rb / dt_prune);

        /* 11c. MERIT Greedy Beam Search Top-10 (ef=96) vs Brute-Force L2 Scan */
        vs_merit_result_t res[10];
        uint32_t cnt = 0u;
        t0 = now_sec();
        for (uint32_t q = 0u; q < NQ; ++q) {
            vs_merit_search(&g, qrys + (size_t)q * D, 10u, 96u, res, &cnt);
            if (cnt > 0u) g_sink ^= res[0].ext_id;
        }
        double dt_q = now_sec() - t0;

        t0 = now_sec();
        for (uint32_t q = 0u; q < NQ; ++q) {
            const float *qv = qrys + (size_t)q * D;
            float best = FLT_MAX;
            uint32_t best_s = 0u;
            for (uint32_t s = 0u; s < g.allocated_slots; ++s) {
                if (!g.live[s]) continue;
                float d = vs_merit_l2_sq_scalar(qv, vs_merit_vec_ptr(&g, s), D);
                if (d < best) { best = d; best_s = s; }
            }
            g_sink ^= best_s;
        }
        double dt_bf = now_sec() - t0;

        printf("%-28s | %6.2f k QPS       | %6.2f k QPS (BF) | %7.2fx\n",
               "11c. MERIT Beam Top-10",
               (double)NQ / dt_q / 1e3,
               (double)NQ / dt_bf / 1e3,
               dt_bf / dt_q);

        vs_merit_free(&g);
        free(ctrs); free(vecs); free(qrys); free(slots);
    }

    /* 12. 4-Way Batched AVX2 SQ8 + Zero-Pad Block-128 FWHT Router (8k x 512-D, 16MB FP32) */
    {
        const uint32_t N = 8000u, D = 512u, NQ = 200u;
        float *vecs = (float *)malloc((size_t)N * D * sizeof(float));
        float *qrys = (float *)malloc((size_t)NQ * D * sizeof(float));
        for (size_t i = 0u; i < (size_t)N * D; ++i) {
            vecs[i] = ((float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFu) - 32768)) / 16384.0f;
        }
        for (size_t i = 0u; i < (size_t)NQ * D; ++i) {
            qrys[i] = ((float)((int32_t)((bench_rng(&rng) >> 40) & 0xFFFFu) - 32768)) / 16384.0f;
        }
        /* Inject 10x realistic LLM outlier channel on dim 0 to exercise FWHT rotation */
        for (uint32_t i = 0u; i < N; ++i) vecs[(size_t)i * D] *= 10.0f;
        for (uint32_t q = 0u; q < NQ; ++q) qrys[(size_t)q * D] *= 10.0f;

        vs_merit_config_t cfg = vs_merit_default_config(D, N + 16u);
        cfg.max_deg = 24u;
        cfg.ef_construction = 48u;
        cfg.ef_delete = 24u;
        cfg.alpha = 1.2f;

        vs_merit_graph_t g;
        vs_merit_init(&g, &cfg);
        for (uint32_t i = 0u; i < N; ++i) {
            vs_merit_insert(&g, (uint64_t)(i + 1u), vecs + (size_t)i * D, NULL);
        }

        vs_sq8_router_t sr;
        vs_sq8_router_init_rotated(&sr, &g, 32u, 0x20261209ULL);
        vs_sq8_router_sync(&sr, &g);

        vs_merit_result_t res[10];
        uint32_t cnt = 0u;
        double t0 = now_sec();
        for (uint32_t q = 0u; q < NQ; ++q) {
            vs_merit_search(&g, qrys + (size_t)q * D, 10u, 64u, res, &cnt);
            if (cnt > 0u) g_sink ^= res[0].ext_id;
        }
        double dt_fp32 = now_sec() - t0;

        t0 = now_sec();
        for (uint32_t q = 0u; q < NQ; ++q) {
            vs_sq8_router_search(&sr, &g, qrys + (size_t)q * D, 10u, 64u, res, &cnt, NULL);
            if (cnt > 0u) g_sink ^= res[0].ext_id;
        }
        double dt_sq8 = now_sec() - t0;

        printf("%-28s | %6.2f k QPS       | %6.2f k QPS (F32)| %7.2fx\n",
               "12. FWHT 4x-SQ8 (8kx512-D)",
               (double)NQ / dt_sq8 / 1e3,
               (double)NQ / dt_fp32 / 1e3,
               dt_fp32 / dt_sq8);

        vs_sq8_router_free(&sr);
        vs_merit_free(&g);
        free(vecs);
        free(qrys);
    }

    return 0;
}
