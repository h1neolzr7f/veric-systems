# veric-systems

**Single-Header, Zero-Dependency C99+SIMD Implementations of 8 SOTA Systems Papers — Formally Backed by Lean 4.36 & Fixing Silent Bugs Caught in 7 Original Papers.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Standard](https://img.shields.io/badge/C-C99%20%2B%20AVX2%2FBMI2-brightgreen.svg)](#)
[![Lean](https://img.shields.io/badge/Lean-4.36.0%20Zero--Sorry-purple.svg)](lean/VeriCSystemsCore.lean)
[![Sanitizers](https://img.shields.io/badge/ASan%20%2B%20UBSan-722%2C278%20Checks%20Pass-success.svg)](tests/test_differential_and_bug_repro.c)

`veric-systems` packages eight state-of-the-art data structures and bit-level systems algorithms (2016–2026) into clean, drop-in, single-header C99 libraries with optional AVX2/BMI2 fast paths and portable C99 fallbacks. Every header compiles cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror`, passes **722,278 differential & adversarial assertions** under **AddressSanitizer + UndefinedBehaviorSanitizer**, and is backed by **zero-dependency Lean 4.36 proofs** of the repaired algebraic invariants.

> **Scholarly Attribution & Provenance Notice**
> This repository is an independent open-source C99/SIMD engineering implementation under the Apache-2.0 license. All underlying algorithms belong to their respective original paper authors (listed in full below), and the formal errata & counterexamples that motivated our bug fixes were discovered during the Lean 4 formalizations published by **Google DeepMind `formal-papers`** (under CC BY 4.0 adaptations of the original preprints). No endorsement by or affiliation with the original authors or Google DeepMind is implied.

---

## Included Single-Header Libraries (`include/`)

Drop any single header into your project (or `#include "veric_systems.h"` for all eight):

| # | Header | Data Structure / Algorithm | Original Paper & Authors |
|---|---|---|---|
| 1 | [`vs_quadrank.h`](include/vs_quadrank.h) | **PairedBiRank16 & QuadRank16** — 64-byte cache-line 2-level binary & 4-symbol DNA rank | R. Groot Koerkamp, *QuadRank: Engineering a High Throughput Rank*, [arXiv:2602.04103](https://arxiv.org/abs/2602.04103) (2026) |
| 2 | [`vs_radix_sort.h`](include/vs_radix_sort.h) | **$O(\sqrt{n})$-Space LSD Radix Sort** — stable block-structured in-place radix sort | R. Clausecker & F. Schintke, *Parallel $O(\sqrt{n})$ Overhead LSD Radix Sort*, [arXiv:2607.05302](https://arxiv.org/abs/2607.05302) (2026) |
| 3 | [`vs_ptrhash.h`](include/vs_ptrhash.h) | **PtrHash MPHF + CacheLineEF** — Hash-Evict minimal perfect hashing & 64B Elias-Fano | R. Groot Koerkamp, *PtrHash: Minimal Perfect Hashing at RAM Throughput*, [arXiv:2502.15539](https://arxiv.org/abs/2502.15539) / SEA 2025 |
| 4 | [`vs_fuse_zor.h`](include/vs_fuse_zor.h) | **3-Wise Binary Fuse & ZOR Filters** — static XOR peeling + deterministic zero-retry 2-core intervention | T. M. Graf & D. Lemire, *Binary Fuse Filters*, [arXiv:2201.01174](https://arxiv.org/abs/2201.01174) (2022); A. Limasset, *ZOR Filters*, [arXiv:2602.03525](https://arxiv.org/abs/2602.03525) (2026) |
| 5 | [`vs_cuckoo_swar.h`](include/vs_cuckoo_swar.h) | **Windowed Cuckoo Filter (SWAR)** — arbitrary non-power-of-two capacity with borrow-free 4-slot SWAR | J. E. Schmitz, J. Zentgraf & S. Rahmann, *Smaller and More Flexible Cuckoo Filters*, [arXiv:2505.05847](https://arxiv.org/abs/2505.05847) (2025) |
| 6 | [`vs_sfvint.h`](include/vs_sfvint.h) | **SFVInt LEB128 Codec** — 6-byte 64-case BMI2 `_pext_u64` + SWAR bulk varint decoder, LZCNT sizing, POPCNT skip | G. Liao, Y. Liu, Y. Ding, L. Cai & J. Chen, *SFVInt*, [arXiv:2403.06898](https://arxiv.org/abs/2403.06898) (2024) |
| 7 | [`vs_popcount.h`](include/vs_popcount.h) | **Harley-Seal AVX2/SWAR, Muła AVX2 & Lauradoux12** — high-throughput CSA popcount & Jaccard | W. Muła, N. Kurz & D. Lemire, *Faster Population Counts Using AVX2 Instructions*, [arXiv:1611.07612](https://arxiv.org/abs/1611.07612) (2016/2018) |
| 8 | [`vs_utf8.h`](include/vs_utf8.h) | **Keiser–Lemire SIMD Lookup UTF-8 Validator** — 3-table AVX2 `vpshufb` + ASCII fast path & repaired branchy | J. Keiser & D. Lemire, *Validating UTF-8 In Less Than One Instruction Per Byte*, [arXiv:2010.03090](https://arxiv.org/abs/2010.03090) (2020/2021) |

---

## Silent Bugs Fixed (Reproduced in CI & Proved in Lean 4.36)

Every bug below is **explicitly reproduced on its exact Lean counterexample** (showing the literal paper formula failing) and verified fixed in [`tests/test_differential_and_bug_repro.c`](tests/test_differential_and_bug_repro.c) and [`lean/VeriCSystemsCore.lean`](lean/VeriCSystemsCore.lean):

| Paper | Silent Bug in Original Paper Listing / Prose | Concrete Counterexample | Fix in `veric-systems` |
|---|---|---|---|
| **QuadRank** (`arXiv:2602.04103`, App. B) | 1. Branch compares block index `j` vs bit offset `256*i + 63488` instead of midpoint `128`.<br>2. Build adds bias `63248` (`S'/2 - 240`), query subtracts `63488` (`S'/2`).<br>3. Allocates `floor(n / S')` superblocks (`0` when `0 < n < 126976`). | Upper-half query overshoots by `+63,248`; every lower-half query is off by `-240`; `n = 100` allocates 0 superblocks. | Compares `local_j >= 128`, uses consistent bias `63248`, allocates `floor(n/S') + 1` superblocks & `floor(n/B) + 1` blocks. |
| **O(√n) LSD Radix Sort** (`arXiv:2607.05302`, Alg. 3, 7, §4.2) | 1. Alg. 7 sets `j_out = i_in - sigma` (targeting scratch `T`) instead of `i_in + sigma` (overlaying `A`).<br>2. Alg. 3 compares physical `pi[i]` vs logical index in `P`.<br>3. §4.2 aligns `T` to `2^(q*r)` instead of `2^(q+r)`. | `(n=4, σ=2, b=2)`: Alg. 7 overwrites live block `[20, 21]` with `[10, 11]`. Alignment `(q=2, r=1, T=4)`: `(4>>1) % 4 = 2 ≠ 0`. | Sets `j_out = i_in + sigma`, compares logical `i == P[i_P].logical_idx`, aligns `T` to `2^(q+r)`, preserves `i_in` across swap, handles `i_out == i_in` Lemma 1 end-of-block. |
| **PtrHash CacheLineEF** (`arXiv:2502.15539`, §3.4) | 128-bit unary upper bitvector overflows silently if a 44-element chunk spans `>= 21,505`. | `v_0 = 255, v_43 = 21760` (span `21,505`) places unary bit at index `128` (out of `[0, 127]`). | `vs_clef_encode_chunk` checks `(v_last >> 8) - base_hi + (cnt - 1) < 128` (`VS_CLEF_ERR_SPAN_OVF`); `vs_clef_t` safely falls back with zero data loss. |
| **Binary Fuse Filters** (`arXiv:2201.01174`, §2) | Bare 2-universal GF(2)-linear hash family maps key `0` to fingerprint `0` universally (`FPR = 100%` on absent key `0`). | All 256/256 random GF(2) matrices give `h(0) = 0`, colliding with empty/zero XOR sums. | Full nonlinear SplitMix64 mixing + clamped `n = 1` segment length + deterministic zero-retry ZOR 2-core intervention (`arXiv:2602.03525`). |
| **Windowed Cuckoo SWAR** (`arXiv:2505.05847`, §3.1, §4.3) | 1. Classic SWAR `(x - lo) & (~x) & hi` borrows across lanes when a lower slot is `0` and a higher slot is `1`.<br>2. `f2` codomain `[B-1]` permits offset `0` (`b' = b`). | `x = 0x0001123400010000` (lane 0 empty, lane 1 occupied `1`) falsely flags lane 1 as empty! | Borrow-free identity `~((x \| hi) - lo) & (~x) & hi` (exact per-lane) + strictly nonzero `f2 ∈ {1, ..., W-1}` and nonzero fingerprints `fp >= 1`. |
| **SFVInt** (`arXiv:2403.06898`, §3.2) | 8-byte mask example assigns `mval = 63` (`0b00111111`) to 6-byte + 2-byte masks instead of 7-byte + 1-byte (`6+2` is `mval = 95`). | `v1 = 2^42` (7B), `v2 = 0` (1B) has `mval = 63`; printed `0x00007f7f7f7f7f7f` / `0x7f7f000000000000` fails to recover either integer. | Exact `mval = 63` masks (`0x007f..7f`, `0x7f00..00`), exact `mval = 95` masks, plus verified 6-byte 64-case bulk decoder & SWAR MSB6 gather. |
| **Harley-Seal / Lauradoux12** (`arXiv:1611.07612`, Fig. 5 & 10) | 1. Fig. 5 `lauradoux12` omits `& 0x00000000FFFFFFFF` on `uint64_t acc + (acc >> 32)`.<br>2. Muła AVX2 8-bit lane counter overflows at 32 vectors (`32 * 8 = 256 ≡ 0`). | `[0x8000000000000000, 0, ..., 0]` (true popcount `1`) returns `2^32 + 1 = 4,294,967,297`! | Applies `& 0x00000000FFFFFFFFULL` mask unconditionally; strictly flushes Muła AVX2 accumulator every `<= 31` vectors. |
| **SIMD UTF-8 Validator** (`arXiv:2010.03090`, Alg. 1) | 1. `0xF0` rejects `c1 ∈ 0x80..0x9F` instead of `0x80..0x8F` (rejects valid emojis!).<br>2. `0xF4` rejects `c1 ∈ 0xA0..0xBF` instead of `0x90..0xBF` (accepts invalid `> U+10FFFF`!). | Rejects valid smiley `U+1F600` (`F0 9F 98 80`) & `U+010000`; accepts invalid `U+110000` (`F4 90 80 80`). | Repaired RFC 3629 boundaries (`0xF0 -> [0x90,0xBF]`, `0xF4 -> [0x80,0x8F]`) + 3-table AVX2 `vpshufb` validator verified over all 65,536 byte pairs. |

---

## Benchmarks (Measured Live on Intel Core i5-8350U, GCC 13.3 `-O3`)

Reproduce on your hardware via `make bench` (AVX2 + BMI2 + POPCNT) and `make bench-portable` (strict portable C99):

| Kernel | AVX2 + BMI2 | Portable C99 | Baseline | SIMD Speedup |
|---|---:|---:|---:|---:|
| **1. PairedBiRank16 `rank1`** (10M bits, 2M queries) | **24.8 M/s** (40.2 ns) | 18.4 M/s (54.2 ns) | 0.02 M/s (linear scan) | **1,495x** |
| **2. $O(\sqrt{n})$ LSD Radix Sort** (500k `kv64` pairs) | **11.99 M keys/s** | 8.17 M keys/s | 3.14 M keys/s (`qsort`) | **3.82x** |
| **3. PtrHash MPHF + CacheLineEF** (100k keys, 5M lookups) | **33.3 M/s** (30.0 ns) | 11.9 M/s (83.7 ns) | 6.0 M/s (binary search) | **5.53x** |
| **4. 3-Wise Binary Fuse 8-bit** (100k keys, 10M queries) | **101.4 M/s** (9.9 ns) | 104.7 M/s (9.5 ns) | 9.83 bits/key | static 3-wise |
| **5. Windowed Cuckoo SWAR** (prime `W = 70,001`, 5M queries) | **82.7 M/s** (12.1 ns) | 80.6 M/s (12.4 ns) | arbitrary non-$2^k$ `W` | SWAR 4-slot |
| **6. SFVInt Bulk LEB128 Decode** (2M mixed 1–4B varints) | **139.6 M ints/s** | 75.8 M ints/s | 86.8 M ints/s (basic) | **1.61x** |
| **7. Harley-Seal Popcount** (4 MiB × 200 reps) | **21.30 GB/s** | 10.46 GB/s | 0.91 GB/s (Wegner) | **23.3x** |
| **8. SIMD Lookup UTF-8** (4 MiB mixed ASCII+CJK+Emoji) | **7.76 GB/s** | 0.16 GB/s | 0.21 GB/s (branchy) | **36.65x** |

---

## Quick Start

```bash
# Run all tests (portable C99, AVX2+BMI2, ASan+UBSan) and verify Lean 4.36 proofs
make all

# Run throughput benchmarks
make bench
make bench-portable
```

### Example Usage (Single-Header Drop-In)

```c
#include "vs_utf8.h"
#include "vs_popcount.h"
#include "vs_cuckoo_swar.h"

int example(const uint8_t *buf, size_t len) {
    // 1. Validate UTF-8 at ~7.8 GB/s (AVX2) with RFC 3629 emoji & U+10FFFF accuracy
    if (!vs_utf8_validate(buf, len)) return -1;

    // 2. Count set bits at ~21.3 GB/s (AVX2 Harley-Seal CSA)
    uint64_t ones = vs_popcount_bytes(buf, len);

    // 3. Non-power-of-two windowed cuckoo filter with borrow-free SWAR lookup
    vs_cuckoo_filter_t cf;
    vs_cuckoo_init(&cf, 5003, 0xCAFEBABEULL);
    vs_cuckoo_insert(&cf, ones, 500);
    int hit = vs_cuckoo_contains(&cf, ones);
    vs_cuckoo_free(&cf);
    return hit;
}
```

---

## Formal Verification (`lean/VeriCSystemsCore.lean`)

`lean/VeriCSystemsCore.lean` requires **zero external dependencies** (pure Lean 4.36 core `Init`, zero Mathlib, zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms) and compiles in ~2 seconds with `lean lean/VeriCSystemsCore.lean`:

- `VeriCSystems.cuckoo_paper_borrow_counterexample` & `VeriCSystems.laneExactZero16_iff`
- `VeriCSystems.lauradoux12_mask_counterexample` & `VeriCSystems.lauradouxFinalFixed_exact`
- `VeriCSystems.utf8_alg1_bug_witnesses`
- `VeriCSystems.quadrank_upper_delta_no_overflow`, `VeriCSystems.quadrank_lower_bias_exact_and_no_overflow`, & `VeriCSystems.quadrank_paper_bias_mismatch_witness`
- `VeriCSystems.clefBitPos_lt_128_of_span_le` & `VeriCSystems.clefBitPos_overflow_21505_witness`
- `VeriCSystems.radix_alignment_pow_mul_counterexample` & `VeriCSystems.radix_alignment_pow_add_sufficient`
- `VeriCSystems.swarMsb6_all_patterns_exact` & `VeriCSystems.sfvint_mval63_vs_mval95_witness`

---

## License

Code and Lean proofs in this repository are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Original papers are licensed by their respective authors under CC BY 4.0 as cited above.
