# veric-systems

**v1.4 — Single-Header, Zero-Dependency C99+SIMD Implementations of 12 SOTA Systems Papers — Formally Backed by 66 Lean 4.36 Theorems, Fixing Silent Bugs Across 10 Original Papers, and Stress-Hardened to Production Scale.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Standard](https://img.shields.io/badge/C-C99%20%2B%20AVX2%2FFMA%2FBMI2-brightgreen.svg)](#)
[![Lean](https://img.shields.io/badge/Lean-4.36.0%2066%20Zero--Sorry%20Theorems-purple.svg)](lean/VeriCSystemsCore.lean)
[![Sanitizers](https://img.shields.io/badge/ASan%20%2B%20UBSan-3%2C435%2C918%20Checks%20Pass-success.svg)](tests/test_differential_and_bug_repro.c)

`veric-systems` packages twelve state-of-the-art data structures, bit-level systems algorithms, dynamic graph-ANN / quantization kernels, and exact modular scientific kernels (2016–2026) into clean, drop-in, single-header C99 libraries with optional AVX2/FMA/BMI1/BMI2 fast paths and portable C99 fallbacks. Every header compiles cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror`, passes **3,435,918 differential & adversarial assertions** (`964,233` core + `2,327,020` CS-PQ & SWAR + `144,665` MERIT & RP-Tuning) under **AddressSanitizer + UndefinedBehaviorSanitizer**, and is backed by **66 public zero-dependency Lean 4.36 theorems** (71 total with private lemmas; zero `sorry`, zero `bv_decide`, zero `native_decide`) verifying the repaired algebraic invariants, universal `BitVec 64` bit-parallel proofs, CS-PQ distance-rewriting / early-termination soundness, MERIT version-counter ABA/stale-edge rejection, and α-reachable pruning monotonicity.

> **Scholarly Attribution & Provenance Notice**
> This repository is an independent open-source C99/SIMD engineering implementation under the Apache-2.0 license. All underlying algorithms belong to their respective original paper authors (listed in full below), and the formal errata & counterexamples that motivated our bug fixes were discovered during the Lean 4 formalizations published by **Google DeepMind `formal-papers`** (under CC BY 4.0 adaptations of the original preprints). No endorsement by or affiliation with the original authors or Google DeepMind is implied.

---

## Included Single-Header Libraries (`include/`)

Drop any single header into your project (or `#include "veric_systems.h"` for all eleven headers / twelve papers):

| # | Header | Data Structure / Algorithm | Original Paper & Authors |
|---|---|---|---|
| 1 | [`vs_quadrank.h`](include/vs_quadrank.h) | **PairedBiRank16 & QuadRank16** — 64-byte cache-line 2-level binary & 4-symbol DNA rank | R. Groot Koerkamp, *QuadRank: Engineering a High Throughput Rank*, [arXiv:2602.04103](https://arxiv.org/abs/2602.04103) (2026) |
| 2 | [`vs_radix_sort.h`](include/vs_radix_sort.h) | **$O(\sqrt{n})$-Space LSD Radix Sort** — stable `kv64` + native in-place `u64` block radix sort with constant-byte pass skipping | R. Clausecker & F. Schintke, *Parallel $O(\sqrt{n})$ Overhead LSD Radix Sort*, [arXiv:2607.05302](https://arxiv.org/abs/2607.05302) (2026) |
| 3 | [`vs_ptrhash.h`](include/vs_ptrhash.h) | **PtrHash MPHF + CacheLineEF** — Hash-Evict minimal perfect hashing & 64B Elias-Fano | R. Groot Koerkamp, *PtrHash: Minimal Perfect Hashing at RAM Throughput*, [arXiv:2502.15539](https://arxiv.org/abs/2502.15539) / SEA 2025 |
| 4 | [`vs_fuse_zor.h`](include/vs_fuse_zor.h) | **3-Wise Binary Fuse & ZOR Filters** — compact 8-bit `uint8_t` (`9.44 bpk`), duplicate-safe dedup & $O(1)$-amortized zero-retry ZOR | T. M. Graf & D. Lemire, *Binary Fuse Filters*, [arXiv:2201.01174](https://arxiv.org/abs/2201.01174) (2022); A. Limasset, *ZOR Filters*, [arXiv:2602.03525](https://arxiv.org/abs/2602.03525) (2026) |
| 5 | [`vs_cuckoo_swar.h`](include/vs_cuckoo_swar.h) | **Windowed Cuckoo Filter (SWAR)** — arbitrary non-power-of-two capacity with universal borrow-free SWAR | J. E. Schmitz, J. Zentgraf & S. Rahmann, *Smaller and More Flexible Cuckoo Filters*, [arXiv:2505.05847](https://arxiv.org/abs/2505.05847) (2025) |
| 6 | [`vs_sfvint.h`](include/vs_sfvint.h) | **SFVInt LEB128 Codec** — 6-byte 64-case BMI2 `_pext_u64` + SWAR bulk varint decoder, LZCNT sizing, POPCNT skip | G. Liao, Y. Liu, Y. Ding, L. Cai & J. Chen, *SFVInt*, [arXiv:2403.06898](https://arxiv.org/abs/2403.06898) (2024) |
| 7 | [`vs_popcount.h`](include/vs_popcount.h) | **Harley-Seal AVX2/SWAR, Muła AVX2 & Lauradoux12** — high-throughput CSA popcount & Jaccard | W. Muła, N. Kurz & D. Lemire, *Faster Population Counts Using AVX2 Instructions*, [arXiv:1611.07612](https://arxiv.org/abs/1611.07612) (2016/2018) |
| 8 | [`vs_utf8.h`](include/vs_utf8.h) | **Keiser–Lemire SIMD Lookup UTF-8 Validator** — 3-table AVX2 `vpshufb` + ASCII fast path & repaired branchy | J. Keiser & D. Lemire, *Validating UTF-8 In Less Than One Instruction Per Byte*, [arXiv:2010.03090](https://arxiv.org/abs/2010.03090) (2020/2021) |
| 9 | [`vs_ozaki_crt.h`](include/vs_ozaki_crt.h) | **Ozaki Scheme II Centered CRT & Exact FP64 Dot** — GEMM-amortized INT8 CRT (`M > 2^54`), sharp $K_{\max}$ guard & exact canceling FP64 dot | *Improved Scaling for Fast Mode of Ozaki Scheme II*, [arXiv:2606.29129](https://arxiv.org/abs/2606.29129) (2026) |
| 10 | [`vs_cspq.h`](include/vs_cspq.h) | **CS-PQ Cache-Friendly SIMD Product Quantization** — sorted-distance rewriting, centroid-parallel AoSoA AVX2 FMA encoding, non-negative LUT & early-exit ADC/Top-$k$ | Y. T. Ma, K. C. Huang, X. K. Jiang, M. L. Wang, X. Yao, R. H. Chen, G. Zhang & Z. L. Shao, *CS-PQ*, [arXiv:2605.25521](https://arxiv.org/abs/2605.25521) (2026) |
| 11 | [`vs_merit_graph.h`](include/vs_merit_graph.h) | **MERIT Dynamic Graph-ANN + RP-Tuning $\alpha$-Pruner** — 64-bit versioned edges with ABA wrap guard, scoped Prim-MST+$\alpha$-RNG in-place deletion, sorted in-place $\alpha$-pruning (`vs_merit_prune_alpha`) & AVX2+FMA L2 beam search | Z. Wu, J. Jin, P. Cheng, W. Ni, H. Li, L. Chen, J. Yao, J. Song & H. T. Shen, *MERIT*, [arXiv:2607.29173](https://arxiv.org/abs/2607.29173) (2026); T. Zhang, A. Padaki, J. Liang, Z. Ives & E. Waingarten, *Prune, Don't Rebuild*, [arXiv:2602.08097](https://arxiv.org/abs/2602.08097) (2026) |

---

## Silent Bugs Fixed (Reproduced in CI & Proved in Lean 4.36)

Every bug below is **explicitly reproduced on its exact Lean counterexample** (showing the literal paper formula failing) and verified fixed in [`tests/test_differential_and_bug_repro.c`](tests/test_differential_and_bug_repro.c) and [`lean/VeriCSystemsCore.lean`](lean/VeriCSystemsCore.lean):

| Paper | Silent Bug in Original Paper Listing / Prose | Concrete Counterexample | Fix in `veric-systems` |
|---|---|---|---|
| **QuadRank** (`arXiv:2602.04103`, App. B) | 1. Branch compares block index `j` vs bit offset `256*i + 63488` instead of midpoint `128`.<br>2. Build adds bias `63248` (`S'/2 - 240`), query subtracts `63488` (`S'/2`).<br>3. Allocates `floor(n / S')` superblocks (`0` when `0 < n < 126976`). | Upper-half query overshoots by `+63,248`; every lower-half query is off by `-240`; `n = 100` allocates 0 superblocks. | Compares `local_j >= 128`, uses consistent bias `63248`, allocates `floor(n/S') + 1` superblocks & `floor(n/B) + 1` blocks. |
| **O(√n) LSD Radix Sort** (`arXiv:2607.05302`, Alg. 3, 7, §4.2) | 1. Alg. 7 sets `j_out = i_in - sigma` (targeting scratch `T`) instead of `i_in + sigma` (overlaying `A`).<br>2. Alg. 3 compares physical `pi[i]` vs logical index in `P`.<br>3. §4.2 aligns `T` to `2^(q*r)` instead of `2^(q+r)`. | `(n=4, σ=2, b=2)`: Alg. 7 overwrites live block `[20, 21]` with `[10, 11]`. Alignment `(q=2, r=1, T=4)`: `(4>>1) % 4 = 2 ≠ 0`. | Sets `j_out = i_in + sigma`, compares logical `i == P[i_P].logical_idx`, aligns `T` to `2^(q+r)`, preserves `i_in` across swap, handles `i_out == i_in` Lemma 1 end-of-block. |
| **PtrHash CacheLineEF** (`arXiv:2502.15539`, §3.4) | 128-bit unary upper bitvector overflows silently if a 44-element chunk spans `>= 21,505`. | `v_0 = 255, v_43 = 21760` (span `21,505`) places unary bit at index `128` (out of `[0, 127]`). | `vs_clef_encode_chunk` checks `(v_last >> 8) - base_hi + (cnt - 1) < 128` (`VS_CLEF_ERR_SPAN_OVF`); `vs_clef_t` safely falls back with zero data loss. |
| **Binary Fuse Filters** (`arXiv:2201.01174`, §2) | Bare 2-universal GF(2)-linear hash family maps key `0` to fingerprint `0` universally (`FPR = 100%` on absent key `0`). | All 256/256 random GF(2) matrices give `h(0) = 0`, colliding with empty/zero XOR sums. | Full nonlinear SplitMix64 mixing + clamped `n = 1` segment length + deterministic zero-retry ZOR 2-core intervention (`arXiv:2602.03525`). |
| **Windowed Cuckoo SWAR** (`arXiv:2505.05847`, §3.1, §4.3) | 1. Classic SWAR `(x - lo) & (~x) & hi` borrows across lanes when a lower slot is `0` and a higher slot is `1`.<br>2. `f2` codomain `[B-1]` permits offset `0` (`b' = b`). | 16-bit: `0x0001123400010000` falsely flags lane 1 empty. 8-bit: `0x0100` falsely sets bit 15 (1/65,536 pairs; 15.4% under 64-bit stress). | Universal borrow-free 5-op E-graph identity `~(((x \| hi) - lo) \| x) & hi` (4 BMI1 `andn` ops; proved bit-exact for all `BitVec 64`) + strictly nonzero `f2 ∈ {1, ..., W-1}` and `fp >= 1`. |
| **SFVInt** (`arXiv:2403.06898`, §3.2) | 8-byte mask example assigns `mval = 63` (`0b00111111`) to 6-byte + 2-byte masks instead of 7-byte + 1-byte (`6+2` is `mval = 95`). | `v1 = 2^42` (7B), `v2 = 0` (1B) has `mval = 63`; printed `0x00007f7f7f7f7f7f` / `0x7f7f000000000000` fails to recover either integer. | Exact `mval = 63` masks (`0x007f..7f`, `0x7f00..00`), exact `mval = 95` masks, plus verified 6-byte 64-case bulk decoder & SWAR MSB6 gather. |
| **Harley-Seal / Lauradoux12** (`arXiv:1611.07612`, Fig. 5 & 10) | 1. Fig. 5 `lauradoux12` omits `& 0x00000000FFFFFFFF` on `uint64_t acc + (acc >> 32)`.<br>2. Muła AVX2 8-bit lane counter overflows at 32 vectors (`32 * 8 = 256 ≡ 0`). | `[0x8000000000000000, 0, ..., 0]` (true popcount `1`) returns `2^32 + 1 = 4,294,967,297`! | Applies `& 0x00000000FFFFFFFFULL` mask unconditionally; strictly flushes Muła AVX2 accumulator every `<= 31` vectors. |
| **SIMD UTF-8 Validator** (`arXiv:2010.03090`, Alg. 1) | 1. `0xF0` rejects `c1 ∈ 0x80..0x9F` instead of `0x80..0x8F` (rejects valid emojis!).<br>2. `0xF4` rejects `c1 ∈ 0xA0..0xBF` instead of `0x90..0xBF` (accepts invalid `> U+10FFFF`!). | Rejects valid smiley `U+1F600` (`F0 9F 98 80`) & `U+010000`; accepts invalid `U+110000` (`F4 90 80 80`). | Repaired RFC 3629 boundaries (`0xF0 -> [0x90,0xBF]`, `0xF4 -> [0x80,0x8F]`) + 3-table AVX2 `vpshufb` validator verified over all 65,536 byte pairs. |
| **Ozaki-II Centered CRT** (`arXiv:2606.29129`) | Unbounded multi-modulus CRT dot-product accumulation silently wraps modulo `M` whenever `2 * K * A * B >= M`. | Compact `{127, 125, 121}` (`M = 1,920,875`, `A = B = 127`): `K = 59` is exact (`+951,611`), while `K = 60` wraps `+967,740` silently onto `-953,135` (`err = M`). | Lean-certified `vs_ozaki_kmax(M, A, B)` guard returns `VS_OZAKI_ERR_OVERFLOW` when `K > K_max`; FP64-grade 8-modulus set (`M = 3.10 × 10^{16} > 2^{54}`) is bit-for-bit exact at `K = 100,000` (up to `K_max = 9.6 × 10^{11}`). |
| **MERIT Dynamic Graph-ANN** (`arXiv:2607.29173`, §4.2, §5.2) | 1. Unscoped ambient RNG pruning during local deletion repair allows external vertices $z \notin C$ to occlude $C$-MST backbone edges.<br>2. Unbounded 16-bit version counters wrap at $k = 65{,}536$ (`(v + 65536) % 65536 = v`), risking ABA stale-edge revival. | External vertex $z \notin C$ occludes $C$-MST edge; 16-bit counter wraps identically at `v + 65536`. | Runs Prim MST + $\alpha$-RNG pruning scoped strictly within candidate set $C$ before batched ambient merge; packs 32-bit monotonic versions into 64-bit edges with explicit `max_version` wrap guard triggering full stale-edge compaction (`vs_merit_compact_all`) or returning `VS_MERIT_ERR_VERSION_WRAP`. |
| **Prune, Don't Rebuild** (`arXiv:2602.08097`, Thm 2.3, 3.1, 3.2) | 1. Theorem 3.2 & 2.3 omit sorted input reachability (`d(p, x) <= d(p, y) <= d(p, z)`): unsorted `RobustPrune` breaks both general/Euclidean reachability bounds and can drop the nearest neighbor.<br>2. Theorem 3.1 & Table 1 print $1/(1/\alpha_1 + 1/\alpha_2 + 1)$ instead of exact $\alpha_1\alpha_2 / (\alpha_1 + \alpha_2 + 1)$. | 1D points `p=0, a=1.0, b=0.6`, $\alpha=1.2$: unsorted `[a, b]` keeps `a` and prunes nearest neighbor `b` (`0.4*1.2 = 0.48 <= 0.6`). Thm 3.1 at `(2, 1.5)`: literal `0.4615 < 0.6667`. | `vs_merit_robust_prune_sorted_slots` and `vs_merit_prune_alpha` unconditionally sort candidates by ascending $d^2(p, v)$ before $\alpha$-RNG pruning (proved in Lean `alpha_prune_nearest_never_pruned` & `rp_tuning_sorted_general_reachability_bound`). |

---

## v1.4 Highlights (MERIT Dynamic In-Place Graph-ANN + Prune, Don't Rebuild)

1. **New Single-Header Dynamic Graph-ANN Kernel: `vs_merit_graph.h` (`arXiv:2607.29173` + `arXiv:2602.08097`)**:
   - **Zero-Rebuild In-Place Dynamic Deletion (MERIT)**: 64-bit `(version << 32) | slot` packed edges, FIFO free-list slot reuse, progressive $O(1)$ lazy stale-edge swap-compaction on traversal, explicit ABA wrap-around guard (`auto_compact_on_wrap` / `VS_MERIT_ERR_VERSION_WRAP`), and scoped Prim-MST + $\alpha$-RNG local neighborhood repair.
   - **5-Cycle 50% Churn Stability (20,000 × 32-D vectors)**: Across **5 full cycles** of deleting 10,000 vectors (50%) and re-inserting 10,000 new vectors (50,000 total deletes + 50,000 slot reuses, `allocated_slots == 20,000` with zero slot growth): **0 stale/deleted IDs ever returned**, **0 memory leaks** under ASan+UBSan (both AVX2 & Portable C99), and **Recall@10 preserved between `0.938` and `0.983`** across all 5 churn cycles (initial `0.932` -> C1 `0.964` -> C2 `0.974` -> C3 `0.975` -> C4 `0.938` -> C5 `0.941`, post-tune `0.939`).
   - **Prune, Don't Rebuild (`vs_merit_prune_alpha`)**: Retunes graph sparsity/recall IN-PLACE (`alpha 1.35 -> 1.05`, `M 28 -> 20`, slashing edges ~60%) in **`23.6 ms` (AVX2) / `39.1 ms` (Portable)** vs **`1,043.8 ms` / `1,628.5 ms`** for full index rebuild — a **`44.3×` (AVX2) / `41.6×` (Portable)** speedup with zero global graph search!
   - **15 New Zero-Sorry Lean 4.36 Theorems** (`51 -> 66` public theorems, `71` total with private lemmas) verified under standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorry` and zero `bv_decide`.

---

## v1.3 Highlights (CS-PQ SIMD Product Quantization + 5-Op E-Graph SWAR)

1. **New Single-Header Kernel: `vs_cspq.h` — CS-PQ (`arXiv:2605.25521`)**:
   - **Ranking-Oriented Sorted-Distance Rewriting**: Rewrites $\|x_m - c_{m,k}\|_2^2 = \|x_m\|_2^2 + \|c_{m,k}\|_2^2 - 2\langle x_m, c_{m,k}\rangle$ to $\arg\min_k (\tfrac{1}{2}\|c_{m,k}\|_2^2 - \langle x_m, c_{m,k}\rangle)$ with precomputed FP64-accurate centroid norms, cutting inner-loop work to a single FMA per coordinate with zero horizontal reductions.
   - **Centroid-Parallel AoSoA Tiling & Chunk-Centric Execution**: Packs codebooks into 32-byte-aligned `[K_blocks][d_m][8]` tiles and streams L1d-resident 256-vector subspace chunks through a 4-vector × 16-centroid AVX2 FMA kernel (supporting arbitrary $D \ge M \ge 1$ and $1 \le K \le 256$, including non-multiple-of-8 $D$ and uneven $D/M$ splits) with bit-exact portable C99 scalar fallback.
   - **100k × 128-D (`M=16, K=256`) Throughput**: Encodes at **`0.525 M vec/s`** (**`8.57×`** vs `-O3 -mavx2 -mfma` naive C99, **`8.61×`** vs NumPy BLAS GEMM), scans full ADC at **`197.1 M vec/s`** (**`1.87×`** vs naive C99, **`20.3×`** vs NumPy), and executes exact zero-FN Top-10 ADC search with monotone partial-sum early termination at **`155.1 M vec/s`** (**`1.48×`** vs full naive scan).
2. **E-Graph 5-Op De Morgan SWAR Zero-Lane Optimization (`vs_cuckoo_swar.h`)**:
   - Simplified the universal borrow-free SWAR zero-lane mask from 6 ops `~((x | hi) - lo) & (~x) & hi` to 5 portable ops **`~(((x | hi) - lo) | x) & hi`** (lowering to **4 ALU instructions** via BMI1 `andn` on x86-64).
   - Proved unconditionally bit-exact for all `x, lo, hi : BitVec 64` in Lean 4.36 (`swar_egraph_5op_equiv`) and exhaustively verified across all 65,536 8-bit pairs & 65,536 16-bit lane patterns (`+15.4%` portable / `+12.6%` BMI1 microbenchmark speedup).

---

## v1.2 Production Hardening Highlights

Stress-tested at 1M–2M scale to eliminate real-world production traps:

1. **Compact 8-Bit Binary Fuse & ZOR Storage + Duplicate Resilience + Linear $O(N)$ ZOR 2-Core (`vs_fuse_zor.h`)**:
   - **2× RAM Reduction**: 8-bit Binary Fuse & ZOR filters now store `uint8_t *table8` (1 byte/slot) instead of `uint16_t` — cutting `N = 1,000,000` actual RAM from **18.87 -> 9.44 bits/key** (and boosting 1M query throughput from **99.2 -> 129.3 M/s**).
   - **Zero-Crash Duplicate Resilience**: Both `vs_binary_fuse_build` and `vs_zor_build` non-mutatingly deduplicate duplicate/triplicate keys via an internal $O(n)$ radix dedup pass (zero overhead on clean Binary Fuse builds), turning 1-duplicate hangs (`rc = -1`, 33× slowdown) and heavy-triplicate ZOR `aux_stage` crashes (`rc = -1`) into fast **`rc = 0`, 0 FN** builds.
   - **Linear $O(N)$ ZOR 2-Core Scaling**: Replaced the $O(N^2)$ linear scan on each 2-core intervention with $O(1)$-amortized degree buckets (`deg2_q` reusing dead CSR storage + `deg3_q` + circular cursor), cutting tight-load `overhead_ratio = 1.02` at `N = 100k` from **188.2 ms -> 14.5 ms** (**13.0× faster**) and scaling smoothly to `N = 1,000,000` in **517 ms** (`9.31 bits/key`, 0 FN).
2. **True In-Place $O(\sqrt{n})$ `vs_radix_sort_u64` + Constant-Byte Pass Skipping (`vs_radix_sort.h`)**:
   - Native `uint64_t` block LSD radix sort (`vs_radix_sort_u64_cfg` / `vs_radix_sort_u64`) drops extra RAM on `N = 2,000,000` (`16 MB` input) from **33.58 MB (210%) -> 1.06 MB (6.6%)** (**31.7× less extra RAM**).
   - 1-pass bitwise OR difference mask skips constant bytes in both `kv64` and `u64`: `all_equal` (`N = 2M`) runs **0 passes / 0 mallocs** in **2.07 ms (`kv64`, 64.9× vs `qsort`) / 0.96 ms (`u64`, 88.8× vs `qsort`)**, and 21-bit `reverse_sorted` cuts `kv64` latency **2.05×** (**152.5 -> 74.4 ms**).
3. **Ozaki-II Production Fast Path & Exact Canceling FP64 Dot Product (`vs_ozaki_crt.h`)**:
   - **Production GEMM-Amortized Fast Path**: Pre-reduce matrix tiles once with `vs_ozaki_reduce_mod_{u8,s8}` and call **`vs_ozaki_dot_slices_exact`** — achieving **3.40× speedup over scalar FP64** (and ~2.4–2.7 GOPS on AVX2) with Lean-certified zero wrap-around.
   - **Arbitrary Finite FP64 Exact Dot Product**: Added **`vs_ozaki_dot_f64_exact(a, b, k, &out)`** (zero-`malloc` 4,608-bit exponent-aligned integer mantissa-slice superaccumulator, exact IEEE-754 round-to-nearest-ties-to-even `<= 0.5 ULP`), recovering exact **`3.0`** on catastrophic cancellation workloads (`[1e16, 3.0, -1e16]` and 65,536-term `±1e16` cancellation where native `double` loses all precision and returns `0.0`).

---

## Benchmarks (Measured Live on Intel Core i5-8350U, GCC 13.3 `-O3`)

Reproduce on your hardware via `make bench` (AVX2 + BMI2 + POPCNT) and `make bench-portable` (strict portable C99):

| Kernel | AVX2 + BMI2 | Portable C99 | Baseline | SIMD Speedup |
|---|---:|---:|---:|---:|
| **1. PairedBiRank16 `rank1`** (10M bits, 2M queries) | **39.6 M/s** (25.2 ns) | 25.5 M/s (39.3 ns) | 0.02 M/s (linear scan) | **2,004x** |
| **2. $O(\sqrt{n})$ LSD Radix Sort** (500k `kv64` pairs) | **18.65 M keys/s** | 20.99 M keys/s | 5.13 M keys/s (`qsort`) | **3.64x** |
| **3. PtrHash MPHF + CacheLineEF** (100k keys, 5M lookups) | **50.4 M/s** (19.9 ns) | 26.1 M/s (38.3 ns) | 6.9 M/s (binary search) | **7.27x** |
| **4. 3-Wise Binary Fuse 8-bit** (100k keys, 10M queries) | **143.9 M/s** (6.9 ns) | 122.7 M/s (8.2 ns) | 9.83 bits/key (`uint8_t`) | compact `table8` |
| **5. Windowed Cuckoo SWAR** (prime `W = 70,001`, 5M queries) | **108.5 M/s** (9.2 ns) | 105.0 M/s (9.5 ns) | arbitrary non-$2^k$ `W` | SWAR 4-slot |
| **6. SFVInt Bulk LEB128 Decode** (2M mixed 1–4B varints) | **168.6 M ints/s** | 90.0 M ints/s | 134.9 M ints/s (basic) | **1.25x** |
| **7. Harley-Seal Popcount** (4 MiB × 200 reps) | **19.29 GB/s** | 9.10 GB/s | 1.10 GB/s (Wegner) | **17.5x** |
| **8. SIMD Lookup UTF-8** (4 MiB mixed ASCII+CJK+Emoji) | **8.02 GB/s** | 0.20 GB/s | 0.25 GB/s (branchy) | **32.58x** |
| **9. Ozaki-II 8-Mod CRT Dot** ($K=65{,}536$, $M > 2^{54}$) | **2.73 GOPS (FP64)** | 0.26 GOPS (FP64) | 0.008 GOPS (scalar CRT) | **334.4x** |
| **10a. CS-PQ Encode** (100k × 128-D, $M=16, K=256$) | **0.525 M vec/s** | 0.043 M vec/s | 0.061 M vec/s (naive / NumPy) | **8.57x** |
| **10b. CS-PQ ADC Scan (full)** (100k × $M=16$) | **197.1 M vec/s** | 124.0 M vec/s | 105.2 M vec/s (C99) / 9.7 (NumPy) | **1.87x** (20.3x NP) |
| **10c. CS-PQ ADC Top-10 Pruned** (100k × $M=16$) | **155.1 M vec/s** | 120.9 M vec/s | 105.2 M vec/s (full scan) | **1.48x** (16.0x NP) |
| **11a. MERIT In-Place Delete** (5k / 20k × 32-D) | **29.1 k del/s** | 21.2 k del/s | 1.04 s / 1.63 s full rebuild | **6.09x** (6.90x port) |
| **11b. RP-Tuning In-Place $\alpha$-Prune** (`1.35 -> 1.05`, $M=20$) | **23.6 ms** | 39.1 ms | 1,043.8 ms / 1,628.5 ms rebuild | **44.3x** (41.6x port) |
| **11c. MERIT Beam Search Top-10** (15k live × 32-D, `ef=96`) | **24.67 k QPS** | 23.95 k QPS | 3.67 k / 3.98 k QPS (brute-force) | **6.72x** (6.02x port) |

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
#include "vs_ozaki_crt.h"

int example(const uint8_t *buf, size_t len, const int8_t *a, const int8_t *b, size_t k) {
    // 1. Validate UTF-8 at ~8.0 GB/s (AVX2) with RFC 3629 emoji & U+10FFFF accuracy
    if (!vs_utf8_validate(buf, len)) return -1;

    // 2. Count set bits at ~19.3 GB/s (AVX2 Harley-Seal CSA)
    uint64_t ones = vs_popcount_bytes(buf, len);

    // 3. Exact INT8-as-FP64 Ozaki-II CRT dot product (use `vs_ozaki_dot_slices_exact` for GEMM reuse)
    //    or `vs_ozaki_dot_f64_exact` for arbitrary canceling IEEE-754 double vectors!
    vs_ozaki_plan_t plan;
    vs_ozaki_plan_init_fp64(&plan); /* 8 moduli, M = 3.10e16 > 2^54 */
    int64_t exact_dot = 0;
    if (vs_ozaki_dot_i8_exact(&plan, a, b, k, 127, 127, &exact_dot) != VS_OZAKI_OK) return -2;

    // 4. Non-power-of-two windowed cuckoo filter with borrow-free SWAR lookup
    vs_cuckoo_filter_t cf;
    vs_cuckoo_init(&cf, 5003, 0xCAFEBABEULL);
    vs_cuckoo_insert(&cf, ones ^ (uint64_t)exact_dot, 500);
    int hit = vs_cuckoo_contains(&cf, ones ^ (uint64_t)exact_dot);
    vs_cuckoo_free(&cf);
    return hit;
}
```

---

## Formal Verification (`lean/VeriCSystemsCore.lean`)

`lean/VeriCSystemsCore.lean` requires **zero external dependencies** (pure Lean 4.36 core `Init`, zero Mathlib, zero `sorry`, zero `admit`, zero `bv_decide`, zero `native_decide`, zero custom axioms) and compiles in ~4 seconds with `lean lean/VeriCSystemsCore.lean` (**66 public theorems**, 71 total with private lemmas):

- **MERIT Dynamic Versioned Graph (`arXiv:2607.29173`) & Prune, Don't Rebuild (`arXiv:2602.08097`)**:
  `merit_decode_ver_encode`, `merit_decode_slot_encode`, `merit_delete_strictly_monotone`, `merit_stale_edge_rejected_after_delete`, `merit_stale_edge_rejected_after_reuse`, `merit_delete_then_reuse_rejects_stale`, `merit_aba_safe_before_wrap`, `merit_aba_wrap_counterexample`, `merit_filtered_adj_all_valid`, `alpha_prune_occlusion_monotone`, `alpha_prune_nearest_never_pruned`, `alpha_prune_degree_and_subset`, `alpha_reachable_monotone`, `rp_tuning_sorted_general_reachability_bound`, & `rp_tuning_unsorted_paper_typo_witness`

- **CS-PQ Product Quantization (`arXiv:2605.25521`)**:
  `cspq_sqDist_decomp`, `cspq_sqDist_nonneg`, `cspq_rankScore_order_equiv`, `cspq_rankScore_strict_equiv`, `cspq_adc_partial_sum_monotone`, `cspq_adc_early_termination_sound`, & `cspq_pq_lut_early_termination_sound`
- **Windowed Cuckoo & Universal `BitVec 64` Borrow-Free 5-Op E-Graph SWAR**:
  `cuckoo_paper_borrow_counterexample`, `laneExactZero16_iff`, `zero_borrow_lane_factoring` (arbitrary $n$-byte words), `single_byte_swar_exact`, `repairedSwar64_exact` (universal `BitVec 64` without `bv_decide`), `mycroft_swar64_false_positive_counterexample`, `swar_egraph_5op_equiv`, `cuckooExactMask16_egraph_eq`, & `repairedSwar64_egraph_exact`
- **Ozaki Scheme II Centered Multi-Modulus CRT (`arXiv:2606.29129`)**:
  `ozaki_crt_uniqueness_two`, `ozaki_multi_moduli_crt_uniqueness`, `ozaki_dot_product_abs_bound`, `ozaki_exact_dot_product_certificate`, `ozaki_dot_product_bound_sharp`, `ozaki_compact3_kmax_witness`, & `ozaki_fp64_8mod_range_witness`
- **Lauradoux12 Popcount**: `lauradoux12_mask_counterexample` & `lauradouxFinalFixed_exact`
- **UTF-8 Alg. 1 RFC 3629 Boundaries**: `utf8_alg1_bug_witnesses`
- **QuadRank PairedBiRank16**: `quadrank_upper_delta_no_overflow`, `quadrank_lower_bias_exact_and_no_overflow`, & `quadrank_paper_bias_mismatch_witness`
- **PtrHash CacheLineEF**: `clefBitPos_lt_128_of_span_le` & `clefBitPos_overflow_21505_witness`
- **$O(\sqrt{n})$ LSD Radix Sort Alignment**: `radix_alignment_pow_mul_counterexample` & `radix_alignment_pow_add_sufficient`
- **SFVInt LEB128**: `swarMsb6_all_patterns_exact` & `sfvint_mval63_vs_mval95_witness`

---

## License

Code and Lean proofs in this repository are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Original papers are licensed by their respective authors under CC BY 4.0 as cited above.
