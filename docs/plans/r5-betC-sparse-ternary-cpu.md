# Round 5 Bet C: sparse + 2-bit ternary (`Compact2Bit128`) MLP GEMV on a real CPU

**Date:** 2026-11-29
**Code:** `rust_bitai/src/bin/bench_r5_sparse_ternary_cpu.rs`. It is new, uses zero crates (std only), and does not touch `Cargo.toml`, `lib.rs` or `main.rs`.
**Host:** boat.dev `small` VM `bx_ahh646qr` (2 vCPU / 4 GB). It was **stopped** after the runs; `boat list --all` shows it `stopped`.
**Raw logs:** the `r6_*.log` runs below. The earlier `r5c_*` runs have no sparse warm-up and are superseded.

## TL;DR verdict

| Gate (sparse is end-to-end, predictor included, cold DRAM) | AVX2 1T | AVX2 2T | AVX-512 1T (bonus) | AVX-512 2T (bonus) |
|---|---|---|---|---|
| **≥10× vs f16 at p=20%** (Qwen2.5-3B / Qwen3-4B) | 7.3× / 8.4× ✗ | 9.2× / **10.7×** | 9.7× / **12.5×** | **12.5× / 15.3×** |
| **≥4× vs Q4_0 at p=20%** | 2.9× / 3.3× ✗ | 2.9× / 3.3× ✗ | 2.7× / 3.2× ✗ | 2.9× / 3.4× ✗ |
| STRONG PASS (≥10× f16 **and** ≥4× Q4_0) | p=10% on both shapes (uniform 11.0×/4.4×, 13.6×/5.3×); Zipf also p=15% on Qwen3-4B | p=10% only | p=10% (Qwen2.5 Zipf only); Zipf also p=15% on Qwen3-4B | p=10%; Zipf also p=15% on Qwen3-4B |
| PASS at p=25% (≥5× f16 and ≥2.5× Q4_0), uniform / Zipf | ✗ / ✓ | ✗ / ✓ | ✗ / ✓ on Qwen3-4B only | ✓ on Qwen3-4B only |
| **KILL** at p=20% (<2× dense T2 **or** <3× Q4_0) | **triggered on Qwen2.5-3B uniform (2.92× Q4)** | **triggered on Qwen2.5-3B** | **triggered on Qwen2.5-3B (1.99× T2, 2.70× Q4)** | **triggered on Qwen2.5-3B** |

**Bottom line:**
- **The 10× over FP16 is real, at p ≤ 20%.** It shows up with AVX2 at p ≤ 15% (8.3–19×) and with AVX-512 at p = 20% (9.7–15.8×). Every number includes the predictor and comes from genuinely cold DRAM.
- **The 4–8× over dense 4-bit is not real at p = 20%.** Sparse ternary beats a well-written Q4_0 kernel by only **2.7–3.5×** at p = 20%, and by 3.9–6.1× only at p = 10%.
- **Bet C does not get a STRONG PASS.** It only marginally avoids KILL on Qwen3-4B, and **KILL trips on the Qwen2.5-3B shape** in every ISA and thread configuration, on the "<3× Q4_0" criterion.
- **Why:** on this CPU neither ternary decode nor sparse access is bandwidth-bound, so the 2.125 vs 4.5 bpw byte ratio (2.1×) never turns into time. The effective rate of the sparse path is **5–17 GB/s** against **26–49 GB/s** of measured DRAM.

## 1. Hardware & method

**Hardware.**
- **VM:** boat.dev `small` VM. `lscpu` reports `AMD EPYC` (Zen 5 per the brief) with `avx2 fma f16c avx512f/bw/vnni`. Per core: L1d 48 KiB and L2 1 MiB. L3 is **32 MiB** shared. Usable RAM is about 3.8 GB.
- **Toolchain and pinning:** rustc 1.97.1, built with `RUSTFLAGS="-C target-cpu=native"`, release profile. Runs were pinned with `taskset -c 1` (1T) and `taskset -c 0,1` (2T).
- **Noise:** `vmstat` showed **0% steal** during a run.

**Shapes.** These are the SwiGLU MLP of one decoder layer.
- `Qwen2.5-3B`: D = 2048, H = 11008.
- `Qwen3-4B`: D = 2560, H = 9728.

**Cache honesty.**
- **Dense f32/f16/Q4_0 rings are ≥ 256 MB** (2, 2 and 7–8 distinct layers).
- **The Compact2Bit128 ring is 36 distinct layers**, the real depth of both models: 617 / 681 MB of dense weights and 834 / 919 MB with the sparse layouts and sketches. The sparse runs therefore stream a whole model's MLPs. A hot neuron is reused in L3 only if it survives 35 other layers. At p = 10% that is about 65 MB touched per ring pass, more than twice L3.
- Every timed step visits a new layer.
- **2×-work check:** each step processes 2 distinct cold layers instead of 1. The measured ratio is **1.89–2.05 for every kernel in every run**. One outlier, f32 at 1.22 in AVX-512 2T Qwen3-4B, is a 2-layer-ring f32 run and is treated as noise.
- Median of ≥ 30 timed steps (72 for the 36-layer ring), after one full ring pass of warm-up.

**Kernels.** Every kernel is checked against a scalar reference.

| Kernel | Storage | Inner loop |
|---|---|---|
| dense f32 | 32 bpw | AVX2 FMA ×4 acc / NEON `vfmaq` |
| dense f16 | 16 bpw | F16C `vcvtph2ps` + FMA (x86). NEON uses the scalar fallback, because Rust's f16 types are unstable |
| dense Q4_0 | **4.5 bpw**, llama.cpp layout (32-group, f16 scale, low/high nibbles) | AVX2 `vpsignb`+`vpmaddubsw`+`vpmaddwd` with per-block FMA (llama.cpp style). Bonus: AVX-512 VNNI `vpdpbusd`, 2 blocks per zmm |
| dense `Compact2Bit128` | **2.125 bpw**: per 128 trits, 16 B pos-plane + 16 B neg-plane + i16 scale | **Multiply-free.** AVX2 expands bits to byte masks (`set1`+`vpshufb`+`vpand`+`vpcmpeqb`), then `t = neg − pos`, `vpsignb(x, t)`, then `vpmaddubsw(1, ·)`. Per-block i32 × i16 scale goes into an **i64** accumulator, so the result is fully integer and bit-exact. NEON uses `vtstq`+`vmulq_s8`+`vpadalq`. Bonus AVX-512BW feeds the bit-planes straight in as k-masks: `maskz_mov(pos, x)` + `mask_sub(neg, 0, x)` |
| **sparse `Compact2Bit128`** | same, plus a 256-bit sketch per neuron (32 B) | Three stages, all inside the timed step (below) |

**The sparse pipeline:**
- **Predictor:** count-sketch sign projection of `x` (D adds), then `256 − popcnt(sketch_i ⊕ q)`, then a scalar `≥ τ` test with branchless emit. There is **no sort and no argpartition**. τ comes from a 257-bin histogram, taking the largest τ that gives a fraction ≥ p (conservative).
- **Row-sparse gate/up:** `gate_i` and `up_i` are adjacent, so one neuron is one contiguous 1–1.3 KB stream, software-prefetched 2 neurons ahead.
- **Column-sparse down:** down is stored column-major, so one active neuron is one contiguous 512–640 B column. `h_i·s_{i,b}` is folded into one i8 coefficient per (column, 128-block). Columns are processed in groups of 4, with i16 accumulation flushed to i32 every 64 groups (4·127·64 = 32512 < 32767). The next group is prefetched.

**Active-set distributions.**
- **"Uniform"** is the predictor's real output. With random weights it is a near-random set.
- **"Zipf s=1"** uses neurons that fire with probability `min(1, c/rank)`. The top 20% of neurons carry **57–68% of firings** at p ≤ 25%. The Jaccard overlap between consecutive tokens is 0.25–0.51.
- In the Zipf runs the predictor still runs and is paid for, but its output is replaced by the Zipf set.
- `p actual` for the uniform rows sits a little above target (0.117 at 0.10, 0.287 at 0.25) because τ is discrete. That is extra work, so the uniform speedups are slightly *understated*. The Zipf rows hit p exactly.

## 2. Bit-exactness and correctness

`cargo test --release --bin bench_r5_sparse_ternary_cpu`:
- **x86_64 (VM, AVX2 + AVX-512): 10 passed, 0 failed.**
- **ARM64 Mac (NEON): 9 passed, 0 failed.** The AVX-512 test is `cfg`-gated to x86.
- The x86 bin and tests also cross-compile cleanly on the Mac (`cargo check --target x86_64-apple-darwin`).

| Test | What | Result |
|---|---|---|
| `t2_dot_bit_exact` | lengths 128…11008, scales including `i16::MAX/MIN/−1/0`, all-±1 rows at x=±127; SIMD i64 == scalar i64 | **max_abs_err = 0** |
| `col_sparse_bit_exact` | D ∈ {128, 256, 2560}; active sizes 0, 1, 3, 4, 5, 259, 1029, all; ±127 coefficients; 1500× all-+1 column to stress i16 flushes | **exact** |
| `sparse_equals_dense_at_p100_and_subset` | full sparse pipeline (SIMD and scalar) vs a **materialized dense integer reference**, at p = 100% and at a random 20% subset | **y bit-identical** |
| `q4_f32_f16_match_scalar` | float-scaled paths | rel_L2 < 1e-5 |
| `avx512_paths_match_scalar` (VM) | AVX-512 T2 dot and col-sparse exact; Q4 VNNI rel_L2 < 1e-5 | PASS |
| `predictor_exact_and_threshold` | XNOR-popcount == bitwise count; emitted set == `{i : score ≥ τ}`, ascending; fraction ∈ [p, p+0.12) | PASS |
| `predictor_planted_recall` | gate rows planted with known correlation to x | **recall@20% = 0.873** (random = 0.20) |
| `memory_accounting` | bytes/weight is exactly 32 / 16 / **4.5 / 2.125** bpw; sparse byte formula; ring sizing | PASS |
| `zipf_lists_valid` / `simd_path_active` | sorted, distinct, mean ≈ K, top-20% share > 50%; asserts the SIMD path really ran | PASS |

In-benchmark parity checks every format on layer 0 before timing. All showed `[PASS]`:
- dense T2: `max_abs = 0`;
- sparse T2 at p = 20%: `acc32 exact = true`, `y max_abs = 0`;
- f32 / f16 / Q4_0: rel_L2 between 2e-7 and 2e-6.

## 3. Headline numbers (µs per MLP layer, B = 1, median)

| Shape | Config | f16 | Q4_0 | T2 dense | **sparse p=0.20 uniform / Zipf** | sparse vs f16 | vs Q4_0 | vs T2 dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B | AVX2 1T | 5132 | 2047 | 1893 | **702 / 678** | 7.3× / 7.6× | 2.9× / 3.0× | 2.7× / 2.8× |
| Qwen2.5-3B | AVX2 2T | 3385 | 1052 | 932 | **368 / 354** | 9.2× / 9.6× | 2.9× / 3.0× | 2.5× / 2.6× |
| Qwen2.5-3B | AVX-512 1T | 4943 | 1383 | 1022 | **512 / 501** | 9.7× / 9.9× | 2.7× / 2.8× | 2.0× / 2.0× |
| Qwen2.5-3B | AVX-512 2T | 3438 | 803 | 520 | **275 / 272** | 12.5× / 12.7× | 2.9× / 3.0× | 1.9× / 1.9× |
| Qwen3-4B | AVX2 1T | 5768 | 2236 | 1996 | **684 / 659** | 8.4× / 8.8× | 3.3× / 3.4× | 2.9× / 3.0× |
| Qwen3-4B | AVX2 2T | 3763 | 1148 | 1006 | **353 / 337** | 10.7× / 11.2× | 3.3× / 3.4× | 2.9× / 3.0× |
| Qwen3-4B | AVX-512 1T | 5833 | 1490 | 1077 | **468 / 453** | 12.5× / 12.9× | 3.2× / 3.3× | 2.3× / 2.4× |
| Qwen3-4B | AVX-512 2T | 3947 | 863 | 552 | **257 / 250** | 15.3× / 15.8× | 3.4× / 3.5× | 2.1× / 2.2× |

Effective bandwidth, from the full tables in the appendix:

| Kernel | 1T | 2T |
|---|---:|---:|
| f32 / f16 | 26–35 GB/s | 38–48 GB/s |
| Q4_0, AVX2 | 18.6 GB/s | 36 GB/s |
| Q4_0, VNNI | 27.5 GB/s | 47–49 GB/s |
| T2 dense, AVX2 | **9.5 GB/s** | 19.5 GB/s |
| T2 dense, AVX-512 | 17.6–18.4 GB/s | **34.6–36 GB/s** |
| sparse T2, p = 0.20 | **5.8–9.5 GB/s** | 11–17 GB/s |

## 4. Why sparse + ternary stops at about 3× over Q4_0

1. **On AVX2 the ternary decode is compute-bound, not bandwidth-bound.**
   - Dense T2 moves 9.5 GB/s on one core, while the same core streams f16 at 26 GB/s.
   - The cause is decode cost. The bit-plane → mask → `vpsignb` → `vpmaddubsw` chain costs about 13 µops per 32 trits, compared with about 16 per 32 weights for Q4_0, which reads 2.1× more bytes.
   - Result: dense T2 is only **1.08–1.14× faster than Q4_0** under AVX2, nowhere near the 2.1× byte ratio.
   - Batching confirms it. At B = 4/16, Q4_0 and T2 per-token time stay **flat** (2047 → 2047 µs, 1893 → 1826 µs). f16 improves 2× per token (5132 → 2570 µs) because it was bandwidth-bound at B = 1. *Caveat: the batch kernels are naive and re-decode weights per token. A decode-once batched kernel would change the B > 1 rows.*
2. **AVX-512 removes most of the decode cost.**
   - With AVX-512 the bit-planes become k-masks, roughly 2 µops per 64 trits for the select.
   - Dense T2 goes to 17.6–18.4 GB/s on 1T and **35–36 GB/s on 2T, which is DRAM-bound**.
   - But the fair Q4_0 baseline also speeds up: VNNI takes it to 27.5 / 48 GB/s.
   - **Dense T2 vs Q4_0 under AVX-512 is 1.35–1.56×.**
3. **The sparse path pays a fixed per-neuron tax that density cannot remove.**
   - At p = 1.0 the sparse pipeline is 1.23× (AVX2) to 1.41× (AVX-512) *slower* than dense T2. The extra cost is column-major down with i16 read-modify-write, coefficient quantization, and short 512 B streams.
   - At p = 0.2 it costs 30–35% of its own p = 1.0 time, where the ideal is 20.8%. The random-access overhead is about 1.5× per active neuron.
   - Sparse runs at 5–17 GB/s, so it is latency- and compute-limited, not DRAM-limited.
   - **This is why the "<2× dense T2" KILL trips under AVX-512 on Qwen2.5-3B:** a faster dense baseline shrinks the sparse lead to 1.9–2.0×.
4. **Huge pages are not the fix.**
   - `--hugepages` (`madvise(MADV_HUGEPAGE)`; about 555–640 MB of `AnonHugePages` confirmed) changes sparse time by at most about 5%: AVX-512 1T p=0.20 goes 512 → 507 µs on Qwen2.5 and 468 → 485 µs on Qwen3.
   - So TLB walks are not the bottleneck.
5. **Predictor overhead is negligible:** **1.5–4.6%** of the sparse layer (about 12–14 µs on 1T, 9–14 µs on 2T) for a 352 KB sketch scan. Sketch bytes are 1.6–2% of a dense T2 layer.
6. **Zipf vs uniform:** Zipf is **3–15% faster**, and the gap is largest at p = 10%. Hot neurons do get some L3 reuse across the 36-layer ring, but less than the 60–68% firing concentration would suggest. Zipf is what lets Qwen3-4B clear PASS at p = 25% (2.76–2.91× Q4_0) where uniform mostly misses (2.39–2.58×).

## 5. What this means for the 10–20× thesis

- **Against FP16 the thesis holds:** p ≤ 20% sparse ternary gives **10–16× on one 2-vCPU box** once the kernel has AVX-512 (or 2 threads), even end-to-end with the predictor.
- **Against the baseline people actually run (llama.cpp-class Q4_0) the thesis fails:** **≈3× at p = 20%, ≈4–6× only at p = 10%.**
  - The multiplication `compression × sparsity` assumes both factors are bandwidth-limited.
  - On real CPUs the ternary decode, the sparse per-neuron overhead and Q4_0's own speed all erode it.
  - The ideal would be 2.1× (bytes) × 5× (p = 20%) = 10.6× vs Q4_0. **Measured: 2.7–3.5×.**
- **Levers left, ranked by evidence from this run:**
  1. **Fuse gate/up/down per neuron.** The per-neuron tax (point 3) is the largest gap: at p = 1.0 sparse is 1.2–1.4× slower than dense.
  2. **A real decode-once batch kernel for B > 1.**
  3. **LUT-based ternary (T-MAC/TL2 style) for AVX2-only parts.**
  4. **Lower p via better predictors.** p = 10% already gives a STRONG PASS on both shapes with AVX2 (uniform: 11.0×/4.4× and 13.6×/5.3×). That makes predictor *quality* on real Qwen gates the deciding question: it is not measured here (impact TBD).

## 6. Caveats (read before citing)

- **Weights are random**, generated directly in each format. The timings do not depend on the values: every kernel's work is fixed by its shape, and the trit density is 75% nonzero.
- **No model quality is measured.** Qwen2.5 and Qwen3 are not ternary models. This is a *shape* benchmark.
- **Predictor accuracy is only validated on a planted synthetic** (recall 0.873 at 20%). On random weights its output is effectively a random set. Accuracy on real Qwen MLP gates is **impact TBD**.
- **Sparse down quantizes the folded coefficient `h_i·s_{i,b}` to i8 per (column, 128-block).** Bit-exactness is proven against a dense reference *with the same quantization*. The quality impact versus a float down-projection was not evaluated.
- **The Q4_0 baseline uses one per-token activation scale** instead of llama.cpp's per-32 Q8_0 scales. That is slightly less work, so it slightly *favours* Q4_0, which makes the ternary speedups conservative.
- **f16 on NEON is a scalar fallback.** The f16 numbers are x86 F16C only.
- The **AVX-512 results are a bonus beyond the brief's AVX2 mandate**. Q4_0 got the matching VNNI upgrade, so the comparison stays fair.
- **This is a 2-vCPU shared-tenant VM.** Steal was 0%, but L3 and DRAM are shared with other tenants. Run-to-run variation on medians is about ±5% (compare the superseded `r5c_*` runs).

## Appendix A: full tables (AVX2, primary)

### AVX2, 1 thread

#### Qwen2.5-3B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x258MB | 8143.0 | 8143.0 | 33.2 | 0.63x | 0.25x | 0.23x |
| dense f16 | 1 | 2x129MB | 5131.9 | 5131.9 | 26.4 | 1.00x | 0.40x | 0.37x |
| dense f16 | 4 | 2x129MB | 13355.3 | 3338.8 | 10.1 | 1.54x | 0.61x | 0.57x |
| dense f16 | 16 | 2x129MB | 41112.4 | 2569.5 | 3.3 | 2.00x | 0.80x | 0.74x |
| dense Q4_0 | 1 | 8x36MB | 2046.6 | 2046.6 | 18.6 | 2.51x | 1.00x | 0.93x |
| dense Q4_0 | 4 | 8x36MB | 8370.1 | 2092.5 | 4.5 | 2.45x | 0.98x | 0.90x |
| dense Q4_0 | 16 | 8x36MB | 32756.8 | 2047.3 | 1.2 | 2.51x | 1.00x | 0.92x |
| dense Compact2Bit128 | 1 | 36x17MB | 1893.3 | 1893.3 | 9.5 | 2.71x | 1.08x | 1.00x |
| dense Compact2Bit128 | 4 | 36x17MB | 7456.5 | 1864.1 | 2.4 | 2.75x | 1.10x | 1.02x |
| dense Compact2Bit128 | 16 | 36x17MB | 29217.4 | 1826.1 | 0.6 | 2.81x | 1.12x | 1.04x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 464.9 (388) | 13.3 (2.9%) | 5.3 | 11.04x | 4.40x | 4.07x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 401.4 (343) | 13.3 (3.3%) | 5.4 | 12.79x | 5.10x | 4.72x |
| predictor (≈uniform) | 0.15 | 0.174 | 616.4 (538) | 12.9 (2.1%) | 5.6 | 8.32x | 3.32x | 3.07x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.151 | 555.9 (490) | 12.9 (2.3%) | 5.5 | 9.23x | 3.68x | 3.41x |
| predictor (≈uniform) | 0.20 | 0.208 | 701.9 (619) | 12.9 (1.8%) | 5.8 | 7.31x | 2.92x | 2.70x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 678.1 (595) | 12.9 (1.9%) | 5.8 | 7.57x | 3.02x | 2.79x |
| predictor (≈uniform) | 0.25 | 0.287 | 880.4 (774) | 12.9 (1.5%) | 6.2 | 5.83x | 2.32x | 2.15x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 795.6 (693) | 12.9 (1.6%) | 6.1 | 6.45x | 2.57x | 2.38x |
| predictor (≈uniform) | 0.35 | 0.377 | 1129.7 (989) | 12.8 (1.1%) | 6.3 | 4.54x | 1.81x | 1.68x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 1062.4 (933) | 12.8 (1.2%) | 6.2 | 4.83x | 1.93x | 1.78x |
| predictor (≈uniform) | 0.50 | 0.525 | 1470.5 (1345) | 12.6 (0.9%) | 6.6 | 3.49x | 1.39x | 1.29x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.499 | 1401.6 (1274) | 12.6 (0.9%) | 6.7 | 3.66x | 1.46x | 1.35x |
| predictor (≈uniform) | 1.00 | 1.000 | 2335.7 (2324) | 11.9 (0.5%) | 7.8 | 2.20x | 0.88x | 0.81x |

- uniform: p=0.20 -> 7.31x f16, 2.92x Q4_0, 2.70x T2 dense | p=0.25 -> 5.83x f16, 2.32x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true
- zipf: p=0.20 -> 7.57x f16, 3.02x Q4_0, 2.79x T2 dense | p=0.25 -> 6.45x f16, 2.57x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=true | KILL=false

#### Qwen3-4B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x285MB | 8522.4 | 8522.4 | 35.1 | 0.68x | 0.26x | 0.23x |
| dense f16 | 1 | 2x142MB | 5768.3 | 5768.3 | 25.9 | 1.00x | 0.39x | 0.35x |
| dense f16 | 4 | 2x142MB | 14718.9 | 3679.7 | 10.2 | 1.57x | 0.61x | 0.54x |
| dense f16 | 16 | 2x142MB | 45066.2 | 2816.6 | 3.3 | 2.05x | 0.79x | 0.71x |
| dense Q4_0 | 1 | 7x40MB | 2236.2 | 2236.2 | 18.8 | 2.58x | 1.00x | 0.89x |
| dense Q4_0 | 4 | 7x40MB | 9334.1 | 2333.5 | 4.5 | 2.47x | 0.96x | 0.86x |
| dense Q4_0 | 16 | 7x40MB | 36175.7 | 2261.0 | 1.2 | 2.55x | 0.99x | 0.88x |
| dense Compact2Bit128 | 1 | 36x19MB | 1996.4 | 1996.4 | 9.9 | 2.89x | 1.12x | 1.00x |
| dense Compact2Bit128 | 4 | 36x19MB | 7979.5 | 1994.9 | 2.5 | 2.89x | 1.12x | 1.00x |
| dense Compact2Bit128 | 16 | 36x19MB | 31717.4 | 1982.3 | 0.6 | 2.91x | 1.13x | 1.01x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 424.8 (375) | 12.3 (2.9%) | 6.2 | 13.58x | 5.26x | 4.70x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 366.2 (326) | 12.3 (3.4%) | 6.3 | 15.75x | 6.11x | 5.45x |
| predictor (≈uniform) | 0.15 | 0.174 | 594.8 (524) | 12.2 (2.0%) | 6.3 | 9.70x | 3.76x | 3.36x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.150 | 520.4 (468) | 12.2 (2.3%) | 6.3 | 11.09x | 4.30x | 3.84x |
| predictor (≈uniform) | 0.20 | 0.208 | 683.8 (603) | 11.6 (1.7%) | 6.5 | 8.44x | 3.27x | 2.92x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 659.0 (601) | 11.6 (1.8%) | 6.5 | 8.75x | 3.39x | 3.03x |
| predictor (≈uniform) | 0.25 | 0.287 | 898.0 (823) | 11.9 (1.3%) | 6.7 | 6.42x | 2.49x | 2.22x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 791.9 (747) | 11.9 (1.5%) | 6.6 | 7.28x | 2.82x | 2.52x |
| predictor (≈uniform) | 0.35 | 0.377 | 1155.3 (1093) | 12.0 (1.0%) | 6.7 | 4.99x | 1.94x | 1.73x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 1075.9 (1008) | 12.0 (1.1%) | 6.7 | 5.36x | 2.08x | 1.86x |
| predictor (≈uniform) | 0.50 | 0.526 | 1561.1 (1502) | 11.7 (0.8%) | 6.9 | 3.70x | 1.43x | 1.28x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.500 | 1501.1 (1446) | 11.7 (0.8%) | 6.8 | 3.84x | 1.49x | 1.33x |
| predictor (≈uniform) | 1.00 | 1.000 | 2521.9 (2511) | 11.5 (0.5%) | 8.0 | 2.29x | 0.89x | 0.79x |

- uniform: p=0.20 -> 8.44x f16, 3.27x Q4_0, 2.92x T2 dense | p=0.25 -> 6.42x f16, 2.49x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=false
- zipf: p=0.20 -> 8.75x f16, 3.39x Q4_0, 3.03x T2 dense | p=0.25 -> 7.28x f16, 2.82x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 2/3 p values | PASS(p=25%)=true | KILL=false

### AVX2, 2 threads

#### Qwen2.5-3B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x258MB | 5740.1 | 5740.1 | 47.1 | 0.59x | 0.18x | 0.16x |
| dense f16 | 1 | 2x129MB | 3385.1 | 3385.1 | 40.0 | 1.00x | 0.31x | 0.28x |
| dense f16 | 4 | 2x129MB | 6811.8 | 1703.0 | 19.9 | 1.99x | 0.62x | 0.55x |
| dense f16 | 16 | 2x129MB | 21743.0 | 1358.9 | 6.2 | 2.49x | 0.77x | 0.69x |
| dense Q4_0 | 1 | 8x36MB | 1052.4 | 1052.4 | 36.1 | 3.22x | 1.00x | 0.89x |
| dense Q4_0 | 4 | 8x36MB | 4249.1 | 1062.3 | 9.0 | 3.19x | 0.99x | 0.88x |
| dense Q4_0 | 16 | 8x36MB | 16866.1 | 1054.1 | 2.3 | 3.21x | 1.00x | 0.88x |
| dense Compact2Bit128 | 1 | 36x17MB | 932.4 | 932.4 | 19.3 | 3.63x | 1.13x | 1.00x |
| dense Compact2Bit128 | 4 | 36x17MB | 3700.7 | 925.2 | 4.9 | 3.66x | 1.14x | 1.01x |
| dense Compact2Bit128 | 16 | 36x17MB | 15698.3 | 981.1 | 1.1 | 3.45x | 1.07x | 0.95x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 244.5 (215) | 8.8 (3.6%) | 10.1 | 13.84x | 4.30x | 3.81x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 213.4 (183) | 8.8 (4.1%) | 10.1 | 15.86x | 4.93x | 4.37x |
| predictor (≈uniform) | 0.15 | 0.174 | 332.2 (285) | 8.5 (2.6%) | 10.5 | 10.19x | 3.17x | 2.81x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.151 | 295.5 (253) | 8.5 (2.9%) | 10.4 | 11.45x | 3.56x | 3.16x |
| predictor (≈uniform) | 0.20 | 0.208 | 367.6 (315) | 8.5 (2.3%) | 11.1 | 9.21x | 2.86x | 2.54x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 354.3 (308) | 8.5 (2.4%) | 11.1 | 9.56x | 2.97x | 2.63x |
| predictor (≈uniform) | 0.25 | 0.287 | 460.1 (401) | 8.6 (1.9%) | 12.0 | 7.36x | 2.29x | 2.03x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 417.9 (373) | 8.6 (2.1%) | 11.6 | 8.10x | 2.52x | 2.23x |
| predictor (≈uniform) | 0.35 | 0.377 | 579.5 (519) | 8.2 (1.4%) | 12.3 | 5.84x | 1.82x | 1.61x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 536.4 (466) | 8.2 (1.5%) | 12.4 | 6.31x | 1.96x | 1.74x |
| predictor (≈uniform) | 0.50 | 0.525 | 747.1 (686) | 9.0 (1.2%) | 13.1 | 4.53x | 1.41x | 1.25x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.499 | 728.9 (664) | 9.0 (1.2%) | 12.8 | 4.64x | 1.44x | 1.28x |
| predictor (≈uniform) | 1.00 | 1.000 | 1205.2 (1176) | 8.4 (0.7%) | 15.2 | 2.81x | 0.87x | 0.77x |

- uniform: p=0.20 -> 9.21x f16, 2.86x Q4_0, 2.54x T2 dense | p=0.25 -> 7.36x f16, 2.29x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true
- zipf: p=0.20 -> 9.56x f16, 2.97x Q4_0, 2.63x T2 dense | p=0.25 -> 8.10x f16, 2.52x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=true | KILL=true

#### Qwen3-4B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x285MB | 6202.6 | 6202.6 | 48.2 | 0.61x | 0.19x | 0.16x |
| dense f16 | 1 | 2x142MB | 3762.6 | 3762.6 | 39.7 | 1.00x | 0.31x | 0.27x |
| dense f16 | 4 | 2x142MB | 7392.7 | 1848.2 | 20.2 | 2.04x | 0.62x | 0.54x |
| dense f16 | 16 | 2x142MB | 22725.9 | 1420.4 | 6.6 | 2.65x | 0.81x | 0.71x |
| dense Q4_0 | 1 | 7x40MB | 1147.6 | 1147.6 | 36.6 | 3.28x | 1.00x | 0.88x |
| dense Q4_0 | 4 | 7x40MB | 4710.4 | 1177.6 | 8.9 | 3.20x | 0.97x | 0.85x |
| dense Q4_0 | 16 | 7x40MB | 18465.7 | 1154.1 | 2.3 | 3.26x | 0.99x | 0.87x |
| dense Compact2Bit128 | 1 | 36x19MB | 1005.5 | 1005.5 | 19.7 | 3.74x | 1.14x | 1.00x |
| dense Compact2Bit128 | 4 | 36x19MB | 4029.8 | 1007.5 | 4.9 | 3.73x | 1.14x | 1.00x |
| dense Compact2Bit128 | 16 | 36x19MB | 15879.2 | 992.5 | 1.2 | 3.79x | 1.16x | 1.01x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 254.1 (205) | 11.7 (4.6%) | 10.4 | 14.81x | 4.52x | 3.96x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 194.1 (178) | 11.7 (6.0%) | 11.9 | 19.39x | 5.91x | 5.18x |
| predictor (≈uniform) | 0.15 | 0.174 | 320.0 (268) | 13.0 (4.1%) | 11.8 | 11.76x | 3.59x | 3.14x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.150 | 291.2 (253) | 13.0 (4.5%) | 11.3 | 12.92x | 3.94x | 3.45x |
| predictor (≈uniform) | 0.20 | 0.208 | 352.5 (315) | 13.8 (3.9%) | 12.6 | 10.67x | 3.26x | 2.85x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 336.9 (310) | 13.8 (4.1%) | 12.7 | 11.17x | 3.41x | 2.98x |
| predictor (≈uniform) | 0.25 | 0.287 | 479.6 (432) | 8.5 (1.8%) | 12.5 | 7.84x | 2.39x | 2.10x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 411.2 (381) | 8.5 (2.1%) | 12.8 | 9.15x | 2.79x | 2.44x |
| predictor (≈uniform) | 0.35 | 0.377 | 677.5 (573) | 9.4 (1.4%) | 11.5 | 5.55x | 1.69x | 1.48x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 630.5 (546) | 9.4 (1.5%) | 11.5 | 5.97x | 1.82x | 1.59x |
| predictor (≈uniform) | 0.50 | 0.526 | 823.1 (785) | 13.6 (1.7%) | 13.1 | 4.57x | 1.39x | 1.22x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.500 | 824.5 (751) | 13.6 (1.7%) | 12.4 | 4.56x | 1.39x | 1.22x |
| predictor (≈uniform) | 1.00 | 1.000 | 1289.1 (1273) | 12.7 (1.0%) | 15.6 | 2.92x | 0.89x | 0.78x |

- uniform: p=0.20 -> 10.67x f16, 3.26x Q4_0, 2.85x T2 dense | p=0.25 -> 7.84x f16, 2.39x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=false
- zipf: p=0.20 -> 11.17x f16, 3.41x Q4_0, 2.98x T2 dense | p=0.25 -> 9.15x f16, 2.79x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=true | KILL=false

## Appendix B: AVX-512 bonus tables (T2 and Q4_0 on AVX-512BW/VNNI; f32/f16 on AVX2+F16C)

### AVX-512, 1 thread

#### Qwen2.5-3B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x258MB | 7796.6 | 7796.6 | 34.7 | 0.63x | 0.18x | 0.13x |
| dense f16 | 1 | 2x129MB | 4942.9 | 4942.9 | 27.4 | 1.00x | 0.28x | 0.21x |
| dense f16 | 4 | 2x129MB | 13388.7 | 3347.2 | 10.1 | 1.48x | 0.41x | 0.31x |
| dense f16 | 16 | 2x129MB | 42001.3 | 2625.1 | 3.2 | 1.88x | 0.53x | 0.39x |
| dense Q4_0 | 1 | 8x36MB | 1383.2 | 1383.2 | 27.5 | 3.57x | 1.00x | 0.74x |
| dense Q4_0 | 4 | 8x36MB | 5274.2 | 1318.5 | 7.2 | 3.75x | 1.05x | 0.78x |
| dense Q4_0 | 16 | 8x36MB | 20512.1 | 1282.0 | 1.9 | 3.86x | 1.08x | 0.80x |
| dense Compact2Bit128 | 1 | 36x17MB | 1022.2 | 1022.2 | 17.6 | 4.84x | 1.35x | 1.00x |
| dense Compact2Bit128 | 4 | 36x17MB | 4173.1 | 1043.3 | 4.3 | 4.74x | 1.33x | 0.98x |
| dense Compact2Bit128 | 16 | 36x17MB | 16225.4 | 1014.1 | 1.1 | 4.87x | 1.36x | 1.01x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 353.3 (299) | 13.1 (3.7%) | 7.0 | 13.99x | 3.92x | 2.89x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 306.8 (268) | 13.1 (4.3%) | 7.0 | 16.11x | 4.51x | 3.33x |
| predictor (≈uniform) | 0.15 | 0.174 | 468.8 (400) | 12.5 (2.7%) | 7.4 | 10.54x | 2.95x | 2.18x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.151 | 416.6 (351) | 12.5 (3.0%) | 7.4 | 11.86x | 3.32x | 2.45x |
| predictor (≈uniform) | 0.20 | 0.208 | 512.4 (439) | 12.9 (2.5%) | 8.0 | 9.65x | 2.70x | 1.99x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 501.2 (429) | 12.9 (2.6%) | 7.9 | 9.86x | 2.76x | 2.04x |
| predictor (≈uniform) | 0.25 | 0.287 | 649.0 (552) | 12.5 (1.9%) | 8.5 | 7.62x | 2.13x | 1.58x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 581.7 (503) | 12.5 (2.2%) | 8.3 | 8.50x | 2.38x | 1.76x |
| predictor (≈uniform) | 0.35 | 0.377 | 797.5 (695) | 12.4 (1.5%) | 8.9 | 6.20x | 1.73x | 1.28x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 751.0 (659) | 12.4 (1.6%) | 8.8 | 6.58x | 1.84x | 1.36x |
| predictor (≈uniform) | 0.50 | 0.525 | 1036.8 (949) | 12.2 (1.2%) | 9.4 | 4.77x | 1.33x | 0.99x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.499 | 994.9 (909) | 12.2 (1.2%) | 9.4 | 4.97x | 1.39x | 1.03x |
| predictor (≈uniform) | 1.00 | 1.000 | 1444.7 (1431) | 11.7 (0.8%) | 12.7 | 3.42x | 0.96x | 0.71x |

- uniform: p=0.20 -> 9.65x f16, 2.70x Q4_0, 1.99x T2 dense | p=0.25 -> 7.62x f16, 2.13x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 0/3 p values | PASS(p=25%)=false | KILL=true
- zipf: p=0.20 -> 9.86x f16, 2.76x Q4_0, 2.04x T2 dense | p=0.25 -> 8.50x f16, 2.38x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true

#### Qwen3-4B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x285MB | 8453.4 | 8453.4 | 35.4 | 0.69x | 0.18x | 0.13x |
| dense f16 | 1 | 2x142MB | 5833.4 | 5833.4 | 25.6 | 1.00x | 0.26x | 0.18x |
| dense f16 | 4 | 2x142MB | 14714.3 | 3678.6 | 10.2 | 1.59x | 0.41x | 0.29x |
| dense f16 | 16 | 2x142MB | 45061.5 | 2816.3 | 3.3 | 2.07x | 0.53x | 0.38x |
| dense Q4_0 | 1 | 7x40MB | 1490.4 | 1490.4 | 28.2 | 3.91x | 1.00x | 0.72x |
| dense Q4_0 | 4 | 7x40MB | 5781.8 | 1445.4 | 7.3 | 4.04x | 1.03x | 0.75x |
| dense Q4_0 | 16 | 7x40MB | 22099.3 | 1381.2 | 1.9 | 4.22x | 1.08x | 0.78x |
| dense Compact2Bit128 | 1 | 36x19MB | 1076.9 | 1076.9 | 18.4 | 5.42x | 1.38x | 1.00x |
| dense Compact2Bit128 | 4 | 36x19MB | 4416.0 | 1104.0 | 4.5 | 5.28x | 1.35x | 0.98x |
| dense Compact2Bit128 | 16 | 36x19MB | 17210.2 | 1075.6 | 1.2 | 5.42x | 1.39x | 1.00x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 308.5 (271) | 12.3 (4.0%) | 8.6 | 18.91x | 4.83x | 3.49x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 264.3 (241) | 12.3 (4.6%) | 8.7 | 22.07x | 5.64x | 4.07x |
| predictor (≈uniform) | 0.15 | 0.174 | 406.2 (360) | 12.2 (3.0%) | 9.3 | 14.36x | 3.67x | 2.65x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.150 | 362.4 (328) | 12.2 (3.4%) | 9.1 | 16.10x | 4.11x | 2.97x |
| predictor (≈uniform) | 0.20 | 0.208 | 468.2 (414) | 11.8 (2.5%) | 9.5 | 12.46x | 3.18x | 2.30x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 452.5 (407) | 11.8 (2.6%) | 9.5 | 12.89x | 3.29x | 2.38x |
| predictor (≈uniform) | 0.25 | 0.287 | 610.0 (553) | 11.4 (1.9%) | 9.8 | 9.56x | 2.44x | 1.77x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 539.7 (492) | 11.4 (2.1%) | 9.8 | 10.81x | 2.76x | 2.00x |
| predictor (≈uniform) | 0.35 | 0.377 | 777.0 (719) | 11.4 (1.5%) | 10.0 | 7.51x | 1.92x | 1.39x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 727.8 (665) | 11.4 (1.6%) | 10.0 | 8.01x | 2.05x | 1.48x |
| predictor (≈uniform) | 0.50 | 0.526 | 1063.7 (1003) | 11.2 (1.1%) | 10.1 | 5.48x | 1.40x | 1.01x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.500 | 1024.7 (974) | 11.2 (1.1%) | 10.0 | 5.69x | 1.45x | 1.05x |
| predictor (≈uniform) | 1.00 | 1.000 | 1516.7 (1503) | 11.2 (0.7%) | 13.3 | 3.85x | 0.98x | 0.71x |

- uniform: p=0.20 -> 12.46x f16, 3.18x Q4_0, 2.30x T2 dense | p=0.25 -> 9.56x f16, 2.44x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=false
- zipf: p=0.20 -> 12.89x f16, 3.29x Q4_0, 2.38x T2 dense | p=0.25 -> 10.81x f16, 2.76x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 2/3 p values | PASS(p=25%)=true | KILL=false

### AVX-512, 2 threads

#### Qwen2.5-3B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x258MB | 5760.5 | 5760.5 | 47.0 | 0.60x | 0.14x | 0.09x |
| dense f16 | 1 | 2x129MB | 3437.9 | 3437.9 | 39.3 | 1.00x | 0.23x | 0.15x |
| dense f16 | 4 | 2x129MB | 6750.6 | 1687.7 | 20.0 | 2.04x | 0.48x | 0.31x |
| dense f16 | 16 | 2x129MB | 21232.8 | 1327.1 | 6.4 | 2.59x | 0.61x | 0.39x |
| dense Q4_0 | 1 | 8x36MB | 803.1 | 803.1 | 47.4 | 4.28x | 1.00x | 0.65x |
| dense Q4_0 | 4 | 8x36MB | 2781.8 | 695.4 | 13.7 | 4.94x | 1.15x | 0.75x |
| dense Q4_0 | 16 | 8x36MB | 10615.0 | 663.4 | 3.6 | 5.18x | 1.21x | 0.78x |
| dense Compact2Bit128 | 1 | 36x17MB | 519.6 | 519.6 | 34.6 | 6.62x | 1.55x | 1.00x |
| dense Compact2Bit128 | 4 | 36x17MB | 2094.2 | 523.6 | 8.6 | 6.57x | 1.53x | 0.99x |
| dense Compact2Bit128 | 16 | 36x17MB | 8162.2 | 510.1 | 2.2 | 6.74x | 1.57x | 1.02x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 192.5 (165) | 8.8 (4.6%) | 12.8 | 17.86x | 4.17x | 2.70x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 177.0 (145) | 8.8 (5.0%) | 12.2 | 19.43x | 4.54x | 2.94x |
| predictor (≈uniform) | 0.15 | 0.174 | 250.9 (205) | 8.7 (3.5%) | 13.9 | 13.70x | 3.20x | 2.07x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.151 | 222.8 (188) | 8.7 (3.9%) | 13.7 | 15.43x | 3.60x | 2.33x |
| predictor (≈uniform) | 0.20 | 0.208 | 275.3 (233) | 8.7 (3.1%) | 14.8 | 12.49x | 2.92x | 1.89x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 271.5 (227) | 8.7 (3.2%) | 14.5 | 12.66x | 2.96x | 1.91x |
| predictor (≈uniform) | 0.25 | 0.287 | 358.7 (301) | 8.7 (2.4%) | 15.3 | 9.58x | 2.24x | 1.45x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 337.3 (262) | 8.7 (2.6%) | 14.4 | 10.19x | 2.38x | 1.54x |
| predictor (≈uniform) | 0.35 | 0.377 | 442.3 (377) | 13.9 (3.1%) | 16.1 | 7.77x | 1.82x | 1.17x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 420.8 (363) | 13.9 (3.3%) | 15.8 | 8.17x | 1.91x | 1.23x |
| predictor (≈uniform) | 0.50 | 0.525 | 572.7 (516) | 8.9 (1.6%) | 17.1 | 6.00x | 1.40x | 0.91x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.499 | 549.6 (493) | 8.9 (1.6%) | 17.0 | 6.26x | 1.46x | 0.95x |
| predictor (≈uniform) | 1.00 | 1.000 | 763.9 (747) | 8.8 (1.2%) | 24.0 | 4.50x | 1.05x | 0.68x |

- uniform: p=0.20 -> 12.49x f16, 2.92x Q4_0, 1.89x T2 dense | p=0.25 -> 9.58x f16, 2.24x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true
- zipf: p=0.20 -> 12.66x f16, 2.96x Q4_0, 1.91x T2 dense | p=0.25 -> 10.19x f16, 2.38x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true

#### Qwen3-4B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x285MB | 7003.1 | 7003.1 | 42.7 | 0.56x | 0.12x | 0.08x |
| dense f16 | 1 | 2x142MB | 3946.5 | 3946.5 | 37.9 | 1.00x | 0.22x | 0.14x |
| dense f16 | 4 | 2x142MB | 7529.7 | 1882.4 | 19.8 | 2.10x | 0.46x | 0.29x |
| dense f16 | 16 | 2x142MB | 22976.7 | 1436.0 | 6.5 | 2.75x | 0.60x | 0.38x |
| dense Q4_0 | 1 | 7x40MB | 862.7 | 862.7 | 48.7 | 4.57x | 1.00x | 0.64x |
| dense Q4_0 | 4 | 7x40MB | 2987.4 | 746.9 | 14.1 | 5.28x | 1.16x | 0.74x |
| dense Q4_0 | 16 | 7x40MB | 11357.4 | 709.8 | 3.7 | 5.56x | 1.22x | 0.78x |
| dense Compact2Bit128 | 1 | 36x19MB | 551.5 | 551.5 | 36.0 | 7.16x | 1.56x | 1.00x |
| dense Compact2Bit128 | 4 | 36x19MB | 2233.2 | 558.3 | 8.9 | 7.07x | 1.55x | 0.99x |
| dense Compact2Bit128 | 16 | 36x19MB | 8634.7 | 539.7 | 2.3 | 7.31x | 1.60x | 1.02x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 169.2 (140) | 13.4 (8.0%) | 15.6 | 23.33x | 5.10x | 3.26x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 148.5 (133) | 13.4 (9.1%) | 15.6 | 26.58x | 5.81x | 3.71x |
| predictor (≈uniform) | 0.15 | 0.174 | 228.7 (199) | 8.8 (3.8%) | 16.5 | 17.26x | 3.77x | 2.41x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.150 | 202.9 (182) | 8.8 (4.3%) | 16.3 | 19.45x | 4.25x | 2.72x |
| predictor (≈uniform) | 0.20 | 0.208 | 257.3 (228) | 8.8 (3.4%) | 17.3 | 15.34x | 3.35x | 2.14x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 250.3 (230) | 8.8 (3.5%) | 17.1 | 15.77x | 3.45x | 2.20x |
| predictor (≈uniform) | 0.25 | 0.287 | 334.5 (292) | 9.2 (2.8%) | 17.9 | 11.80x | 2.58x | 1.65x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 296.6 (261) | 9.2 (3.1%) | 17.8 | 13.31x | 2.91x | 1.86x |
| predictor (≈uniform) | 0.35 | 0.377 | 422.4 (386) | 8.9 (2.1%) | 18.5 | 9.34x | 2.04x | 1.31x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 402.3 (362) | 8.9 (2.2%) | 18.0 | 9.81x | 2.14x | 1.37x |
| predictor (≈uniform) | 0.50 | 0.526 | 562.0 (533) | 8.8 (1.6%) | 19.1 | 7.02x | 1.53x | 0.98x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.500 | 538.9 (512) | 8.8 (1.6%) | 19.0 | 7.32x | 1.60x | 1.02x |
| predictor (≈uniform) | 1.00 | 1.000 | 778.0 (764) | 8.5 (1.1%) | 25.9 | 5.07x | 1.11x | 0.71x |

- uniform: p=0.20 -> 15.34x f16, 3.35x Q4_0, 2.14x T2 dense | p=0.25 -> 11.80x f16, 2.58x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=true | KILL=false
- zipf: p=0.20 -> 15.77x f16, 3.45x Q4_0, 2.20x T2 dense | p=0.25 -> 13.31x f16, 2.91x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 2/3 p values | PASS(p=25%)=true | KILL=false

### AVX-512, 1 thread, `--hugepages` (MADV_HUGEPAGE)

#### Qwen2.5-3B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x258MB | 7788.0 | 7788.0 | 34.7 | 0.63x | 0.18x | 0.13x |
| dense f16 | 1 | 2x129MB | 4893.5 | 4893.5 | 27.6 | 1.00x | 0.28x | 0.21x |
| dense f16 | 4 | 2x129MB | 13194.9 | 3298.7 | 10.3 | 1.48x | 0.42x | 0.31x |
| dense f16 | 16 | 2x129MB | 42190.2 | 2636.9 | 3.2 | 1.86x | 0.52x | 0.38x |
| dense Q4_0 | 1 | 8x36MB | 1383.4 | 1383.4 | 27.5 | 3.54x | 1.00x | 0.73x |
| dense Q4_0 | 4 | 8x36MB | 5215.5 | 1303.9 | 7.3 | 3.75x | 1.06x | 0.78x |
| dense Q4_0 | 16 | 8x36MB | 20277.3 | 1267.3 | 1.9 | 3.86x | 1.09x | 0.80x |
| dense Compact2Bit128 | 1 | 36x17MB | 1010.6 | 1010.6 | 17.8 | 4.84x | 1.37x | 1.00x |
| dense Compact2Bit128 | 4 | 36x17MB | 4131.3 | 1032.8 | 4.3 | 4.74x | 1.34x | 0.98x |
| dense Compact2Bit128 | 16 | 36x17MB | 16065.2 | 1004.1 | 1.1 | 4.87x | 1.38x | 1.01x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 332.8 (299) | 13.1 (3.9%) | 7.4 | 14.71x | 4.16x | 3.04x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 290.7 (262) | 13.1 (4.5%) | 7.4 | 16.83x | 4.76x | 3.48x |
| predictor (≈uniform) | 0.15 | 0.174 | 444.8 (392) | 13.0 (2.9%) | 7.8 | 11.00x | 3.11x | 2.27x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.151 | 402.2 (352) | 13.0 (3.2%) | 7.6 | 12.17x | 3.44x | 2.51x |
| predictor (≈uniform) | 0.20 | 0.208 | 507.3 (436) | 12.8 (2.5%) | 8.1 | 9.65x | 2.73x | 1.99x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 482.8 (426) | 12.8 (2.7%) | 8.2 | 10.14x | 2.87x | 2.09x |
| predictor (≈uniform) | 0.25 | 0.287 | 636.8 (544) | 12.9 (2.0%) | 8.6 | 7.68x | 2.17x | 1.59x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 566.5 (486) | 12.9 (2.3%) | 8.6 | 8.64x | 2.44x | 1.78x |
| predictor (≈uniform) | 0.35 | 0.377 | 791.6 (697) | 12.8 (1.6%) | 9.0 | 6.18x | 1.75x | 1.28x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 759.3 (665) | 12.8 (1.7%) | 8.7 | 6.44x | 1.82x | 1.33x |
| predictor (≈uniform) | 0.50 | 0.525 | 1028.3 (945) | 11.7 (1.1%) | 9.5 | 4.76x | 1.35x | 0.98x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.499 | 999.5 (907) | 11.7 (1.2%) | 9.3 | 4.90x | 1.38x | 1.01x |
| predictor (≈uniform) | 1.00 | 1.000 | 1441.3 (1430) | 11.8 (0.8%) | 12.7 | 3.40x | 0.96x | 0.70x |

- uniform: p=0.20 -> 9.65x f16, 2.73x Q4_0, 1.99x T2 dense | p=0.25 -> 7.68x f16, 2.17x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true
- zipf: p=0.20 -> 10.14x f16, 2.87x Q4_0, 2.09x T2 dense | p=0.25 -> 8.64x f16, 2.44x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=true

#### Qwen3-4B

| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense f32 | 1 | 2x285MB | 8100.5 | 8100.5 | 36.9 | 0.70x | 0.18x | 0.14x |
| dense f16 | 1 | 2x142MB | 5642.7 | 5642.7 | 26.5 | 1.00x | 0.26x | 0.19x |
| dense f16 | 4 | 2x142MB | 14679.4 | 3669.9 | 10.2 | 1.54x | 0.40x | 0.30x |
| dense f16 | 16 | 2x142MB | 44889.5 | 2805.6 | 3.3 | 2.01x | 0.52x | 0.39x |
| dense Q4_0 | 1 | 7x40MB | 1456.5 | 1456.5 | 28.9 | 3.87x | 1.00x | 0.75x |
| dense Q4_0 | 4 | 7x40MB | 5840.1 | 1460.0 | 7.2 | 3.86x | 1.00x | 0.75x |
| dense Q4_0 | 16 | 7x40MB | 22189.7 | 1386.9 | 1.9 | 4.07x | 1.05x | 0.79x |
| dense Compact2Bit128 | 1 | 36x19MB | 1094.8 | 1094.8 | 18.1 | 5.15x | 1.33x | 1.00x |
| dense Compact2Bit128 | 4 | 36x19MB | 4477.0 | 1119.3 | 4.4 | 5.04x | 1.30x | 0.98x |
| dense Compact2Bit128 | 16 | 36x19MB | 17337.1 | 1083.6 | 1.1 | 5.21x | 1.34x | 1.01x |

| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| predictor (≈uniform) | 0.10 | 0.117 | 311.5 (271) | 12.4 (4.0%) | 8.5 | 18.11x | 4.68x | 3.51x |
| Zipf s=1 (top20%=68%, J=0.25) | 0.10 | 0.101 | 267.2 (236) | 12.4 (4.6%) | 8.6 | 21.12x | 5.45x | 4.10x |
| predictor (≈uniform) | 0.15 | 0.174 | 421.9 (379) | 12.3 (2.9%) | 8.9 | 13.38x | 3.45x | 2.60x |
| Zipf s=1 (top20%=64%, J=0.29) | 0.15 | 0.150 | 375.3 (340) | 12.3 (3.3%) | 8.8 | 15.04x | 3.88x | 2.92x |
| predictor (≈uniform) | 0.20 | 0.208 | 484.6 (427) | 12.1 (2.5%) | 9.2 | 11.64x | 3.01x | 2.26x |
| Zipf s=1 (top20%=60%, J=0.32) | 0.20 | 0.200 | 467.3 (424) | 12.1 (2.6%) | 9.2 | 12.08x | 3.12x | 2.34x |
| predictor (≈uniform) | 0.25 | 0.287 | 627.6 (567) | 12.1 (1.9%) | 9.6 | 8.99x | 2.32x | 1.74x |
| Zipf s=1 (top20%=57%, J=0.35) | 0.25 | 0.250 | 559.5 (504) | 12.1 (2.2%) | 9.4 | 10.09x | 2.60x | 1.96x |
| predictor (≈uniform) | 0.35 | 0.377 | 794.8 (733) | 12.0 (1.5%) | 9.8 | 7.10x | 1.83x | 1.38x |
| Zipf s=1 (top20%=50%, J=0.42) | 0.35 | 0.350 | 745.0 (681) | 12.0 (1.6%) | 9.7 | 7.57x | 1.96x | 1.47x |
| predictor (≈uniform) | 0.50 | 0.526 | 1056.1 (996) | 11.4 (1.1%) | 10.2 | 5.34x | 1.38x | 1.04x |
| Zipf s=1 (top20%=40%, J=0.51) | 0.50 | 0.500 | 1027.1 (968) | 11.4 (1.1%) | 10.0 | 5.49x | 1.42x | 1.07x |
| predictor (≈uniform) | 1.00 | 1.000 | 1507.2 (1495) | 11.2 (0.7%) | 13.4 | 3.74x | 0.97x | 0.73x |

- uniform: p=0.20 -> 11.64x f16, 3.01x Q4_0, 2.26x T2 dense | p=0.25 -> 8.99x f16, 2.32x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=false | KILL=false
- zipf: p=0.20 -> 12.08x f16, 3.12x Q4_0, 2.34x T2 dense | p=0.25 -> 10.09x f16, 2.60x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at 1/3 p values | PASS(p=25%)=true | KILL=false

## Appendix C: 2× work → time ratio (2 distinct cold layers per step vs 1)

**AVX2 1T, Qwen2.5-3B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.990 |
| dense f16 | 1.983 |
| dense Q4_0 | 1.982 |
| dense Compact2Bit128 | 2.004 |
| sparse T2 p=0.20 | 1.942 |

**AVX2 1T, Qwen3-4B**

| kernel | ratio |
|---|---:|
| dense f32 | 2.012 |
| dense f16 | 1.976 |
| dense Q4_0 | 1.993 |
| dense Compact2Bit128 | 2.001 |
| sparse T2 p=0.20 | 1.970 |

**AVX2 2T, Qwen2.5-3B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.946 |
| dense f16 | 1.988 |
| dense Q4_0 | 1.982 |
| dense Compact2Bit128 | 2.003 |
| sparse T2 p=0.20 | 1.972 |

**AVX2 2T, Qwen3-4B**

| kernel | ratio |
|---|---:|
| dense f32 | 2.023 |
| dense f16 | 1.981 |
| dense Q4_0 | 1.977 |
| dense Compact2Bit128 | 2.010 |
| sparse T2 p=0.20 | 1.962 |

**AVX-512 1T, Qwen2.5-3B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.971 |
| dense f16 | 1.983 |
| dense Q4_0 | 2.007 |
| dense Compact2Bit128 | 2.002 |
| sparse T2 p=0.20 | 1.980 |

**AVX-512 1T, Qwen3-4B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.991 |
| dense f16 | 1.983 |
| dense Q4_0 | 1.986 |
| dense Compact2Bit128 | 1.998 |
| sparse T2 p=0.20 | 1.907 |

**AVX-512 2T, Qwen2.5-3B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.990 |
| dense f16 | 1.979 |
| dense Q4_0 | 2.010 |
| dense Compact2Bit128 | 1.997 |
| sparse T2 p=0.20 | 2.016 |

**AVX-512 2T, Qwen3-4B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.224 |
| dense f16 | 1.974 |
| dense Q4_0 | 1.956 |
| dense Compact2Bit128 | 1.992 |
| sparse T2 p=0.20 | 1.888 |

**AVX-512 1T hugepages, Qwen2.5-3B**

| kernel | ratio |
|---|---:|
| dense f32 | 1.995 |
| dense f16 | 1.989 |
| dense Q4_0 | 1.991 |
| dense Compact2Bit128 | 1.996 |
| sparse T2 p=0.20 | 1.963 |

**AVX-512 1T hugepages, Qwen3-4B**

| kernel | ratio |
|---|---:|
| dense f32 | 2.038 |
| dense f16 | 2.007 |
| dense Q4_0 | 1.990 |
| dense Compact2Bit128 | 2.001 |
| sparse T2 p=0.20 | 1.962 |

## Appendix D: reproduce

```bash
# on a boat.dev small VM (x86_64), from rust_bitai/
RUSTFLAGS="-C target-cpu=native" cargo test  --release --bin bench_r5_sparse_ternary_cpu
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin bench_r5_sparse_ternary_cpu
B=./target/release/bench_r5_sparse_ternary_cpu
taskset -c 1   $B --threads 1                 # AVX2, both shapes (~1 min)
taskset -c 0,1 $B --threads 2
taskset -c 1   $B --threads 1 --isa avx512    # bonus
taskset -c 1   $B --threads 1 --isa avx512 --hugepages
# flags: --shape q25|q3|all, --quick
```
