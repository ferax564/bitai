# Round 3 Study B: Zipfian cache-crossover curve + x86_64 AVX2 `Compact2Bit128` backend

**Date:** 2026-11-29 · **Code:** `rust_bitai/src/bin/bench_zipf_avx2.rs` (new, zero crates, reuses `int_wht.rs` read-only via `#[path]`) · **Host:** boat.dev `bx_6wn2rx4k` (stopped after the run). No builds or benchmarks ran on the Mac.

## TL;DR: the answer to the Fable / Astra question

On real text, hot-column caching **removes most of the speedup**. It does not just shrink it.

| Fixed classes | Largest size tested (i16 MB) | Uniform speedup | **text8 speedup** | Zipf s=1.0 speedup |
|---|---|---:|---:|---:|
| 128 | 256K feat (64 MB) | 2.17× | **0.98×** | 1.02× |
| 256 | 128K feat (64 MB) | 2.58× | **1.06×** | 1.07× |
| 1024 (BPE-1024) | 64K feat (128 MB) | 1.97× | **1.33×** | 1.21× |

(Speedup is `Compact2Bit128` AVX2 against prefetched AVX2 `ColMajor i16`, median of 7 repeats.)

- **How much does the speedup shrink?** At the largest size in each class regime, the real `text8` trace cuts the uniform speedup by **55% (128 cls), 59% (256 cls) and 33% (1024 cls)**. The cause is clear in the data. The ternary kernel runs at a **flat compute floor**: about 0.40–0.45 µs/tok per 128 classes, no matter the distribution or size. Meanwhile i16 time on text8 roughly halves against uniform (256K×128: 0.906 → 0.443 µs). On text8, 90% of accesses fall on 45.5K columns at 256K features. That hot set is 11.1 MB of i16, which fits in L2+L3 (32 MB). Under uniform access the same coverage needs 54.8 MB.
- **Where is the ≥1.10× crossover on real text?**
  - 128 classes: **no crossover anywhere up to 64 MB of i16**. The best result is 0.98×.
  - 256 classes: **none up to 64 MB**. The best result is 1.06×.
  - The only text8 regime that clears 1.10× is **1024 classes × 64K features: i16 = 128 MB (4× L3) against 17 MB ternary, at 1.33×**.
  - So on this Zen 5 box the real-text crossover sits **between 64 MB and 128 MB of i16 working set**, about 2–4× L3.
  - Under uniform access it sits **between 16 MB (0.97×) and 32 MB (1.46×)**, roughly L3 size.
- **Does BPE-1024 clear the speed bar cleanly?** **No.** It clears only at 64K features (1.33× text8, 1.21× Zipf). At 16K and 32K features it **loses** (0.89× / 0.88× text8). Compact2Bit128 still uses **7.5× less memory** in every 1024-class regime, so that is a memory win, not a speed win.
- **Base-3 `Compact128` (28 B) on AVX2: KILL as a speed path on x86.** It is about 2× slower than 2-bitplane everywhere because the LUT unpack is the bottleneck. It reaches ≥1.10× only under uniform access (1.38× at 128K×256) and never on Zipf or text8 (best 0.62×).
- **Verdict:** this partly reverses the Round 1 NEON conclusion, which said "ship Compact2Bit128 for speed at large feature counts". On real Zipfian text, `Compact2Bit128` is a **memory-compression codec (7.5× smaller) at roughly speed parity**. It is a speed win only when the i16 table is several times larger than L3 (BPE-1024 at ≥64K features). Making it a speed win across the board needs a faster ternary kernel, because the floor is now compute (see §5).

## 1. Hardware (`lscpu` on `bx_6wn2rx4k`)

- **CPU:** AMD EPYC, family 26 / model 68 (Zen 5), 16 vCPU (1 thread per core), KVM guest, BogoMIPS 8583.86
- **SIMD:** `avx2 bmi1 bmi2 popcnt fma` plus the full AVX-512 set (`avx512f/dq/cd/bw/vl/ifma/vbmi/vbmi2/vnni/bitalg/vpopcntdq/bf16/vp2intersect`) and `avx_vnni`. **Only AVX2 is used** (`#[target_feature(enable = "avx2")]`).
- **Caches:** L1d 48 KiB/core (768 KiB / 16), L1i 32 KiB/core, **L2 1 MiB/core** (16 MiB / 16), **L3 32 MiB shared** (1 instance), 1 NUMA node
- **RAM:** 31 GiB · **rustc** 1.97.1 · build `RUSTFLAGS="-C target-cpu=native"` release
- **Run:** `taskset -c 3`, one process, strictly serial. 100,000 predictions, 2 warmup + 7 interleaved timed repeats, `black_box` checksum.

## 2. Kernels (`bench_zipf_avx2.rs`)

- **ColMajor i16 AVX2 + prefetch (baseline).**
  - First a `_mm_prefetch(T0)` touch pass over every 64 B line of every active column.
  - Then 64-class chunks with 8 × `__m256i` i32 accumulators held in registers.
  - Each step is `vpmovsxwd ymm, m128` (`_mm256_cvtepi16_epi32` of a 128-bit load, which folds the load into the widen) plus `_mm256_add_epi32`.
  - Wrapping arithmetic, so it matches the scalar loop exactly.
- **Compact2Bit128 ×NB (34 B/feat/block).** Same `TernaryBitsBlock` layout as `int_wht.rs`: trit `i` is byte `i%16`, bit `i/16`.
  - `pos` and `neg` are broadcast to both 128-bit lanes. The selector is `1<<2q` in the low lane and `1<<(2q+1)` in the high lane, so `vpand` + `vpcmpeqb` produces **32 natural-order trits per op with no shuffles**.
  - `nm - pm` turns the masks into {-1, 0, +1} as i8. Widening uses `vpmovsxbd`. The multiply step is `vpsignd(scale, trit)`, which equals `scale·trit` exactly for trit ∈ {-1, 0, 1} and is cheaper than `vpmulld`.
  - Each block makes two 64-lane passes (8 acc regs each). The result is then **one AVX2 inverse WHT-128 per block**: `vpshufd` + `vpblendd` butterflies for h=1,2, `vperm2i128` for h=4, and whole-vector `vpaddd/vpsubd` for h=8..64.
  - The final step `>>7` + `RAND_SIGNS` is vectorized with `vpsrad` + `vpsignd`.
  - **Overflow guard:** for `k > MAX_K_I32_SINGLE = 511` the code falls back to the i64 scalar path (`TernaryBitsBlock::accumulate_into` + `wht_inplace_i64`).
- **Compact128 base-3 ×NB (28 B/feat/block):** 8-byte LUT unpack into a 136 B stack buffer (same scheme as NEON), then the same widen, sign-MAC and WHT.
- **Multi-block:** NB = classes/128, so ×1, ×2 and ×8 (1024 classes = BPE-1024). The NB blocks of a feature are **contiguous** (`blocks[f*NB + b]`, i.e. 272 B per column at ×8), the same column-contiguity as ColMajor i16.
- **Weights:** perceptron-like i16 in [-127, 127] with about 25% zeros. They are quantized **through the real `int_wht.rs` codec** (`TernaryG128ColumnMatrix::from_current_weights`, `Compact128`), and the 2-bitplane form is derived with `TernaryBitsBlock::from_base3`, so both layouts share an identical codebook.
- **Portable:** a scalar fallback is used on non-x86 hosts or without AVX2 (`--no-simd` forces it). `#[cfg(target_arch = "x86_64")]` gates all intrinsics.

## 3. Bit-exact parity

`cargo test --release --bin bench_zipf_avx2` on `bx_6wn2rx4k`: **18 passed, 0 failed.** That count includes the 11 `int_wht.rs` tests, which are compiled in via `#[path]`. It was run before the benchmark and again right before the VM stop.

| Test | What it covers | Result |
|---|---|---|
| `avx2_is_active_on_x86` | asserts the SIMD paths really ran (not the fallback) | PASS |
| `wht128_avx2_matches_scalar_i32` | 2,000 vectors incl. `i32::MAX/MIN` (wrapping) vs `wht_inplace_i32` | PASS |
| `randomized_10k_sparse_sets_x1_x2_x8` | **10,000 sparse sets** (k ∈ 1..=200, duplicates allowed), ×1 / ×2 / ×8 blocks, scales drawn from {`i16::MAX`, `i16::MIN`, 0, −1, random}, per-block zero density 0–99%. AVX2 2-bit **and** base-3 vs `int_wht` `score_sparse_scalar` (both `Compact128` and `Compact2Bit128` reference storages) | **0 mismatches** |
| `extreme_scales_at_i32_bound_and_fallback` | all-±1 trits at `i16::MIN` / `i16::MAX` / −1, at k = 511 (exact i32 edge, \|acc\| = 128·511·32768) and k = 512 / 600 (i64 fallback), plus empty set and k = 1 | **0 mismatches** |
| `tail_trits_125_127` | trits only in base-3 group 25 (125..127) and the h=0/h=1 straddle group 12 | **0 mismatches** |
| `quantized_from_weights_and_colmajor_i16` | 128 / 256 / 1024 classes, real `int_wht` quantization with injected `i16::MAX/MIN`; i16 AVX2 vs scalar and vs `int_wht::ColMajorI16Matrix::score_sparse_scalar` (≤256 cls) | **0 mismatches** |
| `real_text8_trace_parity` | 10,000 real `text8` tokens (16K features) × {×1, ×8} | **0 mismatches** |

In-benchmark parity: in every one of the 36 regimes, all 3 scorers were checked on the first 10,000 tokens of the real trace. The ternary scorers were checked against the int_wht reference (base-3 and 2-bitplane storages) and i16 against its scalar loop. **All PASS (0 mismatches).**

## 4. Traces

- **Uniform:** k = 64 distinct random features per token (same as the Round 1 NEON benchmark).
- **Real `text8`:**
  - Data: `/tmp/text8`, sha256 `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7` ✔. Note that this is the hash of the **extracted** file; the `.zip` hashes to `a6640522…`.
  - Tokens: positions **95,000,000..95,100,000**, so 100K consecutive tokens. This keeps the real temporal locality.
  - Features use the **ngram-pcp hash recipes from `binary_ngram_perceptron.rs`** (h1 only):
    - 8 position one-hots (a dense 8×256 range)
    - 8 bigrams
    - 8 skip-bigrams (2, 3, 5, 7, 11, 13, 17, 23)
    - 8 trigrams, 8 4-grams and 8 5-grams
    - 8 + 5 conjunctions
  - Layout: hashed into proportional sub-ranges (20 / 10 / 20 / 20 / 15 / 15%) of the `nf − 2048` non-position ids, then sorted and deduplicated. **Mean k ≈ 60.4–61.0.**
- **Parametric Zipf s = 1.0** over ranks 1..nf. Ranks are scattered over ids by a random permutation (as hashing would do), with k = 64 distinct per token.

### Access locality (90% hot set given at 128 classes: i16 at 256 B/col, 2-bit at 34 B/col)

| Dist | Features | mean k | distinct cols touched | top-1% feature share | cols for 50% | cols for 90% | 90% hot set @128 cls (i16 / 2bit) |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 4K | 64.0 | 4096 (100.0%) | 1.0% | 2007 | 3668 | 0.90 / 0.12 MB |
| uniform | 16K | 64.0 | 16384 (100.0%) | 1.1% | 7863 | 14593 | 3.56 / 0.47 MB |
| uniform | 32K | 64.0 | 32768 (100.0%) | 1.2% | 15455 | 29049 | 7.09 / 0.94 MB |
| uniform | 64K | 64.0 | 65536 (100.0%) | 1.3% | 30130 | 57690 | 14.08 / 1.87 MB |
| uniform | 128K | 64.0 | 131072 (100.0%) | 1.4% | 58125 | 114142 | 27.87 / 3.70 MB |
| uniform | 256K | 64.0 | 262144 (100.0%) | 1.6% | 110212 | 224360 | 54.78 / 7.27 MB |
| text8 | 4K | 60.4 | 2264 (55.3%) | 7.1% | 642 | 1745 | 0.43 / 0.06 MB |
| text8 | 16K | 60.9 | 13755 (84.0%) | 14.4% | 2035 | 8733 | 2.13 / 0.28 MB |
| text8 | 32K | 60.8 | 22395 (68.3%) | 20.8% | 1990 | 11936 | 2.91 / 0.39 MB |
| text8 | 64K | 61.0 | 47292 (72.2%) | 26.2% | 3168 | 23694 | 5.78 / 0.77 MB |
| text8 | 128K | 61.0 | 78490 (59.9%) | 34.7% | 3423 | 34134 | 8.33 / 1.11 MB |
| text8 | 256K | 61.0 | 124946 (47.7%) | 45.0% | 3525 | 45545 | 11.12 / 1.48 MB |
| zipf | 4K | 64.0 | 4096 (100.0%) | 29.6% | 162 | 2156 | 0.53 / 0.07 MB |
| zipf | 16K | 64.0 | 16384 (100.0%) | 42.6% | 298 | 7336 | 1.79 / 0.24 MB |
| zipf | 32K | 64.0 | 32768 (100.0%) | 47.6% | 405 | 13511 | 3.30 / 0.44 MB |
| zipf | 64K | 64.0 | 65536 (100.0%) | 51.8% | 552 | 24806 | 6.06 / 0.80 MB |
| zipf | 128K | 64.0 | 130903 (99.9%) | 55.4% | 754 | 44964 | 10.98 / 1.46 MB |
| zipf | 256K | 64.0 | 254607 (97.1%) | 58.4% | 1035 | 80877 | 19.75 / 2.62 MB |

The real-text hot set is far smaller than uniform's. At 256K features, 90% of text8 accesses fall on 45.5K columns: 11.1 MB of i16, which fits in L3. Uniform needs 224K columns (54.8 MB). This is the mechanism that makes the i16 baseline fast on text.

## 5. Crossover curves (Compact2Bit128 speedup vs prefetched AVX2 ColMajor i16)

| Classes | Features | i16 MB | 2-bit MB | Uniform | **text8** | Zipf s=1 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 4K | 1 | 0.13 | 0.67× | 0.55× | 0.52× |
| 128 | 16K | 4 | 0.53 | 0.68× | 0.63× | 0.57× |
| 128 | 32K | 8 | 1.06 | 0.66× | 0.64× | 0.61× |
| 128 | 64K | 16 | 2.12 | 0.97× | 0.74× | 0.73× |
| 128 | 128K | 32 | 4.25 | **1.46×** | 0.95× | 0.97× |
| 128 | 256K | 64 | 8.50 | **2.17×** | 0.98× | 1.02× |
| 256 | 16K | 8 | 1.06 | 0.81× | 0.72× | 0.58× |
| 256 | 64K | 32 | 4.25 | **1.71×** | 0.87× | 0.94× |
| 256 | 128K | 64 | 8.50 | **2.58×** | 1.06× | 1.07× |
| 1024 | 16K | 32 | 4.25 | **1.71×** | 0.89× | 0.89× |
| 1024 | 32K | 64 | 8.50 | **2.14×** | 0.88× | 1.04× |
| 1024 | 64K | 128 | 17.0 | **1.97×** | **1.33×** | **1.21×** |

Bold = clears the ≥1.10× gate.

**Why it saturates around 1×.** Compact2Bit128 AVX2 is **compute-bound**. It costs 0.39–0.45 µs/tok per 128-class block at every size and in every distribution, and about 3.0–3.4 µs at ×8. Under Zipfian access, i16 never falls far enough off that floor: 128-class i16 on text8 only climbs from 0.23 to 0.44 µs between 1 MB and 64 MB. Under uniform access i16 reaches 0.91 µs at 64 MB, which is why the uniform curve looks good.

**How to move the floor (not done here: out of AVX2 scope or untested):**
- Use a single pass with all 16 ymm accumulators, or a pre-transposed i8-trit layout. Either avoids re-broadcasting and re-testing `pos`/`neg` twice per block.
- Use AVX-512 (`vpternlogd` / mask-register `vpaddd{k}` straight from the bitplanes, with no i8 widening). This box has it.
- Use VNNI `vpdpbusd`-style 4-trit dot steps.

Any of these could lower the floor below text8's 0.44 µs. Impact is TBD and needs a measurement.

## 6. Full timing tables (median / min / max µs per token, 7 timed repeats)

| Dist | Features | Classes | Scorer | Weights MB | median µs/tok | min | max | vs i16 AVX2 | parity (10K tok) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| uniform | 4K | 128 | ColMajor i16 AVX2+pf | 1.00 | 0.276 | 0.246 | 0.297 | 1.00x | PASS |
| uniform | 4K | 128 | Compact2Bit128 AVX2 | 0.13 | 0.412 | 0.404 | 0.466 | 0.67x | PASS |
| uniform | 4K | 128 | Compact128 base-3 AVX2 | 0.11 | 0.825 | 0.815 | 0.864 | 0.33x | PASS |
| uniform | 16K | 128 | ColMajor i16 AVX2+pf | 4.00 | 0.301 | 0.280 | 0.357 | 1.00x | PASS |
| uniform | 16K | 128 | Compact2Bit128 AVX2 | 0.53 | 0.443 | 0.400 | 0.559 | 0.68x | PASS |
| uniform | 16K | 128 | Compact128 base-3 AVX2 | 0.44 | 0.865 | 0.838 | 0.984 | 0.35x | PASS |
| uniform | 32K | 128 | ColMajor i16 AVX2+pf | 8.00 | 0.315 | 0.283 | 0.375 | 1.00x | PASS |
| uniform | 32K | 128 | Compact2Bit128 AVX2 | 1.06 | 0.477 | 0.402 | 0.577 | 0.66x | PASS |
| uniform | 32K | 128 | Compact128 base-3 AVX2 | 0.88 | 0.881 | 0.863 | 0.955 | 0.36x | PASS |
| uniform | 64K | 128 | ColMajor i16 AVX2+pf | 16.00 | 0.382 | 0.370 | 1.217 | 1.00x | PASS |
| uniform | 64K | 128 | Compact2Bit128 AVX2 | 2.12 | 0.394 | 0.392 | 0.514 | 0.97x | PASS |
| uniform | 64K | 128 | Compact128 base-3 AVX2 | 1.75 | 0.820 | 0.810 | 0.918 | 0.47x | PASS |
| uniform | 128K | 128 | ColMajor i16 AVX2+pf | 32.00 | 0.578 | 0.544 | 0.626 | 1.00x | PASS |
| uniform | 128K | 128 | Compact2Bit128 AVX2 | 4.25 | 0.395 | 0.394 | 0.398 | 1.46x | PASS |
| uniform | 128K | 128 | Compact128 base-3 AVX2 | 3.50 | 0.822 | 0.810 | 0.834 | 0.70x | PASS |
| uniform | 256K | 128 | ColMajor i16 AVX2+pf | 64.00 | 0.906 | 0.805 | 2.054 | 1.00x | PASS |
| uniform | 256K | 128 | Compact2Bit128 AVX2 | 8.50 | 0.418 | 0.402 | 0.566 | 2.17x | PASS |
| uniform | 256K | 128 | Compact128 base-3 AVX2 | 7.00 | 0.857 | 0.839 | 1.042 | 1.06x | PASS |
| uniform | 16K | 256 | ColMajor i16 AVX2+pf | 8.00 | 0.627 | 0.534 | 0.977 | 1.00x | PASS |
| uniform | 16K | 256 | Compact2Bit128 AVX2 | 1.06 | 0.774 | 0.742 | 0.843 | 0.81x | PASS |
| uniform | 16K | 256 | Compact128 base-3 AVX2 | 0.88 | 1.685 | 1.578 | 1.757 | 0.37x | PASS |
| uniform | 64K | 256 | ColMajor i16 AVX2+pf | 32.00 | 1.409 | 1.229 | 1.666 | 1.00x | PASS |
| uniform | 64K | 256 | Compact2Bit128 AVX2 | 4.25 | 0.822 | 0.764 | 0.906 | 1.71x | PASS |
| uniform | 64K | 256 | Compact128 base-3 AVX2 | 3.50 | 1.763 | 1.636 | 1.861 | 0.80x | PASS |
| uniform | 128K | 256 | ColMajor i16 AVX2+pf | 64.00 | 2.444 | 1.776 | 2.620 | 1.00x | PASS |
| uniform | 128K | 256 | Compact2Bit128 AVX2 | 8.50 | 0.948 | 0.834 | 1.020 | 2.58x | PASS |
| uniform | 128K | 256 | Compact128 base-3 AVX2 | 7.00 | 1.768 | 1.696 | 1.934 | 1.38x | PASS |
| uniform | 16K | 1024 | ColMajor i16 AVX2+pf | 32.00 | 5.503 | 3.481 | 6.783 | 1.00x | PASS |
| uniform | 16K | 1024 | Compact2Bit128 AVX2 | 4.25 | 3.213 | 3.018 | 3.427 | 1.71x | PASS |
| uniform | 16K | 1024 | Compact128 base-3 AVX2 | 3.50 | 6.981 | 6.550 | 7.226 | 0.79x | PASS |
| uniform | 32K | 1024 | ColMajor i16 AVX2+pf | 64.00 | 7.486 | 6.202 | 10.710 | 1.00x | PASS |
| uniform | 32K | 1024 | Compact2Bit128 AVX2 | 8.50 | 3.501 | 3.204 | 6.108 | 2.14x | PASS |
| uniform | 32K | 1024 | Compact128 base-3 AVX2 | 7.00 | 7.846 | 7.107 | 8.442 | 0.95x | PASS |
| uniform | 64K | 1024 | ColMajor i16 AVX2+pf | 128.00 | 9.047 | 7.380 | 12.531 | 1.00x | PASS |
| uniform | 64K | 1024 | Compact2Bit128 AVX2 | 17.00 | 4.584 | 3.749 | 5.511 | 1.97x | PASS |
| uniform | 64K | 1024 | Compact128 base-3 AVX2 | 14.00 | 8.334 | 7.898 | 9.207 | 1.09x | PASS |
| text8 | 4K | 128 | ColMajor i16 AVX2+pf | 1.00 | 0.230 | 0.229 | 0.318 | 1.00x | PASS |
| text8 | 4K | 128 | Compact2Bit128 AVX2 | 0.13 | 0.419 | 0.403 | 0.467 | 0.55x | PASS |
| text8 | 4K | 128 | Compact128 base-3 AVX2 | 0.11 | 0.896 | 0.866 | 0.960 | 0.26x | PASS |
| text8 | 16K | 128 | ColMajor i16 AVX2+pf | 4.00 | 0.261 | 0.257 | 0.266 | 1.00x | PASS |
| text8 | 16K | 128 | Compact2Bit128 AVX2 | 0.53 | 0.417 | 0.410 | 0.440 | 0.63x | PASS |
| text8 | 16K | 128 | Compact128 base-3 AVX2 | 0.44 | 0.882 | 0.866 | 0.961 | 0.30x | PASS |
| text8 | 32K | 128 | ColMajor i16 AVX2+pf | 8.00 | 0.267 | 0.263 | 0.330 | 1.00x | PASS |
| text8 | 32K | 128 | Compact2Bit128 AVX2 | 1.06 | 0.417 | 0.414 | 0.498 | 0.64x | PASS |
| text8 | 32K | 128 | Compact128 base-3 AVX2 | 0.88 | 0.887 | 0.876 | 1.069 | 0.30x | PASS |
| text8 | 64K | 128 | ColMajor i16 AVX2+pf | 16.00 | 0.325 | 0.307 | 0.404 | 1.00x | PASS |
| text8 | 64K | 128 | Compact2Bit128 AVX2 | 2.12 | 0.440 | 0.417 | 0.503 | 0.74x | PASS |
| text8 | 64K | 128 | Compact128 base-3 AVX2 | 1.75 | 0.909 | 0.885 | 0.990 | 0.36x | PASS |
| text8 | 128K | 128 | ColMajor i16 AVX2+pf | 32.00 | 0.411 | 0.359 | 0.449 | 1.00x | PASS |
| text8 | 128K | 128 | Compact2Bit128 AVX2 | 4.25 | 0.435 | 0.414 | 0.506 | 0.95x | PASS |
| text8 | 128K | 128 | Compact128 base-3 AVX2 | 3.50 | 0.915 | 0.871 | 0.949 | 0.45x | PASS |
| text8 | 256K | 128 | ColMajor i16 AVX2+pf | 64.00 | 0.443 | 0.419 | 0.495 | 1.00x | PASS |
| text8 | 256K | 128 | Compact2Bit128 AVX2 | 8.50 | 0.451 | 0.415 | 0.492 | 0.98x | PASS |
| text8 | 256K | 128 | Compact128 base-3 AVX2 | 7.00 | 0.899 | 0.870 | 0.944 | 0.49x | PASS |
| text8 | 16K | 256 | ColMajor i16 AVX2+pf | 8.00 | 0.573 | 0.519 | 0.651 | 1.00x | PASS |
| text8 | 16K | 256 | Compact2Bit128 AVX2 | 1.06 | 0.799 | 0.771 | 1.011 | 0.72x | PASS |
| text8 | 16K | 256 | Compact128 base-3 AVX2 | 0.88 | 1.727 | 1.670 | 1.822 | 0.33x | PASS |
| text8 | 64K | 256 | ColMajor i16 AVX2+pf | 32.00 | 0.788 | 0.729 | 0.878 | 1.00x | PASS |
| text8 | 64K | 256 | Compact2Bit128 AVX2 | 4.25 | 0.905 | 0.794 | 0.977 | 0.87x | PASS |
| text8 | 64K | 256 | Compact128 base-3 AVX2 | 3.50 | 1.785 | 1.696 | 1.802 | 0.44x | PASS |
| text8 | 128K | 256 | ColMajor i16 AVX2+pf | 64.00 | 0.919 | 0.886 | 1.016 | 1.00x | PASS |
| text8 | 128K | 256 | Compact2Bit128 AVX2 | 8.50 | 0.870 | 0.826 | 0.947 | 1.06x | PASS |
| text8 | 128K | 256 | Compact128 base-3 AVX2 | 7.00 | 1.794 | 1.743 | 1.916 | 0.51x | PASS |
| text8 | 16K | 1024 | ColMajor i16 AVX2+pf | 32.00 | 3.042 | 2.887 | 3.118 | 1.00x | PASS |
| text8 | 16K | 1024 | Compact2Bit128 AVX2 | 4.25 | 3.423 | 3.140 | 3.532 | 0.89x | PASS |
| text8 | 16K | 1024 | Compact128 base-3 AVX2 | 3.50 | 6.982 | 6.750 | 7.262 | 0.44x | PASS |
| text8 | 32K | 1024 | ColMajor i16 AVX2+pf | 64.00 | 2.646 | 2.373 | 3.539 | 1.00x | PASS |
| text8 | 32K | 1024 | Compact2Bit128 AVX2 | 8.50 | 3.001 | 2.806 | 3.737 | 0.88x | PASS |
| text8 | 32K | 1024 | Compact128 base-3 AVX2 | 7.00 | 6.606 | 6.323 | 6.794 | 0.40x | PASS |
| text8 | 64K | 1024 | ColMajor i16 AVX2+pf | 128.00 | 4.014 | 3.933 | 4.253 | 1.00x | PASS |
| text8 | 64K | 1024 | Compact2Bit128 AVX2 | 17.00 | 3.020 | 2.927 | 3.276 | 1.33x | PASS |
| text8 | 64K | 1024 | Compact128 base-3 AVX2 | 14.00 | 6.457 | 6.346 | 6.684 | 0.62x | PASS |
| zipf | 4K | 128 | ColMajor i16 AVX2+pf | 1.00 | 0.203 | 0.199 | 0.291 | 1.00x | PASS |
| zipf | 4K | 128 | Compact2Bit128 AVX2 | 0.13 | 0.393 | 0.385 | 0.462 | 0.52x | PASS |
| zipf | 4K | 128 | Compact128 base-3 AVX2 | 0.11 | 0.834 | 0.830 | 0.912 | 0.24x | PASS |
| zipf | 16K | 128 | ColMajor i16 AVX2+pf | 4.00 | 0.227 | 0.220 | 0.303 | 1.00x | PASS |
| zipf | 16K | 128 | Compact2Bit128 AVX2 | 0.53 | 0.397 | 0.387 | 0.406 | 0.57x | PASS |
| zipf | 16K | 128 | Compact128 base-3 AVX2 | 0.44 | 0.851 | 0.822 | 0.915 | 0.27x | PASS |
| zipf | 32K | 128 | ColMajor i16 AVX2+pf | 8.00 | 0.245 | 0.233 | 0.271 | 1.00x | PASS |
| zipf | 32K | 128 | Compact2Bit128 AVX2 | 1.06 | 0.400 | 0.395 | 0.467 | 0.61x | PASS |
| zipf | 32K | 128 | Compact128 base-3 AVX2 | 0.88 | 0.862 | 0.842 | 0.908 | 0.28x | PASS |
| zipf | 64K | 128 | ColMajor i16 AVX2+pf | 16.00 | 0.299 | 0.265 | 0.339 | 1.00x | PASS |
| zipf | 64K | 128 | Compact2Bit128 AVX2 | 2.12 | 0.409 | 0.394 | 0.449 | 0.73x | PASS |
| zipf | 64K | 128 | Compact128 base-3 AVX2 | 1.75 | 0.875 | 0.849 | 0.930 | 0.34x | PASS |
| zipf | 128K | 128 | ColMajor i16 AVX2+pf | 32.00 | 0.394 | 0.381 | 0.475 | 1.00x | PASS |
| zipf | 128K | 128 | Compact2Bit128 AVX2 | 4.25 | 0.405 | 0.400 | 0.473 | 0.97x | PASS |
| zipf | 128K | 128 | Compact128 base-3 AVX2 | 3.50 | 0.843 | 0.828 | 0.928 | 0.47x | PASS |
| zipf | 256K | 128 | ColMajor i16 AVX2+pf | 64.00 | 0.434 | 0.426 | 0.444 | 1.00x | PASS |
| zipf | 256K | 128 | Compact2Bit128 AVX2 | 8.50 | 0.426 | 0.423 | 0.430 | 1.02x | PASS |
| zipf | 256K | 128 | Compact128 base-3 AVX2 | 7.00 | 0.878 | 0.857 | 0.900 | 0.49x | PASS |
| zipf | 16K | 256 | ColMajor i16 AVX2+pf | 8.00 | 0.445 | 0.436 | 0.468 | 1.00x | PASS |
| zipf | 16K | 256 | Compact2Bit128 AVX2 | 1.06 | 0.772 | 0.749 | 0.832 | 0.58x | PASS |
| zipf | 16K | 256 | Compact128 base-3 AVX2 | 0.88 | 1.673 | 1.633 | 1.777 | 0.27x | PASS |
| zipf | 64K | 256 | ColMajor i16 AVX2+pf | 32.00 | 0.731 | 0.709 | 0.751 | 1.00x | PASS |
| zipf | 64K | 256 | Compact2Bit128 AVX2 | 4.25 | 0.775 | 0.768 | 0.876 | 0.94x | PASS |
| zipf | 64K | 256 | Compact128 base-3 AVX2 | 3.50 | 1.653 | 1.629 | 1.816 | 0.44x | PASS |
| zipf | 128K | 256 | ColMajor i16 AVX2+pf | 64.00 | 0.847 | 0.831 | 0.942 | 1.00x | PASS |
| zipf | 128K | 256 | Compact2Bit128 AVX2 | 8.50 | 0.792 | 0.780 | 0.876 | 1.07x | PASS |
| zipf | 128K | 256 | Compact128 base-3 AVX2 | 7.00 | 1.668 | 1.646 | 1.892 | 0.51x | PASS |
| zipf | 16K | 1024 | ColMajor i16 AVX2+pf | 32.00 | 2.619 | 2.542 | 2.656 | 1.00x | PASS |
| zipf | 16K | 1024 | Compact2Bit128 AVX2 | 4.25 | 2.948 | 2.883 | 3.010 | 0.89x | PASS |
| zipf | 16K | 1024 | Compact128 base-3 AVX2 | 3.50 | 6.507 | 6.413 | 6.655 | 0.40x | PASS |
| zipf | 32K | 1024 | ColMajor i16 AVX2+pf | 64.00 | 3.241 | 3.141 | 3.418 | 1.00x | PASS |
| zipf | 32K | 1024 | Compact2Bit128 AVX2 | 8.50 | 3.114 | 2.973 | 3.323 | 1.04x | PASS |
| zipf | 32K | 1024 | Compact128 base-3 AVX2 | 7.00 | 6.577 | 6.471 | 6.989 | 0.49x | PASS |
| zipf | 64K | 1024 | ColMajor i16 AVX2+pf | 128.00 | 3.744 | 3.644 | 3.802 | 1.00x | PASS |
| zipf | 64K | 1024 | Compact2Bit128 AVX2 | 17.00 | 3.083 | 3.015 | 3.336 | 1.21x | PASS |
| zipf | 64K | 1024 | Compact128 base-3 AVX2 | 14.00 | 6.559 | 6.470 | 6.644 | 0.57x | PASS |

`[PARSEABLE]` lines for every row are in the run log (`/tmp/zipf_full.log` on the VM; a copy of the tables is above).

## 7. Caveats

- **Single host type.** Zen 5 with 1 MB L2 per core and a 32 MB shared L3 is a big-cache part. An M3 Pro (Round 1 NEON) or a smaller-L3 client CPU will put the crossover at smaller working sets. These results do **not** carry the Round 1 NEON numbers over to x86. They also don't refute them: the NEON run used uniform access only.
- **Noisy uniform 1024-class i16 rows.** Min/max were 3.5–6.8 µs at 16K and 6.2–10.7 µs at 32K, from DRAM-bound streaming in a KVM guest. Medians are reported. The text8 and Zipf rows are tight (±5–10%).
- **Prefetch touch pass on 1024-class i16** issues 128 KB of prefetches per token, which is more than L1d (48 KB). It is still the same honest pattern used for the ternary kernels and for Round 1. A chunk-interleaved prefetch might speed up i16 slightly, which would make the bar *harder* to beat.
- **Synthetic weights.** Weights are random but quantized through the real codec. Timing does not depend on the weight values apart from the `scale == 0` skip, which is rare here.
