# Opus Agent 2 — Packed Ternary Storage + AArch64 NEON Kernels (2026-11-28)

Files touched: `rust_bitai/src/int_wht.rs`, `rust_bitai/src/binary_ngram_perceptron.rs`,
`rust_bitai/src/bin/bench_kernels.rs` (new), this report. `main.rs`, `binary_ternary_dfa.rs`,
`Cargo.toml` were not edited, and they compile unchanged.

Hardware: Apple M3 Pro, rustc 1.95.0, `-C target-cpu=native` (from `.cargo/config.toml`).

## 1. What changed

### Storage (`int_wht.rs`)
- `TernaryG128ColumnMatrix.blocks` is now a `BlockStorage` enum. Each mode stores only the blocks it uses:
  | Variant | Modes | `size_of` per feature |
  |---|---|---:|
  | `Single(Vec<TernaryG128Block>)` | `Compact128` | **28 B** |
  | `Dual(Vec<[TernaryG128Block; 2]>)` | `None`, `Block128`, `RandFull256`, `CompactResidual128` | 56 B |
  | `Bits(Vec<TernaryBitsBlock>)` | `Compact2Bit128` (new) | **34 B** |
  | `BitsDual(Vec<[TernaryBitsBlock; 2]>)` | `Compact2BitRes128` (new) | 68 B |
- Before this change, `Compact128` allocated 56 B per feature while `memory_bytes()` reported 28 B. The two numbers now match.
- `TernaryBitsBlock` = `i16 scale + [u8;16] pos + [u8;16] neg` (align 2, so exactly 34 B; `[u64;2]` would pad to 40 B).
  Trit `i` is stored in byte `i%16`, bit `i/16`. With that layout, `vtstq_u8(plane, dup(1<<r))` gives trits `16r..16r+16` in natural lane order, with no table lookups.
- The 2-bit modes reuse the same quantizer as their base-3 counterparts. Their scores are **identical** to base-3 (there is a test for this). Only the layout differs.
- Every `Compact*` constructor now has `assert!(compact_classes.len() <= 128)`, and every mode asserts class ids `< 256`.
  **Behavior change:** a corpus with more than 128 unique bytes now panics. The old code used `.take(128)` and silently dropped those classes.
- New `allocated_bytes()` (heap capacity of blocks + `compact_classes`) on both matrices, next to `memory_bytes()` (packed weights only).
- `#[derive(Clone)]` on the matrices. In `train_with_qat`, the QAT best-checkpoint code is now `Option<TernaryG128ColumnMatrix>` with `.clone()`, replacing three hand-built struct literals. I added `#[allow(dead_code)]` to the two existing unused `quantize_ternary_g128*` methods, so `binary_ngram_perceptron.rs` has zero warnings. The crate total went from 19 to 18 warnings; none are in my files.

### NEON kernels (`#[cfg(target_arch = "aarch64")] pub mod neon`)
- **`ColMajorI16Matrix::score_sparse_into`** now runs on NEON: `vld1q_s16` + `vaddw_s16`/`vaddw_high_s16`, in 64-class chunks so 16 `int32x4` accumulators stay in registers, with a scalar tail. `score_sparse_scalar` keeps the old loop as the reference.
- **Ternary compact modes**: all active columns are accumulated in the transform domain into `i32` (two 64-lane passes of 16 accumulators each), followed by **one NEON inverse WHT-128** per token (`vuzp`/`vzip` for h=1,2, then whole-vector `vaddq_s32`/`vsubq_s32` butterflies).
  - Base-3 (28/56 B): an 8-byte-wide LUT does one `u64` store per packed byte (5 trits), then `vld1q_s8`, then `vmovl_s8` + `vmlal_n_s16`.
  - 2-bitplane (34/68 B): `vtstq_u8` ×2 + `vsubq_s8` gives the trits with **no LUT**, then the same widening multiply-accumulate.
- **Prefetch "touch" pass**: before compute, the kernel does one `read_volatile` per 64 B line of each active column, so all cache misses overlap. Stable Rust has no aarch64 `_prefetch`. This is applied to **both** NEON i16 and NEON ternary, so the comparison stays fair. It took NEON i16 at 64K×128 from about 2.2 to about 1.3 µs/tok, which made the i16 bar *harder* to beat.
- **Correction to the spec's overflow bound.** The spec says "≤256 active × 32767 fits i32", but that ignores the ×128 gain of the WHT. The exact bound is `|out| ≤ 128 · k · n_blocks · 32768`. So i32 is exact only for **k ≤ 511 (single block)** and **k ≤ 255 (residual)**. These are `MAX_K_I32_SINGLE` / `MAX_K_I32_RESIDUAL`. Above them, the code falls back to the i64 scalar path. The bound uses |i16::MIN| because `scale` is a public field and could be negative.
- `None`/`Block128`/`RandFull256` still use the scalar path, which is unchanged.

## 2. Unit-test verification

`CARGO_TARGET_DIR=/tmp/bitai_target_agent2 cargo test --release` (verbatim):

```
     Running unittests src/main.rs (/tmp/bitai_target_agent2/release/deps/rust_bitai-57578261ae87a47f)
test int_wht::tests::test_compact_residual_128_beats_single_and_rand256_at_equal_56b ... ok
test int_wht::tests::test_compact_rejects_more_than_128_classes - should panic ... ok
test int_wht::tests::test_tail_trits_byte25 ... ok
test int_wht::tests::test_trit_pack_unpack_all_243 ... ok
test int_wht::tests::test_wht_orthogonality_dot_product ... ok
test int_wht::tests::test_neon_wht128_matches_scalar ... ok
test int_wht::tests::test_wht_self_inverse_128 ... ok
test stats::tests::masked_topk_ignores_unseen ... ok
test ngram_baseline::tests::test_bigram_basic ... ok
test stats::tests::block_ci_wider_for_autocorrelated ... ok
test stats::tests::run_lengths_basic ... ok
test ngram_baseline::tests::test_trigram_backoff ... ok
test int_wht::tests::test_2bit_matches_base3_exactly ... ok
test int_wht::tests::test_physical_sizes ... ok
test int_wht::tests::test_colmajor_neon_scalar_parity ... ok
test int_wht::tests::test_neon_scalar_parity_extremes ... ok
test int_wht::tests::test_neon_scalar_parity_randomized_10k ... ok
test result: ok. 17 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.79s
```
(The `bench_kernels` test binary re-runs the same 12 `int_wht` tests: 12 passed.)

What each test covers (every comparison is over **all 256 scores**):
- `randomized_10k`: 4 compact modes × 4 class-set sizes (1/65/127/128, shuffled ids) × 2600 sparse sets with k ∈ 1..=128. That is 41,600 NEON-vs-i64-scalar comparisons. Weights include `i16::MAX`, `i16::MIN+1`, and zeros.
- `extremes`: hand-built blocks with scales `{i16::MAX, i16::MIN, -1, 1, 0, -12345}`, all-±1 / all-0 / tail-only patterns. It includes the worst case (same `i16::MIN`, all-+1 column repeated exactly k=511 / 255 times, plus k+1 to exercise the fallback) and an all-zero matrix.
- `tail_trits_byte25`: trits 125–127 (the last 3 trits in the 26th byte), base-3 vs bitplane.
- `neon_wht128_matches_scalar`: 1000 random vectors vs `wht_inplace_i32`.
- `colmajor_neon_scalar_parity`: nc ∈ {1,7,8,9,63,64,65,128,200,256}, k ≤ 256, with `i16::MIN/MAX`.
- `physical_sizes`: `size_of` = 28/56/34/68. `memory_bytes == n·{28,56,34,68}`; `allocated_bytes == memory + |classes|·8`.
- `2bit_matches_base3_exactly`: the 2-bit and base-3 modes give bit-identical scores and the same sparsity.

## 3. Microbenchmark (`src/bin/bench_kernels.rs`)

Command: `CARGO_TARGET_DIR=/tmp/bitai_target_agent2 cargo run --release --bin bench_kernels`
(100,000 predictions, 2 warmups, 7 interleaved timed repeats, `black_box` checksum. Parity is checked NEON vs scalar on the first 2000 tokens of each scorer. Weights are uniform in [-127,127] with about 25% zeros, and active features are drawn uniformly at random.)

> **PROVISIONAL:** this ran while two other agents were active (load average 5.8–6.4). The min–max spreads are wide. Re-run solo before citing these numbers:
> `cd rust_bitai && CARGO_TARGET_DIR=/tmp/bitai_target_agent2 cargo run --release --bin bench_kernels`
>
> For **256 classes**, the compact codecs (at most 128 WHT slots) use **two class-disjoint compact matrices** (classes 0..128 and 128..256) whose scores are merged. So per-feature bytes double (56/112/68/136). Timings include the 128-entry merge.

### L2-resident: 4,096 features × 65 classes, k=40
| Scorer | B/feat | Weights MB | Alloc MB | median µs/tok | min | max | vs NEON i16 | parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ColMajor i16 (scalar) | 130 | 0.51 | 0.51 | 0.360 | 0.351 | 0.397 | 0.64x | PASS |
| **ColMajor i16 (NEON)** | 130 | 0.51 | 0.51 | **0.229** | 0.216 | 0.240 | 1.00x | PASS |
| Compact128 base-3 (NEON) | 28 | 0.11 | 0.11 | 0.415 | 0.399 | 0.452 | 0.55x | PASS |
| CompactRes128 base-3 (NEON) | 56 | 0.22 | 0.22 | 1.023 | 0.963 | 1.093 | 0.22x | PASS |
| Compact2Bit128 (NEON) | 34 | 0.13 | 0.13 | 0.360 | 0.337 | 0.390 | 0.64x | PASS |
| Compact2BitRes128 (NEON) | 68 | 0.27 | 0.27 | 0.587 | 0.536 | 0.618 | 0.39x | PASS |
| Compact128 base-3 (scalar i64) | 28 | 0.11 | 0.11 | 2.166 | 1.980 | 2.293 | 0.11x | PASS |

### Cache-pressured: 65,536 features × 128 classes, k=64
| Scorer | B/feat | Weights MB | Alloc MB | median µs/tok | min | max | vs NEON i16 | parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ColMajor i16 (scalar) | 256 | 16.00 | 16.00 | 9.435 | 9.143 | 10.091 | 0.14x | PASS |
| **ColMajor i16 (NEON)** | 256 | 16.00 | 16.00 | **1.344** | 1.284 | 1.607 | 1.00x | PASS |
| Compact128 base-3 (NEON) | 28 | 1.75 | 1.75 | 0.733 | 0.676 | 0.951 | **1.83x** | PASS |
| CompactRes128 base-3 (NEON) | 56 | 3.50 | 3.50 | 1.928 | 1.796 | 2.282 | 0.70x | PASS |
| Compact2Bit128 (NEON) | 34 | 2.12 | 2.13 | 0.678 | 0.586 | 0.941 | **1.98x** | PASS |
| Compact2BitRes128 (NEON) | 68 | 4.25 | 4.25 | 1.251 | 1.179 | 1.412 | 1.07x | PASS |
| Compact128 base-3 (scalar i64) | 28 | 1.75 | 1.75 | 6.813 | 6.522 | 7.747 | 0.20x | PASS |

### Cache-pressured: 65,536 features × 256 classes, k=64
| Scorer | B/feat | Weights MB | Alloc MB | median µs/tok | min | max | vs NEON i16 | parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ColMajor i16 (scalar) | 512 | 32.00 | 32.00 | 11.458 | 9.781 | 12.242 | 0.23x | PASS |
| **ColMajor i16 (NEON)** | 512 | 32.00 | 32.00 | **2.648** | 2.342 | 2.998 | 1.00x | PASS |
| Compact128 base-3 ×2 (NEON) | 56 | 3.50 | 3.50 | 1.732 | 1.472 | 1.950 | **1.53x** | PASS |
| CompactRes128 base-3 ×2 (NEON) | 112 | 7.00 | 7.00 | 3.865 | 3.614 | 4.122 | 0.69x | PASS |
| Compact2Bit128 ×2 (NEON) | 68 | 4.25 | 4.25 | 1.561 | 1.176 | 1.876 | **1.70x** | PASS |
| Compact2BitRes128 ×2 (NEON) | 136 | 8.50 | 8.50 | 2.764 | 2.484 | 3.022 | 0.96x | PASS |
| Compact128 base-3 ×2 (scalar i64) | 56 | 3.50 | 3.50 | 19.461 | 13.661 | 19.757 | 0.14x | PASS |

The scalar i16 row has no touch-prefetch pass; it is the old loop unchanged. That is why it is about 7× slower at 64K: its misses are serialized. Always compare against the NEON i16 row.

## 4. Verdict on the Fable / Astra speed gate (≥1.10× faster than NEON ColMajor i16 at 64K)

| Codec | 64K×128 | 64K×256 | Gate |
|---|---:|---:|---|
| Compact128 base-3 (28 B) | 1.83× | 1.53× | **PASS** |
| Compact2Bit128 (34 B) | 1.98× | 1.70× | **PASS** (fastest; LUT-free) |
| Compact2BitRes128 (68 B) | 1.07× | 0.96× | **KILL** (break-even; below the 1.10× gate) |
| CompactRes128 base-3 (56 B) | 0.70× | 0.69× | **KILL** |

- **L2-resident 4K×65:** every ternary codec is *slower* than NEON i16 (0.22–0.64×). There, the result is a **memory-only compression win** (4.6× smaller at 28 B vs 130 B), not a speed win. With a small table and only 65 classes, i16 does about 9 vector loads and 18 `vaddw` per column. Ternary pays for 128 lanes of trit decode plus widening multiply-accumulate, regardless of how many classes are live.
- **Cache-pressured 64K:** the single-block codecs move 9–15× fewer bytes and win by 1.5–2.0×. This is consistent with Fable's hypothesis. The residual codecs double the decode work per column and lose, or break even.
- **Base-3 vs 2-bitplane:** base-3 LUT unpack is a modest bottleneck. 2-bitplane is about 8–15% faster for single blocks and 1.4–2× faster for residual, at a cost of 6 B/feature (+21%) versus base-3.
- **Recommendation:** if the speed gate matters at large feature counts, ship `Compact2Bit128` (34 B, 1.7–2.0×). Keep base-3 `Compact128` when bytes matter most (28 B, 1.5–1.8×). Residual codecs earn their place only on accuracy: they are not a speed path.

## 5. Caveats and what was not done
- The numbers are provisional because of the shared machine (see above). The rankings were stable across 4 runs; absolute µs moved by ±20%.
- The `None`/`Block128`/`RandFull256` modes have no NEON kernels; they still use the scalar path.
- I tried only the LUT-scatter approach for base-3 decode. A vectorized base-3 divide (multiply by 171, shift right 9, in a permuted lane order with a single un-permute before the WHT) is untested and might close the gap with 2-bit.
- Adding `src/bin/` gives the package two binaries, so a plain `cargo run` (with no `--bin`) is now ambiguous. Use `./target/release/rust_bitai` or `cargo run --bin rust_bitai`. I could not add `default-run` because `Cargo.toml` was off-limits.
- The model-level accuracy and timing paths in `main.rs` now pick up NEON automatically, through `score_sparse_into` on aarch64. I did not re-run those end-to-end benchmarks.
