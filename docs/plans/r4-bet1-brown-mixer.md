# R4 Bet 1 — zero-multiply log-loss mixer + Brown-bit weightless LUTs + leaky ternary state

**Date:** 2026-11-29 · **Hardware:** boat.dev `bx_3btwttm7` (`default`: 4 vCPU / 8 GB, x86_64, Rust 1.97.1, `RUSTFLAGS="-C target-cpu=native"`). It is now **stopped**. Local ARM64 Mac (Rust 1.95) was used only for unit tests.
**Code:** `rust_bitai/src/bin/bench_bet1_brown_mixer.rs`. It is a single file, std only, and touches no other file. The final-run binary sha256 is `27d2cfe8…6a54df`. rustfmt was applied after the runs and changed whitespace only.
**Data:** `text8`, 100,000,000 B, sha256 `6e890197…51dca7` (verified on the VM).

| Split | Bytes | Scored bytes (after 128-B warm-up) | Use |
|---|---|---|---|
| Train | 0..10M | — | one streaming pass |
| Val | 90M..90.1M | 99,872 | the only split used for tuning |
| Test | 95M..95.1M | 99,872 | historical, R3 reference |
| Confirm | 96M..97M | 999,872 | fresh, never used for selection |

**Protocol:** prequential. At each boundary the model is reset to the post-train snapshot, warmed on 128 bytes without scoring, then each byte is scored *before* it is used for any update. Every binary decision on the Huffman path is predicted from the pre-byte state, and only then are all updates applied (unit-tested: §6).

## TL;DR

| Gate | Result | Verdict |
|---|---|---|
| **Stage 1:** shift-only ≤ 1.70 on test, ≤ 0.02 from real-mul, 0 `mul`/`imul` | test **1.7555** (misses 1.70 by 0.056). Δ vs real-mul **+0.0011** [+0.0006, +0.0016]. **0 mul instructions** in audited hot functions. (Confirm 1.6974.) | **PARTIAL.** The zero-multiply mixer costs only 0.001 BPB, but the absolute 1.70 bar on test is missed. |
| **Stage 2a:** beat frozen WB by ≥ 0.25 on confirm | best arm 2A: −0.2060 [−0.2153, −0.1967] | **FAIL** (0.206 < 0.25) |
| **Stage 2b:** beat online WB on confirm, CI > 0 | 2A: −0.1875 [−0.1963, −0.1787] | PASS |
| **Distributed-address credit:** 2A or 2B beats byte-matched 2C by ≥ 0.02 (Astra) / ≥ 0.05 (Fable) on confirm | 2A vs 2C-A: **−0.0123** [−0.0134, −0.0112]. This is real and the CI excludes 0, but it is below both bars. 2B vs 2C-B: **+0.0086** [+0.0080, +0.0091], i.e. the ternary arm is *worse*. | **KILL** for breakthrough credit. Brown codes give a small, real gain. Leaky ternary state is dead. |
| **vs lpaq1 at ≤ 10 MB** | 2A confirm 1.6799 vs lpaq1 `1` (9 MB nominal) 1.6940; test 1.7415 vs 1.7482 | 2A ≥ lpaq1 by 0.007–0.014 (aggregate only, no per-byte CI for lpaq1) |

**Bottom line.**
- A 100% multiply-free integer CM reaches **1.697 BPB** on fresh text8 (confirm) in 7.3 MB.
- It matches its real-multiply twin to **0.001 BPB**.
- It beats frozen order-5 WB by 0.19 and stock lpaq1 (6 MB setting) by 0.07.
- Learned distributed addresses (Brown bits) add **0.012 BPB** over spending the same bytes on bigger suffix tables. That is genuine information, but an order of magnitude short of "breakthrough".

## 1. Results (all arms ≤ 10,000,000 deployed bytes; sequential runs on 1 core each)

| Arm | Val | Test | **Confirm** | Deployed B | Train s | µs/byte (confirm) |
|---|---|---|---|---|---|---|
| lpaq1 `0` (6 MB nominal, RSS 8.7 MB) | 1.7492 | 1.8208 | 1.7664 | ~6.0 M | 3.5 (whole file) | — |
| lpaq1 `1` (9 MB nominal, **RSS 11.6 MB**) | 1.6793 | 1.7482 | 1.6940 | ~9.0 M | 3.6 (whole file) | — |
| Frozen order-5 Witten–Bell | 1.8710 | **1.9612** ✓ R3 | 1.8859 | 8,397,357 | 0.8 | 0.45 |
| Online byte WB (frozen + 267K-slot delta table) | 1.7891 | 1.8770 | 1.8674 | 9,999,999 | 0.8 | 3.92 |
| Online WB + exact-6 copy (4096 ring, age 17..=4096) | 1.7331 | 1.7982 | 1.7845 | 9,999,997 | 0.8 | 3.90 |
| **1A shift-only mixer (0 multiplies)** | 1.6777 | 1.7555 | **1.6974** | 7,281,632 | 3.8 | 0.367 |
| 1B real-multiply mixer (control) | 1.6771 | 1.7544 | 1.6964 | 7,281,632 | 2.5 | 0.243 |
| **2A Brown-bit LUTs + 1A mixer** | **1.6604** | **1.7415** | **1.6799** | 9,788,489 | 70.0 (Brown 64.5) | 0.513 |
| 2C-A byte-matched suffix control | 1.6732 | 1.7498 | 1.6921 | 9,780,192 (−0.085%) | 3.9 | 0.386 |
| 2B leaky ternary state + 1A mixer | 1.6824 | 1.7592 | 1.7009 | 9,378,824 | 5.7 | 0.562 |
| 2C-B byte-matched suffix control | 1.6732 | 1.7498 | 1.6923 | 9,378,784 (−0.0004%) | 4.4 | 0.452 |

- **Reproduction:** frozen WB matches R3 to 4 decimals, both val 1.8710 and test 1.9612 (366,058 contexts, 8,397,343 table bytes).
- **lpaq1 measurement:** held-out bits = `(|lpaq(train+slice)| − |lpaq(train+slice[:128])|)·8 / N_scored`, which uses the same 128-byte warm-up. Decompress round-trip was verified. lpaq1 `1`'s *process* RSS is 11.6 MB (tables 9 MB + code/stack), so it is over the 10 MB cap by RSS, though not by tables. lpaq1 `0` is strictly under. Option `2` (15 MB) was not run.
- **Peak training RSS** is 193 MB for every Rust arm. It is dominated by the 100 MB symbol array of the full corpus and is far below 2 GiB.
- **Timing:** batch-1 means one byte at a time, single thread, measured over the 999,872 confirm bytes in a sequential run.
  - Shift-only 1A is **1.5× slower** than real-mul 1B (0.367 vs 0.243 µs/B). On x86 a 3-term CSD loop (lzcnt + 3 variable shifts per weight) costs more than one `imul`. Zero-multiply is a hardware-cost win only on targets without fast multipliers.
  - The online WB arms are slow (~4 µs/B) because they probe the delta table 27× per order. The implementation is unoptimised; this is not intrinsic to WB.

## 2. Paired block CIs (mean(A−B), negative = A better; 95% t-interval and 2000-resample block bootstrap)

| Slice | A vs B | Δ | t95 (500-B blocks) | boot95 (500) | boot95 (4096) |
|---|---|---|---|---|---|
| test | 1A vs 1B | +0.0011 | [+0.0006, +0.0016] | [+0.0007, +0.0016] | [+0.0005, +0.0017] |
| confirm | 1A vs 1B | +0.0010 | [+0.0009, +0.0011] | [+0.0009, +0.0011] | [+0.0008, +0.0012] |
| test | 2A vs 2C-A | −0.0084 | [−0.0104, −0.0064] | [−0.0103, −0.0064] | [−0.0109, −0.0053] |
| **confirm** | **2A vs 2C-A** | **−0.0123** | [−0.0130, −0.0116] | [−0.0130, −0.0116] | [−0.0134, −0.0112] |
| test | 2B vs 2C-B | +0.0093 | [+0.0076, +0.0111] | [+0.0076, +0.0109] | [+0.0075, +0.0110] |
| **confirm** | **2B vs 2C-B** | **+0.0086** | [+0.0081, +0.0090] | [+0.0082, +0.0090] | [+0.0080, +0.0091] |
| confirm | 2A vs 1A | −0.0175 | [−0.0182, −0.0168] | [−0.0182, −0.0169] | [−0.0187, −0.0164] |
| confirm | 2C-A vs 1A (+2.5 MB of suffix tables) | −0.0052 | [−0.0055, −0.0050] | [−0.0055, −0.0050] | [−0.0055, −0.0049] |
| confirm | 2A vs frozen WB | −0.2060 | [−0.2153, −0.1967] | [−0.2149, −0.1964] | [−0.2240, −0.1887] |
| confirm | 2A vs online WB | −0.1875 | [−0.1963, −0.1787] | [−0.1960, −0.1784] | [−0.2053, −0.1700] |
| confirm | 2A vs WB + copy | −0.1046 | [−0.1103, −0.0990] | [−0.1100, −0.0988] | [−0.1155, −0.0936] |
| confirm | 1A vs frozen WB | −0.1885 | [−0.1980, −0.1790] | [−0.1977, −0.1786] | [−0.2074, −0.1705] |
| confirm | 1A vs online WB | −0.1700 | [−0.1790, −0.1610] | [−0.1784, −0.1608] | [−0.1884, −0.1524] |
| confirm | online WB vs frozen WB | −0.0185 | [−0.0212, −0.0159] | [−0.0213, −0.0160] | [−0.0246, −0.0127] |
| confirm | WB + copy vs online WB | −0.0828 | [−0.0875, −0.0782] | [−0.0873, −0.0782] | [−0.0921, −0.0749] |
| test | 1A vs frozen WB | −0.2062 | [−0.2381, −0.1743] | [−0.2408, −0.1749] | [−0.2697, −0.1580] |
| test | 2A vs frozen WB | −0.2202 | [−0.2519, −0.1886] | [−0.2543, −0.1894] | [−0.2824, −0.1729] |

The verdicts do not change between 500- and 4096-byte blocks. The full table, which also has the val rows, is reproducible with `CI_PAIRS=... bench_bet1_brown_mixer --ci /tmp/r4f`.

**Memory vs representation.** On confirm, 2.5 MB of extra suffix tables buys 0.0052 BPB (2C-A vs 1A), while the same 2.5 MB spent as Brown-addressed LUTs buys 0.0175 (2A vs 1A). Learned addresses use those bytes 3.4× better than suffix tables do. The absolute gain is still small, because the word-hash experts already cover most of what Brown classes add.

## 3. Zero-multiply assembly audit (Arm 1A)

Command, on the VM with a separate target dir (v0 mangling so the `Cm<false>` and `Cm<true>` monomorphs are distinguishable):

```bash
RUSTFLAGS="-C target-cpu=native -C symbol-mangling-version=v0" \
  cargo build --release --bin bench_bet1_brown_mixer --target-dir /tmp/audit
objdump -d --no-show-raw-insn -C /tmp/audit/release/bench_bet1_brown_mixer > dis.txt
# per function: awk-extract the body of '<...Cm<false>>::predict_bit>:' etc., then
grep -cE '\b(i?mul[a-z]*|mulx|vpmul[a-z]*|pmul[a-z]*)\b' predict_bit.false.s
```

| Function (`#[inline(never)]`) | Shift-only `Cm<false>`: lines / mul-family instrs | Real-mul `Cm<true>`: mul-family instrs |
|---|---|---|
| `predict_bit` (hash→index, 15 counter lookups, stretch LUT, match inputs, ternary readout, CSD dot, squash) | 560 / **0** | 5 (`imul`×3, `vpmuldq`×2) |
| `update_bit` (counter shift updates, match statemaps, CSD error·input, remainder tracking, ternary readout update) | 513 / **0** | 2 (`imul`, `vpmuldq`) |
| `byte_update` (match/ring, word hash, Brown lookup, leaky ternary, all context hashes) | 706 / **0** | identical code, folded into the `false` copy |

- Every `call` inside the three shift-only bodies goes to one GOT slot. It resolves to `core::panicking::panic_bounds_check` (a cold bounds-check path; verified with `objdump -R` + `nm`).
- The `Cm<true>` rows are the positive control: they show the grep does detect multiplies.
- The audited binary was built from the same source as the run binary; only the symbol mangling differs.

**Design points that keep LLVM honest:**
- `mix()` uses xorshift + rotate + add-constant and never `x + (x<<k)`, which InstCombine canonicalises to `mul`.
- `NIN = 16` and node/set strides are powers of two, so indexing compiles to shifts.
- The APM bucket count is 32, not 33.

## 4. What each arm is

**Shared engine (Stage 1).**
- **Alphabet:** a fixed Huffman tree over the 27 symbols from train frequencies (avg depth **4.144** bits/byte, 26 internal nodes).
- **Experts:** 8 direct-mapped `u16` counter tables. Each slot holds a 12-bit P(1) and a 4-bit count; the update rate is the shift `RATE[n]`, with limit 4 when n=15. A 1-quantum minimum step stops counters stalling near 0/1.
  - **Contexts:** order 1–6 symbol contexts, current-word hash, current+previous-word hash.
  - **Indexing:** a shift/xor hash of the context, XORed with a per-node random salt.
  - **Match experts:** two exact-6 and exact-8 match models (4096-byte ring, candidate age 17..=4096, verified byte-exact). Their input comes from a small statemap indexed by (length bucket, expected bit).
- **Inputs:** bias, 8 counters and 2 match inputs, all stretch()ed to 12-bit fixed-point logits via LUT.
- **Mixer weight sets:** 2048, selected by (node, previous symbol, match-active).
- **1A combine:** `Σ sign(w)·(x<<a₁ + x<<a₂ + x<<a₃)` over the top-3 set bits of |w| (truncated CSD, ≤ 12.5% relative error).
- **1A update:** `err = (bit<<12) − p_mix` is quantised to its top-2 power-of-two terms, so Δw = `±(x<<e₁ + x<<e₂) >> 14`. The bits shifted off are kept in a per-weight remainder register.
- **1B:** identical, but with `w·x` and `x·err`, including the same remainder tracking.
- **Hyper-parameters:** lr shift 14, counter limit 4 and 3 CSD terms were chosen on **val** from 54 1A configs; 1B got the same choice and is val-optimal there too. The val sweep turned off an APM/SSE stage, which did not help (+0.002).

**2A — Brown-bit learned-address LUTs.**
- **Vocabulary:** the top **8192** words of train (89.47% token coverage). OOV is clustered as one pseudo-word.
- **Clustering:** windowed Brown clustering with K=128 active clusters (Liang-style, exact MI-loss merges, then K→1). It takes 64.5 s; final class-bigram MI at K is 1.149 bits.
- **Codes:** MSB-first merge-tree path codes ≤ 32 bits.
- **Deployment:** a 16,384-slot open-addressed word→code table (147,461 B, counted).
- **Five weightless LUT experts:** `(B₆(w₋₁), cur-word)`, `(B₄(w₋₁), B₄(w₋₂), last-2-syms)`, `(B₁₀(w₋₁), cur-word)`, `(B₈(w₋₁), B₆(w₋₂), last-2-syms)`, and the layer-2 stream `(B₄(w₋₃), B₄(w₋₂), B₄(w₋₁), cur-word)`. They use 4× 2¹⁸ + 2¹⁷ slots and feed the same zero-multiply mixer.
- **Selection:** vw ∈ {4096, 8192}, K ∈ {64, 128} and two expert variants were chosen on val. Spread was 1.6604–1.6639; every variant beat 2C-A (1.6732) on val.

**2B — leaky ternary state.**
- **State:** 32 accumulators driven by a seeded 27×32 ternary symbol table. The update is `h += (u−h+r)>>k` with remainder r and k cycling {1, 3, 5, 7}, thresholded at `4096>>(1+k/2)` to {−1, 0, +1}.
- **Experts:**
  - (a) a 32-trit signature LUT (2¹⁹ slots)
  - (b) a 16-trit signature × last-symbol LUT (2¹⁹ slots)
  - (c) a per-node add/subtract-only readout, updated with the 2-term-quantised error
- **Selection:** readout shift {2, 4, 6} on val; every value lost to its control.

**2C-A / 2C-B.** Same as 1A, but suffix/word tables are doubled greedily until the bytes match 2A/2B. The result is O(1)13 O(2)18 O(4)21 for 2C-A and O(4)21 for 2C-B, which land within 0.085% and 0.0004% of their targets (unit-tested ≤ 1%). The greedy put the bytes into O(4) and O(2), not O(5)/O(6), which shows the base table split is already near a local optimum.

**Deployed-bytes breakdown (2A, 9,788,489 B total):**
- O1 8,192
- O2 131,072
- O3 524,288
- O4 2,097,152
- O5 1,048,576
- O6 1,048,576
- W 1,048,576
- Wp 1,048,576
- B1–B4 524,288 each
- B5 262,144
- mixer weights + remainders 262,144
- Brown word→code table 147,461
- match (ring + 2 tables + statemaps) 37,120
- ternary scratch 4,480
- stretch/squash LUTs 16,384
- salts, node-bit map, Huffman, scratch and scalars: the rest

`deployed_bytes()` sums every allocation, and `report()` asserts `≤ 10,000,000` before any eval.

## 5. Interpretation

1. **Multiplies are not where CM accuracy lives.** Truncated 3-term CSD weights plus a 2-term power-of-two error give 0.001 BPB of loss against exact integer multiplies, and the gap is consistent across val, test and confirm. Any future "multiplier-free" hardware story for this family is accuracy-safe. It is not speed-positive on x86 (1.5× slower).
2. **The Stage-1 absolute bar missed because of the counters, not the mixer.** 1A and 1B both sit at 1.755 on test. lpaq1 at 9 MB (bit-history state machines, nibble-bucketed hashed slots with checksums, 2 APMs) is 1.748. Our counters are direct-mapped 16-bit slots with no collision detection. On this test slice the 1.70 bar needs a better *counter* model, not a better mixer. The 1-MB confirm slice is easier: 1A reaches 1.6974 there.
3. **Brown bits are real information, but small.** On confirm, the −0.0123 over a byte-matched control is tight (CI half-width 0.0007–0.0011) and holds on test. Using the same bytes 3.4× more efficiently than extra suffix tables is the only positive "representation = address" signal in this round. It is 40% of Astra's credit bar and 25% of Fable's.
4. **Leaky ternary state is noise to the mixer.** A random-projection multi-timescale state only re-encodes the recent symbols, which the order-1..6 contexts already see exactly. It loses 0.0086 BPB against the same bytes in suffix tables.

## 6. Unit tests (8/8 pass on x86_64 VM and ARM64 Mac: `cargo test --release --bin bench_bet1_brown_mixer`)

- `huffman_round_trip_and_kraft`: every symbol decodes back, the Kraft sum is exactly 1, and more frequent symbols never get longer codes.
- `csd_equals_multiply_when_exact_and_close_otherwise`:
  - `csd_mul(w, x, 32) == w·x` for random values
  - it is exact for |w| with ≤ 3 set bits
  - 3-term error is ≤ 12.5%
- `lut_sanity`: squash(0) = 0.5, and the stretch/squash round trip is within 8/4096.
- `probabilities_normalise_and_scoring_is_prequential`: for 1A, 1B, 2B and 2A (Brown on synthetic text), the full 27-symbol distribution from the pre-byte state sums to 1 (±1e-9). The scored loss equals −log2 of that distribution at the true symbol, so no update leaks into the byte's own score. Deployed bytes stay ≤ cap.
- `prequential_no_future_leakage`: corrupting bytes after position t leaves every loss ≤ t bit-identical, for both the CM and the online WB + copy.
- `witten_bell_normalises_online_and_frozen`: Σp = 1 after online delta updates.
- `brown_recovers_synthetic_classes`: in a D-N-V grammar, words of the same class share a longer code prefix than words of different classes.
  - The test uses K ≥ vocab. With K equal to the class count, the windowed phase can merge a D singleton (incoming counts only) with a V singleton (outgoing counts only) at exactly 0 MI loss, which ties with the correct merge.
  - That is a known degenerate case of windowed Brown on role-disjoint toy data, not of the merge math.
- `byte_matched_control_within_one_percent`: 2C-A and 2C-B are within 1% of 2A and 2B, and all are ≤ 10 MB.

## 7. Honesty notes

- **Selection was on val only.** The batch-1 and batch-2 runs at *initial defaults* printed test and confirm numbers before tuning (e.g. 1A test 1.8147, 2A confirm 1.7423 vs 2C-A 1.7414). Those numbers were seen, but no choice was made from them. The engine change that followed (order-1 mixer sets, limit 4) was picked from val.
- **Brown at initial defaults** (node-only mixer sets) was +0.0009 *worse* than its control on confirm. The Brown gain only appears with the stronger order-1-selected mixer, so the 2A result depends on the engine.
- **lpaq1 has no per-byte losses**, so it has no paired CI. lpaq1 `1` exceeds the cap by RSS (11.6 MB); lpaq1 `0` is under it.
- **Prequential granularity:** the CM scores every bit of a byte from the pre-byte state, which is stricter than PAQ's usual intra-byte updating. This costs a little BPB against standard PAQ practice, equally for all CM arms.
- **Not done:** a 64-dim ternary variant, the 2A+2B combination, lpaq1 option 2, and bit-history state machines.

## 8. Repro

```bash
cargo build --release --bin bench_bet1_brown_mixer   # RUSTFLAGS="-C target-cpu=native"
B=target/release/bench_bet1_brown_mixer; O=/tmp/r4f
for a in wb-frozen wb-online wb-copy 1a 1b 2b 2c-a 2c-b; do $B --text8 /tmp/text8 --out $O --arm $a; done
$B --text8 /tmp/text8 --out $O --arm 2a --vw 8192 --k 128 --bvar 1
CI_PAIRS="1a,1b;2a,2c-a;2b,2c-b;2a,wb-frozen;2a,wb-online" $B --ci $O
# lpaq1: g++ -O2 lpaq1.cpp; ./lpaq1 {0|1} train+slice; size(train+slice) - size(train+slice[:128])
```

## 9. Recommendation

- **Keep the shift-only mixer.** It is a free substitution at 0.001 BPB.
- **Kill leaky ternary state.**
- **Brown bits:** keep them as a cheap +0.012 BPB expert, but do not frame them as a breakthrough.
- **Next step for absolute BPB:** the counter substrate. That means checksummed bucketed slots plus bit-history states, which is where lpaq's edge lies, and all of it can stay zero-multiply. After that, re-test whether Brown's margin over byte-matched suffix tables grows or shrinks once the collisions are gone.
