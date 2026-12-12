# R3 Path 1 — text8 classical baseline + cap-selection ablation (verified)

**Date:** 2026-11-29 · **Hardware:** boat.dev `bx_uxbwjgej` (xlarge, 16 dedicated AMD EPYC cores, 1 thread/core, 32 GB, x86_64, Rust 1.97.1). The Mac had zero Rust load. The VM is now stopped.
**Binary:** one frozen build, `rb_frozen`, sha256 `4c5032b8720443096de69e01f351b34bbbdd976c44ada22e1f21a5d3cfc52c81`. Every arm used it.
**Data:** `text8` sha256 `6e890197…51dca7` (verified, 100,000,000 B). Train `0..10M`, val `90M..90.1M`, test `95M..95.1M`, 99,872 windows each. Declared train alphabet |V| = 27, OOV 0/0.
**Schedule:** every DFA / ngram-pcp arm used exactly 10,000,000 exposures. DFA: `recruit=[0,2M)`, settle at 6M. The final model is the one reported; there is no val snapshot.
**Tests:** `cargo test --release` on the VM passed 27/27 (main) and 11/11 (bench bin). That includes 4 new tests, listed in §6.

## TL;DR

| Gate | Verdict |
|---|---|
| **Classical baseline** (DFA within 0.10 BPB of ≤10 MB Witten–Bell?) | **KILL.** Order-5 Witten–Bell (8.4 MB) beats DFA 16K first-128 by **0.273 / 0.276 BPB** on seeds 1 / 2. Both paired CIs exclude 0 by a wide margin. WB trains in **0.7 s vs 609 s** and evaluates in **0.55 vs 45 µs/tok**. This holds even though WB is scored *without* the val-fitted temperature the DFA gets. |
| **Selection / cap** (≥ 0.03 lower val CalBPB on both seeds at ≤ 2× train time?) | **FAIL.** Every alternative policy is *worse* on both seeds: shuffled +0.58, triples-first +0.34 / +0.37, first-512 +0.064 / +0.057, uncapped +0.112. **The 32K follow-up was not triggered.** |
| **16-position context / 3-literals** | **Freeze.** The DFA line is 0.27 BPB behind a 1-second classical count model. The cap knob is exhausted: widening it hurts. Its only remaining edge is inference size (1.16 MB vs 8.4 MB). |

## 1. Results (test = 95M..95.1M; block ± = 500-byte contiguous-block 95% half-width, 199 blocks)

Wall-clock: 12 arms ran at once on 16 dedicated cores (load ≈ 9–12, no oversubscription), so train-time ratios within the batch are comparable. WB ran first, at load ≈ 3–5.

| Arm | Val BPB | Test BPB (block ±) | Top-1 | Top-5 | Infer MB | Train s | Eval µs/tok | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| **WB order-5, unrestricted** (= ≤10 MB, min_count=1) | 1.8710 | **1.9612** (±0.0437) | 58.10% | 87.08% | **8.397** | **0.70** | **0.55** | 98 MB |
| WB order-6, unrestricted | **1.8644** | 1.9706 (±0.0486) | 59.63% | 87.20% | 21.344 | 1.53 | 0.76 | 261 MB |
| WB order-6, ≤10 MB (min_count=7, 295,187/1,093,776 ctx) | 1.8819 | 1.9735 (±0.0455) | 58.76% | 87.00% | 9.601 | 1.34 | 0.58 | 250 MB |
| ngram-pcp 1× @10M | 2.3532 | 2.4081 (±0.0366) | 50.89% | 81.11% | 113.9 | 176 | 42.1 (a) | 240 MB |
| ngram-pcp **4×** @10M | 2.1556 | 2.2297 (±0.0369) | 54.46% | 82.73% | 415.9 | 262 | 67.2 (a) | 381 MB |
| DFA 16K **first-128** s1 | 2.1436 | 2.2354 (±0.0357) | 53.63% | 83.48% | 1.16 | 609 | 44.8 | 76 MB |
| DFA 16K first-128 s2 | 2.1533 | 2.2389 (±0.0362) | 53.71% | 83.43% | 1.16 | 613 | 45.6 | 76 MB |
| DFA 16K shuffled-128 s1 | 2.7243 | 2.7994 (±0.0336) | 43.37% | 75.96% | 1.16 | 636 | 47.3 | 76 MB |
| DFA 16K shuffled-128 s2 | 2.7270 | 2.8000 (±0.0346) | 43.29% | 75.99% | 1.16 | 634 | 46.5 | 76 MB |
| DFA 16K triples-first-128 s1 | 2.4825 | 2.5325 (±0.0346) | 47.64% | 80.17% | 1.16 | 629 | 47.4 | 76 MB |
| DFA 16K triples-first-128 s2 | 2.5273 | 2.5785 (±0.0349) | 46.60% | 79.98% | 1.16 | 635 | 47.5 | 76 MB |
| DFA 16K first-512 s1 | 2.2080 | 2.2876 (±0.0350) | 52.63% | 82.89% | 1.16 | 1016 | 48.4 | 76 MB |
| DFA 16K first-512 s2 | 2.2101 | 2.2934 (±0.0351) | 52.65% | 82.77% | 1.16 | 1021 | 48.9 | 76 MB |
| DFA 16K uncapped (k=16384) s1 | 2.2556 | 2.3278 (±0.0349) | 51.74% | 82.47% | 1.16 | 1319 | 53.1 | 76 MB |
| DFA 32K (conditional) | — not run: no policy passed the gate — | | | | | | | |

- **BPB definitions differ, and the difference favours the DFA and ngram-pcp.** WB BPB is native `−log2 P(target)` from a normalised distribution over the 27 symbols, with no temperature. DFA and ngram-pcp report CalBPB: masked to the same 27 symbols, with a softmax temperature fitted on val. WB wins without that help.
- **Reproducibility checks:**
  - DFA first-128 s1/s2 match the R2 Mac numbers **bit-exactly** (Top-1 53.63/53.71%, test 2.2354/2.2389, val 2.1436/2.1533, dead 2002/2014, raw fires/tok 834.65). The selection refactor therefore preserves `first` exactly, across arm64 and x86_64.
  - ngram-pcp 1× reproduces R2's 2.4081 exactly.
- Infer MB is the DFA's own `inference_memory_bytes`, the ngram-pcp model report, and WB's exact frozen-table bytes (§3).
- (a) ngram-pcp `score_combined` allocates on every call, so its µs/tok is not comparable across model families.
- WB val→order selection: order 6 wins on val when unrestricted (1.8644 vs 1.8710), but order 5 wins on test (paired −0.0101 [−0.0172, −0.0030]). Under ≤10 MB, val picks order 5, which is also better on test.

## 2. Exact paired 500-byte block 95% CIs (test, mean(A − B), 199 full blocks, n = 99,872)

| A vs B | mean(A − B) | 95% CI | Favours |
|---|---|---|---|
| shuffled-128 s1 vs first-128 s1 | +0.5650 | [+0.5493, +0.5806] | first |
| shuffled-128 s2 vs first-128 s2 | +0.5618 | [+0.5452, +0.5784] | first |
| triples-first-128 s1 vs first-128 s1 | +0.2971 | [+0.2849, +0.3093] | first |
| triples-first-128 s2 vs first-128 s2 | +0.3399 | [+0.3249, +0.3548] | first |
| first-512 s1 vs first-128 s1 | +0.0522 | [+0.0464, +0.0579] | first-128 |
| first-512 s2 vs first-128 s2 | +0.0545 | [+0.0486, +0.0604] | first-128 |
| uncapped s1 vs first-128 s1 | +0.0924 | [+0.0855, +0.0992] | first-128 |
| first-128 s1 vs ngram-pcp 4× | +0.0057 | [−0.0017, +0.0131] | tie |
| first-128 s2 vs ngram-pcp 4× | +0.0093 | [+0.0022, +0.0163] | ngram-pcp 4× (barely) |
| shuffled-128 s1 vs ngram-pcp 4× | +0.5707 | [+0.5543, +0.5870] | ngram-pcp 4× |
| triples-first-128 s1 vs ngram-pcp 4× | +0.3028 | [+0.2888, +0.3169] | ngram-pcp 4× |
| first-512 s1 vs ngram-pcp 4× | +0.0579 | [+0.0498, +0.0659] | ngram-pcp 4× |
| uncapped s1 vs ngram-pcp 4× | +0.0981 | [+0.0891, +0.1071] | ngram-pcp 4× |
| ngram-pcp 1× vs ngram-pcp 4× | +0.1783 | [+0.1703, +0.1863] | 4× |
| **first-128 s1 vs WB-5 (≤10 MB best)** | **+0.2725** | [+0.2533, +0.2916] | **WB** |
| **first-128 s2 vs WB-5 (≤10 MB best)** | **+0.2760** | [+0.2577, +0.2944] | **WB** |
| shuffled-128 s1 vs WB-5 | +0.8374 | [+0.8103, +0.8646] | WB |
| triples-first-128 s1 vs WB-5 | +0.5696 | [+0.5432, +0.5959] | WB |
| first-512 s1 vs WB-5 | +0.3246 | [+0.3034, +0.3459] | WB |
| uncapped s1 vs WB-5 | +0.3648 | [+0.3429, +0.3868] | WB |
| ngram-pcp 4× vs WB-5 | +0.2667 | [+0.2487, +0.2848] | WB |
| ngram-pcp 1× vs WB-5 | +0.4451 | [+0.4236, +0.4665] | WB |
| WB-6 ≤10 MB vs WB-5 | +0.0124 | [+0.0054, +0.0195] | WB-5 |
| first-128 s1 vs WB-6 unrestricted (val-best) | +0.2624 | [+0.2388, +0.2860] | WB |
| first-128 s2 vs WB-6 unrestricted | +0.2659 | [+0.2432, +0.2887] | WB |
| ngram-pcp 4× vs WB-6 unrestricted | +0.2567 | [+0.2344, +0.2790] | WB |
| WB-5 vs WB-6 unrestricted | −0.0101 | [−0.0172, −0.0030] | WB-5 |

## 3. Witten–Bell implementation and byte accounting (`witten_bell.rs`)

- **Training:** one counting pass over the raw train bytes `0..10M` for `k = 0..K`. Context id = `base[k] + Σ sym·27^j`, a unique u32. Counts are integer.
- **Freezing:** contexts are sorted into four arrays: `keys: u32`, `offs: u32` (C+1), `ent_sym: u8`, `ent_cnt: u32`. Evaluation only binary-searches these frozen arrays, so val and test never touch the counts.
- **Recursion:** `P_k = (C(c,y) + T(c)·P_{k−1}) / (N(c)+T(c))`, with `P_{−1} = 1/27`. An absent context backs off fully, so `P_k = P_{k−1}`.
- **Byte accounting:** resident = serialized = `4·C + 4·(C+1) + 5·E` bytes, where C = contexts and E = (context, symbol) entries. This excludes the 256-B symbol map.
  - Order 5: 366,058 contexts, 8,397,343 B. It is already ≤ 10 MB, so the "pruned" order-5 arm is the same model.
  - Order 6 ≤10 MB: the smallest `min_count` that fits was found by binary search. It is 7, which keeps 295,187 contexts in 9,600,675 B.
  - Pruning is suffix-closed because N is monotone under context extension.
- **f64 use:** confined to probability and BPB evaluation.

## 4. Arity and dead-neuron diagnostics (L1, stationary phase 6M..10M; per token = per forward call)

| Arm | Recruited 2-lit / 3-lit | never_matched 2 / 3 | matched_never_selected 2 / 3 | raw matches/tok 2 / 3 | selected/tok 2 / 3 | cap-suppressed |
|---|---|---|---|---|---|---|
| first-128 s1 | 6342 / 10042 | 0 / 1 | **621 / 1380** | 331.8 / 502.9 | 73.0 / 55.1 | 84.66% |
| first-128 s2 | 6336 / 10048 | 0 / 6 | 638 / 1370 | 333.4 / 500.5 | 71.3 / 56.7 | 84.65% |
| shuffled-128 s1 | 6385 / 9999 | 0 / 2 | 1 / 28 | 333.2 / 485.1 | 52.6 / 75.4 | 84.36% |
| shuffled-128 s2 | 6375 / 10009 | 0 / 3 | 1 / 49 | 332.1 / 485.8 | 52.5 / 75.5 | 84.35% |
| triples-first-128 s1 | 6341 / 10043 | 0 / 2 | **6341** / 4162 | 333.8 / 485.7 | **0.00** / 128.0 | 84.38% |
| triples-first-128 s2 | 6437 / 9947 | 0 / 4 | **6437** / 4236 | 334.0 / 499.1 | **0.00** / 128.0 | 84.64% |
| first-512 s1 | 6375 / 10009 | 0 / 4 | 0 / 0 | 334.3 / 490.6 | 214.1 / 297.9 | 37.94% |
| first-512 s2 | 6366 / 10018 | 0 / 1 | 0 / 0 | 334.3 / 494.2 | 214.5 / 297.5 | 38.21% |
| uncapped s1 | 6380 / 10004 | 0 / 8 | 0 / 0 | 334.3 / 504.9 | 334.3 / 504.9 | 0.00% |

- **Dead neurons are cap shadowing, not useless conjunctions.** In first-128, 2001 of 2002 "dead" neurons are *matched_never_selected*. Only 1–8 per arm never match at all. Widening the cap revives almost all of them (dead falls to 1–8), and **BPB gets worse anyway**.
- **61% of recruits are 3-literal.** This follows the 30% triple draw plus 2-literal dedup collisions. In first-128, the selected mix is 73 two-literal vs 55 three-literal per token.
- **triples-first selects zero 2-literal neurons.** There are about 490 triple matches per token, against a cap of 128. All 2-literal neurons are shut out, and that costs +0.30–0.34 BPB.

## 5. Why every policy lost (interpretation; mechanisms inferred, not separately ablated)

1. **`first` is not arbitrary scan order. It is a recency ranking.**
   - `extract_active_inputs` pushes position 0, the most recent byte, first, then positions 1..7, then the char classes.
   - `touched` is filled in first-touch order, so neurons with a literal on the most recent byte are admitted first.
   - Under that reading, `first-128` is a recency-prioritised k-WTA, and it was the strongest policy in this set.
2. **`shuffled` also makes features unstable.** Its priority hashes the whole active-input set. A neuron's presence then flips when any unrelated byte in the 8-byte window changes. Near-identical contexts get different feature sets, and the perceptron sees noise. Result: +0.56 BPB.
3. **Wider caps over-count correlated evidence.** The val-fitted temperature rises from T ≈ 50 (k=128) to 166 (k=512) to 263 (uncapped). Summing hundreds of overlapping conjunctions inflates the integer margins. Calibration and the perceptron's error-driven updates both degrade. This matches Astra's risk note. Uncapping also costs 2.16× train time, which breaks the ≤ 2× gate even before accuracy.

## 6. Code changes (allowed files only)

- **`binary_ternary_dfa.rs`:**
  - `SelectPolicy {First, Shuffled, TriplesFirst}`, set with `set_select_policy` (default `First`).
  - A single shared `match_and_select` is used by both the training `forward` and the eval `layer_forward_ro`, so train and inference share the policy by construction.
  - It is allocation-free: `touched` is compacted in place to the matched neurons, then `select_nth_unstable_by_key(cap)` runs. `First` skips the select step, which is why it is bit-exact.
  - `Shuffled` priority = `mix64(neuron ^ mix(active inputs))`, which is deterministic per context. `TriplesFirst` key = `(threshold < 3, neuron_idx)`.
  - Per-neuron `match_count` (pre-cap) sits next to `fire_count` (post-cap); both reset at settle. `arity_diagnostics()` returns them.
  - New tests: `triples_first_selects_three_literal_matches_before_pairs` and `shuffled_is_deterministic_per_context_and_rotates_across_contexts`.
- **`witten_bell.rs` (new):** see §3. Tests:
  - `probabilities_sum_to_one_for_all_orders_and_pruning`: |Σ−1| < 1e-9 for orders 0/1/3/5/6, unrestricted and pruned.
  - `witten_bell_matches_hand_computation_and_freezes`: exact hand-computed order-1 probabilities, plus repeated eval giving identical per-sample values.
- **`main.rs`:**
  - New flags: `--dfa-select first|shuffled|triples-first`, `--seed-offset N` (run one seed per process), `--wb-order K`, `--wb-max-mb M`.
  - New raw-text8 arm: `--lm-arch witten-bell`, with per-sample test BPB dumped via `--dump-bpb`.
  - Arity diagnostic print and `[PARSEABLE]` lines.
  - The DFA tag now includes `k` and the policy.
- **`stats.rs`:** not changed (the existing `paired_block_ci` / `write_f64s` were enough).

**Repro (common):** `--raw-text8 /tmp/text8 --train-bytes 10000000 --total-exposures 10000000 --recruit-exposures 2000000 --settle-after 6000000 --seeds 1`

- DFA: `--lm-arch ternary-dfa --dfa-pos-only --dfa-layers 1 --dfa-hidden1 16384 --dfa-dead-zone 3 --dfa-sculpt 0 --dfa-residual --ngram-adaptive --dfa-topk {128|512|16384} --dfa-select {first|shuffled|triples-first} --seed-offset {0|1}`
- ngram-pcp 4×: `--lm-arch ngram-pcp --ngram-bigram-bits 16384 --ngram-skip-bits 8192 --ngram-trigram-bits 16384 --ngram-4gram-bits 16384 --ngram-5gram-bits 8192 --ngram-adaptive`
- WB: `--lm-arch witten-bell --wb-order {5|6} --wb-max-mb {0|10}`
- CIs: `--paired-ci A.bin B.bin`

Logs, dumps and a summary are in `/tmp/r3p1_runs/` on the Mac. They are outside the repo and not checked in.

## 7. Recommendation

- **Freeze** 16-position context and 3-literal widening for the conjunction-DFA line.
  - A frozen order-5 Witten–Bell count model on the same 10M bytes is 0.27 BPB better on test. It trains ~870× faster and evaluates ~80× faster.
  - No cap or selection knob closes even a tenth of that gap; every one moved BPB the wrong way.
- **The DFA's only defensible edge is inference size:** 1.16 MB vs 8.4 MB.
  - The honest next check, *not run here*, is WB (or PPM with exclusions) pruned to about 1.2 MB, paired on the same test stream. If WB still wins at equal bytes, retire the DFA as an LM and keep it only as a research artefact.
- If anyone continues the DFA anyway, the one lead this round produced is an **explicit** recency-ranked selection (for example, rank by the minimum literal position). It is cheap to test, but its plausible upside is far below 0.27 BPB.
