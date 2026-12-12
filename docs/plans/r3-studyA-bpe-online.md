# Round 3 Study A — BPE-1024 Pure-Integer Conjunction LM + Streaming Online Domain Adaptation

Date: 2026-11-29. Every number below is copied from the run logs. The logs were produced on boat VM `bx_mdvx34tj` (16 vCPU, 31 GiB, rustc 1.97.1) and copied locally to `/tmp/r3a_logs/`. The VM has been **stopped**.

- **Code:** `rust_bitai/src/bin/bench_bpe_online.rs`, one self-contained bin with zero crates. Source sha256 `31da1ef7…62a1`, identical on the Mac and the VM. Binary `/tmp/bpe_bin` sha256 `ff8438fb…4484`.
- **Codec reuse:** it reuses `int_wht.rs` through `#[path]`, the same way `bench_kernels` does, for the exact Compact2Bit128 primitives: `quantize_from_i32_checked`, `TernaryBitsBlock`, `wht_inplace_*` and `RAND_SIGNS_256`. No other file was touched.
- **Tests:** `cargo test --release --bin bench_bpe_online` gives **20 passed, 0 failed**: 9 new tests plus 11 `int_wht` tests that are compiled in.
- **Data:**
  - text8 is 100,000,000 B, sha256 `6e890197…dca7` ✓.
  - TinyShakespeare is 1,115,394 B.
  - `python_code.txt` is the first 200,000 B of `find /usr/lib/python3.12 -name '*.py' | LC_ALL=C sort | xargs cat`.

## 0. Verdicts

| # | Gate | Result | Verdict |
|---|---|---|---|
| 1 | Subword BitAi beats byte-level text8-10M **2.205** BPB | Best result is **2.388** (64K, 3 passes). The specified 16K / 32K arms give 2.479 / 2.458. Scaling width to 256K saturates at about 2.43. | **KILL** |
| 1b | (side finding) Does subword *itself* beat 2.205? | **Yes.** Subword Witten–Bell order-3 at ≤10 MB gets **1.933** BPB, beating byte-level BitAi by 0.27. | the win is the count model's, not BitAi's |
| 2 | BitAi beats ≤10 MB subword Witten–Bell | +0.525 [+0.509, +0.542] at 32K. Every width and seed is +0.46…+0.55, and every CI excludes 0. | **KILL** |
| 3a | Online beats Frozen by ≥0.20 BPB | Shakespeare −1.42 [−1.50, −1.33]; Python −4.34 [−4.56, −4.12] (32K, seed 1) | **PASS** (by 7–20×) |
| 3b | BitAi Online beats Online Witten–Bell | Shakespeare +0.417 [+0.386, +0.449]; Python +0.538 [+0.487, +0.590]. WB is better on every arm and seed. | **KILL** |
| 4 | Subword 4-token drafting reopens Track 3 (≥40% gate) | Best P(4-draft accepted) is 28.6% (WB4 online, Python) and 25.0% for BitAi online on Python. Shakespeare is ≤8.6% and text8 ≤1.4%. P(run≥4) peaks at 34%. | **KILL — Track 3 stays closed** |

**Bottom line:**
- Subword tokenization is a real win for *count* models. Token-level WB beats every byte-level number we have.
- It is not a win for the pure-integer conjunction LM. With BPE tokens, exact token-pair conjunctions almost never fire: 0.9–6.3 neurons/token, against about 834 in the byte model. The model degenerates to an averaged-perceptron over 8 position one-hots, which is a skip-gram-linear model.
- Pure-integer online adaptation works dramatically well in absolute terms: −1.4 to −4.5 BPB. Prequential count updates still beat it by 0.4–0.7 BPB on both unseen domains.

## 1. Tokenizer (byte-level BPE-1024, trained on text8[0..2M] only, 0.7 s)

- **Vocabulary and merges:** 256 raw bytes plus 768 merges.
- **Pre-tokenization (lossless):** a chunk is an optional leading space plus a maximal letter run or digit run. Every other byte is its own chunk.
- **Training:** merges are learned from a word-frequency table, using a flat 1024×1024 pair-count array that is recounted each merge.
- **Encoding:** applies merges in rank order within each chunk, with a cache.
- **Round trip:** `decode(encode(s)) == s` is asserted in `main` on every stream below. It is also asserted in the unit test `bpe1024_roundtrip_on_all_three_domains`, which covers the real text8, Shakespeare and Python files, and in a synthetic all-256-bytes, mixed-case, CRLF and tab test.

| stream | bytes | tokens | bytes/token | lossless |
|---|---|---|---|---|
| text8 train 0..10M | 10,000,000 | 3,496,873 | 2.860 | ✓ |
| text8 val 90M..90.1M | 100,000 | 35,768 | 2.796 | ✓ |
| text8 test 95M..95.1M | 100,000 | 35,651 | 2.805 | ✓ |
| Shakespeare 0..100K | 100,000 | 49,667 | 2.013 | ✓ |
| Python 0..100K | 100,000 | 67,505 | 1.481 | ✓ |
| Shakespeare tune 100K..130K | 30,000 | 14,953 | 2.006 | ✓ |
| Python tune 100K..130K | 30,000 | 20,718 | 1.448 | ✓ |

The merges learned on text8 contain no uppercase, punctuation or newline merges. On code, 4 tokens are therefore only about 6 bytes, not the 10–14 bytes the plan assumed.

## 2. Implementation summary

- **Metric:** `BPB = Σ −log2 P(tok_i) / N_raw_bytes`. The BitAi rows use a softmax over 1024 integer scores with a scalar T fitted by golden section on the text8 val split. That T is then **frozen** for every stream, including the online runs. WB rows use native probabilities with no temperature.
- **Draft statistics (teacher-forced):**
  - P(4-draft acc) is the fraction of positions *i* where the top-1 prediction is correct for *i..i+3*. This is the same as autoregressive greedy acceptance for a frozen model.
  - P(run≥4) is the fraction of maximal correct runs with length ≥4.
  - "mean acc/4" is E[min(run, 4)].
- **Paired CIs:** 500-token contiguous blocks. The per-block value is (Σbits_A − Σbits_B) divided by that block's raw bytes. The interval is mean ± 1.96·sd/√blocks.
- **Witten–Bell over tokens:**
  - Interpolated (recursive) WB with exact 10-bit-per-token context keys and an order-0 that includes a uniform floor.
  - Resident size is counted as 16 B per context plus 6 B per (token, count) successor.
  - "≤10 MB" uses count-cutoff pruning of orders ≥2: WB3 keeps contexts with count ≥2 (9.02 MB), WB4 keeps count ≥16 (9.42 MB).
  - Online is prequential: score, then increment every order. Online models grow, and the end-of-stream MB is reported.
- **BitAi `BpeConjunctionLm`:**
  - **Inputs:** last 8 BPE positions as 8×1024 one-hots (~22 bytes of text8 context).
  - **Hidden:** a deduplicated conjunction miner with 2-literal and 3-literal neurons (30% triples) and literals biased to the 4 most recent positions. A neuron fires only when *all* of its literals are present (sculpt=0). Selection is triples-first under a cap of 256, or 512 for the wide/big arms.
  - **Readout:** a direct skip readout plus a hidden readout to 1024 classes. It uses an averaged perceptron with saturating i16 weights, the integer adaptive step and no floats.
  - **Schedule:** coprime-stride traversal, 2 passes (6.99M exposures). Recruitment runs over the first 0.4·n exposures. Settle happens at 0.6 of total: the averager resets there, so the average covers the last 40% of exposures.
  - **Weights:** averaged weights are materialised as feature-major i16, ×16 (k=16; no clipping was needed).
- **Packed 8×Compact2Bit128:** for each feature, 8 class-disjoint blocks of 128 classes. Each block gets a randomized WHT₁₂₈, MSE-optimal ternary plus an i16 scale, and is stored as 2 bitplanes: 34 B per block, 272 B per feature against 2048 B in i16. 0 scale-clamped blocks.
- **BitAi Online:**
  - **Start point:** the frozen averaged i16 weights.
  - **Update rule:** after scoring token *t*, if argmax ≠ *t*, apply `+step` to the true class and `−step` to the predicted class on every active feature. This uses saturating i16 and no averaging.
  - **Step tuning:** the step was tuned on a disjoint tuning slice (bytes 100K..130K of each domain) over {8, 16, 32, 64} in averaged-weight units, where 16 equals one training-unit.
  - **Steps chosen:** step = 16 for 16K/32K, which is an interior optimum (32 and 64 are worse), and step = 32 for 128K/256K.
  - The hidden conjunctions stay frozen online.

## 3. In-domain text8 (train 0..10M, test 95M..95.1M; seed 1, 2 passes unless noted)

| model | BPB | Top-1 | Top-5 | P(4-draft acc) | P(run≥4) | mean acc/4 | Infer MB | µs/tok |
|---|---|---|---|---|---|---|---|---|
| WB3 unrestricted | 1.9316 | 25.79% | 49.10% | 0.49% | 2.07% | 0.356 | 10.01 | 0.9 |
| **WB3 ≤10 MB** | **1.9329** | 25.63% | 48.94% | 0.49% | 2.11% | 0.355 | 9.02 | 0.9 |
| WB4 unrestricted | **1.9297** | 30.16% | 51.76% | 1.40% | 5.17% | 0.470 | 40.31 | 1.5 |
| WB4 ≤10 MB | 1.9331 | 26.21% | 49.15% | 0.79% | 3.36% | 0.385 | 9.42 | 1.0 |
| BitAi 16K i16 | 2.4793 | 19.54% | 34.91% | 0.42% | 2.32% | 0.272 | 50.71 | 1.8 |
| BitAi 16K 8×C2B128 | 2.6075 | 17.23% | 31.24% | 0.27% | 1.53% | 0.232 | 7.07 | 31.7 |
| BitAi 32K i16 | 2.4576 | 20.29% | 36.08% | 0.47% | 2.41% | 0.285 | 84.62 | 2.3 |
| BitAi 32K 8×C2B128 | 2.5774 | 18.34% | 32.79% | 0.30% | 1.79% | 0.249 | 11.87 | 33.8 |
| BitAi 32K i16, cap 512, 3 passes | 2.3947 | 21.02% | 36.79% | 0.57% | 2.60% | 0.300 | 84.62 | 1.7 |
| BitAi 64K i16, cap 512, 3 passes | **2.3881** | 21.94% | 37.71% | 0.70% | 2.65% | 0.319 | 152.43 | 2.2 |
| BitAi 64K 8×C2B128, 3 passes | 2.4985 | 19.77% | 34.77% | 0.48% | 2.27% | 0.279 | 21.49 | 34.2 |
| BitAi 128K i16, cap 512 | 2.4308 | 22.96% | 38.48% | 0.73% | 3.11% | 0.337 | 288.06 | 4.0 |
| BitAi 256K i16, cap 512 | 2.4355 | 24.08% | 38.90% | 0.96% | 3.78% | 0.362 | 559.33 | 6.1 |
| BitAi 256K 8×C2B128 | 2.5038 | 22.75% | 37.36% | 0.82% | 3.49% | 0.336 | 79.21 | 47.6 |
| *byte-level BitAi d1/32K @10M (R2)* | *2.2051* | — | — | — | — | — | 2.17 | 63.0 |

- **Seed 2** (16K / 32K i16) gives 2.4808 / 2.4552. That is within ±0.003 of seed 1, and the paired CIs agree to the 3rd decimal.
- **Reproducibility:** v1 and v2 of seed 1 are bit-identical for every frozen row.
- **Paired CIs (A − B):**

| A vs B | mean | 95% CI |
|---|---|---|
| BitAi 16K vs WB3 ≤10 MB | +0.5476 | [+0.5294, +0.5658] |
| BitAi 32K vs WB3 ≤10 MB | +0.5254 | [+0.5090, +0.5418] |
| BitAi 32K vs WB4 unrestricted | +0.5285 | [+0.5089, +0.5482] |
| BitAi 64K (3 passes) vs WB3 ≤10 MB | +0.4554 | [+0.4402, +0.4707] |
| BitAi 256K vs WB3 ≤10 MB | +0.5022 | [+0.4810, +0.5233] |
| 32K packed vs 32K i16 (PTQ cost) | +0.1202 | [+0.1133, +0.1271] |
| 256K packed vs 256K i16 | +0.0687 | [+0.0635, +0.0740] |

**Diagnosis (32K, from the log):**
- **Sparse firing:** all 32,768 slots are recruited (10,498 triples, 2,632 dedup skips), but only **1.5 neurons fire per token** in the stationary phase. Nothing is ever cap-suppressed.
- **Width:** at 256K, firing rises only to 6.3/token. Exact token-pair co-occurrence at fixed relative positions is roughly as sparse as a 3-gram table, but it lacks WB's backoff smoothing.
- **Effect:** this flips the R2 picture. In the byte model about 834 neurons matched per token and the cap was binding; here the cap never binds and the hidden layer is starved.
- **PTQ cost:** 8×Compact2Bit128 costs 0.07–0.13 BPB here, more than at byte level.
- **Packed speed:** the x86 packed path is a scalar bit-loop (no AVX2 kernel), so its 30–48 µs/tok is not a kernel-quality number.

## 4. Out-of-domain streaming (prequential; first 100 KB of each; seed 1, specified 16K/32K arms)

### Shakespeare (2.013 B/tok)

| arm | BPB | Top-1 | Top-5 | P(4-draft acc) | P(run≥4) | mean acc/4 | MB (end) | µs/tok |
|---|---|---|---|---|---|---|---|---|
| WB3 ≤10 MB frozen | 6.3702 | 8.44% | 19.25% | 0.01% | 0.08% | 0.098 | 9.02 | 0.6 |
| WB4 unrestricted frozen | 6.4584 | 8.84% | 19.49% | 0.01% | 0.14% | 0.105 | 40.31 | 1.0 |
| WB3 ≤10 MB online | 2.8616 | 29.35% | 49.81% | 5.22% | 8.55% | 0.549 | 9.21 | 0.7 |
| **WB4 ≤10 MB online** | **2.8399** | 32.79% | 51.62% | 8.60% | 10.79% | 0.696 | 10.26 | 0.8 |
| WB4 unrestricted online | 2.8994 | 32.59% | 51.61% | 8.45% | 10.58% | 0.688 | 40.98 | 1.3 |
| BitAi 16K frozen | 4.6573 | 5.71% | 20.91% | 0.01% | 0.16% | 0.065 | 50.71 | 1.5 |
| BitAi 32K frozen | 4.6438 | 5.85% | 21.17% | 0.01% | 0.12% | 0.067 | 84.62 | 1.6 |
| BitAi 32K packed frozen | 4.6860 | 5.36% | 20.00% | 0.01% | 0.21% | 0.061 | 11.87 | 21.2 |
| BitAi 16K online | 3.2552 | 26.32% | 41.37% | 7.48% | 12.64% | 0.571 | 50.71 | 1.4 |
| **BitAi 32K online** | **3.2515** | 26.65% | 41.55% | 7.61% | 12.36% | 0.578 | 84.62 | 1.5 |

### Python code (1.481 B/tok)

| arm | BPB | Top-1 | Top-5 | P(4-draft acc) | P(run≥4) | mean acc/4 | MB (end) | µs/tok |
|---|---|---|---|---|---|---|---|---|
| WB3 ≤10 MB frozen | 10.0761 | 5.16% | 11.32% | 0.01% | 0.23% | 0.060 | 9.02 | 0.4 |
| WB4 unrestricted frozen | 10.1426 | 5.44% | 11.43% | 0.03% | 0.32% | 0.064 | 40.31 | 0.5 |
| WB3 ≤10 MB online | 2.5944 | 51.71% | 70.81% | 20.36% | 21.05% | 1.321 | 9.18 | 0.5 |
| **WB4 ≤10 MB online** | **2.2750** | 61.88% | 76.50% | 28.59% | 34.05% | 1.726 | 9.96 | 0.6 |
| WB4 unrestricted online | 2.3072 | 61.30% | 76.37% | 28.05% | 33.10% | 1.702 | 40.80 | 0.8 |
| BitAi 16K frozen | 7.1965 | 3.53% | 11.25% | 0.02% | 0.58% | 0.041 | 50.71 | 1.2 |
| BitAi 32K frozen | 7.0333 | 4.06% | 11.59% | 0.03% | 0.63% | 0.047 | 84.62 | 1.2 |
| BitAi 32K packed frozen | 6.9279 | 3.73% | 10.41% | 0.01% | 0.31% | 0.042 | 11.87 | 14.1 |
| **BitAi 16K online** | **2.7866** | 55.91% | 70.07% | 24.53% | 31.63% | 1.521 | 50.71 | 1.1 |
| BitAi 32K online | 2.8035 | 56.18% | 69.97% | 24.89% | 32.43% | 1.535 | 84.62 | 1.3 |

### Paired 500-token block 95% CIs (A − B, BPB)

| stream | A vs B | seed 1 | seed 2 |
|---|---|---|---|
| Shakespeare | BitAi 16K online vs frozen | −1.4261 [−1.5147, −1.3376] | −1.4285 [−1.5160, −1.3410] |
| Shakespeare | BitAi 32K online vs frozen | −1.4162 [−1.5036, −1.3289] | −1.4157 [−1.5036, −1.3279] |
| Shakespeare | BitAi 16K online vs WB4 ≤10 MB online | +0.4206 [+0.3888, +0.4524] | +0.4208 [+0.3889, +0.4527] |
| Shakespeare | BitAi 32K online vs WB4 ≤10 MB online | +0.4171 [+0.3857, +0.4485] | +0.4091 [+0.3785, +0.4397] |
| Shakespeare | BitAi 32K frozen vs WB3 ≤10 MB frozen | −1.7633 [−1.8861, −1.6404] | −1.7717 [−1.8962, −1.6472] |
| Python | BitAi 16K online vs frozen | −4.5260 [−4.7550, −4.2970] | −4.3954 [−4.6136, −4.1772] |
| Python | BitAi 32K online vs frozen | −4.3412 [−4.5614, −4.1210] | −4.3651 [−4.5861, −4.1442] |
| Python | BitAi 16K online vs WB4 ≤10 MB online | +0.5202 [+0.4698, +0.5707] | +0.5260 [+0.4760, +0.5759] |
| Python | BitAi 32K online vs WB4 ≤10 MB online | +0.5383 [+0.4869, +0.5896] | +0.5395 [+0.4893, +0.5898] |
| Python | BitAi 32K frozen vs WB3 ≤10 MB frozen | −3.1282 [−3.2880, −2.9685] | −3.1030 [−3.2611, −2.9450] |
| Shakespeare | WB4 ≤10 MB online vs WB3 ≤10 MB frozen | −3.5966 [−3.8248, −3.3683] | (deterministic) |
| Python | WB4 ≤10 MB online vs WB3 ≤10 MB frozen | −8.0077 [−8.3682, −7.6472] | (deterministic) |

**Other arms**
- **Wider/bigger arms, online vs WB4 ≤10 MB online:**
  - 64K (3 passes): +0.393 on Shakespeare and +0.636 on Python.
  - 128K: +0.658 and +0.602.
  - 256K: +0.593 and +0.674.
  - Wider is *worse* online: more frozen features, while the same output-only update rule is shared across all of them.
- **Frozen arms:** frozen BitAi beats frozen WB out of domain by 1.75–3.5 BPB. Its softer, temperature-calibrated distribution degrades more gracefully than WB's native counts, which are overconfident on text8 tokens. Both are useless frozen, though: ≥4.6 BPB, against 2.8–3.3 BPB once they adapt online.

## 5. Subword speculative-drafting check (gate: P(4-token draft accepted) ≥ 40%)

| stream | best frozen | best online | ≈ bytes per 4 tokens |
|---|---|---|---|
| text8 | 1.40% (WB4 unrestricted); BitAi ≤0.96% | n/a | 11.2 |
| Shakespeare | 0.01% | 8.60% (WB4 ≤10 MB); BitAi 7.61% | 8.1 |
| Python | 0.03% | 28.59% (WB4 ≤10 MB); BitAi 24.89% | 5.9 |

- **No arm reaches 40%.**
- The only stream that comes near it is Python online. Python code is highly repetitive, and there 4 tokens are only about 6 bytes because the text8-trained BPE does not compress code.
- On natural text (text8), 4-token drafts are accepted <1.5% of the time. That is worse than the byte-level 20%, because each 4-token draft spans about 11 bytes.
- **Track 3 stays closed.**

## 6. Caveats / not done

- **Seeds:** the 16K/32K arms have 2 seeds. The wide (32K/64K, cap 512, 3 passes) and big (128K/256K) arms have 1 seed each.
- **Step grid:** the wide arm ran before the online step grid was widened ({2, 4, 8, 16}). It still chose 16, which is the later-confirmed optimum.
- **WB selection on test:** the "best WB" used in the CI rows is picked by test BPB among the 4 WB variants, which favours WB. This does not change any verdict, because *every* online WB variant beats every BitAi online arm. The worst online WB is 2.90 on Shakespeare and 2.59 on Python, against BitAi's best of 3.25 and 2.79.
- **Online WB memory:** online WB grows its tables, so its end-of-stream MB is reported. WB4 ≤10 MB online ends at 10.26 MB on Shakespeare, slightly over 10 MB.
- **Temperature:** the BitAi temperature stays frozen from text8 val during online adaptation. Online re-calibration was not tried.
- **What online BitAi adapts:** it only adapts the output readout. Online recruitment of new conjunctions was not tried, and it is the obvious next lever because the hidden layer is starved on OOD tokens.
- **Packed scoring speed:** packed scoring is a scalar reference with no x86 SIMD, so its µs/tok is not representative of a NEON/AVX2 kernel.
- **BPE training data:** BPE was trained only on lowercase text8, by spec. A tokenizer trained on mixed data would change the OOD bytes/token.
