# Ternary Bonsai 2.5 27B Review & Transfer Blueprint for BitAi

> **Current State Pointer (2026-12-03):** §§1–8 below are **historical** (Nov 28 – Dec 1, 2026: early Rust integer-only & MLX tracks, M1–M4). For live project status, completed M5A–M11a results, in-flight `M10b-route` & `M11b` snapshots, real-world applications, and the converged Dec 3 gated roadmap, see [STATUS.md](../../STATUS.md), [bitai-10-of-10-breakthrough-plan.md](bitai-10-of-10-breakthrough-plan.md), and **§9–§10** below.

Date: 2026-11-28 (ledger maintained through 2026-12-03)

## 1. Executive Summary

**PrismML's Ternary Bonsai 2.5 27B** (November 2026, Apache 2.0, built on `Qwen3.8-27B` hybrid attention) compresses a **53.8 GB FP16** model down to **5.93 GB** (**9.07× compression**, ~**1.76 bits per weight**) while retaining near-FP16 agentic coding and tool-use performance:

| Benchmark | Bonsai 2 (27B) | Bonsai 2.5 (27B) | Qwen3.8-27B FP16 |
|---|---:|---:|---:|
| SWE-bench Verified | 60.8 | **75.6** | — (~90% retained) |
| DeepSWE | 0.0 | **27.0** | — |
| Tool Calling avg (BFCL v3/v4, τ²/τ³, AppWorld) | — | **77.2** | 77.7 |
| General benchmark avg | — | **82.1** | 84.3 |
| Footprint (`PTQ1_0` GGUF) | 5.93 GB | **5.93 GB** | 53.8 GB |

Bonsai 2.5's jump is not magic quantization alone—it is a tight stack of **five engineering choices**, every one of which maps directly onto **both** tracks of BitAi (`rust_bitai/` integer-only training and `tools/escha_mlx_*` Apple Silicon low-bit inference).

---

## 2. Bonsai 2.5's Five Core Mechanisms

1. **Ternary `{-1, 0, +1}` with a real zero dead zone (not strict 1-bit `{-1, +1}`)**
   - PrismML evolved from early 1-bit binary (`Bonsai 1`) to **strict ternary `{-1, 0, +1}`** across embeddings, attention, MLPs, and LM head (`Bonsai 2 / 2.5`).
   - Mathematically, allowing exact `0` weights lets neurons selectively prune irrelevant features instead of forcing every inactive dimension to inject `±1` cross-talk noise.
   - Packed as 5 trits per byte (`3^5 = 243 < 256` → `1.60` bits/trit) plus metadata = ~**1.76 bpw**.

2. **Blockwise Walsh–Hadamard Rotation (`T128`, SpinQuant-style) before Quantization**
   - Each weight matrix undergoes a blockwise orthogonal Walsh–Hadamard transform (`T128`) folded offline into the stored weights; activations undergo the inverse `T128` at runtime.
   - Spreading outlier channels evenly across each 128-wide block eliminates the heavy-tailed activations/weights that normally destroy sub-2-bit quantization—achieving >96–98% FP16 retention without high-precision outlier "escape hatches".
   - **Crucial insight for BitAi:** The unnormalized Sylvester Walsh–Hadamard transform uses **only integer add and subtract (`a + b`, `a - b`) and right-shifts**—zero floating-point operations and zero multiplications!

3. **Group-128 Scaling (`g128`: one shared scale per 128 weights, `[-s, 0, +s]`)**
   - Rather than a single global tensor scale (which lets one large row crush all other weights to zero), Bonsai 2.5 shares one scale per 128 weights (`16 / 128 = 0.125` bpw overhead; `1.60 + 0.125 ≈ 1.725–1.76` bpw).

4. **Multi-Token Prediction (MTP) Draft Heads**
   - Bonsai 2.5 ships optional MTP heads for self-speculative decoding (1.5–1.8× decode speedup on GPUs / Apple Silicon) and stronger multi-step representation pressure.

5. **Direct Packed Kernels (`PTQ1_0` / `PQ2_0` / MLX-2bit)**
   - Custom Metal/CUDA/CPU kernels consume packed trits directly without expanding to FP16 matrices in memory, paired with hybrid attention (75% linear / 25% full attention, 262K context).

---

## 3. Side-by-Side Gap Analysis vs. BitAi

| Dimension | Bonsai 2.5 27B (PrismML) | BitAi Track A (`rust_bitai/`) | BitAi Track B (`tools/escha_mlx_*`) |
|---|---|---|---|
| Weight alphabet | Ternary `{-1, 0, +1}` | Strict 1-bit `{-1, +1}` (ELM/BEP) or uncompressed `i16` (`ngram-pcp`) | K=2/3 `cbA` trellis (`Escha-W2`) |
| Outlier spreading | Blockwise `T128` Hadamard | **None** | **Already built** (`t128_scale_metal`) |
| Scaling granularity | Group-128 (`g128`) | Global single scale (`quantize_i4`) or none (`quantize_binary`) | Per-channel `rin`/`rout` (`fp16`) |
| Multi-layer learning | QAT + agentic post-training (FP grads) | **Collapsed** (`Stacked ELM` L2 `9.08% → 5.34%`; `BEP` word-level backward bug) | Inference only |
| Compression ratio | **9.07×** (53.8 GB → 5.93 GB) | `ngram-pcp` 4x is **324 MB** raw `i16`; 8x is **636 MB** | ~2.3 bpw routed experts (11.16 GiB) |
| Speculative / MTP | Built-in MTP heads | `BEP` has `--multi-head`, unused on `ngram-pcp` | MTP dropped during Escha load; PLD on Path B |

### Critical Diagnosis Inside `BitAi/rust_bitai/`
Inspecting `rust_bitai/src/` revealed **four concrete bugs/gaps** holding back BitAi's integer-only research:

1. **`BepLayer::backward()` destroys 63/64ths of credit assignment (`binary_bep_lm.rs:154-179`):**
   It reduces each 64-bit word to `2 * popcount(w) - 64` (a random walk near zero) and blasts *all 64 bits* with identical `u64::MAX` or `0` error. Worse, `cargo check` confirmed `BepLayer::backward` isn't even called in the current training loop!
2. **Strict `{-1, +1}` dense hidden layers have zero sparsity (`0` dead zone):**
   Every irrelevant input bit adds `±1` noise into every hidden neuron dot product, causing Layer 2 to degrade instead of compose features.
3. **No Hadamard rotation (`WHT`) and no group-wise scaling (`g64`/`g128`) before low-bit quantization:**
   `NgramPerceptronLm` stores raw `i16` weights (`16 bpw`, `324–636 MB`), while `BinaryBepLm::quantize_binary` thresholds raw weights to 1-bit with zero rotation and zero group scaling.
4. **O(H) Exact Integer Direct Feedback Alignment (iDFA) was never tried:**
   In multiclass perceptron updates, the output error vector has **only two nonzero entries** (`+1` on `target`, `-1` on `pred`). Therefore, projecting output error directly to *any* hidden layer $l$ via a fixed ternary/Hadamard feedback matrix $B^{(l)} \in \{-1, 0, +1\}^{256 \times H_l}$ collapses to:
   $$\delta^{(l)}_j = B^{(l)}_{\text{target}, j} - B^{(l)}_{\text{pred}, j}$$
   — **exact per-neuron credit assignment in $O(H)$ integer ops**, zero floating point, zero weight transpose, and stable across arbitrary depth.

---

## 4. Concrete Action Plan Executed in This Milestone

We port Bonsai 2.5's three core structural ideas directly into **100% pure-integer, zero-dependency Rust** in `rust_bitai/`:

1. **Module `int_wht.rs` — Pure-Integer Blockwise Walsh–Hadamard Transform (`WHT_64` / `WHT_128`) + Bonsai-Style Ternary `g128` Codec (`PTQ1_0`-inspired, 5 trits/byte = 1.725 bpw):**
   - Exact integer butterfly `WHT` (add/sub/shift only, self-inverse up to power-of-2 scale).
   - Group-128 ternary quantization (`{-1, 0, +1}` + one `i16` group scale per 128 weights, packed 5 trits per byte → **1.725 bpw**, **9.28×** smaller than `i16`!).
   - Wired into `NgramPerceptronLm` (`--weight-bits 2`, optional `--hadamard`) to test whether Bonsai's exact compression recipe shrinks BitAi's best LM by **~9×** while keeping Top-1 / BPB intact.

2. **Module `binary_ternary_dfa.rs` (`--lm-arch ternary-dfa`) — Deep Integer-Only Ternary Network with Hadamard Mixing + O(H) Integer Direct Feedback Alignment + Residual Skip + MTP:**
   - Dual-bitmask packed ternary weights `(pos: u64, neg: u64)` with `i8` metaplastic counters and explicit `0` dead zone (`[-dead, +dead] → 0`).
   - Exact per-neuron integer DFA feedback (`B[target] - B[pred]`) + optional auxiliary `+2` MTP head error.
   - Direct depth ablation (1-layer vs 2-layer vs 3-layer) and strict vs ternary (`0` dead zone) ablation on the full 1.4 MB Gutenberg corpus (`corpus_sequences.bin`) AND sklearn digits (`digits_256.bin`).

3. **Future Track B Bridge (`tools/escha_mlx_kernels.py` → Bonsai `PTQ1_0` / `PQ2_0`):**
   - Implemented in `tools/bonsai_ternary_g128.py` + `tools/test_bonsai_ternary_g128.py`: pure-NumPy reference and MLX Metal kernel (`bonsai_ternary_g128_matvec`) using 5-trits-per-byte packing + `g128` FP16 scales + `t128_scale_metal` (`1.75 bpw`).

---

## 5. Measured Experimental Results (2026-11-28)

Dataset: `TinyShakespeare` (`1,115,394` bytes, paragraph-boundary split via `export_corpus.py --context 128`: `890,492` train / `112,843` val / `107,741` test sequences, 65 unique ASCII bytes; unigram baseline `15.28%`). All training and quantized inference run in **100% pure integer Rust** (`cargo test --release`: 6/6 pass; `test_bonsai_ternary_g128.py`: 4/4 NumPy pass, 1 MLX test skipped when MLX absent).

### 5.1 Experiment A — Bonsai 2.5 Paired Compression Ablation on `ngram-pcp`
Exact same trained `ngram-pcp` weights (`1x + tri/4g/5g + adaptive`, `4.21M` params, 5 epochs, seed 1):

| Variant (identical trained weights) | Top-1 | Top-5 | BPB | Infer Weights | Compression | Zero % | Eval µs/tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `i16` averaged (16.00 bpw) | **50.21%** | **79.59%** | **2.9204** | 8.03 MB | 1.00× | — | 125.7 |
| Ternary `g128` **raw** (1.75 bpw) | 39.22% | 72.56% | 3.6409 | **0.88 MB** | **9.14×** | 90.1% | **6.9** |
| Ternary `g128` + `WHT_128` (1.75 bpw) | **48.07%** | 76.84% | 3.2293 | **0.88 MB** | **9.14×** | 74.7% | 7.2 |
| **Ternary `g128` + `Rand-WHT_256` (1.75 bpw)** | 47.94% | **77.37%** | **3.1346** | **0.88 MB** | **9.14×** | **49.0%** | 12.7 |

Key findings:
- Raw ternary without rotation loses **−10.99 pp Top-1** and **+0.7205 BPB** because a single group scale locks onto the dominant next-byte spike and zeros out 90.1% of weights.
- Pure-integer `WHT_128` (add/sub only) recovers **+8.85 pp Top-1** (`95.7%` retention) at **9.14× compression** and **17.5× faster evaluation** (`125.7 → 7.2 µs/tok`).
- SpinQuant/Bonsai-style randomized sign-flipped `Rand-WHT_256` (`H_256 · diag(S_256)`) kills the DC spike and uses all 256 trits for 7-bit ASCII, dropping sparsity from `74.7% → 49.0%` and cutting BPB another **−0.095 bits** (`3.2293 → 3.1346`, recovering **70.3%** of raw-ternary BPB loss) + **+0.53 pp Top-5**.

### 5.2 Experiment B — Breaking Multi-Layer Collapse (`--lm-arch ternary-dfa` v2)
Controlled depth ablation using **raw position one-hots + char classes only (`--dfa-pos-only`, ZERO hand-coded bigrams/trigrams/4-grams/5-grams)**, 5 epochs, seed 1:

| Config (`--dfa-pos-only`, zero hand-coded n-grams) | Params | Infer Mem | Test Top-1 | Test Top-5 | Test BPB | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| `depth=0` (Linear ceiling) | 540.7K | 1.03 MB | 39.82% | 75.41% | 4.1486 | 15.5 s |
| `depth=1` standalone (H1=4096, no skip) | 1.07M | 2.04 MB | **41.43%** | **78.01%** | **4.0488** | 60.7 s |
| `depth=2` standalone (H1=4096, H2=4096, no skip) | 2.13M | 4.08 MB | **41.94%** | 77.99% | **3.8397** | 67.8 s |
| `depth=1` + residual skip (H1=4096) | 1.61M | 3.08 MB | **48.15%** | **80.48%** | **3.5867** | 82.7 s |
| `depth=2` + residual skip + MTP (H1=4096, H2=4096) | 2.67M | 5.11 MB | **48.35%** | 80.44% | 3.6121 | 93.5 s |
| ↳ + Bonsai `g128` + `Rand-WHT_256` output (`8.11×`) | 2.67M | **0.63 MB** | 41.94% | 73.36% | 3.9046 | — |

Key findings:
- **Multi-layer collapse is broken:** Standalone `depth=1` (`41.43%`) beats the linear ceiling (`39.82%`) and beats BitAi's previous standalone hidden LMs (`ELM` `16.57%`, `Stacked ELM` `7.14%`, `Attention` `13.60%`) by **+25 pp**. Adding Layer 2 (`depth=2` standalone) **strictly improves** both Top-1 (`41.43% → 41.94%`) and BPB (`4.0488 → 3.8397`, **−0.209 BPB**).
- **Zero hand-coded n-grams beats 5-gram `ngram-pcp` on Top-5:** `depth=1` + skip hits **`48.15%` Top-1 (+8.33 pp over linear)** and **`80.48%` Top-5** (above hand-crafted 5-gram `ngram-pcp`'s `79.59%`) with **2.6× fewer parameters** (`1.61M` vs `4.21M`). `depth=2` + skip + MTP pushes further to **`48.35%` Top-1**.
- **Diagnostic for next iteration:** Epoch-level traces show aggressive inhibitory sculpting (`~72k` updates/epoch in epochs 2–3) transiently drops `val_top1` before the settle phase recovers it, and 2-epoch output settling makes `Ternary-iDFA`'s output weights noisier under `1.75 bpw` quantization (`48.35% → 41.94%`) than 5-epoch `ngram-pcp` (`50.21% → 47.94%`). Next highest-leverage experiments: (1) ablate `sculpt` rate (`0` vs `1/64`), (2) scale `H1/H2` to `8192/16384` with 4 settle epochs, and (3) run `Ternary-iDFA` with `--weight-bits 2` on the 4x `ngram-pcp` config (`56.92%` baseline) to test 9.14× compression at full scale.



---

## 6. Fable + Astra Audited Rounds 1 & 2 — Complete Verified Solo Ledger (2026-11-28 → 2026-11-29)

All results below were verified on the merged codebase with **53/53 passing tests** (`cargo test --release`: **24 + 12 = 36/36**; `.venv-mlx` `test_bonsai_ternary_g128.py`: **11/11**; `test_bonsai_smollm_qat.py`: **6/6**) and **contention-free solo** timing re-runs.

### 6.1 Pure-Integer Rust Track (`rust_bitai/`)

1. **Sparse Ternary Conjunction Mining (TinyShakespeare `|V|=65`, zero hand-coded n-grams, 3 seeds)**:
   - Turning off destructive inhibitory sculpting + adding exact `HashSet` deduplication jumped `d1/4096` standalone from `40.81%` (`790` dead neurons) → **`50.12% ± 0.07%`** (`0` dead, `2.5154` CalBPB, `0.54 MB`).
   - Matched-width `d1/8192 + skip` reached **`53.33% ± 0.08%`** (`2.3358` CalBPB, `1.35 MB`), beating hand-engineered `ngram-pcp` (`50.56%`, `2.5774` CalBPB) by `+2.77 pp` / `-0.242` BPB and beating 2-layer `d2/4096+4096 + skip` (`51.81%`, `2.4718` CalBPB) on all 3 seeds — **L2 depth claim retired**.
2. **`text8` Real-Text Transfer & 10M Zero-Copy Scale-Up (declared train-only `|V|=27`, equal `10M` exposures)** ([r2-text8-scale.md](r2-text8-scale.md)):
   - Zero-copy raw span loader + O(1) coprime-stride traversal + streaming eval cut data/eval buffers to **`31.58 MB`** (`59.8 MB` Peak RSS at `16K @ 10M`, byte-identical loader parity on 999,872 pairs).
   - `d1/16K @ 1M (10 passes)`: `2.3389` Test CalBPB (`52.02%` Top-1) → **`d1/16K @ 10M (1 pass)`**: **`2.2354`** Test CalBPB (`53.63%` Top-1, paired `−0.1037` BPB, 95% CI `[−0.1149, −0.0925]`, **Scale Gate PASS**).
   - **`d1/32K @ 10M (1 pass)`**: **`2.2051`** Test CalBPB (**`54.13%` Top-1**, `83.79%` Top-5, `2.17 MB` infer memory).
   - **Beats `ngram-pcp @ 10M` (`2.4081` BPB, `50.89%` Top-1)** by **`−0.173` BPB (16K)** and **`−0.203` BPB (32K)** (paired CI excludes 0; **Margin Gate PASS**).
   - **Track 3 Byte-Level Speculative Drafting — KILL**: best `P(run ≥ 4)` = `20.4–24.0%` (`11.1%` 4-byte draft acceptance vs `40%` gate).
   - **Root bottleneck uncovered**: the hardcoded `max_active_out = 128` firing cap **drops `84.7%` (at 16K) to `90.4%` (at 32K)** of matching conjunctions in arbitrary scan order (`1,328` matched/token, `1,200` suppressed), causing `22.3%` apparent dead neurons and stalling absolute BPB at `2.205` (short of `≤ 2.10` target). Removing/prioritizing the cap + widening context beyond 8 positions is the #1 Rust lever next.
3. **Physically Packed Storage & AArch64 NEON SIMD Kernels (Contention-Free Solo)** ([opus-agent2-neon-report.md](opus-agent2-neon-report.md)):
   - `BlockStorage` enum delivers exact physical `28 B` (`Compact128`), `34 B` (`Compact2Bit128`), `56 B` (`CompactRes128`), `68 B` (`Compact2BitRes128`), verified bit-exact vs scalar over 41,600 random cases.
   - Pure-integer QAT pushed `Compact128 (28 B, 0.49 MB, 4.64×)` from `47.75%` → **`49.24%`** (`+1.49 pp`, McNemar `z=+13.94`).
   - **Solo NEON speed**: at L2-resident `4K×65` (`0.51 MB`) and `64K×128` (`16 MB`), NEON ternary is `0.54–1.04×` NEON `ColMajor i16` (memory-only win). Once exceeding cache at **`64K×256` (`32 MB` `i16`)**, **`Compact2Bit128` runs `1.33×` faster than prefetched NEON `i16`** (`1.058` vs `1.405 µs/tok`, `7.5×` smaller at `4.25 MB`) and **`Compact128` runs `1.10×` faster** (`9.1×` smaller at `3.50 MB`). Residual codecs are memory-only (`0.51–0.81×`).

### 6.2 Apple Silicon MLX / Metal Track (`tools/`)

1. **Real `SmolLM2-135M` All-Linear QAT Distillation (210/210 Projections)** ([r2-smollm-qat.md](r2-smollm-qat.md)):
   - Pure-MLX GPU STE sped up all-linear QAT **17–27×** (`51 → 885–1,780 tok/s`).
   - **PTQ KILL**: `CompactRes128` PTQ = `209.9` PPL (`10.4×` FP16 `20.21`), `T128` PTQ collapses (`1.47M`).
   - **1M-token QAT Distillation Results (WikiText-2 Test / Off-domain Shakespeare)**:
     - `FP16` (`212.3 MB`): `20.21` / `32.3`
     - `MLX 4-bit PTQ` (`59.7 MB`): `26.42` / `42.2` → `MLX 4-bit QAT (1M tok)`: **`25.29`** / `42.8`
     - `CompactRes128 QAT` (`50.3 MB`): `29.76` / `62.1` (**KILL** vs MLX 4-bit: `+0.119 nats` vs PTQ, `+0.163` vs 4-bit QAT)
     - `T128 QAT` (`25.2 MB`): `71.03` / `414.8` (**KILL** vs `≤ 45` gate at 135M / 1M tokens)
   - **Decision**: retire `CompactRes128` for Transformers; focus GPU sub-2-bit work strictly on **1-pass `T128` (`1.75 bpw`) at 4B+ model scale** with larger multi-domain distillation budgets.
2. **Tiled Metal `T128` Kernel & End-to-End Packed Decode (Contention-Free Solo)** ([r2-metal-decode.md](r2-metal-decode.md)):
   - Fixed 32 KiB threadgroup overflow via 128-group `K`-tiling + column-major `uint32` loads + 243-entry constant LUT + register-shuffle WHT.
   - `210/210` `SmolLM2-135M` projections replaced with `PackedBonsaiLinear` (zero dense weights retained, `|Δ NLL| ≤ 0.0008`).
   - **Solo E2E `SmolLM2-135M` Decode (prompt 128 / 512)**: `MLX 4-bit` `373.5 / 358.8 tok/s`, `FP16` `235.6 / 238.9 tok/s`, `Packed T128` **`239.4 / 237.6 tok/s`** (`0.65×` MLX 4-bit — **KILL** at tiny 135M launch-bound shapes).
   - **Solo Large-LLM Batch-1 Projections (`t128_cm` vs `MLX 4-bit` & `FP16`, rel L2 `≤ 2.0e-6`)**:
     - `Qwen3-1.7B` (`6144×2048` / `2048×6144`): `0.0646 / 0.0611 ms` (`3.1×` faster than FP16, `1.8×` slower than MLX4)
     - **`Qwen3-4B up/gate` (`9728×2560`)**: **`0.0993 ms`** vs MLX4 `0.1153 ms` (**`1.16×` faster than native MLX 4-bit**, `4.03×` faster than FP16!)
     - `Qwen3-4B down` (`2560×9728`): `0.1270 ms` vs MLX4 `0.1132 ms` (`3.05×` faster than FP16, `1.12×` MLX4)
     - **`4096×12288` up & down**: **`0.1855 / 0.2008 ms`** vs MLX4 `0.2228 / 0.2330 ms` (**`1.20×` / `1.16×` faster than native MLX 4-bit**, `4.0–4.3×` faster than FP16 at **2.6× fewer bytes**!).

---

## 7. Fable + Astra Audited Rounds 3–7 — Verified Ledger, Retired Tracks & Publishable `XRAC` + Edge Silicon Roadmap (2026-11-29 → 2026-11-30)

All tests across the workspace are green (**103/103 Rust release binary tests** + all Python `--self-test` suites green), and all cloud experiments ran cleanly on `boat.dev` CPU VMs (all verified stopped).

### 7.1 Rounds 3–7 Summary Ledger

| Round / Experiment | Report & Code | Verified Headline Result | Status |
|---|---|---|---|
| **R3 Path 1**: `text8` 10M classical WB & cap selection | [r3-path1-text8-classical-and-cap.md](r3-path1-text8-classical-and-cap.md) | Frozen Order-5 Witten–Bell (`8.4 MB`, `0.7 s`, `0.55 µs/tok`) hit **`1.9612` BPB**, beating `d1/16K` (`2.2354`) by `−0.273` BPB; all cap variants (`first-512`, `uncapped`, `triples`, `shuffled`) lost to `first-128`. | **KILLED / RETIRED** |
| **R3 Study A**: Subword `BPE-1024` + Online Adaptation | [r3-studyA-bpe-online.md](r3-studyA-bpe-online.md) · [bench_bpe_online.rs](../../rust_bitai/src/bin/bench_bpe_online.rs) | Subword WB (`1.933` BPB) beat BPE-1024 BitAi (`2.388–2.458`); Online WB beat Online BitAi by `0.42–0.54` BPB on Shakespeare/Python; 4-token drafting `< 1.5%` on natural text. | **KILLED / RETIRED** |
| **R3 Study B**: Zipfian L3 Crossover & x86_64 AVX2 | [r3-studyB-zipf-avx2.md](r3-studyB-zipf-avx2.md) · [bench_zipf_avx2.rs](../../rust_bitai/src/bin/bench_zipf_avx2.rs) | Real `text8` Zipfian hot columns shrink uniform speedups by `33–59%`; `Compact2Bit128` clears `1.10×` only once `i16` hits `2–4×` L3 (`1.33×` at `64K×1024`). | **MEMORY PRIMITIVE** |
| **R3 Path 4**: `Qwen3.6-35B-A3B-Escha-W2` Head-to-Head | [bench_escha_head2head.py](../../tools/bench_escha_head2head.py) | Upstream `EschaLabs/escha-mlx` hits **`33.23 tok/s` decode / `285.2 tok/s` prefill** on M3 Pro (clearing `≥ 30 tok/s` stop rule vs BitAi `20.6–20.9 tok/s`). | **SOLVED (ADOPT UPSTREAM)** |
| **R4 Bet 1**: Zero-Mul Log-Loss Mixer + Brown-Bit LUTs | [r4-bet1-brown-mixer.md](r4-bet1-brown-mixer.md) · [bench_bet1_brown_mixer.rs](../../rust_bitai/src/bin/bench_bet1_brown_mixer.rs) | Objdump-verified **0 `mul`/`imul`/`vpmul`** in hot loop; shift-only tax = **`+0.0010` BPB**; Brown-bit LUTs (`2A`, `9.79 MB`) hit **`1.6799` BPB** on fresh `96M..97M` confirm, beating **`lpaq1 1`** (`1.6940`) and using bytes `3.4×` better than suffix tables (`−0.0123` vs equal-byte control). Leaky ternary state (`2B`) lost (`+0.0086`). | **PARKED (STRONG COMPRESSOR)** |
| **R4 Bet 2**: Learned Equivalence Masks + XNOR + MDL | [r4-bet2-fuzzy-retrieval.md](r4-bet2-fuzzy-retrieval.md) · [bench_bet2_fuzzy_retrieval.rs](../../rust_bitai/src/bin/bench_bet2_fuzzy_retrieval.rs) | Plain `exact-cascade` (`1.7069` BPB) beat `adaptive-masks` (`1.7122`), `fixed-spaced` (`1.7276`), and `xnor-hamming` (`1.7433`); MDL automaton lost by `+0.023` BPB vs equal-byte suffix tree. | **KILLED / RETIRED** |
| **R4 Bet 3**: 1-Bit Hadamard XNOR Prefilter Attention | [r4-bet3-bet4-llm-probes.md](r4-bet3-bet4-llm-probes.md) · [bench_bet3_xnor_attn.py](../../tools/bench_bet3_xnor_attn.py) | `Qwen2.5-3B-4bit` attention is only `10%` at 4K / `16.5%` at 8K (`50%` at `L* ≈ 38K`); 1-bit fails (`70%` heads `< 0.90` mass, `+3.1–6.6%` PPL); Metal `popcount(xnor)` is `10.9×` faster at 64K (`44.6 µs`), but `argpartition` took `800.7 µs`. | **KILLED (1-BIT)** / 2-bit shelved for `≥ 32K` |
| **R4 Bet 4A + R5 Bet B1 + R6 Step 0**: **100% Zero-Multiply `XRAC` MLGRU** | [r4-bet3-bet4-llm-probes.md](r4-bet3-bet4-llm-probes.md) · [r5-betB1-m3-ablation.md](r5-betB1-m3-ablation.md) · [r6-step0-xrac-recall.md](r6-step0-xrac-recall.md) · [bench_r5_m3_ablation.py](../../tools/bench_r5_m3_ablation.py) | **Primary Survivor (`XRAC` = `fixR` half-octave complementary shift-leak `a ∈ [0.25, 0.9961]` + `fixA` CSD shift-norm + `fixC` 2-term CSD scales + ternary weights):** Eliminated the entire `+0.105` BPB zero-multiply tax. Across **2 seeds** (`d=192`, 1.3M params): **`2.1303` BPB** vs FP16-gated/RMSNorm/SiLU ternary `M1` **`2.1272`** (`+0.0031`, indistinguishable within `0.015–0.021` seed spread); **lag-32/128/256 recall = `100%/100%/98.8%` (s0) and `100%/100%/100%` (s1)** (beats `M1`); pure **`int32` forward parity `ΔBPB = −0.00059 / −0.00006`** (`99.92%` argmax agree, `max |int| = 22.7M` = `1.06%` of `2^31`). | **SURVIVOR #1 (PUBLISHABLE TRACK)** |
| **R4 Bet 4B**: Post-hoc Butterfly-WHT (`< 0.5 bpw`) | [r4-bet3-bet4-llm-probes.md](r4-bet3-bet4-llm-probes.md) | Best held-out activation `rel L2 = 0.43` (vs `< 0.15` bar); beaten by activation-aware SVD on 8/9 `SmolLM2-135M` matrices. | **KILLED / RETIRED** |
| **R5 Bet A + Bet C**: Contextual MLP Sparsity (M3 Pro & CPU) | [r5-betA-betB2-gpu-report.md](r5-betA-betB2-gpu-report.md) · [r5-betC-sparse-ternary-cpu.md](r5-betC-sparse-ternary-cpu.md) · [bench_r5_sparse_ternary_cpu.rs](../../rust_bitai/src/bin/bench_r5_sparse_ternary_cpu.rs) | Zero-shot SwiGLU is not sparse (`p=50%` needed for `+1.1%` PPL); Sparse 4-bit Metal MLP hits `4.07×` at `p=25%` (`4.90×` at `p=10%`) and beats Sparse `T128` (compute-bound base-3 decode). On EPYC Zen 5 cold DRAM (`617–919 MB`), Sparse `Compact2Bit128` hits `10.7–26.6×` vs FP16 (`4.2–6.1×` vs `Q4_0` at `p=10%`, `2.7–3.5×` at `p=20%`). | **ZERO-SHOT KILLED** (kernels kept as primitives) |
| **R5 Bet B2**: Distill `SmolLM2-135M` Attention → `O(1)` MLGRU | [r5-betA-betB2-gpu-report.md](r5-betA-betB2-gpu-report.md) · [bench_r5_distill_mlgru.py](../../tools/bench_r5_distill_mlgru.py) | `m3` trailed `m1` by only `+3.0%` PPL (`90.94` vs `88.25`, beating `m1` OOD) with `34.6 KB` constant state (`1,365–21,845×` smaller than KV), but single `d=576` vector state hit `3.07×` teacher PPL (`88.25` vs `28.79`). | **VECTOR-STATE DISTILL KILLED** |
| **R5 Bet D + R6 + R7**: Hierarchical Subword & Fixed Byte-Patching | [r5-betD-hierarchical-patch.md](r5-betD-hierarchical-patch.md) · [r6-flipped-patch-report.md](r6-flipped-patch-report.md) · [r7-patch-repair-report.md](r7-patch-repair-report.md) · [bench_r7_patch_repair.py](../../tools/bench_r7_patch_repair.py) | `Patch-32` + `V=256` byte decoder reached `15–18×` CPU / `5–8.4×` Hybrid speed at `16 KB`, and R7's 4-part repair revived global liveness (`Δshuffle`: `+0.002 → +0.56..+2.62` BPB), **but** per-patch local reset lost `+0.44–0.50` BPB to `Dense-BPE-4096` (`2.235` vs `1.795` even at `P=4`) and lost to stateful `Local-Only` (`2.171`). | **CLOSED / KILLED** (fixed-`P`, reset-local byte patching at `≤6M` / `20 MB`) |

### 7.2 Publishable Breakthrough Track — `XRAC` + Open-Source Custom Edge Silicon (Fable 5.2 Audit, Historical)

Full chip-architect audit saved in [fable-review-round7-2026-11-30.md](fable-review-round7-2026-11-30.md).

- **Defensible Publishable Claim:** **`XRAC` — a fully FP-free, multiplier-free (`0` `$mul` cells in synthesized RTL) `O(1)`-state recurrent language model** removing multiplies not just from ternary matvecs, but also from gating (`fixR`), normalization (`fixA`), and scaling (`fixC`), with bit-exact `int32` forward execution targeting **sub-milliwatt, on-chip-SRAM always-on edge co-processors** (iPhone keyboard / wake-word / intent / wearable / IoT tier, competing with Syntiant / ARM Ethos-U — *not* datacenter Nvidia Blackwell or DRAM-bound 3B iPhone NPU inference).
- **Separate Engineering Post:** Single-launch tiled Metal `T128` (`1.75 bpw`, `1.16–1.20×` faster than native MLX 4-bit at `4B+` shapes).
- **Two Mandatory Milestones Before Publishing (All on `boat.dev` CPU — Zero Local Mac Compute):**
  1. **Milestone 1 — ML Credibility Gate (Scaling Curve vs Real FP Baselines):**
     - Arms: `FP16 MLGRU`, `Small FP Transformer`, `M1` (ternary + FP gate), and `XRAC`, matched parameters across widths **`d = 192 / 384 / 512` (3 seeds each)** on converged `text8` + one subword task, plus **lag-1024 recall** and **`int32` accumulator headroom check at `d = 512`**.
     - **PASS:** `XRAC − M1 ≤ max(0.01 BPB, 1 seed-σ)` at every width; gap to `FP16 MLGRU` does not widen with `d` and stays `≤ 0.10` BPB / `≤ 10%` PPL; `|Δ int32| < 0.002` with `max |int| < 25%` of `2^31` at `d = 512`; lag-1024 recall `≥ 95%`.
     - **KILL:** `XRAC − M1 > 0.03` at `d = 512`, monotonically widening FP gap, or `int64` required.
  2. **Milestone 2 — Real Open-Source RTL Synthesis & Co-Simulation (Only if M1 Passes):**
     - Implement three apples-to-apples SystemVerilog tiles on `boat.dev`: **`XRAC`**, **`M1` (ternary matvec + mult/rsqrt/SiLU)**, and **`INT8` dense MAC GRU**.
     - Verify **Verilator bit-exact co-simulation (`0` mismatches over `≥ 100K` tokens)** against trained `int32` checkpoints, **Yosys `stat` (`0` `$mul` cells)**, **OpenROAD / OpenLane PnR on `sky130hd` (real PDK, `≥ 50 MHz`) & `asap7` (7nm predictive relative scaling)**, and **OpenSTA switching power using real-text VCD traces** + explicit labeled SRAM energy/area model.
     - **PASS:** `≥ 1.5×` smaller logic area and `≥ 1.3×` lower energy/tok vs `M1` tile (or `≥ 4×` energy/tok vs `INT8` tile with memory model included). If `< 1.2×` vs `M1`, honestly frame the headline as **"ternary + `O(1)`-state FP-free edge LM"** rather than "zero-multiply".

---

## 8. Verified Execution of Milestones 1, 2, 3, 3.5 & Phase-2 CPU-Scale R&D (`XRAC-v2`) (2026-11-30 → 2026-12-01)

All cloud compute ran on `boat.dev` CPU VMs (zero local Mac compute; every completed VM verified stopped). Fable 5.2 joint score progressed from **4/10** (M3 standalone) → **7/10** (M1 + M2 + M3.5) → **7.5/10** (with M4 4A + 4C).

### 8.1 Completed Milestones Ledger

| Milestone | Report & Code | Verified Key Results | Gate / Verdict |
|---|---|---|---|
| **M1 — Width Scaling (`d=192/384/512` + BPE-4096 + Lag-1024)** | [m1-xrac-scaling-report.md](m1-xrac-scaling-report.md) · [bench_m1_xrac_scaling.py](../../tools/bench_m1_xrac_scaling.py) | 48-run grid (`400` steps / `1.6M` tok, unconverged early-training budget). **G1 (`XRAC − M1`)**: byte `−0.126 / −0.078 / −0.057`, BPE `−0.0044` val (**PASS**). **G2 (`XRAC − FPGRU`)**: byte `+0.049 → +0.021 → +0.023` (flat, non-widening, **PASS**); BPE `+0.0394` BPB but `+11.38%` PPL (**hairline FAIL** vs 10%). **G3 (`int32` @ `d=512`)**: `|Δ| ≤ 0.00044`, `max|int| = 1.81%` of `2^31` (**PASS**, 13× headroom). **G4 (lag-1024 recall)**: **`100.0%`** at lags 32–1024 on both seeds (`k_max=8`, **PASS**). | **4/5 PASS · 0 KILL** (converged rerun needed before paper claim) |
| **M2 — Custom Silicon RTL + Sky130HD Synthesis & VCD Power** | [m2-xrac-rtl-silicon-report.md](m2-xrac-rtl-silicon-report.md) · `../../rtl_xrac/` | **Bit-exact RTL co-sim:** all **49,920** `text8` val tokens (`34.94M` tile calls, **`25,034,752` ints**, **`0` mismatches**, RTL BPB **`2.13774`** = Python); post-placement gate netlists also match RTL (`0` mismatches). **Yosys `stat`:** `xrac_tile` **`0 $mul, 0 $macc`** vs `m1_tile` `85` and `int8_tile` `101`. **Sky130HD (`L=16`):** mapped area **`540,850 µm²`** (**`3.68×` smaller** than M1, `3.75×` than INT8; `4.53–4.63×` post-placement), **`68.6 MHz`** post-placement (**`2.08×`** M1 `33.0 MHz`, `2.15×` INT8 `31.9 MHz`). **Simulated/modeled system energy/tok (`OpenSTA` + modeled Horowitz SRAM):** `1.28×` sim / `1.18×` clock-gated vs M1 (`< 1.3×`); **`2.09×` sim / `2.58×` gated vs INT8** (`< 4×` because Q16 `XRAC` streams 4-byte activations vs INT8's 1 byte). | **3/4 PASS** (Area/Clock crushed; Energy gate missed due to 4-byte activations) |
| **M3 + M3.5 — Bare-Metal `rv32ic` LUT-81 + `INT8 GRU` Baseline + Browser WASM** | [m3-esp32-xrac-demo-report.md](m3-esp32-xrac-demo-report.md) · [m3.5-xrac-lut-int8-wasm-report.md](m3.5-xrac-lut-int8-wasm-report.md) · `../../esp32_xrac/` | **Bit-exact:** `0 / 131,072` (Demo A) and `0 / 5,344,384` (Demo B) across `BRANCH`, `LUT16`, `LUT81`; `60/60` prompts bit-exact in standalone **134 KB `.wasm`** (`188 KB` single-file offline `esp32_xrac/wasm/index.html`, `0` imports). **Binary purity:** `0` `mul`/`div`/`float` across all 6 `rv32ic` ELFs, real `arduino-cli` ESP32-C3 ELF (`48%` DRAM), and all `2,118` WASM insns. **Speed (`rdinstret`):** `LUT81` cuts Demo B `2.53M → 903K` instr/tok (**`2.80×`**, **`2.21` instr/trit**; Demo A `3.10×`, **`1.96` instr/trit**) vs hardware-`mul` `rv32imc` `INT8-GRU` at `5.06–5.28` instr/weight! **Historical baseline *(3K-step GRU accuracy retracted in M5B)*:** Iso-byte `INT8-GRU (d=76, 135 KB)` uses `1.51×` fewer instr/tok (`600K`) and originally scored `53.2%` at 3K steps (later converged to `98.0%` at 12K in M5B; `d=128` hit `100.0%`). | **ALL GATES PASS · Accuracy Claim RETRACTED in M5B** |
| **Hardware Target Research (Apple ANE & CPU Scaling)** | [research-ane-npu-opus-2026-11-30.md](research-ane-npu-opus-2026-11-30.md) · [research-ane-npu-grok-2026-11-30.md](research-ane-npu-grok-2026-11-30.md) · [research-cpu-scale-opus-2026-11-30.md](research-cpu-scale-opus-2026-11-30.md) | **Unanimous Opus 5.5 + Grok 4.7 ANE verdict:** **NO** — Apple ANE is fixed FP16 MAC silicon with no `int32` datapath, ~0.19–0.4 ms dispatch floor, and DRAM weight streaming past ~2 MB working set. **Apple CPU (NEON)** is the right Apple target; **MCU + Custom ASIC** is where zero-multiply physically shrinks silicon. **CPU Scaling verdict:** pure scalar `XRAC` hits a recall wall at 1B+, motivating **`XRAC-v2-CPU`** (`int8` pow2 activations + `ReLU²` LUT + zero-mul matrix-state **`Shift-DeltaNet`**). | **STRATEGIC ALIGNMENT** |
| **M4 — Phase-2 CPU-Scale `XRAC-v2` (4A, 4B MQAR & 4C Roofline)** | [m4-xrac-cpu-scale-report.md](m4-xrac-cpu-scale-report.md) · [bench_m4_int8_shift_deltanet.py](../../tools/bench_m4_int8_shift_deltanet.py) · [bench_m4_cpu_scale_roofline.c](../../tools/bench_m4_cpu_scale_roofline.c) | **4A (`text8` `d=192`, 1,200 steps):** `I8` (`int8` pow2) = `2.1430` vs `Q16` `2.1385` (`+0.0045` BPB inside seed noise), peak acc drops **`3,160×`** (`23.1M → 7,312`); `I8R2` (`SQ_LUT` `ReLU²`) = `2.1273` (`p=15.6–20.5%`, 1 seed); zero-mul 1-token shift cuts **`DN4`** by **`−0.0695` BPB** (`2.2150 → 2.1455`, tying `Q16`, `Δ int = +0.00005`!). **4B (MQAR):** **`DN4`** hits `99.95%` (`P=8`), `99.68%` (`P=16`), `97.60%` (`P=32`), `82.10%` (`P=64`), `45.76%` (OOD `P=128`) with pure-int parity `|Δacc| ≤ 0.09 pp` (`FPTF`/`FPGDN` undertrained in 1,500 steps; "only DN4" retracted in M6). **4C (1.5B EPYC Zen 5 roofline microbenchmark, `39.5 GB/s`):** `74.7` dense / `95.1–96.7 tok/s` sparse-`w2` (`1.19×` mean vs dense; synthetic weights, not an end-to-end trained LLM) with **identical 64-bit hash `970c0568374bbfef`** across AVX-512, AVX2, dense, sparse, 1T, and 8T. | **4A, 4B (`DN4`), 4C PASS (M4B "only DN4" retracted in M6)** |

### 8.2 Historical Dec 1 Thesis *(Superseded by M8A–M11b — Do Not Cite As Current)*

Reviews saved in [fable-review-m3-esp32-2026-11-30.md](fable-review-m3-esp32-2026-11-30.md), [fable-review-joint-m1-m2-m35-2026-11-30.md](fable-review-joint-m1-m2-m35-2026-11-30.md), and [fable-review-m4-progress-bitnet-2026-12-01.md](fable-review-m4-progress-bitnet-2026-12-01.md).

- **Retired Dec 1 Thesis:** The earlier *"one bit-exact program across every target at BitNet-class quality per parameter"* framing was **retired** after M8A (`DN4` `62.08` vs `BitNet` `52.72` PPL), M9 (`A2` `+53.44%` `0-mul` body tax), and M10b-pre (`P5` no detectable distant-context benefit for `DN4` on 16 docs). See §§9–10 for the current two-track thesis.
- **Parallel Next Steps (Closing to 8.5–9 / 10):**
  1. **Hygiene Pack (Cloud CPU, immediate):** Re-synthesize `xrac_tile` with M4's **8-bit pow2 activations (`M2-v2`)** to measure whether system energy vs INT8 crosses `3–4×` on Sky130; benchmark real **`microsoft/BitNet` (`bitnet.cpp` 2B4T)** on the same EPYC Zen 5 VM + measure real `ReLU²` `down_proj` sparsity speedup on 2B4T; complete 3-seed `I8R2` and converged `INT8 GRU` baselines.
  2. **Decisive Non-Toy Scale Experiment (`30–100M` BPE, `0.3–1B` tokens, GPU):** Head-to-head matched-budget comparison of `Float Transformer` vs `BitNet-b1.58 Transformer` vs `I8R2` vs `HYB` (`XRAC + Shift-DeltaNet`) on PPL + beyond-window recall (Pass: `HYB` within 5% PPL of BitNet-b1.58 and `|int − sim| ≤ 0.002`).
  3. **Physical Edge Hardware:** Measure wall-clock `tok/s` & `mJ/tok` on a real $5 ESP32-C3 board on a public intent benchmark (SNIPS / MASSIVE-en).

---

## 9. Milestones 5A–10b-pre — Falsification, Estimated Silicon Results, Retractions & Lazy-Decay Qualification (2026-12-01 → 2026-12-02)

All completed M5A–M10b-pre cloud runs executed strictly on `boat.dev` CPU VMs (zero local Mac compute; every completed M5A–M10b-pre VM was stopped and verified via `boat list`). **Training vs. inference note:** XRAC and `DN4` are trained in PyTorch with standard float STE gradients and executed 100% multiply-free & float-free in integer arithmetic; all power figures below are simulated (`OpenSTA`) or modeled (Horowitz SRAM / iCE40 datasheet) — no physical board power has been measured yet. Reviews are distinguished between repo-reading code audits (`astra-review-*.md`, `fable-review-*.md`) and summary-based strategic reviews (`fable/grok/opus-review-scaling-llm-2026-12-01.md`).

### 9.1 Completed Milestones 5A–10b-pre Ledger

| Milestone | Report & Code | Verified Key Results | Verdict / Status |
|---|---|---|---|
| **M5A — 8-Bit `xrac_tile_i8.sv` (Sky130HD) + Real `bitnet.cpp` 2B4T Sparsity Audit** | [m5a-xrac-i8-rtl-and-bitnet-report.md](m5a-xrac-i8-rtl-and-bitnet-report.md) · `../../rtl_xrac/{xrac_tile_i8.sv,tern_lane_i8.sv}` · `../../tools/bench_m5a_bitnet_sparsity.*` | **`xrac_tile_i8.sv`:** **`0 / 29,163,520`** RTL mismatches on 49,920 `text8` val tokens (`2.14323` BPB = Python), **`0 $mul`**, `0 / 6,336` post-placement gate mismatches. `E_act+state` drops **`2.3×`** (`4.94 → 2.14 µJ`), lifting modeled system energy to **`1.44×/1.40×`** vs M1 and **`2.35×/3.06×`** vs INT8 (`3.06×` includes projected clock gating; `3.14–3.18×` at 10–50M). **Real `bitnet.cpp` 2B4T (`1.19 GB`, 4-vCPU EPYC):** `56.5 → 26.1 tok/s` (`ctx=128→4096`); tied FP16 `lm_head` is **`55.3%`** of bytes (`ffn_down` only `11.2%`). Despite `65–67%` zero `I8_S` codes, bit-exact sparse skipping ran **`0.93–0.97×` (SLOWER)** at 4T (`−0.2% to −0.5%` Amdahl E2E). | **RTL PASS · Unstructured CPU `ReLU²` Skipping & `bitnet.cpp` ReLU²-Skip PR RETIRED** |
| **M5B — Matched-Budget BPE-4096 + Converged 12K `INT8 GRU` + 3-Seed `I8R2`** | [m5b-converged-bitnet-vs-xracv2-report.md](m5b-converged-bitnet-vs-xracv2-report.md) · [bench_m5b_converged_scale.py](../../tools/bench_m5b_converged_scale.py) | **BPE-4096 (`d=384`, 7.87M params, 6.14M tokens = `0.78 tok/param`, 1 seed — early training):** `XRAC-I8R2` `115.7` & `DN4-I8R2` `117.9` vs LR-swept `FP` `133.4` & `BitNet` `135.2` PPL (`|Δ BPB| = 0.00004` at `T=2048` for `DN4`; superseded by M8A within-run crossover). **12K `INT8 GRU` on Demo B:** `d=76` jumped `53.2% → 98.0%`, `d=128` hit **`100.0%`** (retracting `"99.2% vs 53.2%"`). **3-seed `I8R2` (`d=192`):** `2.1315 ± 0.0064` vs `Q16` `2.1403 ± 0.0077` (competitive BPB, `t≈−1.5`, no formal equivalence claim; robust `−21%` active cols). | **INT8 GRU Claim RETRACTED · Early LM Lead Superseded by M8A** |
| **M6 — 3-Seed Fair Shifted-MQAR + Literal 0-Mul `RV32IC` `DN4` + Sky130 `dn_head_tile.sv`** | [m6-fair-mqar-and-dn-rtl-report.md](m6-fair-mqar-and-dn-rtl-report.md) · [bench_m6_fair_mqar.py](../../tools/bench_m6_fair_mqar.py) · [dn4_zero_mul_verify.c](../../tools/dn4_zero_mul_verify.c) · `../../rtl_xrac/dn/` | **Part 1 (Fair MQAR, 3 seeds):** 1-token shift is the mechanism for *every* arm (retracting M4's *"only DN4 learns MQAR"*); at `d_k=32`, 0-mul `DN4` is within `3.1 pp` up to `P=32` and trails `Float-DN4` by `−13.2 pp` mean at `P=64`. **Part 2 (`RV32IC` `m=false`):** trained `DN4` produces **identical FNV-64 `064b385f36a9a42b`** across Python ↔ `x86_64` (UBSan) ↔ bare-metal `rv32ic` (`0` mul/div/rem/float, `0` helper calls) on 4,480 tokens (`0 / 17,920` state mismatches; state kernel = `8.9%` of retired RV32IC software insns). **Part 3 (`dn_head_tile.sv` vs `gdn_head_tile.sv`, Sky130HD — head-step only, paired DN4 trace):** **`0` vs `64 $mul`**, `0 / 10,752` Verilator mismatches, **`3.22×` fewer logical 1024-bit state-SRAM row transactions** (`39.8` vs `128`), **`2.4×` smaller mapped logic**, **`2.0×` lower latency**, **`7.66×` lower estimated logic energy** (GDN VCD covers 112.8 steps, heads 0–2), **`4.45×` lower estimated head-step memory-inclusive energy** (`101.8` vs `453.0 nJ`, 130 nm; post-placement ideal clock, modeled SRAM; M10 hardens control). | **Part 2 & Part 3 PASS (Superseded by M10b) · Part 1 Honest Retraction** |
| **M7 — $0 Cloud `iCE40UP5K` 0-DSP KWS (Google Speech Commands 12-Class)** | [m7-ice40-zero-mul-kws-report.md](m7-ice40-zero-mul-kws-report.md) · `../../fpga_kws/` | **Routed real `iCE40UP5K-SG48` fit `kws_top_up5k` (`0 / 8` `SB_MAC16`):** `5,079 / 5,280` LCs (96%), `27/30` EBR, `4/4` SPRAM, `14.6 MHz` routed timing estimate for 12 MHz target (1 MHz PDM, 15.625 kHz PCM, 256-sample internal hop, `kw_valid` asserted every 64 frames; `*.bin` gitignored and regenerated via `fpga_kws/run_hw.sh fpga`). **5-target identical intermediate-word hash `f911ab07d533187b`** (Python ↔ x86 ↔ `rv32ic` ↔ `wasm32` ↔ Verilator RTL of `kws_system`) on 20 real PDM clips (`0` mismatches). **Official 4,890-clip test acc:** **`95.24%`** integer eval (**`94.79%`** through PDM→CIC→0-mul FFT→XRAC) vs `DS-CNN-64` `94.29%` & `DS-CNN-144` `95.19%` (which overflows SPRAM). **Honest falsifications:** Equal-FAR **FAIL** vs `DS-CNN-144` (`−14 to −24 pp` TAR over 3.78 h negatives); time-shared 1-MAC INT8 core uses fewer LCs (`1,768` vs `2,753` LCs); power is `0.8–3 mW` datasheet estimate. | **Hardware & Hash PASS · FAR & LUT-Area Falsified · Defer Board Until Continuous FAR Fixed & M10 Done** |
| **M8A — Gate A1: Token-Budget Survival (`FineWeb-Edu` `32.77M` Position-Disjoint Tokens) + Missing `FP-GDN` Baseline** | [m8a-token-survival-and-fpgdn-report.md](m8a-token-survival-and-fpgdn-report.md) · [bench_m8a_token_survival.py](../../tools/bench_m8a_token_survival.py) | `4.205M` params (`d=256, H=4, d_k=64`), `32.77M` position-disjoint FineWeb-Edu tokens (`7.8 tok/param`, 1 seed). Within-run crossover: `DN4` led at `1.5M` (`−27.2%` vs BitNet), crossed behind by `6M`, and finished **behind every baseline**: `FPTF` **`45.82`**, `FPGDN` **`45.87`**, `BITNET` **`52.72`**, `DN4` **`62.08`** (`+17.8%` vs BitNet, **`+35.3%` vs `FPGDN`**). **Passes:** flat position-bucket `8×` PPL (`DN4 −1.2%`, `FPGDN −1.8%` vs RoPE `+275%`, BitNet `+149%` across 16 docs; paired same-suffix history check subsequently closed in M10b-pre `P5`), pure-int parity (`+0.00017 / −0.00073` BPB at `T=256/2048`), and post-write `int16` block-exponent probe (`+0.00049` BPB at `T=2048`, `0.3–0.6%` clipping flagged for pre-write renorm). | **G1 & G2 KILL (No GPU Spend on Pure `DN4`) · G3 & G4 PASS** |
| **M8B — Gate A2: MQAR Recall Anatomy + 0-Mul 4-Tap `conv4` + `3:1` SWA Hybrid + `int16` State** | [m8b-mqar-anatomy-conv4-hybrid-report.md](m8b-mqar-anatomy-conv4-hybrid-report.md) · [bench_m8b_mqar_anatomy_hybrid.py](../../tools/bench_m8b_mqar_anatomy_hybrid.py) | **Anatomy (`d_k=32`, 1 seed):** individual quantizers lose `−1.6` to `−3.8 pp` (`−10.9` sum) vs `−25.4 pp` combined (interaction not allocatable from single-factor arms on 1 seed). **Wide + `0-mul conv4` rescue:** at `d=256/H=2/d_k=128` + `0-mul conv4` (`K=8`, `conv_init` pre-aligns `k` to `t−1`, state **`5.33×`** wider than M6), float sim scores **`99.99%`** (`P=64`) and **`95.69%`** (`P=128` OOD); on the 128-seq P=128 subset, **`95.54%` sim / `95.48%` int32 / `95.49%` block-exponent int16** (`d_k=128` vs `conv4` confounded). **`0-mul conv4` multi-gap (`P=32`):** `95.0 / 98.0 / 86.6 / 1.3%` (strict Gate 2 FAIL at `gap=2`). **`3:1` SWA hybrid:** strict Gate 3 KILL (`gap=2` `78.8%`; float control failed to train), zeroed SWA mixer changed eval acc by `≤ 0.2 pp`. **`int16` block-exponent state (numerical feasibility):** **`≤ 0.05 pp`** delta (`P=16..128`), proposed packed layout halves mantissa bytes + 1 B/head (`65,538 B/layer` wide vs `24,576 B/layer` narrow M6 int32); rescale traffic priced in M10a/M10b-pre. | **Gate 1 & Gate 4 PASS · Gate 2 & Gate 3 Strict FAIL/KILL** |
| **M9 — FineWeb-Edu 4-Recipe Ablation + Zero-Clip Pre-Write `int16`** | [m9-lm-quantizer-ablation-report.md](m9-lm-quantizer-ablation-report.md) · [bench_m9_lm_ablation.py](../../tools/bench_m9_lm_ablation.py) | `32.77M` position-disjoint tokens (`8,000` steps, `4.21M` params, `d_k=64`, 1 seed, matched `2.1156` reproduction). `A1` (`Float-DN4+conv4+ReLU²` bundle): **`40.98`** PPL (`−10.65%` vs M8A `FPGDN` `45.87`, `−10.56%` vs `FPTF` `45.82`, LR at top grid edge `4e-3`); `A2` (`0-mul` body + FP/int8 head): **`62.89`** (`G1 KILL`, `+53.44%` body bundle tax vs `A1`; post-train per-row `int8` head `+0.0000` BPB); `A3` (100% `0-mul` + conv4): **`67.28`** (LR-confounded vs `A2`); `A4` (`BitNet-1.58` + float GDN): **`52.90`** (`G3 FAIL` by `0.18` PPL vs `52.72`; paired suffix check subsequently closed in M10b-pre `P5`). `G4 PASS` (arithmetic proof): **`0` clipped writes** across `408.9M` (`T=256`) and `67.1M` (`T=2048`) nominal `K×d_v` writes, `\|i16 − i32\| ≤ 0.00053` BPB (`i16pre` uses per-token whole-head scans). | **G1 KILL · G3 FAIL · G4 PASS (Paired Suffix Closed in M10b-pre)** |
| **M10a — Lazy-Decay Block-Exponent `O(K)` State + Multi-Seed Iso-Recall Pareto (`d_k ∈ {32, 64, 128}`)** | [m10a-lazy-decay-pareto-report.md](m10a-lazy-decay-pareto-report.md) · [bench_m10a_lazy_decay_pareto.py](../../tools/bench_m10a_lazy_decay_pareto.py) | 38 multi-seed runs (`n=3` on `C64/C128/H64/H128/J64/J128`, `n=2` elsewhere). **G1 PASS:** `B=4/2-term` lazy-`i16` max `\|Δ\| = 0.05 pp` on `DN4_conv4` (`0` clips, `6.4–15.0%` rescale rate counted). **G2 PASS (buffered):** `0` mismatches over `55,296` trained head-steps in both `i32` & `lazy-i16`. **G3 PASS (`d_k=32`, `95.3%` vs `94.3%`, `n=2`):** **`3.25×` Trace A / `3.88×` Trace B** frozen logical bytes/head-step (`1.80×` under post-hoc unbuffered `LA_lazy`). **G3 STRETCH PASS (`d_k=128`, `100.0%` `P=64` / `95.1%` `P=128` vs `99.9%/94.9%`, `n=3`):** **`7.97–8.35×`** frozen (`7.00–7.34×` unbuffered; **`≥ 4.63×`** under harshest sensitivity). Trace A scaling `3.25× → 5.14× → 7.97×` (`d_k = 32 → 64 → 128`). Exposed M6 layer-0 bias (`20.8%` all-layer no-decay) & `B=4` (~11% RMS) vs `B=16` (~2% RMS) + active-only `λ` underflow edge case (fixed in M10b-pre). | **G1, G2, G3 & STRETCH PASS** |
| **M10b-pre — Pre-Route Qualification (`dn_unbuf_b16` vs `gdn_la_i16`, `d_k=128`) + FineWeb-Edu LM Portability & Paired Suffix NLL** | [m10b-preroute-qual-report.md](m10b-preroute-qual-report.md) · [bench_m10b_preroute_qual.py](../../tools/bench_m10b_preroute_qual.py) · `../../results/m10b_preroute/` | **P1 PASS:** `122,880` trained head-steps + 4 directed long-`β=0` tests + 5 directed DN edge cases + 4 synthetic GDN tests + 6 frozen `.npz` RTL archives (`18,803,069 B`, `0` mismatches, `0` clips, `0` λ sat). **P2 PASS (`n=3`, fresh draw `9001+P`):** `C128` unbuffered extrema `B=16/3-term` **`99.97% / 95.41%`** vs deployed 16-bit lookahead `H128` **`99.97% / 95.09%`** (`max \|B16−i32\| < 0.025 pp`, observed `0.0244 pp`). **P3 PASS:** **`7.26×`** pooled physical state-SRAM byte reduction at `P=64` (`6.96×` at `P=128`), `0` vs `~113k` conditional datapath multiplies/step. **P4 PASS (`d_k=64`, 1 seed, 4,000 steps):** numerical/BPB portability `+0.00017 / +0.00012` BPB at `T=256/2048` (`0` clips, `81,920` LM head-steps `0` mismatches; real old-row underflow `806.8–835.0`/rescale). **P5 REPORTED (honest negative):** `[1024, 2048)` suffix NLL across 16 docs (1 seed, 4,000 steps) shows `A4` `−0.00226` nats/tok (`14/16` better) vs `DN4` **`+0.00310`** (`3/16` — no detectable distant-context benefit for `DN4`). | **P1–P4 PASS · P5 REPORTED · Track 1 = 8.0/10** *(frozen artifacts cleared; Astra certification script hold open for future runs)* |

### 9.2 Explicit Retractions & Retired Dead Ends (Do Not Re-Cite)
1. **Retracted — Demo B `"99.2% vs 53.2%"` MCU accuracy edge:** Converged 12K-step `INT8 GRU` hits `98.0%` (`d=76`, `~600K` instr/tok vs XRAC `903K`) and `100.0%` (`d=128`). XRAC's MCU win is `0` multiplies / `1.96–2.21` vs `5.06–5.28` instr/weight, not accuracy or iso-byte whole-token instruction count.
2. **Retracted — M4 `"only DN4 learns MQAR"`:** M6 showed the 1-token half-channel shift enables every architecture.
3. **Retracted — M5B `"DN4 beats BitNet by −12.8% PPL"`:** M8A's within-run crossover showed `DN4` losing its early lead (`−27.2%` at 1.5M → `+18.4%` behind BitNet at 32.77M).
4. **Retired — Unstructured CPU `ReLU²` skipping & `bitnet.cpp` `ReLU²`-skip PR (M5A):** Lost at 4T (`0.93–0.97×`); tied FP16 `lm_head` (`55.3%` of bytes) dominates 2B4T decode. *(Distinct from the M11a `Q8_0` tied-head diet below, which passed H1 on x86 and has its own upstream checklist.)*
5. **Retired — Host-side AirPods / Apple Watch / Apple ANE demos:** Commercial host CPUs/NPUs have free SIMD/FP16 multipliers ([fable-review-airpods-pods-2026-12-01.md](fable-review-airpods-pods-2026-12-01.md), [grok-review-airpods-pods-2026-12-01.md](grok-review-airpods-pods-2026-12-01.md)).
6. **Falsified — `"0-mul beats INT8 in LUT area / equal-FAR on iCE40UP5K"`:** Single-MAC INT8 uses fewer LUTs (`1,768` vs `2,753` LCs) and `DS-CNN-144` wins equal-FAR; XRAC's iCE40 strengths are streaming throughput per cycle, 270K param fit in 128 KB SPRAM, and 0-DSP bit-exact portability.
7. **Failed quality gates (M11a):** `Q4_0` tied head (`+3.57%` PPL) and uncorrected two-stage shortlist for full-distribution scoring (`+23.6%` fallback PPL, `−3.20 pp` HellaSwag).

---

## 10. Dec 2–3 Update: M11a Completed, In-Flight M10b-route & M11b, Real-World Applications & Gated Next Steps

Independent reviews: [astra-review-m10b-pre-fixes-2026-12-02.md](astra-review-m10b-pre-fixes-2026-12-02.md) · [fable-review-m11a-2026-12-02.md](fable-review-m11a-2026-12-02.md) · [astra-review-m11a-2026-12-02.md](astra-review-m11a-2026-12-02.md) · [fable-scale-cpu-llm-ideas-2026-12-02.md](fable-scale-cpu-llm-ideas-2026-12-02.md) · [astra-scale-cpu-llm-ideas-2026-12-02.md](astra-scale-cpu-llm-ideas-2026-12-02.md) · [fable-breakthrough-proposals-2026-12-03.md](fable-breakthrough-proposals-2026-12-03.md) · [astra-breakthrough-proposals-2026-12-03.md](astra-breakthrough-proposals-2026-12-03.md) · [fable-applications-next-steps-2026-12-03.md](fable-applications-next-steps-2026-12-03.md) · [astra-applications-next-steps-2026-12-03.md](astra-applications-next-steps-2026-12-03.md).

### 10.1 Completed & In-Flight Entries (`2026-12-03 07:25 CET`)

| Milestone | Status & Links | Verified / Live Results | Verdict / Caveats |
|---|---|---|---|
| **M11a — `bitnet.cpp` 2B4T Output-Head Diet** | **COMPLETE** *(VM `bx_m995cs9y` stopped)* · [m11a-bitnet-head-diet-report.md](m11a-bitnet-head-diet-report.md) · `../../tools/m11a_head_diet/` · `../../results/m11a_head_diet/` | **`H1 PASS` (`Q8_0` tied head):** **`1.270×`** interleaved median @ 4T `d=128` (`1.109–1.337×` across 8 paired rounds; sequential `1.339×`), WikiText-2 PPL **`+0.015%`**, HellaSwag **`±0.00 pp`**, WinoGrande **`+0.47 pp`**, top-1 agree `97.12%`, **`−307.8 MB`**, stock binary, all 331 non-head tensors SHA-256 identical. `Q4_0` failed (`+3.57%` PPL). **`H2 NEITHER` (C++ calibrated INT8 shortlist, `r=128, M=2048`):** `1.606×` @ 4T (`1.728×` @ 8T), `98.97%` top-40 recall (`99.68%` @ `r=256`), `+23.6%` fallback PPL, `−3.20 pp` HellaSwag. | **Track 2 Engineering Win (`4/10` Fable, `5/10` Astra).** All audit fixes applied (`--verify-manifest` passes 148/148 files). Not upstream-PR-ready yet pending `77.3` baseline PPL audit, ARM NEON check, and quiet bare-metal run. |
| **M10b-route — Post-Route Sky130HD Closure** | **IN FLIGHT** *(VM `bx_7pc3w2dr`, live snapshot `2026-12-03 07:25 CET`)* · [Frozen Contract](bitai-10-of-10-breakthrough-plan.md) | All **9 RTL** bit-exactness runs pass (`0` mismatches; `0` vs `40` vs `8 $mul`; cycle ratios `10.0–10.5×` vs GDN-40 / `23.2–24.3×` vs GDN-8 — *not energy*). OpenRAM VLSIDA Liberty failed credibility audit → routed **latch-array slice** closed at `0` DRC + SPEF. `DN` & `GDN-8` post-CTS `0.00 ns` slack; detailed routing & gate-level SAIF replays still running. | **Preliminary snapshot — `R3/R4` energy verdicts OPEN.** Reconcile raw STA slack and deadline misses directly before accepting automatic verdicts. |
| **M11b — `A1` Deconfound + Sparse-Key LM Gate** | **IN FLIGHT** *(VM `bx_z32zvcft`, live Seed-0 snapshot `2026-12-03 07:25 CET`)* | LR sweeps complete (edges resolved). **Seed 0 only (not final):** `A1` dense float (`4e-3`) **`40.98`** PPL / suffix `−0.029` nats/tok `[−0.046, −0.014]` vs tuned `FPGDN` (`6e-3`) **`45.50`** / `−0.007` vs `A1_topk8_dk64` (`6e-3`) **`49.18`** (`+20.0%`) vs `A1_topk8_dk256` (`6e-3`, `H=1` confound) **`54.20`** (`+32.2%`). | **Preliminary Seed 0 only — `L1–L3` verdicts OPEN** pending Seeds 1–2 and leave-one-out wave (`A1_shift`, `A1_swiglu`, `A1_ogate`). |

### 10.2 Real-World Applications & Gated Next Steps (Converged Dec 3 Consensus)
- **Track 1 (`8.0/10` on M10b-pre → targeting `9.5/10` end-to-end):** Highest-fit real-world applications are **(1) DVS event-camera gesture / AR wake** (leveraging bit-exact `O(1)` idle skipping `n·Δλ` across silent bins), **(2) intermittent event-flagged industrial/wearable sensor state tracking**, and **(3) 0-DSP FPGA acoustic wake (`iCE40UP5K`)** where DSP blocks are reserved/absent. Post-Gate-0 order: test software-only **`4+4` Shared+Private integer keys** on the unmodified `dn_head_tile_v2` (fallback: Block-WTA softmax STE) and pursue the **end-to-end DVS gesture system** if `M10b-route` energy & idle-leakage budgets support it.
- **Track 2 (`4–5/10` on M11a; M11b in flight):** Usable today on tested x86 stack: **`Q8_0` tied head** for bandwidth-bound 1–3B CPU ternary LLMs (after baseline/NEON/quiet-host verification). Post-M11b LOO decision tree: **Branch A** (mixer/lag-key wins → multi-lag induction key bank `{1,1,2,4}` + cumulative dyadic decay dense `A1`) vs **Branch B** (`SwiGLU`/gate wins → mass-corrected evicted-history associative memory on a frozen `0.5–1B` pretrained LLM). If M11b Seeds 1–2 confirm Seed 0, permanently retire hard Top-8 sparse keys as sole LM memory, the LM mega-state `PK-DN` sweep, sparse LM retrofit distillation, and sparse LM Triton kernels.
- **Gate 0:** Launch **no new VM** until both `M10b-route` and `M11b` finish, confirm VM shutdown via `boat list`, and complete independent Fable 5.2 + Astra artifact audits. See [bitai-10-of-10-breakthrough-plan.md](bitai-10-of-10-breakthrough-plan.md).




