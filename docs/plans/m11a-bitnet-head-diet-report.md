# Milestone 11a: real `bitnet.cpp` 2B4T output-head diet (Q8_0 / Q4_0 head, two-stage low-rank INT8 shortlist)

Evidence: `results/m11a_head_diet/` (generated tables in `report_tables.md`, machine-readable data in `summary.json` and
`*_raw.json`, every raw log under `logs/`, sha256 `manifest.json` checked with `--verify-manifest`: 148 files, 0 mismatches,
0 missing cells). Tools: `tools/m11a_head_diet/`. Every number below comes from one of those files.

## 0. Verdicts

| hypothesis | gate cell: tg64, 4T, d=128 (interleaved median, 8 paired rounds) | quality | verdict |
|---|---|---|---|
| **H1, Q8_0 head** | **1.270×** median on this 4T, d=128 benchmark (observed range across 8 rounds: **1.109–1.337×**; 5/8 ≥ 1.25×, 8/8 > 1.10×; sequential matrix 1.339×) | PPL **+0.015 %**, HellaSwag **±0.00 pp**, WinoGrande **+0.47 pp**, top-1 agree **97.12 %** | **PASS** (clears 1.25× median gate; min round 1.109×) |
| H1, Q4_0 head | 1.494× (range 1.306–1.523; sequential 1.364×) | PPL **+3.57 %** (> +2.0 % kill line), HellaSwag −0.10 pp, WinoGrande ±0.00 pp | fails PASS on PPL; meets the PPL kill condition for this format |
| **H1 overall** | | | **PASS** (Q8_0 passes; the kill rule needs *both* formats to fail) |
| **H2, shortlist** (pre-selected: calibrated r=128, M=2048) | **1.606×** (range 1.564–1.816; sequential 1.543×) | top-40 recall **98.97 %**, HellaSwag **−3.20 pp**, WinoGrande −1.42 pp, PPL (fallback) **+23.6 %** | **NEITHER** (no PASS: speed < 1.70×, recall < 99.0 %, downstream drop > 1.0 pp; no KILL: speed ≥ 1.30×, recall ≥ 97.0 %) |

**Bottom line.**
1. **A Q8_0 tied embedding/head is a stock-binary x86 win (307.8 MB smaller file) with no detected downstream drop on these items.** All 331 non-head tensors (210 `I2_S` matrices + 121 `F32` normalization/scale tensors) are byte-identical (SHA-256 verified). The stock `bitnet.cpp` binary loads the result unpatched. On this 4T, depth-128 benchmark, decode hits **1.270× median** (observed range `1.109–1.337×` across 8 paired rounds; sequential 1.339×) with small distribution shift (PPL +0.015 %, KLD 0.0023, top-1 agreement 97.12 %, HellaSwag ±0.00 pp, WinoGrande +0.47 pp).
2. **Q4_0 is faster but costs 3.57 % PPL.** It fails.
3. **The two-stage shortlist is real but lands on NEITHER under its frozen gates.** It runs as a C++ GGML graph patch inside `bitnet.cpp` and gives the largest decode gain measured here: 1.606× at 4T, 1.728× at 8T, 1.441× at 1T. It misses on quality: top-40 recall is 98.97 %, while tokens outside the shortlist only get the rank-128 stage-1 score, inflating fallback PPL by +23.6 % and costing −3.20 pp on HellaSwag.
4. **Plain (uncentered) SVD fails; hidden-state-calibrated SVD predicts leading logits well on this distribution.** Like-for-like at `M=2048`, calibrated SVD raises top-40 test recall from **88.79 % → 98.97 % at r=128** and **93.98 % → 99.68 % at r=256** (capturing 99.3 % vs 43.8 % of expected logit energy at r=256), while still missing 11.2 % of tail targets and leaving full-distribution fallback PPL degraded.

## 1. Setup

- **Machine.** One boat.dev `large` VM: 8 vCPU AMD EPYC (Zen 5, family 26 model 2), AVX-512 + AVX512-VNNI + AVX-VNNI,
  32 MiB L3, 16 GB RAM, Ubuntu 24.04, clang 18.1.3. It is shared hardware. **STREAM-style read bandwidth** (`roof512 bw`,
  pinned): ~35 GB/s at 1T, 56–63 GB/s at 4T, 74–88 GB/s at 8T. That is well below the M5A host (145 GB/s at 4T), so
  absolute tok/s is not comparable with M5A. (The 1T row in `report_tables.md` has extra samples because `roof512 bw`
  also prints a 1T line on every multi-thread run.)
- **Software.** `microsoft/BitNet` `0b341e58`, `llama.cpp` fork `390c3077` (same as M5A), I2_S x86 build
  (`setup_env.py`'s cmake line, `-DBITNET_X86_TL2=OFF`).
- **Model.** Official `microsoft/bitnet-b1.58-2B-4T-gguf` `ggml-model-i2_s.gguf`, 1,187,801,280 B, SHA-256 `4221b252…2c162`,
  identical to `results/m5a_hygiene/bitnet/versions.txt`.
- **Arms.** `fp16`, `q8_0` and `q4_0` run on the **stock** binaries (copied before patching and run with their own
  `LD_LIBRARY_PATH`). `sl` runs on the patched build.

| arm | GGUF | bytes | sha256 (prefix) |
|---|---|---|---|
| fp16 (baseline) | `ggml-model-i2_s.gguf` | 1,187,801,280 | `4221b252fdd5fd25` |
| q8_0 | `head_q8_0.gguf` (repacked) | 879,986,880 | `84de046ff4a92d8f` |
| q4_0 | `head_q4_0.gguf` (repacked) | 715,819,200 | `9da564b06a8791e2` |
| sl | `head_q8_0.gguf` + sidecar `shortlist_cal_r128.gguf` | + 18,098,400 | `edfbe147e5662f5f` |

GGUFs are not committed. Their sizes and hashes are in `manifest.json → models_not_committed`.

## 2. What was built

**`tools/m11a_head_diet/gguf_repack_head.py repack`.** A raw GGUF v3 surgeon. It copies the KV block and the byte span of
every tensor except `token_embd.weight` verbatim, so all 331 non-head tensors (210 `I2_S` matrices + 121 `F32`
normalization/scale tensors, plus trailing scales and padding) are untouched. It re-quantizes
the tied FP16 `token_embd` with gguf-py's reference Q8_0 / Q4_0 quantizers, then re-parses the output and **verifies
(via explicit `RuntimeError`, never bypassed by `python -O`) the SHA-256 of all 331 non-head tensors**. The body digest is
`79f8451f…` for both repacks. Head sizes: 656.7 MB → 348.9 MB (Q8_0, −307.8 MB file size)
and → 184.7 MB (Q4_0). Relative RMSE of the head is 0.57 % (Q8_0) and 9.1 % (Q4_0). **No `bitnet.cpp` change is needed
for stage (a).** The stock loader and kernels accept a Q8_0 / Q4_0 `token_embd` (get_rows for input, `mul_mat` for the head).

**`gguf_repack_head.py sketch`.** Exact truncated SVD through the float64 Gram matrix (`E^T E = V S² V^T`, `U_r S_r = E V_r`).
It writes a sidecar GGUF holding `m11a.v` (F16, n_embd×r) and `m11a.sketch` (Q8_0, r×n_vocab). `--calib` gives the
**calibrated** variant. It minimises `E‖E h − A Pᵀ h‖²` over the hidden-state distribution: `C = E[h hᵀ]` is estimated
from 8,192 output positions of **WikiText-2 train**, then the SVD is taken of `E C^{1/2}`, with `P = C^{-1/2} W_r` and
`A = E C^{1/2} W_r`. Captured energy: plain SVD 36.9 / 43.8 / 54.2 % at r = 128 / 256 / 512; calibrated 99.0 / 99.3 /
99.6 % of expected logit energy (`logs/aux/sketch_*info.json`).

**`tools/m11a_head_diet/bitnet_head_diet.patch`.** A unified diff against `3rdparty/llama.cpp` `390c3077`, touching only
`src/models/bitnet.cpp` (**+140 / −1 lines**, matching `versions.json` diffstat). It is **env-gated**: without `M11A_SHORTLIST` the graph is the stock one. With it,
the lm_head becomes:
1. `z = mul_mat(m11a.v, h)` (F16, r-dim), then `s = mul_mat(m11a.sketch, z)`. This is the stock multi-threaded Q8_0 GEMV
   over all 128,256 rows, but r-wide: 17.4 MB at r=128.
2. A custom op does a per-column top-M with `std::nth_element` on a float copy plus a threshold scan, and emits sorted
   int32 indices.
3. An in-place custom op splits the vocab into contiguous per-thread ranges. For each shortlisted row it computes the
   **exact** `vec_dot` of the Q8_0 `token_embd` row with `h`, using the same `from_float` activation quantization as
   `ggml_mul_mat`, and writes the result over `s`. Rows outside the shortlist keep their stage-1 score (`M11A_FILL=approx`,
   the deployed mode) or get `-inf` (`M11A_FILL=ninf`).

`M11A_DUMP` writes `h` and the shortlist for the recall audit. **Validation.** A numpy re-implementation of stage 1
(F16 `h`, q8_0 `z`, dequantized sketch) selects the same shortlist as the C++ op (set overlap 0.999997 over 4,096 tokens).
The numpy fallback PPL on the dumped tokens (118.06) matches what the C++ run printed (118.0547). Note: NumPy reranks
with FP32 `h` against dequantized Q8_0 weights whereas C++ quantizes `h` for `vec_dot`, so this validates selection and
aggregate scoring on the measured `approx` path without proving per-logit equality or the unused `ninf` mode (the patch
remains strictly experimental — missing sidecar-vocab shape checks, LoRA bypass, global singleton lifetime, and an
end-pointer UB bug in the unused `ninf` loop).

**`tools/m11a_head_diet/bench_m11a_head_diet.py`.** Resumable orchestration (stages
`calib select dump ppl kld downstream extra gate bench sweep perf env`), the recall audit, the report generator, and
`--manifest` / `--verify-manifest` (non-zero exit on any hash mismatch, unlisted file, macOS home-path leak, missing
required cell including all 80 `gate_interleaved.jsonl` records and 1,267 WinoGrande items, or recomputed-gate mismatch).
`vm_setup.sh` and `vm_prep.sh` hold the VM steps. Caveat: `vm_prep.sh` consolidates the prep commands that were actually
run step by step; it was not re-executed end-to-end as a single script.

**Shortlist config selection (chronology: train-selected in both runs, with prior pilot test exposure).** The selection
rule picks the cheapest head bytes/token whose **top-40 recall ≥ 99.0 %** on a disjoint WikiText-2 *train*-tail slice
(last 400 kB, disjoint from calibration chunks and test). Both the default-tokenizer pilot and final `llama-bpe` run
picked **calibrated r=128, M=2048** on train-tail (99.18 % selection recall, 23.7 MB head/tok); because the pilot's test
metrics were already inspected before the final run, we disclose prior pilot test exposure. On final test it reached
98.97 %. Calibrated r=256/M=2048 (99.68 % on test) was run as an **exploratory, non-gated** arm.

## 3. Results

### 3.1 Decode speed at the gate cell (tg64, d=128)

The shared VM drifts by more than 10 % within minutes. FP16 alone gave 33.5 tok/s in an early smoke test and 40.6 in the
matrix. The same shortlist config gave 62.6 tok/s in the matrix and 72.9 tok/s in the sweep 10 minutes later. The gates
therefore use an **interleaved** run: 8 rounds, all 5 arms back to back in a rotated order each round, 5 reps per run,
speedups paired within each round.

| arm | 4T tok/s median [min, max] | **4T speedup** median [min, max] | 8T tok/s median | 8T speedup median [min, max] |
|---|---|---|---|---|
| fp16 | 44.22 [42.37, 46.94] | 1.000× | 44.22 | 1.000× |
| q8_0 | 54.79 [52.04, 59.78] | **1.270×** [1.109, 1.337] | 55.80 | 1.273× [1.207, 1.294] |
| q4_0 | 63.48 [61.18, 68.55] | **1.494×** [1.306, 1.523] | 67.91 | 1.519× [1.434, 1.630] |
| sl (cal r128 M2048) | 72.23 [68.34, 77.70] | **1.606×** [1.564, 1.816] | 76.88 | 1.728× [1.647, 1.814] |
| sl_cal_r256_M2048 (exploratory) | 69.18 [62.18, 74.48] | 1.553× [1.459, 1.724] | 73.93 | 1.665× [1.503, 1.759] |

Both measurement methods agree on every verdict. Q8_0 is ≥ 1.25× in both (1.270 interleaved, 1.339 sequential). The
shortlist is below 1.70× and above 1.30× in both (1.606 and 1.543). The Q8_0 margin is thin: one of 8 rounds came in at 1.11×.

### 3.2 Full matrix (sequential, 5 reps; p50/p95 latency and all cells are in `report_tables.md`)

tg64 speedup vs fp16:

| arm | 1T d128 | 1T d1024 | 1T d4096 | 4T d128 | 4T d1024 | 4T d4096 | 8T d128 | 8T d1024 | 8T d4096 |
|---|---|---|---|---|---|---|---|---|---|
| q8_0 | 1.171× | 1.270× | 0.999× | 1.339× | 1.240× | 1.220× | 1.384× | 1.208× | 0.969× |
| q4_0 | 1.029× | 1.082× | 1.020× | 1.364× | 1.377× | 1.245× | 1.674× | 1.344× | 1.266× |
| sl | 1.441× | 1.385× | 1.139× | 1.543× | 1.548× | 1.293× | 1.735× | 1.634× | 1.291× |

FP16 baseline tg64, tok/s mean ± sd (p50 / p95 ms per token): 1T d128 22.44 ± 0.21 (44.8 / 44.9); 4T d128 40.57 ± 0.89
(24.7 / 25.1); 8T d128 39.26 ± 0.52 (25.5 / 25.9); 4T d4096 23.32 ± 0.38 (43.0 / 43.7).

- **pp128 is unchanged** (0.94–1.06× at 1T/4T). Prefill is compute-bound and needs logits for the last token only. The
  8T pp cells (1.11–1.22×) sit inside the 8T noise: the FP16 8T pp128 sd is ±70 tok/s.
- **1T is compute-bound in the head.** The Q8_0 GEMV over 128k rows still costs time even with fewer bytes, so Q8_0 gives
  only 1.17× and Q4_0 1.03× at 1T. The shortlist does 16× fewer head dot products and gets 1.44×.
- **Long context dilutes the win.** At d=4096 the F16 KV cache adds ~315 MB/token. All speedups shrink toward 1.0–1.3×.
  Some 8T d=4096 cells are noisy (Q8_0 0.969× ± 4.3 tok/s sd).
- **Below the byte ceiling.** Bytes per decoded token at d=128 are 1189 / 881 / 717 / 556 MB, giving ceilings of
  1.35 / 1.66 / 2.14×. Q8_0 lands at its ceiling. Q4_0 and the shortlist land at 0.80–0.90 and ~0.75 of theirs. In the
  shortlist the stage-1 top-M is single-threaded per column, the rerank reads rows at random, and the F16 `V` GEMV is extra.
  FP16 decode at 4T moves 1.19 GB × 44.2 tok/s = 52.6 GB/s, about 90 % of measured 4T STREAM.

**perf stat** (4T, tg64 d128, 3 reps + warmup, whole process including model load; `LLC-loads` / `LLC-load-misses` are
`<not supported>` in this KVM guest):

| arm | cycles | instructions | IPC | cache-refs | cache-misses | wall s |
|---|---|---|---|---|---|---|
| fp16 | 84.9 G | 96.6 G | 1.14 | 10.50 G | 361 M | 5.08 |
| q8_0 | 67.1 G | 113.0 G | 1.68 | 8.38 G | 288 M | 4.12 |
| q4_0 | 63.6 G | 123.6 G | 1.94 | 7.55 G | 328 M | 3.97 |
| sl | 54.5 G | 84.9 G | 1.56 | 6.30 G | 260 M | 3.33 |

Cache references fall roughly with the bytes streamed. The quantized heads trade memory stalls for instructions (IPC
1.14 → 1.68–1.94).

### 3.3 Quality

**WikiText-2 test PPL.** ctx 512, first 200 chunks, the same chunks for every arm, `tokenizer.ggml.pre` forced to
`llama-bpe` (§4):

| arm | PPL ± se | Δ |
|---|---|---|
| fp16 | 77.290 ± 1.196 | — |
| q8_0 | 77.301 ± 1.196 | **+0.015 %** |
| q4_0 | 80.050 ± 1.254 | **+3.57 %** |
| sl (cal r128 M2048, fallback) | 95.558 ± 1.637 | **+23.6 %** |
| sl cal r256 M1024 / M2048 / M4096 | 93.05 / 86.91 / 82.72 | +20.4 / +12.4 / +7.0 % |
| sl plain-SVD r256 M1024 / M2048 / M4096 | 138.35 / 104.34 / 88.58 | +79.0 / +35.0 / +14.6 % |

**End-to-end agreement vs the FP16 model.** `--kl-divergence`, 40 chunks:

| arm | mean KLD | 99 % KLD | same top-1 |
|---|---|---|---|
| q8_0 | 0.0023 | 0.0096 | 97.12 % |
| q4_0 | 0.0484 | 0.1351 | 85.31 % |
| sl | 0.0749 | 0.5446 | 96.94 % |
| sl_cal_r256_M2048 | 0.0426 | 0.2670 | 97.10 % |

**Head-only top-k agreement on identical hidden states.** 4,096 test tokens; the Q8_0-embedding model's `h`:

| head | top-1 | top-10 | top-40 |
|---|---|---|---|
| q8_0 | 0.9924 | 0.9885 | 0.9909 |
| q4_0 | 0.8569 | 0.8714 | 0.8831 |

**Shortlist audit.** Same 4,096 test tokens, 4,080 scored targets. *Recall* is the share of the exact FP16 top-k inside the
shortlist. *Final* is the top-k agreement after the exact Q8_0 rerank, so its ceiling is the Q8_0 head's own 0.9924 / 0.9885 /
0.9909. The full 18-config table is in `report_tables.md`.

| sketch | r | M | head MB/tok | recall@1 / @10 / @40 | final top-1 / top-40 | target ∈ shortlist | PPL fallback (exact 94.66) |
|---|---|---|---|---|---|---|---|
| plain SVD (as specified) | 256 | 2048 | 41.8 | 0.9717 / 0.9535 / **0.9398** | 0.9646 / 0.9369 | 0.878 | 124.86 |
| plain SVD | 512 | 4096 | 83.5 | 0.9973 / 0.9953 / 0.9916 | 0.9897 / 0.9845 | 0.941 | 100.40 |
| **calibrated (primary)** | **128** | **2048** | **23.7** | 0.9978 / 0.9940 / **0.9897** | 0.9905 / 0.9823 | 0.888 | 118.06 |
| calibrated | 256 | 2048 | 41.8 | 0.9995 / 0.9984 / 0.9968 | 0.9919 / 0.9883 | 0.903 | 109.22 |
| calibrated | 512 | 4096 | 83.5 | 1.0000 / 1.0000 / 0.9999 | 0.9924 / 0.9908 | 0.947 | 98.51 |

"Shortlist-restricted" PPL (softmax over the shortlist only, `M11A_FILL=ninf`) is undefined for the 11.2 % of targets
outside the shortlist. Over the hits only it is 40.4 — an optimistic number by construction (it both selects easier
targets and shrinks the softmax denominator), so it does not isolate the full attribution of the +23.6 % fallback PPL
increase, though missing 11.2 % of targets from the top-2048 shortlist is a clear contributor.

**Downstream.** `llama-perplexity` exact log-prob scoring, identical task sets (rng seed 1), paired against FP16:

| arm | HellaSwag (1,000 tasks) | Δ pp (paired se) | WinoGrande (1,267, debiased) | Δ pp (paired se) |
|---|---|---|---|---|
| fp16 | 39.20 | — | 57.54 | — |
| q8_0 | 39.20 | +0.00 (0.28) | 58.01 | +0.47 (0.62) |
| q4_0 | 39.10 | −0.10 (0.54) | 57.54 | +0.00 (0.77) |
| sl | 36.00 | **−3.20 (0.91)** | 56.12 | −1.42 (0.86) |
| sl_cal_r256_M2048 (exploratory) | 37.40 | −1.80 (0.75) | 56.99 | −0.55 (0.76) |

## 4. Caveats (read before citing anything)

1. **Absolute quality of this stack is low, and I did not find out why.** FP16 WikiText-2 PPL is 77.3, HellaSwag
   (llama.cpp metric) 39.2 and WinoGrande 57.5. Published 2B4T scores are lm-eval HellaSwag 68.4 and WinoGrande 71.9;
   the metrics differ, but the gap is large. Possible contributors: this is the post-trained chat checkpoint scored on raw
   text, the official GGUF has **no `tokenizer.ggml.pre`** so llama.cpp falls back to `default` pre-tokenization, the
   metrics differ, or this `bitnet.cpp` build could have an issue (archived `logs/smoke.log` also shows repetitive raw
   completions). All quality runs force `--override-kv tokenizer.ggml.pre=str:llama-bpe`, the LLaMA-3 tokenizer. On 8
   chunks that moves PPL from 113.4 to 86.2. A partial pilot with the default tokenizer (stopping at chunk 28/200 on
   baseline PPL) is archived in `logs/pilot_default_tokenizer/`. It picked the same shortlist config and showed the same
   qualitative picture (fallback PPL +24 %, head-only Q8_0 PPL unchanged). **Every arm shares the identical body and
   identical tokens, so the relative deltas are valid on this stack; the absolute numbers are not comparable with
   published scores, and general quality equivalence at a healthy baseline remains unverified.**
2. **Noisy shared VM.** See §3.1. The observed `[1.109, 1.337]` range across 8 interleaved rounds is a min–max range,
   not a confidence interval (5/8 rounds ≥ 1.25×, 8/8 > 1.10×). The full matrix is sequential and unpaired (±10 % drift;
   8T/d=4096 Q8_0 was 0.969×). Only the interleaved gate table is paired.
3. **The ≤ 1.0 pp downstream gate is underpowered.** Paired SE is 0.28–0.91 pp, so Q8_0's ±0.00 / +0.47 pp means "no
   detected drop on these items", not "proven ≤ 1 pp". The shortlist's −3.20 pp HellaSwag drop is 3.5 SE and real.
4. **The calibration set is in-domain.** WikiText-2 *train*, matched to the test domain. A deployable sketch would need
   general-domain calibration, and recall would probably be somewhat lower. Primary-config recall was 99.18 % on the
   selection set and 98.97 % on test.
5. **Recall-audit scope.** The audit `h` comes from the Q8_0-embedding model. Recall is measured against the exact FP16
   *head* on that `h`, which isolates the head. End-to-end agreement, which includes the Q8_0 input-embedding change, is
   the KLD table.
6. Only the **tied** Q8_0 / Q4_0 head was tested; an untied FP16-input / quantized-output variant was not. Only x86
   AVX-512/VNNI was tested. **ARM NEON replication is still open** for a follow-up ARM run.
7. `perf` needed `kernel.perf_event_paranoid=-1` (sudo). The first attempt failed and is archived. LLC events are not
   exposed in the guest. Generic Linux VM paths (`/home/user/...`) appear in raw VM logs inside `results/m11a_head_diet/`;
   zero macOS home-prefix paths exist anywhere.
8. Deviation: the spec's `boat new --size large` does not exist in this CLI. `--type large` was used, and there was
   exactly one VM, `m11a-head-diet`.

## 5. Upstream-PR readiness

- **Q8_0 head: NOT PR-ready yet — strong candidate, one blocking check first.** No runtime patch is needed (`−307.8 MB`
  file size, `1.270×` median at 4T d=128, `+0.015 %` PPL, zero detected downstream drop), making two clean upstream paths
  possible for `microsoft/BitNet`: (a) publish a `ggml-model-i2_s` variant with a Q8_0 `token_embd`, or (b) let
  `llama-quantize` pass `I2_S` tensors through so `--token-embedding-type q8_0` works. **Required before opening an
  upstream PR:** (1) run a **matched reference-quality check** diagnosing the low absolute baseline (`PPL 77.3`,
  `HellaSwag 39.2`) and verifying Q8_0 delta at a healthy baseline; (2) add one **ARM NEON** replication; and (3) confirm
  speed on a quiet bare-metal host. Separately, the official GGUF's missing `tokenizer.ggml.pre` is worth a one-line issue.
- **Q4_0 head: not recommended.** +3.57 % PPL and a 14.3 % top-1 flip rate.
- **Two-stage shortlist: not PR-ready.** It is an env-gated experimental patch in one model file, with a sidecar file
  instead of GGUF tensors, missing shape checks, LoRA bypass, a single-threaded top-M, an unused-`ninf` pointer-UB bug,
  and x86-only testing. Most importantly, it fails its quality gates for full-distribution use (PPL, log-prob downstream).
  The honest niche is **greedy / top-k sampling**, where final top-1 agreement is 0.9905 against the Q8_0 head's own 0.9924.

## 6. Reproduce (boat VM only; work dir `~/m11a` with `tools/` copied from `tools/m11a_head_diet/`)

```bash
tools/m11a_head_diet/vm_setup.sh          # clone BitNet 0b341e58 (+ llama.cpp 390c3077), fetch GGUF + eval data
tools/m11a_head_diet/vm_prep.sh           # build stock + patched, repack Q8_0/Q4_0 heads, plain SVD sidecars, STREAM
~/venv/bin/python tools/m11a_head_diet/bench_m11a_head_diet.py run calib select dump ppl kld downstream extra gate bench sweep perf env
~/venv/bin/python tools/m11a_head_diet/bench_m11a_head_diet.py report results/m11a_head_diet
cp -a ~/m11a/logs/* results/m11a_head_diet/logs/ && cp -a ~/m11a/bench results/m11a_head_diet/logs/bench
~/venv/bin/python tools/m11a_head_diet/bench_m11a_head_diet.py --manifest results/m11a_head_diet
~/venv/bin/python tools/m11a_head_diet/bench_m11a_head_diet.py --verify-manifest results/m11a_head_diet
```
