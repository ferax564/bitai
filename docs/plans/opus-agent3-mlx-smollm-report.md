# Opus Agent 3 — SmolLM2-135M T128 / CompactRes128 pilot on Apple Silicon MLX

Date: 2026-11-28. Machine: Apple M3 Pro, 18 GB. The machine was shared with two other agents
running Rust builds (load average about 5), so timings carry noise. Kernel numbers come from
two independent runs.

## Verdicts

| Gate | Criterion | Result | Verdict |
|---|---|---|---|
| Astra kernel gate | fused rel L2 ≤ 0.002 AND ≥ 1.15× batch-1 speedup vs two-launch T128 on ≥ 2 real shapes | parity ≤ 7.1e-7; run 1: 4/4 shapes (1.36–2.46×); run 2: 4/4 shapes (1.15–2.31×) | **PASS** |
| Fable PTQ gate | CompactRes128 all-linear PTQ PPL ≤ 2× FP16 | 209.79 / 20.21 = **10.4×** | **KILL** |
| Astra QAT gate | ≥ 25% PTQ excess NLL recovered, block CI excludes 0 | 1 block: 73.6% (seed 1: 74.5%); 4 blocks: 63.0%; 30 blocks: 79.7%. Every CI excludes 0 | **PASS** |

Bottom line: the fused kernel is correct and beats the old two-launch path. It is still slower
than FP16 and MLX 4-bit at both batch sizes. Post-training quantization (PTQ) with T128 or
CompactRes128 is dead at 135M. Logit-KL quantization-aware training (QAT) recovers most of the
gap, but on the whole MLP the absolute quality is still far from the teacher.

## Environment

| Item | Value |
|---|---|
| Python | 3.14.3 (`/opt/homebrew/bin/python3.14`; mlx wheels exist for 3.14, so 3.12 was not needed) |
| mlx | 0.32.5 |
| mlx-lm | 0.32.2 |
| numpy | 2.5.5 |
| datasets | 5.2.0 |
| Venv | `.venv-mlx` |
| Model | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (pinned in the script), loaded and cast to FP16 |
| Data | `Salesforce/wikitext` `wikitext-2-raw-v1` @ dataset sha `b08601e04326c79dfdd32d625aee71d232d685c3` |

Tests: `.venv-mlx/bin/python tools/test_bonsai_ternary_g128.py -v` runs **8/8 OK**. That is the
5 original tests (including the old MLX Metal parity test) plus 3 new ones:
- CompactRes128 is exactly 3.5 bpw, and its NumPy matvec matches its dense reconstruction.
- K-padding (576 → 640) is exact.
- Fused Metal T128 and CompactRes128 parity at shapes (1536,576), (576,1536) and (576,576),
  batch 1/3/32. Every case has rel L2 ≤ 0.002; measured values are about 1e-7 to 7e-7.

## What was built

`tools/bonsai_ternary_g128.py`:
- **`pad_cols_g128`**: SmolLM2's hidden size is 576 = 4.5 × 128, so input dims are zero-padded
  to a multiple of 128. This is exact because WHT is orthogonal (`x_pad·w_pad = Hx_pad·Hw_pad`).
  The cost is real bytes: a 576-input row stores 5 groups, so T128 is 1.94 bpw there, not 1.75.
- **`pack_compact_res128` / `unpack_compact_res128` / `compact_res128_matvec_numpy`**: 2-pass
  residual ternary in the rotated domain. Pass 1 quantizes `W_rot → (q0,s0)`. Pass 2 quantizes
  `W_rot − s0·q0 → (q1,s1)`, using the fp16-rounded s0. Storage is 56 B per group = 3.50 bpw.
- **`fused_wht128_ternary_g128_matvec`**: one `mx.fast.metal_kernel` launch per call:
  - zero-pad x and load it into threadgroup memory;
  - run the 7-stage WHT_128 butterfly with threadgroup barriers;
  - decode base-3 bytes (5 trits per byte);
  - compute dot × fp16 scale, with the 1/√128 normalization applied once at the end.
  - Layout: one simdgroup per output row (lanes stride over the packed bytes, then `simd_sum`),
    8 simdgroups per threadgroup, 4 rows per simdgroup (RPS=4 won a sweep on all 4 shapes).
    Each threadgroup processes a tile of up to 8 batch rows that fits in 32 KB.
  - `RES=1` is T128 and `RES=2` is CompactRes128, from the same source.
- `packed_nbytes`: exact storage bytes, including scales and padding groups.

`tools/bench_bonsai_smollm.py` has three modes: `kernels`, `ppl` and `qat`. Each prints a JSON
blob; the raw results are in `/tmp/a3_*.json`, which is not committed.

## Kernel microbenchmark (layer 15 real weights)

Timing method: median of 7 synchronized repeats after 3 warmups. Each repeat evaluates 100
independent calls, and the table shows ms per call. Inputs are FP16. The two-launch baseline gets
pre-padded x, which is not charged to it. That baseline is matvec-only, so at batch 32 it runs as
32 matvec calls.

Bytes per projection (exact, including scales and padding):

| proj | shape (out,in) | FP16 | MLX 4-bit g64 | T128 | CompactRes128 |
|---|---|---|---|---|---|
| q_proj / o_proj | 576×576 | 663,552 | 186,624 | 80,640 | 161,280 |
| k_proj / v_proj | 192×576 | 221,184 | 62,208 | 26,880 | 53,760 |
| gate / up | 1536×576 | 1,769,472 | 497,664 | 215,040 | 430,080 |
| down_proj | 576×1536 | 1,769,472 | 497,664 | 193,536 | 387,072 |

Weight-only quantization error (rel L2 of output vs FP32 weights, batch 1): T128 is 0.41–0.45 and
CompactRes128 is 0.19–0.20.

Median ms, run 1 (run 2 in parentheses where it matters for the gate):

| proj | B | FP16 | MLX4 | T128 2-launch | **T128 fused** | **Res128 fused** | fused/2L speedup | Res128/2L | T128 fused ÷ FP16 time | T128 fused ÷ MLX4 time | max parity rel L2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q_proj | 1 | 0.0107 | 0.0112 | 0.0301 | 0.0211 | 0.0318 | **1.43** (1.49) | 0.95 | 1.97 | 1.88 | 1.3e-7 |
| k_proj | 1 | 0.0046 | 0.0047 | 0.0188 | 0.0076 | 0.0113 | **2.46** (2.31) | 1.67 | 1.66 | 1.62 | 1.5e-7 |
| gate_proj | 1 | 0.0086 | 0.0064 | 0.0205 | 0.0151 | 0.0318 | **1.36** (1.15) | 0.64 | 1.76 | 2.37 | 1.4e-7 |
| down_proj | 1 | 0.0102 | 0.0080 | 0.0206 | 0.0121 | 0.0212 | **1.71** (1.57) | 0.97 | 1.18 | 1.50 | 1.9e-7 |
| q_proj | 32 | 0.0306 | 0.0181 | 0.6193 | 0.0720 | 0.0971 | 8.60 | 6.38 | 2.36 | 3.97 | 4.3e-7 |
| k_proj | 32 | 0.0098 | 0.0106 | 0.6180 | 0.0326 | 0.0461 | 18.98 | 13.42 | 3.33 | 3.08 | 4.3e-7 |
| gate_proj | 32 | 0.0344 | 0.0358 | 0.6120 | 0.1452 | 0.2439 | 4.21 | 2.51 | 4.22 | 4.05 | 4.4e-7 |
| down_proj | 32 | 0.0274 | 0.0335 | 0.6260 | 0.1161 | 0.2063 | 5.39 | 3.03 | 4.24 | 3.46 | 7.1e-7 |

How to read this:
- The batch-32 speedups over the two-launch path are large only because that path has no batched
  form.
- Fused T128 uses 2.3× fewer bytes than MLX 4-bit but is **1.2–2.5× slower than FP16 and MLX
  4-bit at batch 1**, and 2–4× slower at batch 32.
- At batch 1 these shapes are too small for weight bandwidth to dominate. Launch overhead, the
  per-threadgroup WHT, and byte-at-a-time decode with div/mod dominate instead.
- CompactRes128 costs about 1.4–2× T128 time.
- An earlier RPS=1 version of the kernel was 0.58× (slower than two-launch) on gate_proj. The
  RPS=4 amortization fixed that.

## WikiText-2 PTQ perplexity

Setup: 32,768 predicted test tokens, 64 non-overlapping chunks of 512. Each chunk restarts its
context. All runs use the same tokenization (`"\n\n".join(test)`). Every `nn.Linear` in the 30
blocks is quantized (q, k, v, o, gate, up, down; 106.17M weights). The embedding and tied lm_head
stay FP16.

T128 and CompactRes128 are evaluated as exact fake-quant: dense FP16 of the same reconstructed
weights the kernel consumes, with kernel parity verified above. MLX 4-bit uses real
`nn.QuantizedLinear`.

| Model | Linear weight MB | Eff. bpw | Mean NLL | PPL | PPL ÷ FP16 |
|---|---|---|---|---|---|
| FP16 teacher | 212.34 | 16 | 3.0063 | **20.21** | 1.00 |
| MLX 4-bit g64 PTQ | 59.72 | 4.50 | 3.2742 | 26.42 | 1.31 |
| CompactRes128 PTQ | 50.32 | 3.79 (padding) | 5.3461 | 209.79 | **10.4** |
| T128 PTQ | 25.16 | 1.90 (padding) | 14.2039 | 1,474,627 | collapse |

CompactRes128 has fewer bytes than MLX 4-bit but is about 8× worse in PPL. Ternary-residual PTQ
loses to affine 4-bit at a similar byte budget, so the Fable gate is **KILL**.

## Logit-KL QAT distillation (T128 on MLP only, rest frozen FP16)

Setup:
- Student weights: FP32 shadow weights. The forward pass uses
  `W + stop_grad(Q(W) − W)`, where Q is the exact `pack_ternary_g128 → unpack` (WHT_128 +
  ternary g128). Q is recomputed after every optimizer step.
- Loss: KL(teacher ‖ student) on full-vocab logits. Optimizer: Adam.
- Budget: 128 steps × batch 8 × 256 tokens (262,144 training tokens), random windows from the
  **train** split.
- LR selection: 3e-5, 1e-4 and 3e-4 were tried, and validation recovery was 58.5%, 69.2% and
  62.4%. LR 1e-4 was chosen **on the validation split**. Test results are reported once per
  config, and the test split was never used for training or selection.
- CIs are on the per-chunk NLL improvement (PTQ − QAT): a normal 95% CI over the 64 chunks, plus
  a t(7) CI over 8 contiguous 4,096-token blocks as the conservative check.

| Config | MLP weight MB | Teacher NLL / PPL | PTQ NLL / PPL | QAT NLL / PPL | Excess NLL PTQ → QAT | % excess recovered (test / val) | Δ NLL chunk CI95 | Δ NLL 8-block CI95 | Train s |
|---|---|---|---|---|---|---|---|---|---|
| Last block, seed 0 | 0.62 | 3.0063 / 20.21 | 3.7247 / 41.46 | 3.1956 / 24.43 | 0.718 → 0.189 | **73.6%** / 69.2% | [0.505, 0.553] | [0.464, 0.595] | 76 |
| Last block, seed 1 | 0.62 | 3.0063 / 20.21 | 3.7247 / 41.46 | 3.1896 / 24.28 | 0.718 → 0.183 | **74.5%** / 69.3% | [0.511, 0.560] | [0.466, 0.604] | 76 |
| Last 4 blocks | 2.49 | 3.0063 / 20.21 | 4.2388 / 69.32 | 3.4624 / 31.89 | 1.233 → 0.456 | **63.0%** / 55.6% | [0.741, 0.812] | [0.697, 0.856] | 125 |
| All 30 blocks | 18.71 | 3.0063 / 20.21 | 10.7567 / 46,946 | 4.5804 / 97.55 | 7.750 → 1.574 | **79.7%** / 78.8% | [5.976, 6.377] | [5.951, 6.401] | 561 |

Findings:
- Quantizing only the last block's MLP to T128 already doubles PPL, so the last layer is very
  sensitive.
- QAT recovers 63–80% of the excess NLL at every scope tested.
- On the all-MLP run, KL was still falling at step 127 (8.00 → 1.82). The 262K-token budget is
  far from converged.

## Recommendation

1. **Do not scale PTQ (T128 or CompactRes128) to Qwen3-0.6B/1.7B.** At 135M, all-linear
   CompactRes128 PTQ is 10.4× FP16 PPL and loses to MLX 4-bit at fewer bytes. Larger models
   usually tolerate PTQ better, but the gap here is about 8× and would need a lot of closing.
2. **QAT is the lever, but prove convergence on SmolLM2 first.** Before spending compute on
   0.6B/1.7B or Escha-W2, run all-linear T128 (and CompactRes128) QAT on SmolLM2-135M with a real
   budget of 10–50M tokens, a cosine LR schedule and multiple seeds.
   - Proposed next gate: all-linear T128 QAT PPL ≤ 1.5× FP16, and CompactRes128 QAT ≤ MLX-4-bit
     PTQ PPL.
   - Only when that passes, scale to Qwen3-0.6B, then 1.7B and Escha-W2.
3. **The kernel is not a speed win yet.** Before claiming one, it needs:
   - uint32-vectorized packed loads and a LUT decode, replacing per-byte div/mod;
   - caching the WHT'd activation across the 7 projections that share an input (q/k/v and
     gate/up), which removes repeated WHT per launch;
   - a simdgroup-matrix path for batch > 1.
   - The current honest claim: 2.3× fewer bytes than MLX 4-bit, but 1.2–2.5× slower at batch 1
     on M3 Pro.

## Caveats

- PPL uses non-overlapping 512-token chunks, not a sliding window, so absolute PPL is higher
  than sliding-window numbers. The comparisons are like-for-like.
- PPL for the ternary codecs is fake-quant. Its numerical equivalence to the fused kernel is
  shown by parity of about 1e-7, but an end-to-end model forward through the fused kernel was
  not run.
- The chunk-level CI ignores correlation between adjacent chunks; the 8-block t-CI is the
  conservative check.
- The MLP-only QAT freezes attention; all-linear QAT was not run.
- Timings are microsecond-scale on a shared machine. Run-to-run spread is up to about 2× on
  single cells, for example gate_proj batch 1: 1.36× vs 1.15×. The gate passed in both runs.
