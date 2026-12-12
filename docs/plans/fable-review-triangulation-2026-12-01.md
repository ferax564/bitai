# Fable 5.2 Triangulated Review (With Live Web Search) — M4 & Grok SOTA Cross-Check

Repo docs (`m4-xrac-cpu-scale-report.md`, Grok file) not in this workspace, no file-read tool this session. Audit below = your pasted numbers + live web checks.

## 1. Grok cross-check

| Claim | Verdict |
|---|---|
| 2B4T byte budget | **Confirmed.** [Config](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/raw/main/config.json): d=2560, V=128,256, 30L, FFN 6912, heads 20/5 (GQA), tied, relu2. Recomputed: head 656.7 MB FP16, body 521.0 MB, `ffn_down` 132.7 MB = 11.3%. Amdahl 1/(1−0.113) = 1.13× ✓ |
| b1.58 down-input sparsity 22–30%; a4.8 80–86% needs continue-training | **Confirmed.** [a4.8 Table 2](https://arxiv.org/html/2411.04965): b1.58 21.8–30.0%, a4.8 80.9–85.6%; two-stage, 95B tokens A8 + 5B hybrid |
| PR #374 0.93× at 40% | **Confirmed, weak evidence.** [PR](https://github.com/microsoft/BitNet/pull/374): third-party RFC, closed unmerged 2026-05-29. Its 40% looks like weight zeros, a4.8 number is activation zeros (my inference). Different quantities |
| `arXiv:2606.06034` = "Gated DeltaNet-2", moving to float | **Misstated.** Real title: ["Multiplication-Only Matrix Inversion Approximation for Quantized Gated DeltaNet"](https://arxiv.org/abs/2606.06034). Low-bit INT GDN on NPUs, Qwen3.5. Cuts against niche 1, not for it |
| Ternary Mamba | Exists ([2606.18114](https://arxiv.org/abs/2606.18114), W1.58A16). FP16 SSM/norm/conv detail not in abstract, unverified |
| VitaLLM keeps INT8×INT8 | **Confirmed** ([2605.00320](https://arxiv.org/html/2605.00320v1), Booth datapath). TerEffic real ([2502.16473](https://arxiv.org/abs/2502.16473)). TeLLMe named there as prior work |
| PENSA | **Not found.** Treat as possible hallucination until Grok gives ID |

**Niche 1 (integer Shift-DeltaNet): narrower than Grok says.** Integer/low-bit delta-rule state is occupied:
- [2606.06034](https://arxiv.org/abs/2606.06034): INT quantized GDN.
- [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169): 4–6 bit delta-rule state, Kimi Linear / Qwen3.8.
- [GDN FPGA accelerator 2603.05931](https://arxiv.org/pdf/2603.05931): arithmetic not in abstract. Read full paper before claiming novelty.

No hit for zero-multiply + pow2 ‖k‖² + trained-from-scratch + bit-exact. That combo looks open. Claim that, not "integer DeltaNet".

**Niche 2 (0 `$mul` end-to-end): open as silicon, not as idea.** Grok missed:
- [Multiplication-free transformer training, 2305.17190](https://arxiv.org/abs/2305.17190): whole transformer, piecewise affine.
- [Shift-Accumulate Attention 2609.09208](https://arxiv.org/pdf/2609.09208): multiplier-free QK. Authors admit INT8 MAC beats shift on GPU (5.29× vs 4.60×).
- [TR-PTQ 2610.09969](https://arxiv.org/pdf/2610.09969): integer-only nonlinearities.
- [ShiftAddLLM](https://arxiv.org/pdf/2406.06981).

Half-channel shift also has prior art: Temporal Shift Module (Lin 2019), RWKV token-shift (from memory, not searched). Cite both.

`★ Insight ─────────────────────────────────────`
- Grok's biggest finding is the head, not the niches. 55.7% of traffic = FP16 `lm_head`. INT8 head has ceiling ~1.39×, vs 1.13× for sparse `ffn_down`.
- Same trap for 4C: your 1.5B is 418 MB total, 2B4T is 1,178 MB. tok/s gap mostly head bytes, not architecture.
`─────────────────────────────────────────────────`

## 2. M4 critique

**Strong:** int/float parity. Same weights, paired, |Δ| ≤ 0.09 pp, drift ≤ 8.7 LSB. Real result.

**Weak:**
- **#1 flaw: no valid float upper bound.** Shift hard-wires key→value adjacency, exactly what MQAR tests. Float arms lacked it. Result measures inductive bias, not architecture. HYB at 9.9% on one seed = could be seed/LR luck; MQAR training is bimodal.
- 82% at P=64, d=192 is mediocre recall. [DeltaNet slides](https://sustcsonglin.github.io/assets/pdf/deltanet_talk_slides.pdf) show perfect recall at 64 pairs. Do not sell as strong MQAR.
- text8 2.14 BPB at 1,200 steps = far from converged. "Ties Q16 seed 0" is coincidence; seed spread 0.014. Q16 + shift never run → confound.
- `max|S|` only at T=384. No growth law, no worst-case bound.
- Bit-exact hash is expected for integer code. Correctness test, not finding.
- I8R2 gain (−0.011) inside noise, 1 seed.

## 3. M5 plan

M5A, M5B right direction. Gaps:

- **Run fair MQAR control now. Mandatory.** Arms: FPGDN + shift, FPTF + shift, FPTF long + 3 LRs, DN4 no shift, **float DN4** (true quantization bound). 3 seeds each. Expect FPGDN + shift ≥ DN4. Fine: claim becomes "parity at zero multiplies".
- **M5B missing float Gated DeltaNet arm.** Direct ancestor; reviewers ask first.
- BitNet recipe at 8M params = strawman risk. Equal tuning budget all arms.
- 256→2048 extrapolation: FP-Transformer needs RoPE or it fails trivially. Log `max|S|` vs T there.
- M5A: measure down_proj **input** zeros, not weight zeros. `perf` head share to test bytes = time.
- **DN RTL: yes, minimal.** One-head tile, Yosys `stat` showing 0 `$mul` + area. No P&R. Keep `xrac_tile_i8` first. Without it, title claim for DN unbacked.

## 4. Score

- Now: **4/10** (workshop). Solid blog.
- M5A + M5B pass + fair controls + float GDN arm: **6–6.5**. Main-track needs ≥100M-param LM.

**Title:** *Shift-DeltaNet: Zero-Multiply, Bit-Exact Integer Delta-Rule Memory for Ternary Language Models*

**Abstract:** We replace every multiply in a delta-rule matrix-state language model, including keys, gates, norm, activations, with add/sub/shift on int8 activations, giving a network that is bit-identical across SIMD targets and thread counts and synthesizes with zero multiplier cells. At small scale it matches its float counterpart within X pp on MQAR and X BPB on LM, at Y× lower synthesized energy than an INT8 MAC baseline.

**Skipped / risk:** did not read your two docs, full texts of 2603.05931 / STEPQuant / Ternary Mamba, or Grok's "8.9% at 4K". X/Y in abstract need M5 numbers. Niche-open verdicts rest on search absence, not proof.
