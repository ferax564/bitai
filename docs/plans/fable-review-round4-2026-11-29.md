Warning: Code Mode (experimental) isn't available: claude -p and Agent SDK apps get it only when CLAUDE_CODE_EXPERIMENTAL_CODE_MODE is in the env block of --settings (the SDK's settings option). Starting with the ordinary tools.
Warning: this sign-in ends between 2026-12-04 and 2026-12-07 (in 5 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
`★ Insight ─────────────────────────────────────`
- Rounds 1–4 cut **cost per op** (bits, multiplies). Decode on M3 is bandwidth-bound, so that caps near 2×. 10–100× lives in **op count**: weights touched per token, passes per token, training tokens.
- Own data says it: zero-mul shifts 1.5× *slower* than `imul` on x86; attention only 10–16% of Qwen decode at 4–8K.
`─────────────────────────────────────────────────`

## 1. Physics check

Multipliers are my estimates, not measured.

| Lever | Existing Apple Silicon / GPU | Custom FPGA/ASIC |
|---|---|---|
| Fewer bits/weight (`T128`) | ≤2.3× theory vs 4-bit, 1.2× measured. Near exhausted | same |
| **Conditional sparsity** (touch <10% of MLP per token) | 3–10×. MLP = 84–90% of decode. Biggest untapped | stacks |
| Fewer passes per token (speculative, multi-token, patches) | 2–4× on predictable text | same |
| O(1) recurrent state | ~1.1× at 4K; large only >32K | enables tiny fixed-memory chip |
| Batching | 10–50× aggregate throughput, zero latency gain | same |
| Zero-multiply | **0×**, negative on CPU | 10–30× energy/area per op. Only home for `m3` |
| **Training: distill, no pretrain** | 100×+ fewer tokens (RADLADS-class claims). Only real 100× training lever | n/a |
| Training: shorter sequences (patches) | 4–8× on global model, needs GPU | n/a |

- **Inference, existing HW:** honest stack ≈ 2× (bits) × 3–5× (sparsity) × 2× (multi-token) ≈ 10–20× vs FP16, 5–10× vs MLX 4-bit. 100× single-stream is silicon only.
- **Training:** ternary QAT is not faster per step (FP latents). 10–100× = reuse teacher.

## 2. Verdict on survivors

- **A (`m3`):** run ablation only — cheap, local, hours. Do not scale `m3` yet. `m1` (FP16 gate) beats it by 0.10 BPB and zero-mul buys nothing on M3. Scale path, if any, is distillation, not from-scratch.
- **B (2-bit KV prefilter):** **kill on M3 Pro.** Amdahl cap ~1.2× at 8K, `L*` 38K for 50%, plus +1–1.5% PPL. Shelve kernel for 128K+.
- **CM / Brown LUT:** park. Good compressor, not LLM path.
- **C:** yes. Two picks below. Skip BLT/H-Net (needs from-scratch GPU pretraining) and Medusa (already covered by DSpark thread).

## 3. Round 5

**#1 — Contextual MLP sparsity on Qwen2.5-3B-4bit, zero training (M3 Pro, <4 GB).** Reuses XNOR/2-bit sketch kernel where time actually goes.
- **Gate 0, oracle:** per token keep top-p% neurons by `|silu(g_i)·u_i|·‖W_down[:,i]‖`, measure ΔPPL at 2K/4K.
  - Pass: p ≤ 25% at ≤ +1% PPL. Strong pass: p ≤ 10%.
  - Kill: needs p ≥ 50%. Then SwiGLU is not sparse zero-shot; sparsity must be trained in, move to GPU.
- **Gate 1, predictor:** 2-bit WHT sketch of `W_gate` rows, **threshold not top-k** (`argpartition` cost 18× scoring in Bet 3).
  - Pass: ≥ 95% recall of oracle set at 2× overselect, predictor ≤ 10% of dense MLP time.
- **Gate 2, end-to-end:** ≥ 2× tok/s vs MLX 4-bit at ≤ +1% PPL. Else kill.
- Prior: published SiLU-model results sit near 50% sparsity, so expect 2×, hope 4×.

**#2 — Distill SmolLM2-135M attention → recurrent mixer (cloud GPU, 1 day, one L4/A100).** Tests 100× training claim and Follow-up A scaling at once.
- Freeze MLPs and embeddings. Replace attention with `m1` and `m3` mixers. Per-layer hidden-state MSE, then short logit KD. ≤ 50M tokens.
- Pass: student PPL ≤ 1.25× teacher at 2K, and beats same-budget from-scratch by ≥ 10× in tokens to equal PPL.
- Kill: > 1.5× teacher at 50M tokens.
- `m3` − `m1` gap > 5% PPL → `m3` is ASIC-only.
- Background on M3: `m3` ablation, 2×2×2 over {L1 shift-norm, ReLU/clip, pow2 scales}. Pass: one factor explains ≥ 0.07 of 0.102 and fixed `m3` ≤ `m1` + 0.03.

Skipped: no repo files read, no literature lookup — multipliers and RADLADS / SiLU-sparsity figures from memory, verify before pre-registering gates.
Risk: #1 likely lands 2×, not 10×; real 10× needs sparsity trained in (GPU), and #2's pass gate is my guess, not calibrated.
