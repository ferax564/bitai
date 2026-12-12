Warning: Code Mode (experimental) isn't available: claude -p and Agent SDK apps get it only when CLAUDE_CODE_EXPERIMENTAL_CODE_MODE is in the env block of --settings (the SDK's settings option). Starting with the ordinary tools.
Warning: this sign-in ends between 2026-12-04 and 2026-12-07 (in 5 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
**Verdict: both causes real. `proj=0` + unreset state killed global; fixing it will not make P=16/32 match BPE-4096.** Code not read; all below is from your numbers.

## 1. Dead global

- **Not a true saddle.** `proj` gets gradient at step 0 (`g_m ≠ 0`). Unreset MLGRU carries cross-patch context itself, so global is never needed. `B ≈ D` (+0.014/+0.020) proves it.
- **So init alone won't fix it.** Must remove shortcut: **(a) is mandatory**.
  - Reset local state each patch; first in-patch input = pad, so byte 0 sees only `g_m`.
  - `LayerNorm(g_m)`, then non-zero `proj` scaled so `proj·g` RMS ≈ `emb_l` RMS (0.076).
  - Additive pre-head residual `W·g_m` (FiLM not needed).
  - Ignore 300-step probe (2.93 vs 2.59): random `proj` hurts early by construction. Judge at end.
- **Coarseness is also real.** BPE-4096 = 3.87 B/token, so A gets global step every ~4 bytes; P16 every 16. Bytes 4–15 ride on stale `g_m` plus 0.33M-param decoder.
- **Speed and quality are one knob.** 15–18× comes *from* coarseness. At P=4 global steps ≈ BPE steps, speedup ≈ 1×.
- **R6 speed claim currently unearned:** it is speed of model with local-only quality. `D` alone is faster.
- **My guess, not measured:** fixed P16 ≈ A+0.15–0.25, P8 ≈ +0.05–0.12, P4 ≈ ±0.03. If P8 misses, next is boundary/entropy patching (BLT, SpaceByte), not smaller fixed P.

`★ Insight ─────────────────────────────────────`
- `B − D` gap is weak liveness test. Better: eval with `g_m` shuffled across batch. ΔBPB = exactly what global contributes.
- BPB by in-patch position (0..P−1) separates the two causes: flat curve = optimization bug, rising curve = stale `g_m` (coarseness).
`─────────────────────────────────────────────────`

## 2. Where XRAC fits

- Local decoder stays FP16 (0.3M params, <2% of time; ternary cost +0.32 BPB there).
- XRAC belongs in **global**: that's where params (17M+) and ~75% of decode time live. "Wide standalone" and "ternary global backbone" are same destination: recurrent XRAC over patch sequence, O(1) state, no KV cache.
- **Two caveats:**
  - Parity proven only at 2.13 BPB (d=192, 1,200 steps, underfit). C−B gap says ternary cost shows when capacity-bound. Unproven at 1.6.
  - Recall proven to lag 256. 16 KB at P=8 = 2,048 patches. Need lag 1–2K.
- Not in Round 7. One variable at time: get global alive first.

## 3. Round 7: one experiment, `boat.dev large`, stop on finish

**Scale:** global `d=256`, 4L (~4M params with BPE emb); local 2L `d=128` FP MLGRU as before. Run 2-min throughput probe on A first, set equal byte budget (target 15–20M) for all arms. My CPU throughput math is rough estimate; probe decides.

| Arm | Config |
|---|---|
| `A` | Dense-BPE-4096 |
| `D` | byte local-only |
| `P16-old` | R6 config (zero `proj`, no reset) — control |
| `P16-fix`, `P8-fix`, `P4-fix` | reset + LN + non-zero `proj` + pre-head residual |

**Before training:** leak assert — perturb byte in patch m, `g_≤m` must not change.

**Report per arm:** test BPB, shuffle-`g` ΔBPB, BPB by in-patch position, batch-1 CPU decode B/s at 16 KB.

**Gates (seed 0; rerun seed 1 on any call within 0.03 — seed spread is 0.015–0.02):**
- **VOID:** `A` beats `D` by <0.25 BPB → scale too small, rerun bigger.
- **Fix worked:** shuffle-`g` Δ ≥ +0.15 on `P*-fix`, ≈0 on `P16-old`. If `P16-fix` Δ < 0.05 → bug hunt, no architecture verdict.
- **PASS:** `P8-fix` or `P16-fix` test BPB ≤ A+0.05 **and** decode ≥ 2× A.
- **PARTIAL:** only `P4-fix` within +0.05 → architecture sound, fixed-patch speed story dead. Round 8 = boundary patching.
- **KILL:** `P4-fix` > A+0.10 with global alive → byte-patch global loses to BPE at equal global rate. Drop line.

Skipped: reading `bench_r6_flipped_patch.py`, checking whether MLX runs fast on boat.dev CPU, XRAC arm. Risk: BPB predictions and CPU timing are my estimates; 4M-param scale may compress gaps so gates get noisy.
