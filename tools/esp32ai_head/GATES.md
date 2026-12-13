# Experiment A gates: low-bit output head for slvDev/esp32-ai

Written 2026-12-13, before any run. Script: `tools/esp32ai_head/head_qat.py`.

## Question
Can the tied output head of the released 28.9M-param PLE TinyStories model (`slvDev/esp32-ai-tinystories` `model.bin`, sha256 `1d8326c0…`) be stored at 2 bits or ternary, instead of int4 (the released storage format) or int8 (what the S3 runtime stages in PSRAM today), without a meaningful quality loss?

## Setup (fixed in advance)
- Baseline `shipped_int4`: the released model.bin, dequantized exactly as `runtime/llm.h` does. Head = first 25,353 rows (the tokenizer size), as on the device.
- Only the head changes. The body, PLE table and input embedding stay the released int4 weights, frozen. The head is untied (the input embedding keeps int4).
- Formats, per-row (g=96) unless noted: `int4` (control), `int2` (4 uniform levels, RMS scale), `tern` (BitNet absmean ternary), `tern` g=32.
- PTQ arm: quantize the shipped head directly. QAT arm: 1,500 steps × 16 × 512 tokens (12.3M tokens) from the same TinyStories train slice, AdamW lr 1e-3, cosine, STE.
- Eval: val.bin (last 0.5% of the first 300 MiB, the esp32-ai split rule) and the official TinyStories-valid.txt, both as non-overlapping `seq_len`-token windows (256, see Amendment 1) (max 600 windows each).
- Confound control: `qat_int4` gets the same training budget, so gains from fine-tuning are not credited to the format.

## Gates
- **Sanity (stop if failed):** the baseline val PPL must land in 11.9–12.9. esp32-ai reports 11.41 at fp32 and +0.063…0.089 nats in shipping format, so about 12.2–12.5. Outside that range means a loader or data bug.
- **PASS** (per low-bit arm): PPL ≤ +2.0% vs `shipped_int4` on **both** eval sets, and head bytes ≤ 0.55× int4 bytes.
- **KILL:** PPL > +5.0% on either eval set.
- **NEITHER:** anything in between.
- Also reported, not gated: the PPL change vs the `qat_int4` control, top-1 (greedy) agreement with the shipped head, and the PSRAM bandwidth floor at 60.7 MB/s.
- **Confirmation:** an arm that PASSes on seed 0 is rerun on seed 1. Both seeds must PASS before any claim.

## What this does not measure
On-device speed. The ms numbers are a PSRAM read floor (bytes / 60.7 MB/s), not tok/s. A real speed claim needs the runtime kernel for the chosen format, flashed to an N16R8 board.

## Amendment 1 (2026-12-13, 10:45 UTC): sanity gate, before any low-bit arm ran

The first VM run (bx_uy2z4xb8) stopped at the sanity gate with `shipped_int4` val PPL **11.387** and valid2 PPL **10.568**. Only the baseline and the int4 PTQ arm had been evaluated. No 2-bit or ternary number existed when this amendment was written.

Two errors in the original gate text, not in the run:
1. **Window length.** The released model.bin header sets `seq_len = 256`, not 512, and the script correctly evaluates at the model's own context (256). "512-token windows" above is wrong; read it as `seq_len` from the header (256).
2. **Sanity range.** 11.9–12.9 was derived by adding the ablation runs' shipping-format penalty to their fp32 11.41. The released deploy checkpoint is not one of those ablation runs, and their 11.41 came from 40 random val batches, not our full non-overlapping windows. The range was a guess about a different measurement.

The sanity gate's only job is to catch a broken loader or data, which would make PPL much *worse*. The new sanity gate, applied to the run already on disk:
- baseline val and valid2 PPL both in **8–16**, and
- `ptq_int4` reproduces `shipped_int4` exactly (re-quantizing the dequantized int4 head is idempotent).

Possible contamination: we cannot verify that the released model never trained on our val.bin rows. **valid2 (official TinyStories-valid.txt) is therefore the primary set.** PASS and KILL still require both sets, unchanged. The PASS/KILL/NEITHER thresholds, arms and training budget are unchanged.
