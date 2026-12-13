# Experiment A result: low-bit output head for slvDev/esp32-ai — KILL

Run 2026-12-13, 11:45–12:56 UTC, on the mini PC (16 threads available, `--threads 12`), one seed. Gates: [GATES.md](GATES.md) including Amendment 1, which was written before any low-bit arm ran. Raw JSONs stay on the mini PC (`~/code/esp32ai_head_run/out/`); the table below is `report.md` verbatim.

**Verdict: every 2-bit and ternary arm is KILL.** Even with head QAT (12.3M tokens), a 2-bit or ternary head costs **+33% to +42% PPL** on both eval sets. The KILL line was +5% and the PASS line +2%. No arm passed, so no seed-1 confirmation was run. The margin is ~7× the KILL line, so more seeds would not change the verdict.

Sanity gate: `shipped_int4` val 11.387 / valid2 10.568 (identical on the earlier boat.dev run), and `ptq_int4` reproduces it exactly.

| arm | val PPL | Δ val | valid2 PPL | Δ valid2 | top-1 agree | head MB | PSRAM floor ms | vs int4-QAT | verdict |
|---|---|---|---|---|---|---|---|---|---|
| shipped_int4 | 11.387 | +0.00% | 10.568 | +0.00% | 100.00% | 1.27 | 20.9 | +1.44% | control |
| ptq_int4_g96 | 11.387 | +0.00% | 10.568 | +0.00% | 100.00% | 1.27 | 20.9 | +1.44% | control |
| qat_int4_g96_s0 | 11.224 | -1.42% | 10.380 | -1.78% | 84.05% | 1.27 | 20.9 | +0.00% | control |
| ptq_int2_g96 | 20.288 | +78.18% | 18.771 | +77.62% | 65.78% | 0.66 | 10.9 | +80.75% | KILL |
| qat_int2_g96_s0 | 16.113 | +41.51% | 14.854 | +40.55% | 69.13% | 0.66 | 10.9 | +43.56% | KILL |
| ptq_tern_g96 | 47.603 | +318.06% | 44.480 | +320.89% | 61.41% | 0.56 | 9.2 | +324.10% | KILL |
| qat_tern_g96_s0 | 15.173 | +33.25% | 14.091 | +33.33% | 70.84% | 0.56 | 9.2 | +35.18% | KILL |
| ptq_tern_g32 | 47.145 | +314.04% | 41.121 | +289.10% | 62.94% | 0.66 | 10.9 | +320.02% | KILL |
| qat_tern_g32_s0 | 15.516 | +36.27% | 14.338 | +35.67% | 70.51% | 0.66 | 10.9 | +38.24% | KILL |

(PSRAM floor = head bytes / 60.7 MB/s. The runtime today stages the head as int8: 2.43 MB, a ~40 ms floor.)

## What it means
- A 96-wide output head has no slack for 2-bit or ternary weights, consistent with BitAi M11a (a Q4 head already cost +3.6% PPL on BitNet-2B). BitAi's ESP8266 packing win came from a task model trained ternary end to end, not from squeezing an LM's output head.
- **Useful side result for esp32-ai:** keeping the head at **int4 in PSRAM** (their own plan) halves the bytes read versus today's int8 staging (1.27 vs 2.43 MB, ~21 vs ~40 ms floor). A short int4 head QAT also *improves* PPL by 1.4–1.8% (one seed, and it changes 16% of greedy top-1 picks).
- Not tested: full-model ternary QAT, or a wider/factorized head. Those are model redesigns, not a drop-in change.
