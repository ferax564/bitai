Read all eight docs and checked HF for the model IDs; blueprint below. Nothing was modified or run. Scores are my reviewer estimates, not audited.

## Verdict

- **Track 1:** ~9.0–9.2 is reachable with open-flow evidence. A genuine 9.5+ at ISCA/MICRO needs measured silicon (a Sky130 shuttle), which no VM milestone can substitute for.
- **Track 2:** 9.5–10 standalone is not reachable. The CPU-only ceiling is about 7, and about 8 with GPU. Angle 1's speedup claim dies on arithmetic before any VM is spent.

## Part 1: Track 1 (~8.0 → 9.0–9.2)

Gaps remaining after `M10b-route-v2`, in order of reviewer damage:

| # | Gap | Source | Closed by |
|---|---|---|---|
| 1 | Body is modeled: 41 of 55 µJ/token for C128 comes from M5A post-placement, no SPEF | [report §6](docs/plans/m10b-route-sky130-report.md) | T1-B |
| 2 | No internal clock gating on either head; the 22× is 10.1× cycles × 2.4× power, so it is a schedule result | [Fable §4](docs/plans/fable-review-m10b-route-2026-12-04.md), [Astra R3/R4](docs/plans/astra-review-m10b-route-2026-12-04.md) | T1-B |
| 3 | `ALWAYS_ON` gives 1.9×; the upstream bank/head gating is assumed, not built | report §6 item 3 | T1-B, T1-C |
| 4 | Only MQAR; no real-stream energy per decision | [DVS kill](docs/plans/dvs-a0-idle-skip-report.md) | T1-A |
| 5 | 108 mm² latch memory; only 1/128 of one head routed | report §4 | T1-C |
| 6 | One PDK, where leakage is negligible | report §7.7 | T1-C |
| 7 | No silicon | — | out of VM scope |

### T1-A: continuous ECG idle-skip (Stage-0 gated)

- **Dataset:** MIT-BIH Arrhythmia Database on PhysioNet, open access with no login (`wget -r -np https://physionet.org/files/mitdb/1.0.0/`, about 100 MB). It has 48 uninterrupted 30-minute two-lead records at 360 Hz.
- **Task:** AAMI inter-patient beat classification with the de Chazal DS1 (train) / DS2 (test) split, paced records excluded.
- **Why it fits:** premature beats are defined by the RR interval. The `n·Δλ` decay accumulated over an idle gap encodes elapsed time, so the skip mechanism carries task information.
- **Event encoder:** causal level-crossing (delta) encoder on lead MLII behind a fixed shift-only high-pass. The threshold δ is selected on DS1 only.

| Gate | Rule |
|---|---|
| **Stage 0** (<15 min, no training) | Median per-record silent-bin fraction on DS2 ≥ 65%, at the largest δ whose DS1-validation proxy stays within 1.0 pp of raw. Energy ceiling ≥ 2.5× using the existing 5.6 nJ/ms idle and 1,156 nJ/step. Either miss is an automatic KILL. |
| **Accuracy** (3 seeds) | Skip-on vs dense oracle: 0 mismatches over all of DS2. Integer DN4 VEB F1 within 2.0 pp of the always-active GDN and INT8-GRU baselines at equal state bytes. Floor: VEB sensitivity ≥ 78%, PPV ≥ 82%. |
| **Post-route energy** | Root ICG and wake controller actually routed, not assumed. Gate-level SAIF on 16 pre-specified 60 s windows. Energy per correct beat: skip-on ≥ 2.5× better than skip-off, and ≥ 5× better than always-active GDN-40. Un-gated row reported. |

- **Main risk:** baseline wander and muscle noise may generate events and sink the silence fraction. I did not measure it; that is what Stage 0 is for.
- **Backup if Stage 0 kills:** AMI corpus individual-headset channels (scripted wget from the Edinburgh mirror) with a voice-activity task. It is weaker because silence there depends on an energy threshold.
- **Runtime:** about 30 h. **Score if it passes:** +0.4.

### T1-B: body closure and matched gating

Yes, do it; it is the highest-certainty score gain.

- Route `xrac_tile_i8` and `int8_tile` on Sky130HD with the same recipe: OpenRCX SPEF and gate-level SAIF from real MQAR body activations.
- Add ICGs to the scratch registers of both heads and re-characterise.
- Fix the `ALWAYS_ON` ledger (charge the cross-phase clock, scale idle watts with frequency).

| Gate | PASS | Fallback |
|---|---|---|
| B1 | 0 DRC, slack ≥ 0 at 25 MHz, bit-exact gate-level replay | — |
| B2 | Whole-model `CG_RET` ≥ 3.0× with 100% extracted active logic, and ≥ 2.5× on a matched body | < 2.0× → retreat to a head-only claim, cap about 8.3 |
| B3 | Head-step ratio ≥ 5× with both heads gated | 2.5–5× → report honestly, drop "22×" from the headline |

**Runtime:** about 35 h. **Score:** about 8.6.

### T1-C: memory and second node

- **ASAP7:** yes. Route all tiles in the same ORFS image at every shipped corner. This is the only place the leakage and idle claim gets tested.
- **FakeRAM:** labelled sensitivity only. Its Liberty is generated, which is the same credibility problem as the rejected OpenRAM analytical view.
- **Honest memory closure on Sky130:** run OpenRAM's SPICE characteriser (ngspice) on the 32×256 macro to get a real Liberty. Also route one full bank (32 slices) with the bank/head ICG controller and operand isolation.
- **CACTI at 28 nm:** skip. It adds a model, not evidence.

| Gate | PASS | KILL / fallback |
|---|---|---|
| Stage 0 | ASAP7 DN synthesis and placement in ≤ 2 h; one SPICE arc in ≤ 1 h | Characteriser too slow → macro stays a sensitivity |
| C1 | 0 DRC and timing met on every tile | — |
| C2 | ASAP7 head-step ratio ≥ 5×, whole-model `CG_RET` ≥ 2.5× | < 2× → single-node claim, cap about 8.7 |
| C3 | Minimum over {latch, SPICE macro} ≥ 2.5×; macro area reported | — |

**Runtime:** about 40 h. **Score:** about 9.0–9.2 with A and B.

### L1 lag-1 in Track 1

Do not fold it into the flagship. The conv4 in the C128 body is already 0-multiply, so L1 saves only a few shift-adds and about 12k parameters. It costs +4.4% PPL on the LM and would force re-qualifying the frozen P1–P4 and a re-route. Run one three-seed MQAR check as an ablation row and cite it as future wiring.

## Part 2: Track 2 (6.0 → honest ceiling)

It is stuck at 6.0 because the evidence is 4.2M parameters and 32M tokens, the mechanism has precedents (induction heads, RWKV token shift, Gated DeltaNet short conv), and the CPU result is a single-size cache effect.

### Angle 1: pretrained state quantisation — the speedup is dead

- **Amdahl:** M12's own microbench puts the full FP32 state step at 0.40 ms (4T, H=16, d=128, 30 layers). A 1–3B model decodes at roughly 50–100 ms/token on 4T; that figure is my estimate, not measured. The state is therefore about 1% of decode, and a 2× state kernel gives ≤ 1.01× whole-model. The 1.3–2.0× target is arithmetically unreachable.
- **Memory:** state per stream is about 25 MB in FP32. A reviewer asks "why not FP16?", which halves it with no research.
- **Kill gate (30 min, if you want it measured):** profile batch-1 decode of a `Qwen/Qwen3.5-2B` GGUF in llama.cpp. If the state update is < 20% of decode time, kill.

Models that exist on HF:

| Model ID | Matrix state |
|---|---|
| `fla-hub/delta_net-1.3B-100B`, `fla-hub/delta_net-2.7B-100B` | Yes (DeltaNet) |
| `Qwen/Qwen3.5-0.8B-Base`, `-2B-Base`, `-4B-Base` | Yes (Gated DeltaNet hybrid, Apache-2.0) |
| `fla-hub/gla-1.3B-100B`, `fla-hub/gla-2.7B-100B` | Yes |
| `fla-hub/rwkv7-1.5B-world`, `fla-hub/rwkv7-2.9B-world` | Yes |
| `fla-hub/mamba-1.3B-100B` | Vector state only |

There is no `fla-hub/gated_deltanet-*` on the hub.

### Angle 2: L1 and head-norm removal

This is a 7/10 ablation as it stands. The head-norm result is one seed, and the reverse arm (`FPGDN − headnorm`) was never run. Even replicated at 100M–1B on GPU it is a solid 7.5–8 architecture note, not a 9.

### Angle 3: milestones

| Milestone | What | PASS | KILL |
|---|---|---|---|
| **T2-A** (CPU, ~4 h, no training) | Tap anatomy on `fla-hub/delta_net-1.3B-100B` and `Qwen/Qwen3.5-2B-Base`: measure the learned short-conv tap mass for K vs V. Then project the K conv to lag-1 only and evaluate PPL forward-only. | K mass peaks at lag 1 relative to V in ≥ 70% of layers, and the projection costs ≤ +3% PPL | No relative K–V lag → L1 is a small-scale artifact |
| **T2-B** (GPU required) | L1 vs A1 vs FPGDN vs `FPGDN − headnorm`, 3 seeds, ≥ 100M parameters and ≥ 1B tokens | L1 within 2% of A1, beats FPGDN by ≥ 3% on all seeds, head-norm removal ≥ 3% | Any miss → stop |

- **Scores:** T2-A pass gives about 6.5–7. T2-B pass gives about 7.5–8, which is the ceiling.
- **Pivot trigger:** if T2-A kills, or no GPU is available for T2-B, freeze Track 2 at 6–7. L1 becomes a Track 1 wiring appendix and M11a an engineering note.
- T2-B at 8× the M12 budget would take about 50 h on one CPU VM by my scaling of M12's 14.5 h, and still would not reach 100M.

## Part 3: schedule

Gate 0 first: finish v2, confirm the VM is gone, complete both audits.

| Wave | VM 1 | VM 2 |
|---|---|---|
| **1** | T1-A Stage 0 (15 min). Pass → train and route. Kill → AMI Stage 0 (15 min). Kill again → start T1-C. | T2-A (~4 h), then T1-B (~35 h). |
| **2** | T1-C (~40 h). | T1-A gate-level power if still open, else the L1 MQAR ablation. T2-B goes to GPU only if T2-A passed. |

Every job leads with its Stage 0, so the worst-case waste is under 1 h per VM.

**Not checked:** ECG silence fraction, conv layouts in the fla and Qwen checkpoints, mainline llama.cpp support for Qwen3.5, the FakeRAM files in the ORFS image, and OpenRAM characteriser runtime; each one is its milestone's Stage-0 check. The gate thresholds are my proposals; freeze them before launch.
