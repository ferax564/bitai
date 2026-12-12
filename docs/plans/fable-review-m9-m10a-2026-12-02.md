# M9 + M10a review: verdicts hold, but several claims need fixing before push and before M10b freeze

Read-only. No code run, no edits. Evidence: both reports, `results/m9_lm_ablation/summary.json`, `results/m10a_lazy_decay/{report_tables.md,selftest.json}`, `tools/bench_m9_lm_ablation.py` (full), `tools/bench_m10a_lazy_decay_pareto.py` (mixers, sparse schedule, ledgers, part1, break-even).

## Q1 — M9

**1. Runs genuine?** Yes for run length; stream match not directly confirmed.
- All 4 arms in `summary.json`: `steps: 8000`, `train_tokens: 32768000`.
- Self-test asserts corpus equals M8A `prep.json` and 128,000 non-overlapping windows.
- Did not open `sweep_DN4_lr0.003.json`, so 2.1156 reproduction is report's word only.

**2. Gates.** Numbers match JSON.
- **G1 KILL correct.** A2 62.885 > 52.72. Verdict code at `tools/bench_m9_lm_ablation.py:456` is clean.
- **G3 FAIL by letter.** A4 52.902 vs 52.72 (+0.35%), 1 seed, LR at top grid edge. Keep as FAIL; do not reword as "tie/pass".
- **G4 PASS, but narrower than it reads:**
  - "408.9M + 67.1M writes" is a nominal formula (`:301`: N·T·L·H·K·d_k). It counts β=0 steps where nothing is written. Real write count is lower and unreported.
  - `i16pre` does a full `np.abs(S).max((2,3))` scan twice per token (`:217`, `:235`). That is O(d_k²) per step, exactly what the master plan forbids ("zero whole-head max scans per token"). G4 proves no-clip arithmetic exists, not a hardware-legal schedule. Only M10a's tracked `B_h` does that.
  - T=2048 audit covers 4 windows. A2 i32−sim there is +0.00154, close to the 0.002 bound. Int-vs-sim argmax agreement is ~93%.

**3. Bugs / confounds.** No causality or param bug found; three LR confounds.
- Causality OK: A4 conv is `F.pad(...,(3,0))`; self-test perturbs tokens ≥41 on all 4 arms (random init only).
- Params within 0.293%.
- **A2→A3 "ternary head +4.39 PPL" is LR-confounded.** A2 ran 4e-3; A3 was pinned to 3e-3 unswept (`:156`). A2's own 300-step sweep shows 3e-3→4e-3 worth 0.013 BPB.
- **"0-mul conv4 hurts LM" (A3 67.28 vs DN4 62.08) has the same weakness.** Single seed, A3 unswept, and conv4 replaces the guaranteed 1-token shift. Not a clean finding.
- **A1 40.98 is a bundle, not a single variable.** Seven differences vs FPGDN, 1 seed, LR at grid edge, and FPTF/FPGDN never re-swept at this grid. Report it as "candidate", not "Float-DN4 beats float GDN".
- Arithmetic: −10.65% is vs FPGDN only. Vs FPTF it is −10.56%.
- Every swept arm picked the top grid edge (4e-3). Grid does not bracket any optimum.

**4. Track 2 confirmation now?** Yes, in parallel, on a separate VM — it is CPU-only and off M10b's critical path. Conditions:
- Re-sweep FPGDN, FPTF and BITNET on the same widened grid. Otherwise the new run repeats the confound.
- A4 already failed G3. A rerun is a new pre-registration; write the gate before launch.
- The master plan allows one branch. A1 is the stronger signal; if only one runs, run A1.

`★ Insight ─────────────────────────────────────`
- M9's attribution chain is 4 subtractions between single-seed runs at 2 different LRs. Only A1→A2 (+21.9 PPL, same LR) is big enough to survive that noise. So "body quantisation is the gap" is solid; the head and conv4 steps are not.
- A no-clip proof and a hardware schedule are different claims. M9 shows the first; M10a shows the second.
`─────────────────────────────────────────────────`

## Q2 — M10a

**1. Gates.** Arithmetic all reproduces from `report_tables.md`.
- **G1:** 0.05 pp worst (C32, P=128), `max_M` 16384, 0 clips. ✓
- **G2:** 55,296 head-steps, 0 mismatches. ✓ But **"+6,144 M6" is not independent.** `runs/S32_s0.json` and `part1/g2_m6_B4_t2_h6_e4.json` carry identical FNV hashes (`1b3a863b…` i32, `6ad651e6…` lazy, 505 rescales). `load_m6()` builds `S32` seed 0. Same trace counted twice. G2 also audits sequence 0 only, at P=64.
- **G3:** 3.25 = 5,150/1,583; 3.88 = 6,144/1,583; 7.97 = 93,725/11,767; 8.35 = 98,304/11,767; 1.80 = 3,270/1,812; 4.63 = 62,058/13,393. ✓
- "3.25× → 5.6× → 7.97×" mixes traces. d_k=64 Trace A is 22,389/4,354 = 5.14×; 5.64× is Trace B.

**2. Lazy-decay edge cases.**
- **`B_h` bound is sound.** Mantissas change only on writes or whole-head shifts; a rescale recomputes the exact max inside a pass it already pays for. Assert at `tools/bench_m10a_lazy_decay_pareto.py:278`.
- **Error does not compound.** Rescale is a pure integer shift with `λ += s<<16`. CSD gain touches only the write and read boundaries.
- **Why bins matter, not just terms:** `ef()` (`:166`) quantises λ to 1/B octave. That is roughly ±9% gain error at B=4 and ±2.2% at B=16, on top of CSD error. This explains 11% → 2% RMS. The CSD table (1.65% for 3 terms at any B) understates B=4 error. B=16/2-term (7.70%) is worse than B=4/2-term.
- **Underflow guard fires only on active steps** (`:239`). During β=0 runs `e` drifts freely; tables show −307. Three consequences:
  - Next active step shifts by `s0 = −e − 30`, up to ~277 bits (`:243`, `:492`). I could not read `IntOps.rshift` (search hook blocked), so behaviour for shifts ≥64 is unverified. Dense and sparse share the same `rs`, so G2 would pass even if both were wrong.
  - Same step then writes δ·2^30 into an int16 mantissa. That forces an immediate overflow rescale: two whole-head passes in one step. Counted in the ledger, but hardware needs a ~48-bit pre-shift datapath or a "state dead → zero" shortcut.
  - λ is int32 Q.16 with no saturation. Wraps after ~32k steps of pure decay at the strongest level. Fine for MQAR, not for long LM streams.
- **K-row buffer:** 8 × d_k × 16 bit is 4,096 flops at d_k=32, 8,192 at 64, 16,384 at 128, per head. Not costed anywhere. `dn_lazy_nobuf` costs only +14–16% bytes.
- **GDN control fairness:** `gdn_v2` and `gdn_v2_LA` are bit-exact vs reference in `selftest.json`. `gdn_v2_LA_lazy` is analytic only. GDN's 16-bit model uses float gates and charges no renorm (generous to GDN); DN's ledger excludes conv4 and gate traffic for both sides.

**3. Layer-0 finding and the 9.0× claim.**
- 106,005 vs 11,767 is real, but `dn_eager` is charged 32-bit rows and lazy 16-bit. About 2× of the 9.0× is row width. Disclose it, or add eager-int16 at d_k=128.
- "Layer 0 never decays, layers 1–3 always decay" comes from one config. Needs a per-layer table across seeds and d_k before it is a paper claim.
- Break-even table already shows eager beating lazy at P(α=1)=0.83 with 25% rescale (d_k=32: 21.4 vs 26.6 rows). A per-layer hybrid is the defensible contribution.
- Novelty: scalar-exponent lazy decay is a known family (block floating point, lazy regularisation updates). The publishable part is bit-exact dense-vs-sparse equivalence plus an O(K) bound with zero max scans, in a multiplier-free datapath, with silicon. Without M10b it is a simulator result.

**4. M10b design answers.**
- **d_k = 64.** Only size with both MQAR and LM evidence (M9 arms are d=256, H=4, d_k=64). d_k=32 gate rests on 2 seeds and +1.0 pp; d_k=128 has the best ratio but H=2 and the 2 KB buffer.
- **Route unbuffered.** Report the buffered variant as synthesis-only area/power.
- **B=16 / 3-term.** But the locked M10a config is `--bins 4 --terms 2`. Rerun G1/G2 at B=16/3-term first; MQAR at 0.07 pp cannot tell them apart.
- **Lazy int16 on a real LM: required.** No lazy-decay LM number exists.
- **Report against both controls.** Gate on frozen `gdn_v2`; also report `gdn_v2_LA`.

`★ Insight ─────────────────────────────────────`
- Two error sources hide behind one "gain error" number: how finely λ is binned (B) and how well each bin's gain is built from shifts (terms). Raising only one leaves the other as the floor.
- Bit-exact dense-vs-sparse agreement proves the schedule is faithful to the arithmetic, not that the arithmetic is right. Both paths share `rs`, so the huge-shift case needs its own test against the float reference.
`─────────────────────────────────────────────────`

## Q3

**1. Scores** (plan baseline 7 and 3):
- **Track 1: 7.5/10.** Mechanism is sound and bit-exact in simulation. No silicon, MQAR only, and M9 G1 killed the LM-quality story, so the paper must be framed as associative-memory / edge hardware. A clean M10b plus one non-MQAR number gets it to 8.5–9.
- **Track 2: 4/10.** One-seed, bundle-change, grid-edge signal for A1. A 3-seed pass against re-swept baselines gets it to 5–6.

**2. Fixes before push to `main`.**

M9 (`docs/plans/m9-lm-quantizer-ablation-report.md`, `tools/bench_m9_lm_ablation.py`):
1. Mark A2→A3 and A3→DN4 chain steps as LR-confounded; drop "conv4 hurts LM" as a finding.
2. Rename JSON step `"missing 0-mul conv4 (A3->DN4)"` (`:460`) to something like "shift → ternary conv4".
3. State A1 as −10.65% vs FPGDN and −10.56% vs FPTF, as a 1-seed bundle candidate.
4. State that all sweeps hit the grid edge.
5. G4: replace the nominal write count with actual β>0 writes, and state that `i16pre` uses per-token whole-head max scans and is not the hardware schedule.
6. Keep G3 as FAIL.

M10a (`docs/plans/m10a-lazy-decay-pareto-report.md`, `tools/bench_m10a_lazy_decay_pareto.py`):
1. Drop "+6,144 M6" or label it the same model as `S32` seed 0.
2. Fix the d_k=64 ratio to 5.14× (Trace A) or label 5.6× as Trace B.
3. Disclose eager is 32-bit rows in the 9.0× claim.
4. Add bin-quantisation error to the CSD table.
5. Document the active-only guard, the −307 range, the double pass, and the missing λ saturation.
6. Add a self-test for a long β=0 run followed by a write, checked against `real_ref`.
7. Add buffer flop counts to threats.
8. Scope the layer-0 finding to "one config".

**3. Frozen M10b spec.**

| Item | Spec |
|---|---|
| Tiles | Exactly two: `dn_head_tile_v2` (lazy int16) and `gdn_head_tile_v2` (frozen pass-fused int16) |
| Size | d_k=64, K=8, one head per tile; whole-model numbers scaled ×4 heads ×4 layers |
| Gain | B=16, 3-term CSD, headroom 6, e0=4 — after the rerun above |
| Buffer | Unbuffered routed; buffered synthesis-only |
| Guards | Saturating λ plus state-dead flag; pre-shift clamp |
| Memory | One characterised Sky130 SRAM macro model with separate read and write energy, same for both tiles; latch-array as sensitivity |
| Flow | CTS, global and detailed route, SPEF extraction, STA; same PVT corner and clock for both |
| Activity | Full VCD inference windows from trained d_k=64 traces, no truncation |
| Verification | RTL state and output hashes equal Python dense replay at every head-step, all windows; 0 clips |
| Ledger | Whole model: state memory, conv4, gates, FFN, head — not state traffic alone |

Gates (my proposal; write them down before launch):
- **PASS:** DN tile energy per head-step ≥2.0× lower than frozen `gdn_v2` at equal throughput, and ≥1.3× lower than `gdn_v2_LA`; timing met; hash equality 100%.
- **KILL:** <1.5× vs frozen, or DN loses to `gdn_v2_LA`, or any hash mismatch that cannot be closed.

**Non-MQAR validation: run it before P&R, not during.** One eval pass of lazy int16 at B=16/3-term on the existing M9 A3 checkpoint (and M8A DN4). Gate: |lazy−i32| ≤ 0.002 BPB, 0 clips, rescale rate reported at T=256 and T=2048. It needs no training, and it is the only test that exercises long β=0 stretches and λ drift on real data.

Not checked: `IntOps.rshift` rounding and ≥64-bit shift behaviour, `sweep_DN4_lr0.003.json`, `results/m10a_lazy_decay/summary.json`, GDN schedule code bodies, M8A/M4 imported model code, and the master plan beyond a keyword scan. Nothing was executed.
Risk: the huge-shift path and λ wrap are the two things that could change M10a numbers on LM-length streams; settle both before freezing RTL.
