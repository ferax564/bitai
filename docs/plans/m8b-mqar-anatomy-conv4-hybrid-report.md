# M8B (Gate A2): MQAR recall-gap anatomy, 0-mul conv4, 3:1 SWA hybrid falsifier, int16 block-exponent state

**Date:** 2026-12-01/02 · **Code:** `tools/bench_m8b_mqar_anatomy_hybrid.py` · **Data:** `results/m8b_mqar_anatomy/`
(`runs/*.json`, `logs/`, `report_tables.md` = full machine-generated tables, `queue*.sh`, `jobs*.txt`).

## TL;DR (single seed: read every number as ±2–4 pp)

| Gate | Verdict | Deciding numbers |
|---|---|---|
| 1. Pure 0-mul DN4 recall (P=64, gap 0) | **PASS** | 0-mul DN4 d_k=128 + 0-mul conv4 + K=8: **100.0%** vs Float-DN4 d_k=128: **99.7%** (gap −0.3 pp). Both at ceiling. |
| 2. 0-mul conv4 multi-gap (P=32) | **FAIL** | gap1 **98.0%** (+3.0 vs gap0 95.0 ✓), gap2 **86.6%** (−8.4 pp ✗ > 5 pp). Beats DN4+shift by +94.8 / +83.2 pp ✓. |
| 3. 3:1 SWA hybrid | **KILL** (by the letter) | gap0 **95.5%** ✓ (≥95), gap2 **78.8%** ✗ (<80). Control HYB-FPGDN **never trained** (3.9%), so the "≤2 pp of control" clause can't be evaluated meaningfully. |
| 4. int16 block-exponent state | **PASS** | \|acc(i16) − acc(i32)\| ≤ **0.05 pp** on all fair-task 0-mul models (P=16..128), ≤ **0.1 pp** on gap-task models (aggregate accuracy, 128-seq integer subset). State bytes **1.999×** smaller. Zero multiplies. |

**The headline result is that the hybrid's attention layer does nothing.** HYB-DN4's recall comes entirely from the DN4 state. If you zero the SWA mixer at eval, accuracy is unchanged: 95.3% vs 95.5% at P=64, gap 0. Recall beyond the window (dist > 128: **95.0%** at gap 0) is also carried by DN4. The concern was that the hybrid wins only because of attention. The opposite holds: attention contributes ≈0.

**The M6 "−23.7 pp" recall gap comes from shape and mixer, not from 0-multiply arithmetic as such.** At M6's shape (d_k=32, 1-token shift) the gap reproduces: −25.4 pp. At d_k=128 with a 0-mul conv4 the gap is gone.

## Setup, VM, runtime, teardown

- **VM:** `bx_5hxwy9gn` (boat.dev `large`, 8 vCPU / 16 GB, name `m8b-mqar-anatomy`). No other VM was touched.
- **Created** 21:36:23 UTC → **stopped** 00:09:21 UTC (**2 h 33 min**). Queue ran 21:39:38 → 00:08:32, with 4 lanes × `OMP_NUM_THREADS=2`.
- **Teardown:** ran `boat stop bx_5hxwy9gn`; stop operation `completed`. `boat info` / `boat list --all` show `"state":"stopped"`, `stoppedAt 2026-12-02T00:09:21Z`. (Plain `boat list` hides stopped boxes by default.)
- **Zero Mac compute:** all training, eval, self-tests and report generation ran on the VM.
- **Protocol** (imported read-only from `bench_m4_int8_shift_deltanet.py`, exactly as M6 uses it): V=257, curriculum {4,8}→{8,16}→{16,32}→{16,32,64}, L(P) = {8:64, 16:128, 32:192, 64:256, 128:384}, B=32, AdamW, warmup + cosine, **1500 steps, lr 2e-3**. Eval uses 256 sequences with seed 999+P; P=128 is out of distribution.
- **Shape note:** the brief says the "exact M6 shape" is d=128/H=4/d_k=32. M6's real shape is **d=192, H=6, d_k=32** (`m4.build` default), so Part 1 uses that. This is how the Q_all ≈ M6 DN4 (72.0 vs 71.8) and Q0 ≈ M6 Float-DN4 (97.4 vs 95.5) references reproduce.

### Self-tests (on VM, before the sweep; all PASS)
- `Q_all_dn4` (all four flags on) **== M4/M6 DN4 + shift**: identical init and **bit-identical logits**.
- `Q0_float` (all flags off) **== M6 Float-DN4** (`FDNLM` weights loaded): max \|Δlogit\| 0.0.
- Causality checks: ternary and float conv4, both hybrids, FPGDN. SWA window is exactly s ∈ [t−128, t].
- **0-mul conv4 integer parity:** ternary taps {−1, 0, +1} on Q16 ints equal the float STE conv exactly. The integer path is select + add/sub only.
- **My integer forward (i32) == M4 `int_forward_v2` bit-exact.** int16 mode with an infinite limit == i32 bit-exact, so the only i16 change is the normalisation. With limit 2^14, stored \|M\| ≤ 2^14.
- Gap generator: labels, gaps {0,1,2,4}, and dist = query_pos − value_pos all verified.

### Budget deviation: 1 seed, not 2
The pilot (4 lanes contended) measured 1.3–2.3 s/step. Real cost: ≈16 min per fair d=192 run, ≈32 min per d=256 run, ≈30 min per gap/hybrid run (`train_s` in the JSONs). The full 2-seed design (~44 runs) needs ~6 h on one large VM, so it cannot fit the 3 h ceiling. To keep M6's 1500-step protocol, I cut **seeds (1 everywhere)** and cells (**d_k=64 sweep, K=4, Float-DN4 + float conv4 at d_k=128, G_FDN4_fconv4 and G_FPGDN_conv4 gap controls were not run**). Planned seed-1 jobs were dropped for time (`jobs_planned.txt`).

### Two incidents during the run (all documented in `logs/queue.log`)
1. **v1 gap protocol (pure {0,1,2,4}-gap batches) trained nothing.** Every v1 gap arm, including the float GDN + SWA control, stayed on the MQAR "value-set" plateau (loss ≈ ln P; accuracy ≈ 1/P). A rerun at lr 1e-3 showed the same trajectory and was killed. **v2 (the `M*` arms):** identical models, but each training batch is standard gap-0 MQAR with probability 0.5, else the gap batch. Eval is still per-gap on pure gap batches. v1 results are kept (`G_DN4_shift_s0`, `HYB_FPGDN_s0`).
2. **Gradient bug in my conv4 DN4 arms, found and fixed mid-run.** Ternary taps round the init noise to exactly 0, so at t=0 the k-conv output is an all-zero vector. M4's `tern_topk` soft path is `F.normalize`, whose gradient at 0 is ~1/eps. Measured conv-tap grad norm: **8.6e9** (shift DN4: 11). That swamped the global `clip_grad_norm_(1.0)` and froze training (loss stuck above uniform). Fix: `tern_topk_safe`, which uses a clamp(1e-3) norm in the STE soft path for conv arms only. The forward (hard) values are unchanged, and the Q_all == M4 bit-exactness is unaffected. Grad norm after the fix: 12–14. The two buggy v1 JSONs are quarantined in `runs/invalid_v1_conv_gradbug/` and are **not** used. Every conv-DN4 number below comes from the fixed code.

## Part 1: recall-gap anatomy (fair MQAR, gap 0, d=192/H=6/d_k=32, K=8, 1-token shift, seed 0)

| arm | constraint on (everything else float) | P=8 | P=16 | P=32 | **P=64** | P=128 (OOD) | Δ P=64 vs Q0 |
|---|---|---|---|---|---|---|---|
| Q0_float | none (= M6 Float-DN4; M6 ref 95.5) | 100.0 | 100.0 | 99.9 | **97.4** | 73.6 | — |
| Q1_tern_qk | top-8 signed-ternary q,k | 100.0 | 100.0 | 99.7 | **93.6** | 63.4 | **−3.8** |
| Q2_shift_ab | shift-only α/β levels + pow2 output gate | 100.0 | 100.0 | 99.7 | **94.0** | 62.9 | **−3.4** |
| Q3_i8_act | int8 pow2 activations + L1 shift-norm | 100.0 | 100.0 | 99.9 | **95.3** | 65.8 | **−2.1** |
| Q4_tern_w | ternary weights (2-term CSD scale) | 100.0 | 100.0 | 99.9 | **95.8** | 67.7 | **−1.6** |
| Q_all_dn4 | all four (= M6 DN4; M6 ref 71.8) | 99.8 | 98.9 | 94.3 | **72.0** | 37.0 | **−25.4** |

**Ranking by damage at P=64:** tern_qk (−3.8) ≈ shift_ab (−3.4) > i8_act (−2.1) > tern_w (−1.6).
- With one seed, Q1 vs Q2 (0.4 pp) and Q3 vs Q4 (0.5 pp) are **not resolved**.
- The **interaction is the real finding**. The four single-factor losses sum to −10.9 pp, but all four together cost −25.4 pp (**≈2.3× super-additive**). At P=128: −34.6 summed vs −36.6 combined.
- No single constraint explains the M6 gap. Their compounding at d_k=32 does.
- Flag grouping (a judgment call, disclosed here): the pow2 output gate is counted under Q2 (it is a gate), and the L1 shift-norm (pow2 statistic + CSD gains) under Q3 (activation scaling).

## Part 2a: head width / cardinality (fair MQAR, gap 0, d=256, seed 0)

| arm | P=8 | P=16 | P=32 | **P=64** | P=128 (OOD) |
|---|---|---|---|---|---|
| Float-DN4 d_k=128 (H=2, shift) | 100.0 | 100.0 | 100.0 | **99.7** | 83.9 |
| 0-mul DN4 d_k=128 + 0-mul conv4, K=8 | 100.0 | 100.0 | 100.0 | **100.0** | **95.7** |
| 0-mul DN4 d_k=128 + 0-mul conv4, K=16 | 100.0 | 100.0 | 100.0 | **100.0** | 93.4 |
| 0-mul DN4 d_k=128 + 0-mul conv4, K=32 | 100.0 | 100.0 | 100.0 | **100.0** | 93.7 |

- **Not run:** d_k=64 (all K), K=4, Float-DN4 + float conv4 at d_k=128, and 0-mul DN4 d_k=128 with shift (budget).
- So **I cannot say how much of the gain comes from d_k=128 vs from conv4**. The two are confounded here.
- Cardinality K is irrelevant at P≤64 (all at 100%). K=8 is best OOD.
- Larger K grows the int32 state: max\|S\| = 1.0M (K=8) → 2.3M (K=32, ≈21.2 bits).

## Part 2b: variable gap (gaps {0,1,2,4}, v2 gap-mix training, d=192/H=6/d_k=32, seed 0)

Float accuracy % by the gap of the queried pair:

| arm | P | all | gap0 | gap1 | gap2 | gap4 |
|---|---|---|---|---|---|---|
| DN4 + 1-shift | 16 | 28.4 | 90.7 | 7.0 | 6.8 | 5.6 |
| | **32** | 23.7 | **85.2** | **3.2** | **3.4** | 2.7 |
| | 64 | 20.9 | 77.6 | 1.8 | 2.1 | 2.2 |
| **DN4 + 0-mul conv4** | 16 | 75.2 | 99.0 | 99.8 | 97.4 | 1.5 |
| | **32** | 70.9 | **95.0** | **98.0** | **86.6** | 1.3 |
| | 64 | 57.4 | 80.5 | 88.4 | 60.5 | 0.9 |
| Float-DN4 + float conv4 | — | not run (budget; its v1 run was killed with the v1 protocol) |||||
| FP-GDN + float conv4 (standalone) | — | not run (budget). Its hybrid twin below never trained. |||||

- **Pure-integer audit:** DN4 + conv4 at P=32: int32 71.1, int16 71.1, float 70.9. Per gap, int32 gives 95.5 / 98.0 / 88.1 / 1.3. So the 0-mul conv4 result holds in integer arithmetic too.
- **gap=4 fails completely (≈1%)**, as it should architecturally. For gap 4 the key sits at t−5, outside a 4-tap window (j ≤ 3). The model did not learn to compose two conv layers to reach it.
- Even the 1-shift baseline is weaker here than in the fair task (85% at P=32, gap 0) because half its training batches are gap batches it cannot use.

## Part 3: 3:1 SWA(W=128) hybrids (v2 gap-mix training, P=64 unless noted, seed 0)

| arm | P | all | gap0 | gap1 | gap2 | gap4 | dist≤128 | dist>128 |
|---|---|---|---|---|---|---|---|---|
| **HYB-DN4** (3×[0-mul DN4 + 0-mul conv4] + 1×float SWA) | 16 | 76.2 | 99.6 | 100.0 | 99.4 | 3.0 | 75.8 | 77.8 |
| | 32 | 74.5 | 99.2 | 99.4 | 95.6 | 0.9 | 75.0 | 74.2 |
| | **64** | 67.0 | **95.5** | 93.6 | **78.8** | 1.0 | 72.0 | 66.2 |
| | 128 | 48.4 | 74.2 | 67.5 | 50.3 | 0.8 | 72.3 | 47.3 |
| HYB-FPGDN (3×[FP-GDN + float conv4] + 1×SWA) | 64 | 3.7 | 3.9 | 3.5 | 3.8 | 3.7 | 4.0 | 3.7 |

Query counts (dist ≤ 128 / > 128): P=16 3076/1020, P=32 2860/5332, P=64 2126/14258, P=128 1384/31384.

**gap × distance breakdown for HYB-DN4** (dist ≤ 128 = inside the window / dist > 128 = outside):

| P | gap0 in / out | gap1 in / out | gap2 in / out | gap4 in / out |
|---|---|---|---|---|
| 32 | 98.8 / 99.3 | 99.6 / 99.3 | 96.3 / 95.2 | 1.3 / 0.7 |
| 64 | 99.2 / **95.0** | 98.9 / 92.8 | 92.2 / 76.7 | 0.9 / 1.0 |
| 128 | 97.4 / 73.2 | 96.8 / 66.2 | 88.9 / 48.5 | 0.9 / 0.8 |

**Honesty probe:** the same trained HYB-DN4 evaluated with the SWA mixer output zeroed:

| P | all | gap0 | gap2 | dist≤128 | dist>128 |
|---|---|---|---|---|---|
| 32 | 74.6 (vs 74.5 intact) | 99.2 (99.2) | 95.6 (95.6) | 75.1 | 74.3 |
| 64 | 66.9 (vs 67.0) | 95.3 (95.5) | 78.7 (78.8) | 71.8 | 66.2 |

**Reading:**
- The SWA layer contributes **≤0.2 pp anywhere**. HYB-DN4 is effectively a 3-layer 0-mul DN4 with a dead attention block.
- It is **not** hiding behind the window. Out-of-window recall (dist > 128) is 95.0% at P=64, gap 0, all served by the DN4 state.
- The in/out difference grows with distance: 99.2 → 95.0 at P=64 and 97.4 → 73.2 at P=128. That is the signature of state decay/interference over distance, not of a window edge.
- The float control **HYB-FPGDN failed to train** under both the v1 and v2 protocols: 3.7% at P=64 ≈ 1/P guessing, loss on the ln P plateau. With m4's FPGDN at lr 2e-3 / 1500 steps this is an optimisation failure, not evidence of capacity. The 0-mul arms escaped the plateau by step ~300; FP-GDN never did in 1500 steps. **We have no working float reference for the gap task.** That is the biggest hole in this milestone.

## Part 4: int16 shift-normalised block-exponent state

**Mechanism** (`int_fwd(..., state="i16")`):
- Per head, store a mantissa M (int16, \|M\| ≤ 2^14) and an exponent e_h (int8), with S = M << e_h.
- Decay: M − M>>k1 − M>>k2 (same as int32).
- Reads: (Σ ±M rows) shifted by (e_h − log2 K).
- Writes: the update is shifted right by e_h before it is added.
- After each write: if max\|M_h\| > 2^14, shift right by s and add s to e_h (s found by comparisons). If max\|M_h\| ≤ 2^13 and e_h > 0, shift left and decrement e_h.
- Only +, −, shifts, compares and selects. The write candidate is a transient int32 ALU temp; the **stored** state is int16.

**Results (all fair-task 0-mul models):**

| model | P=16 \|Δ\| pp | P=32 | P=64 | P=128 | max\|S\| int32 (bits) | max e_h | max stored \|M\| |
|---|---|---|---|---|---|---|---|
| Q_all_dn4 (d_k=32) | 0.00 | 0.00 | 0.04 | 0.03 | 1.22M (20.2) | 7 | 16384 |
| DN4 d_k=128 conv4 K=8 | 0.00 | 0.00 | 0.00 | 0.01 | 1.00M (20.0) | 6 | 16384 |
| DN4 d_k=128 conv4 K=16 | 0.00 | 0.00 | 0.02 | 0.00 | 1.51M (20.5) | 7 | 16384 |
| DN4 d_k=128 conv4 K=32 | 0.00 | 0.00 | 0.00 | 0.05 | 2.33M (21.2) | 8 | 16384 |
| DN4 + conv4 (gap task, d_k=32) | 0.0 (75.7 vs 75.7) | 0.0 (71.1 vs 71.1) | 0.1 (57.8 vs 57.7) | — | 0.59M | — | ≤16384 |
| DN4 + 1-shift (gap task, d_k=32) | 0.1 (27.7 vs 27.8) | 0.0 | 0.0 | — | 0.70M | — | ≤16384 |

- Integer audits use the first 128 of the 256 eval sequences.
- int32-vs-float argmax agreement is ≥98% except the d_k=32 DN4 at P≥64 (92.6% / 85.9%), the same rounding-drift regime M6 reported.
- **Bytes per layer:** d_k=32/H=6: int32 24,576 B → int16 12,294 B (12,288 + 6 exponent bytes) = **1.999×**, i.e. BF16 bytes + H bytes. d_k=128/H=2: 131,072 → 65,538 B.
- **The d_k=64 model was not trained**, so Part 4 covers d_k=32 and d_k=128 only.
- "0 multiplies" is verified at the level of the NumPy reference (shift/compare/select only). It has **not** been checked by RTL or disassembly in this milestone.

## Verdicts (pre-registered, applied as written)

1. **Pure 0-mul DN4 recall gate: PASS.** Best 0-mul DN4 (d_k=128 + 0-mul conv4 + K=8) scores 100.0% at P=64, gap 0, vs matched-shape Float-DN4 (d_k=128) at 99.7%. Gap −0.3 pp ≤ 3 pp.
   - *Caveats:* single seed; both models at ceiling, so P=64 no longer discriminates (P=128 OOD: 95.7 vs 83.9, also in DN4's favour). The matched Float-DN4 uses the shift, not a float conv4 (that control was not run). K was "tuned" on the same seed, but all K tie at P=64, so selection bias is nil.
   - At M6's own shape (d_k=32 + shift) the gap reproduces at **−25.4 pp (KILL-level)**. Width and/or the conv mixer rescue it; Part 2a cannot say which.
2. **0-mul conv4 multi-gap gate: FAIL.**
   - At P=32, gap 1 = 98.0% is within 5 pp of gap 0 (95.0%) ✓, but gap 2 = 86.6% is 8.4 pp below ✗.
   - The "> 30 pp over DN4 + 1-shift" clause passes easily (+94.8 pp at gap 1, +83.2 pp at gap 2).
   - gap 4 is ≈1% (structural, outside the 4-tap reach).
3. **3:1 hybrid gate: KILL.**
   - P=64, gap 0 = 95.5% ✓. gap 2 = 78.8% ✗ (< 80, a narrow miss).
   - The "≤2 pp of HYB-FPGDN" clause is formally unmet: HYB-DN4 is +91.6 pp *above* a control that never trained. That makes the clause uninformative, not a pass.
   - The honest diagnostic, requested explicitly: HYB-DN4 does **not** win because of attention. Zeroing the SWA layer changes nothing, and out-of-window recall is DN4's.
4. **int16 block-exponent state gate: PASS.** |acc(i16) − acc(i32)| ≤ 0.05 pp across P ∈ {16, 32, 64} (and 128) on every fair-task 0-mul model, and ≤ 0.1 pp on the gap-task models. State memory is cut 1.999× (BF16 bytes + one exponent byte per head), with only shift/compare/select operations.

## Implication: rent a GPU, or keep 0-mul on silicon only?

**0-mul DN4 is not intrinsically a weak recall layer.** The M6 gap is an artefact of d_k=32 + 1-token shift, made worse by the super-additive compounding of quantisers. The int32-memory objection is resolved by int16 block-exponent state at ≈0 accuracy cost. On that evidence I would **not** confine 0-mul to Track-1 silicon yet.

A small, targeted GPU spend is justified, but only after these cheap fixes, which are CPU-feasible on one VM:
- **(a)** Seed replication of the Part 1 anatomy and the d_k=128 gate (every cell here is n=1).
- **(b)** Separate d_k from conv4: 0-mul DN4 d_k=128 + shift, d_k=32 + conv4, and Float-DN4 + float conv4.
- **(c)** **A float GDN reference that actually trains on the gap task** (lr / steps sweep). Without it, Gates 2–3 have no baseline.
- **(d)** Reach gap 4: a wider 0-mul conv (6–8 taps) or a trained 2-layer composition.

Separately, the hybrid's attention layer is dead weight on this task. If a 3:1 hybrid is kept for real LMs, that has to be justified on LM perplexity or long-context data, not on MQAR.

## Reproduce (on a boat VM, never locally)
```
python tools/bench_m8b_mqar_anatomy_hybrid.py --self-test
results/m8b_mqar_anatomy/queue2.sh   # reads jobs2.txt: "ARM SEED [LR]"
python tools/bench_m8b_mqar_anatomy_hybrid.py --report --outdir results/m8b_mqar_anatomy/runs
```
