Read-only review. No edits, no compute. All seven docs read. Live figures (21:55) from your message, not verified in repo.

## 1. Position and M10b-route risk

**Portfolio tonight**
- **Track 1: 8.0/10, unchanged.** Still no energy ratio. Cycle ratios 10–24× are not energy. Score moves only on GDN power.
- **Track 2: 5–6/10.** A1 −10.3% is solid over 3 seeds, but at 4.2M params with zero CPU-decode evidence. Sparse keys dead. Mechanism of win still unknown.
- **Both:** no real-world workload on either track. MQAR is synthetic; M11a `Q8_0` head is the only shippable item.

**Caveat 1 — 2 residual DRC on `GDN-40`: repair before paper freeze.**
- Frozen contract says `0` unresolved DRC. As-is, R2 is **not met** for the headline baseline. Disclosure alone leaves "baseline not closed" as an easy reviewer hit.
- Fix is cheap: route-only repair (more detailed-route iterations or a rip-up of the two nets) at the same floorplan. Then re-extract SPEF, rerun STA and power.
- No gate-sim rerun needed if no cells change.
- If it will not close at matched utilization: report both matched (2 DRC) and relaxed (0 DRC) results. Do not quietly relax GDN-40 only.
- Margin is thin (`f_max` 25.84 vs 25 MHz); recheck setup and hold after repair.

`★ Insight ─────────────────────────────────────`
SAIF records toggles per net name. Route-only repair keeps the netlist, so the existing SAIF still annotates. Any buffer-inserting ECO breaks that and forces new gate sims. Keep repair route-only.
`─────────────────────────────────────────────────`

**Caveat 2 — sampled 8-step GDN SAIF scaled by RTL cycles: publishable only with validation.**
Contract said full-window SAIF "not truncated", so this is a real deviation. Full window is ~57M cycles at ~230 cyc/s ≈ 69 h per design, so the deviation is defensible. Three problems, three cheap fixes:

| Problem | Fix |
|---|---|
| Method asymmetry: DN full-window, GDN sampled | Apply same 8-step estimator to DN, compare with DN full-window truth. Gives measured estimator error. |
| First 8 steps start from zero state; may miss flush/drain phases | Scale per phase (step / flush / drain / idle) × exact RTL phase cycles, not one average. |
| No steady-state anchor for GDN | One full trace per P per GDN design (~1/32 of window, roughly 2–5 h each, 4 sims). Report full/sampled ratio. |

- Bias direction is probably conservative (zero state toggles less, so GDN energy understated). That is my inference; the anchor must show it.
- Label everywhere as "sampled-activity, cycle-scaled", never "full-window SAIF".
- If the final ratio sits within estimator error of the `2.0×` / `2.5×` gates, the gate is **not passed** until anchors are in.

## 2. Next two milestones

### Track 1: **(A) DVS first.** (B) `4+4` waits for M12.

Why:
- **Paper gap:** the flagship lacks a real trained workload. DVS fixes that; `4+4` repairs LM, which Track 1 does not sell.
- **M11b prior:** hard top-8 lost +21%. Four shared rows is close to a dense-small head, so the equal-byte dense-small control likely wins.
- **M12 dependency:** if lag-1 keys matter, `4+4` shared rows should carry them. Running `4+4` before M12 tests the wrong design.

**Pre-gate, zero VM:** from DN idle power (already measured), compute `E_stream = N_active·E_step + T·P_idle`. Idle skip saves dynamic energy only; latch retention leaks regardless. If leakage dominates at DVS duty cycle, stop here.

**Spec `A0` (software-only, 1 CPU VM, no RTL):**
- **Data:** DVS128 Gesture, held-out subjects, original timestamps, 1 ms bins. Ingress filter and downsample frozen on train and charged in ledger.
- **Stage 0 (no training, minutes):** silent-bin fraction and run lengths after filter. **Kill if median silent fraction < 50%** (skip ceiling under 2×). I expect this to be the real risk: gesture motion and sensor noise may leave few empty bins.
- **Model constraint:** empty bin must give write gate exactly 0 and input-independent decay, or `n·Δλ` is not exact.
- **Arms, 3 seeds:** DN at `dn_head_tile_v2` config; same checkpoint skip-off; fitting INT8 causal CNN; event-driven LIF SNN.
- **Pass:**
  - `0` skip-vs-per-bin mismatches (state and output hash, including λ saturation and state-dead).
  - Accuracy within 1 pp of the better baseline.
  - `0` missed deadlines.
  - Projected ≥ 2× J/stream with idle leakage and ingress charged.
  - Skip-on vs skip-off ≥ 1.5× on the same checkpoint.
- **Kill:** > 2 pp loss, or advantage < 1.3× once charged, or unfixable mismatch.
- **Unlocks:** RTL skip wrapper and gate-level run (a later VM). Baseline energy here is modeled, labelled as such.

### Track 2: `M12` causal deconfound

One LR for every arm: **`4e-3`**, no 300-step sweeps (M11b showed they rank-invert). References at `4e-3` already exist: A1 3 seeds, M8A FPGDN seed 0 (45.87).

| Arm | Change vs A1 | Seeds | Closes |
|---|---|---|---|
| `A1` anchor | none; curve must match M11b bit-exact | 0 | harness drift |
| `L0` | no conv; key from `x_t` | 0,1,2 | lag 0 |
| `L1` | no conv; key from `x_{t−1}` only; gates unshifted | 0,1,2 | lag 1, gate-shift |
| `LM` | no conv; per-head key lags `{1,1,2,4}` | 0,1,2 | multi-lag |
| `C0` | learned conv4, key init lag 0 | 0,1,2 | init vs learning |
| `A1_shift` | old arm at `4e-3` | 0 | LR confound |
| `L0`, `L1` at `8e-3` | LR robustness | 0 | LR × lag |
| `FPGDN+conv4` | A1 mixer transplanted | 0 | portability |
| `A1+gate-shift` | gates fed shifted input | 0 | gate-shift |
| `A1+SiLU`, `A1+head-norm` | add one FPGDN part | 0 | SiLU, head-norm |

20 runs, 5 waves of 4, decisive lag arms first. Expect ~20 h on an M11b-class VM; last wave (SiLU, head-norm) drops on a pre-registered time rule.

**Gates (paired windows, plus between-arm L3 doc contrasts):**
- **G1, LR:** `A1_shift@4e-3` still ≥ +5% PPL and loses ≥ 50% of suffix gain → mixer effect is real. Under +3% → M11b LOO claim was an LR artifact; rewrite that section.
- **G2, lag (primary):** `L1` beats `L0` by ≥ 3% PPL, all seeds same sign, CI < 0, suffix contrast ≤ −0.010 nats/tok with CI < 0. **Kill** induction-key story if |Δ| < 1% or signs split.
- **G3, multi-lag:** `LM` beats `L1` by ≥ 2%, CI < 0. If `LM` is within +1% of A1, fixed zero-parameter wiring replaces conv4.
- **G4, init:** `C0` within 1% of A1 → learning finds the lag; init is not the mechanism.
- **G5, transplant:** `FPGDN+conv4` ≤ −5% vs FPGDN → effect is portable. Near 0 → it is an interaction with the A1 wrapper.

**Unlocks dyadic decay:** G1 real, plus a winner frozen (best of A1 / `LM`). Then, before any dyadic training, a **zero-training kernel microbench** of the recurrence step at 2B-class width, 4T. If the integer/dyadic kernel is under 1.15× the float kernel, whole-model ≥ 1.3× cannot happen; kill it there.

**Kills Track 2 scaling:** G2 kill plus G4 tie (win is a generic learned local mixer, no novelty), or the microbench fails. A1 then stays a baseline only.

`★ Insight ─────────────────────────────────────`
Lazy decay wins in Track 1 because sparse keys leave most rows untouched. Dense A1 touches every row each step, and on SIMD a float multiply costs about the same as a shift. So any CPU speedup would come from int16 state halving memory bandwidth, not from dyadic decay itself. The microbench separates the two cheaply.
`─────────────────────────────────────────────────`

## 3. Execution order and stop rules

1. **Now:** leave `bx_7pc3w2dr` alone. Do not commit M11b yet.
2. **M11b local fixes:**
   1. Apply Fable's 13 and Astra's 7 items.
   2. Regenerate summary, tables and manifest from frozen raw JSON.
   3. Run `--report` and `--verify-manifest`.
   4. Short re-audit, then commit and push. Fix `STATUS.md` (still says M11b active).
3. **When GDN sims finish, before `boat stop`:**
   1. Pull raw STA, DRC, SAIF and logs.
   2. Run the three repairs on the same VM: GDN-40 route-only DRC fix, DN estimator check, four full-trace anchors.
   
   Step 2 needs your yes: it extends TTL by roughly 6–12 h (my estimate).
4. **Audit raw ledgers against scripts:**
   - `summarize.py` `value or -1` on `0.00` slack.
   - `None` deadline-miss drop in `whole_model_mqar_ledger.py`.
   - DRC count must actually gate R2.
   - Sampled GDN power flagged in JSON.
   - Setup and hold for all three designs.
   - Routed latch-slice fraction.
   - Idle policy dated before power was seen.
5. **Independent Fable and Astra audits** of M10b-route. Confirm VM gone in `boat list`.
6. **User decision gate**, read against frozen gates:
   - Whole-model ≥ 2×: launch `A0` and `M12`, one VM each.
   - 1–2×: `M12` goes; `A0` only if the idle-leakage pre-gate passes.
   - ≤ 1×: no `A0`; publish bottleneck; `M12` still goes.

**Do not spend compute on:**
- Full 57M-cycle GDN gate sims.
- Extra seeds for the `swiglu` / `ogate` LOO arms.
- Any PK-DN or sparse-key recipe tweak.
- Resolving the dk256 `H=1` confound (kill stands on dk64).
- `4+4` or Block-WTA before M12.
- Branch B.
- Dyadic training before the microbench.
- UPduino.
- M11a tail closure or ARM work before the 77.3 baseline PPL is diagnosed.

Skipped: `results/`, RTL, `summarize.py` and ledger source, both breakthrough-proposal docs, any web check of DVS128 event rates. Risks: trace length and gate-sim hours are estimates; DVS silent-bin fraction is unmeasured and could kill (A) at Stage 0; I do not know whether DN and GDN-8 closed at 0 DRC.
