# BitAi strategic review, 2026-12-03 (read-only, nothing run or edited)

Readiness scores, Gate 0 thresholds and Track 1/2 ordering below are my judgment, not repo numbers.

## 1. Real-World Applications Audit

**Track 1 (0-mul, 0-float, O(1)-state silicon)**

| # | Application | Why BitAi could win | What kills it | Readiness |
|---|---|---|---|---|
| 1 | DVS gesture / AR wake | Event-sparse input plus bit-exact idle skip (add `nΔλ` to exponent): work scales with events. INT8 CNN pays per frame, LIF SNN pays leak per timestep. | Sensor and AER ingress power, event buffering, latch-array retention leakage during idle, input projection cost. | 2/10. No gesture model, no dataset run, no energy number. |
| 2 | Biomedical / industrial stream state tracking | Closest to proven skill: hard keys are a hash, MQAR-style exact binding, low duty cycle suits lazy decay. | ADC/AFE dominate at low sample rate; leakage dominates at low duty; a threshold detector often suffices. | 2/10. MQAR only, no real signal. |
| 3 | Rad-hard / multiplier-less MCU telemetry | Integer bit-exactness makes lockstep/TMR compare trivial; runs with no multiplier. | Latch-array state is SEU surface (ECC/TMR cost); tiny market; zero radiation data. | 3/10 as software demo, 1/10 as silicon. |
| 4 | Always-on audio / KWS / hearing aid | O(1) streaming state. | Dense periodic input means no idle skip; mel/FFT frontend needs multiplies; mic and ADC dominate; strong incumbents. | 1/10. Weakest of the four. |

- **No energy claim exists yet.** Cycle ratios of 10–24× are not energy; SAIF power is pending.
- **Latch-array re-pricing.** The 7.26× SRAM-byte advantage needs re-pricing now that state is a latch array.
- **LM is not a Track 1 application.** P5 was negative, and M11b seed 0 points at key sparsity as a cause.

**Track 2 (CPUs, normal LLMs)**

| # | Application | Status | Readiness |
|---|---|---|---|
| 1 | Q8_0 tied head on bitnet.cpp 2B4T | Verified: 1.270× 4T median (range 1.109–1.337), +0.015% PPL, −307.8 MB, stock binary. Blockers: baseline 77.3 PPL vs published 68.4 unexplained, ARM NEON untested, 8T d4096 regresses to 0.969×, long context dilutes the win. | 6/10. Only shippable item in the repo. |
| 2 | Dense A1 + cumulative dyadic decay for 1–3B ternary LLM | A1 40.98 vs FPGDN 45.50 is seed 0, small scale, BPE-4096. No integer A1 exists; decay speedup unmeasured. | 2/10 |
| 3 | Mass-corrected evicted-history memory for long-context decode | Paper idea. Needs a teacher–SWA gap ≥ 0.01 nats before anything else. | 1/10 |

**Does not work:**
- **Hard Top-8 as sole LM memory:** +20.0% PPL at dk64, +32.2% at dk256 (seed 0; dk256 confounded with H=1).
- **Two-stage shortlist for full-distribution scoring:** +23.6% fallback PPL, −3.20 pp HellaSwag. Usable only for greedy/top-k sampling.
- **Q4_0 head:** +3.57% PPL.
- **ReLU²-skip PR:** already retired.

`★ Insight ─────────────────────────────────────`
- Hard keys are a hash: exact recall, zero crosstalk. LM needs a kernel: graded similarity. One tile cannot be both, so Track 1 should sell exact-recall and event-sparse tasks.
- Idle skip, not zero multipliers, is the system-level lever. That is why DVS ranks first and KWS last.
`─────────────────────────────────────────────────`

## 2. Converged Roadmap

Both Dec 3 reviews agree: no new VM until both jobs close, hard Top-8 as sole LM memory is dead, and "Branch A = shift-decay" is untestable because A1 has float sigmoid decay.

**Gate 0 (no new VM)**

`M10b-route` closes when:
1. Detailed route finishes with 0 DRC for DN, GDN-8 and GDN-40 in the same flow.
2. Post-route SPEF STA shows slack ≥ 0 at 25 MHz for all three.
3. Gate-level SAIF covers the full window of all 6 npz including drains, with 0 mismatches and per-cell expected counts enforced.
4. Latch-array area and leakage are counted identically on both sides, and the OpenRAM failure is disclosed.
5. The whole-model ledger at 10 ms/tok uses the pre-declared idle-leakage policy.
6. The verdict is read against frozen gates: ≥ 2.5× head-step, ≥ 2.0× whole-model, 1–2× published with bottleneck, ≤ 1× retires the claim.
7. Astra's packaging hold is fixed: non-zero exit on a failed gate, no `.get(..., 0)` defaults, fresh run directory.
8. Independent Fable and Astra reviews are done.

`M11b` closes when:
1. Seeds 0–2 exist for all main arms.
2. LOO arms have 3 seeds, or are labelled single-seed (driver guarantees only seed 0).
3. Paired per-document between-arm deltas have CIs.
4. Best LR is not on a grid edge for any arm.
5. The dk256/H=1 confound is disclosed or resolved.
6. Independent reviews are done.

Astra's diagnostics on existing checkpoints (support overlap, one-head dense, one-head Top-32) can resolve item 5 cheaply.

**Track 1 order**

- **Energy ≥ 2×:** DVS gesture first, on the unmodified tile, with all three baselines (INT8 CNN, LIF SNN, same DN with skipping off).
- **Energy 1–2×:** gesture still goes first, since idle skip is the only route to a system-level win.
- **Energy ≤ 1×:** drop the energy claim; Track 1 becomes the bit-exact / no-multiplier niche (row 3).
- **4+4 shared+private keys:** software-only rider, zero RTL change. It ranks after gesture because it repairs LM, which is not the Track 1 market.
- **Block-WTA:** only if 4+4 fails for kernel-quality reasons, since it needs RTL changes.
- **Lag-key arm:** only if LOO says the mixer matters.

**Track 2 tree (read from LOO)**

- **Branch A — `A1_shift` loses most of the suffix gain:** run the multi-lag key bank (lag 0 vs 1 vs {1,1,2,4}; kill if lag 0 ≈ lag 1). Then dyadic decay as a separate speed gate (≤ 2% PPL, ≥ 1.3× 4T).
- **Branch B — FFN/gate explains it:** measure the teacher–SWA gap on a 0.5–1B model first. Build the memory only if the gap is ≥ 0.01 nats.
- **Tail closure:** worth the zero-VM check. It is offline NumPy on existing dumps, kill at > +8% PPL. Ceiling is low: even a pass speeds up the head only.

**Retired if seeds 1–2 confirm seed 0**

- Hard Top-8 as sole LM memory, at dk64 and dk256.
- "Wider sparse keys fix it".
- PK-DN capacity law as an LM claim.
- Mega-state sparse addressing as primary LM memory.
- Retrofit distillation onto a sparse-key cell.
- Track 1 LM claims with current keys.
- The shift-decay framing of Branch A.
- The "dead gradients" explanation.
- Shortlist as a full-distribution scorer, unless tail closure passes.

## 3. Documentation Checklist

**All four files**
- Label every number as verified, preliminary (seed 0 / in-flight), or gated bet.
- `≤ 0.024 pp` → `≤ 0.025 pp` (observed 0.0244140625).
- M10b-route "HELD / awaits go-ahead" → running, with partial results and no energy verdict.
- Add M11a and M11b; M11 coverage is currently zero.
- Never present cycle ratios as energy.
- Add links to the M11a report and its two reviews, `astra-review-m10b-pre-fixes-2026-12-02.md`, both Dec 3 proposals, and both scale-cpu-llm idea docs.

**`README.md`**
- Line 25: M10b-route status.
- Line 28: drop "Paused" from the Track 2 heading.
- Line 21: stale "queued".
- A1 "−10.65% vs FPGDN" compares against M8A 45.87. Against LR-tuned 45.50 it is about −9.9%, seed 0, preliminary.
- State that LM portability is arithmetic only (P4), not quality.

**`STATUS.md`**
- Date is 12-02.
- Lines 6 and 10: M10b-route status.
- Line 7: "paused" → active; "confirmed no benefit" → "no detectable benefit on 16 docs".
- Line 23: historical "queued" suffix line.
- "All Fable + Astra fixes applied and verified" is an overclaim: the packaging hold is open.
- Note the off-VM checkpoint backup is unverified.

**`bitai-10-of-10-breakthrough-plan.md`**
- §0 baseline "7/10 · 3/10" → 8.0 and the current Track 2 score.
- Step 2: "M9 currently running" is stale.
- Step 4: HELD, PAUSED and "all fixes verified" are all wrong.
- Step 5: decision tree predates M11; replace with the Branch A/B tree.
- Caveat the "~8× row-traffic" and 7.26× byte figures for the latch array.

**`bonsai-2.5-review-and-bitai-bridge.md`**
- §8.2: "BitNet-class quality per parameter" contradicts DN4 62.08 vs BitNet 52.72.
- §9.1: extend the ledger past M10b-pre; the M9 "paired suffix check open" row is closed.
- §9.2 #4: separate the retired ReLU²-skip PR from the M11a Q8_0 head candidate.
- §9.3: "Paused … confirmed" needs the same fix as STATUS.
- Add §10 for M10b-route, M11a and M11b.

**`m10b-preroute-qual-report.md` (Astra leftovers)**
- Scalar bound line 691 → 699.
- Six archives total 18,803,069 bytes.
- GDN equivalence sentence: vectorized comparison covers outputs; per-step state covers dense vs lookahead.

Not checked: `results/` dirs, RTL, the HTML dashboard, both M11a reviews, the two existing `*-applications-next-steps-2026-12-03.md` files (may duplicate this review), existence of the M11a dumps tail closure needs, and no web prior-art or market search.
Risk: live-state numbers are from your message, not verified in the repo, and every M11b conclusion rests on seed 0.
