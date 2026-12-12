# BitAi breakthrough review, 2026-12-03 (read-only, nothing run or edited)

One correction first: **A1 has no shift-decay.** In `tools/bench_m8b_mqar_anatomy_hybrid.py::ABlock.mix`, A1 decay is float `α = clamp(sigmoid(wa x), A_MIN)`. The LOO arm `A1_shift` swaps the conv4 mixer for the 1-token `tshift`; it does not touch decay. So "Branch A = shift-decay drives win" is not testable by M11b. I reframe Branch A as "A1 recurrence-side recipe drives win".

## 1. Brutal Post-Mortem of What Changed Overnight

**Why Top-8 works on MQAR, fails on LM**

- **MQAR wants hash, LM wants kernel.** MQAR keys are discrete symbols; read must be exact, crosstalk is the enemy. Two random 8-sparse supports overlap in `K²/d_k` coords: 1 at d_k=64, 0.25 at d_k=256. Good for MQAR, bad for LM, where read `q·k` must be graded similarity between near-but-not-equal contexts.
- **Top-K kernel is discontinuous.** Small change in `x` flips support, so `q·k` jumps. No smooth generalization across similar contexts.
- **Capacity is not binding at T=256.** H=4 × d_k=64 gives 256 slots for 256 tokens. Sparse keys buy capacity LM cannot use here and pay for it in kernel quality.
- **STE is biased.** `topk_sparse` (`tools/bench_m11b_a1_sparse_lm.py`) forwards `normalize(x·mask)`, but backward is gradient of `normalize(x)` on dense x. For Gaussian-like x, top-8 holds about 50% of energy at d=64 and about 20% at d=256 (my estimate, not measured). Cosine between forward key and gradient surrogate is then about 0.71 vs 0.45.
- **Suffix gain reading.** Sparse dk64 gets −0.007, same as FPGDN. A1 dense gets −0.029. Sparsity erases exactly the A1-specific distant-context win, then costs local PPL on top.

**Why d_k=256 is worse (+32% vs +20%)**

- Lower STE fidelity (0.45 vs 0.71 above).
- Rarer support overlap (0.25 coord), so read ≈ 0 until supports align, and gradient to align them is the biased one.
- **Confound:** dk256 arm runs H=1. It loses 4 independent α/β timescales. "Wider is worse" is not cleanly a width result.

`★ Insight ─────────────────────────────────────`
- Delta rule corrects error only along `k`. With hard sparse `k`, correction lands on 8 rows; a nearby context with different support never sees it. Dense keys spread correction over a neighborhood, which is what LM needs.
- A1's distant-context edge has a visible candidate cause in code: `conv_init` sets key tap to previous token (`w[d:2d,1]=1`), q and v to current. Memory starts as "prev token → this token" table, an induction prior. FPGDN conv starts as identity tap. Hypothesis only; I did not confirm M11b `GBlock` uses `conv_init`.
`─────────────────────────────────────────────────`

**What dies or pivots if seeds 1–2 confirm**

| Yesterday's priority | Fate |
|---|---|
| 1. Head diet | Done (M11a). Q8_0 stays; shortlist needs tail fix (see 3). |
| 2. Sparse-key cell for LM | Dead as replacement for dense keys. |
| 3. PK-DN capacity law | Pivot to Track 1 / exact-retrieval only. Not an LM claim. |
| 4. SWA-256 + mega-state | Mega-state with sparse addressing dies as primary LM memory; survives only as sidecar. |
| 5. Retrofit distillation | Survives; target cell must be dense-key A1. |

Track 1 consequence: `dn_head_tile_v2` is hard-key (K=8 of 128). P5 already showed DN4 LM suffix gain +0.0031. M11b now says cause is key sparsity, not only integer quantization. Track 1 cannot claim LM with current keys.

## 2. Track 1 Breakthroughs (8 → 9+)

**T1-a. Block-WTA keys with softmax STE**

- Math: split d_k=128 into 8 blocks of 16. Key = signed argmax per block. `q·k` = signed count of matching blocks, in {−8..8}/8: graded, locality-sensitive (WTA hashing). Train with per-block softmax, temperature annealed, gradient through softmax (not through dense normalize).
- Hardware: 8 comparator trees replace top-8-of-128 sort. Row index = `block·16 + argmax`, so the 8 rows are distinct by construction (tile header requires distinct `ki`). Index bus 8×4 bit instead of 8×7. Still 0-mul, 0-float, same state.
- Why it could beat current: fixes both kernel discontinuity and STE bias, costs less logic.
- Why it could fail: 16-way argmax may still be too coarse for LM; MQAR capacity may drop (16 codes per block).
- Gate (1 VM, M11b protocol, 3 arms): pass if LM PPL ≤ +5% vs A1 and suffix gain CI excludes 0, with MQAR P=128 recall ≥ 95%. Kill if PPL > +12%.
- Overlaps PK-DN addressing from yesterday; new part is kernel and gradient.

**T1-b. Lag-key wiring in integer DN4**

- Math: `k_t` from `x_{t−1}` (ternary Conv4 exists: `Conv4(tern=True)`, taps in {−1,0,1}). In hardware this is one delay register.
- Test: DN4 + ternary lag-key conv on M8A LM protocol. Pass if suffix gain ≤ −0.010 with CI excluding 0 and PPL improves ≥ 5% vs DN4 62.08. Kill if suffix gain stays ≥ 0.
- Fail mode: hard keys still block it (then T1-a is prerequisite).

**T1-c. Exact-copy sidecar for LM**

- Math: 0-mul body predicts logits; DN memory stores `prev-context hash → token id` and adds a threshold-gated bonus to the retrieved token's logit. Memory does exact recall only; body does graded semantics.
- Prior art exists (pointer sentinel, continuous cache, kNN-LM). Novel part is O(1) state, integer-only, sparse-hash form.
- Gate: PPL ≥ 3% better than body alone and suffix gain ≤ −0.015. Kill at < 1%.

## 3. Track 2 Breakthroughs

**Sparse keys for LM: kill as replacement, allow one sidecar test.** Clean form: residual split with zero-init gate.

```
u_d = β_d (v − S_d k_d)                 # dense A1, unchanged
u_s = β_s (v − S_d k_d − S_s k_s)       # sparse stores only what dense missed
o   = q_d S_d + g · q_s S_s,  g init 0
```

At g=0 this is exactly A1, so it cannot start worse. Pass if PPL ≤ −2% vs A1 at equal params. If it fails, kill sparse keys for LM permanently.

**Branch A (recurrence-side recipe drives win)**

- **A-1. Multi-lag key bank.** Heads use key lags {1,1,2,4} instead of all 1. Memory becomes in-context skip-gram table at O(1) state. Three arms: lag 0 (identity), lag 1, multi-lag. Prediction: lag 0 drops suffix gain to about −0.007; multi-lag gains ≥ 2% PPL. Kill if lag 0 ≈ lag 1.
- **A-2. Residual dense+sparse** as above.
- LOO gap: three arms do not span the seven A1–FPGDN differences. Untested: key-lag init, SiLU on q/k/v, head RMSNorm, v clamp.

**Branch B (FFN/gate drives win)**

- **B-1. Tail closure for M11a shortlist.** Sketch logits for 126k tail tokens are noisy; restricted softmax misprices tail mass. Add per-token bias `σ_v²/2` (log-normal correction, σ_v from calibration residual) and grow M when sketch margin is small. Testable offline in NumPy on existing dumps, no VM. Pass: fallback PPL +23.6% → ≤ +2%, HellaSwag ≥ −0.5 pp, speed ≥ 1.5× at 4T. Kill if PPL stays > +8%.
- **B-2. Event-driven ternary FFN.** ReLU² gives exact zeros; with ternary `w2`, output = signed sum of active columns only. Measure activation density on existing A1 checkpoint first. Pass: ≤ 10% active at PPL ≤ +1%. Adjacent to parked block-MoE idea and to Deja Vu / ProSparse.

## 4. Top 3 Ranked Bets

| # | Bet | Ceiling | Novelty | Depends on | 1-VM gate |
|---|---|---|---|---|---|
| 1 | Lag-key memory (A-1 + T1-b) | T2 8.5, T1 9 | Medium-high | M11b `A1_shift` LOO | lag 0 vs 1 vs multi; suffix gain |
| 2 | Tail closure (B-1) | T2 7.5 | Medium | Nothing | Offline, PPL ≤ +2% |
| 3 | Block-WTA + residual sidecar (T1-a + A-2) | T1 9.5, T2 8 | High | Seeds 1–2, M10b-route final | PPL ≤ +5%, MQAR ≥ 95% |

**Must wait before any VM launch**

- **M11b seeds 1–2:** confirms A1 vs FPGDN gap and sparse kill. Bet 3's design assumes the kill.
- **M11b LOO:** decides Branch A vs B. Bet 1 launches only if `A1_shift` loses most of the suffix gain.
- **M10b-route SAIF power:** cycle ratio 10× is not energy. Latch-array state replaces SRAM, so the 7.26× SRAM-byte advantage needs re-pricing in area and leakage. No Track 1 RTL change (T1-a) before the ≥ 2.5× head-step energy gate is read.
- **Runs now:** B-1 only (offline, no dependency).

Not checked: `dn_unbuf_b16` Python model, `gdn_head_tile_v2.sv`, `results/m11b_a1_sparse_lm/`, whether M11b `GBlock` uses `conv_init`, whether LR was swept per arm (A1 4e-3 vs others 6e-3), and no web prior-art search.
Risk: everything in section 1 rests on seed 0; energy fractions (50%/20%) are my Gaussian estimates, not measurements.
