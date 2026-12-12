# T1-A: continuous-stream exact `n·Δλ` idle skipping (MIT-BIH primary). 2026-12-05

**Verdict: the application claim FAILS (`CONDITIONAL ACCEPT KILL` confirmed by independent Fable 5.2 and Astra forensic audits). Two separate gates fail.** Exact idle skipping works against the extended B16 software reference tile (`0` mismatches over 42.9M ticks), permitting root clock gating between events (modeled `19.1×` vs naive full-step re-execution at `δ* = 64`; `1.0025×` without gating). But DN4 misses every accuracy gate, and a small W8A8-simulated event-driven GRU (`GRU-ED32`) is both more accurate than DN4 and cheaper per correct annotated beat even under worst-case hardware repricing (`0.099×` baseline → `0.422×` with 64-lane MAC tile leakage and `2×` dynamic overhead).

| Gate (pre-registered / audited) | Threshold | Result | Verdict |
|---|---|---|---|
| Stage 0 ECG: DS2 median silent-tick fraction at the DS1-selected δ | ≥ 65% | **96.97%** (`δ* = 64 adu`, grid max; `71.7%` at `δ = 5`) | PASS |
| Stage 0 ECG: retention-adjusted skip-on/off ceiling | ≥ 2.5× | **21.0×** at `δ* = 64` (`3.09×` at `δ = 5`) | PASS |
| Stage 0 CASAS Aruba: integrity and continuity, median / p10 training-day silence, ceiling at 100 ms retention | verified; ≥ 85% / ≥ 70%; ≥ 1.5× | MD5 OK, internal continuity audited; **99.18% / 98.69%**; **3.11×** (`2.57×` with 1 Hz readouts). Raw-release cross-check **UNVERIFIED** (HTTP 500) | **`PASS_INTERNAL_UNVERIFIED`** (`training_authorized=false`; not trained, see §2) |
| Step 1: skip-on vs tick-by-tick dense extended B16 software tile, every DS2 record, 3 seeds | 0 mismatches | **0 / 298,182 reads, 0 / 1,521,051 state digests, 0 / 132 stream-end comparisons** (42.9M ticks; `di = 17` absent from frozen M10b RTL; no wake controller synthesized) | **PASS (extended software tile only)** |
| Step 2: DN4 DS2 VEB F1 within 2.0 pp of the best comparator | ≥ −2.0 pp | **−14.31 pp** vs event-driven `GRU-ED64` (paired record-block 95% CI −22.87 to −4.91; leave-record-202-out **−14.49 pp**) | **FAIL** |
| Step 2: DN4 VEB floor Se ≥ 78%, PPV ≥ 82% | both | Se **40.72%**, PPV **29.42%** (3-seed mean; every seed fails) | **FAIL** |
| Step 3 (physical gate): post-route ECG hardware measurement | measured | Trace-driven modeled ledger only; ECG wake path and GRU tile not synthesized | **UNMEASURED** |
| Step 3.1 (modeled): J/correct annotated beat, DN4 skip-on vs naive full-step skip-off | ≥ 2.5× | **19.1×** (95% CI 16.5–21.9) at `δ* = 64` (`δ` ceiling range `3.1×–21×`; `2.5×` breakeven at **98.5 nJ/silent tick**; `0.998×` if silent tick priced at wake cost) | PASS (modeled, naive skip-off) |
| Step 3.2 (modeled): J/correct annotated beat, DN4 skip-on vs always-active GDN-40 | ≥ 5.0× | **507×** (418–604) | PASS (modeled; scheduling effect; `19.95×` vs event-driven GDN-40) |
| Step 3.3 (modeled): J/correct annotated beat, DN4 skip-on vs competitive event-driven baseline | ≥ 2.0× | **0.099×** vs W8A8-simulated `GRU-ED32` (0.091–0.107; **0.155×–0.422×** under leakage + `2×` dynamic repricing), quality-qualified | **FAIL** |
| Step 3.4 (modeled): un-gated `ALWAYS_ON` row | report | skip-on/off **1.0025×** (corrected for tile-leakage double count: `133.49` vs `133.82 J/h`) | reported |
| Modeled service time vs 1 tick (`2,778 µs`) | all fit | **All modeled service times fit one tick** (`0` analytic misses; omits MLP/wake/stall/rescale variance) | PASS (modeled check) |

**Bottom line.** Astra's predicted failure mode happened. Exact `n·Δλ` idle skipping is a real, bit-exact scheduler property of the extended integer B16 software tile that permits root clock gating between events. On a sparse real stream, however, per-wake and retention cost dominate. One DN4 head-step costs 1,188 nJ for a 32 KiB state (and DN4 retention + decision reads alone total `0.363 J`, already `4×` `GRU-ED32`'s `0.091 J` baseline budget). A W8A8-simulated `GRU-ED32` (`187 nJ/event` baseline; `0.422×` ratio even after adding 64-lane MAC tile leakage and `2×` dynamic overhead) classifies better (`VEB F1` `0.415` vs `0.340`). DN4's `23.6×` per-step advantage over GDN-40 holds against GDN on associative-memory workloads, not against a tiny event-driven GRU on beat classification. The real-stream application headline is dropped, Fable gap #4 stays **open**, and Track 1 readiness remains **8.0 / 10**.

---

## 1. Protocol as executed

The tool is `tools/bench_t1a_continuous_idle_skip.py`. All VM-generated data/training/oracle/ledger JSONs carry the immutable VM execution tool SHA-256 `ac1322edfde0…` (verified against `results/t1a_continuous_idle_skip/provenance/bench_t1a_continuous_idle_skip.ac1322edfde0.py`); post-audit report/verifier hardening updates only `summary.json`, `selftest_report.json`, and `manifest.json` with a separate provenance copy.

**Protocol deviation from `docs/plans/astra-road-to-10-2026-12-05.md`:** Astra's blueprint listed CASAS Aruba as primary with diagonal-SSM and last-event classifier controls. Because the raw CASAS release returned HTTP 500 (§2), Steps 1–3 ran on MIT-BIH ECG as primary, and diagonal-SSM / last-event controls were omitted (omitting extra lightweight controls can only strengthen the negative verdict against DN4).

The run used one boat VM, `bx_fkq73wg7` (large: 8 vCPU / 16 GB). It ran from about 13:08 to 19:20 UTC and was then stopped. No compute ran on the Mac apart from local post-audit sensitivity/manifest verification.

- **Data.**
  - **MIT-BIH:** PhysioNet `mitdb/1.0.0`, open access. The SHA-256 of every `.dat/.hea/.atr` file is recorded in `stage0_pregate.json → ecg.meta.file_sha256`.
  - **CASAS:** Zenodo `10.5281/zenodo.17180309`, `new_labeled_data.zip`. MD5 is `86954063e1d2099d288f59227b19a749` (matches the pin); SHA-256 is `c7d97c44…6296`.
- **ECG split.** The conventional de Chazal **record** split was used: DS1 for training and DS2 for testing, with paced records 102, 104, 107 and 217 excluded. DS1-val is `DS1[1::4]` = **106, 114, 119, 203, 209, 230**, and DS1-fit is the remaining 16 records. DS2 was used only for the Stage-0 silence measurement, final evaluation, and comparator selection. PhysioNet's MIT-BIH directory notes that records 201 (DS1-fit) and 202 (DS2) come from the same subject; removing record 202 from DS2 leaves the accuracy kill unchanged (§4). AAMI classes are N/S/V/F; Q beats are not scored.
- **Encoder.** Frozen before the data was opened:
  - Integer, shift-only high-pass: `B += ((x<<8) − B) >> 7; y = x − (B>>8)`.
  - Causal send-on-delta on lead MLII: an event fires when `|y − ref| ≥ δ`, and then `ref = y`. This uses compares and subtracts only.
  - Event code: `(clip(y>>3, −64, 63) + 64)·2 + up`, giving 256 codes.
  - Decision tick = reference R annotation + 90 samples (250 ms). The ledger therefore scores **per correct annotated beat** and excludes beat-detector energy and errors.
- **Model specification.** Frozen in the tool header before training.
  - **DN4 (integer head + fake-quant readout):** one `dn_unbuf_b16` head, 128 × 128, K = 8, int16 (32 KiB state), with B16 lazy-decay arithmetic. A LUT maps each code to `(ki, ks, v, di, bj)`, so ingress has zero multipliers. There are two fixed decision queries.
  - **Silent tick:** the only transition is `λ ← sat32(λ − 128)`, followed by the repo's `dead_rule`. There is no write and no read. Skip-on applies n silent ticks as `λ ← max(λ − (n << 7), INT32_MIN)` plus one dead check. This uses only a shift, a subtract and compares. The closed form is exact because `dead_rule` is monotone in λ, and once state is dead it stays canonical.
  - There is no short-conv history to drain: the body is pointwise on the event code.
  - **Fixed read gain:** reads are shifted left by 4.
- **Baselines.** All families use the same input codes, the same common readout MLP (in → 64 → 4, float linear ops with fake-quantized operands) at decision ticks, and the same class-weighted cross-entropy.
  - **GDN (FP32 64 KiB quality paired with integer 32 KiB tile pricing):** one 128 × 128 gated-delta head evaluated in FP32 (64 KiB state), priced against the routed integer 32 KiB GDN-40 tile both as always-active and as event-driven. A LUT supplies k, v, α and β. Silent ticks apply a learned per-tick decay α0 with β0 = 0.
  - **GRU-AA (W8A8 simulated):** GRU with h = 128, stepped on every tick (silent ticks get a SILENT code). Weights, embeddings and hidden states are quantized onto INT8 grids while matrix ops, biases, sigmoid/tanh and scales run in float.
  - **GRU-ED (W8A8 simulated):** GRU with h ∈ {32, 64, 128}, stepped on events only. Its input is the code embedding plus a learned log2 bucket of the idle gap; its readout sees h plus a learned log2 bucket of the ticks since the last event.
- **Matched search budget.** Every family got the same per-configuration search:
  - lr ∈ {1e-3, 3e-3} at seed 0, 30 epochs (GRU-ED had 3 widths explored at the family level).
  - Epoch chosen by argmax of DS1-val VEB F1.
  - Seeds 0, 1 and 2 were then run at the chosen lr.
  - TBPTT over DS1-fit records split into 4 segments (16 for GRU-AA, which changes boundary resets), with chunks of 128 events or 2,048 ticks.
  - Each recurrent family's deployed state budget is at most 32 KiB (GDN accuracy uses a 64 KiB FP32 state).

## 2. Stage 0 (both screens; no training)

**MIT-BIH.** The DS1-val proxy is a class-balanced ridge on the reconstruction window [R−180, R+90), using waveform features only. The rule selects the largest δ that stays within 1.0 pp of the raw proxy.

The proxy is weak: raw VEB F1 is 0.295. It also generally **rose** with δ, reaching 0.522 at δ = 64 (with a minor dip from 0.515 at δ = 40 to 0.512 at δ = 48), possibly because coarse encoding denoises. So the rule selected the **grid maximum, δ* = 64 adu (0.32 mV)**. This is disclosed as a limitation of the proxy. The gate would pass at any δ ≥ 5, where silence is 71.7% and the ceiling is 3.09×.

At δ*, DS2 per-record silence ranges from 90.7% (record 213) to 98.9% (record 121). DS2 has 458,035 events in 14.3M ticks. The longest event-to-event silent run is 2,029 ticks (longest unbroken scheduler jump 2,020 ticks, since an annotated decision tick splits that run), and the peak rate is 57 events/s. Even if every tick woke the engine, the modeled service time fits one 2.78 ms tick. The full sweep is in `stage0_pregate.json → ecg.sweep`.

**CASAS Aruba (Milan as replication).**

| home | messages | days (train/val/test) | backwards clock steps | gaps > 1 h excluded | excluded h | train-day silence p0/p10/median/max | daytime median | ceiling (optimistic / 1 Hz readouts / un-gated) |
|---|---|---|---|---|---|---|---|---|
| Aruba | 1,719,558 | 220 (132/44/44) | 1 (−23.6 h) | 32 | 61.7 | 97.93 / 98.69 / 99.18 / 99.59% | 98.85% | 3.11× / 2.57× / 1.000× |
| Milan | 433,665 | 83 (50/17/16) | 1 (−17.4 h) | 81 (incl. one 292 h) | 423.8 | 98.68 / 99.06 / 99.36 / 99.98% | 99.04% | 3.14× / 2.58× / 1.000× |

- **Duplicated midnight block.** Each home has one midnight where the export repeats the date. For Aruba, lines after `2011-05-23 23:39` restart at `2011-05-23 00:02`, and `05-24` follows later. It cannot be decided which block is real, so the whole overlap is excluded from both numerator and denominator as a clock jump.
- **Raw-release cross-check.** `casas.wsu.edu/datasets/aruba.zip` returned HTTP 500, so the labelled export was **not** cross-checked against the raw release.
- **Decision on CASAS.** Astra's text says an unverified raw check means "stop before training". CASAS therefore did not pass *cleanly*, and Steps 1–3 were run on MIT-BIH only. CASAS was not trained, and Milan has no accuracy replication.

## 3. Step 1: bit-exact idle-skip oracle (extended B16 software tile only)

- **Dense oracle (patched software copy; no RTL replay of `di = 17`).** The repo's beat-level Python tile model `bench_m10b_preroute_qual.dn_unbuf_b16` was imported read-only and patched in memory with one extra `LOG2A` entry (`−128` at index `di = 17`) plus `bj = 5` on silent ticks. **Important RTL boundary:** frozen `rtl_xrac/dn_v2/dn_v2_consts.svh` accepts 5-bit `di` and natively supports `bj = 5` (write disable), but its ROM table stops at `di = 16` and defaults to `0` for `di = 17`. Frozen M10b RTL is preserved untouched; Step 1 therefore certifies exactness against the **extended B16 software tile**, not a routed RTL replay.
- **Skip-on.** An independent vectorised implementation that wakes only on events and decision reads (sharing arithmetic primitives `CFG.ef`, `scale`, `rsg`, `dead_rule`, `h8`).
- **What was compared:**
  - every requested prediction (both queries);
  - the state digest `h8(valid-masked M, [λ, B_h])` at every wake and every readout;
  - the final state after the trailing idle run.

| seed | ticks | reads compared | read mismatch | digests (wake+readout) | digest mismatch | end mismatch |
|---|---|---|---|---|---|---|
| 0 | 14,300,000 | 99,394 | 0 | 507,017 | 0 | 0 |
| 1 | 14,300,000 | 99,394 | 0 | 507,017 | 0 | 0 |
| 2 | 14,300,000 | 99,394 | 0 | 507,017 | 0 | 0 |

Real DS2 exercised **6,454 / 6,414 / 6,455** exponent rescales (seeds 0 / 1 / 2). It never reached state death: the longest unbroken scheduler jump is 2,020 ticks (within the 2,029-tick max event gap), about 4 half-lives. The death, saturation and boundary paths are covered by `oracle_directed.json`, which passes:

- 4,000 random and boundary states (λ near INT32_MIN, B_h ∈ {0, 1, 2, 3, …, 2^14}, n up to 20k) for the closed form against n literal dense ticks: 0 mismatches (note: on realistic streams state dies well before `INT32_MIN`).
- A synthetic stream with a 28k-tick gap (3 idle deaths), dense one-per-tick bursts, 19 forced rescales and an idle tail, checked against the extended software tile oracle: 0 mismatches.
- `ev_step` against the repo's vectorised `mix_b16` on an event-only trace: 0 mismatches.

A planted idle-constant drift (−127 instead of −128) is caught by the negative regressions in `selftest_report.json`.

The skip path uses **no multiplier and no float**: one shift, one subtract, a saturate compare and the `dead_rule` compares. It was not synthesized (`rtl_xrac/t1a_wake/` was not created; timer wrap and wake-controller gate-level replay remain open). Its cost is charged as modeled (§5).

## 4. Step 2: accuracy (DS2, de Chazal record split, 3 seeds)

| family | lr (DS1-val VEB F1 at 1e-3 / 3e-3) | VEB F1 | VEB Se | VEB PPV | SVEB F1 | macro-F1 N/S/V/F |
|---|---|---|---|---|---|---|
| **DN4** (integer head + fake-quant readout) | 3e-3 (0.338 / 0.374) | **0.340** (0.350, 0.303, 0.367) | 0.407 | 0.294 | 0.007 | 0.310 |
| GDN (FP32 64 KiB; weak training, best ep 1–2) | 3e-3 (0.331 / 0.375) | 0.276 | 0.295 | 0.261 | 0.000 | 0.275 |
| GRU-AA W8A8-sim h=128 | 1e-3 (0.707 / 0.701) | 0.451 | 0.827 | 0.320 | 0.106 | 0.317 |
| GRU-ED W8A8-sim h=32 | 3e-3 (0.599 / 0.620) | 0.415 | 0.519 | 0.346 | 0.027 | 0.337 |
| **GRU-ED W8A8-sim h=64** | 1e-3 (0.598 / 0.548) | **0.483** | 0.546 | 0.433 | 0.018 | 0.358 |
| GRU-ED W8A8-sim h=128 | 1e-3 (0.639 / 0.601) | 0.464 | 0.470 | 0.460 | 0.021 | 0.355 |

- **DN4 vs the best comparator (`GRU-ED64`):** −14.31 pp, paired record-block 95% CI [−22.87, −4.91] → FAIL.
- **Leave-record-202-out sensitivity (shared subject with DS1-fit record 201):** DN4 VEB F1 **0.34084** vs `GRU-ED64` **0.48573** (**−14.49 pp**; `GRU-ED32` 0.41566, `GRU-ED128` 0.46754). The accuracy kill is unchanged without retraining.
- **Floors:** Se 40.72% and PPV 29.42%. Every seed fails → FAIL.
- **Integer vs float twin (metric agreement):** DN4 integer vs float-twin DS2 VEB F1 is `0.350/0.349` (s0), `0.303/0.303` (s1), and `0.3665/0.3681` (s2, `0.155 pp` diff) — close metric agreement across seeds (no prediction-level parity claimed); the deficit is in the model/recipe, not quantization.
- **Confusion matrices** for every family and seed, with rows true N/S/V/F, are in `energy_ledger.json → accuracy.*.confusion_by_seed`. DN4 seed 0: `[[38766, 910, 3822, 753], [1780, 13, 41, 3], [1613, 79, 1509, 20], [342, 5, 39, 2]]`.

**Honest limits.**

- **No family reaches the 78/82% floor.** De Chazal's linear model reached those numbers with hand-built RR and morphology features on the full-rate signal. In this run, every model is trained from scratch on CPU, sees only the δ = 64 send-on-delta events, and gets no explicit RR features.
- **The proxy chose a very coarse δ** (§2). A finer δ might lift every family. That was not tested, because δ was frozen by the pre-registered rule.
- **The ranking is still the decisive result.** At matched inputs and an equal deployed state ceiling, every W8A8-simulated GRU beats DN4 by ≥ 7.5 pp VEB F1.
- **GDN baseline restriction.** The GDN baseline was restricted to decay-only silent ticks so that it could be trained in event-compressed form, and its training diverged early (best epoch 1–2); "DN4 beats GDN on accuracy" carries no weight.

## 5. Step 3: trace-driven hardware-anchored energy ledger (DS2: 22 records, 11.03 h, `CG_RET` unless noted; physical gate UNMEASURED)

### Pricing

| term | value | tag |
|---|---|---|
| DN head-step | 1,188.1 nJ / 620.8 cyc | extracted + characterized (v2 P64) |
| GDN-40 head-step | 28,029.9 nJ / 6,259 cyc | extracted + characterized (v2 P64, phase-weighted) |
| 32 KiB resident retention | 5.049 µW (slices) + 0.417 µW (DN tile) = 5.465 µW | characterized + extracted |
| GDN retention | 5.049 + 0.808 µW = 5.857 µW | characterized + extracted |
| `ALWAYS_ON` idle power | DN 37.07 mW; GDN-40 72.68 mW (totals already include tile leakage) | extracted |
| INT8 MAC | 30.68 pJ | M5A placed VCD, modeled transfer (pre-route; omits tile leakage in base row) |
| weight / LUT bit read | 0.360 pJ/bit | modeled (`m10b_route_v2` weight-fetch row) |
| timer | 100 cells × 14.91 fJ per tick | modeled from routed DN per-cell-cycle energy |
| wake (λ adder, saturate, dead compares) | 400 cells × 14.91 fJ + 1 ICG cycle (52.8 fJ) per wake | modeled from routed DN per-cell-cycle energy |
| encoder | 400 cells × 14.91 fJ per tick, common to all families | modeled from routed DN per-cell-cycle energy |
| each DN4 / GDN decision read | priced as one full head-step (2 queries = 2 steps) | conservative to DN4 |
| GRU step time | MACs / 64 lanes at 25 MHz | modeled |

### Energy by row (per correct annotated beat)

| row | J/hour | µJ / correct annotated beat | correct beats (3-seed mean) |
|---|---|---|---|
| **DN4 skip-on** | 0.0822 | 22.76 | 39,872 |
| DN4 skip-off (naive full-step silent ticks) | 1.573 | 435.2 | 39,872 |
| GDN-40 always-active (FP32 quality / int tile price) | 36.60 | 11,545 | 34,981 |
| GDN-40 event-driven (FP32 quality / int tile price) | 1.440 | 454.1 | 34,981 |
| GRU-AA W8A8-sim h=128 | 2.442 | 942.5 | 28,588 |
| **GRU-ED W8A8-sim h=32 (baseline modeled)** | **0.00823** | **2.252** | 40,315 |
| GRU-ED W8A8-sim h=64 (baseline modeled) | 0.02489 | 6.464 | 42,484 |
| GRU-ED W8A8-sim h=128 (baseline modeled) | 0.08389 | 21.57 | 42,903 |
| DN4 skip-on `ALWAYS_ON` (leakage-corrected) | 133.49 | 36,941 | 39,872 |
| DN4 skip-off `ALWAYS_ON` (leakage-corrected) | 133.82 | 37,034 | 39,872 |
| GDN-40 always `ALWAYS_ON` | 274.5 | 86,587 | 34,981 |

### Modeled J/correct ratios (`comparator J/correct ÷ DN4 skip-on J/correct`; `> 1×` favors DN4)

| comparison | ratio | record-block 95% CI | target | verdict |
|---|---|---|---|---|
| vs DN4 skip-off (naive full-step silent ticks, `δ* = 64`) | **19.12×** | 16.55–21.89 | ≥ 2.5× | PASS (modeled; `δ` ceiling `3.09×–21.0×`) |
| ↳ *silent-tick sensitivity:* breakeven for `2.5×` / wake-priced silent tick | **98.48 nJ/tick** / **0.998×** | — | sensitivity | saving depends on avoided silent-tick cost |
| vs GDN-40 always-active | **507.2×** | 418.0–604.4 | ≥ 5.0× | PASS (modeled; scheduling effect) |
| vs GDN-40 event-driven | 19.95× | 17.64–23.15 | — | info |
| vs `GRU-ED32` (baseline modeled, quality-qualified) | **0.099×** | 0.091–0.107 | ≥ 2.0× | **FAIL** |
| ↳ *`GRU-ED32` repricing:* +16-lane tile leak (`1.294 µW`) / +2× dynamic / **+64-lane leak & 2× dynamic** | **0.155× / 0.198× / 0.422×** | — | sensitivity | **FAIL across entire range** (needs `+0.827 J` / `+1.805 µJ/ev` / `+20.8 µW` to tie DN4) |
| vs `GRU-ED64` (baseline modeled) | 0.284× | 0.264–0.307 | — | info (optimistic GRU pricing; not robust) |
| vs `GRU-ED128` (baseline modeled) | 0.948× | 0.884–1.008 | — | info (optimistic GRU pricing; +12.4 pp VEB F1 for GRU) |
| `ALWAYS_ON` skip-on vs skip-off (leakage-corrected) | **1.0025×** | — | report | skip saving requires root clock gating |

"Quality-qualified" is pre-registered as: DS2 VEB F1 ≥ DN4 − 2 pp, then the lowest J/correct among those. Every GRU-ED size qualifies, because each is more accurate than DN4.

**Reading the ledger.**

- **Where DN4 skip-on spends energy:** 0.545 J on event steps, 0.146 J on decision reads and 0.217 J on retention, over 11.03 h. Retention + decision reads alone (`0.363 J`) are `4×` `GRU-ED32`'s entire baseline budget (`0.091 J`), directly reflecting the 32 KiB resident state.
- **The 507× vs always-active GDN-40** is roughly the 23.6× per-step ratio times the 31× tick-to-event ratio. It is a scheduling result; against event-driven GDN-40, the ratio is 19.95×.
- **Against `GRU-ED32`,** even though `GRU-ED` uses optimistic pre-route MAC pricing without tile leakage in the baseline row, adding 64-lane MAC tile leakage (`5.176 µW`) and doubling dynamic energy only moves the ratio from `0.099×` to `0.422×` (still far below `2.0×` and far worse on VEB F1). A 128 × 128 matrix head is too heavy per sparse event for beat classification.
- **Modeled service time:** worst single-tick modeled service times (`74.5 µs` DN4, `751.1 µs` GDN, `3.48–36.96 µs` GRU) all fit inside one `2,778 µs` tick (analytic check; excludes MLP latency, stalls, wake latency, and variable rescale cycles).

## 6. What this means for Track 1

1. **Keep (as a scheduler property):** `n·Δλ` exact idle skipping is a verified property of the extended integer B16 software tile (shift, subtract, compare; 0 mismatches on 42.9M ticks), permitting root clock gating between events (`1.0025×` without gating). Do not put "19×" in the paper abstract or intro.
2. **Kill (application headline):** drop "DN4 + idle skip wins J/correct on a real sparse stream". On MIT-BIH, `GRU-ED32` is more accurate and ≥ 2.4× cheaper even under worst-case repricing (`0.422×`). Place MIT-BIH in a concise main-text **honest-limit box** and move full tables + CASAS Stage-0 to the appendix.
3. **What would have to change** to demonstrate a real-stream win:
   - a much smaller DN head (state and step energy scale roughly with `d_k·d_v`), or
   - a sparse continuous task whose memory capacity genuinely defeats small GRUs (matching what MQAR already proves).
4. **Not done:**
   - CASAS training (`PASS_INTERNAL_UNVERIFIED`, raw cross-check HTTP 500);
   - adding `di = 17` to a versioned RTL ROM and routing a wake controller;
   - gate-level SAIF windows (T1-B scope);
   - an unconstrained per-tick GDN;
   - any δ other than δ*.

## 7. Artifacts

`results/t1a_continuous_idle_skip/` contains 55 files (`manifest.json` + 54 tracked artifacts), ~13 MB, zero `.pt` checkpoints (checkpoints stayed on the VM):

- `stage0_pregate.json` (both screens; immutable VM artifact)
- `oracle_check_s{0,1,2}.json` and `oracle_directed.json` (immutable VM artifacts)
- `runs/train_*.json` (**24** runs: 6 families × 2 lr pilots at s0 + 2 extra seeds at chosen lr)
- `runs/eval_*.json` (**18** runs: 6 families × 3 seeds, with DS2 per-record predictions)
- `energy_ledger.json` (immutable VM artifact)
- `summary.json` (includes machine-verified post-audit sensitivities)
- `selftest.json` (11/11) and `selftest_report.json` (`OK`, with full reconciliation + negative regressions)
- `provenance/` (immutable VM run tool `ac1322edfde0` + current post-audit verification tool copy)
- `manifest.json`

Every JSON carries `tool_sha256` verified by full 64-hex SHA-256 against its copy in `provenance/`. `--verify-manifest` and `--self-test-report` pass locally: 0 mismatches, 0 `.pt`/`.pkl`/hidden dotfiles, 0 home-path leaks.

VM `bx_fkq73wg7` was stopped and is absent from `boat list`. Nothing is committed.
