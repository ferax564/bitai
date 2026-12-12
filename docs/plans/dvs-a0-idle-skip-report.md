# Track 1 A0: DVS128 Gesture idle skip. Stage-0 KILL (2026-12-03)

**Verdict: KILL at the automatic Stage-0 pre-gate. No training was run.** Both pre-registered kill conditions fired:

| Gate | Threshold | Measured (held-out user24..29, 264 gesture segments) |
|---|---|---|
| Median silent 1 ms bin fraction, raw | ≥ 50% | **0.00%** (mean 0.02%, max 0.91%) |
| Median silent fraction, best validated noise gate (sensor τ=16) | ≥ 50% | **1.36%** (mean 7.10%, keeps 98.94% of events) |
| Skip-on / skip-off energy ceiling (L_f=0, clock-gated retention, best gate) | ≥ 1.5× | **1.014×** median stream (1.067× aggregate) |

`--train` and `--eval` refuse to run (exit 3) because the Stage-0 verdict is KILL. The 3-seed arms (`DN_skip_on`, `DN_skip_off`, `INT8_CNN`, `LIF_SNN`) were not trained. This report contains no accuracy, bit-exact oracle, or J/decision numbers.

## Why it dies

A DVS128 gesture is not a sparse-in-time stream at 1 ms. On the held-out subjects the sensor emits a mean of **61 events per 1 ms bin**. The median is 52, the 1st percentile is 6, and the 99th is 188. Only **293 of 1,793,601** test bins are empty. Moving arms and sensor background activity keep almost every bin occupied. Idle skipping can only save energy on bins with no work, so the ceiling is close to `N_bins / N_active` ≈ 1.0.

The energy side behaves as Fable predicted, except that the risk sat in the data rather than in leakage. Clock-gated retention for one resident head is 0.441 µW (DN tile) plus 128 × 0.0403 µW (latch slices), or **5.6 µW**. That is about 5.6 nJ per idle 1 ms bin, compared with **1,156 nJ** per stepped bin. Leakage would therefore allow a ceiling near `1/(1−silent)`, but the silent fraction is about 0. With an un-gated free-running clock (37.01 mW), idle bins cost about 37 µJ in both arms, and the ratio falls to **1.000×**. Root clock gating is required for any skip saving, but here the saving it would protect does not exist.

A threshold aggressive enough to reach 50% silence does not preserve the gesture signal. At τ=48 the test median is 47% silent, and the validation proxy falls 14.8 pp, from 67.05% to 52.27%. At τ=64 the test median is 75% silent and the proxy falls 22.2 pp. The cell-level gate shows the same pattern: c=8 gives 40.8% silence for a 12.5 pp drop. **No filter that stays within 1 pp of the raw proxy reaches more than 1.4% median silence.**

## Protocol (as executed)

- **Data.** IBM DVS128 Gesture, using the tonic 1.7.0 pinned archives `ibmGestureTrain.tar.gz` and `ibmGestureTest.tar.gz`. These were fetched through figshare's public v2 API (`api.figshare.com/v2/file/download/{38022171,38020584}`). The plain `figshare.com/ndownloader` URL returned an empty HTTP 202 bot-check response. That check was not bypassed; the documented API endpoint served the same files. The MD5s match tonic's pins. SHA-256: train `7ca8fba7…bbb7`, test `c6bfdf58…4f57`. Per-file SHA-256 for all 1,341 segments is in `dataset_digests.json`. The archives hold 122 recordings and 29 subjects. Timestamps were checked: 0 non-monotonic.
- **Splits (subject-disjoint).** fit = user01–19 (901 segments), val = user20–23 (176), test = official user24–29 (264). Test subjects were used only to measure silence and event statistics. No threshold, λ, or filter choice saw them.
- **Binning.** `bin = floor(rint(t_ms·1000) / 1000 µs)` is causal and fixed. Spatial downsampling uses `x>>3, y>>3` to give 16×16 signed ON/OFF counts.
- **Noise gates.** Two gates were tested. The sensor gate drops a bin when it has fewer than τ events, for τ ∈ {1…64}. The cell gate zeroes 16×16 cells with fewer than c events, for c ∈ {1…8}. Each gate keeps the largest threshold whose validation accuracy on a frozen ridge proxy stays within 1.0 pp of raw. The proxy uses log1p 8×8×2 × 8-chunk counts; λ=1000 was chosen on validation at raw. The proxy is a cheap stand-in for "does not strip gesture events", not the A0 model. Raw validation accuracy is 67.05%.
- **Energy anchor.** Label: *post-route Sky130HD DN anchor; system-level ingress/projections modeled*. The extracted terms are DN active power of 43.25 mW over 621 cycles (24.84 µs at 25 MHz), giving 1,074.3 nJ per head-step, gated DN leakage of 0.441 µW, and un-gated idle power of 37.01 mW. The characterized latch-slice terms are 1.00 mW active and 0.0403 µW leakage per slice. The modeled terms are 512 R/W beats per step × 4 slices, giving 81.9 nJ, and AER ingress at 1 event per cycle. Formulas: `E_on = N_act·E_step + (T − N_act·t_step)·P_idle` and `E_off = N_bins·E_step + N_bins·(1 ms − t_step)·P_idle`.
- **Deadline (informational).** The busiest held-out stream is `user25_led/10` at 194 events/ms. The peak bin is 380 events (`user28_lab/10`), which takes 40.0 µs to service against a 1 ms budget. Deadlines were never at risk; the gate failed on silence alone.

## Caveats (honest limits of this kill)

1. **Stream unit = labelled gesture segment, not full recording.** The tonic/figshare mirror is pre-segmented, so the inter-gesture gaps of the 122 full recordings are absent. The original full-recording archive (`DvsGesture.tar.gz`, IBM Box) was not fetched because it needs an interactive download. Gaps would add some silence. However, the within-gesture duty cycle measured here is about 100% occupied, so even a stream that is half gaps tops out near 2×. The pre-registered target task is gesture *recognition*, and that is what was measured.
2. **The proxy is not the model.** A stronger classifier could tolerate a higher τ. Even so, τ=64 (75% silent) removes so much signal that the linear proxy loses 22 pp. Reaching the 50% gate would need roughly τ≥48, and at that point the 1 ms "empty" bin is a heavily thresholded construct rather than real sensor silence.
3. **Coarser bins do not rescue the idea.** Longer bins only make empty bins rarer. DVS128 Gesture is the wrong workload for exact `n·Δλ` idle skipping at 1 ms resolution. Any future Track 1 real-stream workload should first pass this same `--stage0` silence measurement, and should be a stream with genuine idle periods, such as sparse keyword spotting, surveillance DVS, or anomaly telemetry.

## What this means for Track 1

- The "energy per correct decision on a real stream" gap stays open. DVS Gesture cannot close it through idle skipping.
- The Stage-0 rule did its job. It cost one `large` VM for about 12 minutes and spent no compute on training, RTL, or oracles. The same tool, minus the data loader, can measure silence on any other candidate stream.
- The un-gated sensitivity (1.000×) confirms that root clock gating of the DN tile during idle bins is necessary for any future workload that does have silence.

## Artifacts

`results/dvs_a0_idle_skip/`: `stage0_pregate.json` (full stats, exact event-count histogram, sweep, energy anchor, gate), `summary.json`, `report_tables.md`, `test_streams.json`, `dataset_digests.json`, `selftest.json` (10/10), `selftest_report.json` (hygiene OK), and `manifest.json` (`checkpoint_bytes_committed: false`, verified). Tool: `tools/bench_dvs_a0_idle_skip.py`. Raw data stayed in `~/dvs_data` on the VM; there are no checkpoints. Nothing is committed.
