# DVS128 Gesture A0 -- Stage-0 pre-gate tables

Verdict: **KILL** -- median test silent-bin fraction 0.0136 < 0.5 under raw and every validated filter (best = sensor_gate: tau16); projected skip-on/off ceiling 1.014x < 1.5x (L_f=0, clock-gated retention, best filter)

Samples: 1341 gesture segments from 122 recordings (fit 901, val 176, test 264). Non-monotonic timestamps: 0.

## A. Silent 1 ms bins, held-out test subjects user24..29

| variant | median | mean | min | max | pooled | event retention | runs | mean run (bins) |
|---|---|---|---|---|---|---|---|---|
| raw (tau1) | 0.00% | 0.02% | 0.00% | 0.91% | 0.02% | 100.00% | 260 | 1.13 |
| sensor_gate (tau16) | 1.36% | 7.10% | 0.00% | 78.48% | 6.27% | 98.94% | 42722 | 2.63 |
| cell_gate (cell1) | 0.00% | 0.02% | 0.00% | 0.91% | 0.02% | 100.00% | 260 | 1.13 |

## B. Threshold sweep (median silent fraction; val proxy accuracy decides, test only measured)

| threshold | val proxy acc | val median silent | test median silent |
|---|---|---|---|
| tau1 | 67.05% | 0.00% | 0.00% |
| tau2 | 66.48% | 0.00% | 0.00% |
| tau3 | 66.48% | 0.02% | 0.00% |
| tau4 | 66.48% | 0.06% | 0.00% |
| tau6 | 67.61% | 0.23% | 0.02% |
| tau8 | 67.05% | 0.64% | 0.04% |
| tau12 | 68.18% | 2.14% | 0.33% |
| tau16 | 66.48% | 5.33% | 1.36% |
| tau24 | 62.50% | 18.35% | 7.40% |
| tau32 | 64.20% | 35.46% | 18.98% |
| tau48 | 52.27% | 66.30% | 47.24% |
| tau64 | 44.89% | 88.60% | 75.47% |
| cell1 | 67.05% | 0.00% | 0.00% |
| cell2 | 62.50% | 0.59% | 0.11% |
| cell3 | 61.93% | 3.75% | 1.47% |
| cell4 | 62.50% | 9.40% | 5.36% |
| cell6 | 59.09% | 25.87% | 21.79% |
| cell8 | 54.55% | 48.57% | 40.81% |

Proxy: ridge (lambda=1000.0, val-selected) on log1p 8x8x2x8-chunk counts; raw val acc 67.05%; selected sensor tau=16, cell c=1 (within 1.0 pp).

## C. Silent-run length histogram (test, bins)

| variant | 1-1 | 2-2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-128 | 129-256 | 257-512 | 513-1024 | 1025-4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 238 | 19 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sensor_gate | 25631 | 7431 | 5022 | 2724 | 1153 | 519 | 190 | 43 | 6 | 2 | 1 | 0 |
| cell_gate | 238 | 19 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## D. Skippable fraction after temporal-filter flush L_f and energy ceiling (test)

| variant | L_f | skippable (median) | ceiling gated agg | gated median-stream | ungated agg |
|---|---|---|---|---|---|
| raw | 0 | 0.00% | 1.0002x | 1.0000x | 1.0000x |
| raw | 1 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| raw | 2 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| raw | 4 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| raw | 8 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| raw | 16 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| sensor_gate | 0 | 1.36% | 1.0666x | 1.0138x | 1.0004x |
| sensor_gate | 1 | 0.25% | 1.0403x | 1.0024x | 1.0002x |
| sensor_gate | 2 | 0.08% | 1.0302x | 1.0008x | 1.0002x |
| sensor_gate | 4 | 0.01% | 1.0208x | 1.0001x | 1.0001x |
| sensor_gate | 8 | 0.00% | 1.0132x | 1.0000x | 1.0001x |
| sensor_gate | 16 | 0.00% | 1.0075x | 1.0000x | 1.0000x |
| cell_gate | 0 | 0.00% | 1.0002x | 1.0000x | 1.0000x |
| cell_gate | 1 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| cell_gate | 2 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| cell_gate | 4 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| cell_gate | 8 | 0.00% | 1.0000x | 1.0000x | 1.0000x |
| cell_gate | 16 | 0.00% | 1.0000x | 1.0000x | 1.0000x |

## E. Events per 1 ms bin (test, whole sensor)

Total bins 1793601, mean 61.16 events/bin; bins with 0 events: 293.
Quantiles (events/bin): q0.01=6, q0.05=14, q0.1=20, q0.25=33, q0.5=52, q0.75=79, q0.9=117, q0.99=188.
Full exact histogram: `stage0_pregate.json` -> stats.test_event_count_hist.exact_nonzero.

## F. Energy anchor (post-route Sky130HD DN anchor; system-level ingress/projections modeled)

E_step = 1074.3 nJ tile (extracted, 43.25 mW x 24.84 us) + 81.9 nJ latch-slice R/W (modeled from characterized 1.00 mW slice active) = 1156.2 nJ.
Idle per resident head: clock-gated retention 5.599 uW (DN 0.441 uW + 128 x 0.040299999999999996 uW slices); un-gated 37.015 mW.

## G. Deadline (busiest held-out stream)

```json
{
 "busiest_stream": "ibmGestureTest/user25_led/10.npy",
 "busiest_mean_ev_per_ms": 194.02853107344632,
 "peak_bin_stream": "ibmGestureTest/user28_lab/10.npy",
 "peak_ev_per_bin": 380,
 "ingress_capacity_ev_per_ms_modeled": 25000.0,
 "dn_step_us": 24.84,
 "bin_us": 1000,
 "peak_bin_service_us": 40.04,
 "peak_bin_meets_1ms": true
}
```

## H. Gate (machine)

```json
{
 "verdict": "KILL",
 "reasons": [
  "median test silent-bin fraction 0.0136 < 0.5 under raw and every validated filter (best = sensor_gate: tau16)",
  "projected skip-on/off ceiling 1.014x < 1.5x (L_f=0, clock-gated retention, best filter)"
 ],
 "best_filter": "sensor_gate",
 "best_filter_variant": "tau16",
 "best_median_silent_frac": 0.013640275286282233,
 "ceiling_Lf0_gated_x": 1.0137613704507116,
 "raw_median_silent_frac": 0.0,
 "rule": {
  "median_silent_frac_min": 0.5,
  "skip_ceiling_min_x": 1.5,
  "ceiling_definition": "min(aggregate, median-stream) E_off/E_on at L_f=0, clock-gated retention leakage",
  "filter_selection": "largest threshold with val proxy acc >= raw - 1.0 pp (fit user01-19, val user20-23)"
 }
}
```

Self-test: OK (10/10).
