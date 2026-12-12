## A. MQAR recall, fresh draw seed 9001+P (raw correct/total; float on 256 seqs, deployed on the first 128)

| arm | seed | P | float256 | float128 | int32 | B16 lazy-i16 | B16 vs i32 argmax agree | H128 LA-i16 | LA vs float agree |
|---|---|---|---|---|---|---|---|---|---|
| C128 | 0 | 64 | 16383/16384 = 99.99% | 8192/8192 = 100.00% | 8192/8192 = 100.00% | 8192/8192 = 100.00% | 8192/8192 = 100.00% | — | — |
| C128 | 0 | 128 | 31382/32768 = 95.77% | 15704/16384 = 95.85% | 15694/16384 = 95.79% | 15692/16384 = 95.78% | 16359/16384 = 99.85% | — | — |
| C128 | 1 | 64 | 16371/16384 = 99.92% | 8186/8192 = 99.93% | 8186/8192 = 99.93% | 8186/8192 = 99.93% | 8192/8192 = 100.00% | — | — |
| C128 | 1 | 128 | 30476/32768 = 93.01% | 15236/16384 = 92.99% | 15251/16384 = 93.08% | 15247/16384 = 93.06% | 16358/16384 = 99.84% | — | — |
| C128 | 2 | 64 | 16384/16384 = 100.00% | 8192/8192 = 100.00% | 8191/8192 = 99.99% | 8191/8192 = 99.99% | 8192/8192 = 100.00% | — | — |
| C128 | 2 | 128 | 31792/32768 = 97.02% | 15935/16384 = 97.26% | 15957/16384 = 97.39% | 15957/16384 = 97.39% | 16376/16384 = 99.95% | — | — |
| H128 | 0 | 64 | 16376/16384 = 99.95% | 8189/8192 = 99.96% | — | — | — | 8189/8192 = 99.96% | 8192/8192 = 100.00% |
| H128 | 0 | 128 | 30749/32768 = 93.84% | 15390/16384 = 93.93% | — | — | — | 15417/16384 = 94.10% | 16353/16384 = 99.81% |
| H128 | 1 | 64 | 16380/16384 = 99.98% | 8189/8192 = 99.96% | — | — | — | 8189/8192 = 99.96% | 8192/8192 = 100.00% |
| H128 | 1 | 128 | 31201/32768 = 95.22% | 15625/16384 = 95.37% | — | — | — | 15644/16384 = 95.48% | 16361/16384 = 99.86% |
| H128 | 2 | 64 | 16378/16384 = 99.96% | 8190/8192 = 99.98% | — | — | — | 8190/8192 = 99.98% | 8192/8192 = 100.00% |
| H128 | 2 | 128 | 31239/32768 = 95.33% | 15649/16384 = 95.51% | — | — | — | 15677/16384 = 95.68% | 16351/16384 = 99.80% |

3-seed means (pp): C128 P=64 b16 99.97 [100.0, 99.93, 99.99], C128 P=64 float128 99.98 [100.0, 99.93, 100.0], C128 P=64 float256 99.97 [99.99, 99.92, 100.0], C128 P=64 i32 99.97 [100.0, 99.93, 99.99], C128 P=128 b16 95.41 [95.78, 93.06, 97.39], C128 P=128 float128 95.37 [95.85, 92.99, 97.26], C128 P=128 float256 95.27 [95.77, 93.01, 97.02], C128 P=128 i32 95.42 [95.79, 93.08, 97.39], H128 P=64 float128 99.97 [99.96, 99.96, 99.98], H128 P=64 float256 99.96 [99.95, 99.98, 99.96], H128 P=64 la16 99.97 [99.96, 99.96, 99.98], H128 P=128 float128 94.94 [93.93, 95.37, 95.51], H128 P=128 float256 94.80 [93.84, 95.22, 95.33], H128 P=128 la16 95.09 [94.1, 95.48, 95.68]

## A2. Retrained checkpoints vs M10a (float recall on M10a's draw 7777+P, 256 seqs)

| arm | seed | P | M10a float | M10b retrain float |
|---|---|---|---|---|
| C128 | 0 | 64 | 99.99% | 99.99% |
| C128 | 0 | 128 | 95.71% | 95.71% |
| C128 | 1 | 64 | 99.91% | 99.91% |
| C128 | 1 | 128 | 92.80% | 92.80% |
| C128 | 2 | 64 | 99.98% | 99.98% |
| C128 | 2 | 128 | 96.90% | 96.90% |
| H128 | 0 | 64 | 99.88% | 99.88% |
| H128 | 0 | 128 | 93.91% | 93.91% |
| H128 | 1 | 64 | 99.95% | 99.95% |
| H128 | 1 | 128 | 95.08% | 95.08% |
| H128 | 2 | 64 | 99.94% | 99.94% |
| H128 | 2 | 128 | 95.36% | 95.36% |

## B. Bit-exactness on native traces (first 4 seqs of the saved draw, all 4 layers x 2 heads, every token)

| arm | seed | P | head-steps | y mism | state mism | vs vectorised fwd | bank-ledger mism | rescales | deaths | λ sat | extra |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C128 | 0 | 64 | 8192 | 0 | 0 | 0 | 0 | 644 | 0 | 0 | old-row underflow 768338, dead-drop 0 |
| C128 | 0 | 128 | 12288 | 0 | 0 | 0 | 0 | 859 | 0 | 0 | old-row underflow 1288739, dead-drop 0 |
| C128 | 1 | 64 | 8192 | 0 | 0 | 0 | 0 | 1290 | 1 | 0 | old-row underflow 1178445, dead-drop 2091 |
| C128 | 1 | 128 | 12288 | 0 | 0 | 0 | 0 | 1702 | 0 | 0 | old-row underflow 1950773, dead-drop 0 |
| C128 | 2 | 64 | 8192 | 0 | 0 | 0 | 0 | 508 | 5 | 0 | old-row underflow 821516, dead-drop 6895 |
| C128 | 2 | 128 | 12288 | 0 | 0 | 0 | 0 | 733 | 0 | 0 | old-row underflow 1349602, dead-drop 0 |
| H128 | 0 | 64 | 8192 | 0 | 0 | 0 | 0 | — | — | — | flushed-physical mism 0, E mism 0, drain passes 32 |
| H128 | 0 | 128 | 12288 | 0 | 0 | 0 | 0 | — | — | — | flushed-physical mism 0, E mism 0, drain passes 32 |
| H128 | 1 | 64 | 8192 | 0 | 0 | 0 | 0 | — | — | — | flushed-physical mism 0, E mism 0, drain passes 32 |
| H128 | 1 | 128 | 12288 | 0 | 0 | 0 | 0 | — | — | — | flushed-physical mism 0, E mism 0, drain passes 32 |
| H128 | 2 | 64 | 8192 | 0 | 0 | 0 | 0 | — | — | — | flushed-physical mism 0, E mism 0, drain passes 32 |
| H128 | 2 | 128 | 12288 | 0 | 0 | 0 | 0 | — | — | — | flushed-physical mism 0, E mism 0, drain passes 32 |

## C. Executable bank-transaction ledgers (same 4 seqs; 16-bit rows, 8 lanes, 128-bit beats, 4 x 32-bit banks)

| arm | seed | P | head-steps | R beats | W beats | drain beats | bank enables | bytes | B/head-step | multiplies | cycles (model) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C128 | 0 | 64 | 8192 | 2,827,552 | 1,433,536 | 0 | 17,044,352 | 68,177,408 | 8322.4 | 0 | 4,261,088 |
| C128 | 0 | 128 | 12288 | 4,407,968 | 2,178,784 | 0 | 26,347,008 | 105,388,032 | 8576.5 | 0 | 6,586,752 |
| C128 | 1 | 64 | 8192 | 3,274,160 | 1,923,600 | 0 | 20,791,040 | 83,164,160 | 10151.9 | 0 | 5,197,760 |
| C128 | 1 | 128 | 12288 | 5,152,768 | 2,932,608 | 0 | 32,341,504 | 129,366,016 | 10527.8 | 0 | 8,085,376 |
| C128 | 2 | 64 | 8192 | 2,975,824 | 1,455,472 | 0 | 17,725,184 | 70,900,736 | 8654.9 | 0 | 4,431,296 |
| C128 | 2 | 128 | 12288 | 4,738,688 | 2,301,072 | 0 | 28,159,040 | 112,636,160 | 9166.4 | 0 | 7,039,760 |
| H128 | 0 | 64 | 8192 | 16,842,752 | 16,777,216 | 131,072 | 134,479,872 | 537,919,488 | 65664.0 | 923,402,240 | 56,705,024 |
| H128 | 0 | 128 | 12288 | 25,231,360 | 25,165,824 | 131,072 | 201,588,736 | 806,354,944 | 65621.3 | 1,396,113,408 | 85,300,020 |
| H128 | 1 | 64 | 8192 | 16,842,752 | 16,777,216 | 131,072 | 134,479,872 | 537,919,488 | 65664.0 | 922,976,256 | 56,694,375 |
| H128 | 1 | 128 | 12288 | 25,231,360 | 25,165,824 | 131,072 | 201,588,736 | 806,354,944 | 65621.3 | 1,393,721,344 | 85,240,218 |
| H128 | 2 | 64 | 8192 | 16,842,752 | 16,777,216 | 131,072 | 134,479,872 | 537,919,488 | 65664.0 | 926,908,416 | 56,792,679 |
| H128 | 2 | 128 | 12288 | 25,231,360 | 25,165,824 | 131,072 | 201,588,736 | 806,354,944 | 65621.3 | 1,403,420,672 | 85,482,701 |

LA/DN physical byte ratio: {"64": {"per_seed_ratio_LA_over_DN": {"0": 7.889996169992265, "1": 6.468164747891399, "2": 7.5869379973714235}, "pooled_ratio": 7.261256902736213, "min_seed_ratio": 6.468164747891399, "n_paired_seeds": 3, "cycle_ratio_pooled": 12.252722361985592}, "128": {"per_seed_ratio_LA_over_DN": {"0": 7.65129520589207, "1": 6.2331280573717285, "2": 7.158934963691944}, "pooled_ratio": 6.963537763275124, "min_seed_ratio": 6.2331280573717285, "n_paired_seeds": 3, "cycle_ratio_pooled": 11.791832152045}}

## D. FineWeb-Edu LM portability (M8A DN4, trained fresh; state recurrence swapped only)

| length | rows | sim BPB | i32 BPB | i16pre BPB | B16 lazy BPB | B16−i32 ΔBPB [95% CI] | i16pre−i32 | B16/i32 argmax agree | rescale/hs | deaths/hs | λ range | e range | old-row underflow | dead-drop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T256 | 195 | 1.81656 | 1.81639 | 1.81630 | 1.81657 | +0.00017 [-0.00055, +0.00089] | -0.00009 | 93.75% | 0.0841 | 0.0007 | [-977351, 792918] | [-15, 12] | 54197087 | 765483 |

  T256 G2 on 16384 native LM head-steps: y mism 0, state mism 0, vs vectorised 0, bank-ledger mism 0; unbuffered 4052.0 B/head-step (d_k=64: 8 beats/row)

| T2048 | 16 | 1.76287 | 1.76239 | 1.76162 | 1.76251 | +0.00012 [-0.00053, +0.00074] | -0.00077 | 93.32% | 0.0831 | 0.0010 | [-982431, 799611] | [-15, 12] | 36361197 | 632462 |

  T2048 G2 on 65536 native LM head-steps: y mism 0, state mism 0, vs vectorised 0, bank-ledger mism 0; unbuffered 4211.3 B/head-step (d_k=64: 8 beats/row)


## E. Paired suffix NLL on identical targets [1024, 2048), 16 FineWeb-Edu docs (negative = distant context helps)

| arm | steps | test PPL T256 | variant | NLL full (nats) | NLL alt | full − alt (nats/token) [95% doc-bootstrap CI] | full − alt BPB [CI] | docs where full better |
|---|---|---|---|---|---|---|---|---|
| A4_bitnet_gdn | 4000 | 62.037 | h256_rolling | 4.1001 | 4.1023 | -0.0023 [-0.0033, -0.0013] | -0.0009 [-0.0014, -0.0005] | 14/16 |
| A4_bitnet_gdn | 4000 | 62.037 | reset768 | 4.1001 | 4.1007 | -0.0006 [-0.0009, -0.0003] | -0.0003 [-0.0004, -0.0001] | 14/16 |
| DN4 | 4000 | 71.567 | h256_rolling | 4.2486 | 4.2455 | +0.0031 [-0.0000, +0.0063] | +0.0013 [-0.0000, +0.0027] | 3/16 |
| DN4 | 4000 | 71.567 | reset768 | 4.2486 | 4.2470 | +0.0017 [+0.0000, +0.0036] | +0.0007 [+0.0000, +0.0015] | 4/16 |

## F. Gates (machine summary)
```json
{
 "P1": {
  "mismatches": 0,
  "head_steps": 122880,
  "rtl_replay_mismatches": 0,
  "rtl_files_verified": 6,
  "mq_matrix_complete": true,
  "rtl_replay_detail": {
   "C128_s0_P64.npz": 0,
   "C128_s0_P128.npz": 0,
   "H128_s0_P64.npz": 0,
   "H128_s0_P128.npz": 0,
   "directed_dn_edge.npz": 0,
   "directed_gdn_edge.npz": 0
  },
  "selftest_present": true,
  "directed_tests": 4,
  "directed_complete": true,
  "directed_all_bit_exact": true,
  "dn_edge_cases_pass": true,
  "gdn_synth_tests": 4,
  "gdn_synth_complete": true,
  "gdn_synth_all_exact": true,
  "lambda_saturations": 0,
  "gdn_int16_overflows": 0,
  "gdn_v_clips": 0,
  "expected_head_steps": 122880,
  "verdict": "PASS"
 },
 "P3": {
  "64": {
   "per_seed_ratio_LA_over_DN": {
    "0": 7.889996169992265,
    "1": 6.468164747891399,
    "2": 7.5869379973714235
   },
   "pooled_ratio": 7.261256902736213,
   "min_seed_ratio": 6.468164747891399,
   "n_paired_seeds": 3,
   "cycle_ratio_pooled": 12.252722361985592
  },
  "128": {
   "per_seed_ratio_LA_over_DN": {
    "0": 7.65129520589207,
    "1": 6.2331280573717285,
    "2": 7.158934963691944
   },
   "pooled_ratio": 6.963537763275124,
   "min_seed_ratio": 6.2331280573717285,
   "n_paired_seeds": 3,
   "cycle_ratio_pooled": 11.791832152045
  },
  "verdict": "PASS"
 },
 "P2": {
  "64": {
   "max_seed_abs_b16_minus_i32_pp": 0.0,
   "C128_b16_mean": 99.97151692708333,
   "H128_la16_mean": 99.96744791666667,
   "C_minus_H_pp": 0.004069010416657193,
   "floor_pct": 99.0,
   "n_seeds_c": 3,
   "n_seeds_h": 3
  },
  "128": {
   "max_seed_abs_b16_minus_i32_pp": 0.0244140625,
   "C128_b16_mean": 95.41015625,
   "H128_la16_mean": 95.08870442708333,
   "C_minus_H_pp": 0.3214518229166714,
   "floor_pct": 93.0,
   "n_seeds_c": 3,
   "n_seeds_h": 3
  },
  "complete_3_seeds": true,
  "parity_ok": true,
  "c_within_1p5_of_h": true,
  "floors_ok": true,
  "verdict": "PASS"
 },
 "P4": {
  "complete": true,
  "T256": {
   "dbpb": 0.0001735072879524586,
   "ci95": [
    -0.0005502438384181848,
    0.0008934481110521529
   ],
   "i16pre_dbpb": -8.783012149881796e-05,
   "i16pre_clips_m9_predicate": 0,
   "b16_lambda_sat": 0,
   "b16_store_bound_max": 16384,
   "lm_g2_head_steps": 16384,
   "lm_g2_mismatches": 0
  },
  "T2048": {
   "dbpb": 0.0001225113512651539,
   "ci95": [
    -0.0005317705152581879,
    0.0007418794014750692
   ],
   "i16pre_dbpb": -0.0007667130547546908,
   "i16pre_clips_m9_predicate": 0,
   "b16_lambda_sat": 0,
   "b16_store_bound_max": 16384,
   "lm_g2_head_steps": 65536,
   "lm_g2_mismatches": 0
  },
  "verdict": "PASS"
 },
 "P5": {
  "A4_bitnet_gdn|h256_rolling": {
   "mean_nats": -0.0022557031504106817,
   "ci95": [
    -0.0032953743646315205,
    -0.001270335761896213
   ],
   "distant_context_helps": true
  },
  "A4_bitnet_gdn|reset768": {
   "mean_nats": -0.0006038517839996871,
   "ci95": [
    -0.0009224244653376346,
    -0.0002950601180678803
   ],
   "distant_context_helps": true
  },
  "DN4|h256_rolling": {
   "mean_nats": 0.003099939420760478,
   "ci95": [
    -2.3577403911279e-05,
    0.0063226029048134786
   ],
   "distant_context_helps": false
  },
  "DN4|reset768": {
   "mean_nats": 0.0016678029308003772,
   "ci95": [
    2.2130725296777977e-07,
    0.003569778726448457
   ],
   "distant_context_helps": false
  },
  "verdict": "REPORTED"
 }
}
```
