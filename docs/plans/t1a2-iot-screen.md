# T1-A2-IOT — Multi-device IoT gateway: per-sensor state-recall capacity-wall screen

**Date:** 2026-12-05 · **VM:** shared `bx_5d23e8sm` (2 threads, one process at a time) · **Tool:** `tools/bench_t1a2_iot.py` ·
**Artifacts:** `results/t1a2_iot/` (all JSONs are stamped with the tool SHA-256; matching copies are in `provenance/`) · **Status:** uncommitted, for audit

## Verdict

**Pre-registered verdict, by the letter: STRONG PASS. Recommendation: do NOT promote to a T1-C flagship.**

Why the letter-verdict overstates it:
1. **3a passes only vacuously.** No GRU reaches DN4 − 2 pp. Against the best *unqualified* GRU (ED64, 42.7%) at base pricing, DN4 is **0.117× J/correct**: 8.5× *worse* per correct answer.
2. **The GRU curve is flat** from h = 32 to h = 512 (37–43%), and an **8× training budget** lifts it only to ≤ 46.7%. This is a *learnability* wall for BPTT-trained addressable memory, i.e. DN4's inductive bias (sensor-keyed write and read). It is not a demonstrated state-capacity wall.
3. **Retention is 89% of DN4's energy.** On this 0.40-packet/s stream the 32 KiB head's 5.465 µW dwarfs its compute.
4. **The application is solved by a lookup table.** "Latest reading per device" is exactly a 46-byte register file: 100% accurate, **0.0071 µW**, **≈ 877× lower J/correct than DN4** (modeled with the same constants). No learned memory is needed for this gateway task.

What genuinely holds:
- the real-data, zero-leak per-sensor recall task (best non-associative baseline 18.3%);
- DN4 98.4% vs GRU-ED32/64 ≈ 41–43% (−55 to −57 pp, tight CIs);
- **3.34× J/correct over GDN-40**, though GDN is 1.0 pp *more* accurate;
- **0 oracle mismatches**.

| Pre-registered criterion | Result | Status |
|---|---|---|
| 1. Real public dataset, ≥ 30 sensors, chronological split, zero leakage | Intel Lab 54-mote data, 52 live mote IDs (46 in test), 60/20/20 by packet count, bins fitted on train only | **PASS** (mirror, see §1) |
| 2. `GRU-ED32` and `GRU-ED64` trail DN4 by ≥ 10 pp | trail by **57.3 pp** and **55.7 pp** (day-block 95% CI [53.6, 61.8] and [52.3, 59.6]) | **PASS** |
| 3a. DN4 ≥ 2.0× J/correct vs the smallest quality-qualified GRU, at base and leakage-aware pricing | **No GRU qualifies.** All of h = 32 … 512 score 37–43% vs DN4's 98.4%. Criterion is vacuous; the spec's "note if even ED256/512 fails" applies | **VACUOUS** (see §5: DN4 *loses* J/correct to the unqualified small GRUs) |
| 3b. DN4 ≥ 2.0× J/correct vs GDN-40 | **3.34×** (day-block 95% CI 2.72–3.97) | **PASS** |
| 4. 0 mismatches in the `n·Δλ` oracle | 0 / 27,938 reads, 0 / 119,894 digests, 0 end mismatches (2 seeds × 24 h test slice) + directed checks | **PASS** |
| Kill: `GRU-ED32/64` matches DN4 | no (−55 pp) | not triggered |
| Kill: DN4 loses J/correct to a *quality-qualified* GRU | no qualified GRU exists | not triggered |

As computed by the tool, the matched-budget verdict is `STRONG PASS`. That rests on criterion 3a being vacuous. **It is a trainability result, not a proven capacity wall** (§4). DN4's absolute energy is 89% retention (§5).

## 1. Dataset provenance (Step 0)

- **Source:** Intel Berkeley Research Lab, 54 Mica2Dot motes, 2004-02-28 → 2004-04-05. Each row has `date time epoch moteid temperature humidity light voltage`.
- **Primary host:** `http://db.csail.mit.edu/labdata/data.txt.gz` **refused TCP on ports 80 and 443** from both the VM and the workstation on 2026-12-05 (it resolves to 128.52.128.91).
- **Mirror used:** GitHub `linsea423/Intel_Lab_Data`, `data.zip`, last commit `f46a8102e0ae` (2017-12-22).
  - Zip: 33,045,295 B; SHA-256 `95219595c1f3…8638e`; MD5 `8c525f7c95d4d5f58a8356cc150e810c`.
  - Member `data.txt`: 150,910,946 B; SHA-256 `21d156880db4…0913e`; dated 2004-05-26; 2,313,682 lines.
  - **Cross-check:** no publisher checksum exists. The row count and file date match the CSAIL page's "~2.3 million readings". The bytes are **not verified against the CSAIL original**.
- **Cleaning (frozen):**
  - Kept rows with 8 numeric fields and `moteid` in 1..54: **2,210,084** kept.
  - Dropped 93,879 short rows and 9,719 rows with bogus IDs (55/56/58).
  - **52 distinct mote IDs** (5 and 28 never report).
  - Faulty readings (stuck-high 122.153 °C, negative humidity) are **kept as real gateway input**.
- **Gateway clock:**
  - 100 ms ticks; naive timestamps are read as UTC.
  - One packet per tick (FIFO). This shifted 23.5% of packets, by at most 55 ticks (5.5 s), because the motes report in synchronized epoch bursts.
- **Split:** chronological, by packet count:

| split | packets | queries | wall time | sensors | silent ticks (incl. queries) | DN4 skip ceiling (retention-adjusted) | retention share of skip-on |
|---|---|---|---|---|---|---|---|
| train | 1,326,050 | 391,564 | 379.2 h (02-28 → 03-14) | 52 | 87.4% | 2.49× | 78.5% |
| val | 442,017 | 147,639 | 161.9 h (03-14 → 03-21) | 49 | 89.9% | 2.60× | 82.0% |
| test | 442,017 | 139,152 | 305.7 h (03-21 → 04-03) | 46 | **94.7%** | **2.85×** | **89.7%** |

The test period is slower: 0.40 packets/s, with dying motes and long outages (largest gap 17.7 h). Retention is charged over **all** wall time, outages included, because a gateway keeps its state.

## 2. Task (Step 1, frozen before any model run)

After packet *p*, if the next packet is ≥ 2 ticks away, a gateway query is issued with probability 0.5 (fixed RNG, seed 20041):
- **When:** at a uniformly drawn *silent* tick inside the gap.
- **What:** a uniformly drawn sensor whose last in-split update was **16–128 packets back**. Test lags: median 37, 5–95% = 17–107 packets.
- **Target:** that sensor's last **16-quantile reading bin**.

**Channel:** chosen by a frozen rule. Take the channel whose *best non-associative TRAIN baseline* is weakest:

| channel | global majority | last global packet | per-sensor train prior | recent global mean (64 pkts) | global level + sensor offset | **best** |
|---|---|---|---|---|---|---|
| temperature | 6.2% | 17.2% | 13.7% | 19.8% | 25.6% | 25.6% |
| **humidity** | 7.2% | 15.9% | 24.2% | 17.8% | 15.1% | **24.2%** |
| light | 11.5% | 20.7% | 16.7% | 16.5% | 43.2% | 43.2% |

On the humidity test split, the best non-associative baseline (recent global mean) is **18.3%**. The per-sensor memory oracle is 100% by construction. **The task genuinely needs per-`sensor_id` memory:** val headroom is 80.9 pp against a ≥ 25 pp gate.

## 3. Models (Step 2) — identical data, inputs, readout, budget

- **Inputs:** sensor id, reading bin, log2 bucket of the inter-packet gap.
- **Readout:** `[state | query-sensor emb 16 | bucket(idle ticks) emb 8] → 64 → 16`, INT8 fake-quant at deployment, calibrated on 16k train packets.
- **Training:** 32 contiguous train streams × 128-packet TBPTT chunks, AdamW 3e-3, clip 1.0, **650 steps** (2 passes; fixed from a timing-only smoke test), validation every 50 steps on 8 × 2,048-packet val windows, best step kept. Seeds 0 and 1.
- **Test:** the **whole test split as one continuous gateway stream** (442k packets, 139k queries), run on the deployed path.

| family | state | deployed path |
|---|---|---|
| DN4 | integer B16 128×128 (32 KiB); K = 8 ±1 top-k key per sensor; per-code value/decay/β LUT; query = the queried sensor's own key | integer skip-on (`dn_unbuf_b16` arithmetic), exact `n·Δλ` idle with Δλ = −16 per tick |
| GDN | FP32 128×128 gated delta rule | FP32 head; priced as routed integer GDN-40 |
| GRU-EDh | h ∈ {32, 64, 128, 256, 512}, stepped on packets only | W8A8 fake-quant (INT8 weights, embeddings, hidden state) |

**Pilot compute:** 26.0 min training + eval, plus 5.0 min oracles, inside the 40 min budget. A first launch was SIGTERM'd 1.6 min into DN4 seed 0, most likely by a sibling's `pkill -f` pattern. It was relaunched under a neutral symlink name and resumed from scratch for that run.

## 4. Capacity-wall curve (test, seed mean; 2 seeds)

| family | params | test acc (s0, s1) | **mean** | ±1 bin | lag 16–31 / 32–63 / 64–128 | best val acc | DN4 − family (95% day-block CI) |
|---|---|---|---|---|---|---|---|
| **DN4** (integer) | 131k | 98.36 / 98.45 | **98.41%** | 98.8% | 99.5 / 99.2 / 95.2 | 97.7 / 97.8 | — |
| DN4 float twin | | 98.35 / 98.45 | 98.40% | | | | prediction agreement with integer: 99.89 / 99.90% |
| **GDN** (FP32) | 131k | 99.40 / 99.38 | **99.39%** | 99.5% | 99.5 / 99.5 / 99.0 | 97.9 / 97.9 | −0.99 pp [−1.40, −0.64] |
| GRU-ED32 | 14k | 40.80 / 41.34 | 41.07% | 76.2% | 41.7 / 41.0 / 40.0 | 49.6 / 52.3 | **+57.3 pp** [53.6, 61.8] |
| GRU-ED64 | 29k | 42.48 / 43.01 | 42.74% | 76.2% | 44.0 / 42.6 / 40.9 | 53.4 / 52.9 | **+55.7 pp** [52.3, 59.6] |
| GRU-ED128 | 78k | 41.74 / 42.51 | 42.12% | 77.0% | 43.3 / 42.0 / 40.2 | 51.4 / 52.8 | +56.3 pp [52.5, 60.6] |
| GRU-ED256 | 250k | 41.87 / 39.77 | 40.82% | 74.4% | 41.8 / 40.6 / 39.5 | 51.3 / 54.4 | +57.6 pp [54.4, 61.4] |
| GRU-ED512 | 889k | 30.68 / 42.79 | 36.73% | 68.8% | 37.6 / 36.7 / 35.2 | 50.9 / 52.3 | +61.7 pp [59.7, 64.2] |
| best non-associative baseline | 0 | | 18.31% | | | | |

**Reading this honestly.**
- The GRU curve is **flat in h**: 32 → 512 all sit at 37–43%. A 256-unit INT8 state holds far more than the 52 × 4 bits the task needs.
- So under the matched budget this is a **learnability/optimization wall, not a demonstrated capacity wall**. GRU train loss was still falling (0.80–0.90 at step 650) when DN4/GDN had converged by step ~150.
- The GRUs mostly learn the shared humidity level: ±1-bin accuracy is 76%.
- They also lose ~10 pp from val to test. The test stream is 10× longer than any training stream, and the hidden state drifts.

## 5. Energy ledger (Step 3; M10b-route-v2 anchors, CG_RET, test split 305.7 h)

| row | avg power | J/correct | retention share | quality |
|---|---|---|---|---|
| **DN4 skip-on** | **6.138 µW** | **49.3 µJ** | **89.0%** | 98.4% |
| DN4 skip-off (dense ticks) | 17.54 µW | 141.0 µJ | 31.1% | 98.4% |
| GDN-40 event-driven | 20.70 µW | 164.7 µJ | 28.3% | 99.4% |
| GDN-40 always-on ticks | 289.7 µW | 2,305 µJ | 2.0% | 99.4% |
| GRU-ED32 base / +16-lane leak / +64-lane leak & 2× dyn | 0.120 / 1.414 / 5.412 µW | 2.3 / 27.2 / 104.2 µJ | | 41.1% |
| GRU-ED64 base / leak16 / leak64·dyn2 | 0.313 / 1.607 / 5.792 µW | 5.8 / 29.7 / 107.2 µJ | | 42.7% |
| GRU-ED128 base / leak16 / leak64·dyn2 | 0.946 / 2.240 / 7.048 µW | 17.8 / 42.1 / 132.3 µJ | | 42.1% |
| GRU-ED256 base / leak16 / leak64·dyn2 | 3.206 / 4.500 / 11.55 µW | 62.1 / 87.2 / 223.8 µJ | | 40.8% |
| GRU-ED512 base / leak16 / leak64·dyn2 | 11.70 / 12.99 / 28.50 µW | 251.9 / 279.8 / 613.6 µJ | | 36.7% |

DN4 J/correct advantage (competitor ÷ DN4; day-block 95% CI):
- vs **GDN-40 event: 3.34×** [2.72, 3.97] — PASS. vs GDN-40 always-on: 46.7×.
- Skip-on vs skip-off: 2.86× [2.77, 2.94].
- vs the GRUs, **none of which is quality-qualified**:

| GRU | base | +16-lane leak | +64-lane leak & 2× dynamic |
|---|---|---|---|
| ED32 | **0.047×** | 0.55× | 2.11× |
| ED64 (most accurate GRU) | **0.117×** [0.089, 0.143] | 0.60× | 2.17× |
| ED128 | 0.36× | 0.85× | 2.68× |
| ED256 | 1.26× | 1.77× | 4.54× |
| ED512 | 5.11× | 5.67× | 12.4× |

**Retention dominates.** DN4's 32 KiB resident head costs **5.465 µW** continuously, which is 89% of its 6.14 µW on this 0.40-packet/s stream. Packet steps (1,188.9 nJ × 442k) add 0.53 J and query reads 0.22 J, against 6.01 J of retention over 305.7 h.
- A W8A8 GRU-ED64 at base pricing costs **0.31 µW**, 20× less, and still gets 8.5× more correct answers per joule *despite being 56 pp less accurate*.
- DN4 only beats the small GRUs on J/correct under the most pessimistic GRU pricing (+64-lane leak and 2× dynamic).
- That is irrelevant to service quality: no GRU delivers a usable gateway (≤ 43% vs 98%). But it means that **if any GRU ≤ 128 could be trained to DN4 quality, DN4 would lose the energy gate by a wide margin**:
  - a hypothetical 98%-accurate ED128 at base pricing ≈ 0.97 µW → DN4 ≈ 0.16×;
  - ED256 ≈ 3.3 µW → DN4 ≈ 0.53×.

Query-rate sensitivity (×0.1 / ×1 / ×10 queries): DN4 vs GDN-40 = 2.90× / 3.34× / 6.64×. DN4 vs GRU-ED64 base = 0.11× / 0.12× / 0.17×.
- ALWAYS_ON disclosure: ungated DN4 idle is 37.08 mW (vs 6.14 µW gated), and GDN-40 is 72.7 mW. Idle-skip only matters with clock gating plus retention.
- Deadline: every family meets the 100 ms tick; the largest is GRU-ED512 at 2.13 ms with 16 lanes.

Pricing tags (as T1-A):
- DN4/GDN-40 head steps and the tile leakage: extracted + characterized.
- 30.68 pJ INT8 MAC: M5A placed VCD, transferred.
- 0.360 pJ/bit: a **modeled** row.
- Timer/wake/encoder: modeled cell counts.
- DN4/GDN query reads: priced as a full head step (conservative).

## 6. Bit-exact `n·Δλ` oracle

**Real test slice:** skip-on integer DN4 vs `dn_unbuf_b16` stepped on **every** tick (silent tick = `di = 17`, `bj = 5`, per-tick query LUT). First 24 h of the test split = 864,000 ticks, 45,978 packets, 13,969 query reads, 66 rescales:

| seed | reads compared | read mismatch | digests compared | digest mismatch | end mismatch |
|---|---|---|---|---|---|
| 0 | 13,969 | **0** | 59,947 | **0** | **0** |
| 1 | 13,969 | **0** | 59,947 | **0** | **0** |

**Directed checks:**
- 1,500 closed-form `idle_jump` vs repeated single-tick cases: 0 mismatches. 578 reach the death rule, including 40 with n ∈ [10⁵, 1.5·10⁶].
- A SYNTHETIC 300,400-tick stream (rescales, a 175,827-tick death gap, dense bursts): 0 / 387 read, 0 / 1,165 digest, 0 end mismatches.

**Caveat:** `di = 17` with Δλ = −16 per 100 ms tick is an **extended software tile**, not the frozen M10b RTL (T1-A used −128). The value was chosen before any run. After 1,750 idle ticks (175 s, roughly a 128-packet lag) an entry keeps 2^(−0.43) = 74% of its scale, against 9% at −128. The float twin matches the integer path to 99.9% of predictions; the twin clamps per-step log-decay at −12, the integer engine uses the exact death rule.

## 7. Post-hoc sensitivity (NOT pre-registered; can only weaken the DN4 case)

The matched-budget GRU plateau prompted these checks, so they are post-hoc. All are seed 0 with everything else identical.

**(a) 8× training budget** (5,200 steps = 16 passes over train):

| GRU | matched-budget test (W8A8) | **8× test W8A8** | 8× test float | 8× best val | 8× final train loss | 8× train time |
|---|---|---|---|---|---|---|
| ED64 | 42.48% | **46.70%** | 47.39% | 60.4% | 0.41 | 122 s |
| ED128 | 41.74% | **45.76%** | 46.29% | 58.3% | 0.40 | 201 s |
| ED256 | 41.87% | **38.81%** | 40.31% | 54.9% | 0.44 | 314 s |

Train loss keeps falling (0.41 ≈ 85% train accuracy) while val stalls near 55–60% and test near 39–47%. The extra budget buys memorisation of train-period correlations, not addressable recall. **No GRU comes within 50 pp of DN4.** J/correct vs DN4 for these 8× GRUs:

| GRU (8×) | base | +16-lane leak | +64-lane leak & 2× dynamic |
|---|---|---|---|
| ED64 | 0.107× | 0.55× | 1.99× |
| ED128 | 0.33× | 0.78× | 2.47× |
| ED256 | 1.32× | 1.86× | 4.77× |

**(b) W8A8 vs float** on the identical continuous test stream, main checkpoints: the unquantized float GRU is within 1.7 pp of W8A8, except ED256 s1 (42.5 vs 39.8%) and ED512 s0 (35.7 vs 30.7%). The best float GRU anywhere is 43.5%. Quantization does not explain the wall.

**(c) Explicit per-sensor lookup table** (added to the ledger as `EXPLICIT_TABLE`):
- 46 B register file for the 46 live test motes, with an 8-bit write per packet and an 8-bit read per query.
- Same retention-per-byte, bit-read, timer and wake constants as the other rows.
- Result: **0.0071 µW, 0.056 µJ/correct, 100% accurate**. DN4 is **0.00114×** that (day-block CI [0.00111, 0.00117]), i.e. ~877× worse.

Compute for the sensitivity: 10.6 min training, plus evals.

**Provenance note:** three tool versions stamp the artifacts, and each one's exact source is in `provenance/`:
- `87df1b2409ed`: Stage 0, all 14 pilot runs, the oracles.
- `db574ba9e166`: adds `tag`/`steps` parameters, the float eval for all families, `--sensitivity`, and the 3a-vacuous handling. It produced the 8× runs.
- `4dea70fe8268`: adds the explicit-table ledger row. It produced the ledger, summary, self-test and manifest.

The pilot code paths are semantically unchanged across versions.

## 8. What this means

- **As a capacity-wall demonstration:** partial. On real multi-device telemetry, event-driven GRUs at every width 32–512 fail per-sensor recall (≤ 47% even at 8× budget), while integer DN4 hits 98.4% and is bit-exact under exact `n·Δλ` idle skip. But the failure is flat in h. The honest claim is "BPTT-trained GRUs do not *learn* key-addressed recall over 52 interleaved devices in this budget". It is not "their state is too small".
- **As an energy application:** no. At gateway packet rates (≤ 1 packet/s), DN4's 32 KiB retention (5.465 µW) is ~89% of its energy:
  - any GRU ≤ 256 that *could* be trained to DN4 quality would beat it at base pricing, by ~1.9× (ED256) to ~20× (ED64);
  - the trivially exact alternative, a per-device last-value table, is ~877× cheaper.
- DN4's measured win over GDN-40 (3.34×) is real. GDN-40 is not the competitor a gateway designer would pick, though.
- **Where DN4 could still matter here:** tasks a table cannot answer, e.g. learned cross-sensor anomaly or spoof detection with interference between keys, or a lower-retention head (a smaller d_k, or retention gated off between bursts). Neither was tested. **Recommendation: close the T1-A2-IOT flagship path. Keep "exact idle-skip + associative recall on real async telemetry" as a validated mechanism result, not an application win.**

## Reproduce

```
# on the VM (cwd = scratch dir with tools/ + data/data.zip), OMP/MKL/OPENBLAS threads = 2
python tools/bench_t1a2_iot.py --self-test --stage0
python tools/bench_t1a2_iot.py --pipeline          # train/eval 7 families x 2 seeds, oracles
python tools/bench_t1a2_iot.py --sensitivity       # post-hoc (section 7)
python tools/bench_t1a2_iot.py --ledger --report
python tools/bench_t1a2_iot.py --manifest && python tools/bench_t1a2_iot.py --verify-manifest
```
No checkpoints or raw data are shipped. Checkpoint SHA-256s are in `runs/train_*.json`; the dataset hashes are in `stage0_pregate.json`.
