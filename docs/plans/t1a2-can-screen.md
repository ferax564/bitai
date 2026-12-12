# T1-A2-CAN — Real CAN-bus multi-ECU associative-memory screen (ORNL ROAD)

**Audit-updated verdict: MECHANISM & OPERATING-POINT DEMO — HOLD AS APPLICATION FLAGSHIP** *(Fable 5.2 + Astra 2026-12-05 audits; pre-registered letter verdict was `STRONG_PASS` due to vacuous GRU gate and missing explicit-table control).*

On real CAN traffic, integer **DN4** beats every tested event-driven W8A8 GRU (`h = 32..256`) by **27–28 pp** below 128 frames of lag (`82.7%` overall vs `54.4–56.0%`; `0` mismatches on the extended `di=17` software tile) and beats event-driven **GDN-40** by **`18.94×` J/correct** (`±~5%` including seed spread). However, **do not promote as an application flagship:**
- **Explicit lookup-table control (`P0`, added post-audit):** Because the key space is small and fixed (`106` known `arb_id`s), an **`848 B` (`106 × 8 B`) per-`arb_id` register file** achieves **`100%` accuracy at every lag** for **`0.177 µW`** core power (before addressing/timer/wake/encoder) — **`~29,600×` cheaper J/correct** than DN4's `4,337 µW` (**`~19,700×`** even when charging the full shared timer + wake + encoder overhead).
- **Vacuous GRU energy gate:** No GRU came within `2 pp` of DN4, so no qualified GRU exists to price against. Per raw correct answer DN4 loses to the inaccurate small GRUs (`0.27×` vs ED32, `0.62×` vs ED64); per memory-attributable answer above the `48.2%` prior, DN4 ties ED32 (`1.01×`) and beats ED64 (`2.20×`).
- **Per-step efficiency, not idle skipping:** Skip-on/off is `3.23×` (`CG_RET`) and `1.06×` (`ALWAYS_ON`); the `18.94×` edge over GDN-40 is DN4's cheaper associative step on a dense `2,391 frames/s` bus where retention is negligible (`~0.1%`).
- **128-frame memory horizon:** At lag `128–255` (`13%` of test queries), DN4 drops to `0.457` (below the `0.482` prior and `GRU-ED256`'s `0.484`).

Artifacts:
- `tools/bench_t1a2_can.py`
- `results/t1a2_can/` (42 files, 0.61 MB, `--verify-manifest` OK locally with live-tool + full per-JSON writer provenance verification)

Every JSON carries the `tool_sha256` of the revision that wrote it; all revisions are archived in `provenance/`.

## Verdict table (pre-registered + post-audit)

| Criterion | Target | Result | Status |
|---|---|---|---|
| Real public CAN dataset, ≥ 25 `arb_id`s, chronological split | yes | ROAD, MD5 pinned and matched; 106 `arb_id`s (84 with dynamic bytes); within-capture frame-index 60/20/20 | **PASS** |
| Capacity / recall wall: DN4 − GRU-ED32 / ED64 | ≥ 10 pp | **+28.4 / +28.0 pp** (`0.827` vs `0.544 / 0.547`; lag `< 128` frames; drops to `0.457` at lag `128–255`) | **PASS** (below 128-frame horizon) |
| Energy vs smallest quality-qualified GRU (≤ 2 pp of DN4) | ≥ 2.0× | **no GRU qualifies**, so the test is vacuous | PASS (vacuous) |
| Energy vs event-driven GDN-40 | ≥ 2.0× | **18.94×** (block 95% CI `18.82–19.07`; real uncertainty `~±5%` across DN4 seeds `0.865 / 0.789`) | **PASS** |
| `n·Δλ` oracle | 0 mismatches | **0 / 0 / 0** read/digest/end, both seeds (extended `di=17` software tile; not frozen M10b RTL) | **PASS (software tile)** |
| **Post-audit control:** explicit `106 × 8 B` register file | beat/match | `848 B`, `100%` exact at every lag, **`0.177 µW`** core (**`~29,600×`** cheaper J/correct; **`~19,700×`** with shared overhead) | **HOLD as flagship** |

## 1. Data (Stage 0, `stage0_pregate.json`)

- **Source:** ORNL ROAD CAN IDS dataset (Verma et al., arXiv:2012.14600), Zenodo `10.5281/zenodo.10462796`, `road.zip`.
  - 556,718,276 B; MD5 `cab184cf…f330` (pinned, matched); SHA-256 `0e4fe6ed…a5f6`.
  - Downloaded on the VM from the first mirror tried. Per-file SHA-256 of all 12 ambient logs is recorded.
- **Used:** the 12 real ambient raw candump logs only.
  - 24,149,519 frames, 2.98 h, 106 distinct arb_ids (all 106 present in every capture), 0 malformed lines.
  - No attack captures are used. The masquerade detection secondary was **not attempted** (budget).
- **Bus:** median 2,391 frames/s (p5 798, p95 2,396). Inter-frame gap: median 0.001 ms, p95 1.26 ms, max 19.8 s (logging outage in `exercise_all_bits`).
- **Timestamp caveat:** the ROAD logger stamps frames in ~1 ms batches (3 frames median, 5 at p99, µs apart). Frames are re-serialized causally at one frame per 100 µs tick, with a collision pushed to previous tick + 1.
  - 63.7% of frames are pushed.
  - Max drift is 4 ticks in 9/12 captures (14–15 in two).
  - Intra-batch timing is therefore reconstructed, not measured: adjacent serialized arrivals can sit 100 µs apart even though a physical 8-byte 500 kbit/s CAN frame lasts ~230 µs (so physical deadlines must be checked against `230 µs` wire frames, not the `100 µs` serializer grid; see §5).
- **Sparsity @ 100 µs:** 77.5% silent ticks pooled (drive 77.6%, idle 76.2%). An active bus is dense; idle-radio regimes are no sparser, because the vehicle ECUs keep broadcasting.
- **Split:** within-capture chronological split by frame index (`60/20/20`; one val/test logger timestamp tie at `38.183191 s`, zero cross-boundary query history). Vocabulary and dynamic pairs come from train only; blocks never straddle a boundary. Note that `106` counts distinct arbitration IDs (`arb_id`), not mapped physical ECUs.
- **Query interface caveat:** the harness supplies the arriving frame's ID at `tick − 1` (one-tick look-ahead in the query interface while reading only older payload state); a deployable streaming detector must define its decision clock relative to observable frame arrival.

## 2. Task (real frames + our query harness)

Blocks of 1,024 consecutive real frames. A query fires when:
- a frame of `arb_id q` arrives, and
- q's previous frame (same block) is ≥ 16 frames back, all from other IDs.

The query reads at tick − 1, after the previous frame and before the arriving one is written. It asks for the **high nibble of byte j of q's previous frame**. j is drawn by seeded hash from q's dynamic bytes: the 347 (id, byte) pairs whose train-split high-nibble majority is ≤ 0.90. There are 16 classes.

- Inputs per frame are identical for all families: arb_id, the 16 payload nibbles, and the gap bucket.
- Everything asked about is real data. The query schedule is ours.
- Test set: 64 blocks, 47,969 queries, 66 query IDs.
- Lag (intervening frames): median 42, p95 239. Recall age: median 19.8 ms, p95 100 ms.
- **No-memory prior** (per (id, byte) majority): **0.482**.

## 3. Capacity-wall pilot (2 seeds; 30.8 min wall including oracle; 2 threads, one process)

All families share identical blocks, readout MLP (feat + query emb → 64 → 16, INT8 at eval), lr 3e-3, and 20 epochs × 256 blocks. Checkpoints are selected by val accuracy.

| Family | Test acc s0 / s1 | Mean | DN4 − x (pp) | Above prior (pp) |
|---|---|---|---|---|
| **DN4** (integer, skip-on) | 0.865 / 0.789 | **0.827** | — | +34.5 |
| GDN (FP32) | 0.908 / 0.916 | 0.912 | −8.5 | +43.0 |
| GRU-ED32 (W8A8) | 0.542 / 0.545 | 0.544 | +28.4 | +6.1 |
| GRU-ED64 | 0.541 / 0.554 | 0.547 | +28.0 | +6.5 |
| GRU-ED128 | 0.552 / 0.559 | 0.555 | +27.2 | +7.3 |
| GRU-ED256 | 0.558 / 0.561 | 0.560 | +26.7 | +7.7 |
| *ED64, 5× epochs (s0)* | 0.573 | — | +25.4 | sensitivity |
| *ED256, 5× epochs (s0)* | 0.595 | — | +23.2 | sensitivity |

Accuracy by lag (seed 0):

| Lag (frames) | DN4 | GDN | GRU-ED256 |
|---|---|---|---|
| 16–31 | 0.944 | 0.982 | 0.547 |
| 32–63 | 0.945 | 0.974 | 0.583 |
| 64–127 | 0.713 | 0.868 | 0.634 |
| 128–255 | 0.457 | 0.503 | 0.484 |
| ≥ 256 | 0.506 | 0.510 | 0.454 |

Readings:
- **The wall is flat across GRU width.** Going from h=32 to 256 gains only +1.6 pp, and 5× epochs adds only +2.5–3.5 pp. So this is at least as much a "GRUs don't learn keyed recall here" failure as a pure state-size wall. Either way, no event GRU up to 256 gets close.
- **DN4 integer vs float twin:** 0.866 / 0.790 float vs 0.865 / 0.789 integer. Prediction agreement is 98.7% / 97.8%.
- **DN4 trails FP32 GDN by 8.5 pp, and its seeds spread 7.6 pp.** It was still improving at epoch 19, so it is undertrained under this budget.
- **DN4 has a memory horizon.** Beyond ~128 frames (≳ 50 ms) its accuracy drops to the prior. The frozen idle decay (−128/65536 log2 per 100 µs tick) and 14-bit mantissa limit it. GDN falls off there too.

## 4. Oracle (`oracle_check.json`)

Integer skip-on (T1-A `ev_step` / `idle_jump`, read-only import, plus a per-arb_id query read) was compared against `dn_unbuf_b16` stepped on **every** 100 µs tick.

- Per seed: 16 real test blocks, plus 1 directed block. The directed block is real frames with 40,000-tick gaps inserted every 97 frames.
- Per seed: 512,668 ticks; 12,821 reads, 21,752 state digests, and end states compared.
- **0 mismatches on both seeds.**
- Death path exercised (11 idle deaths); rescale path exercised (74 rescales).
- Scope: `di=17` is the extended B16 software tile, **not frozen M10b RTL**.

## 5. Energy ledger (`energy_ledger.json`, modeled, trace-driven over the 64 test blocks)

- **Anchors** (M10b-route-v2 via T1-A constants):
  - DN4 step 1,188.1 nJ; GDN-40 step 28,029.9 nJ.
  - DN4 retention 5.465 µW.
  - INT8 MAC 30.68 pJ; bit read 0.360 pJ (modeled).
- **Read pricing:** each query read is priced as one full head step (conservative).
- **Leakage-aware GRU rows** add 1.294 µW (16-lane), or 5.176 µW (64-lane) together with 2× dynamic energy.

| Comparator / DN4 skip-on (CG_RET) | Raw J/correct × | Per memory-attributable correct × |
|---|---|---|
| **EXPLICIT_TABLE (106 × 8 B = 848 B, 100% exact; core / +shared overhead)** | **0.000034× (`29,568×` cheaper) / 0.000051× (`19,722×` cheaper)** | **0.000023× / 0.000034×** |
| DN4 skip-off | 3.23 | 3.23 |
| GDN-40 event-driven | **18.94** *(~±5% incl. seed spread)* | 16.76 |
| GDN-40 always-on | 66.7 | 59.0 |
| GRU-ED32 (base / leak16 / leak64 + 2× dyn) | **0.27** / 0.27 / 0.46 | **1.01** / 1.01 / 1.72 |
| GRU-ED64 | 0.62 / 0.62 / 1.14 | 2.20 / 2.20 / 4.00 |
| GRU-ED128 | 1.71 / 1.71 / 3.24 | 5.42 / 5.42 / 10.3 |
| GRU-ED256 | 5.42 / 5.42 / 10.5 | 16.3 / 16.3 / 31.8 |

- **Explicit table control (`EXPLICIT_TABLE`, added post-audit):** An `848 B` (`106 × 8 B`) payload register file achieves `100%` accuracy at every lag by construction. Using identical repository retention (`0.131 µW`) and bit-access (`0.047 µW`) constants, it averages **`0.177 µW`** core (before addressing/timer/wake/encoder) or **`0.266 µW`** including DN4's full shared timer + wake + encoder overhead, versus DN4's **`4,337 µW`**.
- **ALWAYS_ON disclosure:**
  - DN4 skip-on/off is 1.06×.
  - DN4 skip-on is 2.52× vs GDN-40 event and 7.5× vs GDN-40 always (both ALWAYS_ON).
  - Ungated idle power dominates.
- **Physical wire-frame deadline (`230 µs` 500 kbit/s wire frame; `418.2 µs` mean inter-arrival at `2,391 fps`):**
  - The original `100 µs` serializer-grid check flagged `GRU-ED256` (`150.7 µs`) as missing only because `63.7%` of logger-batched frames were pushed onto adjacent `100 µs` ticks.
  - Against a **physical `230 µs` wire frame**, **DN4 (`49.7 µs`) and all `GRU-ED32..256` (`5.4 / 14.6 / 44.6 / 150.7 µs`) fit** (analytic core service times; excludes readout, frontend, and queuing latency).
  - **GDN-40 still misses BOTH** the `230 µs` wire-frame burst (`500.7 µs` write + read) **and** the `418.2 µs` mean inter-arrival (`433.6 µs` average at `0.73` queries/frame).
- **Where the DN4 win comes from:** the bus is ~77% silent at 100 µs, but frames arrive every ~0.42 ms. Retention and timer cost are negligible next to per-step dynamic energy (~0.1% retention). The `18.94×` win over GDN-40 is per-step associative efficiency (`23.6×` per step), not idle skipping.

## 6. What this does and does not show

- **Shows (mechanism & operating-point evidence):** on a high-rate (`2,391 fps`) real bus above the `4.60 events/s` retention knee, a 32 KiB integer delta-rule head outperforms BPTT-trained event GRUs (`h=32..256`) on keyed recall below 128 frames of lag, is bit-exact under `n·Δλ` on the extended `di=17` software tile, and runs at **`18.94×`** lower J/correct than event-driven GDN-40 while meeting the physical `230 µs` wire-frame budget that GDN-40 misses.
- **Does not show (why HOLD as application flagship):**
  - (a) An application win against an exact fixed-ID register file (`848 B`, `100%` accurate, `~19,700–29,600×` cheaper). When keys are enumerable at design time (`106` fixed `arb_id`s), a table beats any learned associative memory.
  - (b) An energy win over a *quality-matched* GRU, because none exists.
  - (c) Idle-skip value on CAN: the active bus is too dense for it.
  - (d) Masquerade or anomaly detection on ROAD attack captures (not run; even cross-ECU masquerade can use a register file + small MLP/rule).
  - (e) Converged DN4 quality or recall beyond ~128 frames (`0.457` at lag `128–255`, below the `0.482` prior).

## 7. Recommendation (Aligned with Fable 5.2 + Astra 2026-12-05 Audits)

**Keep CAN ambient as a mechanism & operating-point datapoint (`HOLD` as application flagship); do NOT promote ROAD masquerade into `T1-C`.** Together with ECG (`T1-A`), Wearable, and IoT, CAN pins the two-axis operating regime of DN4 (event rate above the `4.60 events/s` retention knee **and** a non-tabular / open-vocabulary key space, as in MQAR). Keep `T1-C` focused on full-capacity banked 32 KiB SRAM, `ASAP7` 7 nm, synthesized `di=17` wake path, matched-quality MQAR, and the empirical operating-point plot.

## Reproduce (on the VM, cwd = repo root, 2 threads)

```
python tools/bench_t1a2_can.py --stage0           # data dir ~/app_can/data (road.zip unzipped to x/)
python tools/bench_t1a2_can.py --pipeline         # train/eval 6 families x 2 seeds, oracle (CAN_ORACLE_BLK=16), summary
CAN_TAG=_long5x CAN_EPOCHS=100 python tools/bench_t1a2_can.py --train GRU_ED64 0 --eval GRU_ED64 0   # sensitivity
python tools/bench_t1a2_can.py --post-audit --manifest
python tools/bench_t1a2_can.py --verify-manifest  # stdlib only; checks live tool + full per-JSON provenance
```
