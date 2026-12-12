# T1-A2-WEARABLE — Always-on wearable episodic slot-memory screen

**Date:** 2026-12-05 · **Tool:** `tools/bench_t1a2_wearable.py` · **Results:** `results/t1a2_wearable/` · **VM:** shared `bx_5d23e8sm` (2 threads, one process at a time)

## Verdict: **CLEAN KILL**

The pre-registered kill fires: **DN4 fails accuracy at both K.** Test accuracy is 79.0% at K = 32 and 66.5% at K = 64. On live bindings alone it is 73.2% and 50.5%. The gate is ≥ 85%.

Two more findings carry as much weight as the kill:

1. **The capacity wall is real, but DN4 is on the wrong side of GDN.** FP32 GDN with the same 128×128 state, inputs and readout scores 97.3% / 94.5%. DN4's integer format (top-8 ±1 keys out of 128) costs 18–28 pp. The GRUs (ED32 to ED512) never learn to bind at all.
2. **The energy gate fails against event-driven GDN-40** (0.90–1.93× J/correct, gate ≥ 2×). DN4 only wins big against always-active GDN-40 (35–43×). The ~5.5 µW retention floor sets the cost in the all-day regime for both heads.

| # | Pre-registered criterion | Result | Status |
|---|---|---|---|
| 1 | Real conversational timing anchor, SHA-256, honest real/synthetic boundary | AMI manual annotations 1.6.2, 22,887,865 B, `b56e5bab…c9f9d`. Boundary in `stage0_pregate.json` | **PASS** |
| 2a | DN4 ≥ 85–90% recall | 79.0% / 66.5% overall; 73.2% / 50.5% live (K = 32 / 64) | **FAIL → KILL** |
| 2b | Integer DN4 within 1 pp of its float twin | max \|Δ\| 0.09 pp (K32), 0.23 pp (K64) | PASS |
| 2c | GRU-ED32/64 trail DN4 by ≥ 15 pp (overall AND live) | +48.7 pp (K32), +25.0 pp (K64) | PASS, with a caveat (§4) |
| 3 | DN4 skip-on ≥ 2× J/correct vs smallest qualified GRU AND GDN-40 (both modes) | No GRU qualifies. vs GDN-40 always: 35–43×. vs GDN-40 event: **1.93× / 1.68× (meeting), 1.05× / 0.90× (all-day)** | **FAIL** |
| 4 | 0 mismatches in the n·Δλ oracle | 0 / 10,301 reads, 0 / 36,781 digests, 0 end states. 2.27 M ticks, gaps up to 5.6 h, 8 state deaths, 361 rescales | **PASS** |

## 1. Provenance boundary

| Part | Source | Label |
|---|---|---|
| Utterance on/off times, durations, inter-utterance gaps, silence at 100 ms ticks | AMI Meeting Corpus `segments/*.segments.xml` (`transcriber_start/end`), 171 meetings, 98.1 h, 93,635 segments | **REAL (measured)** |
| Memory-head event times: one event per utterance, at its END tick (collisions bumped +1 tick) | Derived from the real segments | **REAL timing** |
| Event type and content: WRITE(key, val) with overwrites, NOISE distractor, QUERY(key) 10–200 events after the key's last write, TTL = 3000 ticks (5 min wall clock) → EXPIRED | Seeded generator | **STRUCTURED (synthetic)** |
| (key, val) pair split: 4/6 train, 1/6 val, 1/6 test. Every test binding is a pair never seen in training | Seeded permutation | STRUCTURED |
| All-day duty cycle: test meetings packed into a 16 h day (≥ 2 h of meetings, rest silent) | Composition | **MODELED** |
| Long silent gaps (5 min – 3 h) injected into 50% of training windows | Composition | MODELED |
| Frontend VAD / ASR / slot extractor | **Not modeled, not priced.** Identical for every family; it dominates absolute power | EXCLUDED |

Splits are by meeting series (hash), so no series or speaker crosses splits: 125 train, 18 val, 28 test meetings.

## 2. Stage 0: real timing (AMI)

| Quantity (100 ms ticks) | p10 | p50 | p90 |
|---|---|---|---|
| Room-VAD silent fraction (union of all speakers) | 7.3% | **12.8%** | 24.7% |
| Own-voice silent fraction (one speaker) | 56.5% | **74.8%** | 88.1% |
| Memory-head silent fraction (one event per utterance) | 96.4% | **97.4%** | 98.1% |
| Utterance duration | 0.46 s | 1.64 s | 10.1 s |
| Inter-event gap | 0.4 s | 2.3 s | 8.4 s (p99.9 44.5 s) |
| Events / min | 11.1 | 15.6 | 21.9 |

The brief guessed meetings were 60–80% silent. That holds for own-voice VAD (median 74.8%), not for a room microphone. An AMI room is ~87% speech-active.

Modeled all-day days, with the memory-head silent fraction and the retention-adjusted skip ceiling:

| Meeting hours per 16 h day | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Room-VAD silent fraction | 97.3% | 94.6% | 89.1% | 78.3% | 56.5% |
| Memory-head silent fraction | 99.92% | 99.83% | 99.67% | 99.34% | 98.67% |
| Skip ceiling vs dense (memory head) | 3.17× | 3.16× | 3.15× | 3.13× | 3.08× |

The skip ceiling is capped near 3× by retention: 5.465 µW against 1188 nJ per 100 ms tick, i.e. 11.9 µW dense. Silence above 97% does not raise it.

## 3. Benchmark and pilot protocol

- **Families:** DN4 (integer B16 128×128, T1-A `ev_step` / `idle_jump` = `dn_unbuf_b16` arithmetic, exact idle skip), GDN (FP32 128×128, priced as GDN-40), GRU-ED{32, 64, 128, 256, 512} (W8A8, stepped on every utterance event).
- **Inputs:** identical key, value, distractor and type tokens plus the gap. State heads see the gap through exact decay; GRUs see a log2 gap bucket.
- **Readout:** identical INT8 MLP, in → 64 → 65 (64 values + EXPIRED).
- **Training:** same data for every run: 203 train windows of 320 events, 20 epochs, AdamW lr 3e-3, batch 8, epoch chosen by val accuracy. No lr search. Seeds 0 and 1.
- **Cost:** training took 30.6 min in total, inside the 40 min budget.
- **Test sets:** 28 real meetings (4,572 / 4,306 queries, 30% / 42% expired) and 7 modeled all-day streams (4.03 M ticks).

### Capacity curve (test accuracy, mean of 2 seeds; live = non-expired queries only)

| Family | K=32 overall | K=32 live | K=64 overall | K=64 live | All-day K=32 / K=64 |
|---|---|---|---|---|---|
| **DN4 (integer)** | **79.0%** | 73.2% | **66.5%** | 50.5% | 80.9% / 68.1% |
| GDN (FP32) | 97.3% | 96.9% | 94.5% | 92.9% | 97.3% / 95.6% |
| GRU-ED32 | 30.3% | 0.0% | 41.5% | 0.0% | 35.3% / 45.1% |
| GRU-ED64 | 30.3% | 0.0% | 41.5% | 0.0% | 35.3% / 45.1% |
| GRU-ED128 | 30.3% | 0.03% | 41.6% | 0.0% | 35.3% / 45.2% |
| GRU-ED256 | 30.3% | 0.03% | 41.6% | 0.0% | 35.3% / 45.2% |
| GRU-ED512 | 30.3% | 0.0% | 41.6% | 0.0% | 35.3% / 45.2% |
| *Always answer EXPIRED* | *30.3%* | *0%* | *41.6%* | *0%* | |

- **Seed spread:** DN4 79.1 / 78.9 (K32) and 66.9 / 66.2 (K64). GDN 97.3 / 97.2 and 94.0 / 95.1.
- **Integer vs float twin (INT8 readout on both):** DN4 +0.09 / +0.09 pp (K32) and +0.02 / −0.23 pp (K64).

### Control: same test-meeting timing, but TRAIN (key, val) pairs (seed 0)

| | DN4 K32 / K64 | GDN K32 / K64 | All GRUs K32 / K64 |
|---|---|---|---|
| Accuracy | 78.3% / 66.4% | 97.5% / 94.2% | 30.5% / 40.2–40.3% (live ≈ 0%) |

The control separates two explanations:

- **DN4:** its ceiling does not come from pair generalization. It is the same on seen pairs, so it is its binding capacity.
- **GRUs:** they fail on pairs they were trained on too. They collapse to the "always EXPIRED" answer; ED256 even fits its train windows (loss 0.85) without generalizing. This is a learning failure under this budget, not a measured capacity limit.

## 4. Honest reading of the capacity wall

- **Criterion 2c passes by the letter, but the GRU side is weak.** No GRU width learned binding in 20 epochs on 203 windows. "GRU-ED needs > 512 units" is **not** shown: a longer schedule, curriculum or more data might train ED128–512. The wall that *is* shown is DN4 vs FP32 GDN on identical inputs: −18 pp at K32, −28 pp at K64.
- **Where DN4 loses:** 8-sparse ±1 keys in 128 dims put about 4 keys (K32) or 6 keys (K64) on every row, counting the 32 distractor keys. Delta-rule overwrites then perturb neighbouring slots. The loss grows with K: live recall is 73% at K32 and 50% at K64.
- **Expiry is easy for DN4:** it answers EXPIRED correctly 92% / 89% of the time from exact n·Δλ magnitude. The failure is live recall.
- **Retention horizon is short:** the frozen idle decay (log2a = −128 per tick, half-life 51 s) drops the shared exponent one binary order every 51 s. The dead rule zeroes the state once the exponent has fallen about 17 orders (on the order of 15 min of silence, depending on headroom); the all-day streams hit 4 such idle deaths per K. That is enough for a 5 min TTL. Hour-scale wearable memory ("where did I park") would need a smaller per-tick decay, which is a new ROM entry.

## 5. Step 3: oracle and energy ledger

**Oracle (`oracle_check.json`).** The skip-on integer engine is compared with `dn_unbuf_b16` stepped on every 100 ms tick (silent and query ticks use the idle entry, di 17 / bj 5, with the per-tick query key).

- **Coverage:** all 28 test meetings plus one modeled 16 h day, for each K. 1,134,847 ticks per K; longest silent gap 200,016 ticks (5.6 h).
- **Result:** 0 read, 0 digest and 0 end-state mismatches. 4 idle deaths and ~180 exponent rescales per K were exercised.
- **Directed checks (T1-A engine):** 4,000 closed-form idle cases, a synthetic death/rescale stream, and `ev_step` vs `mix_b16`. All 0 mismatches.
- **Caveat:** di = 17 is the T1-A **extended software tile** (a patched LOG2A copy), not the frozen M10b RTL ROM (0..16). There is no RTL replay of the idle entry.

**Energy (`energy_ledger.json`).**

- **Anchors (M10b-route-v2):** DN4 step 1,188.1 nJ; GDN-40 step 28,029.9 nJ; DN4 retention 5.465 µW; INT8 MAC 30.68 pJ; bit read 0.360 pJ.
- **GRU repricing:** +1.294 µW (16-lane tile leakage), and +5.176 µW (64-lane) with 2× dynamic.
- **ALWAYS_ON rows:** priced from ungated `*_idle.rpt` power.
- **Queries:** a DN4/GDN query is priced as a full head step (conservative).

**Main rows, K32, real-meeting duty:**

| Row | Avg power | J / correct | J / correct live |
|---|---|---|---|
| DN4 skip-on (CG_RET) | 5.84 µW | 90.3 µJ | 139.8 µJ |
| DN4 skip-off (dense, naive full step per silent tick) | 17.48 µW | 270.3 µJ | — |
| DN4 skip-on, ALWAYS_ON | 37.1 mW | 573 mJ | — |
| GDN-40 always-active | 288.5 µW | 3,625 µJ | 5,224 µJ |
| GDN-40 event-driven | 13.90 µW | 174.7 µJ | 251.8 µJ |
| GRU-ED32 base / +leak16 / +leak64·2×dyn | 0.094 / 1.39 / 5.36 µW | 3.8 / 56.0 / 216 µJ | ∞ (0 live recalls) |
| GRU-ED512 base | 8.41 µW | 339 µJ | ∞ |

**DN4 skip-on advantage (× J/correct, stream-block bootstrap 95% CI):**

| Comparison | K32 meeting | K64 meeting | K32 all-day | K64 all-day | Gate |
|---|---|---|---|---|---|
| vs GDN-40 always-active | 40.1× [39.6, 40.8] | 34.8× | 43.2× | 37.0× | ≥ 2× ✓ |
| vs GDN-40 event-driven | **1.93×** [1.83, 2.04] | **1.68×** | **1.05×** | **0.90×** | ≥ 2× ✗ |
| vs GDN-40 event, live recalls only | 1.80× | 1.29× | 0.97× | 0.69× | — |
| vs qualified GRU | none qualifies (no GRU within 2 pp of DN4) | | | | vacuous |
| DN4 skip-on vs skip-off | 2.99× | 2.99× | 3.15× | 3.15× | (= Stage-0 ceiling) |

- **The GRUs' tiny J/correct is an artefact of the metric.** Every one of their "correct" answers is EXPIRED, which the trivial predictor also gets. Their J per correct live recall is infinite.
- **Why GDN-40 event-driven nearly ties in the all-day regime:** event-driven GDN-40 also skips silence. Over a 16 h day both heads cost about their retention floor (DN4 5.5 µW, GDN-40 5.9 µW). GDN-40's 23× larger step cost only shows in dense meetings.
- **Retention sensitivity (`|W_RET`):** if LUTs and weights are held in the same latch retention, DN4 vs GDN-40 event goes to 1.57× / 1.36× (meeting) and 1.16× / 0.99× (all-day). It still fails.

## 6. What this means for Track 1

- **The application story fails on its own terms.** On real conversational timing, the integer DN4 head is accurate enough on expiry and stable over hours of silence (oracle-exact), but too lossy on live K = 32–64 binding.
- **When quality matters, the head to beat is GDN.** It gives ~95–97% at under 2× DN4's J/correct in meetings, and parity over a day.
- **If anyone revisits this,** the cheapest next probe is DN4 with wider keys (top-16/32 or INT8 dense keys) at the same 32 KiB. That would show whether the 18–28 pp gap closes without giving up the ~20× step-energy edge over GDN-40.
- **What does not change the verdict:**
  - an hour-scale retention ROM entry;
  - a properly trained GRU baseline.
- **Not done:**
  - lr search;
  - schedules beyond 20 epochs;
  - more than 2 seeds;
  - RTL replay of di = 17;
  - pricing of the frontend VAD/ASR.

## 7. Reproduce

```
python tools/bench_t1a2_wearable.py --self-test
python tools/bench_t1a2_wearable.py --stage0                           # needs ~/app_wearable/data/ami_manual.zip (+ unzip to ami/)
python tools/bench_t1a2_wearable.py --train FAM K SEED; --eval FAM K SEED   # FAM in DN4 GDN GRU_ED{32..512}, K in 32 64, SEED in 0 1
python tools/bench_t1a2_wearable.py --eval-ctrl FAM K 0; --oracle; --ledger; --summary
python tools/bench_t1a2_wearable.py --manifest; --verify-manifest
```

The tool imports `tools/bench_t1a_continuous_idle_skip.py` and `tools/bench_m10b_preroute_qual.py` read-only; their hashes are in `provenance/tool_provenance.json`. Run it from the repo root with `OMP_NUM_THREADS=2`. Checkpoints and benchmark caches stay VM-local (`~/app_wearable/ckpt`) and are not shipped.

**Provenance caveat (flagged in 2026-12-05 Fable + Astra audits):** Only the final tool revision is archived in `provenance/` (as an unhashed filename), and 74 of 77 JSONs in `results/t1a2_wearable/` lack a top-level `tool_sha256` writer stamp. Because the main training/eval/oracle queue ran an earlier revision without the `--eval-ctrl` and live-J/correct additions and that earlier source revision was not preserved, equivalence of the train/eval/oracle paths across revisions cannot be independently verified from this bundle alone. Consequence is low because the screen is a confirmed **`ACCEPT KILL`** (re-running is not warranted).
