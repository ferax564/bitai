# T1-A2 forensic audit: CAN / Wearable / IoT

Read-only. No files changed, no compute run.

**Not verified:**
- Hashes not recomputed and `git status`/`git diff` not run (no shell in session).
- IoT and Wearable tool source and raw JSON not read line by line; their numbers were checked for internal arithmetic consistency against the plans only.
- ECG (T1-A) not re-opened.

## 1. Verdicts

| Screen | Author verdict | Audit verdict | Reason |
|---|---|---|---|
| CAN (ROAD ambient) | CONDITIONAL PROMOTE | **HOLD: mechanism demo, do not promote** | Task is solvable by a per-`arb_id` register file; no table control was run. |
| Wearable (AMI timing) | CLEAN KILL | **ACCEPT KILL** | Two independent gates fail (accuracy and energy vs event GDN-40). |
| IoT (Intel Lab) | DO NOT PROMOTE | **ACCEPT (no promote)** | Arithmetic checks out; the table control is decisive. |
| **Track 1 overall** | | **6.0 / 10** | Screening honesty is high (~8.5). Application evidence is low (~3): zero of three screens yields an application win. |

## 2. Executive summary

- **Both negative decisions hold.** The numbers I recomputed match:
  - IoT energy: 6.01 J retention + 0.53 J steps + 0.22 J reads gives 6.14 µW and 49.3 µJ/correct; the table at 0.056 µJ gives 877×.
  - Wearable skip ceiling: (11.88 + 5.465) / 5.465 = 3.17×.
- **CAN falls into the same lookup-table trap as IoT, and worse.** "High nibble of byte j of q's previous frame" is a register-file read.
  - My estimate with the ledger's own constants: a 106 × 8 B table costs about 0.2 µW against DN4's 4.34 mW.
  - That is roughly 2×10⁴ cheaper, at 100% accuracy at every lag.
  - DN4 drops to or below the 0.482 prior beyond 128 frames (0.457).
- **The CAN deadline claim against GRU-ED256 is an artefact.** The 100 µs tick is the tool's re-serialization grid; the plan itself says a physical frame lasts about 230 µs. ED256 at 150.7 µs meets that. The GDN-40 miss is real.
- **The CAN ledger and oracle reproduce.** 18.94×, 66.7×, 0.27×, 1.01× all recompute from the ledger rows. The oracle shows 0 mismatches, but on a software tile (`di=17`), not frozen RTL.
- **Hygiene is mostly clean.** No home-path leaks and no weights or raw data under `results/t1a2_*`. The one real gap is Wearable provenance.

## 3. Ranked findings

**P0**

1. **CAN: no explicit-table control, so the promote recommendation is unsupported.**
   - The task definition is exactly per-ID last-value recall: [docs/plans/t1a2-can-screen.md:48-52](docs/plans/t1a2-can-screen.md#L48).
   - The promote recommendation lists a "small keyed table" only as future work: [docs/plans/t1a2-can-screen.md:140-142](docs/plans/t1a2-can-screen.md#L140).
   - IoT ran this control and it killed the screen: [docs/plans/t1a2-iot-screen.md:194-197](docs/plans/t1a2-iot-screen.md#L194).
   - The CAN cost model has no table family at all: [tools/bench_t1a2_can.py:923-946](tools/bench_t1a2_can.py#L923).
   - `"verdict": "STRONG_PASS"` in [results/t1a2_can/summary.json:4](results/t1a2_can/summary.json#L4) should not be quoted anywhere without this control.

**P1**

2. **CAN: deadline claim overstated.**
   - The miss is tested against `TICK_US`: [tools/bench_t1a2_can.py:1025-1027](tools/bench_t1a2_can.py#L1025).
   - `min_frame_spacing_ticks_test` is 1 only because 63.7% of frames were pushed onto adjacent ticks: [results/t1a2_can/energy_ledger.json:3375-3411](results/t1a2_can/energy_ledger.json#L3375).
   - GRU step time assumes 64 lanes ([tools/bench_t1a2_can.py:945](tools/bench_t1a2_can.py#L945)), while the base GRU energy row carries no 64-lane leakage. Timing and energy use different hardware.
   - GDN-40 still fails on average: 250 µs × (1 + 0.73 reads per frame) ≈ 433 µs against a 418 µs mean inter-arrival.
3. **CAN: the wall exists only below 128 frames of lag.**
   - At lag 128–255 DN4 scores 0.457, under the prior and under GRU-ED256 (0.484): [results/t1a2_can/energy_ledger.json:26-33](results/t1a2_can/energy_ledger.json#L26).
   - That is 13% of test queries.
   - The plan discloses the horizon ([docs/plans/t1a2-can-screen.md:89](docs/plans/t1a2-can-screen.md#L89)) but the headline does not.
4. **CAN: the query schedule sets the energy ratios against GRUs.**
   - Reads are 48.5% of DN4 energy: [results/t1a2_can/energy_ledger.json:230-237](results/t1a2_can/energy_ledger.json#L230).
   - 73% of frames are queried, and that rate is the harness's choice.
   - The query fires at tick − 1, which needs the incoming ID in advance. This is the same for all families but is not deployable semantics.
   - GRUs pay no read step ([tools/bench_t1a2_can.py:945](tools/bench_t1a2_can.py#L945)), so 0.27× and 1.01× move with query rate. The 18.94× vs GDN-40 is robust to it.
5. **CAN: the 18.94× confidence interval ignores seed variance.**
   - DN4 seeds are 0.865 and 0.789: [results/t1a2_can/energy_ledger.json:5-8](results/t1a2_can/energy_ledger.json#L5).
   - The bootstrap resamples blocks on the seed-mean count: [tools/bench_t1a2_can.py:1010](tools/bench_t1a2_can.py#L1010).
   - The quoted 18.82–19.07 is too tight; the real band is about ±5%.
6. **Wearable: provenance gap.**
   - Only one unhashed-name tool copy is kept: [results/t1a2_wearable/provenance/tool_provenance.json:2](results/t1a2_wearable/provenance/tool_provenance.json#L2).
   - The plan admits the main queue ran an earlier revision: [docs/plans/t1a2-wearable-screen.md:172](docs/plans/t1a2-wearable-screen.md#L172). That revision is not preserved.
   - Of the top-level Wearable JSONs, only `manifest.json` and `summary.json` carry a `tool_sha256`. `runs/` was not checked.
   - "Does not touch train/eval/oracle paths" is therefore unverifiable. Consequence is low because the screen is a kill.

**P2**

7. **IoT: plan says three tool versions; `provenance/` holds six files.**
   - Claim: [docs/plans/t1a2-iot-screen.md:201-204](docs/plans/t1a2-iot-screen.md#L201).
   - The extra files are `66eef1c8d409`, `217fe8e7209d` and an unhashed `bench_t1a2_iot.py`: [results/t1a2_iot/manifest.json:48-68](results/t1a2_iot/manifest.json#L48).
   - Manifest keys are repo-rooted here but directory-relative in CAN.
8. **IoT: dataset bytes come from an unofficial GitHub mirror.** They are unverifiable against the CSAIL original, which is disclosed: [docs/plans/t1a2-iot-screen.md:37-41](docs/plans/t1a2-iot-screen.md#L37). Fine for a negative result; it would need fixing for a positive one.
9. **CAN: verifier loophole.**
   - The check covers hashes, unlisted files, banned types, leaks and size: [tools/bench_t1a2_can.py:1155-1184](tools/bench_t1a2_can.py#L1155).
   - It does not check that every `tool_sha256` stamp has a matching provenance copy, or that the live tool equals `c4a81e0afd5f`.
   - The stamps span three revisions: Stage 0 `ac4037c505b9`, pilots and oracle `714be512a532`, ledger and summary `c4a81e0afd5f`.
   - `5eec3b82712a` and `bbf3f00eaa2a` are not referenced by any top-level JSON.
10. **CAN: intra-batch frame order and timing are reconstructed, not measured.** Disclosed at [docs/plans/t1a2-can-screen.md:39-42](docs/plans/t1a2-can-screen.md#L39). The lag ≥ 16 filter makes the task insensitive to it.
11. **CAN: test set is a small sample.** 64 blocks is 35.3 s of bus, about 1.4% of the test split ([tools/bench_t1a2_can.py:64](tools/bench_t1a2_can.py#L64)). Per-capture balance is uncontrolled.
12. **Wearable: the "top-8 key crowding" cause is a hypothesis.** No top-16/32 ablation was run ([docs/plans/t1a2-wearable-screen.md:99](docs/plans/t1a2-wearable-screen.md#L99)). The kill does not depend on it.
13. **All three: `di=17` oracle is a software tile, with no RTL replay.** Disclosed in each plan.
14. **Frozen milestones: no write path found, but not proven untouched.** The T1-A2 tools reference `rtl_xrac` only in comments and write only under their own output directory. This still needs a `git diff --stat` on `results/m10b_route_v2/`, `results/t1a_continuous_idle_skip/` and `rtl_xrac/dn_v2/`.

## 4. Lookup-table and retention-floor cross-check

The crossover rate follows from the anchors: 5.465 µW ÷ 1,188 nJ ≈ **4.6 events/s**. Below it retention dominates. Compute reaches about 95% of energy near 90 events/s.

| Workload | Event rate | Retention share of DN4 energy | Explicit-table baseline | Result |
|---|---|---|---|---|
| ECG (T1-A) | not re-audited | not re-audited | 1 channel, no keys; competitor is a small RNN | Take from the T1-A plan |
| Wearable | ~0.26 /s | ~94% (5.465 of 5.84 µW) | K ≤ 64 slots with TTL is a table plus timestamps; not run | Kill. Ties event GDN-40 at the floor |
| IoT | 0.40 /s | 89% | 46 B, 100%, 0.0071 µW, 877× cheaper (measured in ledger) | No promote |
| CAN ambient | ~2,391 /s | ~0.1% | 848 B, 100%, ~0.2 µW, ~2×10⁴ cheaper (my estimate, not in ledger) | Mechanism demo only |
| CAN masquerade (proposed) | ~2,391 /s | ~0.1% | Table plus a small MLP or fixed rule over a few fields | Predicted kill (not run) |

Notes on the CAN table estimate:
- Retention is scaled per byte from the 32 KiB figure, plus 64 bit-writes per frame.
- Restricting to the 347 dynamic nibbles (174 B) brings it under 0.1 µW.
- The CAN 3.23× skip-on/off figure depends on the chosen 100 µs tick. It is not an idle-skip win.

On masquerade:
- Cross-ECU consistency is function approximation over current values. The memory part is still "latest value per ID", which the register file holds exactly.
- An associative head adds nothing when the key set is small, fixed and known at design time (106 IDs).
- Timing constraints make it harder: DN4's horizon is about 50 ms, and write + read already takes 49.7 µs.
- I have not checked how many usable masquerade captures ROAD contains.

`★ Insight ─────────────────────────────────────`
- All four screens share one structure: when the key set can be enumerated at design time, an exact register file beats any learned associative memory. DN4 only has a case when keys are content-addressed or open-vocabulary, which is what MQAR tests.
- Two axes define the regime: event rate against the 4.6 /s retention crossover, and whether the key space is tabular. Wearable and IoT fail the first; CAN fails the second.
- In all three screens "no GRU qualifies" is a trainability result (flat in width), so it cannot be written up as a capacity wall.
`─────────────────────────────────────────────────`

## 5. T1-C recommendation

**Do not run ROAD masquerade as a T1-C flagship.** Keep T1-C on banked SRAM, ASAP7 7 nm and MQAR, plus an operating-point analysis built from the four screens. Banked SRAM matters most, because it attacks the 5.465 µW floor that killed two of the three.

Claims the paper can defend:
1. DN4 skip-on is bit-exact under `n·Δλ` on three real asynchronous traces (software tile).
2. It is 3.3–19× cheaper per correct answer than event-driven GDN-40 where compute dominates, and at parity at the retention floor.
3. An explicit regime statement: DN4 needs an event rate well above ~5 /s and a non-enumerable key space. Report the table control as a first-class row in every application table.

Before any of that is written:
1. Add the `EXPLICIT_TABLE` row to the CAN ledger by porting the IoT one, and relabel CAN as a mechanism result.
2. Restate the CAN deadline against the 230 µs physical frame.
3. Run `git diff --stat` on the three frozen directories.

If masquerade is still wanted, cap it at a one-day pre-gate with the table + MLP control run first and a pre-registered kill if that control lands within 2 pp.
