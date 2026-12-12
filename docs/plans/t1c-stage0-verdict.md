# T1-C Stage 0 verdict

**Decision: `PROCEED_PIVOTED_T1C`.** Keep the area and high-rate story. Drop the retention claim. The clock-tree problem from T1-B is fixed, subject to detailed routing.

Run 2026-12-07, 07:41–09:36 UTC (under 2 h of the 4 h cap). Data: `results/t1c_accel/stage0_verdict.json` and `results/t1c_accel/stage0/`.

| Check | Result | Status |
|---|---|---|
| SRAM retention, 1 head, 1.8 V | 6.391 µW at best; target ≤ 1.19, latches 5.465 | `PIVOT_AREA_ONLY` |
| 8-head area | 22.1–22.4 mm² summed; target ≤ 25 | OK, not yet floorplanned |
| ASAP7 `dn_cg` | synth, place and CTS clean in 30 min | `PASS` |
| ASAP7 FakeRAM | all 20 views share the same made-up numbers | proxy only |
| Sky130 clock gates | 70 → 70 (T1-B recipe: 70 → 10,358) | fixed |
| Sky130 electrical violations | 0; max slew 1.40 ns (was 31.94) | fixed |
| X-propagation, pre-CTS `dn_cg` | 13,860 cycles, 0 X/Z, 0 mismatches | PASS |

## S0.1 SRAM

Bank: OpenRAM 512×32, 16 per head, simulated in ngspice with real Sky130 transistor models. All 8 reads were correct in each of the three runs.

**Retention does not improve.** µW per 32 KiB head:

| Condition | TT | FF |
|---|---|---|
| 1.8 V, first 0.2 ms idle (TT only) | 6.391 | – |
| 1.8 V, after milliseconds idle | 2,192, still rising | 19,512 |
| 0.8 V, sensitivity only | 0.28–0.78, not settled | 8.79 |

- **The OpenRAM bank cannot sit idle at 1.8 V.** It never precharges when deselected, so its bitlines drift to mid-rail and it starts drawing current. The likely cause is the sense-amp output inverters; that part is inferred.
- **0.8 V looks good only at TT.** It meets 1.19 µW there and misses by 7× at FF. Mismatch, the regulator and rail switching are not included.
- **SRAM22 is the better macro.** Four 512×128 per head give 22.1 mm² in total. Its vendor TT leakage is 7.46 µW/head, so the knee is 9.49 tok/s, worse than the latches' 6.95. It has no FF leakage data.
- **Energy:** read 1.38 and write 1.50 pJ/bit, inside the expected 0.5–3. Estimated wire capacitance is over half of the read energy (19 pJ without it, 44 pJ with). Against latches, reads cost about 4× more and writes about 3× less.
- **Area assumes one engine shared by 8 heads**, as T1-B does. One engine per head would be about 51 mm².

## S0.2 ASAP7 and clock tree

- **Clock recipe:** turn sink clustering off, repair after CTS, then repeat global-route repair until no violations remain. Setup slack is +10.27 ns and hold +0.05 ns at 25 MHz. It is now the default in `route_sky130.tcl`. Not yet tried on `gdn40_cg`.
- **These are global-route estimates.** Hold margin is thin, so detailed routing could still break it.
- **ASAP7 misses its 2 ns target** by 1.17 ns (about 316 MHz). Use 4 ns in Phase 2. It supports logic claims only, never memory.

## Phase 2

The VM stops 2026-12-10 07:27 UTC. The plan takes 47 h of the 69 h left, one heavy job at a time. Hours are caps.

| # | Work | Cap | Stop or pass rule |
|---|---|---|---|
| 1 | SRAM22 idle-current simulation | 2 h | Current rises when idle → keep latches, drop the area claim |
| 2 | Route `dn_cg`, then `gdn40_cg`, on Sky130 | 10 h | 0 DRC, 0 electrical violations, timing met |
| 3 | X-prop, replay, SAIF vs VCD on both | 6 h | 0 mismatches, ≤ 1 % difference |
| 4 | One full head with SRAM22, plus 8-head floorplan | 10 h | ≤ 25 mm² placed |
| 5 | `di=17` wake controller | 5 h | 0 mismatches |
| 6 | ASAP7 pair at 4 ns, seed 1 | 10 h | 0 DRC, timing met |
| 7 | MQAR ledger and figure | 4 h | Includes the 1.5× kill check |

## Not established

- The plan's 1.5× worst-corner kill rule: it needs FF macro leakage we do not have.
- SS corner: the simulation found no operating point.
- OpenRAM DRC/LVS, layout parasitics and mismatch.
