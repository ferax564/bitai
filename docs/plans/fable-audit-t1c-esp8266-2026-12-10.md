# Audit: T1-C closure, ESP8266EX, T1-D (read-only)

**Verdict: PASS WITH MINOR FIXES. Score 8.3/10. No P0.** The kill verdict and all headline arithmetic hold. The remaining defects are evidence gaps and over-strong wording.

Nothing was run: this session has no shell and no write tool, so the `173/173` manifest check was not re-hashed and no plan file was written.

## What checks out

- **T1-C power, energy and ledger:** every TT/FF power figure in the report matches the `Total` row of its `.rpt`. Head-step energies, tile ratios (44.70× / 44.73×), idle cuts (33.7× / 70.8×) and all four operating-point rows recompute from `summary.json` and the CSV.
- **Matched corners within each ratio:** both sides use the same corner. The provenance note states TT, FF (−40 °C, 1.95 V logic), FF SRAM22 (25 °C, 1.80 V) and the scaled latch retention.
- **SRAM22 branch maths:** 0.238 + 8.214 + 928.846 = 937.298 µW, equal to the total supply current, so no current is unclassified. Shares 99.10 / 0.88 / 0.03 % are correct.
- **h8:** the placement log shows 16 overlaps, `DPL-0033`, 266,381 cells, 81.2 % utilisation. The report calls it not legal with the area gate unresolved.
- **Kill rule:** applied honestly. 1.36× at 100 tok/s trips; 0.39× and 0.625× against GDN-40 + latch trip.
- **Dropped items:** h1, h8, ASAP7, OpenRAM and the `gdn40_cg` anchors/xchk are all listed, with no 7 nm claim.
- **ESP8266EX:** all cycle, latency, throughput, ratio and cycles-per-byte figures match the JSON logs; tokens sum to 123,050. Zero `"match": false` in the five new logs.
- **Prior ESP8266 review items:** all ten fixed (own-golden check, both columns, 2.89× headline, n=500, d=76 row, same-pin control, Wi-Fi-off label, mJ removed, 0-mul scoped, home path gone).
- **T1-D:** all ten LM rows and the MQAR means match the raw JSONs. Headlines are downgraded, dynamic exit is dropped, and the self-test now uses unaligned inputs.
- **Path leaks:** zero `/Users/` or `/home/` hits in `results/t1c_accel/`, `esp8266_phys/`, the two reports and both scripts.

## P1 (fix before tagging v1.0)

1. **`gdn40_cg` "0 DRC" is weakly evidenced.** `phase.log` shows the first route failed, then on resume only `drc.rpt lines 0` and a stray `999`. There is no `DRT-0199 … = 0` line, and `gdn40_cg_pnr_summary.txt` has no route lines. An empty file proves little. Also, `dn_cg_pnr_summary.txt` is cut at line 200 showing 61 violations (the 0 is only in `phase.log`). Add the final detailed-route lines from the archive log.
2. **SRAM22 "Root Cause Proved" overreaches.** The split proves 99.1 % of standby current enters through the periphery supply branch. It does not prove subthreshold leakage versus a static path, or PMOS-limited versus NMOS-limited. TT is also 99.6 % periphery, so it shows where the current goes, not why FF is 26.5× higher.
3. **SRAM22 device counts and widths are unsourced.** "134,368 / 2,569 / 77,140 devices" and "18.8 / 13.9 / 60.3 mm" appear in no hashed file. `diag_*.json` records 1294 / 44 / 1790. Commit the flattened count script and output, or delete the columns.
4. **"Worst-corner" is not the worst corner.** Hot FF was never simulated. The CSV's `PASS` at 160–1,000 tok/s and the report's "Passes energy at ≥500 tok/s" hold only at 25 °C FF. The 500 row lacks the caveat the 160 row has. The cross-arm FF column also mixes a −40 °C latch with a 25 °C SRAM (conservative direction).
5. **The ledger silently assumes zero idle power between tokens.** It omits tile idle (305.8 µW DN, 644.8 µW GDN at TT) and `dn_wake_ctrl` idle (57.7 µW), both measured in the same package. If the root clock is not gated, the latch ratio at 100 tok/s falls from 30.2× to about 5.5×. With only wake-controller idle shared across 8 heads it is about 26×. The kill verdict survives either way, but state the assumption or add the terms.
6. **Timing closure is TT-only.** `gdn40_cg` hold slack is +0.048 ns at TT, with no FF hold or SS setup run. Label the PASS "TT-only".

## P2

- Report says `0.63×`; the CSV has 0.625 and `summary.json` text says `0.62x`.
- `24.843 mm²` is not in the cited placement file, which gives a core area of 24.62 mm².
- STA and power logs show 916 / 2,008 "unannotated drivers" (parasitics); the report mentions only activity annotation.
- `sram22_diag/diag.py` is a JSON-wrapped command dump, not a runnable script.
- `build_t1c_ledger.py` reads archive hashes from `../BitAi_archives/`, so a clean clone rebuilds a different `summary.json`. Its `m10b_route_v2` inputs are outside the T1-C manifest.
- The VM-stop claims for T1-C and T1-D have no artifact.
- ESP "bit-exact … across 123,050 tokens" is really exact match of the generated JSON string on 500 prompts. `lhash` is logged but never compared, and is 0 for the GRU.
- No committed `objdump` output or size log backs the 0-mul audit or the `.irom` sizes. The audit should also rule out `__mulsi3` / `__divsi3` calls.
- The `gru_d128_qio80_500` banner lacks `PIN_DRAM_B`, so it came from an older firmware build. Flash mode and `IRAM_ATTR` are not recorded in any log.
- The two pinned rows are n=50 against n=500 unpinned. "Deployable Wi-Fi-compatible 85.26 tok/s" was measured with Wi-Fi off.
- T1-D: the text says A7 is `0.281×` (the invalid dynamic-exit value) while the table says `0.285×`. `report()` still prints the early-exit column. No self-test log is committed. Test perplexity is on 49,920 tokens, which is not stated.

`★ Insight ─────────────────────────────────────`
- An empty `drc.rpt` is ambiguous: a clean route and a route that never wrote the report look identical. The router's own final violation count is the evidence.
- A supply-branch split measures where current enters, not which device limits it. In a static CMOS gate the on-transistor carries the off-transistor's leakage.
- A "worst-corner" rule is only as strong as the hottest corner simulated; FF at 25 °C is fast, not leaky-worst.
`─────────────────────────────────────────────────`

Skipped: SHA re-hash of the manifest, external archive hashes, the SVG, T1-B/M10b comparison figures in report line 39, `.ino` and `xrac_infer.h` internals, the 5 ms waveforms, and MQAR JSONs beyond the table means.

Risk: P1-5 rests on my reading that tile idle and wake-controller power belong in the per-token energy; if the integration gates and power-gates them elsewhere, it reduces to a missing sentence.
