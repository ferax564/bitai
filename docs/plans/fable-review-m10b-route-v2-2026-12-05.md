# M10b-route-v2 forensic audit (read-only)

**Verdict: `CONDITIONAL GO (local fixes only)`. Track 1 readiness: 8.0 / 10.** Gate 0 is **PASSED** for launching T1-A and T1-B in parallel, with one condition on T1-B (P0 below).

I had read/search tools only and no shell, so I recomputed no SHA-256 or byte totals. Hash conclusions below come from comparing the two manifests against each other, not against the files on disk.

## Ranked findings

**P0 (fix before quoting or re-freezing)**

1. **The v1 manifest is broken by the v2 edits.** [results/m10b_route/manifest.json](results/m10b_route/manifest.json) and [results/m10b_route_v2/manifest.json](results/m10b_route_v2/manifest.json) record different hashes for 15 shared files in `rtl_xrac/dn_v2/`:
   - RTL and testbenches: `dn_head_tile_v2.sv`, `gdn_head_tile_v2.sv`, `tb_dn_v2.cpp`, `tb_gdn_v2.cpp`
   - Flow scripts: `gdn_gl_job.sh`, `gl_shards.sh`, `or_docker.sh`, `place_sta.tcl`, `route_sky130.tcl`, `sta_power.tcl`
   - Analysis scripts: `collect_m10b.py`, `summarize.py`, `whole_model_mqar_ledger.py`, `make_manifest.py`, `sram_audit.py`

   The v1 `--verify` will now fail on these, and the v1 RTL exists only in git history. The report's "v1 … untouched" is true for `results/m10b_route/` but not for what the v1 manifest certifies. Fix: record the v1 git commit in the v1 manifest, or scope it to `results/m10b_route/` and the v1 report only.

2. **The source RTL of the routed gdn40 netlist is not archived.** gdn40 was routed on 12-04 at 09:49–12:03, before the v2c–v2f edits to the shared file. [logs/phase.log](results/m10b_route_v2/logs/phase.log) line 52 records "gdn40 re-synth netlist identical to the routed one: NO". The equivalence run reads a VM-only `rtl_gdn40_routed.sv` that is neither in the repo nor in `excluded_intermediates.json`. T1-B builds on this RTL, so archive or hash that file first (or re-route gdn40 from the final RTL).

**P1**

3. **"40-mul netlist logic is unchanged" is too strong.** My read of [gdn_head_tile_v2.sv](rtl_xrac/dn_v2/gdn_head_tile_v2.sv) confirms every functional use is guarded (`sh_kpE_u`, `nps_u`, `nEy_u`, `sh_kE_ck`, `w_l`, the `lbc` select, the `ku_r` write, the `g_m5` generate). But `(* keep *) reg [3:0] lbc[0:31]` and its incrementers are unguarded, so a NMUL=5 re-synth gains 128 dead kept flops. Function is unchanged; the netlist is not. I could not diff against the routed-from version.

4. **Formal equivalence count is inconsistent.** `phase.log` line 61 says 39,069 unproven cells (rc=143); the report says 37.7k. It is inconclusive either way; the remaining evidence is the RTL gate plus gate-level replay.

5. **R2 PASS is single-corner and narrow.** It is TT 1.8 V 25 °C only, with no SS/FF corner, no OCV derate, and DRC from the detailed router only (no signoff DRC, LVS or antenna). gdn40 has +0.823 ns (2.1%) of margin. Call it "bounded TT closure" in the paper.

6. **"R4 robust minimum 4.10×" is not the minimum of the disclosed variants.** The gate is ≥ 2.0 over memory-scale and macro variants only ([whole_model_mqar_ledger.py](rtl_xrac/dn_v2/whole_model_mqar_ledger.py) lines 291–293). [report_tables.md](results/m10b_route_v2/report_tables.md) also shows, under the same CG_RET policy:
   - `matchedH`: 3.19× at 10 ms, 3.10× at 20 ms
   - `cg_gdn`: 3.37×
   - ALWAYS_ON policy: 1.59–2.22× across variants

   The report prose omits `matchedH` and ALWAYS_ON. The gate still passes, but the honest floor is about 3.1× with idle clock gating, which is modeled and not in RTL, and about 1.6–2.2× without it.

7. **The clock-gating bound is a bound, not an estimate.** It scales the whole clock tree by mean sink duty, so trunk buffers above the 1,204 (dn) ICGs are assumed gated too. No gated netlist was routed or timed. T1-B exists to close this.

8. **X-propagation is a credible reset/init check, not coverage.** [tb_xprop_4state.sv](rtl_xrac/dn_v2/tb_xprop_4state.sv) is genuinely 4-state: all-X SRAM, X flops, a reduction-XOR audit of every output each cycle, and a `mem_cen ∈ {0, F}` check. But it covers 4 DN steps and 2 GDN steps of one directed trace, and uses Liberty-function models rather than PDK UDPs. Later-state X sources (deep pending or E-range paths) are untested.

**P2**

9. **Random-init replays use one seed.** The clear-phase SAIFs of all four anchors share one SHA in the manifest, so `+verilator+rand+reset+2` ran with the same seed everywhere.
10. **`E_icg` adds `2·C·V²`** ([v2_analysis.py](rtl_xrac/dn_v2/v2_analysis.py) line 368); `C·V²` per cycle is the physical figure. It is conservative, but document it.
11. **`phase.log` keeps superseded failures:** a Traceback at line 27, `power slice rc=1`, `gdn_gl_job gdn40 rc=137` and two `glbuild gdn40 saif FAILED`. All were rerun cleanly, but the report's "no Traceback" claim covers merge transcripts only. Add a note.
12. **Merge transcripts are truncated to 400 characters** by `gl_shards.sh`; the full records are in the `.out` files.
13. **Trim the four unrescoped `*_xchk_flat_{saif,vcd}.rpt` files (15.5 MB).** They are the discredited 46–47% coverage path and their totals are already in `saif_vcd_xchk_summary.json`. Keep the header and totals, and move the hashes to `excluded_intermediates.json`.
14. **`run_m10b_route.sh` has the same hash in both manifests**, yet `route_sky130.tcl` says v1 used a 0.5 µm pin distance on the tiles. The v1 pin setting is therefore not reproducible from the v1-manifested script.

## Checklist results

| # | Item | Result |
|---|---|---|
| 1 | v2 manifest | All 47 files in `rtl_xrac/dn_v2/` are listed; no home paths seen in anything I read. Byte totals and hashes not recomputed. |
| 1 | Provenance | ORFS digest pinned, per-run PnR env captured, `post_route_resume` and stray-SAIF disclosures present. The `report_clock_skew` abort is visible in `logs/pnr_dn.log`. |
| 2 | R2 numbers | All match the raw `sta/*_timing.rpt` and `phase.log` "Number of violations = 0" lines: dn +8.630 / +0.097 ns, 31.88 MHz; gdn40 +0.823 / +0.097, 25.52; gdn8 +2.458 / +0.105, 26.64; slice 0.000 / +0.317. The DRC report files are empty. |
| 2 | Netlist and SPEF | Cell counts 115,704 / 211,790 / 170,026 / 5,242 match; 0 non-Sky130 and 0 generic arithmetic cells per the R1 blob in `summary.json`, not re-derived; 0 partially unannotated drivers. |
| 3 | RTL runs | 9 runs, 0 mismatches, 0 `M10B_OVF`. All cycle counts are identical to v1, gdn8 included. |
| 3 | Shards | 28 shard records, all mismatch fields 0. Ranges are contiguous and disjoint (dn 0–10–21–32; gdn 0–8–16–24–32; directed 0–1–2). The merge now aborts on a failed shard and checks coverage. The v1 `gdn8\|H128_s0_P64` defect is resolved. |
| 3 | X-prop | 0 X/Z cycles at 886 / 16,595 / 37,070 cycles; y-hash matches. See P1-8 for scope. |
| 4 | Anchors | Cycle counts reconcile exactly with RTL (per-trace 1,602,308 + 8 reset = 1,602,316; 2,401,412 + 8 = 2,401,420). Phase means recompute to 72.8 / 109.2 / 107.0 / 95.2 mW. +1.88% / +2.05% and the spreads check. |
| 4 | SAIF vs VCD | At equal coverage, flat pin-scoped SAIF equals hierarchical SAIF, and is +0.09% (dn) and 0.00% (gdn40) from hierarchical VCD. This closes the v1 pin-scoping objection. |
| 4 | Clock-gating bound | Arithmetic reproduces (dn: 43.12 − 15.33 flop − 14.22 tree + 1.59 ICG = 15.16 mW). 24.69× / 24.17× and 10.26× / 10.04× check. |
| 4 | Upstream ICG | 136 × 52.79 fJ = 7.18 pJ; 0.036 / 0.36 / 0.83 µJ per token check. Bank-level 1.03 nJ = 12 ICGs + 124 idle slices; 5.1 / 51.6 µJ check. |
| 4 | R3 / R4 | 28.030 / 1.1881 = 23.59× and 28.090 / 1.2210 = 23.01× check. R4 313.03 / 55.21 = 5.67×, macro 4.10×. |

## Score and Gate 0

- **Score: 8.0 / 10**, up from 7.5 (Astra) and 5.5 (Fable). The v1 P0s are closed: DRC and timing, the broken shard record, reset-heavy prefixes, and the low-coverage cross-check.
- **What holds it below 8.5:**
  - R1 is still PARTIAL (no full-window GDN gate-level replay).
  - The body and the idle policy that carry R4 are modeled.
  - Closure is single-corner.
  - The two P0 provenance gaps above.
- **Gate 0: PASSED.**
  - T1-A depends on none of the open items, so launch it now.
  - T1-B can launch in parallel, but resolve P0-2 first (archive the routed-from gdn40 RTL or re-route from final RTL) so its baseline is reproducible.
  - P0-1 and the P1 wording fixes are local and block quoting, not compute.

`★ Insight ─────────────────────────────────────`
- Two manifests that hash the same live source directory can be checked against each other without a shell: any path whose hash differs proves the older manifest no longer verifies.
- A `(* keep *)` attribute outside a parameter guard survives constant-folding, so "guarded by a ternary" does not imply "same netlist" for the other parameter value.
`─────────────────────────────────────────────────`

Not checked: SHA-256 and byte totals, the 24 raw anchor `.rpt` files and `measured.json` (I used the derived JSONs), `netlist_audit.json` itself, and a diff of the RTL against v1 or the routed-from version. The main risk is that P0-2 goes unfixed before T1-B builds on the gdn40 baseline.
