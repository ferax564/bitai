# M10b-route-v2: bounded Sky130HD physical closure and forensic verification

Date: 2026-12-05. Compute: one boat.dev `--type large` VM (`m10b-route-v2`; 16 GB, cgroup swap 0 for user jobs). Zero local EDA.
Responds to `docs/plans/astra-review-m10b-route-2026-12-04.md` and `docs/plans/fable-review-m10b-route-2026-12-04.md`.
v1 report (`docs/plans/m10b-route-sky130-report.md`) and `results/m10b_route/` are untouched; because v2 updated shared RTL/scripts under `rtl_xrac/dn_v2/`, v1's manifest (`141/141` files) is verified at its immutable commit `5fe0797` (`git worktree add /tmp/v1 5fe0797 && python3 /tmp/v1/rtl_xrac/dn_v2/make_manifest.py --verify`), while v2's manifest (`274/274` files) is verified at HEAD (`python3 rtl_xrac/dn_v2/make_manifest.py --out results/m10b_route_v2 --verify`).
Evidence: `results/m10b_route_v2/` (`summary.json`, `report_tables.md`, `manifest.json`); RTL and scripts: `rtl_xrac/dn_v2/`.

## Verdicts

| Gate | v1 | v2 |
|---|---|---|
| R1 bit-exactness | PARTIAL | **PARTIAL** (0 mismatches everywhere; the frozen full-window GDN gate-level clause is still unmet, see open items) |
| R2 physical closure | FAIL (DN setup −0.82 ns; gdn40 2 DRC; gdn8 4 DRC, setup −1.56 ns) | **PASS (bounded TT 1.8 V / 25 °C detailed-router closure)**: 0 DRC and setup/hold ≥ 0 at 25 MHz on dn, gdn40 and gdn8; slice 0 DRC with hold ≥ 0 (single corner; no SS/FF, OCV, or signoff LVS/antenna) |
| R3 head-step ≥ 2.5× | PASS (22.9× / 22.3×) | **PASS**: gdn40/dn 23.59× (P64) and 23.01× (P128); gdn8/dn 47.46× and 46.15× |
| R4 whole-model | HEADLINE PASS (4.05×) | **HEADLINE PASS**: declared-memory robust minimum **4.10×** (10 ms, `CG_RET`; primary 1× mem **5.67× / 5.65×**; see sensitivity floor: **`matchedH` 3.19×** @ 10 ms / **3.10×** @ 20 ms, **`cg_gdn` 3.37×**, **`ALWAYS_ON` 1.59–2.22×**) |

## v1 → v2 physical comparison (25 MHz, post-route SPEF, propagated clock)

| tile | v1 DRC | v2 DRC | v1 setup / hold WNS (ns) | v2 setup / hold WNS (ns) | v1 f_max | v2 f_max | v2 routed cells |
|---|---|---|---|---|---|---|---|
| dn | 0 | 0 | −0.817 / +0.100 | **+8.630 / +0.097** | 24.50 | **31.88** | 115,704 |
| gdn40 | 2 | **0** | +1.302 / +0.098 | **+0.823 / +0.097** | 25.84 | 25.52 | 211,790 |
| gdn8 | 4 | **0** | −1.563 / +0.107 | **+2.458 / +0.105** | 24.06 | **26.64** | 170,026 |
| slice | 0 | 0 | not timed in v1 | 0.000 (latch time-borrowing) / **+0.317** | — | n/a (latch) | 5,242 |

All runs used the same flow: `UTIL=25 DENS=0.4 PIN_MIN_DIST=4.0`, THREADS=6, and the pinned ORFS digest. The slice used `UTIL=40 DENS=0.55`. **Source attribution note (post-audit):** `dn` and `gdn8` were routed from the final RTL in `rtl_xrac/dn_v2/`; `gdn40` was routed earlier from the pre-v2c `gdn_head_tile_v2.sv` (attributed to `pnr/gdn40.routed.v` digest in `excluded_intermediates.json`). Later v2c–v2f edits guarded all functional `gdn8` changes behind `M5 ? old : new`, **except** `(* keep *) reg [3:0] lbc[0:31]` which sits outside the guard (hence `phase.log` records `gdn40 re-synth netlist identical: NO`). T1-B will guard `lbc` inside `NMUL_PER_LANE==1` and re-route `gdn40` from the final RTL.

What changed:
- **PIN_MIN_DIST 4.0** cleared the gdn40 and gdn8 metal-spacing DRCs, which sat at the pin edge.
- **DN**: a balanced max tree replaced the linear chain, which fixed the −0.82 ns path. The worst path is now `row_rmw → acc[2][19]`.
- **gdn8** (NMUL=1 only; every change sits behind an `M5 ? old : new` ternary, so the 40-mul netlist logic is unchanged):
  - The operand selects are registered.
  - `kraw_r` now splits the KU/WR shift exactly: KU applies `(k−1)&~7` and WR applies `(k−1)&7` plus rounding. The WR rounding bit is folded into the p1 add.
  - The shift amounts `sh_kpE_r`, `nps_r`, `nEy_r` and `sh_kE_r` are registered one state early.
  - There are 32 `(* keep *)` copies of `lb[3:0]` (`lbc`) for the y-readout mux. The root cause was a ~9 ns fanout buffer tree on `lb`.
  - Fix history:
    - v2a: −0.417 ns (mem_wdata path);
    - v2e: −0.544 ns (the y-readout `lb` fanout);
    - **v2f: +2.458 / +0.105 ns, 0 DRC**.

    The v2a and v2e logs, timing reports and env files are kept in `logs/` and `sta/`, and their large files are hashed in `excluded_intermediates.json`. A v2f route killed by OOM is archived on the VM as `pnr_gdn8_v2f_oomkilled.log`; the clean rerun ran alone.
- **Worst setup endpoints, mapped to RTL** (`sta_endpoints.json`):
  - dn: `row_rmw → acc[2][19]`
  - gdn40: `st[3] → ku_r[0][43]`
  - gdn8: `st[1] → ck_r[0][65]`

  Recovery paths and RESET_B/SET_B are excluded.
- **SPEF**: loaded with 0 read errors. Unannotated drivers: dn 2,443, gdn40 4,758, gdn8 4,778 (0 partially unannotated).
- **Routed-netlist audit** (`netlist_audit.json`): 100% `sky130_fd_sc_hd__*` instances in all 4 tiles, 0 generic arithmetic cells, and 0 mul/div cells in DN.

## R1–R4, verbatim (`summary.json`)

- `R1_verdict`: "PARTIAL: 0 mismatches on every replayed vector (all RTL; gate-level DN full windows + GDN directed full); GDN trained windows replayed at gate level only as 32-trace x 8-step samples (drain/flush comparisons skipped; 4 full-length gdn40 anchor traces bit-exact incl. drain/flush) -> frozen full-window clause NOT met"
- `R2_verdict`: "PASS"
- `R3_verdict`: "PASS"
- `R4_verdict`: "HEADLINE PASS" (`R4_min_robust_10ms_CG_RET` = 4.099774340961541)

The full gate blobs, with per-tile R2 fields and R1 sub-checks, are in `report_tables.md` § Gates.

## Verification evidence

**RTL co-simulation gate** (9 runs, `verilator_rtl_summary.json`): 0 mismatches and 0 `M10B_OVF`. The gdn40/gdn8 runs were re-executed on the final v2f RTL (`phase.log` records `runs=6 nonzero_mismatch_fields=0 M10B_OVF=0` in `rtl3`, while `logs/rtl/` archived the pre-v2f `rtl2` per-run files whose cycle counts are identical).

**Gate-level replays** with `+verilator+rand+reset+2` (`gate_level_replay_summary.json`, `logs/gl/*.out`, `logs/gl/shards/*.out`, 28 shard records, 10 merge transcripts): all have 0 mismatches.
- None of the 10 merge transcripts contains `StopIteration` or `Traceback` (`merge_transcripts_with_StopIteration_or_Traceback: []`); `phase.log` retains historical superseded rerun errors (`glbuild` OOM retries, `slice rc=1`) that were cleanly rerun before final collection.
- A failed shard now aborts the merge.
- Coverage:
  - dn: full P64 (3 shards), full P128 (3 shards), directed, idle, and P64/P128 prefix8.
  - gdn40 and gdn8: directed full, 32×8 on P64 and P128, and idle.
  - slice: 5 runs and 0 read mismatches over 246,862 + 131,270 reads.
- The v1 P0 broken `gdn8|H128_s0_P64` record was regenerated cleanly.

**gdn40 steady-state anchors** (full-length traces, phase SAIFs; `power/anchors_phase_power.json`, 24 `anchor_*.rpt`). Each anchor ends with 1 drain, 0 drain-beat mismatches and 0 flushed-hash mismatches.

| archive | j | head steps | cycles | mismatches | OVF |
|---|---|---|---|---|---|
| H128_s0_P64 | 0 | 256 | 1,602,316 | 0 | 0 |
| H128_s0_P64 | 19 | 256 | 1,602,316 | 0 | 0 |
| H128_s0_P128 | 9 | 384 | 2,401,420 | 0 | 0 |
| H128_s0_P128 | 28 | 384 | 2,401,420 | 0 | 0 |

Phase power (mW, pooled over the 4 anchors): clear 72.8, t0 109.2, steady 107.0, drain 95.2.

The v1 GDN numbers came from 32×8 prefixes, which are dominated by reset. P_unbiased weights the phase power by the exact full-window RTL phase cycles:

| archive | P_unbiased | v1-style 32×8 prefix | difference | steady spread between anchors |
|---|---|---|---|---|
| P64 | 106.77 mW | 104.80 mW | +1.88% | 0.18% |
| P128 | 107.11 mW | 104.96 mW | +2.05% | 0.03% |

The v2 ledger uses P_unbiased for gdn40. That is why R3 for gdn40 rose from 23.18× (prefix method) to 23.59×. DN prefix vs full window: +1.31% (P64), +0.90% (P128) (`power/dn_prefix_vs_full.json`).

**SAIF vs VCD at equal coverage** (`power/saif_vcd_xchk_summary.json`; 5 OpenSTA reports per design; same window; `+verilator+rand+reset+0` in every model):

| design / window | hier VCD (reference) | hier SAIF | flat SAIF, pin-scoped (99.7–99.8% cov.) | flat SAIF unrescoped (46–47% cov.) | flat VCD unrescoped |
|---|---|---|---|---|---|
| dn, C128_s0_P64 cycles [0, 1000) | 42.751 mW | 42.791 (+0.09%) | 42.791 (+0.09%) | 43.714 (+2.25%) | 43.685 (+2.18%) |
| gdn40, H128 P64 j0 cycles [10000, 11000) | 109.413 mW | 109.413 (0.00%) | 109.413 (0.00%) | 113.233 (+3.49%) | 113.233 (+3.49%) |

This addresses the P1 finding: v1's "0.12%" compared two **low-coverage** (~47%) flat runs. At full coverage, the flat pin-scoped SAIF that the ledger uses agrees with hierarchical VCD within 0.09%. The unrescoped low-coverage path overstates power by 2.2–3.5%, all of it combinational switching.

**4-state X-propagation** (iverilog 4-state on the routed netlists; `xprop/*.json`, `xprop/*_vvp.log`; directed edge vectors):

| tile | cycles checked | X/Z cycles | steps compared | y-hash mismatches |
|---|---|---|---|---|
| dn | 886 | 0 | 4 | 0 |
| gdn40 | 16,595 | 0 | 2 | 0 |
| gdn8 | 37,070 | 0 | 2 | 0 |

The `$readmemh ... Not enough words` warnings are expected: the vector arrays are sized for a maximum length.

**Clock-gating bound** (`power/clock_gating_bound.json`): optimistic ideal enable-based sensitivity per DE bank (scales flop internal power by DE duty and CTS tree by mean sink duty; no gated netlist was routed — T1-B implements real RTL ICG gating), plus one ICG per distinct DE net at `E_icg = 52.8 fJ/cycle` (conservative `2·C·V²` pin charge plus internal energy from the routed slice ICG).

| design / window | ungated | gated bound | ratio |
|---|---|---|---|
| dn P64 | 43.12 mW | 15.16 mW | 0.352 |
| dn idle | 37.07 mW | 8.94 mW | 0.241 |
| gdn40 phase-weighted P64 | 106.78 mW | 43.51 mW | 0.407 |
| gdn40 phase-weighted P128 | 107.12 mW | 43.83 mW | 0.409 |
| gdn40 idle | 72.68 mW | 8.49 mW | 0.117 |

R3 under gating:
- both engines gated: 24.69× (P64) and 24.17× (P128);
- asymmetric (GDN gated, DN not): 10.26× and 10.04×.

R4 with both engines gated (`cg_both`) is 3.75×/3.76×; with only GDN gated (`cg_gdn`) it is 3.37×. Both remain above the gate.

**Upstream ICG for the 1024 latch slices** (`power/upstream_slice_icg.json`):
- An ungated idle slice costs 8.31 pJ/cycle. All 1024 slices ungated draw 212.6 mW, so idle-slice clock power cannot be ignored.
- Primary tree: 8 head ICGs, plus 128 per-slice ICGs on the active head, give 7.18 pJ per active engine cycle. The idle engine's root clock is gated (CG_RET).
- Charged per token: dn 0.036 µJ, gdn40 0.36 µJ, gdn8 0.83 µJ. This is now its own ledger term, `state_memory_upstream_icg`.
- Sensitivity (bank-level ICG only): 1.03 nJ per active cycle, i.e. 5.1 µJ/token (dn) and 51.6 µJ/token (gdn40).

## Provenance and reproducibility (`tool_provenance.json`)

Tool versions:

| tool | version |
|---|---|
| ORFS image | `openroad/orfs@sha256:1293f4c3…c7490` |
| OpenROAD | 26Q4-2853-g93e80ffb10 |
| OpenSTA | 3.2.0 c332bedee |
| Yosys | 0.71+205 + slang |
| Verilator | 5.055 |
| Icarus | 14.0 devel |
| oss-cad-suite | 20261204 |

- The file also records the PDK view SHA-256s and, per run, the PnR env captured in `logs/pnr_env_*.txt`.
- **OpenROAD bug:** the pinned OpenROAD segfaults in `report_clock_skew` after `read_spef` (slice and DN). The post-route report was removed from `route_sky130.tcl`. `post_route.tcl` resumes from `<d>.droute.odb` and adds extraction, SPEF, reports and netlist/DEF output. This is recorded as `post_route_resume` in provenance.
- **Excluded intermediates:** 227 SPEF/DEF/routed-v/SAIF/VCD/ODB/vvp files are hashed in `excluded_intermediates.json` and not pulled.
- **Stray file:** one stray 73 MB SAIF was deleted from the VM, sha256 `4923cece…b956`. It was written to `rtl_xrac/dn_v2/+verilator+rand+reset+2` because the `dn_gl` directed run in `v2_jobs.sh` passes no SAIF path, so the TB took the plusarg as argv[5]. Verilator still applied rand-reset, because `Verilated::commandArgs` scans all of argv. The replay result (0 mismatches) is valid.
- **Manifest:** `make_manifest.py --verify` shows 0 SHA mismatches, 0 unlisted files and 0 `/home`|`/Users` paths, both on the VM and after the pull.

**Formal equivalence for gdn40** (`logs/equiv_gdn40.log`): Yosys `equiv_*` ran during `track_fix8c` (prior to v2f's `lbc` change) and was **inconclusive** (`39,069` unproven cells in `phase.log`, exit `143` killed on timeout; induction too slow on 40 × 52-bit multipliers). Functional preservation of the 40-mul path rests on the `M5 ? old : new` guards (note `lbc` sits outside the guard and will be guarded in T1-B), the clean v2f RTL gate, and bit-exact gate-level replays on the routed `gdn40` netlist.

**OOM notes:** user-slice jobs cannot swap (memory.max 16.2 GB, swap.max 0).
- A flat GDN Verilator build peaked at ~8.5 GB (verilator_bin) plus a 9.5–12.5 GB single cc1plus.
- Fixes: `--output-split 20000 --output-split-cfuncs 1000`, codegen split from make, and one big job at a time.
- OpenROAD (docker, system.slice) peaked at ~13 GB during gdn routes.

## Open items (not closed by this pass)

1. **Full 32×256/384 trained-window GDN gate-level replay.** This is the frozen R1 clause; R1 stays PARTIAL. Gate level currently covers 32×8 samples plus 4 full-length gdn40 anchors. A full run is about 32× the anchor cost per archive per tile, so it needs a multi-VM or longer budget.
2. **1-head 32 KiB state-memory macro.** The state memory is still characterized from the routed 1-slice latch array plus a model; no macro is placed or routed.
3. **Modeled M5A body.** The body matmul, conv, norms, fetch and buffer terms in the ledger are still modeled, not extracted.
4. **Optional gdn8 anchor: skipped.** It would take ~4+ h on this VM. gdn8 energy still uses the 32×8 prefix SAIF. Given the gdn40 result, expect it to be understated by ~2%; this inflates nothing in R3/R4, since gdn8 is not on the headline path.
5. **gdn40 formal equivalence across the v2f edits:** inconclusive (see above).
6. **Hygiene:** `v2_jobs.sh` `dn_gl` directed command should pass an explicit SAIF path.
