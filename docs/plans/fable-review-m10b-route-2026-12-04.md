# M10b-route forensic audit

**Verdict: `CONDITIONAL GO (local script/doc fixes only)`.** Energy conclusions (R3, R4) hold under every stress I could derive from the raw data. R2 is an honest FAIL, and two evidence defects need fixing before anyone quotes this. A v2 pass is worth running before paper submission, but it should not block the next experiment.

Everything below is read-only inspection; nothing was modified or run.

## 1. Manifest, hygiene, scripts

- **Manifest:** 141 entries in `results/m10b_route/manifest.json`, matching the claim. I did not re-hash any file.
- **Host-path leaks:** zero matches for `/Users/`, `/home/`, `/root/` across `results/m10b_route/`. Scripts in `rtl_xrac/dn_v2/` use only `$HOME`, `~` and `$W`.
- **`xchk_saif.rpt` / `xchk_vcd.rpt`:** each is ~2.6 MB because it lists 221,524 unannotated pins. Trim the pin list, keep the count lines and power table, and regenerate the manifest. The count lines matter (see §3).
- **Stale text:** `results/m10b_route/sram_liberty_audit.json` says the slice is "32 b x 256 words". `rtl_xrac/dn_v2/latch_bank_slice.sv` is 64 words.

Script bugs confirmed from source:

| File | Bug | Effect on current numbers |
|---|---|---|
| `rtl_xrac/dn_v2/summarize.py` L45–46 | `R1.pass` ignores sampling, so `summary.json` has `pass: true` beside `frozen_full_window_gate_level_met: false` | Misleading JSON; verdict string is correct |
| `rtl_xrac/dn_v2/summarize.py` L54–55 | `(x or -1) >= 0` treats slack of exactly 0.0 as fail | None for tiles; the slice does report 0.0000 but is not R2-gated |
| `rtl_xrac/dn_v2/summarize.py` L53 | `spef: true` means only "key exists in the excluded list" | Not proof of annotation |
| `rtl_xrac/dn_v2/gl_shards.sh` L29–31 | Sums every int field including `tmax` (gives 24 / 32 / 8 / −2) | The "sampled windows" values in `summary.json` are garbage; only `> 0` is meaningful |
| `rtl_xrac/dn_v2/gl_shards.sh` L23–25 | Merge runs even when a shard failed | See P0 below |
| `rtl_xrac/dn_v2/whole_model_mqar_ledger.py` L217 | Robust min silently drops deadline misses | None today (H128 meets 10 ms) |
| `rtl_xrac/dn_v2/whole_model_mqar_ledger.py` L146, L228 | "full-window SAIF" label applied to sampled GDN | Mislabel in `power/ledger_tables.md` |
| `rtl_xrac/dn_v2/whole_model_mqar_ledger.py` | ALWAYS_ON omits each block's clock while the other block is active; f-sweep does not scale `idle_W` | ALWAYS_ON column understated for both arms and wrong at 10/20 MHz |

## 2. R1 — bit-exactness and 0-multiply

- **DN 0-multiply holds.** `results/m10b_route/synth/dn_coarse_stat.txt` has no `$mul`, `$macc`, `$div` or `$mod`; only add/sub/shift/compare/mux.
- **GDN counts hold.** `gdn40_coarse_stat.txt` has 8 each of `$mul_32/33/34/50/52` (40 total); `gdn8_coarse_stat.txt` has 8 × `$mul_52`.
- **RTL:** 9 runs, all mismatch and width-audit fields 0. Cycle counts match report §3. `M10B_OVF` audits exist in both tiles.
- **Gate level:** DN full windows and GDN directed runs are complete. GDN trained windows are 32 traces × 8 steps (256 head-steps of 8,192 / 12,288), so PARTIAL is the correct label.
- **Broken record (P0):** `results/m10b_route/logs/gl_gdn8_P64.log` shows the merge crashed with `StopIteration`, meaning one shard output had no JSON line. Yet `gate_level_replay_summary.json` carries a clean `gdn8|H128_s0_P64` record with `tmax: 8`, which the committed summing script cannot produce from 2 shards. Its provenance is undocumented.
- **Run does not match committed script:** `gl_gdn40_P64.log` shows 3 shards; `rtl_xrac/dn_v2/gdn_gl_job.sh` says 4.
- **X-propagation:** random-reset 2-state replay is weaker than 4-state X simulation. The caveat in the report is fair. The idle power run was launched without the random-reset flag (harmless for power).
- **Not verified:** `gdn_la_i16` CLEAR/drain fidelity beyond the zero-mismatch counters, and the frozen M10b-pre hashes. I never opened `results/m10b_preroute/` or the tile testbenches.

## 3. R2 — physical closure

The STA and DRC numbers in the report match the raw files:

| Tile | Setup WNS @25 MHz | Hold | DRC | Raw source |
|---|---|---|---|---|
| DN | −0.817 ns | +0.100 | 0 (0-byte report) | `sta/dn_timing.rpt` L156 |
| GDN-40 | +1.302 ns | +0.098 | 2 | `sta/gdn40_timing.rpt`, `pnr/gdn40.drc.rpt` |
| GDN-8 | −1.563 ns | +0.107 | 4 | `sta/gdn8_timing.rpt`, `pnr/gdn8.drc.rpt` |

- **DN root cause is plausible but not provable from the report.** The path is about 110 cells with eight repeating fanout-32/50 stages, consistent with the 8-lane serial `cand_r > cand_n` loop at `rtl_xrac/dn_v2/dn_head_tile_v2.sv` L305. Net names are anonymous (`_177295_` → `_188209_`), so the attribution is an inference.
- **GDN-8 root cause not verified.** I read only the slack lines of that report, not the path.
- **DRC root cause confirmed.** Every violation is met3 Metal Spacing between `clk` and `busy` or `dbg_beat[0]` at one location: IO-pin placement, not logic.
- **Fixes are minimal:** a max tree or one pipeline register for DN, and pin spacing for the DRCs. Both need a re-route, so they cannot be local-only.
- **The "0.12%" SAIF-vs-VCD check is oversold (P1).** Both `power/xchk_saif.rpt` and `power/xchk_vcd.rpt` annotate only 197,844 pins with 221,524 unannotated (47% coverage). It validates the SAIF writer, not the production path. The pin-scoped run in `power/xchk_saif_pin.rpt` has 418,280 annotated / 1,088 unannotated and reads 42.920 mW against 43.867 mW, which is 2.2% lower. The bias is common to all arms, so ratios are safe.
- **Coverage 99.71–99.80%** confirmed from the annotation counts.
- **SRAM macro rejection is justified.** `sram_liberty_audit.json` shows one scalar (13.8084) for read, write and deselected, with characterization disabled.
- **Slice numbers:** 128 × 0.105 mm² = 13.5 mm² per head, 108 mm² for 8 heads. The 10.8 pJ read is 8.04 pJ idle-cycle floor plus 2.75 pJ marginal; the 142 pJ write checks out.
- **Slice oddities:** setup WNS is exactly 0.000 at every frequency (latch borrowing), and `sta_summary.json` reports fmax 214 MHz with hold −0.72 ns there. That fmax is meaningless.
- **Open ledger gap:** idle dynamic power of non-accessed slices is not charged anywhere. The header comment in `latch_bank_slice.sv` admits the two slice-level ICG clock pins still toggle. At the measured 201 µW per idle slice, 128 slices would be about 25.7 mW per head if `clk` is not gated upstream. It is charged identically to both arms, but it hurts DN's absolute number more.

## 4. R3 / R4 — energy

**Recomputed from `power/measured.json`:**
- DN P64: 43.249 mW × 0.2034 s / 8,192 = 1,074 nJ tile, plus 114.3 nJ memory.
- GDN-40 P64: 103.698 mW × 2.0510 s / 8,192 = 25,962 nJ tile, plus 1,271 nJ memory.
- Ratio 22.92×, and P128 gives 22.31×. Both match `power/ledger_tables.md`.

**What the 22× actually is:** 10.1× more cycles (6,259 vs 621 per head-step) times a 2.40× power ratio. It is a schedule result more than a multiplier result.

**Sampled-GDN bias:** the sample underestimates GDN power, so it is conservative for DN.
- CLEAR + drain are 11.4% of sampled cycles for GDN-40 and 9.9% for GDN-8, far above their share of the full window.
- If those cycles sat at the 72.8 mW idle floor, steady-state GDN-40 power would be about 107.7 mW, at most +3.8% energy.
- The first 8 steps start from zero state, which also lowers multiplier activity.
- In the other direction, the idle floor alone keeps R3 at about 16× or more.
- This is a bound, not a measurement. Only steady-state anchor traces would quantify it.

**Reviewer attacks:**

| Attack | Result |
|---|---|
| No internal clock gating | Gating does not shrink R3: DN is 86% idle floor, GDN 70%. Activity-only ratio is about 50×. Worst mix (GDN ideally gated, DN ungated) is about 7.6×, still above 2.5×. |
| ALWAYS_ON policy | 1.87–1.94× (mem 0.5/1/2×), up to 2.08× with macro; fails the 2.0× gate in most cells. Also understated by the ledger bug (about 57 µJ DN and 112 µJ GDN of unbilled clock). The claim must be explicitly conditional on CG_RET. |
| 108 mm² latch memory | Real and unanswerable in this milestone. The macro sensitivity gives the 4.05× floor. |
| Modeled M5A body | The body is 41 of 55 µJ for C128, so the whole-model number is mostly model. Matched-body variants give 3.13× and 4.78×; both pass, but 3.1× is the honest floor rather than 4.05×. |
| Unmatched clock | At 20 MHz every tile closes (+9.18 / +11.30 / +8.44 ns). Energy per cycle is unchanged, so R3 and CG_RET R4 barely move. H128 active time becomes about 4.43 ms (meets 5 ms with 0.57 ms margin); GDN-8 misses 5 ms. |

The 20 MHz figures are my derivation; I did not read the `f20` variants in `power/whole_model_ledger.json`.

## 5. Blockers, score, and the v2 call

**P0 (fix before quoting):**
1. Explain or regenerate the `gdn8|H128_s0_P64` gate-level record whose merge crashed.
2. Set `R1.pass` to false or rename it in `summary.json` while the frozen full-window clause is unmet.

**P1:**
1. Reword the 0.12% claim, and state the 2.2% pin-scoping delta and the 47% coverage of the check.
2. Fix the "full-window SAIF" labels on sampled GDN.
3. Fix or drop the ALWAYS_ON column, and mark it as failing the gate.
4. Stop summing `tmax`; make a failed shard abort the merge.
5. Charge or explicitly assume away idle-slice clock power.

**P2:** the `or -1` slack test, the dropped-miss robust min, the "256 words" text, trimming the xchk reports, hashing the flat netlists, the slice fmax line.

**Track 1 readiness:** 5.5 / 10 now, about 7.5 / 10 after v2. The remaining gap after v2 is the modeled body, the latch-memory area, and a single PDK and seed.

**Is the 1-VM v2 pass worth running?** Yes, but narrowly and in the background. It will not change any energy number. What it buys is "0 DRC, timing met at the pre-registered 25 MHz" on all three tiles and an R1 without the PARTIAL label, which reviewers check first. Scope it to:
1. Pin-spacing fix for the met3 DRCs.
2. DN max tree, then re-run R1.
3. GDN full-window or steady-state anchor gate-level replay.
4. A clean gdn8 P64 re-run.

Do the local P0/P1 fixes now and start the continuous-stream idle-skipping experiment immediately. Do not retro-declare 20 MHz as signoff: that breaks the pre-registration and leaves the DRCs.

`★ Insight ─────────────────────────────────────`
- Shard-merging by summing every integer field is only safe for additive counters; config-like fields (`tmax`) and a crashed shard both corrupt the record silently.
- A SAIF-vs-VCD agreement only validates the writer when both share the same annotation gap. Here both sat at 47% coverage, so they agreed on the wrong baseline.
- When idle floor dominates (86% for DN), the energy ratio is set by cycle count, so the strongest reviewer question is about the baseline's schedule, not its multipliers.
`─────────────────────────────────────────────────`

Skipped: frozen M10b-pre hashes, testbench internals, PnR logs, the GDN-8 critical path, `rtl_xrac/rpt_i8/system_i8.json`, the ledger's `f20` variants, and re-hashing the manifest. Risk: the gdn8 P64 record may hide a failed shard, and R4 rests on body energies I did not check against their source.
