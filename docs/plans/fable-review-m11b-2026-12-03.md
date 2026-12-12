Audit done. Read-only; no edits, no compute.

## Verdict: **HOLD**

Numbers are real. Headline gates survive independent recomputation. Blockers are report over-claims plus certification holes; none needs new compute to fix.

**Track 2 score: 6 / 10.** A1 > FPGDN replicated over 3 seeds (solid, modest). Sparse keys dead in this form. Attribution of the win still single-seed and LR-confounded.

## 1. Integrity

| Check | Result |
|---|---|
| Manifest file set | 93 listed = 93 on disk (+ `manifest.json`). No unlisted files. |
| `.pt` files | Zero on disk. 16 ckpt SHAs listed by name only. |
| Home-path leaks | Zero hits for `/Users/`, `/home/`, `/root/`, `/content/` in artifacts and report. |
| SHA-256 + sizes | **Not recomputed** — no shell tool this session. "0 mismatches" unverified by me. |
| Corpus | `prep.json` fields = M8A; SHA prefixes = M9 report (`2a1cfa7b`, `56e1c147`, `1038b77e`, `cdb95b21`). |
| Params | All 8 arms within ±0.17% of 4.21M. |
| Repro anchors | M9 A1 40.983 and M8A FPTF 45.818 match reference reports. GLM == m9.CLM bit-exact, seeds 0,1. |
| Causality | Passes, but init-only, T=64. Not checked on trained weights. |
| Stream disjointness | Within-seed only. Cross-seed overlap exists (each seed draws ~38% of train windows). Harmless; do not call seeds "disjoint". |

Certification holes in `tools/bench_m11b_a1_sparse_lm.py`:
- `--report` exits 0 + "REPORT OK" whatever gate verdict. KILL/INCONCLUSIVE never reaches exit code.
- `picked_on_edge_of_tested_range` recorded, never gated.
- Sweep JSONs not validated (`steps==300`, arm, lr); no seed field. `cmd_sweep` skips existing files → stale-file risk.
- Run JSONs carry no tool SHA or corpus SHA. No run→code binding.
- Selftest checked for `pass` flag only, not bound to tool hash.
- `verify_manifest` does not cross-check ckpt SHAs against run JSONs, no path-leak scan.
- `m11b_main.sh`: no `-e`; lane failures computed, ignored.

`★ Insight ─────────────────────────────────────`
Manifest proves bytes unchanged since hashing. It does not prove those bytes came from this tool version on this corpus. Stamping tool SHA + corpus SHA into each run JSON closes that gap cheaply.
`─────────────────────────────────────────────────`

## 2. Statistics

**L1 (A1 vs FPGDN): PASS, robust.** Per-seed −9.92 / −9.42 / −11.61%, pooled −10.32% ✓. My seed-level t-interval (n=3): about [−13.1, −7.4]%. Clears −3% bar either way.

**L2 (sparse keys): KILL, robust.** dk64 +21.54%, dk256 +30.87% ✓. Seed-level intervals about [+16.8, +26.5]% and [+27.9, +33.9]%. Far past +8%.

**L3 (suffix NLL): claim true, test missing.** Harness computes only within-arm full−alt CIs. I computed the between-arm paired doc difference by hand from run JSONs:
- A1 − FPGDN, seed-averaged, 16 docs: **−0.0206 nats, 95% t-CI [−0.033, −0.008]**, 13/16 docs favour A1.
- One doc (index 6) carries 24% of effect. Without it: −0.0166, still negative.
- "Only arm whose CI excludes 0" is false per seed: FPGDN s0 excludes 0.

**Confounds:**
- **dk256**: H 4→1, so active coords 32→8 and decay timescales 4→1. Not a clean d_k test. dk64 is the clean arm; kill stands on it alone.
- **A1_shift tests more than conv4→shift.** `tshift(xn)` feeds wq/wk/wv *and* wa/wb/wg (decay, β, out-gate). Selftest tensor diff (`conv.w` only) cannot see this.
- **LR confound on leave-one-out.** A1_shift ran at 8e-3, 2× A1's 4e-3. At 300 steps A1_shift (2.0172) beats A1 (2.0301); at 8000 steps it ends 11% worse. Sweep rank-inverts; report caveat does not flag it.
- **Wave 4 single seed.** "Lands exactly on FPGDN" (+0.14%) sits inside FPGDN seed SD (1.9%).

`★ Insight ─────────────────────────────────────`
300-step LR picks reward fast early descent. A1_shift's 2× LR may win at 300 steps and hurt at 8000. So the 11% loss mixes "no conv4" with "wrong LR for long horizon". One A1_shift run at 4e-3 separates them.
`─────────────────────────────────────────────────`

## 3. Branch A and PK-DN

**Branch A: supported, not decisive.**
- For: A1_shift s0 suffix gain collapses to −0.0013 (A1 s0: −0.0289); A1_swiglu keeps about −0.020. Fable's launch condition ("A1_shift loses most of suffix gain") is met.
- Against "decisive": one seed, 2× LR, shift also moves gate inputs, FPGDN-side handicap not isolated (report §5 admits).
- Astra's objection holds: A1 and FPGDN share the same float gated-delta recurrence. Win is in key/query wiring (lag-1 key tap via `conv_init`), not "recurrence".
- Right next test is still fable's A-1: lag 0 vs lag 1 vs multi-lag {1,1,2,4}. It tests the mechanism directly. Add A1_shift@4e-3 and 2 more seeds first.

**PK-DN mega-state retirement:** justified for *hard top-8 as sole LM address* at 4.2M params / 32M tokens. Not justified as "sparse keys dead for LM". Sidecar/residual form (fable A-2) untested.

## Fixes before commit

Code (`tools/bench_m11b_a1_sparse_lm.py`):
1. `report()`: add between-arm paired doc bootstrap for L3 (A1 vs FPGDN, dk64, dk256).
2. `report()`: non-zero exit, or explicit `GATES: L1=PASS L2=KILL` line distinct from "REPORT OK".
3. Validate sweep JSONs (`steps`, arm, lr in grid); fail when picked LR on tested edge.
4. Write tool SHA + corpus SHA prefixes into every run and sweep JSON; `report()` checks they agree.
5. `verify_manifest`: cross-check ckpt SHAs against run JSONs; scan for home paths.
6. `m11b_main.sh`: fail driver on lane failure.

Report (`docs/plans/m11b-a1-deconfound-sparse-lm-report.md`):
7. L3: replace "only arm excluding 0" and "5.6× FPGDN" with between-arm CI. Note the dominant doc.
8. Leave-one-out: state single seed, 2× LR, 300-step rank inversion. Downgrade "conv4 dominant driver" to "leading candidate".
9. A1_shift: state it also shifts decay/β/gate inputs.
10. Drop "lands exactly on FPGDN".
11. dk256: state H=1 confound; base L2 kill on dk64.
12. Scope the PK-DN conclusion to hard top-8 sole-address at this scale.
13. State that seeds share train windows; causality tested at init only.

Skipped: SHA-256/size recomputation (no shell), `summary.json` field-by-field read, m5b/m9 model code, FPTF sweep provenance. Risk: manifest "0 mismatches" rests on harness's own log — run `--verify-manifest` yourself before commit. My L3 CI is hand-arithmetic t-interval, not bootstrap; rerun in harness.
