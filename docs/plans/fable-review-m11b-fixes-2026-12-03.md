## M11b re-audit (read-only; no edits, no compute)

**Verdict: STILL HOLD.** Code and evidence fixes all landed. Two documentation items from Astra fix 7 remain open. Hash-level integrity is unverified by me (no shell).

### 1. Prior blockers

| Item | Status | Evidence |
|---|---|---|
| Paired between-arm L3 (`rolling-256` + `reset@768`, per-seed + pooled) | Closed | `between_arm` in [summary.json](results/m11b_a1_sparse_lm/summary.json) with `max_doc_idx` / `max_doc_share` / `mean_excluding_max_doc`; §D3 in [report_tables.md](results/m11b_a1_sparse_lm/report_tables.md); report §6 |
| `report()` certification hardening | Closed | [tool](tools/bench_m11b_a1_sparse_lm.py): full selftest validation, 5 `M9_SHA` prefixes incl. `train 429cfbfdf1ca4117` (matches [selftest.json](results/m11b_a1_sparse_lm/selftest.json)), sweep grid/extension/edge checks, Wave-5 recomputation, exact run set, metric recomputation, unrounded gates, `evidence_valid` vs `scientific_gates`, `--require-pass` → exit 3 |
| Manifest + provenance | Closed | `os.walk`, root-manifest-only exclusion, canonical paths, `TOOL` path+hash, `ORIG_*` digests, 6 `imported_modules`, ckpt index reconcile, leak scan; 10 `expect_fail` + 1 `--require-pass` = 11 cases |
| Driver | Closed | [m11b_main.sh](results/m11b_a1_sparse_lm/logs/m11b_main.sh): fresh-run guard `exit 9`, lane failure → `fin 12`, wave5 → `fin 13`, report → `fin 20+rc`, manifest strictly after report |
| Report prose scoping | Closed | [report](docs/plans/m11b-a1-deconfound-sparse-lm-report.md): dk256 `H=1`, four Wave-4 caveats, window overlap, init-only causality, doc-6 share 24.5%, ckpt bytes not committed; `5.6×` / "lands exactly" gone; "only arm" survives only in scoped form |
| Fable 4 (tool + corpus SHA in run/sweep JSONs) | Closed by substitution | Stamping exists for future runs (tool lines 290–393). Frozen raw files stay unstamped; bound through manifest `original_executed_provenance` instead. Correct trade: restamping would mutate raw evidence |
| Astra 7: narrative ↔ tables | **Open** | See blocker 1 |
| Astra 7: front-door status | **Open** | See blocker 2 |

Fable 13/13 closed. Astra 6/7 closed.

`★ Insight ─────────────────────────────────────`
- Splitting `evidence_valid` from `scientific_gates` matters here: L2 = KILL is a valid result. Driver rightly omits `--require-pass`, so a clean KILL still exits 0 while broken evidence exits 2.
- Regression cases copy the frozen package to a temp dir, mutate one thing, and assert rejection. That tests the validator against real artifacts, not synthetic fixtures.
`─────────────────────────────────────────────────`

### 2. Raw evidence

- 94 files on disk = 93 manifest entries + `manifest.json`: 16 runs, 42 sweeps, 30 logs, `selftest.json`, `wave5_decision.json`, `selftest_repro`, 2 derived. 0 `.pt`. 0 home-path hits.
- 16/16 `ckpt_sha256` in `runs/*.json` match manifest `checkpoints_not_committed` exactly (compared all).
- `reporting_tool_sha256` in summary = manifest `tool.sha256` (`b1ae053e…`); original digests `2b31ef20…` / `37e152af…` consistent in both.
- Raw VM logs look untouched: [report.log](results/m11b_a1_sparse_lm/logs/report.log) still in old format (`REPORT OK`), [timeline.txt](results/m11b_a1_sparse_lm/logs/timeline.txt) all rc=0.
- **Not verified:** SHA-256 and byte sizes of the 93 files, hidden files (Glob cannot see them), and actual execution of `--report`, `--verify-manifest`, `--self-test-report`.

### 3. Remaining blockers

1. **Report secondary numbers drift from regenerated tables** (third decimal; headline gate numbers match). Examples, report → tables:
   - dk256 vs dk64 CI `[+6.999, +8.368]` → `[+6.998, +8.370]`
   - dk64 vs FPGDN `+8.996 [+8.329, +9.676]` → `+8.997 [+8.333, +9.678]`
   - dk256 vs FPGDN `+17.356 [+16.325, +18.473]` → `+17.357 [+16.329, +18.472]`
   - A1 vs FPTF CI `[−11.608, −9.512]` → `[−11.606, −9.509]`
   - also FPGDN vs FPTF, A1_shift vs A1/FPGDN, swiglu vs A1, ogate vs A1/FPGDN.
   Fix: copy §C values from `report_tables.md` into the report. No conclusion changes.
2. **[STATUS.md](STATUS.md) line 9 still says M11b "ACTIVE on cloud VM", "preliminary Seed-0 snapshot only"**; line 24 still conditional ("Retired if M11b Seeds 1–2 confirm"). Update to final L1 PASS / L2 KILL / L3 REPORTED.
3. **Run locally before commit** and paste output: `--report`, `--manifest`, `--verify-manifest`, `--self-test-report`. Expect `EVIDENCE_VALID=true`, `MANIFEST VERIFIED OK … 93 files`, `11/11 negative cases rejected`.

Minor, non-blocking: current driver writes `logs/wave5.out`; frozen package has only `wave5.err` (original driver differed). Fresh rerun would yield 94 files, not 93. One line in report repro section covers it.

Hold lifts once 1–2 are text-synced and 3 prints clean. No new compute needed.

Skipped: hash/byte recomputation, hidden-file check, running any tool command, tool lines 100–440 beyond grep. Risk: "manifest matches disk" rests on file names and ckpt digests only, so blocker 3 is the real integrity proof.
