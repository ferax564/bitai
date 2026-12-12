# Qwen3.6 Next Unblock

Date: 2026-07-02

Current gate:

```json
{
  "status": "WAITING_FOR_GOLDEN_TEACHER",
  "compression_allowed": false,
  "golden_present": false,
  "source_vs_golden_present": false,
  "sparse_fidelity_exact_topk_ok": true,
  "next_step": "import_official_or_native_golden"
}
```

Local search did not find `qwen3.6-official-golden-return.tar.gz` or
`golden/qwen3.6-official/manifest.json` under the repo, Downloads, or Desktop.
`docs/plans/qwen3.6-current-plain-status.json` records those archive candidate
paths under `compression_gate.returned_archive`.

Run this after the official-runtime dump is returned:

```bash
python3 tools/qwen_import_golden_return.py \
  --archive qwen3.6-official-golden-return.tar.gz
```

For the default archive name, the importer checks the repo root, Downloads, and
Desktop, and refuses to continue if multiple copies are found.
The importer must be run from the full BitAi checkout, not from a minimal
handoff extraction; it now preflights required local sparse-runtime files plus
the current fidelity, block-sparse probe, q4 native-stage, prompt-behavior,
arithmetic source-quality control,
candidate/action-gate, extension-gate, benchmark, route-overlap, thinking-map,
runtime-invariant, native MoE-layer gate, standard runtime matrix coverage,
matrix-backed selector smoke, matrix extension-policy consistency audit,
matrix-backed runtime smoke summary, combined auto-cache/extension runtime
smoke summary, lowbit qlinear cache summary, stale-ablation quarantine audit, current
circuit-ledger, and readiness artifacts before writing imported teacher
outputs.
It also rejects returned archives containing files outside
`golden/qwen3.6-official` and `docs/plans/qwen3.6-official-cache-parity.json`.
It stages the archive in a temporary directory, validates paths and required
files there, runs golden-sanity, source-vs-golden, official cache-parity, and
compression-gate checks against the staged files, then copies only the two
approved import targets into the repo.
If `--overwrite` is used and the final copy fails, it restores the previous
teacher/cache-parity targets from a temporary backup.
It refuses to replace existing imported golden/cache-parity targets unless
`--overwrite` is passed.

Native MLX is also tracked as a teacher candidate for the already-quantized
Unsloth MLX checkpoint:

```text
plan: docs/plans/qwen3.6-mlx-runtime-teacher-plan.md
smoke: docs/plans/qwen3.6-mlx-runtime-smoke-tempvenv-1tok.json
result: RSS_LIMIT at 10,868,162,560 bytes against the 8 GiB guard
```

That means native `mlx_lm` is not currently an in-budget local teacher runtime
on this machine. The active local MLX-checkpoint path remains manual exact
source-q4 execution from the existing MLX tensors, with exact top-8 source
fallback and no dropped experts. This path is useful for sparse runtime
mechanics, but it is still `LOCAL_SOURCE_OK_UNTRUSTED` until matched against a
native MLX or official teacher artifact.

Until an official/native teacher import exits 0, new static packs and
approximate compression runs stay frozen. Exact source-fallback mechanics and
docs-only analysis remain allowed.

The current local exact sparse-fidelity artifact is
`docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`. It passes
against the local untrusted plain-RMSNorm source with
`sparse_fidelity_exact_topk_ok=true`, selected/exact routed slots of 1,600/1,600
for France, 1,280/1,280 for fox, and 1,920/1,920 for arithmetic, with zero
missing/skipped selected experts. This proves the exact sparse runtime
mechanics, not teacher trust or compression.

Current local runtime milestones while the teacher gate is closed:

- native q4 exact runtime is wired and remains exact-only evidence
- the 7-prompt 32-token benchmark passes under the 8 GiB guard
- the exact hot-missing extension cache is profile-gated, exact-only, and not
  compression
- the native MoE layer entrypoint exists, but longer checks still favor the
  per-expert native q4 path, so `--native-moe-layer` stays experimental and off
  by default

Allowed local runtime work while the teacher gate is closed:

- improve the exact native q4 data/kernel path when a measured run proves the
  change helps
- continue using `--profile-native-breakdown`, which now derives native MoE
  layer calls, native expert calls, native compute time, q4 load time, loaded
  expert-slot counts, source/pack loaded bytes, and an estimated Python/native
  overhead bucket from the existing exact path
- run the standardized exact sparse benchmark matrix for longer 32-token traces
  under `--max-rss-gb 8`
- use `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json` before
  launching more runtime sweeps; it currently shows all 35/35 standard policy
  cells covered by exact artifacts and recommends `exact_lru_512_32tok` as the
  aggregate generic exact-policy default
- use `tools/qwen_sparse_cached_generate.py --auto-cache-policy` for the
  matrix-backed q4-cache selector; `auto_profile_extension_32tok` is a measured
  wrapper cell, so extension-pack behavior still requires the separate
  `--auto-extension-profile-gate` path
- combined `--auto-cache-policy --auto-extension-profile-gate` has passing
  one-token exact smokes for enabled, disabled, and unknown/default branches in
  `docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json`,
  including a single `--benchmark-file` run over those branches; keep it
  exact-only while the teacher gate is closed
- build exact hotspot cache-extension packs from route profiles only if they
  are labeled runtime-cache artifacts and preserve no-dropped-top-8 semantics

Still disallowed until the teacher gate passes: missing-expert skipping,
low-rank replacement, block-sparse replacement, finite prompt-cache dropping,
and new K224/K256-style static compression packs.

The returned official cache-parity artifact must be
`docs/plans/qwen3.6-official-cache-parity.json` from
`tools/qwen_cache_parity.py --all-cases`. The gate requires
`case_index: "all"`, `case_count: 10`, and passing embedded rows indexed
0 through 9.

Current handoff bundle for the external teacher machine:

```text
docs/plans/qwen3.6-golden-teacher-handoff.tar.gz
bytes: 258148
sha256: ffe8bb2ae6361a058ca8c5b18ba8b4f54af37720e33284417c130958047f1e10
```

Verify the recorded bundle metadata without writing it into the archived status
file:

```bash
python3 tools/qwen_current_status.py \
  --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json \
  --out /tmp/qwen-readiness-check.json
```
