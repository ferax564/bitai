# Qwen3.6 Golden Teacher Handoff

Extract this bundle at the BitAi repository root. Run this on a machine that can load `Qwen/Qwen3.6-35B-A3B` with the official Transformers wrapper.

```bash
python3 -m pip install -U torch transformers accelerate numpy tokenizers

python3 tools/qwen_dump_golden_teacher.py \
  --model Qwen/Qwen3.6-35B-A3B \
  --prompt-ids-dir docs/plans/qwen3.6-golden-prompt-ids \
  --out-dir golden/qwen3.6-official \
  --topk 1024 \
  --dump-traces \
  --dtype bfloat16 \
  --device-map auto

python3 tools/qwen_cache_parity.py \
  --model Qwen/Qwen3.6-35B-A3B \
  --prompt-ids-dir docs/plans/qwen3.6-golden-prompt-ids \
  --all-cases \
  --modes full,chunked,decode \
  --check hidden,last_logits,routes \
  --chunk-size 8 \
  --tolerance 1e-3 \
  --out docs/plans/qwen3.6-official-cache-parity.json \
  --enforce
```

Return this directory to the BitAi machine:

```bash
tar -czf qwen3.6-official-golden-return.tar.gz \
  golden/qwen3.6-official \
  docs/plans/qwen3.6-official-cache-parity.json
```

Then run locally:

```bash
python3 tools/qwen_import_golden_return.py \
  --archive qwen3.6-official-golden-return.tar.gz
```

Run the local import command from the full BitAi checkout, not from a standalone
minimal extraction. The importer compares the returned teacher against the
local Unsloth MLX q4 path and needs the existing local sparse/runtime tools.
After a successful import it also regenerates
`docs/plans/qwen3.6-current-plain-status.json` and
`docs/plans/qwen3.6-goal-gap-audit.json`, so the objective-level audit reflects
the returned teacher gate result.

For the default archive name, the importer checks the repo root, Downloads, and
Desktop, and refuses to continue if multiple copies are found.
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
The bundle also includes the current block-sparse probe plan and dry-run
estimate so status regeneration preserves the fail-closed
`exact_runtime_only_now` gate.
It also includes the latest exact-runtime invariant smoke so local status
regeneration can keep proving that exact mode executes all selected top-8
experts while the teacher gate is still closed.
It also includes `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`,
the full 40-layer local sparse-fidelity artifact with passing
`exact_topk_invariant` rows. The local importer uses that artifact by default
when rebuilding `docs/plans/qwen3.6-current-plain-status.json`.
It also includes `docs/plans/qwen3.6-project-status.md` as the compact
read-first status and document index for the current local project state.
It also includes `docs/plans/qwen3.6-current-assessment-2026-07-03.md`,
`docs/plans/qwen3.6-current-plain-status.json`,
`docs/plans/qwen3.6-thinking-map-current.md`, and
`docs/plans/qwen3.6-goal-gap-audit.json` so the external teacher operator can
see the current project state: exact low-RSS sparse runtime and prompt-local
route/circuit evidence work locally, but compression/pruning remains blocked
until the returned teacher passes the local golden-sanity and source-vs-golden
gates.
It also includes `docs/plans/qwen3.6-current-circuit-ledger.json`, which is
required by the local importer when it rebuilds the current status artifact.
It also includes `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json`,
which keeps the 35/35 exact cache-policy matrix visible in regenerated local
status and goal-gap audit artifacts.
It also includes
`docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json`, which
keeps the matrix-backed `--auto-cache-policy` parser smoke visible in
regenerated local status and goal-gap audit artifacts.
It also includes
`docs/plans/qwen3.6-matrix-extension-policy-consistency.json`, which records
that `auto_profile_extension_32tok` is an exact auto-extension wrapper while
the matrix-backed cache selector remains q4-only.
It also includes
`docs/plans/qwen3.6-matrix-auto-cache-policy-runtime-smoke-summary.json`, which
keeps the real matrix-backed known/unknown prompt runtime smokes visible in
regenerated local status and goal-gap audit artifacts.
It also includes
`docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json`,
which keeps the combined `--auto-cache-policy --auto-extension-profile-gate`
exact runtime smoke visible in regenerated local status and goal-gap audit
artifacts.
It also includes
`docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`,
which keeps the exact lowbit qlinear cache evidence visible in regenerated
local status: token IDs and route IDs match across four local-source cases, all
rows stay under 8 GiB, and this remains runtime-cache evidence rather than
compression approval.
It also includes the current-status dependency artifacts used by the importer:
benchmark prompts and seven-prompt benchmark summary, candidate/action gate,
extension profile gate, native MoE-layer guard, prompt-behavior readout, q4
native-stage probe, and last-token route-overlap summary.
It also includes
`docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json`, which keeps
the raw arithmetic source-quality control visible in regenerated status: exact
sparse preserves the local source, but the local source still prefers `5` over
`4` until a trusted teacher proves otherwise.
It also includes `docs/plans/qwen3.6-stale-ablation-metadata-audit.json` and
`tools/qwen_stale_ablation_metadata_audit.py`, which quarantine legacy ablation
artifacts that predate the current `compression_candidate` metadata fix.
The local importer preflights that quarantine artifact before accepting a
returned teacher archive and passes it through current-status plus goal-gap
audit regeneration.

Required returned files include `final_logits_top1024.*`, `final_hidden_last.npy`, `per_layer_last_hidden_norms.npy`, `per_layer_router_top8.npy`, `per_layer_router_weights.npy`, copied prompt arrays, `forward_input_ids.json`, `manifest.json`, and `docs/plans/qwen3.6-official-cache-parity.json`.
`manifest.json` must report `model: Qwen/Qwen3.6-35B-A3B`; the local sanity checker rejects other teacher dumps.
Golden sanity and source-vs-golden comparison must cover the full 10-case prompt set; partial teacher artifacts keep the compression gate closed.
The cache-parity JSON must report `prompt_ids_dir: docs/plans/qwen3.6-golden-prompt-ids`, `case_index: "all"`, `case_count: 10`, and 10 passing embedded case rows indexed 0 through 9; the local gate rejects single-prompt, duplicated, truncated, failing, or stale parity artifacts.
