# Qwen3.6 Freeze Gate Audit

Date: 2026-07-01

This records what is intentionally frozen while the official golden teacher is
missing. The purpose is to avoid preserving or compressing an untrusted local
source path.

## Current Gate

- status: `WAITING_FOR_GOLDEN_TEACHER`
- compression allowed: `false`
- static pack generation: `frozen`
- trusted golden directory: `golden/qwen3.6-official`
- local source label: `LOCAL_SOURCE_OK_UNTRUSTED`
- exact sparse label: `SPARSE_OK_AGAINST_LOCAL_SOURCE`

The local source and exact sparse paths are useful for mechanics, but they are
not accepted as the teacher until `tools/qwen_compare_source_to_golden.py
--enforce` passes against an official-runtime dump.
Golden sanity and source-vs-golden artifacts must match the selected
`--local-dir` and `--golden-dir`; stale artifacts from another snapshot keep
the gate closed. They must also cover all 10 golden prompts; partial official
dumps or partial source comparisons keep the gate closed.
Official cache parity must match `docs/plans/qwen3.6-golden-prompt-ids`,
`case_index: "all"`, `case_count: 10`, and 10 passing embedded case rows
indexed 0 through 9; single-prompt, duplicated, truncated, failing, or stale
parity artifacts keep the gate closed.

## Blocked By Default

These tools must not produce accepted compression artifacts while the gate is
closed:

- `tools/qwen_mlx_extract_routed_pack.py`: static routed-pack extraction; bypass
  only with `--allow-untrusted-local-mechanics`.
- `tools/qwen_sparse_fidelity_check.py`: finite prompt-cache, dropped missing
  experts, or `--missing-min-weight > 0`; bypass only with
  `--allow-untrusted-compression`.
- `tools/qwen_layer3_logits_probe.py`: finite prompt-cache, dropped missing
  experts, routed-layer skipping, or `--missing-min-weight > 0`; bypass only
  with `--allow-untrusted-compression`.
- `tools/qwen_sparse_cached_generate.py`: cached sparse generation without
  `--load-missing-experts`; bypass only with `--allow-untrusted-compression`.
- `tools/qwen_sparse_decode_cache_parity.py`: sparse decode parity without
  `--load-missing-experts`; bypass only with `--allow-untrusted-compression`.
- `tools/qwen_sparse_prefix_trace.py`: dropped or approximate experts; bypass
  only with `--allow-untrusted-compression`.
- `tools/qwen_sparse_prefix_route_plan.py` and
  `tools/qwen_prompt_plan_repair.py`: sparse-derived keep-set plans.
- `tools/qwen_decode_cache_estimate.py`: decode-cache estimates with
  `--missing-min-weight > 0`; bypass only with
  `--allow-untrusted-compression`.
- `tools/qwen_mlx_seed_plan.py`, `tools/qwen_prompt_route_plan.py`, and
  `tools/qwen_true_prefix_route_plan.py`: fixed static-K keep-set plans.

Any bypass output is a local mechanics artifact, not a compression result.

## Still Allowed

These are allowed because they do not claim compression quality:

- official golden dump preparation, import, sanity checking, and source compare
- exact source-top8 or exact source-fallback sparse mechanics
- prompt route replay and prompt-local exact route plans
- cache parity checks for full prefill, chunked prefill, and token decode
- source-drop circuit ablations, labeled as interpretability-only
- docs-only exact-cache route analysis, tensor inventory, and wrapper inspection

Accepted exact sparse mode still means every selected top-8 routed expert is
present or loaded exactly on demand. Missing selected experts are not dropped.

## Opening The Gate

Compression resumes only after this sequence exits cleanly:

```bash
python3 tools/qwen_import_golden_return.py \
  --archive qwen3.6-official-golden-return.tar.gz
```

For the default archive name, the importer checks the repo root, Downloads, and
Desktop, and refuses to continue if multiple copies are found.
It also rejects returned archives containing files outside
`golden/qwen3.6-official` and `docs/plans/qwen3.6-official-cache-parity.json`.
It writes approved regular files directly instead of using bulk tar extraction.
It refuses to replace existing imported golden/cache-parity targets unless
`--overwrite` is passed.

## Status Meanings

- `WAITING_FOR_GOLDEN_TEACHER`: import an official golden dump.
- `WAITING_FOR_GOLDEN_SANITY`: run the golden teacher sanity check.
- `GOLDEN_SANITY_FAILED`: fix the official golden teacher dump.
- `WAITING_FOR_SOURCE_TO_GOLDEN_COMPARE`: run the local source comparison.
- `WAITING_FOR_OFFICIAL_CACHE_PARITY`: run official full/chunked/decode cache parity.
- `SOURCE_TO_GOLDEN_FAILED`: fix the local source wrapper or tensor path.
- `OFFICIAL_CACHE_PARITY_FAILED`: fix the official cache-state path or runtime.
- `SOURCE_OK_SPARSE_FAIL`: source matches teacher, but exact sparse does not.
- `SOURCE_TEACHER_TRUSTED`: compression may resume under fidelity gates.
