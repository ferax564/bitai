# Changelog

## 2026-07-17

### Constrained Prefill Measurement and Under-8-GB SOTA Audit

- Added a direct `--prefill-only` path that measures a fresh KV-cache prompt
  through first-token argmax without MLX-LM's decode lookahead; deterministic
  random-token prompts and an independent prefill target are supported.
- The CLI now defaults to a zero-byte expert cache, 64-token prefill chunks,
  no warmup, 5 GiB post-run memory thresholds, and no throughput target. The
  4,000 MiB / one-warmup / 10 token/s configuration is an explicit high-memory
  opt-in. The retained
  five-token gate matched the saved first token and complete top-8 route at
  2.80 GiB peak Metal allocation and 2.50 GiB peak RSS.
- A cacheless 65-token diagnostic measured 3.93 prompt token/s, 3.18 GiB peak
  Metal allocation, and 4.22 GiB peak RSS. Source-row ingestion consumed 14.28
  of 16.53 seconds.
- Rejected both a full-layer slab and selective contiguous-range batching: they
  preserved the first token and route hash but reached only 2.25 and 2.18
  prompt token/s. The slab also reached 6.37 GiB RSS, outside the constrained
  5 GiB acceptance envelope. Neither candidate remains in the runtime.
- Reframed the SOTA comparison around project-hosted 4-bit models below 8 GB on
  the same 14-GPU-core M3 Pro. BitAi's 7.86 GiB / 8.44 GB peak RSS is outside a
  strict 8 GB budget. Its 22.51 token/s narrow decode result is 87.9% of
  Qwen3.5-9B, 52.4% of Qwen3.5-4B, and 54.4% of Gemma-4-E4B at their published
  4k TG points; protocols remain different and no quality advantage is claimed.

## 2026-07-16

### Qwen3.6 Selected-Expert MLX Runtime

- Added `tools/qwen_mlx_sparse_generate.py`, which keeps the embedding,
  mixers, routers, shared experts, and language-model head in MLX while paging
  only selected routed-expert q4 rows from the existing safetensor shards.
- The routed top-8 path stacks only the unique selected source-q4 experts and executes
  all three projections with Metal `gather_qmm`; it never materializes a full
  256-expert tensor and never drops a selected expert.
- Promoting the checkpoint's BF16 scale values and activations to float32
  reproduces the saved eight-token local-source greedy prefix while remaining
  above the throughput target.
- Three clean default runs on the M3 Pro measured median warm-resident decode
  throughput of 22.51 token/s and median warm-request throughput including
  prefill of 11.85 token/s. All runs produced the same 8 / 8 local-reference
  token IDs and route hash, had zero measured expert-cache misses, and stayed
  below 6.26 GiB peak MLX Metal allocation. This validates saved-prefix token
  parity, stable within-MLX routing, and a complete top-8 source path, not
  cross-runtime route parity, bit-exact logits, or hidden states.
- The measurement is resident steady state after one prompt-specific
  eight-token cache fill. Cold fill took 10.85-13.37 seconds, and no 10 token/s
  claim is made for unseen routes that still require source page-in.
- Added optional dependencies with pinned MLX versions in
  `requirements-mlx.txt` and recorded the benchmark in
  `docs/plans/qwen3.6-m3pro-mlx-sparse-10tps.json` with all three normalized raw
  process outputs and their SHA-256 hashes.

### Qwen3.6 Apple-Silicon Expert Throughput

- Execute eligible multi-expert groups from the routed top-8 through a
  persistent, logical-core-capped native q4 pool on Apple Silicon (eight
  workers on the tested M3 Pro), then reduce their outputs in the original
  route order; singleton groups remain sequential.
- Keep `BITAI_Q4_EXPERT_WORKERS=1` as the exact sequential control and report
  the active worker count plus parallel MoE calls in runtime telemetry.
- Route eligible resident packed-cache groups through the same ordered pool
  instead of evaluating each cached expert immediately on the Python thread.
- Cache and ad-hoc-sign the source-keyed native q4 dynamic library across
  processes, avoiding repeated compilation and signing on every launch while
  still verifying the cached signature before loading it.
- The self-test now proves the parallel and sequential weighted expert outputs
  are bit-identical.
- A same-process 1/8/8/1-worker ABBA on this M3 Pro measured median end-to-end
  throughput at 0.2514 versus 0.3778 token/s (1.503x, +50.30%) with identical
  token IDs, route hash, and 4,160 / 4,160 exact selected expert executions.
- A one-versus-eight-worker persistent-suite packed-cache smoke generated
  `Paris` with the same score and route timeline, executed all 1,920 / 1,920
  selected slots, and recorded 346 parallel MoE calls under the 8 GiB RSS
  guard.
- Recorded the benchmark in
  `docs/plans/qwen3.6-m3pro-persistent-expert-pool-abba.json`.

### Qwen3.6 Exact Source I/O

- Reused safetensors file handles across all source-expert row loads in one
  sparse MoE layer call instead of reopening the same shard for every tensor
  row.
- Two alternating one-token A/B pairs preserved the generated token and all
  640 / 640 selected expert slots while reducing measured source-load time by
  about 40% on average; wall time averaged about 5.6% lower but remained noisy.
- Added `source_handle_opens` to q4 I/O telemetry and a shared-handle self-test.

### Qwen3.6 Persistent Cache Suite Binding

- Replaced the optional positional tail of `cached_generate.run()` with keyword
  arguments so later signature additions cannot silently disable native low-bit
  execution or misroute `--native-lowbit-head` again.
- Added a fail-closed invariant when a low-bit cache budget is configured but
  native low-bit execution is disabled.
- The repaired raw-France suite smoke used all 310 resident low-bit tensors,
  generated `Paris`, executed 1,920 / 1,920 selected expert slots exactly, and
  peaked at 2,600,075,264 bytes RSS.
- Recorded the measurements in
  `docs/plans/qwen3.6-shared-source-handles-and-suite-binding-smoke.json`.

## 2026-07-03

### Qwen3.6 Project Status Organization

- Added `docs/plans/qwen3.6-project-status.md` as the read-first status and
  document index for the Qwen3.6 sparse-compute branch.
- Updated the current assessment and working-path ledger to point at that
  status page and record the verified local MLX q4 snapshot plus exact runtime
  invariant smoke numbers.
- Added a README pointer to the Qwen3.6 branch so the top-level project status
  reflects the current sparse-runtime/compression gate.
- Added the read-first status page to the external-teacher handoff contract and
  refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  258,148 bytes and SHA-256 is
  `ffe8bb2ae6361a058ca8c5b18ba8b4f54af37720e33284417c130958047f1e10`.
- Compression remains closed: `WAITING_FOR_GOLDEN_TEACHER`,
  `compression_allowed=false`, and accepted pruning/replacement/skipping stays
  blocked until the returned teacher archive is imported and passes the gates.

### Qwen3.6 Local MLX Snapshot Proof

- `tools/qwen_current_status.py` now verifies the local Unsloth MLX q4
  snapshot with required files, Qwen3.6 MoE shape, q4 affine quantization,
  safetensor shard count, and weight-map metadata.
- `tools/qwen_goal_gap_audit.py` now requires that snapshot verifier before
  marking the "start from Unsloth quantized MLX" requirement achieved.
- Regenerated `docs/plans/qwen3.6-current-plain-status.json` and
  `docs/plans/qwen3.6-goal-gap-audit.json`.

### Qwen3.6 Matrix-Readout Audit Tightening

- `tools/qwen_goal_gap_audit.py` now requires the parsed
  `prompt_behavior_readout` status to pass before marking matrix understanding
  achieved.
- The same audit now requires the candidate action gate plus exact-runtime-only
  block-sparse probe queue before marking compression experiments
  `prepared_but_blocked`.
- DS4-style sparse-runner and under-8GB runtime claims now require the
  `exact_runtime_invariant_smoke` status to pass, so all selected top-8 experts
  must be executed with zero missing/skipped slots.
- Regenerated `docs/plans/qwen3.6-goal-gap-audit.json`; the only remaining
  open items are still trusted teacher import, accepted compression/pruning,
  and final goal completion.

### Qwen3.6 Golden Return Staged Import

- `tools/qwen_import_golden_return.py` now extracts returned teacher archives
  into a temporary staging directory before copying the approved
  `golden/qwen3.6-official` and cache-parity targets into the repo.
- Golden-sanity, source-vs-golden, official cache-parity, and compression-gate
  checks now run against the staged files first; failed validation leaves
  existing repo teacher artifacts untouched.
- `--overwrite` now backs up existing teacher/cache-parity targets during the
  final copy and restores them if that copy fails.
- This keeps unsafe paths and archives missing required files from touching the
  worktree.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  257,202 bytes and SHA-256 is
  `bd94eb5e6fbe68c352d3c445de417a013766d2811573fbb6fd019e24938d440d`.
- Validation:
  - `python3 tools/qwen_import_golden_return.py --self-test`
  - `python3 -m py_compile tools/qwen_import_golden_return.py tools/qwen_current_status.py`

### Qwen3.6 Handoff AppleDouble Guard

- `tools/qwen_current_status.py --golden-teacher-readiness` now rejects
  handoff tarballs containing macOS AppleDouble `._*` entries.
- `--golden-teacher-readiness` remains opt-in so
  `docs/plans/qwen3.6-current-plain-status.json` can stay inside the handoff
  tarball without recursively embedding that tarball's own SHA-256.
- Rebuilt `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` with
  `COPYFILE_DISABLE=1 tar --disable-copyfile`; new size is 257,202 bytes and
  SHA-256 is
  `bd94eb5e6fbe68c352d3c445de417a013766d2811573fbb6fd019e24938d440d`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-appledouble-before.json`

### Qwen3.6 Handoff Current-Status Dependency Coverage

- Expanded `tools/qwen_current_status.py --golden-teacher-readiness` required
  handoff members to cover the remaining default status/importer dependency
  artifacts:
  - benchmark prompts and seven-prompt benchmark summary
  - current candidate action gate
  - extension profile gate
  - native MoE-layer guard
  - prompt-behavior readout
  - q4 native-stage probe
  - last-token route-overlap summary
- `docs/plans/qwen3.6-golden-teacher-readiness.json` now records these under
  `handoff_current_status_dependency_artifacts`.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  253,084 bytes and SHA-256 is
  `73d02fd7518fb287870a212fa333178d623f2ce9a1c84d709fe303dbff5866ea`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-check-now.json`

### Qwen3.6 Lowbit Handoff Metadata

- `docs/plans/qwen3.6-golden-teacher-readiness.json` now names
  `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
  as `handoff_lowbit_linear_cache_summary_artifact`.
- Updated `docs/plans/qwen3.6-golden-teacher-handoff.md` and
  `docs/plans/qwen3.6-next-unblock.md` so the human handoff notes match the
  importer/readiness preflight.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  137,255 bytes and SHA-256 is
  `7b8dee34335461098389918f7ad016c1ba43518e64a66128b9478806a1e8e4fc`.
- Validation:
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-check-now.json`

### Qwen3.6 Golden Return Lowbit Preflight

- `tools/qwen_import_golden_return.py` now preflights
  `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
  and forwards it into `tools/qwen_current_status.py` when rebuilding status
  after a returned teacher import.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  137,166 bytes and SHA-256 is
  `8249eab28a29a7bcba0f33a16376f420b449a173473e5474da5833c8c9aa2d58`.
- Validation:
  - `python3 tools/qwen_import_golden_return.py --self-test`
  - `python3 -m py_compile tools/qwen_import_golden_return.py tools/qwen_current_status.py`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-derived-tools.json`

### Qwen3.6 Handoff Lowbit Summary Coverage

- `tools/qwen_current_status.py --golden-teacher-readiness` now requires
  `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
  in the external teacher handoff bundle.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  137,118 bytes and SHA-256 is
  `70a4f4f8367479f9990349f7f4c0354b0ffc67ff541fff5dfd3b8743ae0fc200`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-derived-tools.json`

### Qwen3.6 Lowbit Linear Cache Status Gate

- `tools/qwen_current_status.py` now surfaces
  `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
  as `lowbit_linear_cache_summary`.
- The gate requires token IDs and route IDs to match, all rows to stay under
  8 GiB, zero lowbit-linear cache evictions, and `compression_candidate=false`.
- `tools/qwen_goal_gap_audit.py` now records this as
  `lowbit_linear_cache_exact_runtime`.
- Regenerated:
  - `docs/plans/qwen3.6-current-plain-status.json`
  - `docs/plans/qwen3.6-goal-gap-audit.json`
  - `docs/plans/qwen3.6-current-assessment-2026-07-03.md`
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  136,069 bytes and SHA-256 is
  `f443aff29821687af946e565fb8a4987896c4bf0388032b728173c0b46ba11ba`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 tools/qwen_goal_gap_audit.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py tools/qwen_goal_gap_audit.py`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-derived-tools.json`

### Qwen3.6 Extension Pack Manifest Guard

- `tools/qwen_current_status.py` now validates the exact hot-missing extension
  pack named by `docs/plans/qwen3.6-extension-pack-profile-gate.json`.
- The status check requires the pack manifest to exist, point back to the
  exact extension-only plan, preserve 151 planned exact source-fallback slots,
  and keep `compression_approved=false`.
- Regenerated:
  - `docs/plans/qwen3.6-current-plain-status.json`
  - `docs/plans/qwen3.6-goal-gap-audit.json`
  - `docs/plans/qwen3.6-current-assessment-2026-07-03.md`
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  134,301 bytes and SHA-256 is
  `877d7e50729b06625fc77d76416b0fb151cbbf981d35c116c92ac37455f18c3c`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py`
  - `python3 tools/qwen_current_status.py --out docs/plans/qwen3.6-current-plain-status.json`
  - `python3 tools/qwen_goal_gap_audit.py --out docs/plans/qwen3.6-goal-gap-audit.json`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-derived-tools.json`
  - compression gate still exits 1 while the trusted teacher is missing.

### Qwen3.6 Handoff Validated-Tool Check

- `tools/qwen_current_status.py --golden-teacher-readiness` now derives tool
  members from `validated_locally_without_loading_35b` and requires those tools
  to exist inside the handoff tarball.
- Current readiness check covers 14 validated tools and 23 total required
  members, with no missing archive entries.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  132,851 bytes and SHA-256 is
  `897ea148829b231dd2266e6e982648bb59f287d648a38c9c953716ff93243179`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-derived-tools.json`
  - `python3 -m py_compile tools/qwen_current_status.py`

### Qwen3.6 Handoff Required-Member Check

- `tools/qwen_current_status.py --golden-teacher-readiness` now verifies the
  handoff tarball contains the required prompt-ID files and external teacher
  helper tools, not only matching byte count and SHA-256.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  132,660 bytes and SHA-256 is
  `089de53b8d8662da24b8f7d0b03611bef67962fce31e7943a3a3214750426c38`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-member-check.json`
  - `python3 -m py_compile tools/qwen_current_status.py`

### Qwen3.6 Handoff Helper Coverage

- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` to include
  helper tools already named in the readiness validation list:
  - `tools/qwen_dump_prompt_ids.py`
  - `tools/qwen_inspect_wrapper.py`
  - `tools/qwen_sparse_cached_generate.py`
- New handoff size is 132,152 bytes and SHA-256 is
  `aa1e9fa42f644e2a36d3e71a5eb75d836af35b8b93f13c2d140f479baa45c228`.
- Validation:
  - `tar -tzf docs/plans/qwen3.6-golden-teacher-handoff.tar.gz | rg 'tools/qwen_(dump_prompt_ids|inspect_wrapper|sparse_cached_generate)\\.py'`
  - opt-in readiness check to `/tmp/qwen-readiness-check.json`

### Qwen3.6 Handoff Bundle Check

- `tools/qwen_current_status.py` now has an opt-in
  `--golden-teacher-readiness` check that verifies the readiness JSON points to
  an existing handoff tarball with matching byte count and SHA-256.
- The check is intentionally opt-in so `docs/plans/qwen3.6-current-plain-status.json`
  can stay inside the handoff tarball without creating a self-referential archive
  hash.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  114,416 bytes and SHA-256 is
  `1f35792ff722542d9cda6e2054ca74982b35fb24f254a6b5e5e4b1578ba2c006`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py`
  - `python3 tools/qwen_current_status.py --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json --out /tmp/qwen-readiness-check.json`

### Qwen3.6 Arithmetic Source-Control Status

- `tools/qwen_current_status.py` now defaults
  `--arithmetic-source-quality` to
  `docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json`.
- `tools/qwen_import_golden_return.py` now preflights and forwards that
  artifact when rebuilding current status after a returned teacher import.
- Regenerated `docs/plans/qwen3.6-current-plain-status.json`; it now records
  the raw arithmetic control as present/pass: local exact sparse preserves the
  local source output, but the local source still ranks `5` over `4`.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  113,816 bytes and SHA-256 is
  `b1043ae94df416a4b0a2133a582cb8eefbe0c960f88dba84ba488a44fdc63133`.
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 tools/qwen_import_golden_return.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py tools/qwen_import_golden_return.py`
  - compression gate still exits 1 while the trusted teacher is missing.

### Qwen3.6 Status Quarantine Surface

- `tools/qwen_current_status.py` now surfaces
  `docs/plans/qwen3.6-stale-ablation-metadata-audit.json` as
  `stale_ablation_metadata_audit`.
- The status field keeps the audit's own `pass=false` when stale legacy
  ablation files remain, and adds `quarantine_active=true` to show those files
  are explicitly barred from compression evidence.
- `tools/qwen_import_golden_return.py` now forwards the same artifact into
  current-status regeneration after a returned teacher import.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  112,671 bytes and SHA-256 is
  `f487475042d588c4980abd73d3ebab5c31451a9bcda00d4dc7b8ec473f607847`.
- Regenerated:
  - `docs/plans/qwen3.6-current-plain-status.json`
  - `docs/plans/qwen3.6-goal-gap-audit.json`
- Validation:
  - `python3 tools/qwen_current_status.py --self-test`
  - `python3 tools/qwen_import_golden_return.py --self-test`
  - `python3 -m py_compile tools/qwen_current_status.py tools/qwen_import_golden_return.py`
  - `python3 tools/qwen_current_status.py --out /tmp/qwen-status-gate-check.json --enforce-compression-gate` exits 1 as expected while the trusted teacher is missing.

### Qwen3.6 Teacher Import Guard Tightened

- `tools/qwen_import_golden_return.py` now requires
  `docs/plans/qwen3.6-stale-ablation-metadata-audit.json` before accepting a
  returned golden-teacher archive and passes it into goal-gap audit
  regeneration.
- Updated the golden-teacher handoff and next-unblock notes to document that
  stale ablation quarantine is part of the protected import state.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
  111,924 bytes and SHA-256 is
  `0e22f04492964cda8cb290eb9afd84f011dc382fe97d8b242f243aafe9807356`.
- Validation:
  - `python3 tools/qwen_import_golden_return.py --self-test`
  - `python3 -m py_compile tools/qwen_import_golden_return.py`
- Compression remains closed: this only protects the teacher-return path from
  reviving legacy false compression-candidate metadata.

### Qwen3.6 Combined Auto-Cache / Extension Runtime Smoke

- Ran three exact one-token local smokes with both automatic runtime selectors
  enabled:
  - `--auto-cache-policy`
  - `--auto-extension-profile-gate`
  - exact `--load-missing-experts`
  - native q4 experts and native lowbit linear cache
- Artifacts:
  - `docs/plans/qwen3.6-combined-auto-cache-extension-raw-france-1tok-rssguard.json`
  - `docs/plans/qwen3.6-combined-auto-cache-extension-raw-fox-1tok-rssguard.json`
  - `docs/plans/qwen3.6-combined-auto-cache-extension-unknown-1tok-rssguard.json`
  - `docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json`
- Result:
  - raw France selected `profile_gated_prefetch512_32tok` and enabled the exact
    extension pack
  - raw fox selected the q4-only fallback `exact_lru_512_32tok` and disabled the
    exact extension pack
  - an unknown prompt selected the aggregate q4-only default
    `exact_lru_512_32tok` and disabled the exact extension pack
  - all rows stayed under the 8 GiB guard, max RSS 3,051,307,008 bytes
  - exact top-8 invariant passed with 4,800/4,800 selected routed expert slots
    executed, zero missing/skipped experts
  - compression gate remains `WAITING_FOR_GOLDEN_TEACHER` with
    `compression_allowed=false`
- `tools/qwen_current_status.py` now surfaces this summary as
  `combined_auto_cache_extension_runtime_smoke`, and
  `tools/qwen_goal_gap_audit.py` marks it achieved-local.
- Added benchmark-mode coverage for the same combined selectors:
  - `tools/qwen_sparse_cached_generate.py` benchmark rows now include
    `cache_policy_selection`
  - prompt file:
    `docs/plans/qwen3.6-combined-auto-cache-extension-benchmark-smoke-prompts.jsonl`
  - benchmark artifact:
    `docs/plans/qwen3.6-combined-auto-cache-extension-benchmark-smoke.json`
  - the benchmark invocation covers extension-enabled, extension-disabled, and
    unknown/default branches in one `--benchmark-file` run
  - all three benchmark rows stayed under 8 GiB at max RSS 3,243,917,312 bytes
    and passed exact top-8 execution with 4,800/4,800 selected routed expert
    slots executed
  - `docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json`
    now embeds that benchmark-mode smoke and requires it to pass
- `tools/qwen_import_golden_return.py` now preflights and forwards
  `docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json`
  when rebuilding status after a teacher return.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` to include the
  combined selector smoke summary and updated importer/docs; new size is
  111,854 bytes and SHA-256 is
  `92223ddb15d8bb918a1b7fd59ee3cf443bf3db61dc036836568af463ffd15718`.

### Qwen3.6 Matrix Extension Policy Consistency

- Added `tools/qwen_matrix_extension_policy_consistency.py` and generated
  `docs/plans/qwen3.6-matrix-extension-policy-consistency.json`.
  - checks the standard runtime matrix, q4-only selector smoke, extension
    profile gate, and seven-prompt auto-extension benchmark against each other
  - records `auto_profile_extension_32tok` as a measured wrapper policy, not a
    standalone q4-cache CLI policy
  - confirms raw fox and arithmetic intentionally fall back to
    `exact_lru_512_32tok` in the q4-only selector while the extension gate
    disables the exact extension pack for those prompts
  - confirms raw France and tool JSON can still use the exact extension profile
    gate separately, without turning that into compression approval
- Updated `tools/qwen_cache_policy_select.py` so fallback explanations now say
  “auto-extension wrapper” and “q4-only selector” rather than implying the
  q4-only selector itself can emit extension-pack behavior.
- `tools/qwen_current_status.py`, `tools/qwen_goal_gap_audit.py`, and
  `tools/qwen_import_golden_return.py` now surface/preflight the consistency
  artifact. Current status still reports `WAITING_FOR_GOLDEN_TEACHER` and
  `compression_allowed=false`.
- Regenerated:
  - `docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json`
  - `docs/plans/qwen3.6-current-plain-status.json`
  - `docs/plans/qwen3.6-goal-gap-audit.json`
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` to include the
  new consistency artifact/tool and updated status docs; new size is 110,136
  bytes and SHA-256 is
  `65db1cc5bf72999367c39a1b5117f99798465d47e416333686dc5dffbd365f92`.

### Qwen3.6 Current Assessment Saved

- Promoted the completed standard cache-policy matrix into the normal status
  path:
  - `tools/qwen_current_status.py` now reports
    `standard_runtime_matrix_coverage` from
    `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; the matrix
    reports `pass=true`, 35/35 cells covered, `compression_approved=false`,
    and `teacher_gate_required_for_compression=true`
  - `tools/qwen_goal_gap_audit.py` now marks
    `standard_runtime_policy_matrix_complete` as achieved-local while keeping
    trusted teacher and accepted compression missing
  - `tools/qwen_import_golden_return.py` now preflights and forwards the
    matrix coverage artifact when rebuilding status after a teacher return
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; it now
    includes the matrix coverage artifact and updated tools
  - `tools/qwen_standard_runtime_matrix_coverage.py` now also records exact
    cache-policy recommendations from the 35-cell matrix: aggregate generic
    default is `exact_lru_512_32tok`, while prompt-specific winners remain
    known-prompt exact policies only
- Updated the executable auto-cache-policy path to use the 35-cell matrix:
  - `tools/qwen_cache_policy_select.py` now accepts
    `qwen_standard_runtime_matrix_coverage` artifacts directly
  - `tools/qwen_sparse_cached_generate.py --auto-cache-policy` now defaults to
    `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json`
  - generated
    `docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json`;
    parser checks pass for all seven standard prompts plus an unknown prompt
  - extension-pack-only winners fall back to the aggregate q4-cache default
    unless the caller also enables the extension profile gate
  - `tools/qwen_current_status.py`, `tools/qwen_goal_gap_audit.py`, and
    `tools/qwen_import_golden_return.py` now surface/preflight that selector
    smoke so teacher-return status rebuilds keep the runtime policy path
    visible
  - ran a real one-token matrix-backed auto-cache smoke:
    `docs/plans/qwen3.6-matrix-auto-cache-policy-raw-france-1tok-rssguard.json`
    generated `The capital of France is Paris`, selected
    `profile_gated_prefetch512_32tok`, stayed under the 8 GiB guard at
    3,408,822,272 bytes RSS, and passed the exact top-8 invariant with
    1,920/1,920 selected routed expert slots executed and zero missing/skipped
    experts
  - ran the unknown-prompt aggregate-default path:
    `docs/plans/qwen3.6-matrix-auto-cache-policy-unknown-1tok-rssguard.json`
    selected `exact_lru_512_32tok`, used no prefetch, stayed under the 8 GiB
    guard at 3,313,041,408 bytes RSS, and passed the exact top-8 invariant
    with 1,280/1,280 selected routed expert slots executed and zero
    missing/skipped experts
  - added
    `docs/plans/qwen3.6-matrix-auto-cache-policy-runtime-smoke-summary.json`
    covering both known-prompt prefetch and unknown-prompt exact-LRU512 runtime
    smokes
  - `tools/qwen_current_status.py`, `tools/qwen_goal_gap_audit.py`, and
    `tools/qwen_import_golden_return.py` now surface/preflight that runtime
    smoke summary as `matrix_auto_cache_policy_runtime_smoke`
- Added `tools/qwen_standard_runtime_matrix_coverage.py` and generated
  `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json`.
  - reads existing exact-runtime artifacts only; no model run
  - initial standard policy coverage was 15/35 cells
  - covered cells were seven auto-profile extension rows, four no-source-cache
    rows, and four 512 MiB profile-gated prefetch rows
- Ran the raw-France 32-token exact-LRU cache rows:
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-raw-france-32tok-cache-policy-compare.json`
  - all rows preserve the no-cache 32-token trajectory, execute 11,840/11,840
    selected routed expert slots exactly, keep zero missing/skipped experts,
    and stay under the 8 GiB guard
  - raw-France wall times: no-cache ~60.04s, exact-LRU256 ~56.06s,
    exact-LRU512 ~54.02s, profile-prefetch512 ~47.96s
  - standard policy coverage is now 17/35 cells; remaining missing cells stay
    explicit in `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json`
- Ran the raw-fox 32-token exact-LRU cache rows:
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-raw-fox-32tok-cache-policy-compare.json`
  - all rows preserve the no-cache 32-token trajectory, execute 11,520/11,520
    selected routed expert slots exactly, keep zero missing/skipped experts,
    and stay under the 8 GiB guard
  - raw-fox wall times: no-cache ~50.90s, exact-LRU256 ~54.89s,
    exact-LRU512 ~47.77s, profile-prefetch512 ~50.39s
  - standard policy coverage is now 19/35 cells
- Ran the raw-arithmetic 32-token exact-LRU cache rows:
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-raw-arithmetic-32tok-cache-policy-compare.json`
  - all rows preserve the known weak local source trajectory, execute
    12,160/12,160 selected routed expert slots exactly, keep zero
    missing/skipped experts, and stay under the 8 GiB guard
  - raw-arithmetic wall times: no-cache ~56.78s, exact-LRU256 ~58.47s,
    exact-LRU512 ~52.81s, profile-prefetch512 ~54.09s
  - standard policy coverage is now 21/35 cells
- Ran the tool-json 32-token exact-LRU cache rows:
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-tool-json-32tok-cache-policy-compare.json`
  - all rows preserve the raw prompt's thinking-text trajectory, execute
    15,040/15,040 selected routed expert slots exactly, keep zero
    missing/skipped experts, and stay under the 8 GiB guard
  - tool-json wall times: no-cache ~71.64s, exact-LRU256 ~69.55s,
    exact-LRU512 ~65.48s, profile-prefetch512 ~66.19s
  - standard policy coverage is now 23/35 cells
- Ran the chat-France instruction 32-token exact-cache rows:
  - no-cache artifact:
    `docs/plans/qwen3.6-runtime-benchmark-chat-france-no-thinking-32tok-no-source-cache-lowbitlinear1428.json`
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-chat-france-no-thinking-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-chat-france-no-thinking-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-chat-france-no-thinking-32tok-cache-policy-compare.json`
  - all rows stop on EOS after 7 generated tokens, preserve the same `Paris`
    trajectory, execute 6,080/6,080 selected routed expert slots exactly, keep
    zero missing/skipped experts, and stay under the 8 GiB guard
  - chat-France wall times: no-cache ~30.64s, exact-LRU256 ~26.02s,
    exact-LRU512 ~25.66s
  - standard policy coverage is now 26/35 cells
- Ran the coding-completion 32-token exact-cache rows:
  - no-cache artifact:
    `docs/plans/qwen3.6-runtime-benchmark-coding-completion-32tok-no-source-cache-lowbitlinear1428.json`
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-coding-completion-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-coding-completion-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-coding-completion-32tok-cache-policy-compare.json`
  - all rows preserve the same add/subtract/multiply/divide trajectory, execute
    13,120/13,120 selected routed expert slots exactly, keep zero
    missing/skipped experts, and stay under the 8 GiB guard
  - coding wall times: no-cache ~73.26s, exact-LRU256 ~69.12s,
    exact-LRU512 ~66.21s
  - standard policy coverage is now 29/35 cells
- Ran the unknown-prose 32-token exact-cache rows:
  - no-cache artifact:
    `docs/plans/qwen3.6-runtime-benchmark-unknown-prose-32tok-no-source-cache-lowbitlinear1428.json`
  - 256 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-unknown-prose-32tok-exact-lru256-lowbitlinear1428.json`
  - 512 MiB artifact:
    `docs/plans/qwen3.6-runtime-benchmark-unknown-prose-32tok-exact-lru512-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-unknown-prose-32tok-cache-policy-compare.json`
  - all rows preserve the same story trajectory, execute 11,520/11,520
    selected routed expert slots exactly, keep zero missing/skipped experts,
    and stay under the 8 GiB guard
  - unknown-prose wall times: no-cache ~59.43s, exact-LRU256 ~51.22s,
    exact-LRU512 ~52.59s
  - standard policy coverage is now 32/35 cells; the three remaining cells are
    profile-prefetch rows that need prompt-specific route profiles
- Generated prompt-specific route-hotspot profiles for the remaining prefetch
  rows:
  - `docs/plans/qwen3.6-chat-france-no-thinking-32tok-route-hotspots-lowbitlinear1428.json`
  - `docs/plans/qwen3.6-coding-completion-32tok-route-hotspots-lowbitlinear1428.json`
  - `docs/plans/qwen3.6-unknown-prose-32tok-route-hotspots-lowbitlinear1428.json`
- Ran the final three profile-prefetch512 rows:
  - chat artifact:
    `docs/plans/qwen3.6-runtime-benchmark-chat-france-no-thinking-32tok-q4prefetch512-lowbitlinear1428.json`
  - coding artifact:
    `docs/plans/qwen3.6-runtime-benchmark-coding-completion-32tok-q4prefetch512-lowbitlinear1428.json`
  - unknown artifact:
    `docs/plans/qwen3.6-runtime-benchmark-unknown-prose-32tok-q4prefetch512-lowbitlinear1428.json`
  - all rows preserve their no-cache token trajectories and exact selected
    top-8 expert execution under the 8 GiB guard
  - wall times: chat ~30.38s, coding ~71.90s, unknown ~53.61s
  - standard runtime-policy coverage is now complete at 35/35 cells
- Saved the latest working assessment to
  `docs/plans/qwen3.6-current-assessment-2026-07-03.md`.
  - records the current local labels:
    `LOCAL_SOURCE_OK_UNTRUSTED`,
    `SPARSE_OK_AGAINST_LOCAL_SOURCE`, and
    `WAITING_FOR_GOLDEN_TEACHER`
  - keeps compression/pruning/low-rank/block-sparse replacement frozen until a
    trusted native MLX or official teacher import passes
  - points at the full invariant-bearing sparse-fidelity artifact, exact
    runtime smoke, current status JSON, and seven-prompt benchmark
- Updated the unblock/current-path docs so the reproducible sparse gate points
  to the full three-prompt
  `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json` run rather
  than the older chat-only route-replay artifact.
- `docs/plans/qwen3.6-next-unblock.md` now records that the local exact sparse
  runtime has `sparse_fidelity_exact_topk_ok=true`, while compression remains
  blocked on `WAITING_FOR_GOLDEN_TEACHER`.
- `tools/qwen_current_status.py` now mirrors `source_status`,
  `sparse_status`, and `sparse_fidelity_exact_topk_ok` inside
  `compression_gate` as read-only audit fields.
  - regenerated `docs/plans/qwen3.6-current-circuit-ledger.json`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
    73,215 bytes and SHA-256 is
    `b682824d5fcc1834f611699a6476a1c6fca26f0ed127dce5f1ed79ed36104fc2`
  - gate still reports `WAITING_FOR_GOLDEN_TEACHER` and
    `compression_allowed=false`
- Added `docs/plans/qwen3.6-prompt-behavior-current.md`.
  - summarizes the exact seven-prompt local runtime under the 8 GiB guard
  - records last-token route-overlap facts: 1,920-slot union, 0 slots shared by
    all seven prompts, 1,570 K192-resident union slots, and 350 K192-missing
    slots
  - folds in the current matrix summaries and circuit ledger as exact
    cache/protection evidence only, not compression approval
- Added `tools/qwen_prompt_behavior_readout.py` to regenerate that readout from
  the existing benchmark, route-overlap, circuit-ledger, and matrix-summary
  artifacts.
- Added `docs/plans/qwen3.6-prompt-behavior-current.json` as the
  machine-readable form of the same readout.
  - records `compression_approved=false`
  - exposes runtime totals, per-prompt rows, last-token route overlap, matrix
    ranges, current circuit names, and future-only block-sparse probe leads
- `tools/qwen_current_status.py` now accepts `--prompt-behavior-readout` and
  surfaces the JSON readout in `docs/plans/qwen3.6-current-plain-status.json`.
- `tools/qwen_import_golden_return.py` now passes that readout through when it
  refreshes local status after a returned teacher import.
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; new size is
    73,935 bytes and SHA-256 is
    `40694de89b37799de17f7aaa675854b9141a57e2c0690a93c3b1aa4b875399dc`
- Added `tools/qwen_goal_gap_audit.py` and generated
  `docs/plans/qwen3.6-goal-gap-audit.json`.
  - marks local Unsloth MLX 4-bit exact sparse execution under 8 GiB as
    `achieved_local`
  - marks prompt routing/circuit study as `achieved_local`
  - marks trusted teacher as `missing`, accepted compression/pruning as
    `blocked`, and final goal as `not_complete`
- Extended `docs/plans/qwen3.6-goal-gap-audit.json` with returned-teacher
  archive probe fields from `compression_gate.returned_archive`; current
  returned archive count is 0.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` so the external
  teacher bundle carries the current assessment and goal-gap audit alongside
  the prompt IDs, exact-runtime evidence, and teacher dump/import tools.
  - new size is 75,742 bytes
  - SHA-256 is
    `6ab5af44c0e67f64ed43efae02499f93479e78c31bb4de0f128dff4b2d435056`
  - `docs/plans/qwen3.6-golden-teacher-readiness.json` now records those audit
    artifacts and the updated checksum
- `tools/qwen_goal_gap_audit.py` now separates local runtime milestones from
  accepted compression:
  - native q4 exact runtime: `achieved_local`
  - seven-prompt standard runtime benchmark under 8 GiB: `achieved_local`
  - exact hot-missing extension cache: `achieved_local`
  - trusted teacher remains `missing`
  - accepted compression/pruning remains `blocked`
- Added `tools/qwen_stale_ablation_metadata_audit.py` and generated
  `docs/plans/qwen3.6-stale-ablation-metadata-audit.json`.
  - found 33 legacy ablation artifacts from before the current metadata fix
    where ablation was enabled but `compression_candidate=false`
  - records them as interpretability-only evidence, not exact-runtime or
    compression evidence
  - `tools/qwen_goal_gap_audit.py` now surfaces this as
    `legacy_ablation_metadata_quarantined=achieved_local`
- Regenerated `docs/plans/qwen3.6-goal-gap-audit.json` and refreshed the
  teacher handoff archive again; new size is 85,356 bytes and SHA-256 is
  `d3ebec9c1fba9edd6473511cf2a018223f86ddec43e982c1b2a5cae8ad7c26b9`
- Fixed `tools/qwen_build_exact_hotspot_pack_plan.py` for empty exact
  extension-pack plans.
  - `--extension-only` now reports `keep_per_layer=0` instead of crashing when
    a budget/profile adds no new hot-missing slots
  - `base_expert_slots` now remains the full base scaffold count even when the
    extension output is empty
  - verified the existing 256 MiB extension plan still selects 151 slots and
    remains `compression_approved=false`
- Updated `tools/qwen_current_status.py` defaults to the current plain-RMSNorm
  exact sparse path.
  - no-arg status now uses
    `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
    instead of the stale hf-offset route-replay artifact
  - default status now reports `LOCAL_SOURCE_OK_UNTRUSTED`,
    `SPARSE_OK_AGAINST_LOCAL_SOURCE`, and
    `sparse_fidelity_exact_topk_ok=true`
  - `--enforce-compression-gate` still exits 1 while
    `WAITING_FOR_GOLDEN_TEACHER` is active
- Added `docs/plans/qwen3.6-current-circuit-ledger.json` to the no-arg status
  defaults and to `tools/qwen_import_golden_return.py` preflight/status
  regeneration.
  - prevents teacher imports from rebuilding a weaker current-status artifact
    without the circuit/matrix readout
  - regenerated status now reports `circuit_ledger.present=true`
- `tools/qwen_current_status.py` now records the default local Unsloth MLX
  q4 snapshot path as `local_dir` plus `local_dir_present`.
  - `docs/plans/qwen3.6-current-plain-status.json` now proves the local source
    is the existing
    `models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit` Hugging Face cache snapshot
  - `tools/qwen_goal_gap_audit.py` now uses that evidence before marking
    `start_from_unsloth_mlx_4bit` / `start_from_unsloth_quantized_mlx` as
    achieved
- Added `docs/plans/qwen3.6-current-plain-status.json` to the golden-teacher
  handoff bundle so the external operator gets the exact current local
  status/gate artifact, including the Unsloth local-dir evidence.
- Regenerated `docs/plans/qwen3.6-current-plain-status.json` and
  `docs/plans/qwen3.6-goal-gap-audit.json` from the updated defaults.
- Refreshed the teacher handoff archive after the status-default fix; new size
  is 94,809 bytes and SHA-256 is
  `9088ebd880d3b3d0ae3c50bee10ea8319711d1b592c4f6abf7025763fbfd0f24`.
- Refreshed `docs/plans/qwen3.6-next-unblock.md` so it no longer lists the
  native MoE layer entrypoint as future work.
  - current state: native q4 exact runtime, the 7-prompt 32-token benchmark,
    and the exact hot-missing extension cache are local exact-runtime
    milestones
  - `--native-moe-layer` remains experimental and off by default because the
    longer measured runs still favor the per-expert native q4 path
  - the document now records the current teacher handoff archive size and
    SHA-256
- Added `docs/plans/qwen3.6-thinking-map-current.md`.
  - summarizes what fires across the seven-prompt exact runtime
  - records the current dense-looking q4 matrix evidence
  - names the known prompt-local circuit rows
  - keeps route mass classified as exact cache evidence, not compression
    approval
- Linked the thinking map from
  `docs/plans/qwen3.6-current-working-path.md`.
- `tools/qwen_goal_gap_audit.py` now treats
  `docs/plans/qwen3.6-thinking-map-current.md` as part of the local
  prompt-routing/circuit evidence.
  - regenerated `docs/plans/qwen3.6-goal-gap-audit.json`
  - refreshed the teacher handoff bundle to include the thinking map
  - new bundle size is 77,105 bytes and SHA-256 is
    `1e1c275d05162eb9b0bf060f83210778afa6b522c4fa080ce127f29f79d4325a`
- Added a DS4 mapping section to
  `docs/plans/qwen3.6-thinking-map-current.md`.
  - current achieved piece: narrow exact runner, layer/expert cache, exact
    fallback, profile-gated extension pack, and fail-closed fixtures
  - still blocked: pruning, low-rank replacement, block-sparse replacement,
    and missing-expert skipping until teacher parity passes
  - `docs/plans/qwen3.6-goal-gap-audit.json` now has
    `ds4_style_sparse_runner_shape=achieved_local`
  - refreshed teacher handoff bundle size is 77,371 bytes and SHA-256 is
    `a0ccaefad7e721a8236b29e6c7408a866f80420630be997a7930eab62be34d20`
- Expanded the matrix-reading notes in
  `docs/plans/qwen3.6-thinking-map-current.md`.
  - clarifies q4 zero-code fraction, q4 entropy, low-rank energy, and low-RMS
    block hints
  - `docs/plans/qwen3.6-goal-gap-audit.json` now has
    `matrix_interpretability_readout=achieved_local`
  - refreshed teacher handoff bundle size is 77,658 bytes and SHA-256 is
    `83d5454b1dae84f4323528a38b69894a5cc033129ee03ab70698c6b85dfa4078`
- Added the teacher-gated compression queue to
  `docs/plans/qwen3.6-thinking-map-current.md`.
  - queue names `39:110`, `26:61`, `14:104`, `6:187`, and action-gate slots
    as local study/cache/probe targets only
  - `docs/plans/qwen3.6-goal-gap-audit.json` now has
    `teacher_gated_compression_queue_prepared=achieved_local`
  - refreshed teacher handoff bundle size is 77,931 bytes and SHA-256 is
    `8fb045c5c34928cf5898c6075dde9431f3a0824037a7872c3808531028baf59b`
- `docs/plans/qwen3.6-goal-gap-audit.json` now includes
  `objective_requirements` and `final_goal_complete=false`.
  - local achieved requirements: Unsloth MLX q4 start point, under-8 GiB exact
    runtime, prompt expert firing study, matrix readout, and DS4-style sparse
    runner shape
  - blocked requirements: trusted teacher fidelity and accepted compressed
    runtime
  - refreshed teacher handoff bundle size is 78,309 bytes and SHA-256 is
    `de491c80f8d07a0b1c8cc2ae35c077ce8c896539f66075c100b75011436f455b`
- `tools/qwen_import_golden_return.py` now regenerates
  `docs/plans/qwen3.6-goal-gap-audit.json` after a successful teacher import,
  so the objective audit follows the refreshed current status.
  - `tools/qwen_goal_gap_audit.py` now treats
    `compression_gate.golden_present` as valid local golden-presence evidence
    after import
  - refreshed teacher handoff bundle now includes
    `tools/qwen_goal_gap_audit.py`
  - refreshed bundle size is 81,147 bytes and SHA-256 is
    `afc2ea9753745e1fe91f5043a0c13e3cb51b9fc8ebd542f40b9a050be8430b6b`
- `tools/qwen_import_golden_return.py` now preserves the local exact-runtime
  evidence when it regenerates current status after import.
  - passes through the candidate action gate, extension profile gate,
    benchmark prompt set, benchmark auto-gate summary, and route-overlap
    artifacts
  - prevents `docs/plans/qwen3.6-goal-gap-audit.json` from downgrading local
    runtime/cache milestones after a returned teacher import
  - refreshed handoff bundle size is 81,308 bytes and SHA-256 is
    `dcb90e596b469bac09718e112c79d4ebd564df415a27bd199e6c8e6e512ac0e6`
- Tightened the golden-teacher importer preflight so those preserved local
  evidence artifacts must exist before a returned teacher import can rewrite
  status or goal-gap audit files.
  - required artifacts now include the readiness file, fidelity gate,
    block-sparse probe/dry-run plans, q4 native-stage probe, prompt-behavior
    readout, candidate/action gate, extension profile gate, benchmark prompts,
    benchmark summary, route-overlap summary, thinking map, and exact-runtime
    invariant smoke
  - refreshed `docs/plans/qwen3.6-next-unblock.md` with the stricter preflight
    description and current handoff checksum
  - refreshed handoff bundle size is 81,326 bytes and SHA-256 is
    `bbbb3efd76ab10336660464439b9109cb5fb8a7034ec695193664c8d2821c632`
- Corrected the 8-token native MoE-layer comparison interpretation in
  `docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-vs-moe-layer-accumdown-compare.json`.
  The numeric result has `wall_speedup_moe_vs_per_expert < 1`, so the artifact
  now says per-expert native q4 is faster and keeps `--native-moe-layer`
  experimental/off by default.
- `tools/qwen_current_status.py` now surfaces that comparison as
  `native_moe_layer_gate`.
  - current gate passes exact routed execution with 4,160/4,160 selected slots,
    zero missing/skipped experts, and `compression_approved=false`
  - current gate sets `default_enabled=false` and
    `recommendation=keep_experimental_off_by_default`
  - `tools/qwen_import_golden_return.py` now preflights and passes this gate
    through when a returned teacher import regenerates current status
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` and
    `docs/plans/qwen3.6-goal-gap-audit.json`
  - refreshed handoff bundle size is 81,931 bytes and SHA-256 is
    `61636f8c14dfb4c574303379b62e6ed65ad3b6c6874bf8869992d607acfcca95`
- `tools/qwen_goal_gap_audit.py` now includes
  `native_moe_layer_default_guard=achieved_local`, so the objective tracker
  records that the fused native MoE path is exact but intentionally off by
  default while per-expert native q4 is faster on the current 8-token trace.
  - regenerated `docs/plans/qwen3.6-goal-gap-audit.json`
  - refreshed handoff bundle size is 82,123 bytes and SHA-256 is
    `bedd8cc851db5a6e837e94f37084fe1526bae6cd9cc93af658b79c37c0c8c40e`
- Corrected `docs/plans/qwen3.6-golden-teacher-readiness.json` so external
  post-dump work creates `qwen3.6-official-golden-return.tar.gz`; the local
  importer remains listed only as `local_import_command`.
- Strengthened `tools/qwen_import_golden_return.py --self-test` so its local
  workspace preflight covers the full current evidence set, including
  readiness, fidelity, block-sparse plans, q4 stage probe, prompt behavior,
  action/extension gates, benchmark artifacts, route overlap, thinking map,
  exact-runtime invariant, and native MoE-layer gate.
  - refreshed handoff bundle size is 82,190 bytes and SHA-256 is
    `4c767b748e7638906a3a4861a057772d5a9596dc4ea88239dfb721626ee7748b`
- Tightened cached-generation metadata for ablation/drop probes.
  - `tools/qwen_sparse_cached_generate.py` now treats prefill/feedback
    ablation runs as `compression_candidate=true` metadata while still
    reporting `exact_top8_invariant.status=INTERPRETABILITY_ABLATION`
  - benchmark rows now carry each case's `compression_candidate` flag, and
    benchmark summaries mark the run compression-like if any row was an
    ablation/drop probe
  - this does not approve compression; it prevents interpretability drops from
    being mistaken for exact non-compression runtime evidence
- `tools/qwen_current_status.py` now refuses to count a runtime benchmark
  matrix as the standard exact-runtime gate if the benchmark summary is marked
  `compression_candidate=true`.
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; the current
    seven-prompt matrix remains `pass=true` with `compression_candidate=false`
  - regenerated `docs/plans/qwen3.6-goal-gap-audit.json`
  - refreshed handoff bundle size is 82,261 bytes and SHA-256 is
    `ce0b4774c06ef03e539c0c4876367411b7d69fea4eb708259a9ba0a6e67eb15e`

### Qwen3.6 Exact Top-8 Runtime Invariant

- Added the same fail-fast exact-mode invariant to the shared
  `tools/qwen_sparse_prefix_trace.py` sparse MoE path used by lower-level
  prefix/logit probes.
  - exact mode is `--load-missing-experts` with no missing-weight threshold and
    no explicit ablation/drop flags
  - exact probes now raise if any selected routed top-k expert is missing or
    skipped instead of only reporting the count later
  - `tools/qwen_sparse_prefix_trace.py` and `tools/qwen_layer3_logits_probe.py`
    now emit a compact `exact_topk_invariant` summary in their JSON output
  - approximate/ablation paths remain explicit compression candidates while the
    teacher gate is closed
- `tools/qwen_sparse_fidelity_check.py` now consumes that
  `exact_topk_invariant` and requires it to pass for exact-runtime candidates.
  - fixed its stale call into `tools/qwen_layer3_logits_probe.py` so it passes
    the newer attention-head and low-rank-probe arguments
  - smoke artifact:
    `docs/plans/qwen3.6-exact-topk-invariant-fidelity-smoke.json`
  - 4-layer raw-France exact sparse smoke passed with 160/160 selected/exact
    routed expert slots, zero missing/skipped slots, top-token match, top-20
    overlap 1.0, top-256 JS about `2.42e-13`, and max RSS 1,649,278,976 bytes
  - `compression_candidate=false`; teacher gate remains
    `WAITING_FOR_GOLDEN_TEACHER`
- `tools/qwen_current_status.py` now fails closed on stale sparse-fidelity
  artifacts that do not carry a passing `exact_topk_invariant`.
  - if teacher/source/cache parity later passes but sparse fidelity is missing
    this invariant, status becomes `SOURCE_OK_SPARSE_FAIL`
  - reran `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
    through all 40 layers and the three raw prompts with the invariant enabled
  - all three cases passed: France 1,600/1,600, fox 1,280/1,280, and
    arithmetic 1,920/1,920 selected/exact routed slots, with zero
    missing/skipped slots
  - max RSS was 1,669,316,608 bytes under the 8 GiB guard
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; it now records
    `sparse_fidelity_exact_topk_ok=true`
  - compression remains closed only because the trusted teacher gate is still
    `WAITING_FOR_GOLDEN_TEACHER`
- Updated the teacher-return path to preserve that invariant-bearing fidelity
  evidence.
  - `tools/qwen_import_golden_return.py` now defaults `--fidelity` to
    `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; it now
    includes the full 40-layer sparse-fidelity artifact alongside the prompt
    IDs, teacher dump/parity tools, status/import tools, block-sparse
    fail-closed plans, and exact-runtime smoke
  - refreshed `docs/plans/qwen3.6-golden-teacher-readiness.json` with the new
    72,767-byte bundle SHA-256
    `b05a7d1f71fd2a21b77586692d2078f9341c4a4bd35846144861e87b0df9b86f`
- Added a local-workspace preflight to `tools/qwen_import_golden_return.py`.
  - the importer now exits with a clear missing-file error if run from the
    minimal handoff extraction instead of the full BitAi checkout
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` again; new
    size is 73,175 bytes and SHA-256 is
    `0e2443bf65f6a1b87365b401174517d79e3bb3085fcb58839c3187f2db4c0a2b`
- Added an explicit exact-mode invariant to
  `tools/qwen_sparse_cached_generate.py`.
  - output field: `exact_top8_invariant`
  - rule: in exact runtime mode, every selected routed top-k expert must execute
    exactly via base pack, extension pack, or source fallback
  - measured exact runs now raise if selected expert slots are missing or
    skipped
  - benchmark summaries now include per-row invariant status plus aggregate
    measured-pass counts
- Reran the two-prompt exact smoke with the invariant enabled:
  - artifact:
    `docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json`
  - raw France generated `The capital of France is Paris`
  - unknown prose generated `Once upon a time,`
  - exact invariant passed for both prompts
  - selected/exact routed slots were 1,920/1,920 and 1,600/1,600
  - missing/skipped experts stayed zero
  - max RSS was 3,280,158,720 bytes
  - compression gate remained closed:
    `WAITING_FOR_GOLDEN_TEACHER` / `compression_allowed=false`
- Reran a single raw-France smoke with `--native-moe-layer`:
  - artifact:
    `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-invariant.json`
  - generated `The capital of France is Paris`
  - exact invariant passed at 1,920/1,920 selected/exact routed slots
  - native MoE layer calls were actually used: 240 calls over 1,920 expert
    slots
  - max RSS was 3,147,087,872 bytes
- Added `native_moe_layer_prepare_s` instrumentation to split fused MoE-layer
  pointer/tensor setup from C-kernel time.
  - artifact:
    `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-prepare-profile.json`
  - raw France again generated `The capital of France is Paris`
  - exact invariant passed at 1,920/1,920 selected/exact routed slots
  - measured fused-call prepare time was about 0.009s total, while native
    kernel time was about 6.65s
  - conclusion: the current fused-layer bottleneck is not pointer-array setup;
    the next speed work should target the kernel/data path
- Reran the raw-France one-token smoke both ways under the current code:
  - per-expert artifact:
    `docs/plans/qwen3.6-runtime-smoke-native-q4-perexpert-current-profile.json`
  - native MoE-layer artifact:
    `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-current-profile.json`
  - compare:
    `docs/plans/qwen3.6-runtime-smoke-native-q4-vs-moe-layer-current-compare.json`
  - both generated `The capital of France is Paris` and passed 1,920/1,920
    exact routed slots
  - per-expert native q4 was about 12.38s wall / 7.66s kernel
  - native MoE-layer was about 12.59s wall / 7.84s kernel
  - decision remains: keep `--native-moe-layer` experimental and off by default
- Changed the fused native MoE-layer q4 kernel to accumulate the weighted
  down-projection directly into the output buffer instead of writing a temp
  down buffer and looping again for router weighting.
  - artifact:
    `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-accumdown-profile.json`
  - compare:
    `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-accumdown-compare.json`
  - generated `The capital of France is Paris`
  - exact invariant passed at 1,920/1,920 selected/exact routed slots
  - single-run fused smoke improved from about 12.59s to 10.31s wall and from
    about 7.84s to 6.08s native kernel time
  - keep treating this as noisy one-token kernel evidence, not a default speed
    policy or compression result
- Ran the longer raw-France 8-token exact comparison after the accum-down
  kernel change:
  - per-expert artifact:
    `docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-perexpert-accumdown-baseline.json`
  - fused artifact:
    `docs/plans/qwen3.6-runtime-raw-france-8tok-native-moe-layer-accumdown.json`
  - compare:
    `docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-vs-moe-layer-accumdown-compare.json`
  - both generated `The capital of France is Paris, a city renowned for its iconic`
    with identical token IDs and exact top-8 execution
  - per-expert native q4 was faster: about 18.61s wall / 9.50s kernel
  - fused accum-down was about 20.03s wall / 11.57s kernel
  - decision remains unchanged: keep `--native-moe-layer` experimental and off
    by default
- Ran native q4 stage probes for the current block-sparse probe leads:
  - artifacts:
    `docs/plans/qwen3.6-q4-matvec-probe-layer14-expert104-native20.json`
    and `docs/plans/qwen3.6-q4-matvec-probe-layer6-expert187-native20.json`
  - summary:
    `docs/plans/qwen3.6-q4-native-stage-probe-summary.json`
  - both experts have 1,769,472 bytes q4 payload versus 12,582,912 bytes
    dense-dequant fp32, a 14.06% payload ratio
  - native q4 expert output matches dequantized expert output at about 1e-6
    relative L2
  - max RSS stayed below 0.3 GB
  - projection-stage timing was not consistent enough to select one universal
    bottleneck: this is exact kernel/matrix evidence only, not compression
    approval
- `tools/qwen_current_status.py` now accepts `--q4-native-stage-probe` and
  surfaces `docs/plans/qwen3.6-q4-native-stage-probe-summary.json` as
  `q4_native_stage_probe`.
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - status records slots `14:104` and `6:187`, q4/dense ratio 0.140625, max
    native relative L2 below 1e-6, and max RSS 293,863,424 bytes
  - `tools/qwen_import_golden_return.py` passes the same artifact through when
    rebuilding status after a teacher import
  - `compression_approved=false`,
    `accepted_block_sparse_replacement_allowed=false`, and the global
    compression gate remains `WAITING_FOR_GOLDEN_TEACHER`
- `tools/qwen_current_status.py` now accepts
  `--exact-runtime-invariant-smoke` and surfaces that smoke as
  `exact_runtime_invariant_smoke`.
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - status now records the two-prompt smoke at 3,520/3,520 selected/exact
    routed slots, zero missing/skipped slots, and max RSS 3,280,158,720 bytes
  - `tools/qwen_import_golden_return.py` passes the same artifact through when
    rebuilding status after a teacher import
  - compression remains blocked:
    `WAITING_FOR_GOLDEN_TEACHER` / `compression_allowed=false`
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` so the external
  teacher bundle includes the updated status/import scripts and the exact
  runtime invariant smoke. `docs/plans/qwen3.6-golden-teacher-readiness.json`
  now records the 70,847-byte archive with SHA-256
  `d1fa22f8b32dfaedd204080e82b0e173589fb046c2b9ddd635f17fa84b7f468e`.

## 2026-07-02

### Qwen3.6 Current Status Gate

- `tools/qwen_current_status.py` now accepts `--extension-profile-gate` and
  surfaces `docs/plans/qwen3.6-extension-pack-profile-gate.json` as
  `extension_profile_gate`.
- Regenerated `docs/plans/qwen3.6-current-plain-status.json`; it records the
  exact extension pack gate as passing for cache selection, with raw France and
  tool JSON enabled, raw fox/arithmetic disabled, unknown prompts disabled, and
  `compression_approved=false`.
- Regenerated `docs/plans/qwen3.6-current-circuit-ledger.json` before the
  status refresh. The main compression gate remains
  `WAITING_FOR_GOLDEN_TEACHER` with `compression_allowed=false`.
- `tools/qwen_current_status.py` now also accepts `--benchmark-prompts` and
  `--benchmark-auto-gate-summary`, surfacing the 32-token exact runtime matrix
  as `runtime_benchmark_matrix`. The first status pass had 4/7 standardized
  prompts measured, all exact and under 8 GiB.
- Ran the full 7-prompt standardized exact benchmark:
  - artifact:
    `docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json`
  - settings: K192 pack, exact source fallback, native q4 experts, native
    lowbit linears, 1428 MiB lowbit cache, 8 GiB RSS guard, exact extension
    profile gate
  - all rows stayed under 8 GiB; max RSS was 3,311,026,176 bytes
  - all rows executed selected top-8 experts exactly with zero missing/skipped
    experts
  - extension pack enabled only for raw France and tool JSON; raw fox,
    arithmetic, chat France, coding, and unknown prose used exact source
    fallback without extension
  - `chat_france_no_thinking` stopped on EOS after 7 generated tokens:
    `<think>\n\n</think>\n\nParis<|endoftext|>`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; its
    `runtime_benchmark_matrix` now reports the full standard matrix complete
    while compression remains closed
- Added `tools/qwen_route_hotspots.py --benchmark-last-token` and summarized the
  final generated-token routes from the full 7-prompt benchmark:
  - artifact:
    `docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json`
  - union: 1,920 unique layer/expert slots across the seven last-token route
    slices, about 3.24 GiB q4 payload
  - K192 covers 1,570 of those slots; 350 are exact source/extension fallback
    candidates, about 590.6 MiB q4
  - zero slots are shared by all seven prompts; only `16:130` appears in six
    prompts
  - this is route-understanding/cache evidence only, not compression evidence
- `tools/qwen_current_status.py` now accepts `--route-overlap` and surfaces that
  artifact as `route_overlap`; regenerated
  `docs/plans/qwen3.6-current-plain-status.json` with the route evidence while
  keeping `compression_allowed=false`.
- Built a matrix card for the top shared-ish last-token slot:
  - artifact:
    `docs/plans/qwen3.6-last-token-sharedish-slot16-expert130-matrix-card.json`
  - slot `16:130` appears in 6 of 7 final-token route slices, but the current
    policy is still `unknown_requires_fidelity_gate`
  - q4 code entropy is dense-looking at about 3.69-3.70 bits with about 1.85%
    zero-code occupancy
  - rank-128 keeps only about 53-58% projection energy and rank-256 about
    79-81%, so this remains an exact cache/protection anchor, not a low-rank or
    pruning candidate
- Extended the matrix readout to the top five reused final-token slots:
  - card:
    `docs/plans/qwen3.6-last-token-sharedish-top5-matrix-card.json`
  - compact summary:
    `docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json`
  - slots: `16:130`, `18:30`, `26:54`, `20:72`, and `36:73`
  - all five are K192-resident and remain `unknown_requires_fidelity_gate`
  - q4 entropy spans about 3.687-3.723 bits; rank-128 energy spans about
    44.8-58.2%, and rank-256 about 72.4-80.5%
  - conclusion: exact cache/protection anchors only, no compression approval
- Built the K192-missing final-token top-5 matrix readout:
  - card:
    `docs/plans/qwen3.6-last-token-missing-top5-matrix-card.json`
  - compact summary:
    `docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json`
  - slots: `16:231`, `21:9`, `14:104`, `6:187`, and `29:232`
  - q4 entropy spans about 3.707-3.723 bits; rank-128 energy spans about
    43.6-56.4%, and rank-256 about 71.7-79.0%
  - `14:104` and `6:187` show projection-local 16x64 low-RMS block signal, so
    they are future teacher-gated block-sparse probe leads, not current
    compression approvals
- `tools/qwen_current_circuit_ledger.py` now embeds the shared-ish and
  K192-missing last-token top-5 matrix summaries in
  `matrix_compression_readout`; regenerated
  `docs/plans/qwen3.6-current-circuit-ledger.json` and
  `docs/plans/qwen3.6-current-plain-status.json`. The status now exposes
  `last_token_block_sparse_probe_leads_after_teacher=["14:104","6:187"]` while
  keeping `compression_allowed=false`.
- Added `docs/plans/qwen3.6-block-sparse-probe-plan.json` as a future-only
  probe queue for those leads. It records `14:104` priorities as `down_proj`
  high, `up_proj` medium, `gate_proj` low, and `6:187` priorities as `up_proj`
  high, `down_proj` medium, `gate_proj` medium. The plan keeps
  `compression_allowed=false` / `compression_approved=false`; exact fallback
  and descriptive matrix analysis are allowed now, while accepted block-sparse
  replacement, pruning, and low-rank replacement stay blocked until the trusted
  teacher gate passes.
- `tools/qwen_current_status.py` now accepts `--block-sparse-probe-plan` and
  surfaces that fail-closed plan as `block_sparse_probe_plan` in
  `docs/plans/qwen3.6-current-plain-status.json`; `tools/qwen_import_golden_return.py`
  passes the same artifact through when regenerating status after a teacher
  import.
- The status view now also reports
  `accepted_block_sparse_replacement_allowed=false` and
  `exact_runtime_only_now=true` for that plan, so downstream code does not need
  to infer the current action from the prose.
- `tools/qwen_current_circuit_ledger.py` now also embeds the block-sparse probe
  plan in `matrix_compression_readout.block_sparse_probe_plan`; regenerated
  `docs/plans/qwen3.6-current-circuit-ledger.json` and
  `docs/plans/qwen3.6-current-plain-status.json`.
- Refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` after the
  status/importer changes; the bundle now includes
  `docs/plans/qwen3.6-block-sparse-probe-plan.json` plus
  `docs/plans/qwen3.6-block-sparse-dryrun-estimate.json`, and
  `docs/plans/qwen3.6-golden-teacher-readiness.json` records the updated
  40,016-byte archive with SHA-256
  `7c527e17c7577faffae65e8243dddf198c5ab7d554ee28d7ee4810725e8d1773`.
- Added `tools/qwen_block_sparse_dryrun_estimate.py` and regenerated
  `docs/plans/qwen3.6-block-sparse-dryrun-estimate.json` as a descriptive
  storage estimate for the future block-sparse queue. Under the hypothetical
  16x64 BSR q4 model, the two high-priority projections
  (`14:104/down_proj` and `6:187/up_proj`) estimate to 134,808 bytes versus
  1,179,648 dense q4 projection bytes, about 11.4% of dense. All six queued
  projections estimate to about 39.8% of dense. This remains
  `compression_approved=false` and
  `accepted_block_sparse_replacement_allowed=false`.
- `tools/qwen_current_status.py`, `tools/qwen_current_circuit_ledger.py`, and
  `tools/qwen_import_golden_return.py` now carry that dry-run estimate forward.
  Regenerated `docs/plans/qwen3.6-current-circuit-ledger.json` and
  `docs/plans/qwen3.6-current-plain-status.json`; both still keep replacement
  blocked and exact runtime only.
- Ran a fresh two-prompt exact runtime smoke:
  - artifact:
    `docs/plans/qwen3.6-runtime-benchmark-smoke-current-lowbitlinear1428.json`
  - settings: K192 pack, exact missing-expert fallback, native q4 experts,
    native lowbit linears, 1428 MiB lowbit cache, 8 GiB RSS guard
  - generated `The capital of France is Paris` and `Once upon a time,`
  - max RSS was 3,292,889,088 bytes
  - selected experts: 1,920/1,920 exact for raw France and 1,600/1,600 exact
    for unknown prose
  - missing/skipped experts stayed zero
  - compression gate remained `WAITING_FOR_GOLDEN_TEACHER` /
    `compression_allowed=false`
- Summarized the final-token routes from that smoke:
  - artifact:
    `docs/plans/qwen3.6-runtime-benchmark-smoke-current-last-token-route-overlap.json`
  - the two route slices select 615 unique layer/expert slots and share 25
    slots across both prompts
  - K192 covers 527 union slots; 88 are exact source/extension fallback slots,
    about 148.5 MiB q4
  - top shared slots include `38:209`, `33:127`, `21:95`, `16:130`, and
    `11:107`, all K192-resident in this scaffold
  - this is route/cache evidence only, not pruning or compression approval
- Added block-sparse lead route presence for the same exact smoke:
  - artifact:
    `docs/plans/qwen3.6-smoke-block-sparse-lead-route-presence.json`
  - `14:104` and `6:187` both fire in the raw-France smoke final token and
    neither fires in the unknown-prose smoke final token
  - both are K192-missing exact source-fallback slots in this scaffold
  - route weights are about 0.145 for `14:104` and 0.092 for `6:187`
  - replacement remains blocked:
    `accepted_block_sparse_replacement_allowed=false`

### Qwen3.6 Exact Hot-Missing Extension Pack

- Added `--extension-only` to `tools/qwen_build_exact_hotspot_pack_plan.py`.
  It now emits a small exact extension plan containing only recurring
  K192-missing slots, instead of forcing a rebuilt merged K192 pack.
- Built the first extension-only plan:
  - plan: `docs/plans/qwen3.6-runtime-hot-missing-extension256-plan.json`
  - source profile:
    `docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json`
  - selected 151 exact hot-missing routed slots across 40 layers
  - routed q4 budget: about 254.8 MiB
  - `compression_approved=false`
- Extracted the exact extension pack:
  - pack: `generated_packs/qwen3.6-runtime-hot-missing-extension256-routed`
  - on-disk size: about 295 MiB
  - tensor payload: about 294.8 MiB, including per-layer router tensors required
    by the current pack format
  - this is an exact runtime-cache artifact, not compression
- Wired `tools/qwen_sparse_cached_generate.py --extension-pack` through the
  sparse decode path. Exact mode now checks the base K192 pack, then the
  extension pack, then source fallback. Missing selected top-8 experts are still
  loaded exactly; they are never dropped.
- Added extension counters to the runtime profile:
  - `base_packed_expert_slots`
  - `extension_expert_slots`
  - combined `packed_expert_slots` remains compatible with older artifacts
- Fixed the decode-parity sparse-MoE wrapper to pass extension-pack arguments
  through to `qwen_sparse_prefix_trace.sparse_moe`.
- Ran a paired exact raw-France 8-token smoke:
  - baseline:
    `docs/plans/qwen3.6-extension-pack-raw-france-8tok-baseline-lowbitlinear1428.json`
  - extension:
    `docs/plans/qwen3.6-extension-pack-raw-france-8tok-extension256-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-extension-pack-raw-france-8tok-compare.json`
  - generated token IDs matched exactly:
    `[11751, 11, 264, 3177, 34756, 364, 1141, 25438]`
  - output stayed `The capital of France is Paris, a city renowned for its iconic`
  - selected experts: 4,160 / 4,160 exact in both runs
  - missing/skipped experts: 0 in both runs
  - source fallback slots fell from 888 to 442
  - extension pack served 446 selected expert slots
  - wall time improved from about 27.39s to 15.41s in this single paired run
  - RSS stayed under 8 GiB in both runs at about 2.8 GiB
- Ran the same extension pack against the existing exact raw-France 32-token
  baseline:
  - extension artifact:
    `docs/plans/qwen3.6-extension-pack-raw-france-32tok-extension256-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-extension-pack-raw-france-32tok-compare.json`
  - generated all 32 baseline token IDs exactly
  - output stayed `The capital of France is Paris, a city renowned for its iconic
    landmarks such as the Eiffel Tower, the Louvre Museum, and the Notre-Dame
    Cathedral. Paris is also famous`
  - selected experts: 11,840 / 11,840 exact
  - missing/skipped experts: 0
  - source fallback slots fell from 2,770 to 1,435
  - extension pack served 1,335 selected expert slots
  - wall time improved from about 60.04s to 53.69s in this single run
  - RSS stayed under 8 GiB at 2,925,314,048 bytes
- Ran the extension pack on the existing exact tool-JSON 32-token baseline:
  - extension artifact:
    `docs/plans/qwen3.6-extension-pack-tool-json-32tok-extension256-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-extension-pack-tool-json-32tok-compare.json`
  - generated all 32 baseline token IDs exactly
  - selected experts: 15,040 / 15,040 exact
  - missing/skipped experts: 0
  - source fallback slots fell from 1,645 to 1,039
  - extension pack served 606 selected expert slots
  - wall time was effectively unchanged, about 71.64s baseline versus 71.66s
    with the extension pack
  - RSS stayed under 8 GiB at 2,812,444,672 bytes
  - conclusion: extension hit rate is real, but speed benefit is prompt/path
    dependent; keep this as exact cache-extension evidence, not a default
    speed guarantee
- Completed the four-case 32-token extension-pack matrix:
  - raw fox extension artifact:
    `docs/plans/qwen3.6-extension-pack-raw-fox-32tok-extension256-lowbitlinear1428.json`
  - raw fox compare:
    `docs/plans/qwen3.6-extension-pack-raw-fox-32tok-compare.json`
  - arithmetic extension artifact:
    `docs/plans/qwen3.6-extension-pack-raw-arithmetic-32tok-extension256-lowbitlinear1428.json`
  - arithmetic compare:
    `docs/plans/qwen3.6-extension-pack-raw-arithmetic-32tok-compare.json`
  - cross-prompt summary:
    `docs/plans/qwen3.6-extension-pack-32tok-cross-prompt-summary.json`
  - all four cases preserved baseline token IDs exactly and kept zero
    missing/skipped experts
  - total source fallback slots fell from 7,679 to 5,561; the extension pack
    served 2,118 selected expert slots
  - raw fox had only 121 extension hits and slowed from about 50.90s to 55.89s
  - arithmetic had only 56 extension hits and slowed from about 56.78s to 61.63s
  - aggregate wall time across the four saved 32-token traces was slightly worse,
    about 239.35s baseline versus 242.87s with the extension pack
  - decision: the extension pack is a correctness-safe exact fallback reducer,
    but not a global default speed policy; enable it only for prompts/profiles
    where expected hits justify the extra pack reads
- Removed avoidable extension-pack overhead in the exact sparse path:
  - `tools/qwen_sparse_prefix_trace.py` now opens an extension pack shard only
    when a selected routed expert actually hits that extension layer, instead
    of opening it for every layer call with a non-empty extension layer
  - `tools/qwen_sparse_cached_generate.py --profile-native-breakdown` now
    reports `extension_pack_handle_opens`
  - raw-fox lazy-open rerun:
    `docs/plans/qwen3.6-extension-pack-raw-fox-32tok-extension256-lazyopen-lowbitlinear1428.json`
  - compare:
    `docs/plans/qwen3.6-extension-pack-raw-fox-32tok-lazyopen-compare.json`
  - token IDs still match the baseline exactly, selected experts remain
    11,520 / 11,520 exact, and missing/skipped experts remain zero
  - extension hits stayed at 121, with 118 extension shard opens
  - wall time improved from the prior extension run's about 55.89s to about
    54.15s, but still trails the no-extension baseline at about 50.90s
  - decision unchanged: lazy-open reduces overhead, but low-hit prompts should
    still avoid the extension pack unless profile data says otherwise
- Refreshed the full four-case 32-token extension matrix after lazy-open:
  - current summary:
    `docs/plans/qwen3.6-extension-pack-32tok-lazyopen-cross-prompt-summary.json`
  - current per-case lazy-open compares:
    `docs/plans/qwen3.6-extension-pack-raw-france-32tok-lazyopen-compare.json`,
    `docs/plans/qwen3.6-extension-pack-raw-fox-32tok-lazyopen-compare.json`,
    `docs/plans/qwen3.6-extension-pack-raw-arithmetic-32tok-lazyopen-compare.json`,
    and `docs/plans/qwen3.6-extension-pack-tool-json-32tok-lazyopen-compare.json`
  - all four saved traces still preserve baseline token IDs exactly
  - selected experts remain exact with zero missing/skipped experts
  - source fallback slots still fall from 7,679 to 5,561
  - extension pack served 2,118 selected expert slots and opened 1,522
    extension shard handles
  - aggregate wall time improved from about 239.35s baseline to about 228.10s
    with lazy-open extension, a single-run speedup of about 1.05x
  - raw France improved from about 60.04s to 51.07s, tool JSON from about
    71.64s to 65.73s, arithmetic was near flat, and raw fox still slowed
  - decision: lazy-open makes the extension pack a viable profile-gated exact
    cache tier; it is still not compression and not a universal default
- Added a compact extension-slot use summary:
  - artifact:
    `docs/plans/qwen3.6-extension-pack-lazyopen-slot-use-summary.json`
  - uses full-run timing counters for aggregate exact extension hits and
    visible generated-state route rows for slot distribution
  - 138 of the 151 extension slots appear in visible generated-state routes
    across the four saved 32-token traces
  - visible extension hits by case: raw France 1,211, raw fox 109, arithmetic
    51, tool JSON 360
  - full-run timing extension hits by case: raw France 1,335, raw fox 121,
    arithmetic 56, tool JSON 606
  - top visible extension slots by count are `9:0`, `29:232`, `35:152`,
    `7:94`, and `32:171`
  - this explains the profile-gating decision: the pack is useful when many of
    its exact slots fire, but low-hit prompts should stay on exact source
    fallback
- Added an exact extension-pack profile gate artifact:
  - artifact: `docs/plans/qwen3.6-extension-pack-profile-gate.json`
  - rule: enable the extension pack only when the measured extension-hit rate
    over baseline source-fallback slots is at least 30%
  - selected measured cases: raw France and tool JSON
  - disabled measured cases: raw fox and raw arithmetic
  - unknown prompts default to no extension pack
  - this is an exact runtime-cache gate only; source fallback remains enabled
    and compression remains closed
- Wired the profile gate into `tools/qwen_sparse_cached_generate.py` as an
  opt-in runtime selector:
  - new flag: `--auto-extension-profile-gate`
  - gate file: `--extension-profile-gate`, defaulting to
    `docs/plans/qwen3.6-extension-pack-profile-gate.json`
  - exact prompt matches selected by the gate get the extension pack; low-hit
    or unknown prompts use no extension pack
  - explicit `--extension-pack` still overrides the auto selector
  - added selector self-test coverage
- Ran an auto-gate one-token raw-France smoke:
  - artifact:
    `docs/plans/qwen3.6-extension-pack-auto-profile-gate-raw-france-1tok-smoke.json`
  - selector chose `raw-france` and enabled
    `generated_packs/qwen3.6-runtime-hot-missing-extension256-routed`
  - generated `The capital of France is Paris`
  - executed 1,920 / 1,920 selected experts exactly
  - extension pack served 187 selected expert slots, with 127 extension shard
    opens and 148 source-fallback slots
  - missing/skipped experts stayed zero
  - RSS stayed under 8 GiB at 2,822,799,360 bytes
- Ran the disabled branch of the same auto-gate on raw fox:
  - artifact:
    `docs/plans/qwen3.6-extension-pack-auto-profile-gate-raw-fox-1tok-smoke.json`
  - selector matched `raw-fox` and disabled the extension pack because the
    measured extension-hit rate is below the 30% threshold
  - generated `The quick brown fox jumps`
  - executed 1,600 / 1,600 selected experts exactly
  - extension hits and extension shard opens were both zero
  - source fallback handled 128 selected slots exactly
  - missing/skipped experts stayed zero
  - RSS stayed under 8 GiB at 2,804,482,048 bytes
- Added the expected four-case 32-token auto-gate aggregate from measured
  artifacts:
  - artifact:
    `docs/plans/qwen3.6-extension-pack-auto-profile-gate-32tok-expected-summary.json`
  - decisions: enable extension for raw France and tool JSON; disable it for
    raw fox and raw arithmetic
  - all selected artifacts preserve baseline token IDs and exact selected expert
    execution
  - aggregate wall time improves from about 239.35s baseline to about 224.48s
  - extension hits fall to 1,941 because low-hit fox/arithmetic correctly avoid
    the extension pack
  - source fallback slots are 5,738, versus 7,679 baseline and 5,561 when the
    extension pack is forced for every case
- Updated benchmark row summaries to include `extension_pack` and
  `extension_profile_gate_selection`, then ran a two-prompt benchmark-file smoke:
  - artifact:
    `docs/plans/qwen3.6-extension-pack-auto-profile-gate-2prompt-1tok-benchmark-smoke.json`
  - raw France row enables the extension pack and generates `Paris`
  - raw fox row disables the extension pack and generates `jumps`
  - both rows keep exact selected expert execution, zero missing/skipped
    experts, and stay under 8 GiB

### Qwen3.6 First-Token K192 Fallback Analysis

- Added a top-10 K192 source-fallback matrix/action card for the seven-prompt
  first-token benchmark:
  - matrix card: `docs/plans/qwen3.6-first-token-source-fallback-top10-matrix-card.json`
  - policy check: `docs/plans/qwen3.6-first-token-source-fallback-top10-policy-check.json`
  - compact route/matrix action card: `docs/plans/qwen3.6-first-token-source-fallback-top10-route-matrix-card.json`
- The inspected slots are `35:152`, `9:121`, `4:187`, `0:180`, `5:102`,
  `6:85`, `11:194`, `6:187`, `2:181`, and `8:82`; together they account for
  about 4.16 summed source-fallback route mass and 16.875 MiB of exact q4
  payload if cached once.
- Policy result: no pruning is allowed. Nine slots are
  `unknown_requires_fidelity_gate`; `5:102` is an existing
  `cache_prefetch_signal` and remains blocked for pruning.
- Matrix result: the slots remain exact source-fallback/cache-extension targets,
  not compression candidates. q4 entropy is generally high, rank-128/rank-256
  energy is weak, and block-level low-RMS structure is only a future
  teacher-gated block-sparse probe signal.
- Extended `tools/qwen_sparse_cached_generate.py --profile-native-breakdown`
  with derived counters requested by the runtime plan:
  - `native_moe_layer_calls`
  - `native_expert_calls`
  - `native_compute_s`
  - `native_python_dispatch_s_estimate`
  - `q4_load_s`
  - loaded expert-slot counts
  - source/pack loaded bytes
  - this is instrumentation only; the larger `native_moe_layer` fused C
    entrypoint remains the next speed implementation target
- Regenerated
  `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1428.json`
  with the new fields:
  - generated ` Paris`
  - stayed under 8 GiB at 2,943,139,840 bytes RSS
  - executed 1,920/1,920 selected experts exactly with zero missing experts
  - loaded 310 lowbit linears with 1,550 hits and zero evictions
  - recorded 240 MoE layer calls, 1,920 native expert calls, about 7.81s native
    compute, about 0.0069s estimated Python/native dispatch overhead inside the
    native expert wrapper, and about 0.191s q4 load time
  - wall time was about 15.87s in this rerun, so previous faster single-run
    numbers should be treated as run-to-run variance rather than a fixed speed
- Ran the first longer exact native-lowbit raw-France check:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-lowbitlinear1428.json`
  - command used exact top-8 source fallback, native q4 experts, native lowbit
    linears, `--lowbit-linear-cache-mb 1428`, `--q4-cache-mb 0`, and the 8 GiB
    RSS guard
  - output: `The capital of France is Paris, a city renowned for its iconic
    landmarks such as the Eiffel Tower, the Louvre Museum, and the Notre-Dame
    Cathedral. Paris is also famous`
  - generated 32 tokens in about 60.04s, about 0.53 tok/s
  - stayed under 8 GiB at 2,817,589,248 bytes RSS
  - executed 11,840 selected expert calls exactly, with zero missing experts
  - lowbit linear cache loaded 310 entries, hit 11,160 times, and had zero
    evictions
- Derived the matching 32-token route-hotspot summary:
  - artifact: `docs/plans/qwen3.6-raw-france-32tok-route-hotspots-lowbitlinear1428.json`
  - generated-token feedback used 10,240 routed selections over 2,545 unique
    layer/expert slots
  - K192 covered 2,055 unique slots and missed 490, about 826.9 MiB exact q4
    payload if cached once
  - top missing slots by summed route weight were `35:152`, `14:104`, `28:30`,
    `32:171`, `22:181`, `15:237`, `30:235`, and `10:181`
  - a 512 MiB exact source tier covers all missing top-1 uses and about 94.7%
    of missing route mass; this remains exact cache sizing, not compression
- Tested that 512 MiB tier as an exact pinned source cache on the same 32-token
  raw-France run:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-lowbitlinear1428-q4prefetch512.json`
  - compare: `docs/plans/qwen3.6-raw-france-32tok-q4prefetch512-compare.json`
  - generated tokens matched the no-source-cache baseline exactly
  - wall time improved from about 60.04s to 47.96s
  - RSS rose from 2,817,589,248 bytes to 3,278,209,024 bytes, still under 8 GiB
  - source cache ended with 303 pinned entries / 536,150,016 resident bytes,
    2,477 hits, 596 misses, 71 evictions, and 222 skipped insertions
  - decision: good profile-specific exact-cache result; not a global cache
    policy and not compression
- Ran the same exact native-lowbit 32-token baseline on raw fox:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-lowbitlinear1428.json`
  - generated `The quick brown fox jumps over the lazy dog.\nThe quick brown fox
    jumps over the lazy dog.\nThe quick brown fox jumps over the lazy dog.\nThe
    quick brown`
  - generated 32 tokens in about 50.90s, about 0.63 tok/s
  - stayed under 8 GiB at 2,828,533,760 bytes RSS
  - executed 11,520 selected expert calls exactly, with zero missing experts
  - lowbit linear cache loaded 310 entries, hit 10,850 times, and had zero
    evictions
- Derived the matching raw-fox 32-token route-hotspot summary:
  - artifact: `docs/plans/qwen3.6-raw-fox-32tok-route-hotspots-lowbitlinear1428.json`
  - generated-token feedback used 10,240 routed selections over 2,387 unique
    layer/expert slots
  - K192 covered 2,054 unique slots and missed 333, about 561.9 MiB exact q4
    payload if cached once
  - top missing slots by summed route weight were `29:232`, `18:182`, `38:14`,
    `9:121`, `20:193`, `39:61`, `6:242`, and `2:121`
  - a 512 MiB exact source tier would cover all missing top-1 uses and about
    98.4% of missing route mass
- Added a compact France-vs-fox 32-token route comparison:
  - artifact: `docs/plans/qwen3.6-raw-france-fox-32tok-route-compare-lowbitlinear1428.json`
  - France: 2,545 unique slots, 490 K192-missing slots, 826.9 MiB exact q4 gap
  - fox: 2,387 unique slots, 333 K192-missing slots, 561.9 MiB exact q4 gap
  - top-20 K192-missing slots had zero overlap between the two prompts
  - conclusion: exact cache scheduling remains prompt/profile-specific; this is
    not evidence for global pruning or a shared hot-missing compression pack
- Tested the raw-fox 512 MiB exact pinned source-cache tier:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-lowbitlinear1428-q4prefetch512.json`
  - compare: `docs/plans/qwen3.6-raw-fox-32tok-q4prefetch512-compare.json`
  - generated tokens matched the no-source-cache baseline exactly
  - wall time changed from about 50.90s to 50.39s
  - RSS rose from 2,828,533,760 bytes to 3,286,450,176 bytes, still under 8 GiB
  - source cache ended with 303 pinned entries / 536,150,016 resident bytes,
    1,124 hits, 355 misses, and 19 evictions
  - decision: unlike raw France, this is only a marginal speed result; keep
    profile prefetch prompt-gated
- Ran the same exact native-lowbit 32-token baseline on raw arithmetic:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-lowbitlinear1428.json`
  - output preserves the known local source-quality failure: `2 + 2 = 5 is a
    famous example of a mathematical error, often used to illustrate the concept
    of logical fallacies. This equation is not true in standard arithmetic, but
    it`
  - generated 32 tokens in about 56.78s, about 0.56 tok/s
  - stayed under 8 GiB at 2,819,866,624 bytes RSS
  - executed 12,160 selected expert calls exactly, with zero missing experts
  - lowbit linear cache loaded 310 entries, hit 11,470 times, and had zero
    evictions
- Derived the matching raw-arithmetic 32-token route-hotspot summary:
  - artifact: `docs/plans/qwen3.6-raw-arithmetic-32tok-route-hotspots-lowbitlinear1428.json`
  - generated-token feedback used 10,240 routed selections over 2,766 unique
    layer/expert slots
  - K192 covered 2,305 unique slots and missed 461, about 777.9 MiB exact q4
    payload if cached once
  - top missing slots by summed route weight were `27:210`, `25:250`, `35:151`,
    `17:2`, `18:68`, `17:139`, `30:68`, and `14:131`
  - a 512 MiB exact source tier would cover about 93.2% of missing route mass
    and about 99.4% of missing top-1 uses
- Added a compact three-prompt raw 32-token route comparison:
  - artifact: `docs/plans/qwen3.6-raw3-32tok-route-compare-lowbitlinear1428.json`
  - France: 2,545 unique slots, 490 K192-missing slots, 826.9 MiB exact q4 gap
  - fox: 2,387 unique slots, 333 K192-missing slots, 561.9 MiB exact q4 gap
  - arithmetic: 2,766 unique slots, 461 K192-missing slots, 777.9 MiB exact q4
    gap
  - top-20 K192-missing overlap is near-zero: France shares none with fox or
    arithmetic, and fox/arithmetic share only `15:54`
  - conclusion: global hot-missing compression still has no support; exact
    cache schedules need prompt/profile data
- Tested the raw-arithmetic 512 MiB exact pinned source-cache tier:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-lowbitlinear1428-q4prefetch512.json`
  - compare: `docs/plans/qwen3.6-raw-arithmetic-32tok-q4prefetch512-compare.json`
  - generated tokens matched the no-source-cache baseline exactly, preserving
    the same local wrong `5` trajectory
  - wall time improved from about 56.78s to 54.09s
  - RSS rose from 2,819,866,624 bytes to 3,281,043,456 bytes, still under 8 GiB
  - source cache ended with 303 pinned entries / 536,150,016 resident bytes,
    1,804 hits, 587 misses, and 115 evictions
  - raw3 512 MiB profile prefetch result: strong on France, marginal on fox,
    modest on arithmetic; keep it prompt-gated
- Ran a 32-token exact baseline on the structured tool-style raw prompt:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-lowbitlinear1428.json`
  - prompt: `Return only valid JSON with keys location and unit for the weather
    in Paris.`
  - output entered thinking text (`<think>...`) instead of valid JSON, so this
    is prompt/template behavior rather than a runtime failure
  - generated 32 tokens in about 71.64s, about 0.45 tok/s
  - stayed under 8 GiB at 2,832,957,440 bytes RSS
  - executed 15,040 selected expert calls exactly, with zero missing experts
- Derived the matching tool-style route-hotspot summary:
  - artifact: `docs/plans/qwen3.6-tool-json-32tok-route-hotspots-lowbitlinear1428.json`
  - generated-token feedback used 10,240 routed selections over 3,065 unique
    layer/expert slots, the largest working set so far
  - K192 covered 2,611 unique slots and missed 454, about 766.1 MiB exact q4
    payload if cached once
  - top missing slots by summed route weight were `10:196`, `7:125`, `21:254`,
    `35:67`, `1:146`, `21:171`, `23:181`, and `11:78`
  - a 512 MiB exact source tier would cover all missing top-1 uses and about
    90.7% of missing route mass
- Added a raw3+tool 32-token route comparison:
  - artifact: `docs/plans/qwen3.6-raw3-tool-json-32tok-route-compare-lowbitlinear1428.json`
  - tool-style prompt has the largest unique route set at 3,065 slots
  - top-20 K192-missing overlap with raw prompts remains tiny: one shared slot
    with raw France (`20:183`) and zero with raw fox/arithmetic
  - conclusion: prompt-local route/cache behavior still dominates
- Tested the tool-style 512 MiB exact pinned source-cache tier:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-lowbitlinear1428-q4prefetch512.json`
  - compare: `docs/plans/qwen3.6-tool-json-32tok-q4prefetch512-compare.json`
  - generated tokens matched the no-source-cache baseline exactly, preserving
    the same raw-prompt `<think>` trajectory
  - wall time improved from about 71.64s to 66.19s
  - RSS rose from 2,832,957,440 bytes to 3,273,801,728 bytes, still under 8 GiB
  - source cache ended with 303 pinned entries / 536,150,016 resident bytes,
    1,310 hits, 638 misses, and 178 evictions
  - four-prompt 512 MiB profile prefetch result: strong on France, marginal on
    fox, modest on arithmetic, and useful but not decisive on the tool-style
    raw prompt; keep it prompt-gated and exact only
- Added the first native MoE-layer fused q4 path:
  - `tools/qwen_sparse_prefix_trace.py` now exposes native `q4_moe_layer_bf16`
    and batches selected exact q4 experts for one token/layer into one C call
    behind explicit `--native-moe-layer`
  - default `--native-q4-experts` stays on the prior per-expert native path
    because the longer trace below regressed
  - `tools/qwen_sparse_cached_generate.py --profile-native-breakdown` now
    reports actual `native_moe_layer_calls`, `native_moe_layer_expert_slots`,
    `native_moe_layer_s`, and fallback-call counters when present
  - no expert selection semantics changed: exact mode still executes every
    selected top-8 expert, and compression remains closed
  - no-source-cache smoke artifact:
    `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-native-moe-layer-q4cache0.json`
  - comparison:
    `docs/plans/qwen3.6-raw-france-1tok-native-moe-layer-compare.json`
  - generated token matched the prior exact lowbit baseline: ` Paris`
  - executed all 1,920 selected expert slots exactly with 240 native MoE-layer
    calls, zero missing experts, zero Python expert calls, and zero fallback
    expert calls
  - refreshed one-token default-off vs opt-in comparison:
    `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-native-moe-layer-default-off.json`
  - 32-token opt-in artifact:
    `docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-native-moe-layer-lowbitlinear1428.json`
  - 32-token comparison:
    `docs/plans/qwen3.6-raw-france-32tok-native-moe-layer-compare.json`
  - the 32-token run preserved all generated tokens and all 11,840 selected
    expert slots exactly, with zero missing/Python/fallback expert calls
  - wall time regressed from about 60.04s to 65.66s, so `--native-moe-layer`
    remains experimental and off by default
  - 256 MiB source-cache control:
    `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-native-moe-layer.json`
    also preserved exactness but was slower because source-cache load time
    dominated; keep cache policy separate from kernel evaluation
- Added an exact hot-missing merged-pack plan helper:
  - tool: `tools/qwen_build_exact_hotspot_pack_plan.py`
  - artifact: `docs/plans/qwen3.6-runtime-hot-missing-k192-plus256-plan.json`
  - input profile:
    `docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json`
  - selected the top 151 K192-missing source-fallback slots under a 256 MiB
    budget, adding about 254.8 MiB exact q4 payload to the existing K192
    scaffold plan
  - base slots: 7,680; merged slots: 7,831; max layer keep count: 200
  - this is exact cache-extension planning only, not pruning, compression, or
    teacher approval; no merged tensor pack was extracted in this step
- Updated `docs/plans/qwen3.6-current-working-path.md`,
  `docs/plans/qwen3.6-route-firing-summary.md`, and
  `docs/plans/qwen3.6-next-unblock.md` to keep the current next work focused on
  trusted teacher import, layer-level native MoE fusion, better native timing
  counters, longer exact benchmarks, and exact hotspot cache-extension packs.

### Qwen3.6 MLX Runtime Teacher Path

- Saved the MLX-native teacher plan:
  - `docs/plans/qwen3.6-mlx-runtime-teacher-plan.md`
  - treats native MLX as a teacher candidate for the already-quantized Unsloth checkpoint, distinct from the official BF16/FP8 teacher
  - keeps compression frozen until native MLX or official teacher logits/traces are trusted and the exact sparse path matches
- Added a bounded native MLX smoke wrapper:
  - `tools/qwen_mlx_runtime_smoke.py`
  - records module availability, wall time, max RSS, stdout/stderr, return code, and generated text when available
  - local project Python reports `MLX_MISSING` in `docs/plans/qwen3.6-mlx-runtime-smoke-local-python.json`
- Tested native `mlx_lm` in a temporary non-project venv:
  - installed `mlx_lm 0.31.3` in `/tmp/bitai-mlx-venv`
  - one-token smoke against the local Unsloth MLX 4-bit snapshot reached 10,868,162,560 bytes RSS and was killed by the 8 GiB guard
  - artifact: `docs/plans/qwen3.6-mlx-runtime-smoke-tempvenv-1tok.json`
  - conclusion: native MLX is a valid teacher direction, but not currently an in-budget local teacher runtime on this machine
- Updated status reporting:
  - `tools/qwen_current_status.py` now accepts `--mlx-runtime-smoke`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; it records the MLX smoke as present but failed with `RSS_LIMIT`
- Added a low-memory prompted source-q4 MoE smoke:
  - `tools/qwen_prompted_q4_smoke.py`
  - runs one prompted layer with an empty resident pack, exact top-8 routed experts loaded from the existing MLX q4 source tensors, and the shared expert included
  - artifact: `docs/plans/qwen3.6-prompted-q4-smoke-layer0-france.json`
  - result: passed under the 8 GiB cap with 468,008,960 bytes max RSS and 14,155,776 bytes of routed source-q4 payload loaded for the selected top-8 experts
  - caveat: this is embedding-proxy MoE input, not true post-mixer hidden-state routing
  - `tools/qwen_current_status.py` now accepts `--prompted-q4-smoke`
- Added real layer-0 post-mixer mode to the same smoke:
  - `tools/qwen_prompted_q4_smoke.py --post-mixer`
  - artifact: `docs/plans/qwen3.6-prompted-q4-smoke-layer0-postmixer-france.json`
  - result: passed under the 8 GiB cap with 1,062,895,616 bytes max RSS and the same 14,155,776 bytes of routed source-q4 payload loaded
  - selected experts changed to `112, 127, 58, 85, 49, 153, 200, 238`, showing the embedding-proxy route was only a rough proxy
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` to point at the post-mixer smoke
- Extended the prompted q4 smoke across layers 0-3:
  - command: `tools/qwen_prompted_q4_smoke.py --post-mixer --layers 4 --last-tokens 5`
  - artifact: `docs/plans/qwen3.6-prompted-q4-smoke-layers0-3-postmixer-france.json`
  - runs the full 5-token raw prompt through three Gated DeltaNet layers and the first full-attention layer, then exact source-q4 top-8 MoE per layer
  - result: passed under the 8 GiB cap with 912,457,728 bytes max RSS and 256,573,440 bytes of routed source-q4 payload loaded
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` to point at this 4-layer smoke
- Extended the same smoke across layers 0-7:
  - command: `tools/qwen_prompted_q4_smoke.py --post-mixer --layers 8 --last-tokens 5`
  - artifact: `docs/plans/qwen3.6-prompted-q4-smoke-layers0-7-postmixer-france.json`
  - covers two 3:1 hybrid blocks: six Gated DeltaNet layers and two full-attention layers
  - result: passed under the 8 GiB cap with 841,826,304 bytes max RSS and 507,838,464 bytes of routed source-q4 payload loaded
  - unique routed experts by layer: `35, 36, 36, 38, 36, 38, 34, 34`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` to point at this 8-layer smoke
- Ran the same exact source-q4 smoke through all 40 layers:
  - command: `tools/qwen_prompted_q4_smoke.py --post-mixer --layers 40 --last-tokens 5`
  - artifact: `docs/plans/qwen3.6-prompted-q4-smoke-layers0-39-postmixer-france.json`
  - result: passed under the 8 GiB cap with 1,134,936,064 bytes max RSS and 2,316,238,848 bytes of routed source-q4 payload streamed layer-by-layer
  - unique routed experts per layer ranged from 28 to 38, mean 32.725, for the 5-token raw prompt
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` to point at this full-backbone smoke
- Added chunked q8 `lm_head` projection to the same smoke:
  - command: `tools/qwen_prompted_q4_smoke.py --post-mixer --layers 40 --last-tokens 5 --rmsnorm-mode plain --logits-topk 20`
  - artifact: `docs/plans/qwen3.6-prompted-q4-smoke-layers0-39-logits-plain-france.json`
  - result: passed under the 8 GiB cap with 1,371,095,040 bytes max RSS
  - top token is ` Paris` with token id 11751
  - the same run with HF-offset RMSNorm is preserved at `docs/plans/qwen3.6-prompted-q4-smoke-layers0-39-logits-france.json` and produced bad top logits, confirming plain RMSNorm is required for the local source path
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` to point at this full-backbone-plus-logits smoke
- Added minimal greedy decode to the exact source-q4 smoke:
  - command: `tools/qwen_prompted_q4_smoke.py --post-mixer --layers 40 --last-tokens 64 --rmsnorm-mode plain --logits-topk 20 --generate 3`
  - artifact: `docs/plans/qwen3.6-prompted-q4-generate-raw-france-3tok.json`
  - output: `The capital of France is Paris, a`
  - generated tokens: ` Paris`, `,`, ` a`
  - result: passed under the 8 GiB cap with 1,672,298,496 bytes max RSS
  - this decode is intentionally slow and recomputes the full prompt each step; it is a correctness/memory smoke, not the final cached runtime
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` to point at this generation artifact
- Reran cached exact-sparse greedy decode with timing:
  - patched `tools/qwen_sparse_cached_generate.py` to record `wall_s`
  - command uses `--load-missing-experts --direct-q4-experts --q4-cache-mb 0`
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-3tok-directq4-q4cache0-current.json`
  - comparison: `docs/plans/qwen3.6-cached-vs-recompute-current-france-3tok.json`
  - cached output matched recompute exactly: `The capital of France is Paris, a`
  - cached runtime was 28.998s vs 103.180s recompute, about 3.56x faster
  - cached max RSS was 1,785,200,640 bytes under the 8 GiB cap
  - this is cached exact mechanics evidence using the K192 resident scaffold plus exact missing top-8 fallback; it is not an accepted compression result
- Extended the current cached exact-sparse decode to 8 tokens:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-directq4-q4cache0-current.json`
  - comparison: `docs/plans/qwen3.6-cached-current-france-8tok-compare.json`
  - output: `The capital of France is Paris, a city renowned for its iconic`
  - tokens match the current recompute 3-token prefix and the historical exact 8-token output
  - runtime was 55.830s with 1,795,096,576 bytes max RSS under the 8 GiB cap
  - q4 resident cache remained disabled; exact missing top-8 fallback stayed enabled
- Derived cache growth from the current cached 8-token trace:
  - artifact: `docs/plans/qwen3.6-cached-current-france-8tok-cache-estimate.json`
  - K192-missing exact q4 expert slots grew 67 -> 95 -> 128 -> 154 -> 178 -> 204 -> 221 -> 241 across the generated steps
  - total required fallback payload by token 8 was 241 slots / 426,442,752 bytes, with 0 skipped missing slots
  - highest missing-slot pressure was layer 28 with 11 slots; highest missing route-weight pressure was layer 35
  - conclusion: this supports exact on-demand expert-cache sizing only; compression remains closed behind the teacher gate
- Ran route-hotspot analysis on the same current cached 8-token trace:
  - artifact: `docs/plans/qwen3.6-raw-france-current-8tok-route-hotspots.json`
  - generated-token feedback used 2,560 routed calls over 1,264 unique layer/expert slots
  - K192 covered 1,023 slots and missed 241, matching the 426,442,752-byte exact fallback estimate
  - top missing slots by route mass were layer 14 expert 104, layer 28 expert 30, layer 30 expert 235, layer 35 expert 152, and layer 32 expert 171
  - a 128 MiB exact source tier covers 75 missing slots, about 73.0% of missing mass and 91.0% of missing top-1 route uses; 256 MiB covers 151 slots, about 90.5% of missing mass and all missing top-1 uses
  - `tools/qwen_route_hotspots.py` now emits `global_top_missing_slots_by_mass` for single-trace artifacts, so the current raw-France hotspot artifact is consumable by `--q4-prefetch-profile`
  - added the raw-France result to `docs/plans/qwen3.6-route-firing-summary.md`; these are cache/prefetch signals, not pruning acceptance
- Tested a same-LRU eager prefetch policy on the current raw-France 8-token trace:
  - no-prefetch baseline: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-current.json`
  - prefetch run: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch-current.json`
  - comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch256-compare.json`
  - both runs preserved the exact generated tokens: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
  - no-prefetch 256 MiB cache: 533 hits, 355 misses, 204 evictions, 55.11 s, 1,970,274,304 bytes max RSS
  - eager prefetch 256 MiB cache: inserted 76 new slots after prefill, then recorded 601 hits, 438 misses, 287 evictions, 57.35 s, 1,706,131,456 bytes max RSS
  - conclusion: exact eager prefetch is wired and token-faithful, but same-LRU insertion increases churn; do protected-tier or just-in-time prefetch next, not default eager prefetch
- Tested the same profile with pinned exact prefetch:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch256-pin-compare.json`
  - tokens again matched the no-prefetch baseline exactly
  - pinned prefetch protected all 151 resident source slots / 267,190,272 bytes
  - cache stats improved versus no-prefetch to 689 hits, 350 misses, and 96 evictions, with 55.53 s runtime and 1,751,367,680 bytes max RSS
  - because the full 256 MiB source cache was pinned, 103 later insertions were skipped
  - conclusion: protected/pinned exact source slots help, but the default should be a smaller pinned hot tier plus unpinned exact LRU, not pinning the entire source tier
- Tested a smaller 64 MiB pinned hot tier inside the same 256 MiB exact source cache:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch64-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch64-pin-compare.json`
  - tokens again matched exactly
  - protected 37 slots / 65,470,464 bytes and left the rest of the cache unpinned
  - cache stats were 570 hits, 355 misses, and 204 evictions, with 56.08 s runtime and 1,751,810,048 bytes max RSS
  - conclusion: 64 MiB adds hits but does not reduce misses or evictions; useful pinned tier for this trace is larger than 64 MiB or needs just-in-time insertion
- Tested a 128 MiB pinned hot tier inside the same 256 MiB exact source cache:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch128-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch128-pin-compare.json`
  - tokens again matched exactly
  - protected 75 slots / 132,710,400 bytes and left 128 MiB for normal exact LRU behavior
  - cache stats were 615 hits, 348 misses, and 197 evictions, with 56.11 s runtime and 1,864,663,040 bytes max RSS
  - skipped insertions stayed at 0, unlike the fully pinned 256 MiB source tier
  - conclusion: 128 MiB is the first balanced protected-tier point on this trace; it improves cache quality without filling the source cache, but it is not yet a speed result
- Tested a 192 MiB pinned hot tier inside the same 256 MiB exact source cache:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch192-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch192-pin-compare.json`
  - tokens again matched exactly
  - protected 113 slots / 199,950,336 bytes and left about 64 MiB for normal exact LRU behavior
  - cache stats were 660 hits, 341 misses, and 190 evictions, with 54.80 s runtime and 1,847,083,008 bytes max RSS
  - skipped insertions stayed at 0
  - conclusion: 192 MiB is the best exact-cache policy in the current pinned-tier sweep; it improves cache quality more than 128 MiB without saturating the source cache like the fully pinned 256 MiB tier
- Added a compact raw-France exact-cache policy summary:
  - artifact: `docs/plans/qwen3.6-raw-france-current-cache-policy-summary.json`
  - summarizes no-prefetch, pinned64, pinned128, pinned192, and fully pinned source-tier runs
  - machine-readable recommendation is `pinned192`
  - explicitly labels the result as exact-cache policy only, with compression still closed behind `WAITING_FOR_GOLDEN_TEACHER`
- Cross-checked pinned192 on a second raw prompt:
  - baseline: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-q4cache256-current.json`
  - hotspot profile: `docs/plans/qwen3.6-raw-fox-current-8tok-route-hotspots.json`
  - pinned run: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-q4cache256-prefetch192-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-fox-current-8tok-prefetch192-pin-compare.json`
  - summary: `docs/plans/qwen3.6-raw-fox-current-cache-policy-summary.json`
  - generated `The quick brown fox jumps over the lazy dog.\nThe`
  - K192 covered 1,109 of 1,261 generated-feedback slots and missed 152 slots / about 256.5 MiB q4
  - no-prefetch 256 MiB cache recorded 137 hits, 186 misses, 35 evictions, and 51.98 s wall time
  - pinned192 protected 113 slots / 199,950,336 bytes, recorded 252 hits, 184 misses, 33 evictions, 0 skipped insertions, and 45.60 s wall time
  - conclusion: pinned192 also helps on raw fox, so it is the current exact-cache policy to validate on additional prompts; it remains exact sparse runtime evidence, not compression
- Cross-checked pinned192 on raw arithmetic as a counterexample:
  - baseline: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-q4cache256-current.json`
  - hotspot profile: `docs/plans/qwen3.6-raw-arithmetic-current-8tok-route-hotspots.json`
  - pinned run: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-q4cache256-prefetch192-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-arithmetic-current-8tok-prefetch192-pin-compare.json`
  - summary: `docs/plans/qwen3.6-raw-arithmetic-current-cache-policy-summary.json`
  - source-quality summary: `docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json`
  - generated `2 + 2 = 5 is a famous example of a mathematical`; this preserves the known local source-quality failure
  - K192 covered 1,072 of 1,260 generated-feedback slots and missed 188 slots / about 317.25 MiB q4
  - no-prefetch 256 MiB cache recorded 315 hits, 282 misses, 131 evictions, and 57.83 s wall time
  - pinned192 protected 113 slots / 199,950,336 bytes, recorded 420 hits, 290 misses, 139 evictions, 0 skipped insertions, and 61.02 s wall time
  - the no-cache first-token diagnostic still has `5` rank 1 and `4` rank 2, with `5` ahead by about 0.264 logit, so this remains a local source-quality control prompt rather than compression evidence
  - conclusion: pinned192 is not a global default; exact-cache prefetch must be prompt/profile-gated, with plain exact LRU as the fallback policy
- Wired that arithmetic control into the status artifact:
  - `tools/qwen_current_status.py` now accepts `--arithmetic-source-quality`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - status still reports `WAITING_FOR_GOLDEN_TEACHER`, `LOCAL_SOURCE_OK_UNTRUSTED`, and `SPARSE_OK_AGAINST_LOCAL_SOURCE`
- Added a cross-prompt exact-cache policy summary:
  - artifact: `docs/plans/qwen3.6-cross-prompt-exact-cache-policy-summary.json`
  - summarizes raw France, raw fox, and raw arithmetic exact-cache policy outcomes
  - known prompt table: pinned192 for France and fox, no-prefetch for arithmetic
  - unknown prompt default: plain exact LRU
  - conclusion: a global static prefetch rule is not justified from three prompt profiles; keep prefetch profile-gated or move to just-in-time prefetch
- Added a minimal exact-cache policy selector:
  - tool: `tools/qwen_cache_policy_select.py`
  - smoke artifact: `docs/plans/qwen3.6-cache-policy-selector-smoke.json`
  - parser smoke artifact: `docs/plans/qwen3.6-cache-policy-selector-parser-smoke.json`
  - France and fox emit `--q4-cache-mb 256 --q4-prefetch-profile ... --q4-prefetch-budget-mb 192 --q4-prefetch-pin`
  - arithmetic and unknown prompts emit only `--q4-cache-mb 256`
  - verified selector-emitted shell args parse through `tools/qwen_sparse_cached_generate.py --self-test`
  - this keeps the runtime exact and profile-gated without making pinned192 a global default
- Wired the selector into cached generation:
  - `tools/qwen_sparse_cached_generate.py` now accepts `--auto-cache-policy`
  - summary artifact: `docs/plans/qwen3.6-auto-cache-policy-smoke-summary.json`
  - France smoke artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-1tok-auto-policy-smoke.json`
  - raw France selected `pinned192`, generated `The capital of France is Paris`, and peaked at 1,661,386,752 bytes RSS after the phase-telemetry rerun
  - fox smoke artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-1tok-auto-policy-smoke.json`
  - raw fox selected `fox_pinned192`, generated `The quick brown fox jumps`, and peaked at 1,969,602,560 bytes RSS after the phase-telemetry rerun
  - arithmetic smoke artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-1tok-auto-policy-smoke.json`
  - raw arithmetic selected `arithmetic_no_prefetch`, generated `2 + 2 = 5`, and peaked at 1,999,257,600 bytes RSS after the phase-telemetry rerun
  - unknown-prompt smoke artifact: `docs/plans/qwen3.6-sparse-cached-greedy-unknown-once-1tok-auto-policy-smoke.json`
  - unknown prompt selected `no_prefetch_plain_exact_lru`, generated `Once upon a time,`, and peaked at 1,869,512,704 bytes RSS after the phase-telemetry rerun
  - all four auto-policy smoke artifacts now include `q4_cache_phases` telemetry
  - compression gate stayed closed with `WAITING_FOR_GOLDEN_TEACHER`; this is exact runtime wiring only
- Added first-token route contrast for the auto-policy smokes:
  - artifact: `docs/plans/qwen3.6-auto-policy-first-token-route-contrast.json`
  - scope is the last prompt-token route before the first generated token, across raw France, fox, arithmetic, and unknown-once prompts
  - 946 layer/expert slots appeared in only one prompt, while 10 slots appeared in all four prompts
  - no pair had an identical top-8 route in any layer; average top-8 overlap ranged from about 0.078 to 0.188
  - this is route-understanding evidence only, not pruning or compression
- Added K192 coverage for those same first-token routes:
  - artifact: `docs/plans/qwen3.6-auto-policy-first-token-k192-coverage.json`
  - tool-backed artifact: `docs/plans/qwen3.6-auto-policy-first-token-route-hotspots-tool.json`, regenerated with `tools/qwen_route_hotspots.py`
  - K192 covered 923 of 1,088 union selected layer/expert slots, about 84.8%
  - the remaining 165 selected slots would require about 278.4 MiB of exact q4 source fallback if cached once
  - missing slots included 18 top-1 route uses, so missing top-8 experts still cannot be dropped
  - per-prompt missing q4 payload was about 113.1 MiB for France, 67.5 MiB for fox, 74.3 MiB for arithmetic, and 35.4 MiB for unknown-once
- Added a K192 gap budget ladder for the same first-token routes:
  - artifact: `docs/plans/qwen3.6-auto-policy-first-token-k192-gap-budget.json`
  - 64 MiB covers 37 missing slots and all 18 missing top-1 route uses
  - 256 MiB covers 151 of 165 missing slots and about 96.3% of missing summed route weight
  - all missing selected slots need about 278.4 MiB, so 512 MiB covers the full first-token K192 gap
- Tested that 64 MiB first-gap profile as an exact pinned source tier on the unknown prompt:
  - artifact: `docs/plans/qwen3.6-unknown-once-firstgap64-cache-compare.json`
  - generated tokens matched the no-prefetch baseline: `Once upon a time,`
  - `tools/qwen_sparse_cached_generate.py` now records `q4_cache_phases` so prefetch cost is separated from generated-token feedback
  - wall time improved by about 0.08 s, RSS increased by 51,036,160 bytes, and q4 source-load/miss counters rose by 31 entirely during prefetch
  - generated-token feedback misses were unchanged, so this one-token smoke shows prefetch cost but no decode-step cache benefit yet
  - conclusion: the profile works mechanically, but remains a mechanism check, not a default policy
- Added runtime timing instrumentation for the exact cached sparse generator:
  - `tools/qwen_sparse_cached_generate.py` now accepts `--profile-timing`
  - source/packed q4 cache stats now include cumulative `loaded_bytes` and `loaded_entries`
  - smoke artifact: `docs/plans/qwen3.6-runtime-profile-raw-france-1tok-smoke.json`
  - raw France selected `pinned192`, generated `The capital of France is Paris`, stayed under 8 GiB at 1,689,976,832 bytes RSS, and took 27.54 s wall time
  - measured nested sections: prefill 22.42 s, generated-token feedback 3.45 s, sparse MoE 16.91 s, linear mixers 7.08 s, full-attention mixers 1.86 s, lm_head logits 0.87 s, q4 prefetch 0.55 s
  - q4 source cache loaded 396,361,728 bytes total; 72,548,352 bytes were loaded during prefetch and 21,233,664 bytes during generated-token feedback
  - conclusion: the first measured bottleneck is sparse MoE/direct-q4 expert execution, so native fused q4 expert kernels remain the right speed milestone after teacher validation
- Added per-expert q4 stage timing to the existing q4 matvec probe:
  - `tools/qwen_q4_matvec_probe.py` now reports dequant-only time, direct gate/up/down projection time, and 8 GiB RSS status
  - artifact: `docs/plans/qwen3.6-q4-expert-stage-profile-layer30-expert160-batch1.json`
  - layer 30 expert 160 uses 1,769,472 bytes as q4 payload and 12,582,912 bytes when dequantized
  - 50-iteration batch-1 profile stayed under 8 GiB at 285,016,064 bytes RSS
  - per expert call: dense matvec after dequantization took about 0.054 ms, dequant-each-call took about 2.10 ms, and Python direct-q4 took about 1.58 ms
  - direct q4 stayed numerically close to dense with max abs diff about 7.45e-8 and rel L2 about 5.05e-7
  - direct q4 projection stages were roughly balanced at about 0.49 ms each for gate, up, and down, confirming the bottleneck is repeated Python/Torch q4 unpack/projection work rather than a single anomalous projection
- Added a tiny native C q4 projection microkernel to the same probe:
  - enabled only with `tools/qwen_q4_matvec_probe.py --native-c`; no runtime path uses it yet
  - artifact: `docs/plans/qwen3.6-q4-expert-native-c-stage-profile-layer30-expert160-batch1.json`
  - optimized C path precomputes per-group input sums and unrolls the 8 q4 nibbles per uint32 word
  - 50-iteration batch-1 native profile stayed under 8 GiB at 284,442,624 bytes RSS
  - native gate+up+down q4 projection sum was about 0.513 ms per expert call versus about 1.54 ms for the Python/Torch direct-q4 stage timing in the same run, about 3.0x faster
  - native output stayed close to Python direct q4 with max abs diff about 1.01e-7 and rel L2 about 6.22e-7
  - caveat: this is a probe microkernel, not wired into sparse generation
- Added a fused native C full-expert microprobe:
  - artifact: `docs/plans/qwen3.6-q4-expert-native-c-fused-profile-layer30-expert160-batch1.json`
  - the C path now has a full expert call for `down(silu(gate(x)) * up(x))`, keeping gate/up/mid buffers inside C
  - 50-iteration batch-1 fused profile stayed under 8 GiB at 286,212,096 bytes RSS
  - fused native expert took about 0.465 ms per expert call versus about 1.59 ms for Python direct q4 in the same run, about 3.4x faster
  - fused native output stayed close to Python direct q4 with max abs diff about 9.45e-8 and rel L2 about 6.07e-7
  - caveat: this is still a probe; generation wiring waits for the exact sparse fidelity gate
- Wired the fused native q4 expert path into sparse execution behind an explicit opt-in flag:
  - `tools/qwen_sparse_prefix_trace.py`, `tools/qwen_sparse_decode_cache_parity.py`, `tools/qwen_sparse_cached_generate.py`, and `tools/qwen_sparse_fidelity_check.py` now accept/use `--native-q4-experts`
  - default behavior is unchanged; native q4 is used only with `--direct-q4-experts --native-q4-experts`
  - 4-layer sparse decode cache parity artifact: `docs/plans/qwen3.6-sparse-decode-cache-parity-4layer-nativeq4-smoke.json`
  - the parity smoke passed under 8 GiB at 1,135,476,736 bytes RSS with final hidden rel L2 about 1.19e-6 and route exact match 1.0
  - 40-layer cached generation artifact: `docs/plans/qwen3.6-runtime-profile-raw-france-1tok-nativeq4-smoke.json`
  - native q4 generated the same raw-France token as the Python direct-q4 baseline: `The capital of France is Paris`
  - wall time improved from 27.54 s to 25.57 s, while sparse MoE timing improved from 16.91 s to 14.25 s; peak RSS stayed under 8 GiB at 1,691,795,456 bytes
  - full 40-layer raw-France sparse fidelity artifact: `docs/plans/qwen3.6-sparse-fidelity-nativeq4-france-full40.json`
  - native q4 passed exact local sparse fidelity with top-token match, rank regression 0, score drop 0.0, top-20 overlap 1.0, top-256 JS about 6.0e-13, final hidden rel L2 about 1.10e-6, route exact match 1.0, and peak RSS 2,025,914,368 bytes
  - full 40-layer raw-3 sparse fidelity artifact: `docs/plans/qwen3.6-sparse-fidelity-nativeq4-raw3-full40.json`
  - native q4 passed exact local sparse fidelity on raw France, fox, and arithmetic under 8 GiB with peak RSS 2,046,935,040 bytes
  - all three cases had top-token match, rank regression 0, top-20 overlap 1.0, route exact match 1.0, and no missing experts
  - worst final hidden rel L2 was about 1.32e-6; worst top-256 JS was about 6.0e-13
  - arithmetic still preserves the local source-quality failure where top token is `5`, not target `4`
  - caveat: this is an exact local sparse runtime optimization, not compression or trusted-teacher evidence
- Ran the native q4 path on the current raw-France 8-token pinned192 exact-cache policy:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-nativeq4-q4cache256-prefetch192-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-france-current-8tok-nativeq4-compare.json`
  - native q4 preserved the exact 8-token output: `The capital of France is Paris, a city renowned for its iconic`
  - wall time improved from 54.80 s to 51.18 s, about 3.62 s faster
  - peak RSS stayed under 8 GiB and decreased from 1,847,083,008 bytes to 1,701,216,256 bytes in this run
  - q4 cache counters were unchanged at 660 hits, 341 misses, and 190 evictions, so the speed delta is from native q4 execution, not a changed cache policy
  - caveat: exact local runtime comparison only; compression and teacher gates remain closed
- Ran the native q4 path on the current raw-fox 8-token pinned192 exact-cache policy:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-nativeq4-q4cache256-prefetch192-pin-current.json`
  - comparison: `docs/plans/qwen3.6-raw-fox-current-8tok-nativeq4-compare.json`
  - native q4 preserved the exact 8-token output: `The quick brown fox jumps over the lazy dog.\nThe`
  - wall time moved from 45.60 s to 46.40 s, so this prompt is token-faithful but not a speed win
  - peak RSS stayed under 8 GiB and decreased from 1,779,073,024 bytes to 1,748,238,336 bytes in this run
  - q4 cache counters were unchanged at 252 hits, 184 misses, and 33 evictions
  - caveat: exact local runtime comparison only; compression and teacher gates remain closed
- Ran the native q4 path on the current raw-arithmetic 8-token no-prefetch exact-cache policy:
  - artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-nativeq4-q4cache256-current.json`
  - comparison: `docs/plans/qwen3.6-raw-arithmetic-current-8tok-nativeq4-compare.json`
  - native q4 preserved the exact 8-token output: `2 + 2 = 5 is a famous example of a mathematical`
  - wall time improved from 57.83 s to 51.72 s, about 6.12 s faster
  - peak RSS stayed under 8 GiB and decreased from 2,019,508,224 bytes to 1,744,535,552 bytes in this run
  - q4 cache counters were unchanged at 315 hits, 282 misses, and 131 evictions
  - caveat: this deliberately preserves the known local source-quality failure where `5` beats `4`; it is exact runtime evidence only, not model-quality or compression evidence
- Added a compact native q4 cross-prompt runtime summary:
  - artifact: `docs/plans/qwen3.6-nativeq4-cross-prompt-runtime-summary.json`
  - covers raw France, raw fox, and raw arithmetic 8-token exact sparse cached generation
  - all three native q4 runs match the Python direct-q4 token trajectories exactly and leave q4 cache counters unchanged
  - total wall time moved from 158.23 s to 149.30 s, a 5.65% aggregate improvement across the three checked prompts
  - total peak-RSS delta was -451,674,112 bytes across the three runs
  - caveat: compression and teacher gates remain closed
- Added a compact native q4 route-firing summary from the same three traces:
  - artifact: `docs/plans/qwen3.6-nativeq4-route-firing-summary.json`
  - each 8-token prompt touches about 1,260 unique layer/expert slots, about 49.3% of the 2,560 selected top-8 slots
  - the three-prompt union has 2,834 unique layer/expert slots, but only 170 are shared by all three prompts
  - mean top-1 route stability per layer ranges from 0.375 to 0.444 across the three prompts
  - conclusion: decoded-token routes remain prompt-local and moderately unstable, so exact on-demand loading is still the right local path
- Added a hot expert firing summary from the same native q4 traces:
  - artifact: `docs/plans/qwen3.6-nativeq4-hot-expert-firing-summary.json`
  - 50% route mass needs 203-208 layer/expert slots per prompt; 95% route mass needs 1,028-1,031 slots
  - only 170 of 2,834 global unique slots appear in all three prompts, while 2,053 appear in one prompt only
  - top route-mass slots differ by prompt: France peaks at layer 14 expert 104, fox at layer 13 expert 70, and arithmetic at layer 18 expert 30
  - caveat: these are exact-cache and interpretability rankings, not pruning acceptance
- Added an exact q4 cache budget ladder from the same hot-slot data:
  - artifact: `docs/plans/qwen3.6-nativeq4-exact-cache-budget-ladder.json`
  - uses the measured 1,769,472-byte q4 routed layer/expert slot
  - 95% observed route mass costs about 1.69-1.70 GiB per 8-token raw prompt
  - the full observed active sets cost about 2.08 GiB per prompt, while the three-prompt union costs about 4.67 GiB
  - caveat: exact cache sizing only; retained route mass is not a fidelity gate
- Added a mixed raw+structured native q4 route working-set summary:
  - artifact: `docs/plans/qwen3.6-nativeq4-mixed-prompt-route-working-set-summary.json`
  - covers three raw 8-token traces plus the structured no-thinking tool JSON 12-token trace
  - the four traces use 11,520 selected top-8 slots over 3,788 unique layer/expert slots
  - the exact q4 union working set costs about 6.24 GiB, still under the 8 GiB target
  - only 62 slots appear in all four cases; 2,558 slots appear in one case only
  - K192 covers 3,080 union slots and misses 708 slots, about 1.17 GiB of exact fallback payload
- Added a current cache-priority plan for the MLX q4 exact runtime:
  - artifact: `docs/plans/qwen3.6-current-cache-priority-plan.json`
  - reduces the 10 current action-gate slots into exact cache tiers, not compression tiers
  - `22:181` and `31:8` are protected exact routes when selected
  - `7:125`, `20:183`, `21:171`, `5:102`, `14:104`, and `30:223` are exact source-fallback/prefetch leads
  - `39:110` and `26:61` are exact packed-schedule resident leads
  - the full action-gate priority set is about 16.875 MiB at the measured q4 slot size
  - compression remains closed: every row has `compression_approved=false`
- Added an exact cache-priority consumer to `tools/qwen_sparse_cached_generate.py`:
  - new flags: `--cache-priority-plan` and `--cache-priority-budget-mb`
  - selected rows are loaded exactly into the existing source/packed q4 caches and pinned
  - the loader rejects any cache-priority plan with `compression_allowed=true` or row-level `compression_approved=true`
  - self-test covers source and packed priority rows without loading the model
- Ran the cache-priority runtime smoke:
  - artifact: `docs/plans/qwen3.6-cache-priority-plan-runtime-smoke.json`
  - one-token raw France run generated ` Paris`
  - loaded and pinned all 10 exact priority slots: 8 source slots and 2 packed slots
  - peak RSS was 1,456,717,824 bytes, within the 8 GiB guard
  - `compression_candidate=false` and `compression_allowed=false`
- Added the paired no-priority baseline and comparison:
  - baseline artifact: `docs/plans/qwen3.6-cache-priority-plan-baseline-smoke.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-plan-runtime-compare.json`
  - both runs generated the same one-token text, `The capital of France is Paris`
  - with 128 MiB source q4 cache and 16 MiB packed q4 cache, priority preloading increased source q4 misses by 25 and source evictions by 25, plus 2 packed misses/evictions
  - conclusion: the priority plan is exact protected-slot pinning and circuit-cache guidance, not a proven default speed policy
- Ran a 3-token priority compare with a larger cache:
  - baseline artifact: `docs/plans/qwen3.6-cache-priority-plan-baseline-3tok-cache256-32.json`
  - priority artifact: `docs/plans/qwen3.6-cache-priority-plan-priority-3tok-cache256-32.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-plan-3tok-cache256-32-compare.json`
  - both runs generated `The capital of France is Paris, a`
  - priority preloading was about 4.7 seconds faster in this single run at 256 MiB source / 32 MiB packed cache
  - RSS rose by about 96 MB and cache misses/evictions still increased slightly, so this remains conditional exact-cache evidence, not a default policy
- Ran the same priority compare on a second raw prompt:
  - baseline artifact: `docs/plans/qwen3.6-cache-priority-plan-raw-fox-baseline-3tok-cache256-32.json`
  - priority artifact: `docs/plans/qwen3.6-cache-priority-plan-raw-fox-priority-3tok-cache256-32.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-plan-raw-fox-3tok-cache256-32-compare.json`
  - both runs generated `The quick brown fox jumps over the`
  - priority preloading was about 3.65 seconds faster in this single run
  - RSS rose by about 30 MB, with 8 extra exact source loads and 2 extra packed loads/evictions
  - conclusion stays prompt/profile-gated exact pinning, not automatic policy
- Ran the arithmetic negative-control priority compare:
  - baseline artifact: `docs/plans/qwen3.6-cache-priority-plan-raw-arithmetic-baseline-3tok-cache256-32.json`
  - priority artifact: `docs/plans/qwen3.6-cache-priority-plan-raw-arithmetic-priority-3tok-cache256-32.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-plan-raw-arithmetic-3tok-cache256-32-compare.json`
  - both runs generated the same weak local-source text, `2 + 2 = 5 is`
  - priority preloading was about 1.14 seconds slower and added 10 source misses/evictions plus 2 packed misses/evictions
  - this confirms the current priority list is a prompt/profile-gated exact pinning tool, not an automatic cache policy
- Added a cross-prompt cache-priority summary:
  - artifact: `docs/plans/qwen3.6-cache-priority-cross-prompt-summary.json`
  - folds the France, raw-fox, and arithmetic 3-token compares into one decision artifact
  - all outputs were preserved and all runs stayed under 8 GiB
  - priority preloading was faster in 2 checks and slower in 1
  - aggregate cache pressure rose: +21 source misses, +13 source evictions, +6 packed misses, and +6 packed evictions
  - decision stays exact protected-slot pinning only, not default cache policy
- Added a priority-slot route-use summary:
  - artifact: `docs/plans/qwen3.6-cache-priority-slot-use-summary.json`
  - mines generated-step `last_token_routes` from the three priority runs
  - 5 of 10 priority slots appear in the logged decode route states: `20:183`, `14:104`, `31:8`, `22:181`, and `5:102`
  - all appearances are in raw France; raw fox and arithmetic do not use the priority slots in the logged decode route states
  - scope caveat: this does not cover every prompt-prefill route, so unseen slots are not pruning candidates
- Added a reduced decode-seen exact priority plan:
  - plan artifact: `docs/plans/qwen3.6-cache-priority-decode-seen-plan.json`
  - run artifact: `docs/plans/qwen3.6-cache-priority-decode-seen-raw-france-3tok-cache256-32.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-decode-seen-raw-france-3tok-compare.json`
  - keeps only the 5 logged decode priority slots, all exact source q4 slots, for 8.4375 MiB
  - preserved `The capital of France is Paris, a`
  - in this single run it was about 5.18s faster than baseline and about 0.47s faster than the full 10-slot priority plan
  - RSS was lower than both baseline and full priority, and it avoided the full plan's extra source/packed misses and evictions
  - conclusion: useful prompt-specific exact pinning evidence, not pruning or general cache policy
- Extended the reduced decode-seen priority comparison across raw prompts:
  - raw-fox run: `docs/plans/qwen3.6-cache-priority-decode-seen-raw-fox-3tok-cache256-32.json`
  - raw-fox compare: `docs/plans/qwen3.6-cache-priority-decode-seen-raw-fox-3tok-compare.json`
  - arithmetic run: `docs/plans/qwen3.6-cache-priority-decode-seen-raw-arithmetic-3tok-cache256-32.json`
  - arithmetic compare: `docs/plans/qwen3.6-cache-priority-decode-seen-raw-arithmetic-3tok-compare.json`
  - aggregate summary: `docs/plans/qwen3.6-cache-priority-decode-seen-cross-prompt-summary.json`
  - the reduced 5-slot source-only plan preserved France, fox, and arithmetic outputs
  - it was faster than both no-priority and full 10-slot priority in all three single-run checks
  - aggregate wall-time deltas were about -16.82s versus baseline and -9.60s versus full priority; max RSS was about 1.64 GB
  - still prompt/profile-gated because the plan comes from logged decode routes, not full prefill coverage or a trusted teacher
- Ran the reduced decode-seen priority plan on an 8-token native-q4 raw-France check:
  - native-q4 baseline: `docs/plans/qwen3.6-cache-priority-nativeq4-raw-france-8tok-baseline-q4cache256.json`
  - reduced run: `docs/plans/qwen3.6-cache-priority-decode-seen-nativeq4-raw-france-8tok-q4cache256.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-decode-seen-nativeq4-raw-france-8tok-compare.json`
  - output stayed `The capital of France is Paris, a city renowned for its iconic`
  - reduced plan was about 0.63 seconds faster than no-priority native q4
  - q4 misses/evictions stayed unchanged at 355/204, but RSS rose by about 78 MB
  - conclusion remains a tiny exact pinning hint, not automatic speed policy
  - updated `docs/plans/qwen3.6-current-working-path.md` and `docs/plans/qwen3.6-route-firing-summary.md`
- Added a reduced decode-seen matrix/route card:
  - artifact: `docs/plans/qwen3.6-cache-priority-decode-seen-matrix-route-card.json`
  - folds the 5-slot exact priority plan, slot-use summary, runtime compares, policy gate, circuit ledger, and q4 matrix evidence into one compact card
  - selected slots are `22:181`, `31:8`, `20:183`, `5:102`, and `14:104`, totaling 8.4375 MiB exact q4
  - all rows keep `compression_approved=false`; q4 entropy is dense-looking, rank-128/rank-256 energy is weak, and only `5:102` / `14:104` show possible future per-projection block-sparse hints
  - conclusion: keep the five slots as exact prompt/profile-gated pinning hints until trusted teacher and sparse-fidelity gates pass
- Checked the reduced decode-seen plan on an unknown prompt:
  - baseline: `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-once-baseline-3tok-cache256-32.json`
  - reduced-priority run: `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-once-priority-3tok-cache256-32.json`
  - compare artifact: `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-once-3tok-compare.json`
  - route-use summary: `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-route-use-summary.json`
  - both runs generated `Once upon a time, there was` under the 8 GiB guard
  - the reduced plan inserted 5 exact source-q4 priority slots, moving misses from 124 to 129 with zero evictions; this confirms exact pinning mechanics but not a universal resident-core policy
  - none of the 5 priority slots fired in the unknown prompt generated-step routes
- Updated the next-unblock note:
  - `docs/plans/qwen3.6-next-unblock.md` now records native `mlx_lm` as an over-budget teacher candidate on this machine and keeps manual exact source-q4 execution from the MLX checkpoint as the current local runtime mechanics path
- Added the standardized exact-runtime benchmark hook:
  - prompt file: `docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl`
  - smoke prompt file: `docs/plans/qwen3.6-runtime-benchmark-smoke-prompts.jsonl`
  - smoke artifact: `docs/plans/qwen3.6-runtime-benchmark-smoke.json`
  - `tools/qwen_sparse_cached_generate.py` now accepts `--benchmark-file` JSONL rows with `name`, `prompt`, and optional `generate`
  - benchmark mode reuses the existing exact cached sparse `run()` path, resets q4 caches per case, and emits summarized wall time, RSS, cache stats, token IDs, generated suffix, and tokens/sec
  - this is for longer exact-runtime comparisons before more cache-policy tuning or native layer-level MoE work; it does not open compression
  - smoke result: raw France generated ` Paris`, unknown prose generated `,`, max RSS was 1,768,636,416 bytes, and `compression_candidate=false`
  - checks: `python3 -m py_compile tools/qwen_sparse_cached_generate.py`; `python3 tools/qwen_sparse_cached_generate.py --self-test`
- Added compact native sparse-MoE breakdown profiling:
  - `tools/qwen_sparse_cached_generate.py` now accepts `--profile-native-breakdown`, which enables timing and emits `native_breakdown`
  - `tools/qwen_sparse_prefix_trace.py` now records fused native q4 expert time, the narrower fused native C-kernel time, Python q4 expert time, sparse-MoE phase times for norm/router/top-k, routed loop, shared expert, and shared gate, plus q4 cache get/load timing and direct packed-payload read timing
  - exact packed q4 payload loading now reuses the layer shard handle inside each MoE layer call and materializes contiguous layer-local slices instead of cloning every packed payload
  - smoke artifact: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok.json`
  - exact native-q4 raw-France 1-token result: generated ` Paris`, stayed under 8 GiB at 1,925,414,912 bytes RSS, executed all 1,920 selected expert slots exactly, and reported about 10.02s sparse-MoE time
  - sparse-MoE phase split: about 1.08s norm/router/top-k, 5.65s routed loop, 2.74s shared expert, and 0.61s shared gate
  - routed-loop load/kernel split: 1,585 packed q4 payload reads took about 0.13s, 335 source-fallback slots produced about 2.32s of source q4 cache get/load time, and the fused native C q4 kernel counter was about 3.05s
  - conclusion: next speed work should target source-cache load reduction, layer-level MoE fusion, shared-expert timing, and Python dispatch
- Tested the existing global packed q4 cache as an exact runtime control:
  - artifact: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedcache3072.json`
  - command used `--q4-cache-packed-experts --packed-q4-cache-mb 3072` with exact source fallback and native q4 experts
  - output and exact slot counts were preserved: generated ` Paris`, executed 1,920/1,920 selected expert slots, and had zero missing experts
  - packed payload loads fell from 1,585 to 1,036, but wall time rose to about 27.58s and RSS rose to 2,191,474,688 bytes
  - conclusion: this cache is not the default speed path for the short exact smoke; keep the handle-reuse path and target batching/fusion instead
- Tested the existing per-layer packed q4 cache as a second exact runtime control:
  - artifact: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedlayer2048.json`
  - command used `--q4-cache-packed-experts --packed-q4-layer-cache-mb 2048`
  - output and exact slot counts were again preserved: generated ` Paris`, executed 1,920/1,920 selected expert slots, and had zero missing experts
  - packed payload loads again fell from 1,585 to 1,036, but wall time was about 25.85s and RSS rose to 2,424,242,176 bytes
  - conclusion: per-layer packed caching is also not the default for this short exact smoke
- Tested the existing native low-bit linear path as the next exact runtime control:
  - artifact: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1536.json`
  - command used `--native-lowbit-linear --lowbit-linear-cache-mb 1536` with exact source fallback and native q4 experts
  - output and exact slot counts were preserved: generated ` Paris`, executed 1,920/1,920 selected expert slots, and had zero missing experts
  - wall time fell from about 20.14s to about 10.61s while RSS stayed under 8 GiB at 3,035,136,000 bytes
  - main improvements: linear mixers fell to about 1.21s, full attention to about 0.30s, shared expert to about 0.20s, and router/top-k to about 0.17s
  - conclusion: use native low-bit linear as the current exact speed baseline before adding new kernels
- Tightened the native low-bit linear cache budget on the same exact one-token smoke:
  - artifacts: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear768.json`, `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1428.json`, and `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1440.json`
  - 768 MiB stayed exact but had zero lowbit cache hits and 1,691 evictions, so it is below the useful floor
  - 1428 MiB stayed exact, loaded 310 lowbit linears, hit 1,550 times, had zero evictions, and used 1,497,088,000 resident cache bytes against a 1,497,366,528-byte budget
  - 1440 MiB and 1536 MiB are larger no-eviction controls; 1428 MiB is the tight current one-token cache floor
  - 1428 MiB stayed exact in repeated single-run smokes; the latest regenerated profiler artifact recorded 2,943,139,840 bytes RSS and about 15.87s wall time, so wall-time comparisons should use fresh paired runs rather than a single historical value
- Reran the two-prompt exact benchmark smoke with the 1428 MiB native-lowbit setting:
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-smoke-lowbitlinear1428.json`
  - `tools/qwen_sparse_cached_generate.py --benchmark-file` summaries now include lowbit linear cache hits/misses/evictions
  - raw France generated ` Paris` in about 10.42s at 3,022,454,784 bytes RSS
  - unknown prose generated `,` in about 8.64s at 3,142,008,832 bytes RSS
  - both rows had zero missing experts, exact selected expert execution, native lowbit linear calls, and zero lowbit cache evictions
- Added a seven-prompt first-token exact benchmark for the same 1428 MiB native-lowbit setting:
  - prompt file: `docs/plans/qwen3.6-runtime-benchmark-first-token-prompts.jsonl`
  - artifact: `docs/plans/qwen3.6-runtime-benchmark-first-token-lowbitlinear1428.json`
  - benchmark summaries now include compact last-token route summaries with selected slot counts, unique layer/expert slots, distinct expert IDs, and top slots by router weight
  - all seven rows stayed under 8 GiB, had zero missing experts, exact selected expert execution, native lowbit linear calls, and zero lowbit cache evictions
  - first generated tokens: raw France ` Paris`, raw fox ` jumps`, arithmetic `5`, tool JSON `\n\n`, instruction France `\n\n`, coding ` a`, unknown prose `,`
  - each first-token decision used 320 layer/expert slots and 165-175 distinct expert IDs; the top weighted slots were prompt-specific (`21:95`, `13:70`, `18:30`, `33:127`, `38:209`, `12:16`, `1:214`)
  - arithmetic remains the known local source-quality failure; this artifact is exact runtime coverage, not compression approval
- Aggregated exact first-token route overlap across the seven benchmark prompts:
  - artifact: `docs/plans/qwen3.6-first-token-route-overlap-lowbitlinear1428.json`
  - total selected slots: 2,240; unique layer/expert union: 1,664
  - only five slots appeared in all seven prompts: `16:130`, `21:95`, `33:127`, `38:209`, and `9:95`
  - 1,291 slots appeared in exactly one prompt; the closest prompt pair was tool JSON vs instruction France with Jaccard 0.322
  - conclusion: first-token routing is strongly prompt-local, so exact cache scheduling remains more defensible than static global pruning
- Added matrix cards for the five first-token shared-all slots:
  - matrix artifact: `docs/plans/qwen3.6-first-token-shared-slot-matrix-card.json`
  - compact route/matrix artifact: `docs/plans/qwen3.6-first-token-shared-slot-route-matrix-card.json`
  - q4 code entropy remains high, about 3.68-3.71 bits
  - rank-128 energy is weak, about 0.469-0.582; rank-256 is about 0.740-0.805
  - conclusion: these five slots are cross-prompt exact-cache anchors, not low-rank or block-sparse compression approvals
- Added a cache-action card for those same five shared slots:
  - policy artifact: `docs/plans/qwen3.6-first-token-shared-slot-policy-check.json`
  - action artifact: `docs/plans/qwen3.6-first-token-shared-slot-cache-action-card.json`
  - all five are already packed-resident in the current K192 scaffold, so no source fallback prefetch is needed for them
  - runtime action is `protect_packed_exact_when_selected`; compression remains unapproved
- Added weighted K192 coverage for the seven first-token prompts:
  - artifact: `docs/plans/qwen3.6-first-token-k192-coverage-lowbitlinear1428.json`
  - benchmark route summaries now include per-slot router weights
  - K192 covers 1,930 of 2,240 selected first-token slots and about 87.3% of route mass
  - exact source fallback is still 310 selected slots / 271 unique union slots, about 457.3 MiB of q4 payload
  - conclusion: K192 is a useful resident scaffold, not a closed route set; exact missing-top8 source fallback remains mandatory

## 2026-07-01

### Qwen3.6 MoE Compression Work

- Changed the active Qwen3.6 plan to correctness-first:
  - freeze new static K192/K224/K256 pack generation
  - treat current local source-top8 as `BROKEN_SOURCE` until matched against a trusted teacher
  - treat prompt-exact sparse cache as `SPARSE_OK_BUT_SOURCE_BAD` where it preserves bad source behavior
  - retained routed mass is no longer an acceptance gate
  - required order is now trusted teacher -> local source match -> source-streamed exact sparse match -> compressed candidate match
- Added golden-teacher prompt and comparator scaffolding:
  - `docs/plans/qwen3.6-golden-prompts.jsonl`
  - `tools/qwen_compare_source_to_golden.py`
  - prompt set covers raw completion, Q/A, official no-thinking chat, thinking chat, tool-style, coding, and multilingual cases
  - comparator supports future `golden/final_logits_top1024.json`
  - comparator also supports `final_logits_top1024.npy` shaped `[cases, topk, 2]` as token id / score
  - comparator reports top-token match, top-20 overlap, top-256 JS divergence, and target-rank delta; teacher target rank is derived from the golden top-k when present
  - comparator now loads `forward_input_ids.json` or `input_ids.npy`/`attention_mask.npy` from the golden dump and fails cases where local tokenization does not match the teacher forward IDs
  - comparator now consumes optional `per_layer_router_top8.npy` teacher traces and reports/enforces last-token route overlap, route top-1 match rate, exact route match rate, and worst layer
  - comparator now also reports last-token route-weight drift when `per_layer_router_weights.npy` is present
  - comparator now consumes optional `final_hidden_last.npy` and `per_layer_last_hidden_norms.npy`, reports final hidden relative L2 plus per-layer norm drift, and enforces them with `--max-hidden-rel-l2` / `--max-layer-norm-relerr`
  - comparator now requires router traces, route weights, hidden traces, per-layer norms, and teacher input IDs by default; `--allow-incomplete-golden` is only for logits-only debugging
  - golden sanity and source-vs-golden artifacts now must cover the full 10-case prompt set before opening the compression gate
  - self-test passes
- Added golden-teacher prompt-ID dump tooling:
  - `tools/qwen_dump_prompt_ids.py`
  - generated `docs/plans/qwen3.6-golden-prompt-ids/`
  - files: `prompts.jsonl`, `input_ids.npy`, `attention_mask.npy`, `cache_position.npy`, `lengths.npy`, `prompt_tokens.json`, `manifest.json`
  - dump uses the local official `AutoTokenizer.from_pretrained(..., trust_remote_code=True)` path
  - case count: 10
  - max padded length: 29
  - left padding with pad token id 248055
  - prompt lengths: 5, 4, 5, 9, 12, 19, 17, 29, 23, 5
  - artifact size is about 32 KB
  - self-test and array validation pass
- Added official-runtime golden teacher dump tooling:
  - `tools/qwen_dump_golden_teacher.py`
  - consumes `docs/plans/qwen3.6-golden-prompt-ids/`
  - now copies `input_ids.npy`, `attention_mask.npy`, `cache_position.npy`, `position_ids.npy`, and `lengths.npy` into the golden output for an auditable wrapper-level artifact
  - writes `forward_input_ids.json` with the exact unpadded token IDs fed to the official wrapper
  - writes `golden/qwen3.6-official/final_logits_top1024.json`
  - also writes token-id / score `.npy` arrays for the comparator
  - optional `--dump-traces` writes `final_hidden_last.npy`, `per_layer_last_hidden_norms.npy`, `per_layer_router_top8.npy`, and `per_layer_router_weights.npy`
  - `--dump-traces` now fails during the official dump if hidden or router traces are not returned for every prompt
  - fixed `per_layer_router_weights.npy` to store softmax router probabilities, optionally renormalized over selected top-k, instead of normalized raw router logits
  - `tools/qwen_check_golden_sanity.py` now rejects malformed router-weight traces: wrong shape, non-finite values, negative weights, empty active rows, or active row sums above 1
  - `tools/qwen_check_golden_sanity.py` now requires hidden/router trace files by default; `--allow-missing-traces` is only for logits-only debugging
  - shared loader now auto-selects `AutoModelForImageTextToText` for `Qwen3_5MoeForConditionalGeneration` configs, keeps `AutoModelForCausalLM` for causal configs, and exposes `--auto-class` to force either path
  - clears wrapper `rope_deltas` before each independent prompt to avoid state leakage across golden cases
  - intended to run on a trusted official Transformers/vLLM-class runtime with enough memory, not as a local 8 GB source-path substitute
  - self-test passes
- Added a golden-teacher readiness artifact:
  - `docs/plans/qwen3.6-golden-teacher-readiness.json`
  - records prompt-ID file checksums, prompt lengths, wrapper fields, and the exact external official-dump command
  - added `docs/plans/qwen3.6-golden-teacher-handoff.md`
  - added copyable handoff bundle `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` with prompt IDs and the golden dump/sanity/comparator tools
  - added `tools/qwen_import_golden_return.py` to safely unpack the returned official archive and run golden sanity, source-vs-golden, and gate-status checks in order
  - importer now rejects returned archives missing `golden/qwen3.6-official/manifest.json` or `docs/plans/qwen3.6-official-cache-parity.json` before running the expensive local source comparison
  - importer now auto-detects the default returned archive in the repo root, Downloads, or Desktop, and fails on duplicate copies
  - importer now rejects returned archives containing files outside the expected golden directory and official cache-parity artifact
  - importer now writes approved regular files manually instead of using bulk `tar.extractall`
  - importer now refuses to replace existing imported golden/cache-parity targets unless `--overwrite` is passed
  - `tools/qwen_current_status.py` now reports returned golden archive candidates under `compression_gate.returned_archive`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; it records no returned archive in the repo root, Downloads, or Desktop
  - refreshed the handoff bundle to include the importer
  - updated the handoff, next-unblock, and freeze-gate audit docs to use the importer instead of a duplicated shell chain
  - handoff now includes the clean-machine Python package setup command for the external official runtime
  - handoff now says to extract the bundle at the BitAi repository root before running commands
  - handoff now uses a single local import command: `python3 tools/qwen_import_golden_return.py --archive qwen3.6-official-golden-return.tar.gz`
  - confirms the local wrapper inspection passes with architecture `Qwen3_5MoeForConditionalGeneration`, `tie_word_embeddings=false`, and a separate root `lm_head`
  - confirms `golden/qwen3.6-official` is not present locally yet, so source-to-golden comparison remains blocked on importing an official-runtime dump
  - self-tests and `py_compile` passed for the prompt-ID dump, golden dump, sanity checker, wrapper inspector, source-to-golden comparator, current-status gate, and importer
- Added an official/local architecture check:
  - `docs/plans/qwen3.6-official-architecture-check.md`
  - records the official Qwen3.6 model-card and Transformers Qwen3.5-MoE shape
  - verifies the local Unsloth MLX 4-bit config matches the 40-layer 3:1 hybrid layout, 256 routed experts, 8 routed experts/token, hidden size 2048, and vocab/lm-head size 248,320
  - notes that shared expert tensors exist in every local layer even though `num_shared_experts` is null in config
  - keeps shared experts and the separate root `lm_head` as protected paths before compression
- Added a local matrix map:
  - `docs/plans/qwen3.6-matrix-map.md`
  - records q4/q8 packing, dequant formula, router vs expert-gate distinction, routed expert formula, shared expert formula, and output-head meaning
  - verifies one q4 routed expert slot is 1,769,472 bytes in the local snapshot
  - records compression rules derived from the tensor map: never drop exact top-8 in accepted mode, keep shared experts exact, and keep the root `lm_head` separate
- Added a tensor payload inventory:
  - `docs/plans/qwen3.6-tensor-inventory.md`
  - `docs/plans/qwen3.6-tensor-inventory.json`
  - total payload: 21,634,738,912 bytes / 20.149 GiB
  - language-model payload: 19.317 GiB; vision-tower payload: 0.832 GiB
  - routed q4 experts dominate at 18,119,393,280 bytes / 16.875 GiB
  - top-8 routed payload across one 40-layer token path is 566,231,040 bytes / 0.527 GiB
- Relabeled the current working path to avoid treating local source as official truth:
  - `docs/plans/qwen3.6-current-working-path.md` now uses `LOCAL_SOURCE_OK_UNTRUSTED` and `SPARSE_OK_AGAINST_LOCAL_SOURCE`
  - the local plain-RMSNorm source path remains useful for exact sparse-fidelity work, but it is not accepted as the compression teacher until the official golden dump matches it
- Reframed the current working path after the static-pack bottleneck diagnosis:
  - `docs/plans/qwen3.6-current-working-path.md` now explicitly says K192 is a legacy local test scaffold, not an accepted compression result
  - static K192/K224/K256 pack generation is frozen until the trusted-teacher and cache-parity gate passes
  - added the hard gate order: trusted teacher, source-top8 match, exact sparse match, compressed candidate match
  - retained route mass is now documented as a diagnostic only; acceptance is based on top-token, rank, overlap/divergence, hidden-drift, route-overlap, and generation-prefix gates
  - the runtime direction is prompt-local exact routing with on-demand exact top-8 expert loading, not fixed global K
- Added a route-firing summary:
  - `docs/plans/qwen3.6-route-firing-summary.md`
  - records the 19-token chat prefill shape: 6,080 route calls, 3,297 unique layer/expert slots, about 5.43 GiB exact q4 prompt-cache payload, max 101 unique slots in layer 4, and mean 82.425 slots/layer
  - records cached answer-token growth: 2,320 prompt-prefill q4 entries, 386 additional decode entries through `Paris`, 2,706 final entries, 4,788,191,232 resident q4 bytes, and about 4.05 GiB peak RSS
  - summarizes decode hotspots from the tool JSON and chat traces: 2,347 union layer/expert slots across 20 generated-token feedback steps, with 602 slots shared by both traces
  - marks shared hotspots as exact-cache/prefetch candidates only, not pruning evidence
  - protects shared experts, early layers, and late answer-forming layers from compression until teacher fidelity is proven
- Relabeled the generated plain status artifact as untrusted-local:
  - `tools/qwen_current_status.py` now has `--local-source-untrusted`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - status now reports `LOCAL_SOURCE_OK_UNTRUSTED` and `SPARSE_OK_AGAINST_LOCAL_SOURCE`
  - this avoids treating a good local target rank as a trusted-teacher match
- Added an explicit compression gate to the generated status:
  - `tools/qwen_current_status.py` now reports `compression_gate`
  - source status now upgrades to `SOURCE_OK_TRUSTED` only when the official source-vs-golden comparison, official cache parity, and exact sparse fidelity pass
  - compression now opens only when source-vs-golden passes, official cache parity passes, and the exact sparse-fidelity artifact also passes
  - if source-vs-golden passes but sparse fidelity fails, status becomes `SOURCE_OK_SPARSE_FAIL`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - current gate status is `WAITING_FOR_GOLDEN_TEACHER`
  - `compression_allowed` is `false`
  - `static_pack_generation` is `frozen`
  - next step is `import_official_golden`
- Added a fail-fast compression-gate switch:
  - `tools/qwen_current_status.py --enforce-compression-gate`
  - exits nonzero while `compression_allowed=false`
  - verified current missing-golden state exits 1 with `WAITING_FOR_GOLDEN_TEACHER`
- Made static routed-pack extraction fail closed:
  - `tools/qwen_mlx_extract_routed_pack.py` now checks the same compression gate before writing a new pack
  - current missing-golden state exits 1 before creating output
  - `--allow-untrusted-local-mechanics` is the explicit bypass for local mechanics artifacts, not compression results
- Added a freeze-gate audit:
  - `docs/plans/qwen3.6-freeze-gate-audit.md`
  - records the current `WAITING_FOR_GOLDEN_TEACHER` / `compression_allowed=false` state
  - lists compression-producing tools that are blocked by default while the trusted teacher is missing
  - lists exact-mechanics and golden-teacher preparation work that remains allowed
- Added official-runtime cache parity to the golden-teacher handoff:
  - `docs/plans/qwen3.6-golden-teacher-handoff.md` now asks the external machine to run `tools/qwen_cache_parity.py`
  - the parity gate compares full prefill, chunked prefill, and token decode with `hidden,last_logits,routes`
  - the return bundle now includes `docs/plans/qwen3.6-official-cache-parity.json`
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` to include `tools/qwen_cache_parity.py`
  - updated `docs/plans/qwen3.6-golden-teacher-readiness.json` with the cache-parity command and new bundle checksum
- Tightened the compression gate to require official cache parity:
  - `tools/qwen_current_status.py` now checks `docs/plans/qwen3.6-golden-sanity.json` before source-vs-golden or cache-parity results can open the gate
  - a present golden directory now waits at `WAITING_FOR_GOLDEN_SANITY` until the sanity artifact is present
  - a missing-trace or failing sanity artifact reports `GOLDEN_SANITY_FAILED`
  - golden sanity and source-vs-golden artifacts must both match the selected `--golden-dir`
  - source-vs-golden artifacts now record `local_dir` and must match the selected `--local-dir` when provided
  - source-vs-golden artifacts produced with `--allow-incomplete-golden` cannot open the gate
  - `tools/qwen_current_status.py` now checks `docs/plans/qwen3.6-official-cache-parity.json`
  - `tools/qwen_current_status.py` now also requires `docs/plans/qwen3.6-source-vs-golden.json` to report `kind: qwen_source_to_golden_compare`
  - a passing source-vs-golden compare now waits at `WAITING_FOR_OFFICIAL_CACHE_PARITY` if the parity artifact is absent
  - a malformed or failing parity artifact reports `OFFICIAL_CACHE_PARITY_FAILED`
  - cache-parity artifacts produced with `--no-require-hybrid-cache` cannot open the gate
  - cache-parity artifacts must report `model: Qwen/Qwen3.6-35B-A3B`
  - the parity artifact must include `full`, `chunked`, and `decode` modes plus `hidden`, `last_logits`, and `routes` checks
  - the parity artifact must also report `kind: qwen_cache_parity`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` after the stricter gate change
- Threaded the official cache-parity artifact through all compression-gated Qwen tools:
  - added `--official-cache-parity` to sparse fidelity, sparse generation, route-plan, prompt-plan, seed-plan, prefix-trace, logits-probe, and routed-pack extraction entrypoints
  - added matching `--golden-sanity` flags to the same compression-gated entrypoints
  - all gate callers now pass the selected local-dir, golden-sanity, and cache-parity artifacts into `compression_gate`
  - verified there are no remaining two-argument `compression_gate(args.golden_dir, args.source_vs_golden)` calls
  - smoke-checked routed-pack extraction and router-norm seed planning fail closed before reading `/nope`, with the custom parity artifact shown in the gate JSON
- Added a cheap self-test to `tools/qwen_mlx_seed_plan.py`:
  - `python3 tools/qwen_mlx_seed_plan.py --self-test` now passes without model files
  - the router-norm seed-plan fail-fast smoke still stops at the compression gate before reading `/nope`
- Made current status `next_gate` follow the active compression-gate step:
  - `docs/plans/qwen3.6-current-plain-status.json` now says `Import a sane official golden teacher dump.`
  - this avoids stale source-vs-golden-only instructions after adding the cache-parity gate
  - refreshed the golden-teacher handoff bundle checksum after the status script change
- Made compression-like sparse fidelity checks fail closed:
  - `tools/qwen_sparse_fidelity_check.py` now checks the compression gate for finite prompt-cache checks, missing-expert dropping, and `--missing-min-weight > 0`
  - exact source-fallback checks remain available for local sparse mechanics
  - current missing-golden prompt-cache smoke exits 1 before model files are read
  - `--allow-untrusted-compression` is the explicit bypass for local diagnostics that must not be called accepted compression
- Made direct logits/generation probes fail closed on compression-like modes:
  - `tools/qwen_layer3_logits_probe.py` now blocks finite prompt-cache probes, missing-expert dropping, routed-layer skipping, and `--missing-min-weight > 0` until the gate passes
  - `tools/qwen_sparse_cached_generate.py` now blocks cached sparse generation without `--load-missing-experts` until the gate passes
  - both tools accept `--allow-untrusted-compression` for explicit local diagnostics
  - missing-golden blocked smokes exit 1 before model/config files are read
- Made direct sparse-prefix traces fail closed on compression-like modes:
  - `tools/qwen_sparse_prefix_trace.py` now blocks dropped/approximate experts until the gate passes
  - exact source fallback remains available for local sparse mechanics
  - missing-golden blocked smoke exits 1 before model/config files are read
- Made sparse-derived plan generators fail closed:
  - `tools/qwen_sparse_prefix_route_plan.py` now blocks sparse-prefix keep-set generation until the gate passes
  - `tools/qwen_prompt_plan_repair.py` now blocks prompt repair keep-set generation until the gate passes
  - both still have `--allow-untrusted-compression` for explicit local diagnostics
  - missing-golden blocked smokes exit 1 before model/config files are read
- Made static K plan builders fail closed:
  - `tools/qwen_mlx_seed_plan.py` now blocks router-norm seed plans until the gate passes
  - `tools/qwen_prompt_route_plan.py` now blocks prompt-proxy keep-set plans until the gate passes
  - `tools/qwen_true_prefix_route_plan.py` now blocks true-prefix fixed-K plans until the gate passes
  - missing-golden blocked smokes exit 1 before model/config files are read
- Made approximate decode-cache estimates fail closed:
  - `tools/qwen_decode_cache_estimate.py --missing-min-weight` now requires the compression gate or explicit `--allow-untrusted-compression`
  - exact cache-growth estimates remain available for local route-analysis mechanics
- Tightened current-path wording:
  - replaced stale "accepted" language around local approximate skipping and route-plan prefetch with "recorded local" / "local mechanics"
  - `docs/plans/qwen3.6-current-working-path.md` now lists the sparse decode parity and decode-cache estimate gate rules
- Labeled source-drop circuit probes:
  - `tools/qwen_layer3_logits_probe.py` now emits `source_ablation=true` and an ablation warning when `--source-drop-last-token-expert` or `--source-drop-shared-layer` is used
  - these ablations remain allowed for interpretability but are explicitly not runtime/compression evidence
- Tightened golden-teacher sanity:
  - `tools/qwen_check_golden_sanity.py` now rejects golden dumps whose `manifest.json` model is not `Qwen/Qwen3.6-35B-A3B`
  - refreshed `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz` and readiness checksum after updating the bundled sanity checker
- Tightened source-vs-golden identity:
  - `tools/qwen_compare_source_to_golden.py` now rejects non-debug golden comparisons unless `manifest.json` reports `Qwen/Qwen3.6-35B-A3B`
  - `tools/qwen_current_status.py` now requires `golden_manifest_model_ok=true` in source-vs-golden artifacts before opening the compression gate
- Tightened golden-sanity identity:
  - `tools/qwen_current_status.py` now requires golden-sanity artifacts to match the selected `--local-dir` when one is provided
  - current working-path and freeze-gate docs now state that stale local-snapshot artifacts cannot open the gate
- Tightened official cache-parity identity:
  - `tools/qwen_cache_parity.py` now records `prompt_ids_dir` and `case_index`
  - `tools/qwen_cache_parity.py` now supports `--all-cases` for the full golden prompt set
  - `tools/qwen_current_status.py` now requires the official parity artifact to use `docs/plans/qwen3.6-golden-prompt-ids`, `case_index: "all"`, and `case_count: 10` before opening the compression gate
  - `tools/qwen_current_status.py` also verifies the embedded cache-parity case list has 10 passing rows, so a truncated top-level pass cannot open the gate
  - `tools/qwen_current_status.py` now requires embedded cache-parity rows to be indexed 0 through 9, so duplicated case rows cannot open the gate
- Added a resident Q4 cache budget guard:
  - `tools/qwen_memory_guard.py` rejects configured resident Q4 cache budgets above the selected cap
  - sparse cached generation, sparse fidelity, logits probing, and prefix tracing now expose `--max-resident-cache-gb` with an 8 GiB default
  - the guard is a preflight check for explicit Q4 cache settings; it does not claim to bound mmap/page-cache behavior
  - the same sparse runtime probes now expose `--max-rss-gb` with an 8 GiB default and annotate/return failure when measured peak RSS exceeds the cap
  - source and sparse decode-cache parity tools now also expose `--max-rss-gb`; the sparse parity tool also uses the resident Q4 cache preflight guard
- Ran an RSS-guarded exact sparse cached decode smoke:
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-1tok-q4cache0-rssguard.json`
  - no resident q4 cache, exact missing-expert source fallback, direct q4 experts
  - generated `{` as the first token for the no-thinking tool JSON prompt
  - peak RSS was 1,406,337,024 bytes, about 1.31 GiB, under the 8 GiB guard
  - compression gate remained `WAITING_FOR_GOLDEN_TEACHER`; this is local mechanics evidence only
- Ran the guarded 12-token exact sparse cached tool JSON decode:
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache0-rssguard.json`
  - generated `{\n  "location": "Paris",\n  "` with no resident q4 cache
  - token IDs match the older unguarded no-cache 12-token run exactly
  - peak RSS was 1,427,783,680 bytes, about 1.33 GiB, under the 8 GiB guard
  - compression gate remained `WAITING_FOR_GOLDEN_TEACHER`; this is local mechanics evidence only
- Ran the native q4 path on the same guarded 12-token no-thinking tool JSON decode:
  - artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache0-rssguard.json`
  - comparison: `docs/plans/qwen3.6-tool-json-no-thinking-12tok-nativeq4-compare.json`
  - timed comparison: `docs/plans/qwen3.6-tool-json-no-thinking-12tok-nativeq4-timed-compare.json`
  - timed direct-q4 baseline: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-directq4-q4cache0-rssguard-timed.json`
  - native q4 generated the same 12-token JSON prefix: `{\n  "location": "Paris",\n  "`
  - token IDs match the timed Python direct-q4 no-cache baseline exactly
  - wall time improved from 209.45 s to 179.52 s, about 29.93 s faster
  - peak RSS stayed under 8 GiB: 1,429,749,760 bytes for timed direct-q4 and 1,430,290,432 bytes for native q4
  - caveat: exact local structured-prompt runtime evidence only; compression and teacher gates remain closed
- Ran native q4 with a 512 MiB exact q4 cache on the same structured trace:
  - artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-rssguard.json`
  - comparison: `docs/plans/qwen3.6-tool-json-no-thinking-12tok-nativeq4-q4cache512-compare.json`
  - token IDs still match the no-cache native q4 run exactly
  - wall time improved from 179.52 s to 167.06 s, about 12.46 s faster
  - peak RSS stayed under 8 GiB and increased from 1,430,290,432 bytes to 1,981,644,800 bytes
  - final exact q4 cache held 303 slots / 536,150,016 bytes with 1,390 hits, 735 misses, and 432 evictions
  - caveat: exact cache residency result only, not compression
- Added the 256 MiB point for the same native q4 structured cache curve:
  - artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache256-rssguard.json`
  - combined comparison: `docs/plans/qwen3.6-tool-json-no-thinking-12tok-nativeq4-cache-budget-compare.json`
  - 256 MiB exact q4 cache preserved the same tokens and improved wall time from 179.52 s to 172.50 s
  - 256 MiB ended with 151 slots / 267,190,272 bytes, 1,068 hits, 1,057 misses, and 906 evictions
  - 512 MiB still wins on this trace: 167.06 s with fewer misses and evictions, at 1,981,644,800 bytes peak RSS
- Added a native q4 route/cache summary for that structured tool JSON trace:
  - artifact: `docs/plans/qwen3.6-nativeq4-tool-json-route-cache-summary.json`
  - the 12-token trace uses 3,840 selected routed slots over 1,607 unique layer/expert slots
  - a full observed exact q4 active set would cost 2,843,541,504 bytes, about 2.65 GiB
  - the 95% route-mass tier costs 1,278 slots / 2.11 GiB
  - K192 covers 1,278 slots and misses 329 slots, about 555.2 MiB of exact q4 fallback payload
  - top route-mass slot is layer 21 expert 171; this remains exact-cache/prefetch evidence only
- Regenerated decode route-hotspot analysis from the guarded 12-token trace:
  - wrote `docs/plans/qwen3.6-tool-json-decode-route-hotspots-rssguard.json`
  - counts match the older unguarded no-cache hotspot summary: 3,840 routed calls, 1,607 unique layer/expert slots, 824 single-use slots, and 783 reused slots
  - K192 covers 1,278 generated-token slots and misses 329, about 555.2 MiB of exact q4 source fallback payload
  - `tools/qwen_route_hotspots.py` now adds a source-fallback budget ladder for single-trace pack coverage
  - for this guarded trace, a 256 MiB exact source tier covers 151 missing slots, about 83.3% of missing route mass, 77.2% of missing route uses, and 96.1% of missing top-1 route uses; 512 MiB covers 303 missing slots and about 98.6% of missing mass
  - top repeated slot remains layer 30 expert 223; top summed-weight slot remains layer 21 expert 171
  - this is cache/prefetch evidence only, not pruning or compression acceptance
- Extended cross-trace hotspot coverage with exact source-tier budget ladders:
  - regenerated `docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json` from the RSS-guarded tool trace plus the existing no-cache chat trace
  - union coverage stayed at 2,347 layer/expert slots with 472 K192 misses, about 796.5 MiB q4
  - shared coverage stayed at 602 shared slots with 110 K192 misses, about 185.6 MiB q4
  - 128 MiB covers 75 shared missing slots, about 90.8% of shared missing route mass; 256 MiB covers all 110 shared missing slots
  - 512 MiB covers 303 union missing slots, about 92.0% of union missing route mass; 640 MiB covers 379 union missing slots, about 96.4% of union missing route mass
  - `global_top_missing_slots_by_mass` now exports all 472 union misses, ordered as 110 shared misses first and then remaining union misses, so `--q4-prefetch-topn` can target either shared-only or larger source tiers
- Added budget-based profile prefetch selection:
  - `tools/qwen_sparse_cached_generate.py`, `tools/qwen_sparse_fidelity_check.py`, and `tools/qwen_layer3_logits_probe.py` now expose `--q4-prefetch-budget-mb`
  - the shared helper selects `global_top_missing_slots_by_mass` rows by `profile.q4_bytes_per_expert`, with `--q4-prefetch-topn` still available as an optional cap
  - verified against the cross-trace profile: 128 MiB selects 75 rows, 256 MiB selects 151 rows, 512 MiB selects 303 rows, and 640 MiB selects 379 rows
- Ran an RSS-guarded cached-generation smoke with budget-based profile prefetch:
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-1tok-q4cache512-prefetch-budget128-rssguard.json`
  - command used a 512 MiB q4 cache plus `--q4-prefetch-budget-mb 128`
  - profile prefetch requested 75 slots, inserted 28 new slots after prompt prefill/cache pressure, and ended with 303 q4 entries / 536,150,016 resident bytes
  - generated `{` as the first token and peaked at 1,961,508,864 bytes RSS, under the 8 GiB guard
  - compression gate remained `WAITING_FOR_GOLDEN_TEACHER`; this is prefetch wiring evidence only
- Ran the matching 12-token budget-prefetch cached decode:
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache512-prefetch-budget128-rssguard.json`
  - generated the same token IDs as the guarded no-cache 12-token run: `{\n  "location": "Paris",\n  "`
  - profile prefetch again requested 75 slots and inserted 28 new slots after prefill/cache pressure
  - final q4 cache was 303 entries / 536,150,016 resident bytes with 1,474 hits, 726 misses, and 423 evictions
  - peak RSS was 1,981,497,344 bytes, about 1.85 GiB, under the 8 GiB guard
  - this proves budget-prefetch trajectory preservation on the known tool trace, not a speed or policy win
- Added a derived budget-prefetch cache comparison:
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-budget-prefetch-compare.json`
  - added `tools/qwen_cached_generate_compare.py` so cached-generation cache comparisons are reproducible from artifacts without rerunning the model
  - the comparator now supports `--enforce-token-match`; the budget-prefetch comparison was regenerated with it so token drift fails closed
  - budget128 prefetch matches the plain 512 MiB token sequence and improves cache churn only modestly: +84 hits, -9 misses, and -9 evictions versus no prefetch
  - it avoids the old eager shared110 prefetch failure mode, which had only 3 hits and 15,787 misses on the same 512 MiB budget
  - conclusion: budget-prefetch is wired and trajectory-safe on this trace, but still not an accepted speed policy
- Ran an RSS-guarded sparse decode cache parity check:
  - wrote `docs/plans/qwen3.6-sparse-decode-cache-parity-40layer-q4cache0-rssguard.json`
  - full-prefix sparse and token-by-token cached sparse execution match through all 40 layers
  - final hidden rel L2 was about 4.25e-6 and route exact match was 1.0
  - no resident q4 cache, exact missing-expert source fallback, direct q4 experts
  - peak RSS was 1,198,424,064 bytes, about 1.12 GiB, under the 8 GiB guard
  - compression gate remained `WAITING_FOR_GOLDEN_TEACHER`; this is local mechanics evidence only
- Ran an RSS-guarded source decode cache parity check:
  - wrote `docs/plans/qwen3.6-source-decode-cache-parity-40layer-rssguard.json`
  - full-prefix source and token-by-token cached source execution match through all 40 layers
  - final hidden rel L2 was about 4.41e-6 and route exact match was 1.0
  - peak RSS was 1,184,858,112 bytes, about 1.10 GiB, under the 8 GiB guard
- Refreshed the golden-teacher handoff bundle:
  - added `tools/qwen_current_status.py` to `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`
  - local return instructions now run sanity check, source-vs-golden compare, official cache-parity verification, then regenerate `docs/plans/qwen3.6-current-plain-status.json` with `--enforce-compression-gate`
  - readiness checksum is now `d78ba058a0e493b9ff4d361c024d0c4b6ab89e381f265a9aeb492b51a22e831a`
  - bundle size is now 18,505 bytes
- Verified the cheap Qwen tool layer after adding the freeze gates:
  - every `tools/qwen_*.py` script that exposes `--self-test` passed
  - this covers 36 self-tests without loading the full model
- Added a one-file unblock note:
  - `docs/plans/qwen3.6-next-unblock.md`
  - records the current gate as `WAITING_FOR_GOLDEN_TEACHER`
  - notes that local search did not find the returned golden tarball or manifest
  - includes the exact local import, sanity, compare, and status-refresh command sequence
- Added official-wrapper cache parity tooling:
  - `tools/qwen_cache_parity.py`
  - compares full prefill, chunked prefill, and token-by-token cached decode
  - checks final logits, final hidden state, and final-token routed experts when requested
  - now records whether `past_key_values` populated full-attention K/V caches plus Gated DeltaNet conv/recurrent states, and fails by default if those hybrid states are missing
  - records the selected `auto_class` and accepts the same `--auto-class` override as the golden dump
  - clears wrapper `rope_deltas` before full/chunked/decode modes so cache comparisons start from equivalent wrapper state
  - intended to validate hybrid Qwen3.6 recurrent/conv cache behavior before any prompt-cache runtime is treated as correct
  - self-test passes
- Added local mixer cache parity tooling:
  - `tools/qwen_mixer_cache_parity.py`
  - compares full-prefix local mixer output against token-by-token cached mixer output
  - covers Gated DeltaNet conv tail plus recurrent state for `linear_attention` layers, and K/V state for `full_attention` layers
  - wrote `docs/plans/qwen3.6-mixer-cache-parity-layer0-3.json`
  - wrote `docs/plans/qwen3.6-mixer-cache-parity-all-layers.json`
  - all 40 mixers passed on the raw France prompt with tolerance `1e-5`: 30 Gated DeltaNet layers and 10 full-attention layers
  - worst relative L2 was about `2.26e-6`; worst max absolute delta was about `7.87e-6`
  - this validates local mixer cache state math only; it is not yet a full sparse MoE decode runtime
- Added local source decode cache parity tooling:
  - `tools/qwen_decode_cache_parity.py`
  - compares full-prefix local source execution against token-by-token cached execution through mixers and exact source MoE
  - wrote `docs/plans/qwen3.6-source-decode-cache-parity-4layer.json`
  - wrote `docs/plans/qwen3.6-source-decode-cache-parity-40layer.json`
  - full 40-layer cached source decode parity passed on the raw France prompt, 8-token window, and `plain` RMSNorm mode
  - final hidden relative L2 was about `4.41e-6`; max absolute hidden delta was about `5.53e-5`
  - route exact match rate was 1.0 across 200 layer/token route checks
  - peak RSS was about 1.10 GiB
  - this proves the local token-by-token source path is mechanically equivalent to full-prefix source execution; sparse packed/fallback expert-cache decode is still the next runtime step
- Added sparse decode cache parity tooling:
  - `tools/qwen_sparse_decode_cache_parity.py`
  - compares full-prefix sparse execution against token-by-token cached sparse execution
  - uses cached mixer states plus packed/fallback q4 expert execution through the existing K192 pack and source fallback path
  - wrote `docs/plans/qwen3.6-sparse-decode-cache-parity-4layer.json`
  - wrote `docs/plans/qwen3.6-sparse-decode-cache-parity-40layer.json`
  - full 40-layer sparse decode parity passed on the raw France prompt, 8-token window, `plain` RMSNorm, exact missing fallback, direct q4 experts, and `--q4-cache-packed-experts`
  - final hidden relative L2 was about `4.25e-6`; max absolute hidden delta was about `5.05e-5`
  - route exact match rate was 1.0 across 200 layer/token route checks
  - a 1 GiB q4 cache stayed under 8 GB peak RSS at about 2.08 GiB, but evicted heavily: 606 resident entries, 1,522 evictions, 969 hits, and 2,128 misses
  - this proves token-by-token sparse mechanics; no-eviction cache sizing remains the separate 4 GiB active-prompt result
  - sparse decode parity now also checks the compression gate and blocks runs without `--load-missing-experts` unless `--allow-untrusted-compression` is set
- Added a layer-sharded packed q4 cache switch, but did not run a new K192 optimization smoke:
  - `tools/qwen_sparse_prefix_trace.py` now has `configure_packed_q4_layer_cache(total_mb, layers)`
  - `tools/qwen_sparse_cached_generate.py` exposes it as `--packed-q4-layer-cache-mb`
  - stats now report `packed_layer_cache` separately from source fallback cache and global packed cache
  - self-tests and syntax checks pass
  - this is a cache-mechanics hook only; it is not an accepted compression result and should stay behind the official golden-teacher gate
- Added cached sparse greedy generation:
  - `tools/qwen_sparse_cached_generate.py`
  - uses token-by-token cached sparse execution and streamed `lm_head` projection
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok.json`
  - wrote `docs/plans/qwen3.6-sparse-recompute-greedy-france-3tok-for-cached-compare.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-france-3tok.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok-q4cache4096.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok-cache-budget-compare.json`
  - cached sparse generation produced `The capital of France is Paris, a`
  - cached and recompute greedy tokens matched exactly for the three generated tokens: ` Paris`, `,`, ` a`
  - max absolute top-token score delta versus recompute was about `3.81e-6`
  - cached run peak RSS was about 2.32 GiB with a 1 GiB q4 cache; cache stats were 606 resident entries, 979 evictions, 975 hits, and 1,585 misses
  - rerunning the same cached generation with a 4 GiB q4 cache removed evictions without changing tokens or scores: 1,478 resident entries, 2,615,279,616 q4 bytes, 1,082 hits, 1,478 misses, 0 evictions, and about 2.80 GiB peak RSS
  - added `--prompt-json` so cached generation can load exact chat prompts from route-plan/status JSON without shell-template trimming
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-3tok-q4cache4096.json`
  - wrote `docs/plans/qwen3.6-sparse-recompute-greedy-chat-3tok-q4cache4096-for-cached-compare.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-3tok-q4cache4096.json`
  - cached sparse no-thinking chat generation produced `The capital of` after the assistant turn template
  - cached and recompute greedy chat tokens matched exactly for the three generated tokens: `The`, ` capital`, ` of`
  - max absolute top-token score delta versus recompute was about `1.34e-5`
  - chat cached run stayed under the 8 GiB RAM target at about 3.63 GiB peak RSS with a 4 GiB q4 cache; cache stats were 2,427 resident entries, 61 evictions, 4,552 hits, and 2,488 misses
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-5tok-q4cache5120.json`
  - wrote `docs/plans/qwen3.6-sparse-recompute-greedy-chat-5tok-q4cache5120-for-cached-compare.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-5tok-q4cache5120.json`
  - with a 5 GiB q4 cache, cached sparse no-thinking chat generation produced `The capital of France is`, matched recompute tokens exactly, had max score delta about `1.53e-5`, used 2,590 q4 cache entries / 4,582,932,480 resident q4 bytes, had 0 evictions, and stayed under the RAM cap at about 3.84 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-7tok-q4cache6144.json`
  - wrote `docs/plans/qwen3.6-sparse-recompute-greedy-chat-7tok-q4cache6144-for-cached-compare.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-7tok-q4cache6144.json`
  - with a 6 GiB q4 cache, cached sparse no-thinking chat generation reached the answer token: `The capital of France is **Paris`
  - cached and recompute tokens matched exactly through `Paris`, max score delta was about `1.53e-5`, the cache held 2,706 q4 entries / 4,788,191,232 resident q4 bytes, had 0 evictions, and peak RSS was about 4.05 GiB
  - added `docs/plans/qwen3.6-cached-chat-answer-token-route-cache-summary.json`, a derived summary from the verified 7-token cached run
  - the answer-token cached decode needed 386 additional q4 expert slots beyond prompt prefill, adding 683,016,192 resident q4 bytes
  - on the `Paris` answer step, layer 39 routed experts were 146/110/63/46/12/182/243/114 with weights about 0.258/0.143/0.117/0.104/0.104/0.104/0.097/0.073
  - added `docs/plans/qwen3.6-cached-chat-decode-slot-reuse-summary.json` to compare generated-token routes against the prompt-local q4 resident set
  - observed generated-token routes account for 337 of the 386 post-prefill q4 slots; the remaining 49 slots come from processing the final emitted `Paris` token, whose routes are not recorded without one more decode step
  - 269 observed decode-only slots were used once; 153 were single-use with summed route weight below 0.10, and 51 of those were in layers 24-39
  - conclusion: these are cache-eviction candidates after their last use, not accepted pre-use pruning candidates until a sparse-fidelity rerun proves skipping/approximation is safe
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache6144.json`
  - wrote `docs/plans/qwen3.6-cached-chat-decode-slot-reuse-summary-8tok.json`
  - the 8-token cached run produced `The capital of France is **Paris**.`, still with 0 q4-cache evictions and about 3.21 GiB peak RSS
  - recording the route after processing `Paris` closes the previous 49-slot attribution gap: observed routes now account for all 386 post-prefill slots needed through the `Paris` transition
  - the 8-token run ended with 2,789 q4 cache entries / 4,935,057,408 resident q4 bytes; the new unattributed 83 slots come from processing the emitted `**.` token
  - observed decode-only slot reuse through step 8: 305 single-use slots, 170 single-use slots below summed route weight 0.10, and 55 late-layer low-weight single-use slots in layers 24-39
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache4707.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-cache-floor-compare.json`
  - 4707 MiB is the integer-MiB no-eviction q4 cache floor for this 8-token chat run; it preserved identical tokens and scores versus the 6144 MiB run, saved 1437 MiB of q4 cache budget, and stayed under the RAM cap at about 4.17 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache2048.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-2gib-cache-tradeoff.json`
  - a 2 GiB exact q4 cache also preserved the same 8-token chat output and scores, but with 2,415 q4-cache evictions, 1,213 resident q4 entries, 2,146,369,536 resident q4 bytes, and about 3.34 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache1024.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-1gib-cache-tradeoff.json`
  - a 1 GiB exact q4 cache also preserved the same 8-token chat output and scores, but with 4,114 q4-cache evictions, 606 resident q4 entries, 1,072,300,032 resident q4 bytes, and about 2.32 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache512.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-512mib-cache-tradeoff.json`
  - a 512 MiB exact q4 cache also preserved the same 8-token chat output and scores, but had 0 cache hits, 8,640 misses, 8,337 evictions, 303 resident q4 entries, 536,150,016 resident q4 bytes, and about 1.86 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache256.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-256mib-cache-tradeoff.json`
  - a 256 MiB exact q4 staging cache also preserved the same 8-token chat output and scores, with 0 cache hits, 8,640 misses, 8,489 evictions, 151 resident q4 entries, 267,190,272 resident q4 bytes, and about 1.57 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache128.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-128mib-cache-tradeoff.json`
  - a 128 MiB exact q4 staging cache also preserved the same 8-token chat output and scores, with 0 cache hits, 8,640 misses, 8,565 evictions, 75 resident q4 entries, 132,710,400 resident q4 bytes, and about 1.44 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache16.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-16mib-cache-tradeoff.json`
  - a 16 MiB exact q4 staging cache also preserved the same 8-token chat output and scores, with 0 cache hits, 8,640 misses, 8,631 evictions, 9 resident q4 entries, 15,925,248 resident q4 bytes, and about 1.36 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache0.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-chat-8tok-no-q4-cache-tradeoff.json`
  - disabling the resident q4 cache also preserved the same 8-token chat output and scores, with `q4_cache.enabled=false` and about 1.45 GiB peak RSS
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-3tok-q4cache0.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-3tok-q4cache0.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-3tok-q4cache0.json`
  - wrote `docs/plans/qwen3.6-no-q4-cache-raw3-sweep.json`
  - no-cache exact streaming stayed under 8 GiB on three raw prompts; max RSS was about 1.67 GiB
  - raw outputs were `The capital of France is Paris, a`, `The quick brown fox jumps over the`, and `2 + 2 = 5 is a`
  - raw France no-cache tokens/scores matched the existing 4 GiB cached run exactly; arithmetic remains a local greedy/source quality failure, not a cache-fidelity failure
  - wrote `docs/plans/qwen3.6-no-q4-cache-arithmetic-4-vs-5-diagnostic.json`
  - wrote `docs/plans/qwen3.6-no-q4-cache-arithmetic-failure-summary.json`
  - no-cache arithmetic diagnostic scored `5` rank 1 / score about 17.34 and `4` rank 2 / score about 17.08, so the local sparse/source trajectory prefers the wrong digit by about 0.264 logit
  - arithmetic no-cache generation peak RSS was about 1.34 GiB; q4 cache was disabled, so this confirms the error is local trajectory quality, not expert-cache fidelity
  - `tools/qwen_layer3_logits_probe.py` now records `max_rss_bytes`
  - fixed target-rank scoring so a target token cannot count itself as a higher-scoring row when chunked top-k and single-row scoring differ by tiny q4 dequant rounding
  - wrote `docs/plans/qwen3.6-no-q4-cache-golden-first-token-sweep.json`
  - exact no-cache first-token probes for the remaining golden prompts stayed under 8 GiB, with worst RSS about 1.76 GiB
  - local source-quality results: `def add(...): return` target ` a` rank 1; Q/A ` Paris` rank 2 behind a newline token; thinking chat starts with `Here`; tool JSON target `{` rank 4 behind `<think>`; coding target `def` rank 2 behind indentation; multilingual ` Bonjour` rank 444 behind punctuation
  - wrote `docs/plans/qwen3.6-prompt-control-variants.json`
  - wrote `docs/plans/qwen3.6-no-q4-cache-prompt-control-first-token-sweep.json`
  - no-cache prompt-control probes stayed under 8 GiB, with worst RSS about 1.80 GiB
  - no-thinking chat control fixed the tool prompt (`{` rank 1), coding prompt (`def` rank 1), and multilingual prompt (`Bonjour` rank 1)
  - raw `Return only compact JSON ... JSON:` did not fix the tool prompt (`{` rank 175), and raw multilingual `French:` only moved ` Bonjour` to rank 2 behind a newline token
  - conclusion: several earlier local source-quality failures are prompt-control/template failures, not sparse-cache failures; the official teacher gate still decides which prompt convention is model-truth
  - wrote `docs/plans/qwen3.6-tool-json-tool_json_original-source-logit-lens.json`
  - wrote `docs/plans/qwen3.6-tool-json-tool_json_no_thinking-source-logit-lens.json`
  - wrote `docs/plans/qwen3.6-tool-json-prompt-control-lens-summary.json`
  - source-top8 logit lens on the original tool prompt kept `<think>` on top; `{` reached rank 2 at layer 39 post-mixer but ended rank 3 after the final MoE
  - source-top8 logit lens on the no-thinking tool prompt made `{` rank 1 at layer 39 post-mixer and kept it rank 1 after the final MoE
  - last-token route overlap between the original and no-thinking tool prompts averaged 0.475 across 40 layers, with 0 exact top-8 route matches and one layer at 0 overlap
  - both source-lens probes stayed under 8 GiB at about 1.58 GiB RSS
  - added `docs/plans/qwen3.6-tool-json-no-thinking-prompt.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache0.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-summary.json`
  - cached sparse decode with `q4_cache.enabled=false` generated the JSON prefix `{\n  "location": "Paris",\n  "` in 12 tokens
  - the no-cache tool decode peaked at about 1.33 GiB RSS
  - generated-token routing used 3,840 routed expert calls and 1,607 unique layer/expert slots; 824 slots were single-use and 783 were reused
  - per-layer unique routed slots ranged from 28 to 64 across the 12-token decode, with layer 1 highest at 64
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache512.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-cache-compare.json`
  - a 512 MiB exact q4 cache preserved the same 12 generated tokens and scores exactly
  - the 512 MiB cache ended with 303 resident q4 entries / 536,150,016 bytes, 1,390 hits, 735 misses, and 432 evictions
  - peak RSS rose from about 1.33 GiB with no resident q4 cache to about 1.85 GiB with the 512 MiB cache
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache256.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-cache-budget-summary.json`
  - a 256 MiB exact q4 cache also preserved the same 12 generated tokens and scores exactly
  - the 256 MiB cache ended with 151 resident q4 entries / 267,190,272 bytes, 1,068 hits, 1,057 misses, and 906 evictions
  - peak RSS was about 1.60 GiB with the 256 MiB cache, versus about 1.33 GiB with no cache and 1.85 GiB with the 512 MiB cache
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-cache-timeline.json`
  - cache timeline shows most pressure is already present after prompt prefill: at 256 MiB, prefill ends with 529 hits / 697 misses / 546 evictions; at 512 MiB, prefill ends with 715 hits / 511 misses / 208 evictions
  - during the 12 generated-token feedback steps, 256 MiB gets 539 hits / 360 misses / 360 evictions, while 512 MiB gets 675 hits / 224 misses / 224 evictions
  - conclusion: exact sparse decode does not require a no-eviction q4 cache; the no-eviction floor is a speed/I-O target, while a smaller exact LRU cache trades reloads for lower memory without changing the teacher trajectory
  - wrote `docs/plans/qwen3.6-tool-json-decode-route-hotspots.json`
  - added `tools/qwen_route_hotspots.py` so decode route-hotspot summaries are reproducible from cached generation traces
  - generated-token feedback for the no-thinking tool JSON trace uses 3,840 routed calls over 1,607 unique layer/expert slots; 824 slots are single-use and 783 are reused
  - the most repeated slot is layer 30 expert 223, used on all 12 generated-token feedback steps; the highest summed-weight slot is layer 21 expert 171 with route mass about 4.11 over 10 uses
  - wrote `docs/plans/qwen3.6-tool-json-layer21-expert171-route-presence.json`
  - layer 21 expert 171 is selected on 10 of 12 generated-token feedback steps for the no-thinking tool JSON trace, first appears on step 2, is top-1 on steps 4 through 12, and peaks at route weight about 0.843 on the `":` token
  - the existing `tools/qwen_layer3_logits_probe.py --source-drop-last-token-expert` ablation is not the right causal test for this slot because layer 21 expert 171 is not selected for the first generated token; the correct next test is a decode-step ablation that replays prior generated tokens and drops this expert on selected steps
  - added `--ablate-feedback-expert L:E` to `tools/qwen_sparse_cached_generate.py` for decode-step interpretability probes only
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-ablate-layer21-expert171-rssguard.json`
  - wrote `docs/plans/qwen3.6-tool-json-layer21-expert171-decode-ablation-compare.json`
  - dropping layer 21 expert 171 during generated-token feedback processing preserved the same 12-token JSON prefix, `{\n  "location": "Paris",\n  "`, under the 8 GiB RSS guard
  - the ablation actually skipped the expert on 11 feedback steps with summed skipped route weight about 4.756; the extra selected feedback row comes from the final generated token, which is not visible in the prior route-presence artifact because there is no next logits row
  - max selected-token score movement was about 0.86, peak RSS was 2,057,732,096 bytes, and q4 cache counters stayed comparable to the baseline at 1,385 hits / 732 misses / 429 evictions
  - conclusion: layer 21 expert 171 is not locally decisive for this short greedy JSON prefix, but this remains a local-source causal probe, not evidence that the expert is prunable or compressible
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-ablate-layer30-expert223-rssguard.json`
  - wrote `docs/plans/qwen3.6-tool-json-layer30-expert223-decode-ablation-compare.json`
  - dropping layer 30 expert 223, the most repeated tool-JSON feedback slot, also preserved the same 12-token JSON prefix under the 8 GiB RSS guard
  - the ablation skipped the expert on all 12 feedback steps with summed skipped route weight about 2.186, max selected-token score movement about 0.696, peak RSS 1,969,913,856 bytes, and q4 cache counters comparable to baseline at 1,379 hits / 735 misses / 432 evictions
  - wrote `docs/plans/qwen3.6-tool-json-hotspot-ablation-summary.json`
  - conclusion: on this local-source structured prefix, repeated route use alone is not a causal/pruning criterion; layer 30 expert 223 remains a cache locality signal, not a compression target
  - combined hotspot-ablation conclusion: neither the highest route-mass slot nor the most repeated slot changed the 12-token greedy prefix when ablated, so route mass/frequency should stay cache signals rather than pruning gates
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-ablate-layer26-expert61-rssguard.json`
  - wrote `docs/plans/qwen3.6-tool-json-layer26-expert61-lowweight-decode-ablation-compare.json`
  - layer 26 expert 61 was selected once as a late low-weight single-use slot, rank 8 with route weight about 0.0478; dropping it preserved the same 12-token JSON prefix, changed selected-token scores by at most about 0.0175, and peaked at 1,991,245,824 bytes RSS
  - wrote `docs/plans/qwen3.6-tool-json-route-signal-ablation-summary.json`
  - route-signal conclusion: high mass and high reuse caused larger score movement without changing tokens, while the low-weight single-use control had tiny score movement; use mass/reuse for cache policy and low-weight single-use for post-use eviction hints, not as standalone pruning gates
  - extended `tools/qwen_sparse_cached_generate.py --ablate-feedback-expert` to accept comma-separated `L:E` specs for cumulative interpretability probes
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-ablate-late-lowweight10-rssguard.json`
  - wrote `docs/plans/qwen3.6-tool-json-late-lowweight10-decode-ablation-compare.json`
  - batch-dropping the 10 lowest-weight late single-use candidates preserved the same 12-token JSON prefix under the 8 GiB RSS guard
  - 8 of the 10 requested candidates were actually selected under the perturbed trajectory; skipped route weight summed to about 0.452, max selected-token score movement was about 0.277, peak RSS was 2,054,520,832 bytes, and q4 cache counters stayed comparable at 1,388 hits / 737 misses / 434 evictions
  - the two requested candidates not skipped, layer 27 expert 1 and layer 34 expert 83, illustrate closed-loop route drift even for low-weight ablation batches
  - wrote `docs/plans/qwen3.6-tool-json-late-lowweight50-candidates.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-ablate-late-lowweight50-rssguard.json`
  - wrote `docs/plans/qwen3.6-tool-json-late-lowweight50-decode-ablation-compare.json`
  - batch-dropping the 50 lowest-weight late single-use candidates also preserved the same 12-token JSON prefix under the 8 GiB RSS guard
  - 42 skipped uses across 40 unique requested slots were observed; 10 requested baseline slots disappeared under the perturbed trajectory, while layer 29 expert 235 and layer 32 expert 218 became repeated
  - batch50 skipped route weight summed to about 4.135, max selected-token score movement was about 0.296, peak RSS was 1,980,350,464 bytes, and q4 cache counters stayed comparable at 1,389 hits / 730 misses / 427 evictions
  - wrote `docs/plans/qwen3.6-tool-json-late-lowweight-batch-ablation-summary.json`
  - low-weight batch conclusion: batch10 and batch50 both preserve this one local-source greedy prefix, but route drift increases with batch size; this is compression-candidate evidence only, not an accepted pruning mode
  - wrote `docs/plans/qwen3.6-tool-json-late-lowweight100-candidates.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache512-ablate-late-lowweight100-rssguard.json`
  - wrote `docs/plans/qwen3.6-tool-json-late-lowweight100-decode-ablation-compare.json`
  - batch-dropping the 100 lowest-weight late single-use candidates still preserved the same 12-token JSON prefix under the 8 GiB RSS guard
  - batch100 observed 85 skipped uses across 80 unique requested slots; 20 requested baseline slots disappeared under perturbation and 4 requested slots became repeated
  - batch100 skipped route weight summed to about 9.301, max selected-token score movement was about 0.300, peak RSS was 1,983,856,640 bytes, and q4 cache counters stayed comparable at 1,396 hits / 716 misses / 413 evictions
  - updated `docs/plans/qwen3.6-tool-json-late-lowweight-batch-ablation-summary.json`
  - low-weight batch trend now covers batch10, batch50, and batch100: all preserve this short local-source greedy prefix, but closed-loop route drift grows with batch size
  - wrote `docs/plans/qwen3.6-raw-france-late-lowweight100-candidates.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-nativeq4-q4cache256-prefetch192-pin-ablate-late-lowweight100-rssguard.json`
  - wrote `docs/plans/qwen3.6-raw-france-late-lowweight100-decode-ablation-compare.json`
  - raw France cross-check: batch-dropping the 100 lowest-weight late single-use candidates preserved the same 8-token prefix, ` Paris, a city renowned for its iconic`
  - raw France observed 99 skipped uses across 79 unique requested slots; 21 requested baseline slots disappeared under perturbation
  - raw France skipped route weight summed to about 13.282, max selected-token score movement was about 0.100, peak RSS was 1,749,958,656 bytes, and q4 cache counters stayed comparable at 657 hits / 324 misses / 173 evictions
  - wrote `docs/plans/qwen3.6-late-lowweight100-cross-prompt-ablation-summary.json`
  - cross-prompt low-weight100 conclusion: structured tool JSON and raw France both preserve local greedy tokens under the same late-low-weight batch pattern; this is stronger candidate-tier evidence, still blocked from accepted pruning by route drift and the missing trusted teacher gate
  - wrote `docs/plans/qwen3.6-raw-fox-late-lowweight100-candidates.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-nativeq4-q4cache256-prefetch192-pin-ablate-late-lowweight100-rssguard.json`
  - wrote `docs/plans/qwen3.6-raw-fox-late-lowweight100-decode-ablation-compare.json`
  - raw fox cross-check: batch-dropping the 100 lowest-weight late single-use candidates preserved the same 8-token prefix, ` jumps over the lazy dog.\nThe`
  - raw fox observed 85 skipped uses across 80 unique requested slots; 20 requested baseline slots disappeared under perturbation
  - raw fox skipped route weight summed to about 12.959, max selected-token score movement was about 0.233, peak RSS was 1,705,869,312 bytes, and q4 cache counters stayed comparable at 250 hits / 177 misses / 26 evictions
  - updated `docs/plans/qwen3.6-late-lowweight100-cross-prompt-ablation-summary.json`
  - cross-prompt low-weight100 conclusion now covers structured tool JSON, raw France, and raw fox; all three preserve local greedy tokens under batch100 late-low-weight ablation, but route drift remains present
  - wrote `docs/plans/qwen3.6-raw-arithmetic-late-lowweight100-candidates.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-nativeq4-q4cache256-ablate-late-lowweight100-rssguard.json`
  - wrote `docs/plans/qwen3.6-raw-arithmetic-late-lowweight100-decode-ablation-compare.json`
  - raw arithmetic counterexample: batch100 broke the local trajectory at generated step 2, changing `5 is a famous example of a mathematical` into `5\n\n<think>\nHere's a thinking`
  - raw arithmetic observed 46 skipped uses across 31 unique requested slots; 69 requested baseline slots disappeared under perturbation
  - raw arithmetic skipped route weight summed to about 6.533, max selected-token score movement was about 19.725, peak RSS was 1,748,451,328 bytes, and q4 cache counters changed to 171 hits / 260 misses / 109 evictions
  - updated `docs/plans/qwen3.6-late-lowweight100-cross-prompt-ablation-summary.json`
  - cross-prompt low-weight100 conclusion now becomes prompt-gated only: 3 of 4 checked prompts preserve local tokens, but raw arithmetic fails, so this cannot be a general pruning policy
  - added `tools/qwen_ablation_gate.py`
  - wrote `docs/plans/qwen3.6-late-lowweight100-ablation-gate.json`; it checks exact token match, RSS guard pass, and max selected-token score delta <= 1.0, then rejects late-lowweight100 as a general policy with 3/4 passing cases
  - `tools/qwen_current_status.py` now accepts `--ablation-gate`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; it reports exact native-q4 sparse fidelity as locally passing while the late-lowweight100 ablation gate is prompt-gated only, not a general policy
  - ran a fresh exact native-q4 sparse smoke with no resident q4 cache:
    - artifact: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-smoke.json`
    - prompt `The capital of France is` generated ` Paris`
    - exact mode used `--load-missing-experts --direct-q4-experts --native-q4-experts`, so selected top-8 experts were loaded from source q4 tensors rather than dropped
    - peak RSS was 1,430,503,424 bytes under the 8 GiB guard, wall time was about 26.45 s, `compression_candidate=false`, and the teacher gate remained `WAITING_FOR_GOLDEN_TEACHER`
  - profiled the first-token route firing from that smoke:
    - artifact: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-profile.json`
    - the ` Paris` decision used 8 routed experts in each of 40 layers, with mean effective routed mass about 6.88 experts/layer and mean route entropy about 2.00
    - the K192 scaffold covered 253 of 320 selected layer/expert slots; 67 missing slots were loaded exactly from source q4 tensors, about 113.06 MiB
    - highest missing-mass layers were 35, 30, 9, 10, and 36; top missing slots included layer 35 expert 152 and layer 30 expert 235
  - built the exact fallback budget ladder for the same ` Paris` route:
    - artifact: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-hotspots.json`
    - 16 MiB covers 9 missing slots and 23.4% of missing route mass
    - 32 MiB covers 18 missing slots and 39.8% of missing route mass
    - 64 MiB covers 37 missing slots and 67.7% of missing route mass
    - 128 MiB covers all 67 missing slots and 100% of missing route mass
    - this is exact source-cache sizing only; it is not a pruning rule
  - tested the 128 MiB exact source-cache tier on the same one-token smoke:
    - artifact: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-prefetch-rssguard.json`
    - comparison: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-prefetch-compare.json`
    - generated token/text matched the no-cache exact smoke: ` Paris`
    - peak RSS was 1,555,103,744 bytes, still under the 8 GiB guard
    - after prompt prefill, all 67 profiled slots were already resident and then pinned; generated-token feedback still loaded 28 other exact slots
    - this is exact cache/prefetch mechanics only, not compression
  - added the plain 128 MiB exact-LRU control:
    - artifact: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-lru-rssguard.json`
    - policy comparison: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-policy-compare.json`
    - no-cache, 128 MiB LRU, and 128 MiB pinned-prefetch all generated the same ` Paris` token under the 8 GiB guard
    - plain LRU and pinned-prefetch both ended at 216 misses / 141 evictions and both loaded 28 exact source-q4 slots during generated-token feedback
    - current policy for this one-token path: plain exact LRU is enough; pinned profile prefetch is not a default
  - ran a source last-token ablation for the strongest missing `Paris` route slot:
    - baseline: `docs/plans/qwen3.6-raw-france-source-top8-baseline-paris.json`
    - ablation: `docs/plans/qwen3.6-raw-france-source-drop-layer35-expert152-paris.json`
    - comparison: `docs/plans/qwen3.6-raw-france-layer35-expert152-source-ablation-compare.json`
    - layer 35 expert 152 had route weight about 0.320 and contribution norm about 1.796
    - dropping that single last-token source contribution lowered the ` Paris` score by about 0.324, but ` Paris` stayed rank 1
    - this is interpretability-only evidence that the slot supports the answer; it is not a pruning result
  - extended the same source last-token ablation to the five highest-mass K192-missing top-1 slots for the raw-France ` Paris` decision:
    - aggregate: `docs/plans/qwen3.6-raw-france-top-missing-top1-source-ablation-summary.json`
    - individual artifacts: `docs/plans/qwen3.6-raw-france-source-drop-layer4-expert12-paris.json`, `docs/plans/qwen3.6-raw-france-source-drop-layer30-expert235-paris.json`, `docs/plans/qwen3.6-raw-france-source-drop-layer36-expert49-paris.json`, and `docs/plans/qwen3.6-raw-france-source-drop-layer7-expert94-paris.json`
    - all five single-slot drops preserved top token/rank: ` Paris` stayed rank 1
    - score deltas for ` Paris` were layer 35 expert 152: -0.324, layer 4 expert 12: +0.151, layer 30 expert 235: +0.019, layer 36 expert 49: -0.059, and layer 7 expert 94: +0.039
    - largest absolute movement was about 0.324 logit, and the mixed signs confirm these slots are answer-circuit probes/cache leads only, not pruning evidence
  - ran the q4 native-C self-test and a second fused native q4 expert microprobe on the strongest missing raw-France route slot:
    - self-test: `python3 tools/qwen_q4_matvec_probe.py --self-test`
    - new artifact: `docs/plans/qwen3.6-q4-expert-native-c-fused-profile-layer35-expert152-batch1.json`
    - summary: `docs/plans/qwen3.6-q4-native-c-cross-expert-summary.json`
    - layer 35 expert 152 q4 payload was 1,769,472 bytes versus 12,582,912 bytes dequantized
    - fused native q4 expert time was about 0.479 ms per call versus about 1.512 ms for Python direct-q4, about 3.15x faster
    - native fused output matched Python direct-q4 with max abs diff about 1.19e-7 and rel L2 about 8.82e-7, peak RSS 285,818,880 bytes
    - across layer 30 expert 160 and layer 35 expert 152, minimum native-vs-Python direct-q4 speedup was about 3.15x and worst rel L2 was about 8.82e-7
    - this supports native fused q4 kernels as the speed path, not a compression or teacher result
  - added native q4 runtime call counters in `tools/qwen_sparse_prefix_trace.py`:
    - counters are reported under `q4_cache.native_q4` for every existing sparse/generation artifact
    - self-test: `python3 tools/qwen_sparse_prefix_trace.py --self-test`
    - runtime artifact: `docs/plans/qwen3.6-nativeq4-call-counter-raw-france-1tok-rssguard.json`
    - summary: `docs/plans/qwen3.6-nativeq4-runtime-call-counter-summary.json`
    - exact raw-France one-token generation produced `The capital of France is Paris`, stayed under 8 GiB at 1,594,179,584 bytes RSS, and used native fused q4 for 1,920 of 1,920 q4 expert calls with zero Python fallbacks
    - this proves the `--native-q4-experts` runtime wiring on the current exact path; it does not change the closed teacher/compression gate
  - reran the 8-token raw-France exact native-q4 path with the new counters:
    - artifact: `docs/plans/qwen3.6-nativeq4-call-counter-raw-france-8tok-q4cache256-prefetch192-pin-rssguard.json`
    - summary: `docs/plans/qwen3.6-nativeq4-runtime-call-counter-8tok-summary.json`
    - generated `The capital of France is Paris, a city renowned for its iconic`
    - stayed under 8 GiB at 2,023,047,168 bytes RSS, with wall time about 45.44 s
    - q4 cache final state: 151 resident entries / 267,190,272 bytes, 660 hits, 341 misses, 190 evictions, and 603,389,952 loaded bytes
    - native fused q4 covered 4,160 of 4,160 q4 expert calls: 1,600 prompt-prefill calls, 0 prefetch calls, and 2,560 generated-feedback calls, with zero Python fallbacks
    - this is longer exact runtime wiring evidence; compression still waits on the trusted teacher gate
  - reran the structured no-thinking tool-JSON exact native-q4 path with the same counters:
    - artifact: `docs/plans/qwen3.6-nativeq4-call-counter-tool-json-no-thinking-12tok-q4cache512-rssguard.json`
    - summary: `docs/plans/qwen3.6-nativeq4-runtime-call-counter-tool-json-12tok-summary.json`
    - generated the same 12-token JSON prefix as the older native-q4 cache baseline: `{\n  "location": "Paris",\n  "`
    - stayed under 8 GiB at 1,980,088,320 bytes RSS, with wall time about 173.40 s
    - q4 cache final state: 303 resident entries / 536,150,016 bytes, 1,390 hits, 735 misses, 432 evictions, and 1,300,561,920 loaded bytes
    - native fused q4 covered 15,680 of 15,680 q4 expert calls: 11,840 prompt-prefill calls across 37 prompt tokens, 0 prefetch calls, and 3,840 generated-feedback calls across 12 generated tokens
    - cross-prompt summary: `docs/plans/qwen3.6-nativeq4-runtime-call-counter-cross-prompt-summary.json`
    - raw-France plus structured tool-JSON runs together used native fused q4 for 19,840 of 19,840 q4 expert calls, with zero Python fallbacks and both under the 8 GiB guard
    - this confirms the exact runtime path is not silently using Python q4 kernels on either raw or structured prompts; it is not compression or teacher evidence
  - built a raw-France-vs-tool-JSON route overlap summary from the latest exact native-q4 traces:
    - artifact: `docs/plans/qwen3.6-nativeq4-raw-vs-tool-route-overlap-summary.json`
    - raw-France 8-token decode used 1,264 unique layer/expert slots; tool-JSON 12-token decode used 1,607
    - union was 2,476 unique slots, with only 395 shared by both prompts, about 15.95% of the union
    - raw-only slots: 869; tool-only slots: 1,212
    - exact q4 union would cost about 4,178 MiB; the shared subset alone costs about 667 MiB
    - strongest shared slots by summed route weight were layer 20 expert 183, layer 8 expert 183, layer 30 expert 1, layer 32 expert 232, and layer 14 expert 104
    - conclusion: shared slots are cache/prefetch leads, but prompt-exclusive slots dominate enough that global static pruning is still unsupported
  - added a layer-level view of the same raw-vs-tool overlap:
    - artifact: `docs/plans/qwen3.6-nativeq4-raw-vs-tool-layer-overlap-summary.json`
    - broad-band route-overlap Jaccard stays low: early layers 0-7 about 0.164, middle layers 8-23 about 0.179, and late layers 24-39 about 0.137
    - highest-overlap layers were 19, 15, 27, 18, and 30; even the best layer was only about 0.308 Jaccard
    - lowest-overlap layers were 28, 37, 34, 39, and 29
    - layer 0 had the largest union working set at 104 unique experts across the two prompts, followed by layers 1 and 2
    - conclusion: prompt-specific routing is not isolated to one block; it persists across early, middle, and late layers
  - added opt-in full route-timeline recording to `tools/qwen_sparse_cached_generate.py`:
    - new flag: `--record-route-timeline`
    - timeline artifact: `docs/plans/qwen3.6-nativeq4-route-timeline-raw-france-8tok-q4cache256-prefetch192-pin-rssguard.json`
    - exact source-fallback cache-floor artifact: `docs/plans/qwen3.6-nativeq4-raw-france-8tok-source-cache-floor.json`
    - the full raw-France timeline has 13 processed rows: 5 prompt-prefill tokens and 8 generated-feedback tokens
    - it selected 1,911 unique layer/expert slots; 326 were K192-missing source-fallback slots, about 550.1 MiB if kept forever
    - a no-reload first-use-to-last-use source-fallback schedule peaks at 117 slots, about 197.4 MiB
    - per-token exact staging needs at most 90 source-fallback slots, about 151.9 MiB, but reloads more
    - 180 of the 326 source-fallback slots were single-use, and 146 were reused
    - this is exact cache scheduling evidence: all selected top-8 experts still run; nothing is pruned
  - extended the route-timeline cache-floor analysis to the structured no-thinking tool-JSON prompt:
    - timeline artifact: `docs/plans/qwen3.6-nativeq4-route-timeline-tool-json-no-thinking-12tok-q4cache512-rssguard.json`
    - cache-floor artifact: `docs/plans/qwen3.6-nativeq4-tool-json-12tok-source-cache-floor.json`
    - cross-prompt summary: `docs/plans/qwen3.6-nativeq4-source-cache-floor-cross-prompt-summary.json`
    - the structured prompt timeline has 49 processed rows: 37 prompt-prefill tokens and 12 generated-feedback tokens
    - it selected 4,053 unique layer/expert slots; 642 were K192-missing source-fallback slots, about 1,083.4 MiB if kept forever
    - a no-reload first-use-to-last-use source-fallback schedule peaks at 228 slots, about 384.8 MiB
    - per-token exact staging needs at most 88 source-fallback slots, about 148.5 MiB, but reloads more
    - across raw-France and structured tool-JSON, about 385 MiB covers the measured no-reload source-fallback tier; about 152 MiB covers per-token exact staging
    - this reinforces that exact route-aware eviction is the useful memory lever before any pruning
  - promoted the route-timeline cache-floor reducer into a reusable checked tool:
    - tool: `tools/qwen_route_timeline_cache_floor.py`
    - self-test: `python3 tools/qwen_route_timeline_cache_floor.py --self-test`
    - tool-generated summary: `docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json`
    - the checked tool reproduces the raw/tool source-fallback floors: 384.75 MiB no-reload source-fallback tier across the two traces, 151.875 MiB per-token exact staging tier, and 1,083.375 MiB if every unique source fallback is kept forever
    - the summary now emits an explicit `source_fallback_schedule` and per-row `schedule_rows` with `load_before_slots` and `evict_after_slots`, using the runtime source cache key shape `["source", layer, expert]`
    - current schedule sizes are 326 source-fallback entries for raw-France and 642 for structured tool-JSON
    - this replaces future pasted one-off reducers for route-timeline cache-floor work
  - 449 single-use slots have summed route weight below 0.10, including 141 in layers 24-39
  - conclusion: repeated/high-mass slots are cache prefetch or residency candidates, while low-weight single-use slots are post-use eviction candidates only; this is not evidence for safe pre-use pruning without a separate fidelity rerun
  - wrote `docs/plans/qwen3.6-chat-8tok-decode-route-hotspots.json`
  - the 8-token no-thinking chat trace uses 2,560 routed calls over 1,342 unique layer/expert slots; 813 slots are single-use and 529 are reused
  - the strongest chat hotspot is layer 35 expert 152, used on all 8 generated-token feedback steps with summed route mass about 2.45; the next strongest are layer 32 expert 232 and layer 22 expert 196
  - extended `tools/qwen_route_hotspots.py` to accept multiple `--trace` inputs and emit cross-trace shared-slot summaries
  - wrote `docs/plans/qwen3.6-cross-trace-decode-route-hotspots.json`
  - the tool JSON plus chat decode traces cover 20 generated-token feedback steps, 6,400 routed calls, and 2,347 unique layer/expert slots in union
  - 602 layer/expert slots are shared by both traces; strongest shared slots are layer 21 expert 171, layer 32 expert 232, layer 35 expert 152, layer 20 expert 183, and layer 10 expert 196
  - shared decode hotspots are better exact-cache/prefetch candidates than single-trace hotspots, but still not compression or pruning evidence without sparse-fidelity reruns
  - extended `tools/qwen_route_hotspots.py` with optional `--pack` coverage so hotspot summaries can distinguish resident K192 experts from exact source fallbacks
  - wrote `docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json`
  - K192 already covers 1,875 of the 2,347 union decode slots across the two traces; 472 slots are missing, about 796.5 MiB at the current q4 payload estimate
  - of the 602 slots shared by both traces, K192 covers 492 and misses 110, about 185.6 MiB of exact q4 payload
  - highest-mass shared missing slots are layer 21 expert 171, layer 35 expert 152, layer 20 expert 183, layer 10 expert 196, layer 29 expert 180, and layer 30 expert 235
  - the K192 coverage artifact now exposes `global_top_missing_slots_by_mass`, ordered by shared-missing hotspots first, so it can be passed directly as `--q4-prefetch-profile`
  - added `--q4-prefetch-profile` and `--q4-prefetch-topn` to `tools/qwen_sparse_cached_generate.py`
  - intended cached-generation prefetch command uses `--q4-prefetch-profile docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json --q4-prefetch-topn 110`
  - ran eager prefill-time shared-hotspot prefetch checks on the no-thinking tool JSON 12-token trace:
    - `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache256-prefetch-shared10.json`
    - `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache256-prefetch-shared110.json`
    - `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache512-prefetch-shared110.json`
    - `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-prefetch-policy-compare.json`
  - all eager-prefetch runs preserved the 12 generated tokens and scores exactly, and stayed under 8 GB RSS
  - cache counters were bad: 256 MiB no-prefetch had 1,068 hits / 1,057 misses / 906 evictions; 256 MiB shared10 had 0 hits / 15,690 misses / 15,539 evictions; 256 MiB shared110 had 2 hits / 15,788 misses / 15,637 evictions; 512 MiB shared110 had 3 hits / 15,787 misses / 15,484 evictions versus 512 MiB no-prefetch at 1,390 hits / 735 misses / 432 evictions
  - fixed `tools/qwen_sparse_prefix_trace.py` prefetch accounting so `inserted_slots` counts insertions into a full LRU cache even when the entry count stays constant because an old slot was evicted
  - moved `tools/qwen_sparse_cached_generate.py` profile prefetch to after prompt prefill and records `q4_prefetch.timing = after_prefill`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache256-prefetch-afterprefill-shared10.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-prefetch-afterprefill-compare.json`
  - after-prefill shared10 also preserved the 12 generated tokens and scores exactly under 8 GB, but still destroyed the tight LRU cache: 1 hit / 15,689 misses / 15,538 evictions
  - added optional pinned q4 cache entries for prefetch:
    - `tools/qwen_sparse_prefix_trace.py` now keeps a pinned key set and avoids evicting pinned entries
    - `q4_cache_stats()` now reports pinned entries/bytes and skipped insertions
    - `tools/qwen_sparse_cached_generate.py` exposes `--q4-prefetch-pin`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache256-prefetch-afterprefill-pinned-shared10.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-prefetch-pinned-compare.json`
  - pinned shared10 preserved the 12 generated tokens and scores exactly under 8 GB and kept 10 pinned slots / 17.7 MiB resident; cache behavior improved versus unpinned after-prefill prefetch, from 1 hit / 15,689 misses / 15,538 evictions to 81 hits / 15,609 misses / 15,458 evictions
  - pinned shared10 is still far worse than plain 256 MiB LRU, which had 1,068 hits / 1,057 misses / 906 evictions
  - added per-key q4 cache hit/miss/eviction accounting and final `q4_cache_keys` summaries in cached generation artifacts
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-pinned-prefetch-key-summary.json`
  - all 10 pinned source slots got reuse, totaling 81 hits; best pinned slots were layer 21 expert 171 with 11 hits, then layer 18 expert 1, layer 20 expert 183, and layer 27 expert 138 with 10 hits each
  - the top misses/evictions were unpinned packed experts, not the pinned source fallbacks, so the bad policy is displacing the broader packed-expert working set
  - added optional split q4 cache budgets:
    - `tools/qwen_sparse_prefix_trace.py` now has a separate `Q4_PACKED_CACHE`
    - `q4_cache_stats()` and `q4_cache_key_stats()` report packed-cache stats under `packed_cache`
    - `tools/qwen_sparse_cached_generate.py` exposes `--packed-q4-cache-mb`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-splitcache32src256packed-pinned-shared10.json`
  - wrote `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-split-cache-compare.json`
  - split cache preserved the 12 generated tokens and scores exactly under 8 GB with a 32 MiB source cache plus 256 MiB packed cache
  - source side improved versus shared pinned cache: 113 hits / 2,022 misses / 2,004 evictions, with the 10 pinned source hotspots resident
  - packed side still churned badly: 0 hits / 13,555 misses / 13,404 evictions at 256 MiB
  - conclusion: separating source fallback and packed q4 caches is useful mechanically, but a global 256 MiB packed LRU is still the wrong packed-expert policy; packed q4 needs layer-aware, step-local, or larger-budget handling before prefetch/residency can be a default
  - conclusion: shared hotspots are still useful as a residency analysis input, but neither eager, after-prefill, pinned insertion into the same small LRU, nor a naive split 256 MiB packed LRU should be enabled by default
  - still no new static K pack until the official-teacher gate is resolved
  - this is the first sparse q4 generation path that avoids full-prefix recompute per generated token
- Added wrapper metadata inspection:
  - `tools/qwen_inspect_wrapper.py`
  - wrote `docs/plans/qwen3.6-wrapper-inspection.json`
  - verified `Qwen3_5MoeForConditionalGeneration`, `tie_word_embeddings=false`, separate `language_model.lm_head.*` tensors, 40 layers, 256 experts, 8 routed experts per token, hidden size 2048, and vocab size 248320
  - self-test passes
- Added replay-ready exact route planning and sparse-pack route replay:
  - `tools/qwen_prompt_exact_plan.py --include-routes` now writes every prompt-token top-8 expert id and router weight, not only a sample
  - generated `docs/plans/qwen3.6-chat-exact-route-replay-plan.json`
  - artifact has 40 layers, 19 prompt tokens per layer, 8 experts/weights per route, 3,297 total prompt-local expert slots, max 101 slots/layer, and is about 716 KB
  - generation took about 139 s and 1.43 GB max RSS, under the 8 GB cap
  - `tools/qwen_layer3_logits_probe.py --route-replay PLAN.json` replays those routes against a materialized sparse pack and fails if any selected expert is missing
  - `--route-replay` can supply the exact prompt text from the plan when `--prompt` is omitted, avoiding shell-trimmed trailing template newlines
  - wrote `docs/plans/qwen3.6-chat-route-replay-smoke.json` for a 4-layer smoke test against `generated_packs/qwen3.6-chat-exact-routed`
  - smoke confirmed route replay was active for layers 0-3; partial logits remain bad, so this is a mechanics gate, not a quality result
- Added exact missing-expert source fallback:
  - `tools/qwen_sparse_prefix_trace.py --load-missing-experts`
  - `tools/qwen_layer3_logits_probe.py --load-missing-experts`
  - `tools/qwen_sparse_fidelity_check.py --load-missing-experts`
  - added `--missing-min-weight` to the same tools for approximate missing-expert skipping experiments; default `0.0` keeps exact fallback behavior
  - missing top-8 routed experts can now be loaded from the source checkpoint instead of silently dropped
  - fallback accounting reports pack hits, source fallbacks, and remaining drops separately
  - source fallback matrices are now cached within each layer call, bounding memory while avoiding repeated dequantization for repeated missing experts in the same layer
  - wrote `docs/plans/qwen3.6-load-missing-smoke.json`
  - wrote `docs/plans/qwen3.6-load-missing-cache-smoke.json`
  - wrote `docs/plans/qwen3.6-route-replay-load-missing-cache-smoke.json`
  - wrote `docs/plans/qwen3.6-route-replay-k192-load-missing-cache-smoke.json`
  - smoke used `generated_packs/qwen3.6-chat-exact-routed` on raw `The capital of France is`
  - layers 0-2 loaded 39 selected experts from source, dropped 0 selected experts, and kept about 100% executed route mass
  - cache smoke used about 1.27 GB max RSS; layer 1 had 18 fallback uses but only 16 unique fallback expert matrices
  - fallback cache byte accounting now reports both dequantized matrix bytes and exact q4 source payload bytes per layer
  - route-replay K192 fallback smoke used about 1.82 GB max RSS; layers 0-3 had 85 fallback uses but only 60 unique fallback expert matrices, with 0 drops, 720 MiB total dequantized fallback-cache bytes, and about 101 MiB exact q4 source payload if layer caches are summed
  - smoke used about 1.68 GB max RSS; partial logits remain bad, so this is an exactness/runtime mechanics gate only
- Tested first router-weight-only approximate skipping candidate on plain-RMSNorm raw France:
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-002-france.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-france.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-france-trace.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-raw3.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-004-france.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-005-france.json`
  - threshold `0.02` passed but skipped 0 fallback experts and saved 0 bytes
  - threshold `0.03` passed, skipped 7 missing layer/experts, saved 12,386,304 exact q4 bytes, and stayed under the hidden-drift gate with final hidden rel L2 about `6.81e-4`
  - threshold `0.04` had the same result as `0.03`
  - threshold `0.05` skipped 10 missing layer/experts and saved 17,694,720 exact q4 bytes, but failed the hidden-drift gate with final hidden rel L2 about `1.56e-3`
  - the accepted `0.03`/`0.04` skips were in layers 10, 11, 16, 25, 26, and 30
  - cross-prompt `0.03` failed on `The quick brown fox` with final hidden rel L2 about `7.62e-2` and on `2 + 2 = ` with final hidden rel L2 about `1.30e-3`
  - conclusion: router-weight-only missing-expert skipping has a tiny accepted raw-France window, but exact source fallback remains the default accepted sparse mode and the only accepted cross-prompt mode
- Added layer-aware protection for approximate missing-expert skipping:
  - `tools/qwen_sparse_prefix_trace.py --missing-min-layer`
  - `tools/qwen_layer3_logits_probe.py --missing-min-layer`
  - `tools/qwen_sparse_fidelity_check.py --missing-min-layer`
  - `tools/qwen_sparse_prefix_trace.py` also now exposes `--rmsnorm-mode plain`, so route traces match the current accepted source path
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-france-prefix-trace.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-fox-prefix-trace.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-arithmetic-prefix-trace.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-skip-summary.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer8-raw3.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer12-raw3.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer17-raw3.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer27-raw3.json`
  - skip summary showed fox adds early skips at layers 3 and 6 and arithmetic adds an early skip at layer 5
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer25-raw3.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer26-raw3.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-chat-k192-missing-threshold-003-minlayer26-fidelity.json`
  - min layer 8, 12, 17, and 25 still failed the raw-3 gate
  - min layer 26 passed all three raw prompts, skipping two late expert slots per prompt and saving 3,538,944 exact q4 bytes per prompt
  - min layer 26 also passed the no-thinking chat gate, skipping three late expert slots and saving 3,538,944 exact q4 bytes
  - min layer 27 also passed, but saved only 1,769,472 exact q4 bytes per prompt
  - conclusion: late-layer skipping can be made fidelity-safe, but the best accepted cross-prompt policy is still too small to matter as compression; layer 25 is currently protected
- Ran a short closed-loop generation smoke for the layer-26 approximate policy:
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-minlayer26.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok-minlayer26.json`
  - exact fallback greedy tokens were ` Paris`, `,`, ` a`
  - approximate min-layer-26 greedy tokens matched exactly: ` Paris`, `,`, ` a`
  - approximate run used about 1.92 GB max RSS and 61.29 s real time
  - 8-token approximate generation also matched exact fallback exactly: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
  - 8-token approximate run used about 1.92 GB max RSS and 193.15 s real time
  - no-thinking chat approximate generation matched exact fallback for three tokens: `The`, ` capital`, ` of`
  - chat approximate run used about 1.91 GB max RSS and 122.94 s real time
  - conclusion: the policy now has raw and chat closed-loop prefix smokes, but generation still recomputes the whole prefix each token
- Extended decode-cache estimator with layer-aware skip accounting:
  - `tools/qwen_decode_cache_estimate.py --missing-min-weight`
  - `tools/qwen_decode_cache_estimate.py --missing-min-layer`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate-minlayer26.json`
  - on existing raw/chat 3-token last-token route traces, the layer-26 policy skipped 0 decode slots
  - raw France decode cache stayed 128 K192-missing slots / 226,492,416 q4 bytes
  - chat France decode cache stayed 143 K192-missing slots / 253,034,496 q4 bytes
  - conclusion: current approximate skipping saves a few full-prefill/recompute expert uses, but does not reduce measured decode expert-cache pressure
- Extended raw-France decode-cache sizing from 3 generated tokens to 8 generated tokens:
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-routes.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate-france-8tok.json`
  - exact on-demand decode cache reached 241 K192-missing layer/experts after 8 generated tokens
  - q4 payload estimate was 426,442,752 bytes, about 406.7 MiB
  - highest count pressure layer was layer 28 with 11 missing slots
  - highest missing-weight pressure layer was layer 35
- Added runtime-cache feasibility note:
  - wrote `docs/plans/qwen3.6-runtime-cache-feasibility.md`
  - raw France 8-token layer-26 run touched up to 3.67 GiB summed dequant fallback matrices in one recompute pass, but only 168.0 MiB in the largest per-layer dequant cache
  - chat France 3-token layer-26 run touched up to 4.20 GiB summed dequant fallback matrices in one recompute pass, but only 240.0 MiB in the largest per-layer dequant cache
  - conclusion: do not persistently cache fully dequantized experts; cache exact q4 expert slots and dequantize per layer
- Added a bounded q4 fallback slot cache:
  - `tools/qwen_sparse_prefix_trace.py --q4-cache-mb`
  - `tools/qwen_layer3_logits_probe.py --q4-cache-mb`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-minlayer26-q4cache512.json`
  - 512 MiB cache preserved the layer-26 raw-France 3-token prefix: ` Paris`, `,`, ` a`
  - resident q4 cache was 375,128,064 bytes across 212 layer/expert entries
  - hits / misses / evictions were 351 / 212 / 0
  - max RSS rose to about 2.25 GB, still under the 8 GB cap
  - runtime was 59.09 s versus 61.29 s for the uncached layer-26 3-token smoke
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache512.json`
  - 8-token q4-cache smoke preserved the exact prefix: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
  - 8-token cache had 303 resident entries, 536,150,016 resident bytes, and 1,377 / 558 / 255 hits / misses / evictions
  - 8-token runtime was 180.76 s versus 193.15 s uncached, with about 2.46 GB max RSS
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache1024.json`
  - 1 GiB q4 cache removed evictions on the 8-token smoke: 313 entries, 553,844,736 resident bytes, and 1,622 / 313 / 0 hits / misses / evictions
  - 1 GiB q4-cache runtime was 178.83 s with about 2.48 GB max RSS
  - conclusion: q4 slot caching has the right memory shape, but dequantization and matvec still dominate runtime
- Added direct Torch q4 matvec prototype and benchmark:
  - `tools/qwen_sparse_prefix_trace.py` now has `qmatvec()` and `apply_expert_q4()`
  - added `tools/qwen_q4_matvec_probe.py`
  - `tools/qwen_sparse_prefix_trace.py` and `tools/qwen_layer3_logits_probe.py` now expose `--direct-q4-experts`
  - wrote `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-q4cache512.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-directq4.json`
  - layer 30 expert 160 q4 payload was 1,769,472 bytes; dequantized matrices were 12,582,912 bytes
  - direct Torch q4 output matched dense dequant output with max abs diff about `7.45e-8` and relative L2 about `5.05e-7`
  - direct Torch q4 was about 1.16x faster than dequantizing every call for this single expert, but still far slower than BLAS on already-dequantized matrices
  - direct-q4 runtime smoke preserved first raw-France token and score exactly
  - one-token direct-q4 runtime was 20.09 s and about 2.04 GB max RSS, versus 20.49 s and about 2.17 GB for q4-cache dequant/BLAS
  - `tools/qwen_sparse_fidelity_check.py` now exposes `--direct-q4-experts`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-france.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-raw3.json`
  - route-replay fallback now supports `--direct-q4-experts` instead of forcing dense dequantized fallback matrices
  - wrote `docs/plans/qwen3.6-route-replay-directq4-hfoffset-smoke.json`
  - 4-layer matching route-replay direct-q4 smoke passed with top-20 overlap 1.0, top-256 JS about `2.43e-12`, final hidden rel L2 about `1.59e-6`, and route exact match 1.0
  - route-replay fallback cache accounting dropped from the dense fallback shape to exact q4 payload shape for that smoke: 106,168,320 bytes for 60 unique fallback layer/experts
  - direct-q4 sparse path passed the raw-France first-token fidelity gate with top-20 overlap 1.0, top-256 JS about `7.15e-8`, and final hidden rel L2 about `4.10e-4`
  - direct-q4 sparse path passed the full raw-3 first-token fidelity gate; final hidden rel L2 was about `4.10e-4`, `4.25e-4`, and `7.05e-4` for France, fox, and arithmetic
  - `--direct-q4-experts` now also uses direct q4 for resident packed experts, not just source fallbacks
  - wrote `docs/plans/qwen3.6-route-replay-packed-directq4-hfoffset-smoke.json`
  - wrote `docs/plans/qwen3.6-sparse-packed-directq4-france-4layer-smoke.json`
  - packed+fallback direct q4 passed 4-layer route-replay and online-sparse smokes with top-20 overlap 1.0, route exact match 1.0, and final hidden rel L2 below `2e-6`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-fidelity-raw3.json`
  - packed+fallback direct q4 passed the full 40-layer raw-3 first-token fidelity gate; final hidden rel L2 was about `4.10e-4`, `4.25e-4`, and `7.05e-4`, max RSS was about 1.71 GB, and runtime was 159.27 s
  - added a per-layer resident packed-q4 cache for `--direct-q4-experts`, so repeated packed expert uses in the same layer reuse q4 tensors instead of rereading safetensor rows
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-cache-fidelity-raw3.json`
  - cached packed+fallback direct q4 passed the full 40-layer raw-3 gate with the same fidelity envelope; max per-layer packed-q4 cache was about 60.2 MB, max RSS was about 1.79 GB, and runtime was 161.26 s
  - added batched `qmatmul()` support for q4 tensors and batch-aware dense `apply_expert()`
  - wrote `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160-batch1.json`
  - wrote `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160-batch4.json`
  - batch-4 direct Torch q4 remained correct but was slower than dequantizing then using dense matmul, so grouped expert execution is not wired yet
  - conclusion: correctness is proven for the grouped q4 matvec formula, but real speed needs a native fused low-bit kernel
- Added decode-route profiling:
  - added `tools/qwen_decode_route_profile.py`
  - wrote `docs/plans/qwen3.6-decode-route-profile-france8-chat3.json`
  - raw-France 8-token decode averaged 31.6 unique routed experts/layer but 16.4 effective mass experts/layer
  - no-thinking chat 3-token decode averaged 18.45 unique routed experts/layer and 13.04 effective mass experts/layer
  - profiler now reports 90/95/99% route-mass expert counts per layer
  - raw-France 8-token decode needed about 22.2 / 26.5 / 30.6 experts per layer for 90/95/99% observed route mass
  - no-thinking chat 3-token decode needed about 14.7 / 16.6 / 18.4 experts per layer for 90/95/99% observed route mass
  - profiler now emits `keep_top_mass_90/95/99` expert ID lists and `top_missing_by_mass` per layer
  - examples of high-priority missing experts: raw layer 35 experts 152/255/184, raw layer 28 expert 30, chat layer 21 experts 139/62/154, chat layer 18 experts 235/1/182
  - profiler now emits `top_missing_slots_by_mass` per trace and `global_top_missing_slots_by_mass` across traces
  - regenerated the profile with `--topn 16`; the top global missing slots include `(14,104)`, `(30,235)`, `(35,152)`, `(28,30)`, `(15,237)`, `(15,27)`, `(20,183)`, and `(18,235)`
  - top-16 global missing slots are only about 28.3 MB of q4 payload at the current measured per-expert slot size, so they are cheap prefetch candidates
- Added profile-guided q4 source-cache prefetch:
  - `tools/qwen_sparse_prefix_trace.py` now has `prefetch_q4_from_profile()`
  - `tools/qwen_layer3_logits_probe.py` and `tools/qwen_sparse_fidelity_check.py` expose `--q4-prefetch-profile` and `--q4-prefetch-topn`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-packed-directq4-prefetch16-france.json`
  - the smoke prefetched the top 16 global K192-missing slots from `docs/plans/qwen3.6-decode-route-profile-france8-chat3.json`
  - prefetch inserted all 16 slots, using 28,311,552 resident q4 bytes
  - the sparse first-token gate still passed with top-20 overlap 1.0, top-256 JS about `7.13e-8`, and final hidden rel L2 about `4.10e-4`
  - with only a 64 MB source-q4 cache, the run still ended at 37 resident entries, 65,470,464 resident bytes, and 3 / 182 / 145 hits / misses / evictions
  - conclusion: profile-guided prefetch is wired and exact, but 64 MB is too small for useful reuse on this forward; treat it as a runtime-cache mechanism, not a compression or speed result
- Added prompt-route-plan q4 prefetch:
  - `tools/qwen_sparse_prefix_trace.py` now ranks K192-missing route-plan slots by observed route mass
  - `tools/qwen_layer3_logits_probe.py` and `tools/qwen_sparse_fidelity_check.py` expose `--q4-prefetch-route-plan`
  - `tools/qwen_prompt_exact_plan.py` now exposes `--rmsnorm-mode`, so route plans can be generated for the current accepted `plain` source path
  - wrote `docs/plans/qwen3.6-route-plan-prefetch704-route-replay-hfoffset-4layer-smoke.json`
  - the chat replay plan has 368 K192-missing layer/experts; prefetch inserted all 368 into a 704 MB q4 cache
  - resident q4 bytes were 651,165,696 with 0 evictions
  - the matching `hf-offset` 4-layer route-replay smoke passed with top-20 overlap 1.0, top-256 JS about `3.20e-12`, and final hidden rel L2 about `1.72e-6`
  - candidate replay used 60 prefetched fallback slots from the first four layers; final q4 cache hits / misses / evictions were 60 / 368 / 0, where misses are the prefetch loads
  - wrote `docs/plans/qwen3.6-route-plan-prefetch704-route-replay-4layer-smoke.json` as a mismatch diagnostic
  - the same HF-offset replay plan fails against the `plain` 4-layer source path, confirming route replay plans are source-path-specific and a plain route plan must be generated before this is used on the current accepted plain path
  - wrote `docs/plans/qwen3.6-chat-exact-route-replay-plan-plain.json`
  - the plain no-thinking chat route plan has 2,320 prompt-local layer/experts, max 96 in one layer, and 336 K192-missing layer/experts
  - wrote `docs/plans/qwen3.6-route-plan-prefetch640-route-replay-plain-full-fidelity.json`
  - full 40-layer plain route replay with `--q4-cache-mb 640` prefetched all 336 missing slots, using 594,542,592 resident q4 bytes with 0 evictions
  - the full plain fidelity gate passed with top token `The`, top-20 overlap 1.0, top-256 JS about `1.08e-15`, final hidden rel L2 about `1.25e-6`, and max RSS about 2.30 GB
  - q4 cache hits / misses / evictions were 336 / 336 / 0; misses are the prefetch loads and hits are route-replay fallback use
  - wrote `docs/plans/qwen3.6-greedy-chat-3tok-plain-routeprefetch640.json`
  - closed-loop no-thinking chat generation with the plain route-plan prefetch produced `The`, ` capital`, ` of`, matching the earlier exact sparse prefix
  - generation started from 336 prefetched prompt slots and ended with 360 resident q4 slots, 637,009,920 resident bytes, and 1,018 / 360 / 0 q4 cache hits / misses / evictions
  - the generation smoke had 0 missing selected experts and max RSS about 2.49 GB
  - wrote `docs/plans/qwen3.6-decode-cache-estimate-chat-3tok-plain-routeprefetch640.json`
  - wrote `docs/plans/qwen3.6-routeprefetch640-generation-cache-delta.json`
  - decode expanded the full-prefix q4 fallback cache by 24 slots / 42,467,328 bytes beyond the prefetched prompt route plan
  - per generated token, new full-prefix fallback slots were 0 for `The`, 10 for ` capital`, and 14 for ` of`
  - last-token decode routes touched 143 cumulative K192-missing slots; top count-pressure layers were 10, 18, 22, 8, and 33
  - top last-token missing-mass layers were 21, 10, 18, 27, and 15
  - wrote `docs/plans/qwen3.6-greedy-chat-3tok-plain-routeprefetch608.json`
  - wrote `docs/plans/qwen3.6-routeprefetch-cache-budget-608-vs-640.json`
  - the same 3-token generation passed with `--q4-cache-mb 608`, ending with the same 360 q4 cache entries / 637,009,920 resident bytes / 0 evictions
  - compared with 640 MiB, the tighter cache saves 33,554,432 bytes of budget and leaves only 524,288 bytes of resident slack
  - wrote `docs/plans/qwen3.6-routeprefetch608-decode-new-experts.json`
  - first generated token `The` used 49 K192-missing last-token slots, all already covered by the prompt route prefetch
  - second token ` capital` introduced 10 new K192-missing slots outside the prompt plan
  - third token ` of` introduced 14 more, for 24 new decode slots / 42,467,328 q4 bytes beyond the prompt plan
  - top new decode layers by count were 22, 0, 18, 37, and 10
  - extended `tools/qwen_route_replay_cache_plan.py` with optional `--trace` inputs, so prompt-plan and decode-route cache requirements can be estimated before rerunning generation
  - wrote `docs/plans/qwen3.6-route-replay-cache-plan-plain-with-decode3.json`
  - the planner reports prompt-only closure as 336 missing slots / 594,542,592 q4 bytes and prompt-plus-3-token decode closure as 360 missing slots / 637,009,920 q4 bytes
  - combined prompt-plus-decode minimum q4 cache budget is 608 MiB for this exact trace
  - wrote `docs/plans/qwen3.6-greedy-chat-5tok-plain-routeprefetch704.json`
  - wrote `docs/plans/qwen3.6-route-replay-cache-plan-plain-with-decode5.json`
  - 5-token exact sparse chat generation produced `The`, ` capital`, ` of`, ` France`, ` is`
  - the 704 MiB q4 cache ended with 385 entries / 681,246,720 resident bytes and 0 evictions, with max RSS about 2.48 GB
  - full-prefix fallback slots by token were 336, 346, 360, 373, and 385, so decode added 49 slots / 86,704,128 q4 bytes beyond the prompt route plan
  - the cache planner reports a 650 MiB minimum q4 cache budget for this prompt plus 5-token trace
  - wrote `docs/plans/qwen3.6-greedy-chat-after-france-is-1tok-routeprefetch704.json`
  - wrote `docs/plans/qwen3.6-greedy-chat-after-france-is-bold-1tok-routeprefetch768.json`
  - wrote `docs/plans/qwen3.6-exact-sparse-chat-paris-answer-summary.json`
  - continuing from `The capital of France is` produced ` **`, then continuing once more produced `Paris`
  - combined exact sparse text reached `The capital of France is **Paris`
  - the `Paris` continuation used 419 fallback q4 slots / 741,408,768 resident q4 bytes, so a no-eviction q4 cache needs at least 708 MiB for this path
  - selected missing experts after exact fallback remained 0; max RSS across these answer-token probes was about 2.58 GB
- Added opt-in global q4 caching for packed resident experts:
  - `tools/qwen_sparse_prefix_trace.py`, `tools/qwen_layer3_logits_probe.py`, and `tools/qwen_sparse_fidelity_check.py` expose `--q4-cache-packed-experts`
  - default behavior is unchanged; the flag only matters with `--direct-q4-experts` and nonzero `--q4-cache-mb`
  - wrote `docs/plans/qwen3.6-packed-q4-global-cache-smoke.json`
  - 2-layer smoke cached 50 packed q4 expert slots / 88,473,600 bytes in a 128 MB global q4 cache, with 6 hits, 50 misses, and 0 evictions
  - this is a runtime-cache mechanism check, not a new quality or compression result
  - wrote `docs/plans/qwen3.6-route-plan-global-q4-cache-full-fidelity.json`
  - full 40-layer route-replay fidelity with `--q4-cache-packed-experts` and a 4 GiB q4 cache held all 2,320 prompt-local active exact q4 expert slots: 1,984 packed resident slots plus 336 source fallback slots
  - global q4 cache ended at 4,105,175,040 resident bytes, 2,320 entries, 3,656 hits, 2,320 misses, and 0 evictions
  - the exact sparse gate passed with top-20 overlap 1.0, top-256 JS about `1.08e-15`, final hidden rel L2 about `1.25e-6`, exact route match rate 1.0, and peak RSS about 5.04 GiB
  - wrote `docs/plans/qwen3.6-answer-paris-layer39-circuit.json`
  - wrote `docs/plans/qwen3.6-answer-paris-circuit-summary.json`
  - wrote `docs/plans/qwen3.6-answer-paris-circuit.md`
  - answer-state logit lens showed `Paris` was rank 8,404 at layer 31, rank 2 at layer 35, and rank 1 after the layer-39 mixer
  - final layer-39 MoE preserved/sharpened `Paris`: score rose from about 21.53 post-mixer to about 35.08 post-layer
  - layer-39 route was experts 146/110/63/46/12/182/243/114; expert 110 had the largest output norm and strongest direct `Paris` contribution among routed experts, while the top router-weight expert 146 slightly suppressed `Paris` in this trace
  - wrote `docs/plans/qwen3.6-answer-paris-drop-layer39-expert110.json`
  - wrote `docs/plans/qwen3.6-answer-paris-drop-layer39-shared.json`
  - wrote `docs/plans/qwen3.6-answer-paris-layer39-ablation-summary.json`
  - dropping layer-39 routed expert 110 kept `Paris` as the top token and reduced its score by about 0.81
  - dropping the layer-39 shared expert also kept `Paris` top but reduced its score by about 10.19, so shared experts remain protected
  - `tools/qwen_layer3_logits_probe.py --trace-moe-contrib-layer` now emits `without_expert_N` traces for every routed expert plus `without_shared`, so all one-at-a-time final-layer drops can be scored from one forward
  - wrote `docs/plans/qwen3.6-answer-paris-layer39-all-single-ablations.json`
  - wrote `docs/plans/qwen3.6-answer-paris-layer39-all-single-ablation-summary.json`
  - all single layer-39 component drops kept `Paris` as the top token for this answer state
  - worst routed drop was expert 110 at about -0.81 `Paris` score; shared drop was about -10.19
  - wrote `docs/plans/qwen3.6-answer-paris-layer39-routed-skip-summary.json`
  - skipping the entire layer-39 routed branch for the final answer token also kept `Paris` top, with score delta about -1.74
  - that local skip would save 8 routed expert calls but only one q4 fallback slot / 1,769,472 bytes in the K192 sparse path, because the other seven selected experts are already resident
  - added `tools/qwen_layer3_logits_probe.py --skip-last-token-routed-layer` plus the matching sparse-runner hook
  - wrote `docs/plans/qwen3.6-answer-paris-sparse-skip-layer39-routed.json`
  - wrote `docs/plans/qwen3.6-answer-paris-executable-sparse-routed-skip-summary.json`
  - executable sparse skip of all layer-39 routed experts for the final `Paris` token kept `Paris` top with score about 33.34, score delta about -1.74
  - the executable skip saved 8 final-token routed expert calls but did not reduce resident q4 cache in the full-prefix recompute trace: entries and resident bytes stayed at 419 / 741,408,768
  - added `tools/qwen_runtime_state_estimate.py`
  - wrote `docs/plans/qwen3.6-runtime-state-estimate-q4cache608.json`
  - wrote `docs/plans/qwen3.6-runtime-state-estimate-q4cache608-fp32.json`
  - estimated decode-state memory from config: 10 full-attention layers, 30 Gated DeltaNet layers, 20,480 fp16 KV bytes/token, and about 32.9 MB fp16 hybrid recurrent/conv state
  - with the observed 608 MiB q4 expert cache and a 1 GiB scratch allowance, estimated resident state is about 1.82 GiB at 8,192 tokens and 2.30 GiB at 32,768 tokens in fp16
  - the conservative fp32 state estimate is about 2.02 GiB at 8,192 tokens and 2.98 GiB at 32,768 tokens
  - raw-France highest missing-mass K192 pressure was layers 35, 18, and 28; chat highest pressure was layers 21, 10, and 18
  - conclusion: decode routing is prompt-local and narrower than static calibration-route usage, but the hot/missing layers differ by prompt, so adaptive exact caching is still the right default
- Added route-replay cache closure planning:
  - `tools/qwen_route_replay_cache_plan.py`
  - wrote `docs/plans/qwen3.6-route-replay-k192-cache-plan.json`
  - compared `docs/plans/qwen3.6-chat-exact-route-replay-plan.json` against `generated_packs/qwen3.6-k192-rolling-routed` without running model layers
  - route replay selected 3,297 unique layer/expert slots; K192 already contains 2,929 of them and misses 368
  - exact q4 source payload to close the missing replay experts is 651,165,696 bytes, about 0.606 GiB
  - dequantizing every missing expert at once would be 4,630,511,616 bytes, about 4.31 GiB; the max single-layer missing dequantized footprint is 240 MiB
  - regenerated `docs/plans/qwen3.6-current-source-status.json` with this cache-plan summary while preserving `BROKEN_SOURCE` / `SPARSE_OK_BUT_SOURCE_BAD`
  - this supports on-demand exact expert loading for route replay; it is not a compression-quality result and does not change the `BROKEN_SOURCE` status
- Promoted K192 plus on-demand exact missing experts to the current exact-sparse mechanics gate:
  - `tools/qwen_sparse_fidelity_check.py` now includes fallback expert uses, fallback unique layer experts, fallback cache bytes, fallback source q4 bytes, max layer fallback bytes, and remaining missing count in its compact cache summary
  - wrote `docs/plans/qwen3.6-route-replay-k192-load-missing-full-fidelity.json`
  - command used `--candidate route-replay --load-missing-experts --enforce` against `generated_packs/qwen3.6-k192-rolling-routed` and the exact chat route replay plan
  - pass: top token match true, top-20 overlap 1.0, top-256 JS 0.0, final hidden relative L2 0.0, route exact match 1.0, rank regression 0, score drop 0.0
  - loaded 486 fallback expert uses covering 368 unique layer/expert slots, with 0 remaining dropped experts
  - fallback exact q4 source payload was 651,165,696 bytes, about 0.606 GiB; summed per-layer dequantized fallback cache was 4.31 GiB with a 240 MiB max layer footprint
  - `/usr/bin/time -l` measured 1,842,216,960 bytes max RSS, about 1.72 GiB, under the 8 GB cap
  - regenerated `docs/plans/qwen3.6-current-source-status.json` from this K192 on-demand exact fidelity artifact; status remains `BROKEN_SOURCE` because the source trajectory still ranks ` Paris` at 115,551
- Added an RMSNorm convention diagnostic for the broken source path:
  - `tools/qwen_rmsnorm_mode_probe.py`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-source-probe.json`
  - extended the same tool with `--ablate`
  - wrote `docs/plans/qwen3.6-rmsnorm-ablation-probe.json`
  - plain RMSNorm weights, without the HF `1 + weight` offset, moved ` Paris` from rank 115,551 to rank 188 on the no-thinking chat France prompt
  - ablation results:
    - layer norms HF-offset + final norm HF-offset: ` Paris` rank 115,551, top token `.`
    - layer norms HF-offset + final norm plain: ` Paris` rank 124,663, top token `.`
    - layer norms plain + final norm HF-offset: ` Paris` rank 204, top token `The`
    - layer norms plain + final norm plain: ` Paris` rank 188, top token `The`
  - top token changed from `.` to `The`; this is still not accepted quality, but it strongly suggests the Unsloth MLX checkpoint norm convention or conversion path differs from the current manual HF-offset source path
  - the ablation points at layer RMSNorm convention, not final norm alone, as the main source-path issue
  - final hidden norm dropped from 162.12 to 106.45
  - `/usr/bin/time -l` measured 1,688,928,256 bytes max RSS, about 1.57 GiB
  - the ablation run measured 1,742,454,784 bytes max RSS, about 1.62 GiB
  - `mlx_lm` is not installed locally, so this remains a diagnostic until checked against a trusted official or MLX runtime
- Ran plain-RMSNorm raw prompt probes:
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-raw-france.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-raw-fox.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-raw-arithmetic.json`
  - recorded summary in `docs/plans/qwen3.6-rmsnorm-plain-raw-probes.md`
  - `The capital of France is`: ` Paris` improved from rank 22,836 / top `ien` to rank 1 / top ` Paris`; max RSS 1,683,619,840 bytes
  - `The quick brown fox`: ` jumps` improved from rank 3,827 / top ` types` to rank 1 / top ` jumps`; max RSS 1,663,746,048 bytes
  - `2 + 2 = `: `4` improved from rank 14 / top space to rank 2 while top became `5`; max RSS 1,680,588,800 bytes
  - conclusion: plain layer RMSNorm makes raw completions sane under the 8 GB cap, but the chat teacher path remains untrusted until checked against official or MLX runtime behavior
- Verified exact sparse fidelity for the plain-RMSNorm raw source path:
  - `tools/qwen_sparse_fidelity_check.py` now accepts `--rmsnorm-mode hf-offset|plain`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
  - command used `--rmsnorm-mode plain --candidate sparse --load-missing-experts --enforce`
  - pass: three raw prompts all kept top-20 overlap 1.0, route exact match 1.0, rank regression 0, and no remaining dropped experts
  - `The capital of France is`: source and sparse both top ` Paris`, target rank 1; fallback loaded 171 unique layer/expert slots
  - `The quick brown fox`: source and sparse both top ` jumps`, target rank 1; fallback loaded 81 unique layer/expert slots
  - `2 + 2 = `: source and sparse both top `5`, target `4` rank 2; fallback loaded 145 unique layer/expert slots
  - total max RSS for the three-case gate was 1,882,931,200 bytes, about 1.75 GiB
- Verified exact sparse fidelity for plain-RMSNorm no-thinking chat:
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-chat-k192-load-missing-fidelity.json`
  - command used the chat prompt from `docs/plans/qwen3.6-chat-exact-route-replay-plan.json`, `--rmsnorm-mode plain`, `--candidate sparse`, `--load-missing-experts`, and target `The`
  - source and sparse both predicted `The` at rank 1
  - top-20 overlap 1.0, top-256 JS about 9.01e-16, final hidden relative L2 about 1.79e-6, route exact match 1.0, rank regression 0, and 0 remaining dropped experts
  - fallback loaded 776 expert uses covering 336 unique layer/expert slots, with 594,542,592 bytes exact q4 fallback payload
  - `/usr/bin/time -l` measured 1,859,731,456 bytes max RSS, about 1.73 GiB
  - this makes the local plain-RMSNorm chat path mechanically sane under exact sparse execution, but it is still not a trusted teacher until compared against official or MLX runtime behavior
- Added a plain-path current status artifact:
  - `tools/qwen_current_status.py` now accepts an empty `--policy ''` and reports compact summaries for all fidelity cases
  - wrote `docs/plans/qwen3.6-current-plain-status.json`
  - current local plain path labels are `LOCAL_SOURCE_OK_UNTRUSTED` and `SPARSE_OK_AGAINST_LOCAL_SOURCE` for the no-thinking chat France prompt
  - source and sparse both predict `The` at rank 1, with top-20 overlap 1.0, top-256 JS about 9.01e-16, final hidden relative L2 about 1.79e-6, and route exact match 1.0
  - next gate remains official or MLX runtime comparison before treating this as a trusted teacher
- Added current working path runbook:
  - `docs/plans/qwen3.6-current-working-path.md`
  - records the local plain-RMSNorm K192 exact-fallback path, main fidelity command, 8-token generation command, decode-cache estimate command, memory numbers, and remaining official/MLX teacher gate
- Prepared the official-teacher comparator for the plain path:
  - `tools/qwen_compare_source_to_golden.py` now accepts `--rmsnorm-mode hf-offset|plain`
  - `docs/plans/qwen3.6-current-working-path.md` includes the future `--rmsnorm-mode plain` source-to-golden command
- Ran plain-RMSNorm K192 exact-sparse greedy generation smokes:
  - `tools/qwen_layer3_logits_probe.py` now supports `--rmsnorm-mode hf-offset|plain` and passes `--load-missing-experts` through `--generate`
  - `tools/qwen_layer3_logits_probe.py --generate-trace-routes` now records per-generated-token fallback counts/bytes and optional last-token top-8 routes for every layer
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-routes.json`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok-routes.json`
  - raw France generated ` Paris`, `,`, ` a`, yielding `The capital of France is Paris, a`; max RSS 1,888,026,624 bytes
  - no-thinking chat generated `The`, ` capital`, ` of`, yielding the expected start `The capital of`; max RSS 1,925,054,464 bytes
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok.json`
  - 8-token raw France generated ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`, yielding `The capital of France is Paris, a city renowned for its iconic`
  - 8-token raw France max RSS was 1,747,566,592 bytes, about 1.63 GiB; runtime was 193.42 s real
  - raw France fallback unique layer/expert slots grew from 171 -> 184 -> 214 across the three generated tokens
  - no-thinking chat fallback unique layer/expert slots grew from 336 -> 346 -> 360
  - adjacent generated-token top-8 routes were volatile: mean top-8 overlap was 0.25-0.37 across layers and no layer had an exactly identical top-8 route set between adjacent generated tokens
  - clarified that generated rows trace the last input token used to produce the next token, and fallback byte totals in these JSONs are full recompute-pass totals
  - added `tools/qwen_decode_cache_estimate.py`
  - wrote `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate.json`
  - `tools/qwen_decode_cache_estimate.py` now emits per-layer selected/missing expert slots plus a sorted top-missing layer list
  - `tools/qwen_decode_cache_estimate.py` now also sums router weights for K192-missing slots and emits top missing-weight layers
  - added a decoder-cache estimate from cumulative last-token route misses:
    - raw France cumulative K192-missing layer/expert slots grew 67 -> 95 -> 128, about 216.0 MiB q4 by step 3
    - no-thinking chat cumulative K192-missing layer/expert slots grew 49 -> 90 -> 143, about 241.3 MiB q4 by step 3
  - top cumulative missing layers after three tokens:
    - raw France: layers 5 and 10 each had 6 missing slots; layers 6/11/18/21/28/30 each had 5
    - no-thinking chat: layer 10 had 8 missing slots; layers 18/22 had 7; layers 8/33 had 6
  - top cumulative missing-weight layers after three tokens:
    - raw France: layer 35 weight 1.373, layer 6 weight 1.248, layer 10 weight 1.148, layer 30 weight 1.115
    - no-thinking chat: layer 21 weight 1.519, layer 10 weight 1.360, layer 18 weight 1.306, layer 27 weight 1.266
  - conclusion: cache sizing can use missing-slot counts, but compression should protect high missing-weight layers first
  - this supports on-demand exact fallback during decode; prompt-local closure alone is not enough for generated-token trajectories
  - these are recompute-each-token quality/mechanics probes, not the final cached decoder
- Strengthened sparse fidelity gates:
  - `tools/qwen_sparse_fidelity_check.py` now requests at least top-256 logits
  - added `top20_overlap` and `top256_js` to each case
  - added enforceable thresholds `--min-top20-overlap` and `--max-top256-js`
  - wrote `docs/plans/qwen3.6-sparse-fidelity-gates-smoke.json`
  - 3-layer exact-fallback smoke passed source fidelity with top-token match, top-20 overlap 1.0, top-256 JS about 3.1e-13, zero target-rank regression, and about 1.57 GB max RSS
  - this verifies sparse/source fidelity mechanics only; it does not change the current `BROKEN_SOURCE` status
- Added route-replay support to sparse fidelity checks:
  - `tools/qwen_sparse_fidelity_check.py --candidate route-replay --route-replay PLAN.json`
  - `--route-replay-target` lets the checker use the exact prompt embedded in the route plan without shell-trimming trailing chat-template newlines
  - wrote `docs/plans/qwen3.6-route-replay-fidelity-smoke.json`
  - 4-layer route-replay smoke against `generated_packs/qwen3.6-chat-exact-routed` passed source fidelity exactly: top-token match, top-20 overlap 1.0, top-256 JS 0.0, zero target-rank regression, and zero score drop
  - smoke used about 1.67 GB max RSS; source top token was still `zg`, so this remains `SPARSE_OK_BUT_SOURCE_BAD`
- Added final hidden-state drift to sparse fidelity checks:
  - `tools/qwen_layer3_logits_probe.py` can return the final normalized hidden vector for internal callers
  - `tools/qwen_sparse_fidelity_check.py` now reports `final_hidden_rel_l2`
  - added enforceable threshold `--max-hidden-rel-l2`, default `1e-3`
  - wrote `docs/plans/qwen3.6-route-replay-hidden-fidelity-smoke.json`
  - 4-layer route replay passed with final hidden relative L2 0.0, top-20 overlap 1.0, top-256 JS 0.0, and about 1.67 GB max RSS
- Added route-overlap gates to sparse fidelity checks:
  - sparse/replay layer summaries now expose the last-token route
  - `tools/qwen_sparse_fidelity_check.py` now reports route mean/min overlap, top-1 route match rate, exact route match rate, layer count, and worst layer
  - added enforceable thresholds `--min-route-overlap` and `--min-route-top1-match-rate`, default `0.95`
  - wrote `docs/plans/qwen3.6-route-replay-route-fidelity-smoke.json`
  - 4-layer route replay passed with route mean overlap 1.0, min overlap 1.0, top-1 match rate 1.0, exact match rate 1.0, final hidden relative L2 0.0, and about 1.67 GB max RSS
- Ran full 40-layer materialized route replay fidelity:
  - wrote `docs/plans/qwen3.6-route-replay-full-fidelity.json`
  - command compared source-top8 against `generated_packs/qwen3.6-chat-exact-routed` with `docs/plans/qwen3.6-chat-exact-route-replay-plan.json`
  - passed every current source-fidelity gate: top-token match, top-20 overlap 1.0, top-256 JS 0.0, final hidden relative L2 0.0, route mean/min overlap 1.0, route top-1 match rate 1.0, route exact match rate 1.0, zero target-rank regression, and zero score drop
  - checked all 40 layers and used about 1.68 GB max RSS
  - source and replay both predicted `.` for the no-thinking chat prompt, with ` Paris` rank 115,551, so this proves route replay mechanics but leaves the local source path in `BROKEN_SOURCE` / `SPARSE_OK_BUT_SOURCE_BAD`
- Added tokenizer parity check:
  - `tools/qwen_tokenizer_parity.py`
  - wrote `docs/plans/qwen3.6-tokenizer-parity.json`
  - compared the official `AutoTokenizer` prompt-ID package against the local raw `tokenizers.Tokenizer.from_file` path used by probes
  - all 10 golden prompts matched exactly under both local default encoding and explicit `add_special_tokens=false`
  - this rules out tokenizer ID drift as the current source failure
- Added golden teacher sanity checker:
  - `tools/qwen_check_golden_sanity.py`
  - validates a future official-runtime `golden/` dump before using it as truth
  - now checks `manifest.json`, manifest-listed files, copied prompt arrays, forwarded token IDs, case counts, selected `auto_class`, minimum top-k row count, top-k row validity, and hidden/router trace-array presence and shape
  - ranks each prompt's first expected target token inside `final_logits_top1024`
  - uses stricter target-rank ceilings for raw completion, raw QA, and no-thinking chat prompts
  - intended run order is now dump golden -> sanity-check golden -> compare local source to golden
- Added output-token policy probe:
  - `tools/qwen_output_token_policy.py`
  - wrote `docs/plans/qwen3.6-route-replay-full-top64.json`
  - wrote `docs/plans/qwen3.6-output-token-policy.json`
  - classified the full-depth route-replay top-64 logits for the no-thinking France prompt
  - top token `.` is plain text, not special/control
  - top-64 contained 0 special tokens and 0 control tokens
  - this rules out special-token output masking as the reason ` Paris` ranks 115,551 in the local source-equivalent path
- Added current source-status summarizer:
  - `tools/qwen_current_status.py`
  - wrote `docs/plans/qwen3.6-current-source-status.json`
  - summarizes existing full route-replay and output-token-policy artifacts without rerunning the model
  - now accepts `--cache-plan` and embeds a compact exact sparse runtime-plan summary without changing the source-quality labels
  - current labels are `BROKEN_SOURCE` and `SPARSE_OK_BUT_SOURCE_BAD`
  - recorded evidence: source top token `.`, ` Paris` rank 115,551, route replay top-20 overlap 1.0, top-256 JS 0.0, final hidden relative L2 0.0, exact route match rate 1.0, and 0 special/control tokens in top-k
- Added broader sparse-route calibration prompts:
  - `docs/plans/qwen3.6-calibration-prompts-v2.txt`
  - 10 prompts, 6 suffix tokens each, 60 routed tokens total
- Generated a v2 K192 sparse-aware layers 0-7 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-7-v2-plan.json`
  - planner peak RSS was about 1.08 GB
  - the previous K192 pack retained only 87.46% mean routed mass on the broader v2 calibration routes
- Generated the ignored v2 K192 routed pack:
  - `generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-v2-routed`
  - about 2.73 GB tensor payload
  - extraction peak RSS was about 1.34 GB
- Tested two held-out prompts with the v2 pack:
  - refactor prompt layer-7 retained mass: 99.04%
  - suffix-attention prompt layer-7 retained mass: 86.63%
  - no zero-kept routes in either held-out trace
- Ran held-out 8-layer streamed logits:
  - peak RSS was about 1.66 GB
  - top tokens remain nonsensical, confirming the current 8-layer path is still not generation-quality
- Recorded results in `docs/plans/qwen3.6-layers0-7-calibration-v2.md`
- Extended sparse execution through layers 0-11:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-11-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-plus-layers8-11-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-plus-layers8-11-routed`
  - pack tensor payload is about 4.09 GB
  - 12-layer refactor trace used about 1.07 GB max RSS
  - 12-layer suffix-attention trace used about 1.09 GB max RSS
- Ran 12-layer streamed logits:
  - refactor prompt used about 1.66 GB max RSS and top token was `ãĥĬãĥł`
  - suffix-attention prompt used about 1.68 GB max RSS and top token was `ropped`
  - results are still not generation-quality
- Recorded results in `docs/plans/qwen3.6-layers0-11-sparse-logits.md`
- Tested full-context execution for layers 0-11:
  - using `--last-tokens 64` includes the whole short held-out prompts
  - old 12-layer pack retained 82.41% layer-11 mass on the refactor prompt and 79.38% on the suffix-attention prompt
- Generated a full-context K192 sparse-aware layers 0-11 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-11-fullctx-plan.json`
  - planner peak RSS was about 1.09 GB
  - the previous 12-layer pack retained 87.56% mean routed mass on the full-context v2 calibration routes
  - the new full-context plan retained 99.28% mean routed mass
- Generated the ignored full-context K192 routed pack:
  - `generated_packs/qwen3.6-k192-sparse-prefix-layers0-11-fullctx-routed`
  - about 4.09 GB tensor payload
  - extraction peak RSS was about 1.34 GB
- Tested held-out full-context prompts with the new pack:
  - refactor prompt layer-11 retained mass improved to 96.32%
  - suffix-attention prompt layer-11 retained mass improved to 95.27%
  - streamed logits stayed under about 1.68 GB max RSS
  - logits remain nonsensical after 12 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-11-full-context.md`
- Extended sparse execution through layers 0-15:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-15-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-plus-layers12-15-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-plus-layers12-15-routed`
  - pack tensor payload is about 5.45 GB
  - source planner peak RSS was about 1.09 GB
  - extraction peak RSS was about 1.34 GB
  - 16-layer held-out traces stayed around 1.08 GB max RSS
- Ran 16-layer streamed logits:
  - refactor prompt used about 1.62 GB max RSS and top token was `mdb`
  - suffix-attention prompt used about 1.68 GB max RSS and top token was `xiv`
  - logits remain nonsensical after 16 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-15-sparse-logits.md`
- Generated a full-context K192 sparse-aware layers 0-15 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-15-fullctx-plan.json`
  - planner peak RSS was about 1.10 GB
  - the previous 16-layer pack retained 95.49% mean routed mass on full-context calibration routes
  - the full-context plan retained 99.48% mean routed mass
- Generated the ignored full-context K192 layers 0-15 routed pack:
  - `generated_packs/qwen3.6-k192-sparse-prefix-layers0-15-fullctx-routed`
  - about 5.45 GB tensor payload
  - extraction peak RSS was about 1.34 GB
- Tested held-out full-context prompts with the calibrated 16-layer pack:
  - refactor prompt layer-15 retained mass improved to 98.76%
  - suffix-attention prompt layer-15 retained mass improved to 97.27%
  - streamed logits stayed under about 1.67 GB max RSS
  - logits remain nonsensical after 16 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-15-full-context.md`
- Extended sparse execution through layers 0-19:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-19-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-plus-layers16-19-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-plus-layers16-19-routed`
  - pack tensor payload is about 6.82 GB
  - source planner peak RSS was about 1.08 GB
  - extraction peak RSS was about 1.34 GB
  - 20-layer held-out traces stayed around 1.08 GB max RSS
- Ran 20-layer full-context streamed logits:
  - refactor prompt used about 1.67 GB max RSS and top token was `aters`
  - suffix-attention prompt used about 1.68 GB max RSS and top token was `Sez`
  - refactor prompt layer-19 retained mass was 92.23%
  - suffix-attention prompt layer-19 retained mass was 95.64%
  - logits remain nonsensical after 20 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-19-sparse-logits.md`
- Extended sparse execution through layers 0-23:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-23-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-plus-layers20-23-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-plus-layers20-23-routed`
  - pack tensor payload is about 8.18 GB and disk size is about 7.6 GB
  - source planner peak RSS was about 1.07 GB
  - extraction peak RSS was about 1.34 GB
  - 24-layer held-out traces stayed around 1.08 GB max RSS
- Ran 24-layer full-context streamed logits:
  - refactor prompt used about 1.67 GB max RSS and top token was `aters`
  - suffix-attention prompt used about 1.68 GB max RSS and top token was `Ø§Ø¡`
  - refactor prompt layer-23 retained mass was 85.13%
  - suffix-attention prompt layer-23 retained mass was 84.04%
  - logits remain nonsensical after 24 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-23-sparse-logits.md`
- Generated a full-context K192 sparse-aware layers 0-23 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-23-fullctx-plan.json`
  - planner peak RSS was about 1.10 GB
  - the previous 24-layer pack retained 95.69% mean routed mass on full-context calibration routes
  - the full-context plan retained 99.64% mean routed mass
- Generated the ignored full-context K192 layers 0-23 routed pack:
  - `generated_packs/qwen3.6-k192-sparse-prefix-layers0-23-fullctx-routed`
  - about 8.18 GB tensor payload and 7.6 GB on disk
  - extraction peak RSS was about 1.34 GB
- Tested held-out full-context prompts with the calibrated 24-layer pack:
  - refactor prompt layer-23 retained mass improved to 99.10%
  - suffix-attention prompt layer-23 retained mass improved to 97.58%
  - streamed logits stayed under about 1.67 GB max RSS
  - logits remain nonsensical after 24 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-23-full-context.md`
- Extended sparse execution through layers 0-27 from the calibrated 24-layer base:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-27-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-routed`
  - pack tensor payload is about 9.54 GB and disk size is about 8.9 GB
  - source planner peak RSS was about 1.08 GB
  - extraction peak RSS was about 1.34 GB
  - source-only layer-27 retained mass was 91.59% and 90.49% on the two held-out prompts
- Generated a full-context K192 sparse-aware layers 0-27 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-27-fullctx-plan.json`
  - planner peak RSS was about 1.11 GB
  - the previous 28-layer pack retained 97.64% mean routed mass on full-context calibration routes
  - the full-context plan retained 99.61% mean routed mass
- Generated the ignored full-context K192 layers 0-27 routed pack:
  - `generated_packs/qwen3.6-k192-sparse-prefix-layers0-27-fullctx-routed`
  - about 9.54 GB tensor payload and 8.9 GB on disk
  - extraction peak RSS was about 1.34 GB
- Tested held-out full-context prompts with the calibrated 28-layer pack:
  - refactor prompt layer-27 retained mass improved to 96.44%
  - suffix-attention prompt layer-27 retained mass improved to 96.26%
  - streamed logits stayed under about 1.69 GB max RSS
  - logits remain nonsensical after 28 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-27-full-context.md`
- Extended sparse execution through layers 0-31 from the calibrated 28-layer base:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-31-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-routed`
  - pack tensor payload is about 10.91 GB and disk size is about 10 GB
  - source planner peak RSS was about 1.08 GB
  - extraction peak RSS was about 1.34 GB
  - source-only layer-31 retained mass was 87.12% and 91.04% on the two held-out prompts
- Generated a full-context K192 sparse-aware layers 0-31 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-31-fullctx-plan.json`
  - planner peak RSS was about 1.13 GB
  - the previous 32-layer pack retained 97.87% mean routed mass on full-context calibration routes
  - the full-context plan retained 99.70% mean routed mass
- Overwrote the 32-layer generated pack with the calibrated routes to avoid another 10 GB directory:
  - `generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-routed`
  - extraction peak RSS was about 1.34 GB
- Tested held-out full-context prompts with the calibrated 32-layer pack:
  - refactor prompt layer-31 retained mass improved to 97.72%
  - suffix-attention prompt layer-31 retained mass improved to 97.01%
  - streamed logits stayed under about 1.69 GB max RSS
  - logits remain nonsensical after 32 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-31-full-context.md`
- Extended sparse execution through layers 0-35 using a rolling pack directory:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-35-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers32-35-plan.json`
  - generated `generated_packs/qwen3.6-k192-rolling-routed`
  - pack tensor payload is about 12.27 GB and disk size is about 11 GB
  - source planner peak RSS was about 1.10 GB
  - extraction peak RSS was about 1.34 GB
  - source-only layer-35 retained mass was 90.82% and 94.20% on the two held-out prompts
- Generated a full-context K192 sparse-aware layers 0-35 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-35-fullctx-plan.json`
  - planner peak RSS was about 1.13 GB
  - the previous 36-layer pack retained 97.72% mean routed mass on full-context calibration routes
  - the full-context plan retained 99.69% mean routed mass
- Overwrote the rolling pack with calibrated 36-layer routes:
  - `generated_packs/qwen3.6-k192-rolling-routed`
  - extraction peak RSS was about 1.34 GB
- Tested held-out full-context prompts with the calibrated 36-layer pack:
  - refactor prompt layer-35 retained mass improved to 98.66%
  - suffix-attention prompt layer-35 retained mass improved to 98.42%
  - streamed logits stayed under about 1.67 GB max RSS
  - logits remain nonsensical after 36 of 40 layers
- Recorded results in `docs/plans/qwen3.6-layers0-35-full-context.md`
- Extended sparse execution through all layers 0-39 using the rolling pack directory:
  - generated `docs/plans/qwen3.6-k192-true-prefix-layers0-39-plan.json`
  - generated composite `docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers36-39-plan.json`
  - overwrote `generated_packs/qwen3.6-k192-rolling-routed`
  - pack tensor payload is about 13.63 GB and disk size is about 13 GB
  - source planner peak RSS was about 1.08 GB
  - extraction peak RSS was about 1.34 GB
  - source-only layer-39 retained mass was 86.56% and 91.64% on the two held-out prompts
- Generated a full-context K192 sparse-aware layers 0-39 plan:
  - `docs/plans/qwen3.6-k192-sparse-prefix-layers0-39-fullctx-plan.json`
  - planner peak RSS was about 1.14 GB
  - the previous 40-layer pack retained 98.30% mean routed mass on full-context calibration routes
  - the full-context plan retained 99.72% mean routed mass
- Tested held-out full-context prompts with the calibrated 40-layer pack:
  - refactor prompt layer-39 retained mass improved to 98.44%
  - suffix-attention prompt layer-39 retained mass improved to 99.41%
  - streamed logits stayed under about 1.67 GB max RSS
  - full-depth logits became token-like but still not useful enough for generation
- Added `--generate N` to `tools/qwen_layer3_logits_probe.py` for a tiny greedy recompute-each-token probe.
- Ran a two-token greedy probe:
  - prompt: `The capital of France is`
  - output: `The capital of France is点尔顿`
  - peak RSS was about 1.73 GB
  - result is not working generation
- Recorded results in `docs/plans/qwen3.6-layers0-39-full-context.md`
- Fixed a runner fidelity bug in linear-attention layers:
  - `linear_attn.norm` is Qwen's gated RMSNorm and uses `weight * norm(core) * silu(z)`
  - the runner previously reused the normal Qwen RMSNorm helper and applied `(1 + weight) * norm(core) * silu(z)`
  - layer-0 `linear_attn.norm.weight` mean is about 0.884, so the old path was materially too large
- Recalibrated the full 40-layer K192 rolling pack under the corrected runner:
  - generated `docs/plans/qwen3.6-k192-sparse-prefix-layers0-39-normfix-plan.json`
  - previous full-context plan retained only 94.23% mean routed mass under the corrected runner
  - corrected plan retained 99.20% mean routed mass with 100% top-1 keep rate
  - overwrote `generated_packs/qwen3.6-k192-rolling-routed`
- Rechecked `The capital of France is` after the norm fix and recalibration:
  - layer-39 retained mass was 98.10%
  - top tokens were still wrong, headed by `-te`
  - generation remains unresolved
- Verified the local gated-delta recurrence against Transformers' `torch_recurrent_gated_delta_rule` on a random tensor:
  - max absolute delta was 0.0
- Added `--source-top8` to `tools/qwen_layer3_logits_probe.py`:
  - streams the model's configured 8 active experts per token directly from the source safetensors
  - bypasses the K192 routed pack while reusing the same attention, MoE, final norm, and streamed `lm_head` path
- Ran a full 40-layer source-top8 logits probe:
  - prompt: `The capital of France is`
  - top token was `ien`, not `Paris`
  - wall time was about 28.4 s
  - max RSS was about 1.57 GB and peak memory footprint was about 0.96 GB
  - config check: 40 layers, 256 experts, 8 experts/token, 30 linear-attention layers, 10 full-attention layers
  - this rules out K192 expert retention as the immediate cause of the failed France prompt
- Ran source-top8 with the tokenizer's exact text-only chat template:
  - prompt suffix: `<|im_start|>assistant\n<think>\n`
  - top token was still wrong
  - wall time was about 109.1 s
  - max RSS was about 1.55 GB
- Ran local reference-parity checks against installed Transformers `qwen3_5_moe` modules:
  - final `Qwen3_5MoeRMSNorm` matched exactly
  - layer-39 MoE block matched with max absolute delta about `5.8e-7`
  - full decoder layer 39 matched with max absolute delta about `2.5e-5`
  - full decoder layer 0 matched with max absolute delta about `1.3e-5`
  - all checks stayed under the 8 GB RAM cap
- Checked installed Transformers Metal affine dequantization:
  - local unpack/dequant uses the same bit order and `scale * q + bias` formula
- Added `tools/qwen_reference_layer_trace.py`:
  - streams one installed Transformers `qwen3_5_moe` decoder layer at a time
  - compares that reference path against the local source-top8 path without loading the full model
  - streams `lm_head` on both final hidden states
- Extended `tools/qwen_layer3_logits_probe.py`:
  - top logits now include decoded text, not only raw byte-level token strings
  - `--score-text TEXT` reports score and exact next-token rank for expected tokens
- Ran reference-layer traces on `The capital of France is`:
  - 4-layer trace max layer delta was about `3.8e-6`
  - 40-layer trace wall time was about 471.2 s
  - 40-layer trace max RSS was about 4.47 GB
  - worst layer was layer 39 with max delta about `0.265` and mean delta about `0.019`
  - final norm delta max was about `1.72`, mean about `0.384`
  - local top token and reference top token were both `ien`
- Checked output-head availability:
  - checkpoint has only `language_model.lm_head`
  - `mtp_num_hidden_layers` is present in config, but no separate MTP/head tensors are present in `model.safetensors.index.json`
- Checked official runtime availability:
  - MPS is available
  - `kernels`, `mlx`, and `mlx_lm` are not installed locally
- Scored expected next tokens on the source-top8 path:
  - raw prompt `The capital of France is`: ` Paris` ranked 22,836 with score about 2.55 while top token `ien` scored about 16.93
  - tokenizer chat prompt ending in `<think>\n`: top decoded token was `型的`
  - on that chat prompt, ` First` ranked 21,918, ` The` ranked 20,191, and ` Okay` ranked 131,383
- Ran a tiny source-top8 next-token eval with no new packs:
  - `The quick brown fox` -> target ` jumps` ranked 3,827; top token was ` types`
  - `2 + 2 = ` -> target `4` ranked 14; top token was a space
  - `def add(a, b):\n    return` -> target ` a` ranked 186; top token was `__`
  - each eval stayed below about 1.56 GB max RSS
  - multi-token `--score-text` rows are per-token ranks at the same next-token position, not chained autoregressive ranks

### Notes

- Broader calibration helped routing more than simply increasing K on the old narrow calibration.
- Full-context calibration improved routing sharply through all 40 layers.
- Layers 0-39 now run under the RAM cap with full-context prompts and streamed logits.
- Full-depth logits are no longer pure noise, but greedy generation still fails.
- The linear-attention gated RMSNorm bug was real, but fixing it did not make generation work.
- Source top-8 logits still fail, while one-layer local reference checks pass; the next work should compare full-run hidden states/logits against an official MLX or Transformers forward path.
- Full-run streamed Transformers-layer reference also produces the same bad `ien` top token, so the current failure is shared by the source-dequant path.
- Expected-token scoring shows the failure is not a near miss; the desired raw completion token is tens of thousands of ranks below the top.
- Tiny eval shows some residual signal, especially arithmetic, but top-token calibration is not generation-ready.
- Added `--compare-embed-head` to `tools/qwen_layer3_logits_probe.py`:
  - compares the real `language_model.lm_head` against using `language_model.model.embed_tokens` as a diagnostic tied head
  - `The capital of France is`: ` Paris` rank worsened from 22,836 with `lm_head` to 102,561 with the embedding head
  - `2 + 2 = `: `4` rank worsened from 14 with `lm_head` to 248,304 with the embedding head
  - both probes stayed below about 1.58 GB max RSS
- Conclusion from the head diagnostic:
  - the dedicated `lm_head` is materially better than the input embedding matrix
  - the failure is not fixed by tying or substituting the embedding head
- Checked prompt/position conventions:
  - `chat_template.jinja` emits `<|im_start|>assistant\n<think>\n` for normal thinking-mode generation, matching the earlier chat probe
  - for text-only inputs, the wrapper returns `position_ids=None` and the text model infers standard sequential positions from `cache_position`
  - raw `tokenizers.Tokenizer` special-token IDs match `AutoTokenizer` for `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, and the exact chat prompt used in probes
- Added `--compare-normalized-head` to `tools/qwen_layer3_logits_probe.py`:
  - normalizes each `lm_head` row before scoring to test whether high-norm output rows dominate bad logits
  - `The capital of France is`: ` Paris` rank moved only from 22,836 to 20,419
  - `2 + 2 = `: `4` rank moved from 14 to 17
  - top tokens stayed wrong
  - both probes stayed below about 1.54 GB max RSS
- Conclusion from normalized-head scoring:
  - simple row-norm calibration does not repair generation
- Tested official MLX runtime feasibility without adding project dependencies:
  - created and removed temporary `/tmp/bitai-mlx-venv` with `mlx-lm 0.31.3`, `mlx 0.31.2`, and `mlx-metal 0.31.2`
  - CLI activation quantization is unsupported for this quantization mode and failed fast at about 0.46 GB RSS
  - CLI generation without activation quantization was killed by the OS after about 49.2 s, with process RSS only about 1.08 GB, likely due to Metal/unified memory pressure outside normal RSS
  - lazy `mlx_lm.utils.load(..., lazy=True)` still crossed the watchdog and was killed at about 8.77 GB RSS before producing the first token
  - conclusion: full official MLX forward is not usable inside the 8 GB budget on this machine
- Added route concentration metrics to `tools/qwen_true_prefix_route_plan.py`:
  - reports active experts, effective mass experts, top-8/top-16/top-32 routed mass share, token route entropy, top-1 route weight, and top-2 gap
- Generated `docs/plans/qwen3.6-france-route-profile.json` for `The capital of France is`:
  - 40 source layers, top-8 routed experts, no new pack
  - wall time was about 24.1 s
  - max RSS was about 1.00 GB
  - average active experts per layer: about 32.7
  - average effective mass experts per layer: about 15.6
  - average routed mass covered by the hottest experts: K8 about 60.4%, K16 about 81.0%, K32 about 99.3%
  - late layers 32 and 38 were the weakest K16 layers, with only about 59.9% and 61.7% mass in the hottest 16 experts
- Generated `docs/plans/qwen3.6-calibration-route-profile.json` across the 10-prompt calibration set:
  - 40 source layers, 60 routed tokens total, no new pack
  - rerun with prompt-cache metrics took about 512.8 s
  - max RSS was about 1.03 GB
  - average active experts per layer: about 155.3 of 256
  - average effective mass experts per layer: about 42.6
  - static hottest-expert mass coverage dropped to K8 about 34.4%, K16 about 47.1%, K32 about 62.9%, K64 about 81.1%
  - static K64 routed expert payload estimate is about 4.53 GB, but it still misses about 18.9% routed mass on this prompt set
  - weakest layers for static K64 were layer 3 at about 71.6% retained mass, layer 34 at about 72.4%, and layer 33 at about 73.1%
  - prompt-specific expert caching improves coverage sharply:
    - per-prompt K8 retained about 51.6% average routed mass
    - per-prompt K16 retained about 72.1%
    - per-prompt K32 retained about 95.3%
    - worst prompt/layer at per-prompt K32 retained about 80.6%
    - per-prompt K64 retained 100% on this probe because 6 tokens x top-8 routes exposes at most 48 experts per prompt/layer
  - conclusion: per-token routing is sparse, but prompt-set expert usage is broad; fixed global K32/K64 pruning is too lossy, while prompt-specific/adaptive expert caching is a viable next compression path
- Added `--source-prompt-cache-k N` to `tools/qwen_layer3_logits_probe.py`:
  - chooses the prompt-local hottest routed experts per layer from source router scores
  - computes only those source experts and drops the rest without creating a pack
- Added `--source-prompt-cache-layers A,B,C` to apply that cache only on selected layers while running source-top8 elsewhere.
- Ran prompt-cache logits probes on `The capital of France is`:
  - K32 retained about 99.09% routed mass, but top token changed to ` entries`; ` Paris` fell to rank 140,498
  - K36 retained about 99.97% routed mass, but top token changed to newline-newline; ` Paris` rank was 22,992
  - K64 retained 100% routed mass and matched source-top8: top token `ien`, ` Paris` rank 22,836
  - all three probes stayed around 1.56 GiB max RSS
  - conclusion: aggregate retained route mass is not enough; rare low-mass experts can still affect final logits, so adaptive caching must preserve route identity/fidelity, not just mass
- Ran K32 selected-layer sensitivity probes on `The capital of France is`:
  - layer 37 only: top token stayed `ien`, matching source-top8
  - weak late set 31,35,37,39: top token stayed `ien`; ` Paris` improved to rank 6,218
  - early block 0-7: top token changed to `/`; ` Paris` fell to rank 63,587
  - middle block 8-23: top token stayed `ien`; ` Paris` rank stayed near source at 22,591
  - late block 24-39: top token changed to ` of`; ` Paris` rank was 19,403
  - conclusion: K32 prompt-cache damage is mostly cumulative, with early layers most harmful for this prompt; middle layers tolerate K32 well
- Tested a middle-block K32 prompt-cache schedule on control prompts:
  - schedule: K32 only on layers 8-23, source-top8 elsewhere
  - `The capital of France is`: previously stayed near source-top8, with ` Paris` rank 22,591 versus baseline 22,836
  - `2 + 2 = `: source-top8 `4` rank was 14, but middle-K32 worsened it to rank 316 despite 98.08% retained routed mass in cached layers
  - `def add(a, b):\n    return`: source-top8 ` a` rank was 2,715, while middle-K32 improved it to rank 362 despite only 87.26% retained routed mass
  - conclusion: middle-block K32 is not a generally safe compression schedule; route mass is again insufficient, and prompt-level downstream rank checks are required
- Added `--trace-logit-lens-layers` to `tools/qwen_layer3_logits_probe.py` for selected-layer final-norm `lm_head` probes.
- Added `--trace-logit-lens-stages` to also capture post-mixer checkpoints before the routed MoE.
- Ran source-top8 logit-lens probes on `The capital of France is`:
  - coarse layers 0,7,23,39 stayed under about 1.57 GiB max RSS
  - layer 0: top token `avia`; ` Paris` rank 3,379, score about 6.33
  - layer 7: top token `reland`; ` Paris` rank 116,682, score about 0.71
  - layer 23: top token ` occurrence`; ` Paris` rank 172,423, score about -1.18
  - layer 39: top token `ien`; ` Paris` rank 22,836, score about 2.55
  - early-layer trace 0-7 stayed under about 1.56 GiB max RSS
  - ` Paris` rank/score by early layer: 0: 3,379/6.33; 1: 34,183/2.97; 2: 14,083/3.84; 3: 33,215/3.12; 4: 26,171/3.58; 5: 86,193/0.56; 6: 67,792/0.21; 7: 116,682/0.71
  - conclusion: the expected-token signal is still visible after layer 0 but collapses through early layers, especially around layer 5; later layers partially recover its rank but not enough to beat bad tokens
- Ran source-top8 logit-lens control probes on `2 + 2 = ` scoring `4`:
  - coarse trace stayed under about 1.57 GiB max RSS
  - layer 0: `4` rank 62, score about 7.81
  - layer 7: `4` rank 112,398, score about -0.22
  - layer 23: `4` rank 62,346, score about 1.88
  - layer 39: `4` rank 14, score about 13.82
  - late trace showed `4` still bad at layers 24/28/32/36, then recovering at layer 39
  - layer 39 staged trace: post-mixer `4` rank 90, score about 10.86; post-MoE `4` rank 14, score about 13.82
  - France layer 39 staged trace: post-mixer ` Paris` rank 22,894, score about 2.68; post-MoE rank 22,836, score about 2.55
  - conclusion: early target collapse is not unique to France, but arithmetic has a late layer-39 MoE recovery path that France lacks
- Ran layer-39 MoE contribution traces for arithmetic and France:
  - arithmetic max RSS was about 1.56 GiB; France max RSS was about 1.56 GiB
  - arithmetic shared expert improved `4` from rank 90 / score 10.86 to rank 44 / score 12.00
  - arithmetic expert 238 hurt `4` directly, score about -1.12, dropping cumulative rank to 66
  - arithmetic expert 149 directly boosted digit tokens `2`, `7`, and `3`; it directly scored `4` at about +2.22 and improved cumulative rank to 19
  - arithmetic full layer-39 MoE ended with `4` rank 14 / score 13.82
  - France shared expert hurt ` Paris`, moving rank 22,894 / score 2.68 to rank 32,590 / score 2.15
  - France layer-39 experts had only small direct ` Paris` effects, roughly +0.024, -0.016, -0.040 for the first three routed experts
  - France full layer-39 MoE ended almost unchanged at rank 22,836 / score 2.55
  - conclusion: arithmetic recovery is driven by a concrete late expert path, especially expert 149; France lacks a comparable final-layer target booster
- Ran a staged source-top8 logit lens for layers 4 and 5:
  - max RSS was about 1.56 GiB
  - layer 4 post-mixer: ` Paris` rank 28,195, score about 2.97
  - layer 4 post-MoE: ` Paris` rank 26,171, score about 3.58
  - layer 5 post-mixer: ` Paris` rank 31,947, score about 2.39
  - layer 5 post-MoE: ` Paris` rank 86,193, score about 0.56
  - final token route at layer 4 was dominated by expert 54 at weight about 0.92
  - final token route at layer 5 was spread across experts 115/52/120/125/35/196/202/114 with weights about 0.464/0.141/0.093/0.064/0.064/0.061/0.059/0.054
  - conclusion: for this prompt, the sharp early collapse is caused by layer 5's routed MoE, not its mixer
- Added `--trace-moe-contrib-layer` to `tools/qwen_layer3_logits_probe.py` for cumulative routed-expert logit-lens traces.
- Extended MoE contribution traces with hidden norms and direct contribution unembedding rows.
- Ran the layer-5 MoE contribution trace on `The capital of France is`:
  - max RSS was about 1.58 GiB
  - post-mixer ` Paris` rank/score: 31,947 / 2.39
  - shared expert slightly helped: 31,232 / 2.49
  - adding expert 115 at weight about 0.464 dropped ` Paris` to rank 68,131 and score about 1.08
  - adding experts 52 and 120 dropped it further to ranks 73,919 and 83,982
  - full layer-5 MoE ended at rank 86,193 and score about 0.56
  - counterfactual with all layer-5 routed experts except expert 115 recovered ` Paris` to rank 43,735 and score about 1.93
  - expert 115's direct unembedding score for ` Paris` was only about -0.075, while adding it changed hidden norm from about 9.155 to 9.452
  - expert 115 directly boosted fragments like `rie`, `ervers`, and `rary`, and directly suppressed unrelated tokens like `血丝`, ` Kut`, and ` \"`
  - conclusion: expert 115 is the largest negative contributor to the France association at layer 5, with smaller additional damage from experts 52 and 120; the effect is mostly hidden-state geometry/final-norm interaction, not a simple direct anti-Paris unembedding vector
- Added `--source-drop-last-token-expert L:E` to `tools/qwen_layer3_logits_probe.py` for causal source-top8 ablations.
- Ran a full 40-layer ablation dropping layer 5 expert 115 only for the final token:
  - max RSS was about 1.57 GiB
  - baseline source-top8 final top token was `ien`; ` Paris` rank/score was 22,836 / 2.55
  - ablated final top token became `elter`; ` Paris` worsened to rank 120,862 and score about -0.77
  - conclusion: layer-local logit-lens improvement from removing expert 115 is not a faithful final-output causal improvement; downstream layers depend on the expert-115 perturbation
- Prompt template, text-only position flow, embedding-head substitution, and row-norm head normalization are not sufficient fixes.
- K192 source-planned routing thinned after layer 20; full-context sparse-aware recalibration fixed the held-out route mass.
- Generated packs now use about 95 GB on disk with only about 11 GiB free, so clean old packs before creating more variants.

## 2026-06-30

### Qwen3.6 MoE Compression Work

- Added metadata/accounting tooling for `Qwen/Qwen3.6-35B-A3B` and `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit`.
- Downloaded the Unsloth MLX 4-bit snapshot locally through the Hugging Face cache.
- Measured the Unsloth pack:
  - checkpoint payload: about 20.15 GiB
  - routed expert payload: 16.875 GiB
  - routed expert bytes/token at top-8: about 0.527 GiB
  - K32 routed subset estimate: about 2.1 GiB
- Added layer inspection tooling for router weights and selected packed expert slices.
- Generated `docs/plans/qwen3.6-k32-router-norm-seed-plan.json` as a K32 seed plan from router row norms.
- Added routed expert extraction tooling and generated an ignored local pack:
  - `generated_packs/qwen3.6-k32-router-norm-routed`
  - 40 layer shards
  - 32 routed experts per layer
  - full router tensor per layer
  - about 2.1 GiB on disk
- Verified the generated pack:
  - manifest matches the seed plan
  - layer 0 has the expected 10 tensors
  - compacted layer 0 expert row matches the original source expert row exactly
  - extraction peak RSS was about 406 MB
- Added an embedding-proxy prompt router probe:
  - tokenizer -> quantized embedding row -> RMSNorm -> layer-0 router
  - smoke-run peak RSS was about 443 MB
  - recorded results in `docs/plans/qwen3.6-layer0-embedding-proxy-routing.md`
- Found that the router-norm K32 seed is weak for prompt-conditioned routing:
  - coding prompt top-1 keep rate: 38.46%
  - agent/tool prompt top-1 keep rate: 12.50%
  - general MoE prompt top-1 keep rate: 18.75%
- Added a sparse MLP proxy probe over the generated K32 pack:
  - computes `down_proj(silu(gate_proj(x)) * up_proj(x))`
  - uses normalized embedding rows as proxy inputs
  - smoke-run peak RSS was about 497 MB
  - recorded results in `docs/plans/qwen3.6-k32-sparse-mlp-proxy.md`
  - observed an agent prompt token with no K32 expert in router top-8
- Added a prompt-proxy K32 planner:
  - routes calibration prompt tokens through quantized embeddings, layer RMSNorm, and all 40 layer routers
  - improves proxy top-1 keep rate from 32.84% to 67.41%
  - improves retained top-8 router mass from 26.74% to 53.91%
  - recorded results in `docs/plans/qwen3.6-k32-prompt-proxy-plan.md`
- Generated a second ignored local K32 routed pack:
  - `generated_packs/qwen3.6-k32-prompt-proxy-routed`
  - about 2.1 GiB on disk
  - extraction peak RSS was about 407 MB
- Corrected proxy RMSNorm math to match Qwen3.5 MoE:
  - RMSNorm uses `(1 + weight)`, not `weight`
  - regenerated `docs/plans/qwen3.6-k32-prompt-proxy-plan.json`
  - regenerated `generated_packs/qwen3.6-k32-prompt-proxy-routed`
  - corrected prompt-proxy top-1 keep rate is 74.06%
  - corrected retained top-8 router mass is 61.03%
- Added a true layer-0 route trace:
  - runs quantized embeddings through layer-0 Gated DeltaNet before routing
  - smoke-run peak RSS was about 1.05 GB
  - recorded results in `docs/plans/qwen3.6-layer0-true-route-trace.md`
  - prompt-proxy K32 coverage on true layer-0 routes was 66.67% for coding, 16.67% for agent/tool wording, and 33.33% for general MoE wording
- Added a sparse prefix runner for the first three linear-attention layers:
  - computes real token mixing, real routers, real shared experts, and K32 routed experts when present in the local prompt-proxy pack
  - coding prompt smoke run stayed under the RAM cap at about 1.09 GB max RSS
  - recorded results in `docs/plans/qwen3.6-sparse-prefix-trace.md`
  - observed prompt-proxy K32 retained top-8 routed mass of 45.34% on layer 0, 40.08% on layer 1, and 16.25% on layer 2
- Added a true-prefix route planner:
  - runs layers 0-2 against the full Unsloth q4 source pack, including top-8 routed expert outputs
  - K32 plan generation over 20 calibration tokens used about 1.09 GB max RSS
  - K32 retained 80.07% mean top-8 mass on true-prefix calibration routes
  - K64 retained 95.11% mean top-8 mass on true-prefix calibration routes
  - recorded results in `docs/plans/qwen3.6-true-prefix-route-plan.md`
- Generated an ignored K64 true-prefix routed pack:
  - `generated_packs/qwen3.6-k64-true-prefix-routed`
  - 3 layer shards for layers 0-2
  - about 343 MB tensor payload
  - extraction peak RSS was about 592 MB
- Rechecked sparse prefix with the K64 true-prefix pack:
  - run peak RSS was about 1.09 GB
  - retained mass improved to 83.46% on layer 0, 70.66% on layer 1, and 36.55% on layer 2
  - zero-kept routes fell from 5 / 12 with the older K32 prompt-proxy pack to 0 / 12
- Added sparse-aware prefix replanning:
  - `tools/qwen_sparse_prefix_route_plan.py` scores routes produced by the sparse runner's own hidden states
  - `tools/qwen_sparse_prefix_trace.py` now records per-expert router weights in trace rows
  - generated `docs/plans/qwen3.6-k96-sparse-prefix-plan.json`
  - generated `docs/plans/qwen3.6-k128-sparse-prefix-plan.json`
  - recorded results in `docs/plans/qwen3.6-sparse-aware-prefix-plan.md`
- Generated ignored sparse-aware prefix packs:
  - `generated_packs/qwen3.6-k96-sparse-prefix-routed`, about 513 MB tensor payload
  - `generated_packs/qwen3.6-k128-sparse-prefix-routed`, about 683 MB tensor payload
- Rechecked sparse prefix with the K128 sparse-aware pack:
  - run peak RSS was about 1.07 GB
  - coding prompt retained mass reached 86.87% on layer 0, 89.43% on layer 1, and 80.18% on layer 2
  - unseen technical prompt retained mass reached 98.03% on layer 0, 92.89% on layer 1, and 90.36% on layer 2
- Added Qwen3.5 MoE full-attention support for layer 3:
  - handles q-projection query/gate chunking
  - applies per-head q/k RMSNorm with `(1 + weight)`
  - applies partial RoPE with rotary dim 64
  - applies the sigmoid attention gate before `o_proj`
  - uses causal attention over the sampled suffix
- Generated a 4-layer K128 composite pack:
  - `docs/plans/qwen3.6-k128-sparse-prefix-plus-layer3-plan.json`
  - `generated_packs/qwen3.6-k128-sparse-prefix-plus-layer3-routed`
  - about 910 MB tensor payload
  - coding prompt retained mass through layer 3 was 80.19%
  - unseen technical prompt retained mass through layer 3 was 68.36%
- Generated a 4-layer K160 sparse-aware pack:
  - `docs/plans/qwen3.6-k160-sparse-prefix-plus-layer3-plan.json`
  - `generated_packs/qwen3.6-k160-sparse-prefix-plus-layer3-routed`
  - about 1.14 GB tensor payload
  - timed 4-layer sparse trace used about 1.09 GB max RSS
  - coding prompt retained mass through layer 3 improved to 89.44%
  - unseen technical prompt retained mass through layer 3 improved to 78.16%
- Recorded layer-3 results in `docs/plans/qwen3.6-layer3-full-attention-prefix.md`
- Added a streamed `lm_head` logits probe:
  - `tools/qwen_layer3_logits_probe.py`
  - runs sparse layers 0-3, applies final norm, and streams quantized `language_model.lm_head` in vocab chunks
  - avoids materializing the full `[248320, 2048]` dequantized output matrix
  - coding prompt run used about 1.66 GB max RSS
  - unseen technical prompt run used about 1.66 GB max RSS
  - recorded results in `docs/plans/qwen3.6-layer3-logits-probe.md`
- Extended sparse execution through layers 0-7:
  - generated `docs/plans/qwen3.6-k160-true-prefix-layers0-7-plan.json`
  - generated composite `docs/plans/qwen3.6-k160-sparse-prefix-plus-layers4-7-plan.json`
  - generated `generated_packs/qwen3.6-k160-sparse-prefix-plus-layers4-7-routed`
  - pack tensor payload is about 2.27 GB
  - 8-layer coding trace used about 1.09 GB max RSS
  - 8-layer unseen trace used about 1.07 GB max RSS
- Tested K192 sparse-aware layers 0-7:
  - generated `docs/plans/qwen3.6-k192-sparse-prefix-layers0-7-plan.json`
  - generated `generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-routed`
  - pack tensor payload is about 2.73 GB
  - coding prompt layer-7 retained mass improved to 93.78%
  - unseen technical prompt layer-7 retained mass only reached 65.99%, showing calibration coverage is the limit
- Ran 8-layer streamed logits:
  - coding prompt used about 1.59 GB max RSS and top token was `icont`
  - unseen technical prompt used about 1.68 GB max RSS and top token was `signals`
  - recorded results in `docs/plans/qwen3.6-layers0-7-sparse-logits.md`
- Verified Qwen3.6 router normalization against the installed Transformers implementation:
  - checkpoint `text_config.model_type` is `qwen3_5_moe_text`
  - `Qwen3_5MoeTopKRouter` softmaxes over all experts, selects top-8, then renormalizes selected probabilities
  - current source and sparse probes already use the same top-k renormalization rule
  - the local runner also follows the checkpoint layer schedule: 30 linear-attention layers and 10 full-attention layers
  - no runner patch was needed for this check
- Verified the local MLX affine dequant helper against temporary `mlx==0.31.2`:
  - checked actual checkpoint rows from embedding, `lm_head`, layer-0 linear mixer, and layer-0 routed expert tensors
  - MLX dequant matched the local low-bit unpacking and `code * scale + bias` formula within BF16 rounding noise
  - worst sampled difference was about `1.22e-4`
  - purged the temporary pip cache afterward; disk free space returned to about 6.4 GiB
- Rechecked Qwen3.5/3.6 norm semantics:
  - standard `Qwen3_5MoeRMSNorm` uses `(1.0 + weight)`
  - gated linear-attention RMSNorm uses plain `weight`
  - current local helpers match those rules
- Ran a full 40-layer source-top8 probe with the tokenizer's no-thinking chat template:
  - prompt: user asks `What is the capital of France?`, with `enable_thinking=False`
  - 19 context tokens, wall time about 146.7 s
  - max RSS was about 1.49 GiB, inside the 8 GB cap
  - top token was `.`
  - `Paris` rank was 122,994; ` Paris` rank was 115,551
  - chat-template mismatch is not the main cause of the bad logits
- Re-ran source-top8 sanity prompts under the 8 GB cap:
  - `The capital of France is`: top token `ien`; ` Paris` rank 22,836
  - `The quick brown fox`: top token ` types`; ` jumps` rank 3,827
  - `2 + 2 = `: top token was a space; `4` rank 14 and `5` rank 10
  - peak RSS was about 1.56 GiB
- Removed obsolete generated routed packs and kept only the current full-depth rolling pack:
  - retained `generated_packs/qwen3.6-k192-rolling-routed`
  - `generated_packs/` shrank from about 95 GiB to about 13 GiB
  - free disk space rose to about 89 GiB
  - older pack paths in the docs are now historical and can be regenerated from their recorded plans if needed
- Re-ran the same sanity prompts through the retained K192 compressed rolling pack:
  - max RSS was about 1.56 GiB
  - `The capital of France is`: layer-39 retained mass about 98.10%, top token `-te`, ` Paris` rank 49,235
  - `The quick brown fox`: layer-39 retained mass about 97.62%, top token `_ue`, ` jumps` rank 65,205
  - `2 + 2 = `: layer-39 retained mass about 100.00%, top token `1`, `4` rank 5
  - conclusion: retained route mass is not enough; compressed-path acceptance needs downstream logit/rank fidelity against source-top8
- Added `tools/qwen_sparse_fidelity_check.py`:
  - runs each prompt through source-top8 and the sparse pack
  - compares top token, target rank regression, and target score drop
  - supports `--enforce` for a nonzero exit on failed fidelity
  - self-test and `py_compile` pass
- Saved the current K192 rolling fidelity result:
  - `docs/plans/qwen3.6-k192-rolling-fidelity-check.json`
  - command peak RSS was about 1.64 GiB
  - all three built-in cases failed because the sparse top token changed
  - France rank regression: 26,399
  - fox rank regression: 61,378
  - math target rank improved by 9, but top token changed from space to `1`, so it still fails compression fidelity
- Extended `tools/qwen_sparse_fidelity_check.py` with `--candidate prompt-cache`:
  - compares prompt-local adaptive expert caching against source-top8 using the same top-token/rank/score gate
  - `--prompt-cache-k 32` failed on 2 / 3 built-in cases
  - K32 passed `The quick brown fox`, but failed France and arithmetic
  - `--prompt-cache-k 64` passed all 3 built-in cases exactly
  - K64 command peak RSS was about 1.61 GiB
  - saved `docs/plans/qwen3.6-prompt-cache-k32-fidelity-check.json`
  - saved `docs/plans/qwen3.6-prompt-cache-k64-fidelity-check.json`
  - conclusion: prompt-local K64 is a working adaptive sparse-compute fidelity path for short prompts, but it only preserves the current source-top8 behavior
- Ran a three-token greedy generation probe on `2 + 2 = `:
  - compared source-top8 with prompt-local K64
  - both produced the exact same tokens: space, `s`, `:`
  - final text for both was `2 + 2 =  s:`
  - max RSS was about 1.69 GiB
  - conclusion: K64 prompt-cache preserves source greedy generation on this short prompt, but source greedy quality is still poor
- Ran source-top8 prompt-format variants:
  - saved summary in `docs/plans/qwen3.6-source-prompt-variants.json`
  - max RSS was about 1.57 GiB
  - `2 + 2 = ` kept the best arithmetic target rank: `4` rank 14, but greedy top token was another space
  - `2 + 2 =` worsened `4` to rank 33
  - `2+2=` worsened `4` to rank 1,192
  - `Question: What is 2 + 2?\nAnswer:` worsened `4` to rank 1,882
  - `Q: What is the capital of France?\nA:` improved ` Paris` from rank 22,836 to 12,506, but top token was still ` (`
  - conclusion: simple spacing and Q/A prompt variants do not explain the source-top8 quality failure
- Ran a second source-top8 France template sweep:
  - saved `docs/plans/qwen3.6-template-sweep-v2.json`
  - max RSS was about 2.00 GiB
  - auto no-thinking chat: top token `.`, ` Paris` rank 115,551
  - manual assistant chat without thinking tags: top token `聊`, `Paris` rank 37,089 and `The` rank 169
  - answer-only instruction: top token `ser`, ` Paris` rank 89,781
  - raw question plus completion: top token ` Jesus`, ` Paris` rank 4,971
  - conclusion: prompt formatting can improve the target rank but still does not make the source-top8 path answer correctly
- Ran row-normalized `lm_head` scoring on the best France template:
  - saved `docs/plans/qwen3.6-best-template-normalized-head.json`
  - max RSS was about 1.68 GiB
  - raw head top token was ` Jesus`, with ` Paris` rank 4,971
  - row-normalized head top token was still ` Jesus`, with ` Paris` rank 4,077
  - conclusion: the bad top token is not mainly caused by high-norm output rows; the final hidden direction is aligned with the wrong token
- Ran a block-boundary lens on the same best France template:
  - saved `docs/plans/qwen3.6-best-template-block-logit-lens.json`
  - max RSS was about 1.68 GiB
  - ` Paris` was most visible at sampled layers 11 and 19, with ranks 30,373 and 31,859
  - ` Jesus` stayed weak through layer 31, then jumped to rank 394 at layer 35
  - final layer made ` Jesus` rank 1 while ` Paris` was rank 4,971
  - conclusion: the wrong-token feature emerges late, not throughout the stack
- Audited the local Unsloth snapshot metadata for missing runtime output behavior:
  - architecture is `Qwen3_5MoeForConditionalGeneration`, model type `qwen3_5_moe`
  - text model has 40 layers: 30 linear-attention and 10 full-attention
  - text shape is hidden size 2048, vocab size 248,320, 256 experts, 8 experts/token
  - safetensor index has 1,597 language-model tensors and 333 vision-tower tensors
  - only candidate text output tensors are `language_model.lm_head.weight/scales/biases`
  - no `mtp`, `output`, or `score` tensors were found
  - no `generation_config.json` is present
  - conclusion: the source runner is not obviously missing an alternate output head or local generation-time logits postprocessor
- Tested prompt-local cache size on the 19-token no-thinking chat template:
  - saved `docs/plans/qwen3.6-chat-prompt-cache-k64-fidelity.json`
  - saved `docs/plans/qwen3.6-chat-prompt-cache-k128-fidelity.json`
  - K64 failed: source top token `.`, K64 top token `led`, last-layer retained mass about 90.61%
  - K64 moved `.` from rank 2 to rank 725
  - K128 passed exactly: top token `.`, all tracked rank/score deltas 0
  - K128 last-layer retained mass was effectively 100%
  - K128 max RSS was about 1.56 GiB
  - conclusion: adaptive K must scale with prompt route diversity; K64 is enough for the short sanity prompts but not for this chat prompt
- Added `tools/qwen_prompt_route_requirements.py`:
  - reports prompt-local unique routed experts per layer and cache payload estimates
  - saved `docs/plans/qwen3.6-chat-route-requirements.json`
  - no-thinking chat prompt has 19 context tokens
  - max unique routed experts in one layer: 101 at layer 4
  - mean unique routed experts per layer: about 82.4
  - exact per-layer prompt cache: 3,297 routed experts total, about 5.43 GiB
  - fixed K64 pack estimate: about 4.22 GiB, but too small for this prompt
  - fixed K128 pack estimate: about 8.44 GiB, too large for the 8 GiB budget
  - fixed K101 pack estimate: about 6.66 GiB
  - conclusion: per-layer exact adaptive caching is better than fixed K; it fits this chat prompt under the 8 GiB target while preserving source-top8
- Extended `tools/qwen_sparse_fidelity_check.py` with `--candidate prompt-exact`:
  - reuses the source prompt-cache path but keeps every prompt-local routed expert per layer
  - fixed exact-cache reporting in `tools/qwen_layer3_logits_probe.py` so negative/exact K reports all prompt-local routed experts, not all-but-one
  - saved `docs/plans/qwen3.6-chat-prompt-exact-fidelity.json`
  - no-thinking chat prompt passed: source top token `.`, prompt-exact top token `.`
  - target `.` rank stayed 2 -> 2
  - rank regression was 0 and score drop was 0.0
  - total kept routed experts: 3,297
  - max kept experts/layer: 101
  - mean kept experts/layer: 82.425
  - verifier max RSS was about 2.06 GiB
  - conclusion: source-streamed exact prompt-cache is the current accepted sparse-compute verifier under the 8 GB RAM cap
- Added prompt-local materialization tools:
  - `tools/qwen_prompt_exact_plan.py`
  - `tools/qwen_prompt_plan_repair.py`
- Built and tested an exact no-thinking chat prompt routed pack:
  - `docs/plans/qwen3.6-chat-exact-route-plan.json`
  - `generated_packs/qwen3.6-chat-exact-routed`
  - exact route plan kept 3,297 routed experts with max 101 experts/layer
  - estimated routed payload was about 5.43 GiB
  - extracted tensor payload was 5,875,892,224 bytes
  - extraction peak RSS was about 1.03 GiB
  - fidelity failed: source top token `.`, exact-pack top token `|`
  - saved `docs/plans/qwen3.6-chat-exact-pack-fidelity.json`
- Ran three measured materialized-pack repair passes:
  - repair1 added 53 experts, for 3,350 total
  - repair2 added 22 experts, for 3,372 total
  - repair3 added 3 experts, for 3,375 total
  - repaired3 extracted tensor payload was 6,013,911,040 bytes
  - repaired3 extraction stayed around 1.10 GB max RSS
  - saved `docs/plans/qwen3.6-chat-repaired-route-plan.json`
  - saved `docs/plans/qwen3.6-chat-repaired2-route-plan.json`
  - saved `docs/plans/qwen3.6-chat-repaired3-route-plan.json`
- Tested repaired3 pack fidelity:
  - saved `docs/plans/qwen3.6-chat-repaired3-pack-fidelity.json`
  - top token was still `|`
  - source `.` fell to rank 136 in the repaired3 pack
  - last-layer retained routed mass was effectively 100%
  - fidelity probe max RSS was about 1.93 GiB
- Diagnosed the repaired3 materialized-pack failure:
  - saved `docs/plans/qwen3.6-chat-repaired3-layer-drift.json`
  - saved `docs/plans/qwen3.6-chat-repaired3-pack-vs-source-same-input.json`
  - same-input source-vs-pack max relative L2 was only about `5.7e-8`
  - packed expert checks found no extraction/row-ordering issue
  - layer-31 last-token relative L2 drift was about 0.469
  - layer-35 last-token relative L2 drift was about 0.794
  - layer-39 last-token relative L2 drift was about 1.373
  - layer-39 source/sparse route overlap dropped to 2 / 8 experts
  - conclusion: materialized prompt packs are tensor-faithful but not trajectory-stable yet; source-streamed prompt-cache remains the accepted sparse-compute path
- Ran a layer-39 circuit trace on the same no-thinking chat prompt used by the exact prompt-cache gate:
  - saved `docs/plans/qwen3.6-chat-layer39-circuit.json`
  - max RSS was about 2.00 GiB
  - final top token was `.`
  - `.` rank was 2 and ` Paris` rank was 115,551
  - layer-39 last-token route was experts 209/19/142/98/221/238/83/231
  - route weights were about 0.188/0.136/0.122/0.116/0.115/0.114/0.108/0.102
  - post-mixer top token was `uce`, with `.` rank 7 and score about 11.72
  - after the shared expert, top token became `.`, with `.` rank 2 and score about 17.67
  - after all routed experts, `.` stayed top with score about 17.53 while ` Paris` stayed rank 115,550
  - refreshed the trace so the shared stage includes direct unembedding rows
  - direct shared contribution top token was `.`
  - direct shared contribution scored `.` at rank 1 / score 2.25
  - direct shared contribution scored ` Paris` at rank 75,817 / score -0.49
  - direct shared contribution scored `The` at rank 937 / score 0.65
  - conclusion: for this prompt, the final shared expert is the local punctuation mover; the routed experts mostly preserve that state and do not expose a final-layer Paris-answer feature
- Added `--source-drop-shared-layer` to `tools/qwen_layer3_logits_probe.py` for final-token shared-expert ablations.
- Ran a layer-39 shared-expert ablation on the same no-thinking chat prompt:
  - saved `docs/plans/qwen3.6-chat-layer39-shared-ablation.json`
  - max RSS was about 2.00 GiB
  - ablation subtracts only the layer-39 shared-expert contribution for the final token
  - dropped shared contribution norm was about 19.26
  - baseline top token was `.`
  - after dropping layer-39 shared, top token became `uff`
  - `.` moved from rank 2 / score 17.53 to rank 15 / score 11.55
  - ` Paris` improved from rank 115,551 / score -1.24 to rank 85,850 / score 0.93
  - conclusion: the layer-39 shared expert is causal for the punctuation top token, but removing it does not recover the Paris answer
- Ran a block-boundary logit lens on the same no-thinking chat prompt:
  - saved `docs/plans/qwen3.6-chat-block-logit-lens.json`
  - traced layers 3, 7, 11, 15, 19, 23, 27, 31, 35, and 39
  - max RSS was about 2.07 GiB
  - ` Paris` never became a strong block-boundary candidate
  - best sampled ` Paris` rank was layer 3 at 45,886
  - final layer moved `.` from a weak/intermittent candidate to rank 2 while ` Paris` stayed rank 115,551
  - conclusion: at this lens resolution the model does not form a clean ` Paris` answer and overwrite it late; the sampled residual stream never makes ` Paris` linearly readable
- Added executable source-fallback cache scheduling:
  - `tools/qwen_sparse_prefix_trace.py` now supports named exact source-slot eviction from the shared q4 cache
  - `tools/qwen_sparse_cached_generate.py` now accepts `--source-cache-schedule` plus optional `--source-cache-schedule-name`
  - schedule rows load `load_before_slots` before the matching route-timeline row and evict `evict_after_slots` after it
  - smoke artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-1tok-smoke.json`
  - raw-France scheduled smoke generated the same first token and score as the earlier route-timeline run: token 11751, ` Paris`, score 17.766307830810547
  - the scheduled smoke executed 184 source load requests and 102 scheduled eviction requests; 55 entries were evicted and the rest had already been displaced by the tight LRU
  - max RSS was 1,693,843,456 bytes, under the 8 GiB guard
  - this is exact cache scheduling, not pruning or compression acceptance
- Extended scheduled source-cache testing to the full raw-France 8-token trace:
  - added `--source-cache-schedule-pin` so scheduled source slots can stay pinned until their scheduled last-use eviction
  - full scheduled artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-8tok-rssguard.json`
  - pinned full scheduled artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-pinned-raw-france-8tok-rssguard.json`
  - comparison artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-compare.json`
  - both scheduled modes exactly matched the prior raw-France 8-token text, token scores, and route timeline: `The capital of France is Paris, a city renowned for its iconic`
  - unpinned schedule loaded 326 source slots but only evicted 170 at scheduled rows because packed-cache traffic displaced the rest first
  - pinned schedule loaded 326 source slots and evicted all 326 at their scheduled rows
  - pinned schedule stayed under the 8 GiB guard at 1,737,768,960 bytes RSS
  - pinned scheduling improved cache behavior over unpinned scheduling, but the shared 256 MiB cache still churned packed experts; this is a correctness mechanism, not a speed win
- Tested split source/packed cache layouts for the same exact raw-France schedule:
  - split-cache artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-split-cache-raw-france-compare.json`
  - split source256 + packed-layer256 artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-pinned-split256-raw-france-8tok-rssguard.json`
  - split source256 + packed-layer1024 artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-pinned-split1024-raw-france-8tok-rssguard.json`
  - both split layouts exactly matched the prior raw-France 8-token text, token scores, and route timeline
  - source cache is now cleanly bounded by the schedule: 326 source loads, 326 scheduled evictions, zero source entries left resident
  - packed-layer256 was too small: packed layer cache had 101 hits, 3,171 misses, and 3,051 evictions
  - packed-layer1024 improved the remaining packed-expert churn: 1,495 hits, 1,777 misses, and 1,177 evictions
  - total loaded cache entries fell from 3,598 in the pinned shared-cache schedule to 2,103 in the source256 + packed-layer1024 split layout
  - source256 + packed-layer1024 stayed under the 8 GiB guard at 2,692,349,952 bytes RSS
  - next cache-layout target is a better packed-expert residency policy, not more K packs
- Added exact packed-expert scheduling:
  - `tools/qwen_route_timeline_cache_floor.py` now emits `packed_schedule` plus per-row `packed_load_before_slots` and `packed_evict_after_slots`
  - `tools/qwen_sparse_prefix_trace.py` now has named packed q4 load/evict helpers and packed caching no longer depends on the source q4 cache being enabled
  - `tools/qwen_sparse_cached_generate.py` now accepts `--packed-cache-schedule`, `--packed-cache-schedule-name`, and `--packed-cache-schedule-pin`
  - regenerated `docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json`; raw-France has 1,585 packed K192 slots and a packed no-reload live floor of about 784.7 MiB
  - packed-schedule artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-global1024-raw-france-8tok-rssguard.json`
  - packed-schedule comparison: `docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-raw-france-compare.json`
  - with source256 + packed-global1024, the raw-France run exactly matched the previous text, token scores, and route timeline
  - packed cache loaded 1,585 unique packed experts once, served 3,272 packed hits, and evicted all 1,585 at scheduled rows
  - RSS stayed under the 8 GiB guard at 2,504,671,232 bytes
  - this is the first exact cache-layout run where both source fallbacks and packed K192 experts are schedule-bounded for the full raw-France trace
- Extended source+packed scheduling to the structured no-thinking tool-JSON trace:
  - scheduled artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-global2560-tool-json-12tok-rssguard.json`
  - comparison artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-tool-json-compare.json`
  - baseline and scheduled runs exactly matched the 12 generated token IDs, token scores, and route timeline
  - source schedule loaded 642 source fallback slots once and evicted all 642 at scheduled rows
  - packed schedule loaded 3,411 packed K192 slots once, served 13,555 packed hits, and evicted all 3,411 at scheduled rows
  - RSS stayed under the 8 GiB guard at 4,113,088,512 bytes
  - wall time on this trace improved from about 168.17 s for the shared 512 MiB q4-cache baseline to about 140.73 s for source512 + packed-global2560 scheduling
  - this proves the exact scheduled-cache runtime scales to the harder structured prompt locally; it still does not open the compression gate without official teacher parity
- Added a schedule-cache budget recommender:
  - tool: `tools/qwen_schedule_cache_budget.py`
  - artifact: `docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json`
  - it reads `docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json`, rounds no-reload live floors to 256 MiB blocks, and emits per-trace runnable CLI cache/schedule args
  - raw-France recommendation is source256 + packed1024, matching the proven raw-France scheduled run
  - tool-JSON recommendation is source512 + packed2560, matching the proven structured scheduled run
  - global budget across the measured traces is source512 + packed2560, total 3,072 MiB, with schedule name still required per trace
  - this is exact scheduled-cache budget planning, not compression
- Added generator auto-selection for exact scheduled-cache policies:
  - `tools/qwen_schedule_cache_budget.py` now records source prompt text and exposes `select_policy(summary, prompt)`
  - `tools/qwen_sparse_cached_generate.py` now accepts `--auto-schedule-cache-policy` and `--schedule-cache-budget-summary`
  - for known prompts it configures `--load-missing-experts`, direct/native q4 experts, packed q4 cache, source/packed cache budgets, schedule names, and schedule pinning
  - smoke artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-1tok-smoke.json`
  - the raw-France auto-schedule smoke selected `raw_france_8tok`, used source256 + packed1024, and reproduced first token ` Paris` with score 17.766307830810547 under the 8 GiB guard
  - fail-closed smoke: `docs/plans/qwen3.6-auto-schedule-cache-policy-unknown-failclosed-smoke.txt`
  - unknown prompts now abort instead of applying a mismatched route schedule
- Ran the full structured tool-JSON prompt through the auto scheduled-cache policy:
  - artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-12tok-rssguard.json`
  - comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-compare.json`
  - auto policy selected `tool_json_no_thinking_12tok`, source512, and packed2560
  - generated tokens, token scores, and route timeline exactly matched the original baseline and the explicit scheduled run
  - source schedule loaded/evicted 642 slots; packed schedule loaded/evicted 3,411 slots and served 13,555 packed hits
  - RSS stayed under the 8 GiB guard at 4,071,424,000 bytes
  - wall time was about 138.30 s, comparable to the explicit scheduled run and faster than the unscheduled baseline on this trace
- Ran the full raw-France prompt through the auto scheduled-cache policy:
  - artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-rssguard.json`
  - comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-compare.json`
  - auto policy selected `raw_france_8tok`, source256, and packed1024
  - generated tokens, token scores, and route timeline exactly matched the original baseline and the explicit scheduled run
  - source schedule loaded/evicted 326 slots; packed schedule loaded/evicted 1,585 slots and served 3,272 packed hits
  - RSS stayed under the 8 GiB guard at 2,394,226,688 bytes
  - wall time was about 45.28 s, comparable to the explicit scheduled run
- Added timing instrumentation for scheduled cache load/evict phases:
  - `tools/qwen_sparse_cached_generate.py` now records `source_cache_schedule.before/after` and `packed_cache_schedule.before/after` timing when `--profile-timing` is enabled
  - timed artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-timed.json`
  - timing summary: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-timing-summary.json`
  - timed run still exactly matched the raw-France baseline tokens, scores, and route timeline
  - wall time was about 45.57 s
  - `packed_cache_schedule.before` took about 10.89 s
  - `source_cache_schedule.before` took about 3.85 s
  - `mixer.linear_attention` took about 13.95 s
  - `sparse_moe` took about 10.05 s
  - `decode.logits` took about 2.75 s
  - next runtime target is reducing q4 schedule load overhead and linear-mixer time, not more static K pruning
- Batched packed schedule loads by safetensors shard:
  - `tools/qwen_sparse_prefix_trace.py` now exposes `load_q4_packed_slots(...)`, grouping requested packed q4 slots by shard so one `safe_open` handle can serve multiple schedule-row loads
  - `tools/qwen_sparse_cached_generate.py` now uses that batched loader for `--packed-cache-schedule`
  - timed artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-timed-batched-packed-load.json`
  - comparison artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-batched-packed-load-timing-compare.json`
  - the batched run preserved the same raw-France text, token IDs, token scores, and route timeline as the accepted local baseline
  - wall time improved from about 45.57 s to about 42.52 s
  - `packed_cache_schedule.before` improved from about 10.89 s to about 7.84 s while keeping the same 1,585 packed load requests and 3,272 packed hits
  - RSS stayed under the 8 GiB guard at 2,413,527,040 bytes
  - this is exact runtime load-path work only; compression remains blocked by the missing trusted teacher
- Batched scheduled source-fallback loads with the same handle-reuse path:
  - `tools/qwen_sparse_prefix_trace.py` now exposes `load_q4_source_slots(...)`, reusing open safetensors handles across all scheduled source slots in a row
  - `tools/qwen_sparse_cached_generate.py` now uses that batched loader for `--source-cache-schedule`
  - timed artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-timed-batched-source-packed-load.json`
  - comparison artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-batched-source-packed-load-timing-compare.json`
  - the run preserved the same raw-France text, token IDs, token scores, and route timeline as the accepted local baseline
  - wall time improved from about 45.57 s originally and 42.52 s with packed-only batching to about 40.76 s
  - `source_cache_schedule.before` improved from about 3.85 s originally and 3.71 s with packed-only batching to about 1.09 s
  - `packed_cache_schedule.before` was still below the original unbatched baseline at about 9.81 s, though slower than the prior packed-only timed run
  - RSS stayed under the 8 GiB guard at 2,398,142,464 bytes
  - this is exact runtime load-path work only; compression remains blocked by the missing trusted teacher
- Tested persistent packed safetensors handles and rejected it as a default:
  - artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-timed-persistent-packed-handles.json`
  - comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-persistent-packed-handles-compare.json`
  - exact text, token IDs, token scores, and route timeline still matched
  - packed load time improved from about 9.81 s to about 8.53 s versus the current source+packed batched default
  - wall time regressed from about 40.76 s to about 41.66 s, and RSS increased by about 2.47 GiB to 4,868,030,464 bytes
  - decision: do not keep persistent packed file handles as the default; the runtime code remains on the lower-RSS source+packed batched loader
- Added native low-bit qlinear for q4/q8 batch-1 projections:
  - `tools/qwen_sparse_prefix_trace.py` now has native q8 matvec next to the existing q4 matvec
  - `tools/qwen_sparse_cached_generate.py --native-lowbit-linear` enables native qlinear for batch-1 q4/q8 projections; known-prompt `--auto-schedule-cache-policy` now enables it automatically
  - raw-France artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-native-lowbit-linear.json`
  - raw-France comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-native-lowbit-linear-compare.json`
  - raw-France preserved text, token IDs, and top-8 route expert IDs; max selected-token score delta was about 1.91e-6 and max route-weight delta about 1.03e-6
  - raw-France wall time improved from about 40.76 s to about 24.28 s, with RSS 2,334,162,944 bytes under the 8 GiB guard
  - tool-JSON artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-12tok-native-lowbit-linear.json`
  - tool-JSON comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-native-lowbit-linear-compare.json`
  - tool-JSON preserved text, token IDs, and top-8 route expert IDs; max selected-token score delta was about 1.91e-5 and max route-weight delta about 8.76e-6
  - tool-JSON wall time improved from about 138.30 s to about 84.56 s, with RSS 3,700,981,760 bytes under the 8 GiB guard
  - auto-selection smoke: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-1tok-native-lowbit-linear-auto-smoke.json`
  - this is exact local runtime optimization with float-noise-level deltas; compression remains blocked by the missing trusted teacher
- Added a bounded low-bit qlinear payload cache:
  - `tools/qwen_sparse_prefix_trace.py` now has a separate low-bit linear cache for packed q4/q8 qlinear tensors; it does not cache dequantized matrices
  - `tools/qwen_sparse_cached_generate.py --lowbit-linear-cache-mb` controls the budget, and known-prompt `--auto-schedule-cache-policy` now sets it to 1536 MiB
  - raw-France artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-lowbit-linear-cache1536.json`
  - raw-France comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-lowbit-linear-cache1536-compare.json`
  - raw-France wall time improved from about 24.28 s without the linear cache to about 14.40 s with the cache, with RSS 3,926,835,200 bytes
  - tool-JSON artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-12tok-lowbit-linear-cache1536.json`
  - tool-JSON comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-lowbit-linear-cache1536-compare.json`
  - tool-JSON wall time improved from about 84.56 s without the linear cache to about 48.00 s with the cache, with RSS 5,423,906,816 bytes
  - summary: `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
  - both prompts preserved text, token IDs, token scores versus the native-lowbit baseline, and top-8 route expert IDs
  - the cache held 310 qlinear payloads / 1,497,088,000 bytes with zero evictions
- Tested native low-bit `lm_head` projection and rejected it as a default:
  - `tools/qwen_layer3_logits_probe.py` now supports native q4/q8 head chunks behind the opt-in generator flag `--native-lowbit-head`
  - artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-8tok-native-lowbit-head.json`
  - comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-native-lowbit-head-compare.json`
  - generated text, token IDs, and top-8 route expert IDs still matched
  - `decode.logits` improved from about 2.81 s to about 1.54 s, but wall time regressed from about 14.40 s to about 19.02 s because other I/O sections moved the wrong way in the full run
  - decision: leave `--native-lowbit-head` as an experiment flag only; do not enable it in known-prompt auto scheduling
- Added raw-fox to the exact route-timeline schedule path:
  - route timeline artifact: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-fox-8tok-rssguard.json`
  - new cross-prompt route-floor summary: `docs/plans/qwen3.6-route-timeline-cache-floor-cross-prompt-v2-summary.json`
  - regenerated default budget recommendations: `docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json`
  - raw-fox route floor is source101.25 MiB + packed939.94 MiB before 256 MiB rounding, so the runnable per-prompt schedule is source256 + packed1024
  - auto-scheduled artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-fox-8tok-lowbit-linear-cache1536.json`
  - comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-fox-lowbit-linear-cache1536-compare.json`
  - auto scheduling selected `raw_fox_8tok`, preserved `The quick brown fox jumps over the lazy dog.\nThe`, matched generated token IDs, matched all top-8 route expert IDs, and stayed under the 8 GiB guard at 3,898,867,712 bytes RSS
  - wall time improved from 23.64 s in the unscheduled exact trace to 16.71 s with scheduled source/packed residency plus the 1536 MiB low-bit qlinear cache
  - this broadens exact local MLX runtime coverage only; arithmetic remains a source-quality control and compression remains blocked by the missing trusted teacher
- Added an arithmetic route-timeline control without adding it to default auto scheduling:
  - route timeline artifact: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-arithmetic-8tok-rssguard.json`
  - comparison: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-arithmetic-compare.json`
  - cache-floor summary: `docs/plans/qwen3.6-route-timeline-cache-floor-raw-arithmetic-control-summary.json`
  - the exact native-lowbit path preserved the known local wrong trajectory `2 + 2 = 5 is a famous example of a mathematical`
  - wall time improved from 51.72 s in the older native-q4 exact run to 23.82 s, with 4,129,226,752 bytes RSS under the 8 GiB guard
  - control floors are source119.8125 MiB and packed757.6875 MiB; useful for route/cache study, not for quality or compression claims
- Added a four-prompt decode working-set report:
  - decode-route artifact: `docs/plans/qwen3.6-four-prompt-decode-route-working-set-summary.json`
  - full-timeline floor artifact: `docs/plans/qwen3.6-route-timeline-cache-floor-four-prompt-with-control-summary.json`
  - across raw France, tool-JSON, raw fox, and arithmetic-control decode, 36 generated tokens made 11,520 routed calls over 3,788 unique layer/expert slots
  - only 62 slots appeared in all four traces; K192 already contains 58 of them, while the full union still has 708 K192-missing slots / about 1,194.75 MiB
  - the full-timeline max live floors do not grow beyond tool-JSON: source384.75 MiB, packed2333.8125 MiB
  - interpretation: shared reusable expert core is tiny; prompt-local exact scheduling remains the right runtime shape, and this is not pruning acceptance
- Added a per-layer compression-readiness route report:
  - artifact: `docs/plans/qwen3.6-four-prompt-per-layer-route-compression-readiness.json`
  - across full prompt+decode timelines, the four-prompt union is 5,751 layer/expert slots and only 495 slots / about 8.6% are shared by all four traces
  - K192 misses 1,038 union slots / about 1,751.625 MiB q4 payload
  - the largest layer unions are early layers 0-4; layers 0 and 1 each miss 47 union slots / about 79.3125 MiB
  - the best shared-fraction layers are only modest reuse signals: layer 8 shares 16/111 slots, layer 18 shares 17/123, and layer 17 shares 16/127
  - conclusion stays unchanged: shared slots are exact-cache hints, while pruning or low-rank fallback must wait for fidelity gates
- Added q4 matrix stats for hot shared versus hot missing experts:
  - artifact: `docs/plans/qwen3.6-hot-missing-expert-q4-matrix-stats.json`
  - sampled 5 shared-hot resident experts and 8 hot K192-missing experts from the four-prompt route report
  - each routed expert payload is 1,769,472 bytes q4 versus 12,582,912 bytes dequantized fp32, about 7.11x smaller
  - sampled q4 code entropy is similar for shared and missing experts, about 3.70-3.72 bits, with only about 1.9% zero-code nibbles
  - no sampled 16x64 dequantized block had max abs below 1e-3, so there is no free exact block-zero sparsity
  - some low-energy blocks exist at loose thresholds, but those are approximate block-sparse candidates only after fidelity gates
- Added low-rank energy stats for the same sampled routed experts:
  - artifact: `docs/plans/qwen3.6-hot-missing-expert-lowrank-energy.json`
  - rank-128 has a 31.25% parameter ratio for each expert projection, but only captures about 46-54% mean Frobenius energy across sampled projections
  - rank-128 mean relative Frobenius error stays high, about 0.68-0.73
  - rank-256 improves to about 73-78% mean energy, still not an exact replacement
  - conclusion: low-rank fallback may be useful for cold/off-cache experts later, but rank-96/128 is too lossy to use blindly on hot/shared or high-mass missing experts
- Added a cross-prompt top-expert route-presence map:
  - artifact: `docs/plans/qwen3.6-cross-prompt-top-expert-route-presence.json`
  - tracks the top 5 shared-hot resident slots and top 8 K192-missing hot slots across raw France, tool-JSON, raw fox, and arithmetic-control full timelines
  - all 5 shared-hot resident slots appear in all four prompts, with 271 full-timeline uses and summed route weight about 56.30
  - only 1 of the 8 missing-hot slots appears in all four prompts: layer 35 expert 152
  - layer 21 expert 171 is a strong prompt-specific missing slot for tool-JSON only, with 18 full-timeline uses and summed route weight about 5.91
  - interpretation: broad shared-hot slots are cache anchors; hot missing slots still require exact on-demand fallback because most are prompt-specific
- Added route-context cards for those top experts:
  - artifact: `docs/plans/qwen3.6-cross-prompt-top-expert-route-cards.json`
  - 4 of 5 shared-hot resident slots get a broad word-route-anchor label from token-class context
  - layer 38 expert 209 and layer 21 expert 95 are the strongest broad anchors by summed route weight
  - 3 missing-hot slots are tool-JSON-specific by the same heuristic, including layer 21 expert 171 and layer 7 expert 125
  - labels are intentionally heuristic route-context summaries, not causal semantics or pruning evidence
- Added raw-code to the exact route-timeline schedule path:
  - route timeline artifact: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-code-add-8tok-rssguard.json`
  - route-floor summary: `docs/plans/qwen3.6-route-timeline-cache-floor-raw-code-add-summary.json`
  - updated cross-prompt route-floor summary: `docs/plans/qwen3.6-route-timeline-cache-floor-cross-prompt-v3-summary.json`
  - regenerated default budget recommendations: `docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json`
  - raw-code route floor is source280.125 MiB + packed1319.625 MiB before 256 MiB rounding, with 396 source entries and 1,775 packed entries, so the runnable per-prompt schedule is source512 + packed1536
  - auto-scheduled artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-code-add-8tok-lowbit-linear-cache1536.json`
  - comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-code-add-lowbit-linear-cache1536-compare.json`
  - auto scheduling selected `raw_code_add_8tok`, preserved `def add(a, b):\n    return a + b\n\ndef subtract(a,`, matched generated token IDs, matched all top-8 route expert IDs, and stayed under the 8 GiB guard at 4,491,247,616 bytes RSS
  - wall time improved from 28.94 s in the unscheduled exact trace to 19.28 s with scheduled source/packed residency plus the 1536 MiB low-bit qlinear cache
  - arithmetic remains excluded from the default table because it tracks a source-quality failure, while the four-known-prompt table now covers raw-France, tool-JSON, raw-fox, and raw-code
- Refreshed the low-bit qlinear cache summary:
  - artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
  - it now covers all four known exact auto-schedule prompts: raw-France, tool-JSON, raw-fox, and raw-code-add
  - all four preserve token IDs, selected-token scores, and top-8 route expert IDs under the 8 GiB guard
  - max observed RSS in this summary is still tool-JSON at 5,423,906,816 bytes
- Added active known-prompt route-overlap summary:
  - artifact: `docs/plans/qwen3.6-known-prompt-route-overlap-summary.json`
  - across raw-France, tool-JSON, raw-fox, and raw-code-add, the exact selected union is 5,854 layer/expert slots / about 9,878.625 MiB q4 if retained forever
  - only 365 slots / about 615.9375 MiB appear in all four prompts; the source-fallback union is 1,085 slots / about 1,830.9375 MiB
  - this supports shared-slot cache anchoring and prompt-local exact schedules, not static global pruning
- Added active known-prompt route-context cards:
  - artifact: `docs/plans/qwen3.6-known-prompt-route-context-cards.json`
  - covers the top 8 shared-all slots plus the top 4 prompt-exclusive slots for each active known prompt
  - event counts exactly match the route uses from the overlap artifact
  - strongest shared cards are broad word-route anchors, led by layer 38 expert 209 and layer 21 expert 95
  - prompt-exclusive cards separate into code, fox-continuation, France-continuation, and tool-JSON instruction/punctuation/newline contexts
  - these are heuristic route-context summaries, not causal semantics or compression evidence
- Added active known-prompt per-layer route-readiness report:
  - artifact: `docs/plans/qwen3.6-known-prompt-per-layer-route-readiness.json`
  - uses the current auto-schedule set: raw-France, tool-JSON, raw-fox, and raw-code-add; arithmetic control is excluded
  - exact selected union is 5,854 slots / about 9,878.625 MiB q4, with 1,085 source-fallback slots / about 1,830.9375 MiB
  - layers 1, 0, 2, 3, and 4 are the largest selected working sets and highest source-fallback-pressure layers
  - mean per-layer shared-all fraction is about 0.0646; 25 of 40 layers are marked prompt-local-exact-required by the simple heuristic
  - no layer qualifies as a broad static cache-anchor layer, so this again supports prompt-local exact scheduling over global pruning
- Added active known-prompt shared-core cache plan:
  - artifact: `docs/plans/qwen3.6-known-prompt-shared-core-cache-plan.json`
  - the full shared core is 365 exact q4 slots / 615.9375 MiB, with 351 packed slots and 14 source-fallback slots
  - a 256 MiB protected tier keeps 151 slots and covers about 79.9% of shared-slot route weight
  - the full shared core still covers only about 18.9% of total union route weight, so it is a resident-cache hint, not a pruning base
- Added shared-core residual schedule budget plan:
  - artifact: `docs/plans/qwen3.6-shared-core-residual-schedule-budget-plan.json`
  - subtracts protected shared-core slots from each active prompt-local source/packed schedule and recomputes residual live floors
  - no-core schedule remains source512 + packed2560 = 3,072 MiB configured
  - the best rounded-budget candidate is a 64 MiB protected core: 37 resident shared slots and 2,880 MiB max configured cache, 192 MiB below no-core
  - raw live memory rises slightly from 2,718.5625 MiB to 2,720.25 MiB, so this is not the default
- Added an opt-in protected shared-core hook to the cached generator:
  - `tools/qwen_sparse_cached_generate.py --shared-core-plan --shared-core-budget-mb` preloads top shared anchors from the shared-core plan into the existing source/packed q4 caches with `pin=True`
  - source and packed schedule loaders now filter protected slots out of scheduled load/evict rows, so ordinary schedule eviction does not remove shared-core anchors
  - the hook reports `shared_core`, `load_protected_skips`, and `evict_protected_skips` in generated artifacts
  - `python3 tools/qwen_sparse_cached_generate.py --self-test` covers shared-core selection and protected schedule filtering
  - guarded runtime smoke `docs/plans/qwen3.6-shared-core64-auto-schedule-raw-france-8tok.json` preserved the exact raw-France 8-token output, selected/inserted 37 packed shared-core anchors, skipped 37 scheduled packed loads and 37 packed evictions, and stayed under 8 GiB at 3,803,856,896 bytes RSS
  - the same smoke was slower than the no-core baseline for a one-off prompt, 21.83 s versus 14.40 s, so shared-core remains opt-in and schedule-only remains the default until repeated-prompt amortization proves useful
- Added a multi-prompt cached generator suite:
  - tool: `tools/qwen_sparse_cached_generate_suite.py`
  - the suite keeps source, packed, lowbit-linear, and shared-core caches alive across known scheduled prompts while still using exact top-8 source fallback and the 8 GiB guard
  - self-test: `python3 tools/qwen_sparse_cached_generate_suite.py --self-test`
  - schedule-only artifact: `docs/plans/qwen3.6-suite-raw-france-fox-schedule-only.json`
  - shared-core artifact: `docs/plans/qwen3.6-suite-raw-france-fox-shared-core64.json`
  - raw-France and raw-fox generated token IDs/text matched exactly between schedule-only and shared-core
  - with the 64 MiB shared core, total wall time improved from 35.09 s to 30.65 s and the second prompt saw 37/37 shared-core load hits; peak RSS rose from 3,909,206,016 to 4,106,797,056 bytes
  - this is evidence for opt-in repeated-prompt caching only, not compression or official-teacher quality
- Extended the suite to all four active known prompts:
  - schedule-only artifact: `docs/plans/qwen3.6-suite-known4-schedule-only-generate8.json`
  - shared-core artifact: `docs/plans/qwen3.6-suite-known4-shared-core64-generate8.json`
  - compare artifact: `docs/plans/qwen3.6-suite-known4-shared-core64-compare.json`
  - raw-France, tool-JSON, raw-fox, and raw-code-add generated token IDs/text matched exactly between schedule-only and shared-core
  - schedule-only stayed under 8 GiB at 5,079,138,304 bytes RSS and 100.20 s total wall time
  - shared-core stayed under 8 GiB at 5,503,188,992 bytes RSS and 98.79 s total wall time
  - all prompts after the first hit all 37 protected shared anchors, but the full-suite speedup is only 1.41 s for about 424 MB extra peak RSS, so shared-core stays opt-in
- Added feedback routed-expert ablation probes:
  - summary artifact: `docs/plans/qwen3.6-feedback-expert-ablation-summary.json`
  - five single-expert generated-feedback ablations all preserved the 8-token greedy path: shared `7:245`, France `6:100`, fox `17:71`, code `16:172`, and tool-JSON `21:20`
  - four prompt-exclusive top-4 bundles were tested; all probes stayed under 8 GiB, with max RSS 5,178,327,040 bytes
  - France top-4 `6:100,12:3,22:181,21:0` changed the last generated token from `iconic` to `rich` after 28 skipped feedback expert calls and about 5.08 total skipped routed mass
  - fox, code, and tool-JSON top-4 bundles preserved token IDs
  - this is causal feedback evidence only; prefill was not ablated and it does not open a pruning/compression gate
- Added prompt-prefill ablation support:
  - `tools/qwen_sparse_cached_generate.py` now accepts `--ablate-prefill-expert` and `--ablate-prefill-steps`
  - compare artifact: `docs/plans/qwen3.6-prefill-vs-feedback-france-top4-ablation.json`
  - prefill-only raw-France top-4 ablation `6:100,12:3,22:181,21:0` skipped 14 expert calls with about 2.32 total routed mass, stayed under 8 GiB at 3,880,534,016 bytes RSS, and preserved the exact 8-token output
  - the same bundle during generated-token feedback changes `iconic` to `rich`, so this expert group is phase-sensitive rather than generally removable
- Added per-step drift recording for ablation probes:
  - `tools/qwen_sparse_cached_generate.py --record-step-logits --record-step-hidden` stores per-generation-step top logits and hidden vectors
  - baseline artifact: `docs/plans/qwen3.6-drift-baseline-raw-france-generate8.json`
  - ablated artifact: `docs/plans/qwen3.6-drift-feedback-ablate-raw-france-top4-generate8.json`
  - compare artifact: `docs/plans/qwen3.6-feedback-ablation-drift-raw-france-top4.json`
  - the raw-France feedback top-4 ablation first changes token 8, `iconic` to `rich`, while max hidden rel L2 reaches 0.0736, min top-20 overlap is 0.95, and max top-256 JS is about 0.0036
  - the baseline `iconic` score under ablation drops by about 0.312 at the divergent step
  - this is a drift-gated causal check, not pruning approval
- Extended drift-gated feedback ablations:
  - baseline artifacts: `docs/plans/qwen3.6-drift-baseline-raw-fox-generate8.json`, `docs/plans/qwen3.6-drift-baseline-raw-code-generate8.json`, and `docs/plans/qwen3.6-drift-baseline-tool-json-generate8.json`
  - ablated artifacts: `docs/plans/qwen3.6-drift-feedback-ablate-raw-fox-top4-generate8.json`, `docs/plans/qwen3.6-drift-feedback-ablate-raw-code-top4-generate8.json`, and `docs/plans/qwen3.6-drift-feedback-ablate-tool-json-top4-generate8.json`
  - summary artifact: `docs/plans/qwen3.6-feedback-top4-ablation-drift-summary.json`
  - fox, code, and tool-JSON top-4 feedback bundles preserve greedy token IDs, but max hidden rel L2 is 0.1693, 0.1276, and 0.1596 respectively, so they fail the drift bar for pruning
  - single-expert artifact: `docs/plans/qwen3.6-feedback-single-ablation-drift-summary.json`; dropping raw-France shared `7:245` preserves tokens with 3 skipped feedback calls and routed mass about 0.274, but hidden rel L2 still reaches 0.0515
  - conclusion: top-4 bundle pruning is too coarse; even single-expert feedback drops need stricter per-step drift gates and broader prompt coverage
- Decomposed the raw-France top-4 feedback circuit into individual experts:
  - artifacts: `docs/plans/qwen3.6-drift-feedback-ablate-raw-france-l6-e100-generate8.json`, `docs/plans/qwen3.6-drift-feedback-ablate-raw-france-l12-e3-generate8.json`, `docs/plans/qwen3.6-drift-feedback-ablate-raw-france-l22-e181-generate8.json`, and `docs/plans/qwen3.6-drift-feedback-ablate-raw-france-l21-e0-generate8.json`
  - summary artifact: `docs/plans/qwen3.6-france-top4-single-expert-drift-decomposition.json`
  - expert `22:181` alone changes token 8 from `iconic` to `rich`, with hidden rel L2 0.0586 and baseline-token score delta about -0.322
  - `6:100`, `12:3`, and `21:0` preserve greedy tokens alone but still create hidden drift of 0.0430, 0.0641, and 0.0558 respectively
  - this identifies `22:181` as the smallest tested causal member of the France adjective circuit, not a removable expert
- Probed the causal expert as a layer-22 contribution:
  - source contribution artifact: `docs/plans/qwen3.6-france-layer22-e181-contrib-probe.json`
  - reduced summary: `docs/plans/qwen3.6-france-e181-circuit-summary.json`
  - on context `The capital of France is Paris, a city renowned for its`, layer 22 routes expert `181` at rank 1 on ` its`, with weight about 0.258
  - layer-22 logit lens: adding the expert raises ` iconic` by about 0.0619 and lowers ` rich` by about 0.0118
  - direct contribution projection is weak but aligned `iconic` over `rich` by about 0.0118
  - closed-loop ablation later moves the baseline `iconic` score by about -0.322, so downstream layers amplify the small steering direction
- Traced downstream amplification after dropping `22:181`:
  - baseline artifact: `docs/plans/qwen3.6-france-e181-downstream-lens-baseline.json`
  - drop artifact: `docs/plans/qwen3.6-france-e181-downstream-lens-drop.json`
  - summary artifact: `docs/plans/qwen3.6-france-e181-downstream-amplification-summary.json`
  - final source top-1 changes from ` iconic` to ` rich`
  - final ` iconic` score drops by about 0.210; ` rich` drops only about 0.051
  - first large `iconic-rich` margin loss is layer 22 post-layer, about -0.353
  - largest margin losses are layer 27 post-mixer about -0.801, layer 26 post-layer about -0.784, and layers 31-32
  - this localizes the amplification to downstream mid/late layers after the small layer-22 expert steering
- Reduced the downstream margin propagation ledger:
  - ledger artifact: `docs/plans/qwen3.6-france-e181-margin-propagation-ledger.json`
  - largest damaging transforms are layer-22 MoE about -0.353, layer-26 MoE about -0.326, and layer-31 MoE about -0.196
  - largest compensator is layer-27 MoE about +0.204, confirming that layer 27 mostly inherits the layer-26 gap and then partly repairs it
  - later mixers recover part of the gap; final layer-39 post-layer `iconic-rich` delta is only about -0.160, but that is enough to flip `iconic` to `rich`
- Probed layer 31 as the next damaging MoE:
  - baseline artifact: `docs/plans/qwen3.6-france-e181-layer31-contrib-baseline.json`
  - drop artifact: `docs/plans/qwen3.6-france-e181-layer31-contrib-drop.json`
  - ledger artifact: `docs/plans/qwen3.6-france-e181-layer31-moe-margin-ledger.json`
  - both runs stayed under the 8 GiB guard at about 1.69-1.70 GB RSS
  - route IDs are unchanged, so this is not a missing-expert or route-swap effect
  - layer 31 enters with the margin already lower by about -0.489, and its routed recovery is about -0.186 worse in the drop run
  - expert `8` remains the strongest direct `rich`-leaning contributor in both runs, while expert `216` loses most of its direct `iconic`-leaning projection, from about +0.0121 to +0.0022
- Added layer-31 contribution vector drift:
  - vector artifact: `docs/plans/qwen3.6-france-e181-layer31-contrib-vector-drift.json`
  - the vector reducer stayed under the 8 GiB guard at about 1.10 GB RSS
  - route IDs still match exactly, but fixed expert outputs move under the changed input state
  - largest vector drifts are expert `70` (cosine about -0.010, direct-margin delta about -0.0052), expert `197` (cosine about 0.028), and expert `94` (cosine about -0.012, direct-margin delta about +0.0056)
  - expert `8` stays vector-stable, cosine about 0.997, while remaining the strongest direct `rich`-leaning contributor
- Tested layer-31 expert `8` as a prompt-local counter-feature:
  - `tools/qwen_layer3_logits_probe.py --source-drop-last-token-expert` now accepts comma-separated layer/expert specs such as `22:181,31:8`
  - layer-31-only artifact: `docs/plans/qwen3.6-france-layer31-e8-source-ablation.json`
  - combined artifact: `docs/plans/qwen3.6-france-e181-plus-layer31-e8-source-ablation.json`
  - summary artifact: `docs/plans/qwen3.6-france-layer31-e8-rescue-ablation-summary.json`
  - dropping `31:8` alone keeps `iconic` top-1 and improves the final `iconic-rich` margin from about +0.157 to +0.281
  - dropping `22:181` alone flips top-1 to `rich` with margin about -0.0027, but dropping `22:181,31:8` together restores `iconic` top-1 with margin about +0.123
  - this is a prompt-local causal rescue, not a compression-safe pruning policy
- Checked cross-prompt route presence for layer-31 expert `8`:
  - summary artifact: `docs/plans/qwen3.6-layer31-e8-cross-prompt-route-presence.json`
  - mined existing route artifacts only; no new model run
  - across 7 traces / 114 checked positions, expert `31:8` appears 15 times and is top-1 3 times
  - it appears heavily in raw-France timelines, once in tool JSON, three times in chat decode, and as top-1 in the France adjective probe
  - it does not appear in the checked raw-fox, raw-code-add, or arithmetic-control timelines
  - conclusion: `31:8` is a real prompt-dependent route, so the France rescue is interpretability evidence, not global pruning approval
- Added the current expert policy ledger:
  - artifact: `docs/plans/qwen3.6-current-expert-policy-ledger.json`
  - records 5 global rules, 10 slot policies, and 3 layer policies from existing evidence
  - default runtime policy remains prompt-local exact schedules plus on-demand exact fallback
  - route mass/frequency are cache and prefetch signals only
  - shared experts, selected top-8 experts in exact mode, layer-22 expert `181`, and the known France circuit leads are protected unless a prompt-specific fidelity gate proves otherwise
  - `31:8` is labeled prompt-local causal/cache-only, not globally prunable
  - compression gate remains closed until official teacher parity exists
- Added a candidate policy checker:
  - tool: `tools/qwen_policy_check.py`
  - smoke artifact: `docs/plans/qwen3.6-policy-check-smoke.json`
  - checks comma-separated `layer:expert` candidates against `docs/plans/qwen3.6-current-expert-policy-ledger.json`
  - known protected slots such as `22:181` and `31:8` return `blocked_for_pruning`
  - gated candidates such as `39:110` and `26:61` return `prompt_or_teacher_gated_only`
  - unknown slots return `unknown_requires_fidelity_gate`
  - `--enforce-pruning` exits nonzero when any candidate is not pruning-allowed
- Wired the policy checker into cached sparse ablation artifacts:
  - `tools/qwen_sparse_cached_generate.py` now emits `ablation_policy_check` when `--ablate-prefill-expert` or `--ablate-feedback-expert` is used
  - the field is advisory only; interpretability ablations still run, but protected/unknown slots are visibly not pruning approval
  - self-test covers the no-ablation path and a protected `22:181` / `31:8` policy check
- Ran the first runtime smoke for that embedded policy check:
  - artifact: `docs/plans/qwen3.6-ablation-policy-check-runtime-smoke.json`
  - command used raw-France `--auto-schedule-cache-policy`, one generated token, and `--ablate-feedback-expert 22:181,31:8`
  - output stayed `The capital of France is Paris`, max RSS was 3,730,063,360 bytes under the 8 GiB guard, and `compression_candidate=false`
  - both requested feedback experts were actually skipped, with skipped route mass about 0.1126 for `22:181` and 0.0793 for `31:8`
  - embedded `ablation_policy_check` marks both as `blocked_for_pruning`; this is interpretability evidence only, not compression approval
- Added protected-slot matrix cards:
  - tool: `tools/qwen_protected_expert_matrix_card.py`
  - artifact: `docs/plans/qwen3.6-protected-expert-matrix-card.json`
  - inspected protected slots `22:181` and `31:8` from the Unsloth MLX q4 tensors without a model forward
  - q4 payload is 1,769,472 bytes per routed expert slot; probe max RSS was about 0.24 GiB
  - q4 code entropy is still high, about 3.69-3.72 bits, with only about 1.9% zero codes
  - rank-128 keeps only about 50-57% projection energy and rank-256 about 76-80%, so these protected slots are not low-rank replacement candidates by default
  - updated `docs/plans/qwen3.6-current-expert-policy-ledger.json` and refreshed `docs/plans/qwen3.6-policy-check-smoke.json` so policy checks point to the matrix evidence
- Added a protected-slot circuit card:
  - tool: `tools/qwen_protected_expert_circuit_card.py`
  - artifact: `docs/plans/qwen3.6-protected-expert-circuit-card.json`
  - reduces the existing France circuit, layer-31 MoE ledger, rescue summary, and matrix card into one prompt-local interpretability card
  - `22:181` is selected top-1 at layer 22 with weight about 0.258; dropping it flips the next-token top-1 from `iconic` to `rich`, with iconic-rich margin delta about -0.160
  - `31:8` is selected top-1 at layer 31 with weight about 0.205 and direct iconic-rich projection about -0.0269; dropping it improves the prompt-local iconic-rich margin, and dropping `22:181,31:8` together restores `iconic`
  - conclusion remains exact protection, not pruning: `31:8` is a prompt-local counter-feature with cross-prompt route presence, and both protected slots have dense q4 matrix stats
  - refreshed the policy ledger and policy-check smoke so candidate checks point to the circuit card
- Added gated-candidate matrix cards:
  - artifact: `docs/plans/qwen3.6-gated-candidate-expert-matrix-card.json`
  - reused `tools/qwen_protected_expert_matrix_card.py`, now with neutral `qwen_expert_matrix_card` output, for `39:110` and `26:61`
  - both slots remain `prompt_or_teacher_gated_only` in the embedded policy check
  - `39:110` has slightly better low-rank energy than the protected slots, with rank-128 keeping about 53-63% and rank-256 about 78-85% projection energy
  - `26:61` does not look easier to compress: rank-128 keeps only about 48-52% and rank-256 about 75-77%
  - q4 code entropy remains high for both, about 3.68-3.72 bits, so matrix stats alone do not justify approximation
  - updated the policy ledger and refreshed `docs/plans/qwen3.6-policy-check-smoke.json` so candidate checks include this matrix evidence
- Ranked gated candidates by experiment type:
  - tool: `tools/qwen_candidate_compression_rank.py`
  - artifact: `docs/plans/qwen3.6-gated-candidate-compression-rank.json`
  - `compression_approved=false`; this is next-experiment triage only
  - first low-rank experiment target: `39:110`, because its rank-256 energy max is about 0.853 versus about 0.771 for `26:61`
  - first skip/post-use eviction experiment target: `26:61`, because its local selected-token score movement is about 0.0175 versus about 0.813 for `39:110`
  - refreshed the policy ledger and policy-check smoke so gated slots point to the ranking artifact
- Added a one-slot low-rank source approximation probe:
  - `tools/qwen_layer3_logits_probe.py` now accepts `--source-lowrank-last-token-expert L:E:R`
  - the flag is compression-like and remains blocked by the trusted-teacher gate unless `--allow-untrusted-compression` is supplied
  - artifact: `docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r256.json`
  - scope: chat-formatted Paris answer prompt, layer 39 expert 110, rank 256
  - result: top token stayed `Paris`; score moved from 35.0791 baseline to 34.8979, versus 34.2657 for fully dropping the expert
  - the rank-256 replacement has 62.5% of dense projection parameters and produced a contribution delta about 34.8% of the exact contribution norm
  - peak RSS was 1,612,251,136 bytes, under the 8 GiB guard
  - this is local untrusted candidate evidence only; it does not approve low-rank compression
- Added the cheaper rank-128 point for the same one-slot low-rank probe:
  - artifact: `docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r128.json`
  - result: `Paris` still stayed top-1, but score moved further to 34.7995
  - the rank-128 replacement has 31.25% of dense projection parameters and produced a contribution delta about 55.8% of the exact contribution norm
  - peak RSS was 1,624,932,352 bytes, under the 8 GiB guard
  - conclusion: rank-128 is a useful local compression-candidate datapoint, but the larger drift keeps it gated behind teacher/fidelity checks
- Added the rank-64 lower-bound point for the same probe:
  - artifact: `docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r64.json`
  - result: `Paris` still stayed top-1, but score moved to 34.7213
  - the rank-64 replacement has 15.625% of dense projection parameters and produced a contribution delta about 62.2% of the exact contribution norm
  - peak RSS was 1,678,639,104 bytes, under the 8 GiB guard
  - conclusion: rank-64 is the cheapest local point that still preserves this one answer-token top-1, but the drift is large and remains teacher/fidelity-gated
- Added the rank-32 floor point for the same probe:
  - artifact: `docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r32.json`
  - result: `Paris` still stayed top-1, but score moved to 34.4423, much closer to the full-drop score than the higher ranks
  - the rank-32 replacement has 7.8125% of dense projection parameters and produced a contribution delta about 70.0% of the exact contribution norm
  - peak RSS was 1,642,545,152 bytes, under the 8 GiB guard
  - conclusion: rank-32 is a measured local floor for this one slot/prompt, not a safe default
- Added the rank-16 floor point for the same probe:
  - artifact: `docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r16.json`
  - result: `Paris` still stayed top-1 with score 34.5728
  - the rank-16 replacement has 3.90625% of dense projection parameters and produced a contribution delta about 79.4% of the exact contribution norm
  - peak RSS was 1,641,906,176 bytes, under the 8 GiB guard
  - the Paris score is non-monotonic versus rank-32, which is another reason to keep this as local candidate evidence rather than a rank policy
- Added a compact rank-ladder summary for the same `39:110` probe:
  - artifact: `docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-rank-ladder-summary.json`
  - summarizes baseline, full drop, rank 16/32/64/128/256 scores, parameter ratios, contribution-delta ratios, RSS, and the exact last-token route
  - conclusion stays `compression_approved=false` and `prompt_or_teacher_gated_only`
- Added a compact candidate card for the other gated slot, `26:61`:
  - artifact: `docs/plans/qwen3.6-tool-json-layer26-expert61-candidate-card.json`
  - folds together the existing tool-JSON decode ablation, matrix stats, router stats, and candidate ranking
  - decode ablation skipped the expert once at rank 8 / route weight about 0.0478, preserved the 12-token prefix, and moved selected-token scores by at most about 0.0175
  - matrix stats are not low-rank-friendly: rank-128 energy is only about 0.48-0.52 and q4 entropy is about 3.70-3.72 bits
  - conclusion stays post-use eviction/cache hint only; no pre-use pruning or low-rank approval
- Surfaced candidate cards in the current status artifact:
  - `tools/qwen_current_status.py` now accepts repeated `--candidate-card`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json` with candidate rows for `39:110` and `26:61`
  - both rows report `compression_approved=false` while the gate remains `WAITING_FOR_GOLDEN_TEACHER`
- Refreshed gated-candidate ranking with candidate-card evidence:
  - `tools/qwen_candidate_compression_rank.py` now accepts repeated `--candidate-card`
  - regenerated `docs/plans/qwen3.6-gated-candidate-compression-rank.json`
  - `39:110` now points to the 5-rank low-rank ladder summary, and `26:61` points to its post-use eviction candidate card
  - `compression_approved` remains false for both
- Saved the current candidate action gate:
  - artifact: `docs/plans/qwen3.6-current-candidate-action-gate.json`
  - reduces the policy ledger, policy-check smoke, candidate cards, and closed compression gate into concrete allowed actions
  - `22:181` and `31:8` remain exact/protected slots
  - `39:110` is allowed only as a local untrusted low-rank probe with an explicit bypass, not an accepted replacement
  - `26:61` is allowed only as a post-use eviction/cache hint after exact selected use, not pre-use pruning
  - no listed slot has `compression_approved=true` while the gate remains `WAITING_FOR_GOLDEN_TEACHER`
- Surfaced the action gate in current status:
  - `tools/qwen_current_status.py` now accepts `--candidate-action-gate`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - it reports `candidate_action_gate.row_count=4`, `approved_row_count=0`, `compression_allowed=false`, and `accepted_compression_action_allowed=false`
- Expanded the action gate after the hot-missing policy update:
  - `docs/plans/qwen3.6-current-candidate-action-gate.json` now includes `21:171`, `20:183`, `7:125`, `5:102`, `14:104`, and `30:223`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`
  - it now reports `candidate_action_gate.row_count=10` and `approved_row_count=0`
  - the added slots are exact fallback/cache-prefetch leads only
- Added action-gate cache coverage:
  - artifact: `docs/plans/qwen3.6-action-gate-cache-coverage.json`
  - maps all 10 action-gate slots onto existing exact source-fallback and packed route-floor schedules
  - `22:181`, `31:8`, `20:183`, `14:104`, `5:102`, `7:125`, `21:171`, and `30:223` are source-fallback schedule slots in at least one trace
  - `39:110` and `26:61` are packed resident schedule slots
  - raw-France pinned-prefetch kept `14:104`, `20:183`, `22:181`, and `31:8` pinned with zero evictions
- Ran the local-source decode ablation for the strongest current hot-missing tool slot:
  - artifact: `docs/plans/qwen3.6-tool-json-layer7-expert125-decode-ablation-compare.json`
  - command path matched the prior tool-JSON native-q4 512 MiB cache ablations
  - `7:125` was skipped on 11 generated-feedback selections, 9 of them top-1
  - generated token IDs still matched the baseline 12-token JSON prefix
  - summed skipped route weight was about 3.703 and max selected-token score movement was about 0.600
  - peak RSS was 1,907,752,960 bytes under the 8 GiB guard
  - conclusion: this is cache/prefetch and circuit evidence, not pruning or low-rank approval
- Ran the local-source decode ablation for the shared hot-missing slot `20:183`:
  - artifact: `docs/plans/qwen3.6-tool-json-layer20-expert183-decode-ablation-compare.json`
  - generated token IDs still matched the baseline 12-token JSON prefix
  - skipped 9 feedback selections, 8 of them top-1
  - summed skipped route weight was about 2.460 and max selected-token score movement was about 0.371
  - peak RSS was 1,890,582,528 bytes under the 8 GiB guard
  - conclusion: this is cache/prefetch and circuit evidence, not pruning or low-rank approval
- Ran the local-source decode ablation for hot-missing slot `5:102`:
  - artifact: `docs/plans/qwen3.6-tool-json-layer5-expert102-decode-ablation-compare.json`
  - generated token IDs still matched the baseline 12-token JSON prefix
  - skipped 8 feedback selections, 5 of them top-1
  - summed skipped route weight was about 2.292 and max selected-token score movement was about 0.421
  - peak RSS was 1,900,150,784 bytes under the 8 GiB guard
  - conclusion: this is cache/prefetch and circuit evidence, not pruning or low-rank approval
- Ran the local-source decode ablation for hot-missing slot `14:104`:
  - artifact: `docs/plans/qwen3.6-tool-json-layer14-expert104-decode-ablation-compare.json`
  - generated token IDs still matched the baseline 12-token JSON prefix
  - skipped 3 feedback selections
  - summed skipped route weight was about 0.485 and max selected-token score movement was about 0.066
  - peak RSS was 1,888,993,280 bytes under the 8 GiB guard
  - conclusion: this completes the current hot-missing cache-signal ablation set; compression remains blocked by the teacher gate
- Added the current circuit ledger:
  - tool: `tools/qwen_current_circuit_ledger.py`
  - artifact: `docs/plans/qwen3.6-current-circuit-ledger.json`
  - folds existing evidence for raw-France `iconic` vs `rich`, tool-JSON hot-cache slots, late-lowweight100, and matrix readouts into one compact map
  - added direct `21:171` compare evidence to the current policy ledger and action gate so all six hot-cache slots have per-slot ablation metrics
  - self-test: `python3 tools/qwen_current_circuit_ledger.py --self-test`
  - `tools/qwen_current_status.py` now accepts `--circuit-ledger`
  - regenerated `docs/plans/qwen3.6-current-plain-status.json`; it now embeds `circuit_ledger` with 3 circuit rows, 6 hot slots, and `compression_allowed=false`
  - current decision remains exact sparse MLX q4 execution and circuit tracing under 8 GiB; `compression_allowed=false`
- Added a current decode-route profile from existing under-8GB traces:
  - artifact: `docs/plans/qwen3.6-current-decode-route-profile.json`
  - generated with `tools/qwen_decode_route_profile.py` over raw France, tool JSON, raw fox, and raw code traces against the K192 resident pack
  - mean unique experts per layer were about 31.6, 40.2, 31.5, and 36.7 across those traces
  - top missing-mass slots include `21:171`, `20:183`, `7:125`, `5:102`, and `14:104`
  - conclusion: these are exact fallback/cache targets; trace-specific firing still argues against global pruning
- Added a matrix card for the current top missing decode hotspots:
  - artifact: `docs/plans/qwen3.6-current-hot-missing-matrix-card.json`
  - inspected `21:171`, `20:183`, `7:125`, `5:102`, and `14:104` from the q4 MLX source tensors
  - peak RSS was 267,501,568 bytes
  - q4 entropy stays high at about 3.71-3.72 bits
  - rank-128 keeps only about 43-52% projection energy; rank-256 keeps about 71-77%
  - conclusion: these are not low-rank approvals; they remain exact fallback/cache targets until a fidelity gate proves otherwise
- Updated policy coverage for hot missing decode slots:
  - `docs/plans/qwen3.6-current-expert-policy-ledger.json` now marks `20:183`, `7:125`, `5:102`, and `14:104` as `cache_prefetch_signal`
  - refreshed `docs/plans/qwen3.6-current-hot-missing-matrix-card.json`; peak RSS was 263,733,248 bytes
  - added `docs/plans/qwen3.6-current-hot-missing-policy-check.json`
  - `21:171`, `20:183`, `7:125`, `5:102`, `14:104`, and `30:223` all return `blocked_for_pruning`
- Probed layer 26 as a downstream amplifier:
  - baseline artifact: `docs/plans/qwen3.6-france-e181-layer26-contrib-baseline.json`
  - drop artifact: `docs/plans/qwen3.6-france-e181-layer26-contrib-drop.json`
  - summary artifact: `docs/plans/qwen3.6-france-e181-layer26-amplifier-summary.json`
  - after dropping `22:181`, layer 26 starts post-mixer with the `iconic-rich` margin lower by about -0.458 and ends post-MoE lower by about -0.784
  - layer-26 MoE therefore adds roughly -0.326 extra margin loss
  - route overlap is 7/8; baseline expert `135` is replaced by drop expert `70`
  - direct projections: `135` leans `iconic` over `rich` by about +0.0086, while `70` leans the other way by about -0.0051
- Reduced the layer-26 MoE margin ledger:
  - ledger artifact: `docs/plans/qwen3.6-france-e181-layer26-moe-margin-ledger.json`
  - the upstream drop enters layer 26 post-mixer with `iconic-rich` margin lower by about -0.458
  - the shared expert effect slightly offsets the gap by about +0.064
  - routed expert recovery is about -0.390 worse in the drop run, producing the final layer-26 post-layer gap of about -0.784
  - the visible route swap remains `135 -> 70`, but the loss is distributed across routed recovery rather than explained by one large direct expert projection
- Probed layer 27 after the same upstream drop:
  - baseline artifact: `docs/plans/qwen3.6-france-e181-layer27-contrib-baseline.json`
  - drop artifact: `docs/plans/qwen3.6-france-e181-layer27-contrib-drop.json`
  - summary artifact: `docs/plans/qwen3.6-france-e181-layer27-amplifier-summary.json`
  - layer 27 post-mixer has the largest margin loss, about -0.801, but layer-27 MoE improves it to about -0.597
  - route set is unchanged, 8/8 overlap
  - expert `27` remains the strongest direct `iconic`-over-`rich` contributor and has higher weight in the drop run
  - conclusion: layer 27's routed experts are partly corrective; the damaging amplification is in the mixer/input state
- Added layer-27 full-attention head attribution:
  - `tools/qwen_layer3_logits_probe.py` now has `--trace-attn-head-layer`
  - baseline artifact: `docs/plans/qwen3.6-france-e181-layer27-attn-head-baseline.json`
  - drop artifact: `docs/plans/qwen3.6-france-e181-layer27-attn-head-drop.json`
  - summary artifact: `docs/plans/qwen3.6-france-e181-layer27-attn-head-summary.json`
  - plain-RMSNorm source runs stayed under the 8 GiB guard at about 1.68-1.70 GB RSS
  - the layer-27 attention reconstruction error is below 4e-7, and the layer-27 route remains unchanged, 8/8 overlap
  - the `iconic-rich` margin is already lower by about -0.784 in the residual state entering layer-27 attention
  - the summed attention output direct projection changes by only about +0.003 toward `iconic`, so the full-attention heads are not the damaging component here; they are approximately neutral/slightly compensatory while the input state carries the loss

### Notes

- The K32 seed plan is not a quality pruning result. It uses router row norms only and must be replaced by prompt-conditioned routing/activation traces.
- The generated K32 pack is not directly MLX-loadable. It is a DS4-style sparse runner scaffold.
- The embedding-proxy router probe is not real MoE firing because it does not run attention or prior layers.
- The sparse MLP proxy runs real expert matrices, but its input is still not a true layer hidden state.
- The prompt-proxy K32 plan is stronger than router-row norm but still not a substitute for true hidden-state traces.
- True layer-0 traces show the prompt-proxy K32 pack still misses many real post-attention routes.
- Sparse prefix traces show that K32 misses worsen across residual layers when missing routed experts are dropped.
- K64 true-prefix routing is useful for prefix experiments, but route drift by layer 2 still prevents claiming a working generation path.
- K128 sparse-aware routing is the current best prefix pack, but the project still needs full-attention layer handling and logits before it can claim generation.
- K160 sparse-aware routing is the current best 4-layer pack, but it still has no omitted-prefix KV cache, later layers, final norm, lm_head logits, or generation.
- Layer-3 logits are a working token-ranking probe, not a useful generation result; only 4 of 40 layers are run.
- Layers 0-7 run under the RAM cap with streamed logits, but output is still not generation-quality.
- `generated_packs/` is ignored by git because it contains multi-GiB local artifacts; only the current rolling pack is retained locally.
- The current K192 rolling pack is a sparse-compute test artifact, not an accepted compression result; it fails downstream logit/rank fidelity even when retained router mass is high.
- Prompt-local K64 caching passes fidelity on short sanity prompts because those prompts expose at most 64 active experts/layer; longer prompts need a separate gate run.
- Prompt-local K64 generation currently proves sparse fidelity, not useful answer quality.
- For the no-thinking chat prompt, prompt-local K128 is the first passing cache size; K64 is too small.
- Exact per-layer prompt caches are smaller than fixed Kmax packs when route diversity varies by layer.
- The exact prompt-cache verifier is the sparse-compute acceptance gate for now;
  materialized packs must match it before being treated as reusable compression.
- Materializing the exact prompt-local cache into a reusable pack is not enough:
  late-layer routing amplifies tiny fp32-level pack/source differences even when
  every sparse-path route is present.
- The accepted chat sparse gate now has layer-39 lens and causal-ablation
  artifacts; earlier layers still need targeted traces before making a broad
  claim about how the answer feature is formed or lost.
- The block-boundary lens is evidence about linear readability at sampled
  residual states, not a full proof that no nonlinear Paris feature exists.
