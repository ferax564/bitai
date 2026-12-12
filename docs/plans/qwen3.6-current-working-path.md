# Qwen3.6 Current Working Path

Date: 2026-07-02

This is the current local path that works under the 8 GB RAM target. It is a
local sparse-compute mechanics path, not an accepted compression result and not
yet a trusted teacher.

For a clean entry point, read `docs/plans/qwen3.6-project-status.md` first. This
file is intentionally a longer evidence ledger for exact local runtime work and
should not be treated as the single-page project summary.

- checkpoint: `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit`
- local snapshot: `/Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f`
- read-first project status: `docs/plans/qwen3.6-project-status.md`
- architecture check: `docs/plans/qwen3.6-official-architecture-check.md`
- matrix map: `docs/plans/qwen3.6-matrix-map.md`
- tensor inventory: `docs/plans/qwen3.6-tensor-inventory.md`
- route-firing summary: `docs/plans/qwen3.6-route-firing-summary.md`
- next unblock: `docs/plans/qwen3.6-next-unblock.md`
- freeze-gate audit: `docs/plans/qwen3.6-freeze-gate-audit.md`
- legacy static sparse pack: `generated_packs/qwen3.6-k192-rolling-routed`
- RMSNorm mode: `plain`
- routed experts: exact top-8, never dropped
- missing top-8 experts: loaded exactly from source tensors on demand
- status artifact: `docs/plans/qwen3.6-current-plain-status.json`
- compression gate mirror: `compression_gate` now repeats `source_status`,
  `sparse_status`, and `sparse_fidelity_exact_topk_ok` so tools reading only
  the gate block still see the local-source/sparse-runtime state
- prompt behavior readout: `tools/qwen_prompt_behavior_readout.py` regenerates
  `docs/plans/qwen3.6-prompt-behavior-current.md` and
  `docs/plans/qwen3.6-prompt-behavior-current.json` from the seven-prompt
  exact runtime, last-token route overlap, current matrix summaries, and
  prompt-local circuit ledger without approving compression
- arithmetic source-quality control:
  `docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json` is now
  part of the no-arg current status path and importer status regeneration; it
  records that exact sparse preserves the local raw arithmetic output, but the
  local source prefers `5` over `4`, so teacher trust is still required
- current thinking map: `docs/plans/qwen3.6-thinking-map-current.md` is the
  compact human readout of what fires, what the q4 matrices imply, which
  prompt-local circuits are known, and why route mass is cache evidence rather
  than compression approval
- goal-gap audit: `tools/qwen_goal_gap_audit.py` regenerates
  `docs/plans/qwen3.6-goal-gap-audit.json`; current status is `in_progress`,
  with local exact sparse runtime achieved and trusted-teacher / accepted
  compression still missing. It also records the returned teacher archive probe
  paths from `compression_gate.returned_archive`.
- exact runtime invariant status: `docs/plans/qwen3.6-current-plain-status.json` now includes `exact_runtime_invariant_smoke`, currently sourced from `docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json`; it passes with 3,520/3,520 selected/exact routed slots, zero missing/skipped slots, max RSS 3,280,158,720 bytes, and `compression_allowed=false`
- shared sparse MoE probe invariant: `tools/qwen_sparse_prefix_trace.py` now raises in exact mode if a routed top-k expert is missing or skipped, and both prefix/logit probe outputs expose `exact_topk_invariant`, so lower-level probes cannot silently preserve a broken sparse teacher
- sparse fidelity invariant: `tools/qwen_sparse_fidelity_check.py` now consumes `exact_topk_invariant` for exact-runtime candidates; smoke artifact `docs/plans/qwen3.6-exact-topk-invariant-fidelity-smoke.json` passed on a 4-layer raw-France exact sparse run with 160/160 selected/exact routed slots, zero missing/skipped slots, and max RSS 1,649,278,976 bytes
- status fail-closed rule: `tools/qwen_current_status.py` will not open compression after a teacher import unless every sparse-fidelity case carries a passing `exact_topk_invariant`; current `docs/plans/qwen3.6-current-plain-status.json` now reports `sparse_fidelity_exact_topk_ok=true` after rerunning `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json` with the invariant
- local source evidence: `docs/plans/qwen3.6-current-plain-status.json` now records `local_dir` and `local_dir_present=true` for the existing `models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit` snapshot; `docs/plans/qwen3.6-goal-gap-audit.json` uses that before marking the Unsloth MLX q4 start point achieved
- approximate pruning status: `docs/plans/qwen3.6-current-plain-status.json` includes `ablation_gate`, currently prompt-gated only and not a general policy
- candidate-card status: `docs/plans/qwen3.6-current-plain-status.json` includes `candidate_cards` for `39:110` and `26:61`, both still `compression_approved=false`
- candidate action gate: `docs/plans/qwen3.6-current-candidate-action-gate.json` records the only allowed actions for protected, gated, and cache-signal slots while the teacher gate is closed; `docs/plans/qwen3.6-current-plain-status.json` now surfaces it as `candidate_action_gate`
- current circuit ledger: `docs/plans/qwen3.6-current-circuit-ledger.json`, generated by `tools/qwen_current_circuit_ledger.py`, compacts the local raw-France adjective circuit, tool-JSON cache hotspots, late-lowweight100 gate, and matrix readouts including the last-token shared/missing top-5 summaries plus the block-sparse probe plan; `docs/plans/qwen3.6-current-plain-status.json` now surfaces it as `circuit_ledger` and still reports `compression_allowed=false`
- extension profile gate: `docs/plans/qwen3.6-extension-pack-profile-gate.json` is now surfaced in `docs/plans/qwen3.6-current-plain-status.json` as `extension_profile_gate`; it enables the exact extension pack only for raw France and tool JSON, disables it for raw fox/arithmetic and unknown prompts, and keeps `compression_approved=false`
- benchmark matrix status: `docs/plans/qwen3.6-current-plain-status.json` now includes `runtime_benchmark_matrix`; `docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json` covers all 7 standardized prompts with exact top-8 execution and max RSS about 3.08 GiB, with `chat_france_no_thinking` stopping on EOS after 7 generated tokens
- standard runtime-policy coverage: `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json`, generated by `tools/qwen_standard_runtime_matrix_coverage.py`, records which 32-token cache-policy cells already have exact local artifacts. Current coverage is 35/35 cells: all seven auto-profile extension rows, all seven no-source-cache rows, all 256/512 MiB exact-LRU rows, and all seven profile-gated 512 MiB prefetch rows. It now records `exact_lru_512_32tok` as the aggregate generic exact-policy default; per-prompt winners remain known-prompt exact policies only. `docs/plans/qwen3.6-current-plain-status.json` surfaces this as `standard_runtime_matrix_coverage`, and `docs/plans/qwen3.6-goal-gap-audit.json` marks `standard_runtime_policy_matrix_complete` achieved-local. The last three prefetch rows use prompt-specific route profiles generated from their own no-cache artifacts; no unrelated profile reuse.
- matrix-backed cache selector: `tools/qwen_cache_policy_select.py` now reads `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json` directly, and `tools/qwen_sparse_cached_generate.py --auto-cache-policy` uses that matrix by default. Selector smoke `docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json` passes parser checks for all seven standard prompts plus an unknown prompt, is surfaced in `docs/plans/qwen3.6-current-plain-status.json` as `standard_runtime_cache_policy_selector`, and is marked achieved-local in `docs/plans/qwen3.6-goal-gap-audit.json`. `docs/plans/qwen3.6-matrix-extension-policy-consistency.json`, generated by `tools/qwen_matrix_extension_policy_consistency.py`, records that `auto_profile_extension_32tok` is a measured auto-extension wrapper, not a standalone q4-cache CLI policy. Raw fox and arithmetic therefore fall back to `exact_lru_512_32tok` in the q4-only selector while the extension profile gate disables the exact extension pack for those prompts. Use `--auto-extension-profile-gate` separately when testing exact extension-pack behavior.
- matrix-backed auto-cache runtime smoke: `docs/plans/qwen3.6-matrix-auto-cache-policy-raw-france-1tok-rssguard.json`; generated `The capital of France is Paris`, selected `profile_gated_prefetch512_32tok` from the standard matrix, used `docs/plans/qwen3.6-raw-france-32tok-route-hotspots-lowbitlinear1428.json`, stayed under the 8 GiB guard at 3,408,822,272 bytes RSS, and passed the exact top-8 invariant with 1,920/1,920 selected routed expert slots executed and zero missing/skipped experts. This is exact runtime-policy evidence only; compression remains blocked on the trusted teacher.
- matrix-backed unknown default smoke: `docs/plans/qwen3.6-matrix-auto-cache-policy-unknown-1tok-rssguard.json`; prompt `Matrix default smoke prompt` was not in the standard matrix, so `--auto-cache-policy` selected the aggregate generic default `exact_lru_512_32tok`, used no prefetch, stayed under the 8 GiB guard at 3,313,041,408 bytes RSS, and passed the exact top-8 invariant with 1,280/1,280 selected routed expert slots executed and zero missing/skipped experts. Summary artifact `docs/plans/qwen3.6-matrix-auto-cache-policy-runtime-smoke-summary.json` is now surfaced in current status as `matrix_auto_cache_policy_runtime_smoke` and marked achieved-local in the goal-gap audit.
- combined auto-cache/extension runtime smoke: `docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json`; with both `--auto-cache-policy` and `--auto-extension-profile-gate`, raw France selected `profile_gated_prefetch512_32tok` and enabled the exact extension pack, raw fox selected the q4-only `exact_lru_512_32tok` fallback and disabled the extension pack, and an unknown prompt selected the aggregate q4-only `exact_lru_512_32tok` default with the extension pack disabled. All three one-token rows stayed under the 8 GiB guard at max RSS 3,051,307,008 bytes and passed the exact top-8 invariant with 4,800/4,800 selected routed expert slots executed. Benchmark-mode artifact `docs/plans/qwen3.6-combined-auto-cache-extension-benchmark-smoke.json` proves the same three branches work in one `--benchmark-file` invocation, max RSS 3,243,917,312 bytes, also 4,800/4,800 exact slots. `docs/plans/qwen3.6-current-plain-status.json` now surfaces this as `combined_auto_cache_extension_runtime_smoke`, and `docs/plans/qwen3.6-goal-gap-audit.json` marks it achieved-local. This proves the two automatic exact-runtime selectors compose; it is not compression.
- 7-prompt last-token route overlap: `docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json`; the union has 1,920 layer/expert slots, K192 covers 1,570, no slot appears in all 7 prompts, and only `16:130` appears in 6 prompts
- last-token shared-ish matrix card: `docs/plans/qwen3.6-last-token-sharedish-slot16-expert130-matrix-card.json`; slot `16:130` has dense q4 projections, weak rank-128/rank-256 energy for replacement, unknown policy, and remains exact-cache evidence only
- last-token shared-ish top-5 matrix summary: `docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json`; the five most reused final-token slots all have dense q4 codes, weak low-rank energy, unknown policy, and `compression_approved=false`
- last-token K192-missing top-5 matrix summary: `docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json`; the highest-mass final-token fallback slots stay exact source/extension-cache candidates, with `14:104` and `6:187` only future teacher-gated block-sparse probe leads
- block-sparse probe plan: `docs/plans/qwen3.6-block-sparse-probe-plan.json`; queues `14:104` and `6:187` as future teacher-gated per-projection probes only, requires exact fallback now, keeps `compression_approved=false`, and is surfaced in `docs/plans/qwen3.6-current-plain-status.json` as `block_sparse_probe_plan` with `accepted_block_sparse_replacement_allowed=false` and `exact_runtime_only_now=true`
- block-sparse dry-run storage estimate: `docs/plans/qwen3.6-block-sparse-dryrun-estimate.json`, generated by `tools/qwen_block_sparse_dryrun_estimate.py`; under a hypothetical 16x64 BSR q4 format, the two high-priority projection probes would be about 11.4% of dense q4 projection payload, but this is sizing only, keeps `accepted_block_sparse_replacement_allowed=false`, and is surfaced in `docs/plans/qwen3.6-current-plain-status.json` as `block_sparse_dryrun_estimate`
- q4 native stage probes for block-sparse leads: `docs/plans/qwen3.6-q4-native-stage-probe-summary.json`; slots `14:104` and `6:187` each keep q4 payload at 1,769,472 bytes versus 12,582,912 dense-dequant bytes, match dequantized expert output around 1e-6 relative L2, and stay under 0.3 GB RSS. Stage timing is not stable enough to choose one universal projection bottleneck; this remains exact kernel/matrix evidence only, with `compression_approved=false`, and `docs/plans/qwen3.6-current-plain-status.json` now surfaces it as `q4_native_stage_probe`.
- exact native-q4 smoke: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-smoke.json`
- exact native-q4 first-token route profile: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-profile.json`
- exact native-q4 first-token fallback budget: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-hotspots.json`
- exact native-q4 128 MiB cache smoke: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-prefetch-compare.json`
- exact native-q4 128 MiB cache policy compare: `docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-policy-compare.json`
- exact auto-schedule budget table: `docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json`
- four-known-prompt route-floor summary: `docs/plans/qwen3.6-route-timeline-cache-floor-cross-prompt-v3-summary.json`
- four-known-prompt route-overlap summary: `docs/plans/qwen3.6-known-prompt-route-overlap-summary.json`
- four-known-prompt route-context cards: `docs/plans/qwen3.6-known-prompt-route-context-cards.json`
- four-known-prompt per-layer route readiness: `docs/plans/qwen3.6-known-prompt-per-layer-route-readiness.json`
- four-known-prompt shared-core cache plan: `docs/plans/qwen3.6-known-prompt-shared-core-cache-plan.json`
- shared-core residual schedule budget plan: `docs/plans/qwen3.6-shared-core-residual-schedule-budget-plan.json`
- current decode-route profile: `docs/plans/qwen3.6-current-decode-route-profile.json` profiles four in-budget generated traces with the K192 resident pack and exact fallback coverage
- current hot-missing matrix card: `docs/plans/qwen3.6-current-hot-missing-matrix-card.json` inspects the top K192-missing decode slots from the route profile; they remain exact fallback/cache targets, not compression approvals
- current hot-missing policy check: `docs/plans/qwen3.6-current-hot-missing-policy-check.json` classifies those hot missing slots as `cache_prefetch_signal` / `blocked_for_pruning`
- action-gate cache coverage: `docs/plans/qwen3.6-action-gate-cache-coverage.json` maps the 10 action-gate slots onto existing exact source-fallback and packed schedules
- current cache-priority plan: `docs/plans/qwen3.6-current-cache-priority-plan.json` ranks those 10 action-gate slots for exact pin/prefetch/on-demand loading only; all rows keep `compression_approved=false`
- cache-priority runtime smoke: `docs/plans/qwen3.6-cache-priority-plan-runtime-smoke.json` confirms `tools/qwen_sparse_cached_generate.py` can preload and pin all 10 priority slots under the 8 GiB guard
- cache-priority runtime compare: `docs/plans/qwen3.6-cache-priority-plan-runtime-compare.json` compares the same one-token run with and without the priority preload; output is preserved, but tiny-cache misses/evictions increase, so this is not a default speed policy
- cache-priority 3-token compare: `docs/plans/qwen3.6-cache-priority-plan-3tok-cache256-32-compare.json` preserves the 3-token output with a larger cache and is faster in this single run, but still increases misses/evictions slightly
- cache-priority raw-fox compare: `docs/plans/qwen3.6-cache-priority-plan-raw-fox-3tok-cache256-32-compare.json` preserves a second raw prompt and is faster in this single run, but still adds pinned resident bytes and extra loads
- cache-priority arithmetic compare: `docs/plans/qwen3.6-cache-priority-plan-raw-arithmetic-3tok-cache256-32-compare.json` preserves the weak arithmetic output but is slower and adds cache pressure, so priority preload stays prompt/profile-gated
- cache-priority cross-prompt summary: `docs/plans/qwen3.6-cache-priority-cross-prompt-summary.json` folds the France, fox, and arithmetic priority compares into the current decision: exact pinning is safe in these checks, but not automatic
- cache-priority slot-use summary: `docs/plans/qwen3.6-cache-priority-slot-use-summary.json` checks logged decode routes from the three priority runs; only 5 of 10 priority slots appear, all in raw France, so fox/arithmetic timing shifts are cache side effects rather than direct priority-slot route use
- decode-seen priority plan: `docs/plans/qwen3.6-cache-priority-decode-seen-plan.json` keeps the 5 priority slots seen in logged decode routes; `docs/plans/qwen3.6-cache-priority-decode-seen-raw-france-3tok-compare.json` shows it preserves raw-France output while beating both baseline and full priority in one run
- decode-seen cross-prompt summary: `docs/plans/qwen3.6-cache-priority-decode-seen-cross-prompt-summary.json` shows the reduced 5-slot exact plan preserved France, fox, and arithmetic outputs while beating both baseline and full priority in all three single-run checks
- decode-seen 8-token raw-France check: `docs/plans/qwen3.6-cache-priority-decode-seen-nativeq4-raw-france-8tok-compare.json` preserves the longer native-q4 output, is slightly faster than no-priority, but raises RSS and leaves miss/eviction counts unchanged
- decode-seen unknown-prompt check: `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-once-3tok-compare.json` preserves `Once upon a time, there was`; `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-route-use-summary.json` shows none of the 5 raw-France priority slots fired in the unknown generated-step routes, so the extra exact loads are not a universal resident-core signal
- decode-seen matrix/route card: `docs/plans/qwen3.6-cache-priority-decode-seen-matrix-route-card.json` folds route-use, runtime, policy, and q4 matrix evidence for the reduced 5 slots; all rows keep `compression_approved=false`, q4 entropy is dense-looking, low-rank energy is weak, and only future per-projection block-sparse probes are suggested after teacher/source fidelity is solved
- runtime benchmark prompts: `docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl`; `tools/qwen_sparse_cached_generate.py --benchmark-file` now runs each JSONL prompt through the same exact cached sparse path and emits summarized wall/RSS/cache/tokens-per-second rows, including lowbit linear cache hits/misses/evictions. Smoke input: `docs/plans/qwen3.6-runtime-benchmark-smoke-prompts.jsonl`; first-token input: `docs/plans/qwen3.6-runtime-benchmark-first-token-prompts.jsonl`; smoke artifacts: `docs/plans/qwen3.6-runtime-benchmark-smoke.json`, `docs/plans/qwen3.6-runtime-benchmark-smoke-lowbitlinear1428.json`, and `docs/plans/qwen3.6-runtime-benchmark-first-token-lowbitlinear1428.json`
- current exact smoke rerun: `docs/plans/qwen3.6-runtime-benchmark-smoke-current-lowbitlinear1428.json`; two one-token prompts stayed under the 8 GiB guard at max RSS 3,292,889,088 bytes, generated `The capital of France is Paris` and `Once upon a time,`, and executed all selected experts exactly with zero missing/skipped slots while the gate remained `WAITING_FOR_GOLDEN_TEACHER`
- current exact smoke invariant rerun: `docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json`; `tools/qwen_sparse_cached_generate.py` now records `exact_top8_invariant`, and both smoke prompts passed with selected/exact counts of 1,920/1,920 and 1,600/1,600, zero missing/skipped slots, max RSS 3,280,158,720 bytes, and `compression_allowed=false`
- native MoE-layer invariant smoke: `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-invariant.json`; with `--native-moe-layer`, raw France generated `The capital of France is Paris`, passed the exact top-8 invariant at 1,920/1,920 selected/exact slots, used 240 actual native MoE-layer calls, and stayed under 8 GiB at 3,147,087,872 bytes RSS
- current exact smoke route overlap: `docs/plans/qwen3.6-runtime-benchmark-smoke-current-last-token-route-overlap.json`; the two final-token route slices select 615 unique layer/expert slots, share 25 slots, and leave 88 K192-missing exact fallback slots, about 148.5 MiB q4
- current block-sparse lead route presence: `docs/plans/qwen3.6-smoke-block-sparse-lead-route-presence.json`; `14:104` and `6:187` both fire in the raw-France smoke final token as K192-missing exact source-fallback slots with weights about 0.145 and 0.092, and neither fires in the unknown-prose smoke final token
- native breakdown profile: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok.json`; `tools/qwen_sparse_cached_generate.py --profile-native-breakdown` emits compact sparse-MoE/native-q4 counters. On raw France 1-token exact native-q4, wall time is about 20.14s, sparse MoE about 10.02s, and routed-loop time about 5.65s across 1,920 exact expert calls. Packed q4 payload reads now use layer-local contiguous slices and account for about 0.13s; source q4 cache loads account for about 2.32s; the fused native C q4 kernel counter accounts for about 3.05s. The breakdown now also reports derived `native_moe_layer_calls`, `native_expert_calls`, `native_compute_s`, `native_python_dispatch_s_estimate`, `q4_load_s`, exact slots loaded, and source/pack loaded bytes so the next kernel pass can distinguish compute, load, and Python/native overhead.
- native low-bit linear cache floor: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1428.json`; with `--native-lowbit-linear --lowbit-linear-cache-mb 1428`, exact output and slot counts were preserved, the 310 lowbit linear tensors fit with zero evictions, the latest profiled rerun was 15.87s, and RSS stayed under 8 GiB at 2,943,139,840 bytes. Single-run wall time is variable, but this remains the tight exact raw-France one-token lowbit-cache floor.
- native MoE-layer fused q4 path: `tools/qwen_sparse_prefix_trace.py` now has an opt-in native `q4_moe_layer_bf16` entrypoint behind `--native-moe-layer`; default `--native-q4-experts` remains the prior per-expert native path. Raw-France 1-token comparison: `docs/plans/qwen3.6-raw-france-1tok-native-moe-layer-compare.json`; the fused path preserved ` Paris`, executed all 1,920 selected expert slots exactly, used 240 native MoE-layer calls, and kept zero missing/Python/fallback expert calls. Longer raw-France 32-token comparison: `docs/plans/qwen3.6-raw-france-32tok-native-moe-layer-compare.json`; it preserved all tokens and all 11,840 selected expert slots exactly, but wall time regressed from about 60.04s to 65.66s. New prepare profile: `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-prepare-profile.json`; raw France generated `The capital of France is Paris`, passed 1,920/1,920 exact slots, and measured about 0.009s fused-call prep against about 6.65s native kernel time, so the current fused-layer bottleneck is not pointer-array setup. Current same-code comparison: `docs/plans/qwen3.6-runtime-smoke-native-q4-vs-moe-layer-current-compare.json`; per-expert native q4 was about 12.38s wall / 7.66s kernel and native MoE-layer was about 12.59s wall / 7.84s kernel, both exact. Accum-down kernel cleanup: `docs/plans/qwen3.6-runtime-smoke-native-moe-layer-accumdown-compare.json`; direct weighted accumulation generated the same `The capital of France is Paris`, passed 1,920/1,920 exact slots, and improved the single-run fused smoke from about 12.59s to 10.31s wall. Longer 8-token check: `docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-vs-moe-layer-accumdown-compare.json`; exact tokens matched, but per-expert native q4 was faster at about 18.61s wall / 9.50s kernel versus fused accum-down at about 20.03s wall / 11.57s kernel. Keep `--native-moe-layer` experimental and off by default.
- first-token route-overlap summary: `docs/plans/qwen3.6-first-token-route-overlap-lowbitlinear1428.json`; the seven-prompt exact first-token run selected 1,664 unique layer/expert slots across 2,240 total selected slots, with only 5 slots shared by all prompts. This reinforces prompt-local routing and does not approve global pruning.
- first-token shared-slot matrix card: `docs/plans/qwen3.6-first-token-shared-slot-route-matrix-card.json`; the 5 slots shared by all seven first-token prompts are useful exact-cache anchors, but their q4 matrices remain dense-looking and low-rank energy is weak, so all remain `compression_approved=false`.
- first-token shared-slot cache action: `docs/plans/qwen3.6-first-token-shared-slot-cache-action-card.json`; all 5 shared slots are already packed-resident in the current K192 scaffold, so no source fallback prefetch is needed for them. Runtime action is protect packed exact when selected.
- first-token K192 coverage: `docs/plans/qwen3.6-first-token-k192-coverage-lowbitlinear1428.json`; across seven first-token prompts, K192 covers 1,930 of 2,240 selected slots and about 87.3% of route mass. The remaining exact source-fallback union is 271 slots, about 457.3 MiB of q4 payload, so K192 is a useful resident scaffold but not a closed route set.
- first-token top K192 source-fallback card: `docs/plans/qwen3.6-first-token-source-fallback-top10-route-matrix-card.json`; the top 10 K192-missing first-token slots by route mass account for about 4.16 summed fallback route mass and only 16.875 MiB of exact q4 payload if cached once. They are exact source-fallback/cache-extension targets only: policy check allows no pruning, q4 entropy remains high for most projections, rank-128/rank-256 capture is weak, and any block-sparse signal remains a future teacher-gated probe.
- exact hot-missing pack plan: `tools/qwen_build_exact_hotspot_pack_plan.py` converts an existing hotspot profile into a merged resident-pack plan without extracting tensors. The first plan, `docs/plans/qwen3.6-runtime-hot-missing-k192-plus256-plan.json`, uses `docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json` and adds 151 exact K192-missing slots to the K192 scaffold, about 254.8 MiB of extra q4 payload. This is an exact cache-extension plan only, not compression; extraction is still explicit through `tools/qwen_mlx_extract_routed_pack.py` if disk/runtime testing is worth it.
- exact hot-missing extension pack: `docs/plans/qwen3.6-runtime-hot-missing-extension256-plan.json` is the extension-only form of the same 151-slot plan; extracted pack `generated_packs/qwen3.6-runtime-hot-missing-extension256-routed` is about 295 MiB on disk. `tools/qwen_sparse_cached_generate.py --extension-pack generated_packs/qwen3.6-runtime-hot-missing-extension256-routed` checks this exact pack before source fallback. Extension shards now lazy-open only on actual extension hits. Current lazy-open 32-token summary: `docs/plans/qwen3.6-extension-pack-32tok-lazyopen-cross-prompt-summary.json`; across raw France, raw fox, raw arithmetic, and tool JSON, all tokens matched exactly, all selected experts executed exactly, missing/skipped experts stayed zero, total source fallback slots fell from 7,679 to 5,561, and aggregate wall time improved from about 239.35s baseline to 228.10s with the extension pack. Slot-use summary: `docs/plans/qwen3.6-extension-pack-lazyopen-slot-use-summary.json`; 138/151 extension slots appear in visible generated-state routes, with raw France and tool JSON accounting for most hits while raw fox and arithmetic remain low-hit. Profile gate: `docs/plans/qwen3.6-extension-pack-profile-gate.json`; enable the extension pack only for measured profiles with at least 30% extension-hit rate over baseline source-fallback slots, currently raw France and tool JSON. `tools/qwen_sparse_cached_generate.py --auto-extension-profile-gate` applies that gate at runtime by exact prompt match; unknown prompts default to no extension pack. Expected 32-token auto-gate aggregate: `docs/plans/qwen3.6-extension-pack-auto-profile-gate-32tok-expected-summary.json`; it uses extension for France/tool JSON and no extension for fox/arithmetic, preserving all baseline tokens and improving aggregate wall from about 239.35s to 224.48s. Benchmark smoke `docs/plans/qwen3.6-extension-pack-auto-profile-gate-2prompt-1tok-benchmark-smoke.json` verifies benchmark rows expose both selector branches. This remains exact runtime caching, not compression.
- raw-France 32-token exact runtime: `docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-lowbitlinear1428.json`; with exact top-8 fallback, native q4 experts, and the 1428 MiB native-lowbit cache, the run generated ` Paris, a city renowned for its iconic landmarks such as the Eiffel Tower, the Louvre Museum, and the Notre-Dame Cathedral. Paris is also famous`, stayed under 8 GiB at 2,817,589,248 bytes RSS, and ran 32 tokens in about 60.04s. It executed 11,840 selected experts exactly with zero missing experts. Route-hotspot summary: `docs/plans/qwen3.6-raw-france-32tok-route-hotspots-lowbitlinear1428.json`.
- raw-France 32-token exact source-cache compare: `docs/plans/qwen3.6-raw-france-32tok-cache-policy-compare.json`; no source-cache ran in about 60.04s, 256 MiB exact LRU ran in about 56.06s, 512 MiB exact LRU ran in about 54.02s, and profile-gated 512 MiB pinned prefetch ran in about 47.96s. All rows preserved the same 32 generated tokens, executed all 11,840 selected routed expert slots exactly, and stayed under 8 GiB. This is exact cache scheduling, not compression.
- raw-fox 32-token exact runtime: `docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-lowbitlinear1428.json`; the same exact native-lowbit path generated the repeated sequence ` jumps over the lazy dog.\nThe quick brown fox...`, stayed under 8 GiB at 2,828,533,760 bytes RSS, and ran 32 tokens in about 50.90s. Route-hotspot summary: `docs/plans/qwen3.6-raw-fox-32tok-route-hotspots-lowbitlinear1428.json`; France-vs-fox route comparison: `docs/plans/qwen3.6-raw-france-fox-32tok-route-compare-lowbitlinear1428.json`.
- raw-fox 32-token exact source-cache compare: `docs/plans/qwen3.6-raw-fox-32tok-cache-policy-compare.json`; no source-cache ran in about 50.90s, 256 MiB exact LRU ran in about 54.89s, 512 MiB exact LRU ran in about 47.77s, and profile-gated 512 MiB pinned prefetch ran in about 50.39s. All rows preserved the same 32 generated tokens, executed all 11,520 selected routed expert slots exactly, and stayed under 8 GiB. Plain 512 MiB LRU beat the older profile-prefetch row on this prompt, so prefetch remains profile-gated rather than default.
- raw-arithmetic 32-token exact runtime: `docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-lowbitlinear1428.json`; the exact native-lowbit path preserves the known weak local source output `5 is a famous example...`, stayed under 8 GiB at 2,819,866,624 bytes RSS, and ran 32 tokens in about 56.78s. Route-hotspot summary: `docs/plans/qwen3.6-raw-arithmetic-32tok-route-hotspots-lowbitlinear1428.json`; raw3 route comparison: `docs/plans/qwen3.6-raw3-32tok-route-compare-lowbitlinear1428.json`.
- raw-arithmetic 32-token exact source-cache compare: `docs/plans/qwen3.6-raw-arithmetic-32tok-cache-policy-compare.json`; no source-cache ran in about 56.78s, 256 MiB exact LRU ran in about 58.47s, 512 MiB exact LRU ran in about 52.81s, and profile-gated 512 MiB pinned prefetch ran in about 54.09s. All rows preserved the known weak local output, executed all 12,160 selected routed expert slots exactly, and stayed under 8 GiB. This remains a source-quality control until the trusted teacher gate is solved.
- tool-style 32-token exact runtime: `docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-lowbitlinear1428.json`; the raw prompt `Return only valid JSON...` entered thinking text (`<think>...`) rather than valid JSON, but the exact runtime stayed under 8 GiB at 2,832,957,440 bytes RSS and executed all 15,040 selected experts with zero missing experts. Route-hotspot summary: `docs/plans/qwen3.6-tool-json-32tok-route-hotspots-lowbitlinear1428.json`; raw3+tool route comparison: `docs/plans/qwen3.6-raw3-tool-json-32tok-route-compare-lowbitlinear1428.json`.
- tool-style 32-token exact source-cache compare: `docs/plans/qwen3.6-tool-json-32tok-cache-policy-compare.json`; no source-cache ran in about 71.64s, 256 MiB exact LRU ran in about 69.55s, 512 MiB exact LRU ran in about 65.48s, and profile-gated 512 MiB pinned prefetch ran in about 66.19s. All rows preserved the thinking-text output exactly, executed all 15,040 selected routed expert slots exactly, and stayed under 8 GiB. The raw prompt still enters thinking text rather than valid JSON, so this remains local runtime evidence, not source-quality proof.
- chat-France instruction exact source-cache compare: `docs/plans/qwen3.6-chat-france-no-thinking-32tok-cache-policy-compare.json`; no source-cache ran in about 30.64s, 256 MiB exact LRU ran in about 26.02s, 512 MiB exact LRU ran in about 25.66s, and profile-prefetch512 ran in about 30.38s using `docs/plans/qwen3.6-chat-france-no-thinking-32tok-route-hotspots-lowbitlinear1428.json`. All rows stopped on EOS after 7 generated tokens, preserved the same `Paris` trajectory, executed all 6,080 selected routed expert slots exactly, and stayed under 8 GiB.
- coding-completion exact source-cache compare: `docs/plans/qwen3.6-coding-completion-32tok-cache-policy-compare.json`; no source-cache ran in about 73.26s, 256 MiB exact LRU ran in about 69.12s, 512 MiB exact LRU ran in about 66.21s, and profile-prefetch512 ran in about 71.90s using `docs/plans/qwen3.6-coding-completion-32tok-route-hotspots-lowbitlinear1428.json`. All rows preserved the same add/subtract/multiply/divide trajectory, executed all 13,120 selected routed expert slots exactly, and stayed under 8 GiB.
- unknown-prose exact source-cache compare: `docs/plans/qwen3.6-unknown-prose-32tok-cache-policy-compare.json`; no source-cache ran in about 59.43s, 256 MiB exact LRU ran in about 51.22s, 512 MiB exact LRU ran in about 52.59s, and profile-prefetch512 ran in about 53.61s using `docs/plans/qwen3.6-unknown-prose-32tok-route-hotspots-lowbitlinear1428.json`. All rows preserved the same story trajectory, executed all 11,520 selected routed expert slots exactly, and stayed under 8 GiB.
- packed q4 cache control: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedcache3072.json`; with `--q4-cache-packed-experts --packed-q4-cache-mb 3072`, exact output and slot counts were preserved, but wall time rose to about 27.58s and RSS rose to 2,191,474,688 bytes. It reduced packed payload loads from 1,585 to 1,036 but is not the default for this one-token smoke.
- per-layer packed q4 cache control: `docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedlayer2048.json`; with `--q4-cache-packed-experts --packed-q4-layer-cache-mb 2048`, exact output and slot counts were preserved, but wall time was about 25.85s and RSS rose to 2,424,242,176 bytes. It is also not the default for this one-token smoke.
- raw-France layer-35 expert-152 source ablation: `docs/plans/qwen3.6-raw-france-layer35-expert152-source-ablation-compare.json`
- raw-France top missing top-1 source ablations: `docs/plans/qwen3.6-raw-france-top-missing-top1-source-ablation-summary.json`
- arithmetic source-quality control: `docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json`
- prompted source-q4 greedy decode: `docs/plans/qwen3.6-prompted-q4-generate-raw-france-3tok.json`

Static K pack generation is frozen. The K192 rolling pack remains useful as a
local test scaffold, but it is not a compression result. Do not build K224,
K256, or more static variants until the official teacher gate passes.
The freeze-gate audit lists which tools are blocked and which exact-mechanics
checks remain allowed while the trusted teacher is missing.

Current local labels:

- `LOCAL_SOURCE_OK_UNTRUSTED`
- `SPARSE_OK_AGAINST_LOCAL_SOURCE`

`LOCAL_SOURCE_OK_UNTRUSTED` means the plain-RMSNorm local source path is coherent enough for local sparse-fidelity tests, but it is not yet accepted as the model teacher until the official golden dump matches it.

The old HF-offset path is still preserved separately in `docs/plans/qwen3.6-current-source-status.json` and remains `BROKEN_SOURCE` / `SPARSE_OK_BUT_SOURCE_BAD`.

## Hard Acceptance Order

Do not resume compression experiments until these pass in order:

1. `trusted_teacher_logits` are sane on the golden prompt set.
2. `source_top8_logits` match the trusted teacher.
3. `sparse_prompt_exact_logits` match source-top8 exactly enough to pass gates.
4. `compressed_candidate_logits` match source-top8 under the same gates.

Current state:

- trusted teacher: missing locally (`golden/qwen3.6-official` is absent)
- golden sanity: missing locally (`docs/plans/qwen3.6-golden-sanity.json` is absent)
- official cache parity: missing locally (`docs/plans/qwen3.6-official-cache-parity.json` is absent)
- local source-top8: coherent but untrusted
- exact sparse: passes against local source only
- compressed candidate: not accepted
- status gate: `WAITING_FOR_GOLDEN_TEACHER`, `compression_allowed=false`

The generated `compression_gate` opens only after golden sanity passes,
source-vs-golden passes, official cache parity passes, and the exact
sparse-fidelity artifact passes. If any teacher artifact is missing or failed,
the gate remains closed. If teacher checks pass but exact sparse fidelity fails,
the status becomes `SOURCE_OK_SPARSE_FAIL` and compression remains frozen.
Golden sanity and source-vs-golden artifacts must both match the selected
`--local-dir` and `--golden-dir`; stale artifacts from another snapshot cannot
open the gate. They must also cover the full 10-case golden prompt set; partial
teacher or comparison dumps stay frozen.
Official cache parity must also report the expected golden prompt-ID directory,
`case_index: "all"`, `case_count: 10`, and 10 passing embedded case rows
indexed 0 through 9; single-prompt, duplicated, truncated, failing, or stale
parity artifacts cannot open the gate.

Retained routed mass is now only a diagnostic. Acceptance uses top-token match,
target-rank regression, top-20 overlap, top-256 JS/KL, final-hidden drift, route
overlap, and generation-prefix parity.

Use this as a cheap fail-fast guard before any compression or new static-pack
job:

```bash
python3 tools/qwen_current_status.py --enforce-compression-gate
```

The no-arg status defaults now point at the current plain-RMSNorm exact sparse
path. The fully explicit equivalent is:

```bash
python3 tools/qwen_current_circuit_ledger.py \
  --out docs/plans/qwen3.6-current-circuit-ledger.json

python3 tools/qwen_current_status.py \
  --fidelity docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json \
  --policy '' \
  --local-source-untrusted \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --golden-sanity docs/plans/qwen3.6-golden-sanity.json \
  --official-cache-parity docs/plans/qwen3.6-official-cache-parity.json \
  --arithmetic-source-quality docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json \
  --circuit-ledger docs/plans/qwen3.6-current-circuit-ledger.json \
  --prompt-behavior-readout docs/plans/qwen3.6-prompt-behavior-current.json \
  --block-sparse-probe-plan docs/plans/qwen3.6-block-sparse-probe-plan.json \
  --block-sparse-dryrun-estimate docs/plans/qwen3.6-block-sparse-dryrun-estimate.json \
  --q4-native-stage-probe docs/plans/qwen3.6-q4-native-stage-probe-summary.json \
  --extension-profile-gate docs/plans/qwen3.6-extension-pack-profile-gate.json \
  --benchmark-prompts docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl \
  --benchmark-auto-gate-summary docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json \
  --route-overlap docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json \
  --enforce-compression-gate
```

It must exit 0 before compression work resumes. Current exit status is 1 because
the trusted golden teacher is missing.

`tools/qwen_mlx_extract_routed_pack.py` also checks this gate before creating a
new routed pack. The only bypass is `--allow-untrusted-local-mechanics`, for
explicit local debugging artifacts that must not be described as compression.

`tools/qwen_sparse_fidelity_check.py` also checks this gate for compression-like
checks: finite prompt caches, missing-expert dropping, or `--missing-min-weight`
above zero. Exact source-fallback checks remain available for local mechanics.
The bypass is `--allow-untrusted-compression`.

`tools/qwen_layer3_logits_probe.py` and `tools/qwen_sparse_cached_generate.py`
use the same gate for direct compression-like probes. Exact source-top8 or
exact source-fallback mechanics remain available; approximation needs a trusted
teacher or the explicit `--allow-untrusted-compression` bypass.
Source-drop flags in `tools/qwen_layer3_logits_probe.py` are interpretability
ablations only; their JSON now reports `source_ablation=true` and must not be
used as runtime/compression evidence.
`tools/qwen_layer3_logits_probe.py --source-lowrank-last-token-expert L:E:R`
is an untrusted local approximation probe. It is compression-like, so it is
blocked by the trusted-teacher gate unless `--allow-untrusted-compression` is
set. The first saved probe,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r256.json`, keeps
`Paris` top-1 for layer 39 expert 110 at rank 256 but still moves the score and
does not approve low-rank compression. The cheaper rank-128 probe,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r128.json`, also
keeps `Paris` top-1 but with larger contribution drift, so it stays in the same
gated local-evidence bucket. The rank-64 lower bound,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r64.json`, still
keeps `Paris` top-1 on this prompt, but its contribution drift is larger again;
it is a candidate datapoint only. The rank-32 floor,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r32.json`, also
keeps `Paris` top-1 but is much closer to a full drop, so it should be treated
as a measured lower bound rather than a viable default. The rank-16 point,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r16.json`, still
keeps `Paris` top-1 while showing larger contribution drift and non-monotonic
score behavior; it is a floor datapoint, not a compression policy. The compact
rank-ladder summary is
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-rank-ladder-summary.json`.

`tools/qwen_sparse_decode_cache_parity.py` uses the same gate when selected
routed experts would be dropped. Exact `--load-missing-experts` parity remains
available for local mechanics.

`tools/qwen_sparse_prefix_trace.py` uses the same rule for direct prefix traces:
exact source fallback is allowed, while dropped/approximate experts require the
trusted-teacher gate or `--allow-untrusted-compression`.

`tools/qwen_sparse_prefix_route_plan.py` and
`tools/qwen_prompt_plan_repair.py` are also frozen by the same gate because they
produce compression candidate keep sets from sparse/approximate routes.

Static K plan builders are frozen too: `tools/qwen_mlx_seed_plan.py`,
`tools/qwen_prompt_route_plan.py`, and `tools/qwen_true_prefix_route_plan.py`.
They produce fixed keep sets and must wait for the trusted-teacher gate.

`tools/qwen_decode_cache_estimate.py` remains available for exact cache-growth
analysis. Its `--missing-min-weight` skip estimates are compression-like and
require the trusted-teacher gate or `--allow-untrusted-compression`.

Current exact sparse smoke, with no resident q4 cache and no dropped routed
experts:

```bash
python3 tools/qwen_sparse_cached_generate.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompt 'The capital of France is' \
  --generate 1 \
  --q4-cache-mb 0 \
  --max-rss-gb 8 \
  --load-missing-experts \
  --direct-q4-experts \
  --native-q4-experts \
  --out docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-smoke.json
```

This generated ` Paris`, peaked at 1,430,503,424 bytes RSS, and stayed
`compression_candidate=false`. It is exact local mechanics evidence only.

The matching first-token route profile
`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-profile.json` shows
the ` Paris` decision used 8 routed experts in every layer. Mean effective
routed mass was about 6.88 experts/layer, mean route entropy was about 2.00,
and the K192 scaffold covered 253 of 320 selected layer/expert slots. The other
67 slots were exact source-q4 fallback, about 113.06 MiB. Highest missing-mass
layers were 35, 30, 9, 10, and 36.

The matching fallback budget artifact
`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-hotspots.json` shows
that a 64 MiB exact source tier would cover 37 of the 67 missing slots and about
67.7% of missing route mass for that first token. A 128 MiB tier covers all 67
missing slots, about 113.06 MiB q4. This is cache sizing only, not pruning.

The 128 MiB exact source-cache smoke
`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-prefetch-compare.json`
preserved the same ` Paris` token and stayed under the RAM cap at
1,555,103,744 bytes RSS. The profiled 67 slots were already resident after
prompt prefill and were pinned; generated-token feedback still loaded 28 other
exact slots. This confirms cache mechanics, not compression.

The plain-LRU control
`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-policy-compare.json`
compares no-cache, 128 MiB LRU, and 128 MiB pinned-prefetch. All three preserve
the same ` Paris` token under 8 GiB. Plain LRU and pinned-prefetch have the same
216 misses, 141 evictions, and 28 generated-feedback exact source loads. For
this one-token path, plain exact LRU is enough; profile pinning is not a default.

The source ablation
`docs/plans/qwen3.6-raw-france-layer35-expert152-source-ablation-compare.json`
drops only the last-token layer 35 expert 152 contribution. It lowers the
` Paris` score by about 0.324 while ` Paris` remains rank 1. Treat this as
answer-circuit evidence only; it does not make the expert safe to drop.

The aggregate source-ablation sweep
`docs/plans/qwen3.6-raw-france-top-missing-top1-source-ablation-summary.json`
checks the five strongest K192-missing top-1 route slots for the same first
token. All one-at-a-time drops preserve ` Paris` at rank 1. Their ` Paris`
score deltas are mixed: layer 35 expert 152 lowers it by about 0.324, layer 36
expert 49 lowers it by about 0.059, while layer 4 expert 12, layer 30 expert
235, and layer 7 expert 94 slightly raise it. These are circuit probes and
cache-priority leads only, not accepted pruning evidence.

## Runtime Direction

The main sparse path is prompt-local exact routing plus on-demand exact expert
loading:

- prompt prefill may replay stored exact top-8 expert ids and router weights
- decode computes online top-8 routes
- selected top-8 experts are never dropped in exact mode
- missing selected experts are streamed exactly from the source checkpoint
- small exact q4 caches are allowed to trade disk I/O for memory, but eviction is
  not compression

Approximate expert skipping, block-sparse kernels, low-rank cold experts, and
packed-cache residency policies stay behind the trusted-teacher/cache-parity
gate.

Sparse runtime entrypoints with explicit resident Q4 cache knobs now default to
`--max-resident-cache-gb 8`. This is a preflight guard for configured cache
budgets, not a full RSS bound for mmap or OS page-cache behavior. Entry points
that report peak RSS also default to `--max-rss-gb 8` and mark failure if the
measured process peak exceeds that cap.

Current manual source-q4 greedy decode:

```bash
python3 tools/qwen_prompted_q4_smoke.py \
  --post-mixer \
  --layers 40 \
  --last-tokens 64 \
  --rmsnorm-mode plain \
  --logits-topk 20 \
  --chunk-rows 8192 \
  --generate 3 \
  --out docs/plans/qwen3.6-prompted-q4-generate-raw-france-3tok.json
```

Recorded result:

- prompt: `The capital of France is`
- generated tokens: ` Paris`, `,`, ` a`
- output: `The capital of France is Paris, a`
- layers: 0-39
- input mode: `layers0_39_post_mixer`
- RMSNorm mode: `plain`
- max per-forward source-q4 bytes loaded: 2,417,098,752
- total source-q4 bytes streamed across 3 recomputes: 6,547,046,400
- chunked `lm_head` per step: top tokens ` Paris`, `,`, ` a`
- top-20 token policy: 0 special/control tokens in `docs/plans/qwen3.6-prompted-q4-logits-plain-policy.json`
- max RSS: 1,672,298,496 bytes
- status: passed under the 8 GiB cap
- caveat: recomputes the full prompt per token; not trusted until compared against official/native wrapper logits

Current cached exact-sparse greedy decode:

```bash
python3 tools/qwen_sparse_cached_generate.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompt 'The capital of France is' \
  --generate 8 \
  --last-tokens 64 \
  --layers 40 \
  --router-topk 8 \
  --logits-topk 20 \
  --chunk-rows 8192 \
  --rmsnorm-mode plain \
  --q4-cache-mb 0 \
  --max-resident-cache-gb 8 \
  --max-rss-gb 8 \
  --load-missing-experts \
  --direct-q4-experts \
  --out docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-directq4-q4cache0-current.json
```

Recorded result:

- output: `The capital of France is Paris, a city renowned for its iconic`
- generated tokens: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- comparison artifact: `docs/plans/qwen3.6-cached-current-france-8tok-compare.json`
- first 3 cached tokens match current recompute exactly
- all 8 cached tokens match the historical exact 8-token output
- cached wall time: 55.830 s
- max RSS: 1,795,096,576 bytes
- resident q4 cache: disabled
- cache-growth estimate: `docs/plans/qwen3.6-cached-current-france-8tok-cache-estimate.json`
- route-hotspot summary: `docs/plans/qwen3.6-raw-france-current-8tok-route-hotspots.json`
- decode beyond the K192 resident scaffold required 241 new exact q4 expert slots, 426,442,752 bytes total, with 0 skipped missing slots
- cumulative new slots by generated step: 67, 95, 128, 154, 178, 204, 221, 241
- highest missing-slot pressure: layer 28 with 11 slots; highest missing route-weight pressure: layer 35
- generated-token feedback used 2,560 routed calls over 1,264 unique layer/expert slots; K192 covered 1,023 of them and missed 241
- a 256 MiB source tier would cover 151 missing slots, about 90.5% of missing route mass and 100% of missing top-1 route uses for this trace
- 256 MiB q4 source-cache baseline: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-current.json`
- 256 MiB eager prefetch smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch-current.json`
- prefetch comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch256-compare.json`; tokens match, but eager same-LRU prefetch increased misses and evictions, so it is not a default policy
- pinned 256 MiB prefetch smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch-pin-current.json`
- pinned comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch256-pin-compare.json`; tokens match, misses/evictions improve versus no-prefetch, but pinning all 151 slots fills the cache and skips later insertions
- pinned 64 MiB hot-tier smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch64-pin-current.json`
- pinned 64 MiB comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch64-pin-compare.json`; tokens match and hits improve, but misses/evictions stay the same as no-prefetch
- pinned 128 MiB hot-tier smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch128-pin-current.json`
- pinned 128 MiB comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch128-pin-compare.json`; tokens match, misses/evictions improve, and no later insertions are skipped
- pinned 192 MiB hot-tier smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch192-pin-current.json`
- pinned 192 MiB comparison: `docs/plans/qwen3.6-raw-france-current-8tok-prefetch192-pin-compare.json`; tokens match, misses/evictions improve the most among non-saturating pinned tiers, and no later insertions are skipped
- native q4 pinned192 smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-nativeq4-q4cache256-prefetch192-pin-current.json`
- native q4 pinned192 comparison: `docs/plans/qwen3.6-raw-france-current-8tok-nativeq4-compare.json`; tokens match the pinned192 baseline exactly, wall time improves from 54.80 s to 51.18 s, peak RSS stays under 8 GiB and decreases from 1,847,083,008 bytes to 1,701,216,256 bytes in this run, and q4 cache counters stay unchanged at 660 hits / 341 misses / 190 evictions
- compact cache-policy summary: `docs/plans/qwen3.6-raw-france-current-cache-policy-summary.json`; recommends `pinned192` as the current exact-cache policy for this trace
- raw-fox 8-token exact-cache baseline: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-q4cache256-current.json`
- raw-fox pinned192 exact-cache smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-q4cache256-prefetch192-pin-current.json`
- raw-fox policy summary: `docs/plans/qwen3.6-raw-fox-current-cache-policy-summary.json`; pinned192 preserves tokens and improves hits, misses, evictions, and wall time on the second raw prompt
- native q4 raw-fox pinned192 smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-nativeq4-q4cache256-prefetch192-pin-current.json`
- native q4 raw-fox comparison: `docs/plans/qwen3.6-raw-fox-current-8tok-nativeq4-compare.json`; tokens match the pinned192 baseline exactly, wall time moves from 45.60 s to 46.40 s, peak RSS stays under 8 GiB and decreases from 1,779,073,024 bytes to 1,748,238,336 bytes in this run, and q4 cache counters stay unchanged at 252 hits / 184 misses / 33 evictions
- raw-arithmetic 8-token exact-cache baseline: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-q4cache256-current.json`
- raw-arithmetic pinned192 exact-cache smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-q4cache256-prefetch192-pin-current.json`
- raw-arithmetic policy summary: `docs/plans/qwen3.6-raw-arithmetic-current-cache-policy-summary.json`; pinned192 preserves tokens but worsens misses, evictions, and wall time, so exact-cache prefetch must be prompt/profile-gated
- native q4 raw-arithmetic no-prefetch smoke: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-nativeq4-q4cache256-current.json`
- native q4 raw-arithmetic comparison: `docs/plans/qwen3.6-raw-arithmetic-current-8tok-nativeq4-compare.json`; tokens match the no-prefetch baseline exactly, wall time improves from 57.83 s to 51.72 s, peak RSS stays under 8 GiB and decreases from 2,019,508,224 bytes to 1,744,535,552 bytes in this run, and q4 cache counters stay unchanged at 315 hits / 282 misses / 131 evictions
- native q4 cross-prompt runtime summary: `docs/plans/qwen3.6-nativeq4-cross-prompt-runtime-summary.json`; raw France, raw fox, and raw arithmetic all preserve exact tokens and unchanged cache counters, with total wall time moving from 158.23 s to 149.30 s and total peak-RSS delta of -451,674,112 bytes across the three runs
- native q4 route-firing summary: `docs/plans/qwen3.6-nativeq4-route-firing-summary.json`; each 8-token prompt touches about 1,260 unique layer/expert slots, the three-prompt union has 2,834 slots, only 170 slots are shared by all three prompts, and mean per-layer top-1 route stability is 0.375-0.444
- native q4 hot expert firing summary: `docs/plans/qwen3.6-nativeq4-hot-expert-firing-summary.json`; 50% route mass needs 203-208 slots per prompt, 95% route mass needs 1,028-1,031 slots, only 170 of 2,834 global unique slots appear in all three prompts, and the top route-mass slot differs across the three prompts
- native q4 exact cache budget ladder: `docs/plans/qwen3.6-nativeq4-exact-cache-budget-ladder.json`; with 1,769,472 bytes per q4 routed layer/expert slot, 95% observed route mass costs about 1.69-1.70 GiB per 8-token raw prompt, the full observed active set costs about 2.08 GiB per prompt, and the three-prompt union costs about 4.67 GiB
- native q4 mixed raw+structured route working set: `docs/plans/qwen3.6-nativeq4-mixed-prompt-route-working-set-summary.json`; the three raw traces plus the structured no-thinking tool JSON trace use 11,520 selected top-8 slots over 3,788 unique layer/expert slots, the exact q4 union costs about 6.24 GiB, only 62 slots appear in all four cases, and K192 misses 708 union slots / about 1.17 GiB exact fallback
- raw-arithmetic source-quality summary: `docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json`; no-cache exact streaming and exact-cache replay both preserve the local wrong greedy trajectory where `5` beats `4` by about 0.264 logit, so this is a local source/teacher control prompt and not compression evidence
- cross-prompt exact-cache policy summary: `docs/plans/qwen3.6-cross-prompt-exact-cache-policy-summary.json`; known prompt table uses pinned192 for France/fox, no-prefetch for arithmetic, and defaults unknown prompts to plain exact LRU
- cache-policy selector: `tools/qwen_cache_policy_select.py`; reads the cross-prompt summary and emits generator args for known prompts, falling back to plain exact LRU for unknown prompts
- cached generator auto-policy summary: `docs/plans/qwen3.6-auto-cache-policy-smoke-summary.json`; known prompts select `pinned192`, `fox_pinned192`, and `arithmetic_no_prefetch`, while unknown prompts fall back to `no_prefetch_plain_exact_lru`
- cached generator auto-policy smokes: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-1tok-auto-policy-smoke.json` selected `pinned192`, generated `The capital of France is Paris`, and stayed under 8 GiB at 1,661,386,752 bytes RSS; `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-1tok-auto-policy-smoke.json` selected `fox_pinned192`, generated `The quick brown fox jumps`, and stayed under 8 GiB at 1,969,602,560 bytes RSS; `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-1tok-auto-policy-smoke.json` selected `arithmetic_no_prefetch`, generated `2 + 2 = 5`, and stayed under 8 GiB at 1,999,257,600 bytes RSS; `docs/plans/qwen3.6-sparse-cached-greedy-unknown-once-1tok-auto-policy-smoke.json` selected `no_prefetch_plain_exact_lru`, generated `Once upon a time,`, and stayed under 8 GiB at 1,869,512,704 bytes RSS; all four include `q4_cache_phases` telemetry
- first-token route contrast: `docs/plans/qwen3.6-auto-policy-first-token-route-contrast.json`; for the last prompt-token route, 946 layer/expert slots appeared in only one prompt and only 10 appeared in all four, so prompt-local routing is the default assumption
- first-token K192 coverage: `docs/plans/qwen3.6-auto-policy-first-token-k192-coverage.json`; K192 covers 923 of 1,088 union selected slots, leaving 165 exact q4 fallback slots, about 278.4 MiB if cached once
- tool-backed first-token hotspots: `docs/plans/qwen3.6-auto-policy-first-token-route-hotspots-tool.json`; regenerated by `tools/qwen_route_hotspots.py` and matches the K192 coverage and fallback budget numbers
- first-token K192 gap budget: `docs/plans/qwen3.6-auto-policy-first-token-k192-gap-budget.json`; 64 MiB covers all 18 missing top-1 route uses, while 256 MiB covers 151 of 165 missing slots and about 96.3% of missing route weight
- unknown first-gap64 exact-cache compare: `docs/plans/qwen3.6-unknown-once-firstgap64-cache-compare.json`; preserves `Once upon a time,`, but phase counters show the +31 q4 misses happen during prefetch and generated-token feedback misses are unchanged, so it is not a default policy
- selector smoke: `docs/plans/qwen3.6-cache-policy-selector-smoke.json`
- selector parser smoke: `docs/plans/qwen3.6-cache-policy-selector-parser-smoke.json`
- runtime timing smoke: `docs/plans/qwen3.6-runtime-profile-raw-france-1tok-smoke.json`; `tools/qwen_sparse_cached_generate.py --profile-timing` generated `The capital of France is Paris` with `pinned192`, stayed under 8 GiB at 1,689,976,832 bytes RSS, and took 27.54 s wall time. Nested timing sections show prefill 22.42 s, generated-token feedback 3.45 s, sparse MoE 16.91 s, linear mixers 7.08 s, full-attention mixers 1.86 s, lm_head logits 0.87 s, and q4 prefetch 0.55 s. The q4 source cache loaded 396,361,728 bytes total, including 72,548,352 bytes during prefetch and 21,233,664 bytes during generated-token feedback. This is runtime profiling only; it keeps the compression gate closed and points speed work toward native fused q4 expert kernels.
- q4 expert stage profile: `docs/plans/qwen3.6-q4-expert-stage-profile-layer30-expert160-batch1.json`; the existing `tools/qwen_q4_matvec_probe.py` now reports dequant-only, direct gate/up/down q4 projection timings, and 8 GiB RSS status. For layer 30 expert 160, q4 payload is 1,769,472 bytes versus 12,582,912 bytes dequantized; the 50-iteration batch-1 profile stayed under 8 GiB at 285,016,064 bytes RSS. Dense matvec after dequantization took about 0.054 ms per expert call, dequant-each-call about 2.10 ms, and Python direct-q4 about 1.58 ms. Direct q4 remained numerically close to dense with max abs diff about 7.45e-8 and rel L2 about 5.05e-7. Gate, up, and down direct q4 projections were each about 0.49 ms, so the immediate speed target is fused/native q4 projection work, not another cache policy.
- native C q4 projection microprobe: `docs/plans/qwen3.6-q4-expert-native-c-stage-profile-layer30-expert160-batch1.json`; `tools/qwen_q4_matvec_probe.py --native-c` compiles a temporary C q4 matvec for batch-1 projections. It stayed under 8 GiB at 284,442,624 bytes RSS. Native gate+up+down projection sum was about 0.513 ms per expert call versus about 1.54 ms for the Python/Torch direct-q4 stage timing in the same run, about 3.0x faster. Native output matched Python direct q4 closely with max abs diff about 1.01e-7 and rel L2 about 6.22e-7. This is a probe only; sparse generation is not yet wired to it.
- fused native C expert microprobes: `docs/plans/qwen3.6-q4-expert-native-c-fused-profile-layer30-expert160-batch1.json`, `docs/plans/qwen3.6-q4-expert-native-c-fused-profile-layer35-expert152-batch1.json`, and `docs/plans/qwen3.6-q4-native-c-cross-expert-summary.json`; the same `--native-c` path now times one full native expert call for `down(silu(gate(x)) * up(x))`. Both sampled experts stayed under 8 GiB at about 286 MB RSS. Layer 30 expert 160 was about 3.43x faster than Python direct-q4 with rel L2 about 6.07e-7; layer 35 expert 152 was about 3.15x faster with rel L2 about 8.82e-7. This supports native fused q4 as the speed path already used through `--native-q4-experts`; it is not compression or teacher evidence.
- native q4 runtime call counters: `tools/qwen_sparse_prefix_trace.py` now reports `q4_cache.native_q4.expert_calls`, `fused_expert_calls`, `fallback_expert_calls`, and `python_expert_calls`. The guarded artifact `docs/plans/qwen3.6-nativeq4-call-counter-raw-france-1tok-rssguard.json` and summary `docs/plans/qwen3.6-nativeq4-runtime-call-counter-summary.json` show exact raw-France one-token generation used native fused q4 for 1,920 of 1,920 q4 expert calls, with zero Python fallbacks, generated `The capital of France is Paris`, and stayed under 8 GiB at 1,594,179,584 bytes RSS. This validates runtime wiring only; the teacher/compression gate remains closed.
- 8-token native q4 runtime counter: `docs/plans/qwen3.6-nativeq4-call-counter-raw-france-8tok-q4cache256-prefetch192-pin-rssguard.json` and `docs/plans/qwen3.6-nativeq4-runtime-call-counter-8tok-summary.json`; exact raw-France generation produced `The capital of France is Paris, a city renowned for its iconic`, stayed under 8 GiB at 2,023,047,168 bytes RSS, and used native fused q4 for 4,160 of 4,160 q4 expert calls. The split was 1,600 prompt-prefill calls, 0 prefetch calls, and 2,560 generated-feedback calls. Final q4 cache state was 151 resident entries / 267,190,272 bytes with 660 hits, 341 misses, and 190 evictions. This proves the longer exact cached path is not silently falling back to Python q4 kernels.
- structured-prompt native q4 runtime counter: `docs/plans/qwen3.6-nativeq4-call-counter-tool-json-no-thinking-12tok-q4cache512-rssguard.json` and `docs/plans/qwen3.6-nativeq4-runtime-call-counter-tool-json-12tok-summary.json`; exact no-thinking tool-JSON generation preserved the 12-token JSON prefix `{\n  "location": "Paris",\n  "`, stayed under 8 GiB at 1,980,088,320 bytes RSS, and used native fused q4 for 15,680 of 15,680 q4 expert calls. The split was 11,840 prompt-prefill calls across 37 prompt tokens, 0 prefetch calls, and 3,840 generated-feedback calls across 12 generated tokens. Final q4 cache state was 303 resident entries / 536,150,016 bytes with 1,390 hits, 735 misses, and 432 evictions.
- cross-prompt native q4 runtime counter: `docs/plans/qwen3.6-nativeq4-runtime-call-counter-cross-prompt-summary.json`; raw-France 8-token plus structured tool-JSON 12-token runs used native fused q4 for 19,840 of 19,840 q4 expert calls with zero Python fallbacks, both under the 8 GiB guard. This is runtime wiring evidence only; it does not open the trusted-teacher or compression gate.
- raw-vs-tool native q4 route overlap: `docs/plans/qwen3.6-nativeq4-raw-vs-tool-route-overlap-summary.json`; raw-France 8-token decode used 1,264 unique layer/expert slots, structured tool-JSON 12-token decode used 1,607, and their union was 2,476. Only 395 slots were shared by both prompts, about 15.95% of the union. The raw-only set had 869 slots and the tool-only set had 1,212. Exact q4 for the union would cost about 4,178 MiB; the shared subset alone costs about 667 MiB. Strong shared slots are exact-cache/prefetch leads, but prompt-exclusive routing dominates enough that fixed global pruning remains unsupported.
- raw-vs-tool layer overlap: `docs/plans/qwen3.6-nativeq4-raw-vs-tool-layer-overlap-summary.json`; overlap is low in every broad block, not just late layers. Early layers 0-7 have about 0.164 Jaccard, middle layers 8-23 about 0.179, and late layers 24-39 about 0.137. The best individual layer is layer 19 at about 0.308 Jaccard; the weakest are layers 28, 37, 34, 39, and 29. Prompt-local exact caching remains the default across the whole model.
- full route timeline and exact source-cache floor: `tools/qwen_sparse_cached_generate.py --record-route-timeline` records every prompt-prefill and generated-feedback route. The raw-France timeline artifact `docs/plans/qwen3.6-nativeq4-route-timeline-raw-france-8tok-q4cache256-prefetch192-pin-rssguard.json` feeds `docs/plans/qwen3.6-nativeq4-raw-france-8tok-source-cache-floor.json`. For `The capital of France is Paris, a city renowned for its iconic`, the full 13-row timeline selected 1,911 unique layer/expert slots, with 326 K192-missing source-fallback slots. Keeping all source fallbacks forever costs about 550.1 MiB, but a first-use-to-last-use no-reload schedule peaks at 117 slots / about 197.4 MiB. Per-token exact staging peaks at 90 slots / about 151.9 MiB and trades memory for reloads. This is exact cache scheduling, not pruning.
- structured route timeline and exact source-cache floor: `docs/plans/qwen3.6-nativeq4-route-timeline-tool-json-no-thinking-12tok-q4cache512-rssguard.json` feeds `docs/plans/qwen3.6-nativeq4-tool-json-12tok-source-cache-floor.json`; the 49-row timeline selected 4,053 unique layer/expert slots, with 642 K192-missing source-fallback slots. Keeping all source fallbacks forever costs about 1,083.4 MiB, while a first-use-to-last-use no-reload schedule peaks at 228 slots / about 384.8 MiB. Per-token exact staging peaks at 88 slots / about 148.5 MiB. The cross-prompt summary `docs/plans/qwen3.6-nativeq4-source-cache-floor-cross-prompt-summary.json` says about 385 MiB covers the measured no-reload source-fallback tier across raw-France and tool-JSON, while about 152 MiB covers per-token exact staging with reloads.
- reusable route-timeline cache-floor tool: `tools/qwen_route_timeline_cache_floor.py`; `docs/plans/qwen3.6-route-timeline-cache-floor-cross-prompt-v3-summary.json` is generated from the raw-France, tool-JSON, raw-fox, and raw-code-add timelines. It reproduces the current measured max source floor of 384.75 MiB, max packed floor of 2,333.8125 MiB, max per-token exact source staging floor of 151.875 MiB, and max retain-forever source fallback cost of 1,083.375 MiB. It emits `source_fallback_schedule` and `packed_schedule` plus per-row source/packed load/evict slots. Current source schedule sizes are 326 raw-France entries, 642 tool-JSON entries, 183 raw-fox entries, and 396 raw-code-add entries; packed schedule sizes are 1,585 raw-France entries, 3,411 tool-JSON entries, 1,613 raw-fox entries, and 1,775 raw-code-add entries. The regenerated default budget table maps raw France and raw fox to source256 + packed1024, raw-code-add to source512 + packed1536, and tool-JSON to source512 + packed2560.
- known-prompt route overlap: `docs/plans/qwen3.6-known-prompt-route-overlap-summary.json` compares the active four auto-schedule traces. Their exact selected union is 5,854 layer/expert slots, about 9,878.625 MiB of q4 payload if retained forever, but only 365 slots / 615.9375 MiB are shared by all four prompts. Source-fallback union is 1,085 slots / 1,830.9375 MiB. This is cache-anchor evidence, not pruning permission.
- known-prompt per-layer route readiness: `docs/plans/qwen3.6-known-prompt-per-layer-route-readiness.json` uses the active four known prompts, excluding arithmetic control. Early layers are the largest exact working sets: layer 1 has 208 selected slots, layer 0 has 207, and layer 2 has 200. Source-fallback pressure is also highest in layers 1, 0, 2, 3, and 4. Mean per-layer shared-all fraction is only about 0.0646, and the simple heuristic marks 25 of 40 layers as requiring prompt-local exact scheduling. No layer currently qualifies as a broad static cache-anchor layer.
- known-prompt route-context cards: `docs/plans/qwen3.6-known-prompt-route-context-cards.json` adds token/phase evidence for the top 8 shared-all slots and top 4 prompt-exclusive slots per known prompt. The strongest shared cards are broad word-route anchors, led by layer 38 expert 209 and layer 21 expert 95. The prompt-exclusive cards separate as expected: code slots fire on `def`/`add`/punctuation contexts, fox slots on generated word continuation, France slots on generated answer continuation, and tool-JSON slots around instruction/punctuation/newline contexts. These are heuristic trace labels only, not causal semantics.
- feedback expert ablation probes: `docs/plans/qwen3.6-feedback-expert-ablation-summary.json` runs five single-expert and four prompt-exclusive top-4 feedback ablations with exact source fallback, all under 8 GiB. All five single-expert probes preserved the 8-token greedy path. Three of four top-4 bundles also preserved it. The raw-France top-4 exclusive bundle `6:100,12:3,22:181,21:0` changed only token 8, from `iconic` to `rich`, after skipping 28 feedback expert calls with total routed mass about 5.08. This is causal evidence for a small France-continuation feedback circuit, not pruning approval: prefill was not ablated and hidden/logit drift gates were not run.
- prefill-vs-feedback ablation: `tools/qwen_sparse_cached_generate.py` now has `--ablate-prefill-expert` and `--ablate-prefill-steps`. Compare artifact `docs/plans/qwen3.6-prefill-vs-feedback-france-top4-ablation.json` drops the same raw-France top-4 bundle `6:100,12:3,22:181,21:0` during prefill only. Prefill skipped 14 expert calls with routed mass about 2.32, stayed under 8 GiB at 3,880,534,016 bytes RSS, and preserved the exact 8-token output. The same bundle during generated feedback changes `iconic` to `rich`. This says the circuit is phase-sensitive: generated-feedback use steers the late adjective choice, while the observed prompt-prefill uses are redundant for the greedy path.
- feedback ablation drift gate: `tools/qwen_sparse_cached_generate.py --record-step-logits --record-step-hidden` records per-step top logits and hidden vectors. `docs/plans/qwen3.6-feedback-ablation-drift-raw-france-top4.json` compares exact raw-France baseline to the generated-feedback top-4 ablation. The ablation stays under 8 GiB and first changes token 8, `iconic` to `rich`. Before that flip, hidden rel L2 already grows to 0.0736 while top-20 overlap stays at least 0.95 and top-256 JS stays below 0.0036. The baseline token score under ablation drops by about 0.312 at step 8. This is the first drift-gated causal circuit artifact; it also proves greedy-token equality alone is too weak for pruning.
- top-4 ablation drift sweep: `docs/plans/qwen3.6-feedback-top4-ablation-drift-summary.json` repeats the hidden/logit drift check for raw-France, raw-fox, raw-code-add, and tool-JSON prompt-exclusive top-4 feedback bundles. Fox, code, and tool-JSON preserve greedy tokens, but hidden drift is still large: max hidden rel L2 is 0.1693 fox, 0.1276 code, and 0.1596 tool-JSON, with min top-20 overlap as low as 0.85. These are not pruning-safe under the current gates. `docs/plans/qwen3.6-feedback-single-ablation-drift-summary.json` then checks one smaller shared expert, raw-France `7:245`; it preserves tokens with only 3 skipped calls and mass 0.274, but still reaches hidden rel L2 0.0515. The next compression scale should be per-step/per-expert scoring with strict drift gates, not top-4 bundle pruning.
- France top-4 circuit decomposition: `docs/plans/qwen3.6-france-top4-single-expert-drift-decomposition.json` ablates the four France feedback experts individually with hidden/logit recording. Expert `22:181` is the smallest tested causal member: dropping it alone changes token 8 from `iconic` to `rich`, lowers the baseline token score by about 0.322, and reaches hidden rel L2 0.0586. The other three individual drops preserve greedy tokens but still drift hidden state: `6:100` reaches 0.0430, `12:3` reaches 0.0641, and `21:0` reaches 0.0558. The full bundle’s visible adjective flip is mostly explained by `22:181`; the others are hidden-state shapers, not safe drops.
- France `22:181` contribution summary: `docs/plans/qwen3.6-france-layer22-e181-contrib-probe.json` and reduced artifact `docs/plans/qwen3.6-france-e181-circuit-summary.json` inspect the context `The capital of France is Paris, a city renowned for its` through layer 22. On the last token ` its`, expert `22:181` is routed rank 1 with weight about 0.258. In the layer-22 logit lens, adding the expert raises ` iconic` by about 0.0619 and lowers ` rich` by about 0.0118. Its direct contribution projection is weak but aligned `iconic` over `rich` by about 0.0118. The closed-loop ablation later lowers the final baseline token score by about 0.322 and flips to `rich`, so this is a small early steering vector amplified downstream, not a direct one-shot lexical feature.
- France `22:181` downstream amplification: `docs/plans/qwen3.6-france-e181-downstream-lens-baseline.json`, `docs/plans/qwen3.6-france-e181-downstream-lens-drop.json`, and summary `docs/plans/qwen3.6-france-e181-downstream-amplification-summary.json` trace layers 22-39 after removing the last-token `22:181` contribution. The final exact source pass changes top-1 from ` iconic` to ` rich`; final ` iconic` drops by about 0.210 while ` rich` drops only about 0.051. The first large `iconic-rich` margin loss appears at layer 22 post-layer, about -0.353. The largest losses are around layer 26 post-layer (-0.784), layer 27 post-mixer (-0.801), and layers 31-32. This pins the amplification region: the expert provides a small layer-22 steering direction, then mid/late layers magnify the margin loss into the final adjective flip.
- France layer-26 amplifier probe: `docs/plans/qwen3.6-france-e181-layer26-contrib-baseline.json`, `docs/plans/qwen3.6-france-e181-layer26-contrib-drop.json`, and summary `docs/plans/qwen3.6-france-e181-layer26-amplifier-summary.json` inspect the largest downstream margin-loss region. After dropping `22:181`, layer 26 arrives post-mixer with `iconic-rich` margin already lower by about -0.458; after layer-26 MoE the loss is about -0.784, so the MoE adds roughly -0.326 extra margin loss. The route overlap is 7/8: baseline expert `135` is replaced by drop expert `70`. Expert `135` directly points `iconic` over `rich` (+0.0086), while `70` points the other way (-0.0051). This is a concrete downstream amplifier: changed hidden state plus a small route substitution.
- France layer-27 probe: `docs/plans/qwen3.6-france-e181-layer27-contrib-baseline.json`, `docs/plans/qwen3.6-france-e181-layer27-contrib-drop.json`, and summary `docs/plans/qwen3.6-france-e181-layer27-amplifier-summary.json` show that layer 27 is not the MoE amplifier. The largest loss is already present at post-mixer, about -0.801. After layer-27 MoE, the loss improves to about -0.597, so the MoE repairs about +0.204 of margin. The route set is unchanged (8/8 overlap), and expert `27` remains the strongest direct `iconic`-over-`rich` contribution, with higher weight in the drop run. This points to the layer-27 mixer/input state as the amplifier, not routed expert substitution.
- known-prompt shared-core cache plan: `docs/plans/qwen3.6-known-prompt-shared-core-cache-plan.json` sizes a protected always-resident exact cache tier for the 365 slots shared by all four active prompts. Full shared core costs 615.9375 MiB; a 256 MiB tier keeps 151 slots and covers about 79.9% of shared-slot route weight, but the complete shared core still covers only about 18.9% of total union route weight. This is a resident-cache hint, not a pruning base.
- shared-core residual schedule budget: `docs/plans/qwen3.6-shared-core-residual-schedule-budget-plan.json` subtracts protected shared-core slots from each prompt-local source/packed schedule and recomputes residual live floors. With no protected core, the max rounded configured cache is source512 + packed2560 = 3,072 MiB. A 64 MiB protected core is the best rounded-budget candidate at 2,880 MiB configured, but raw live memory rises slightly from 2,718.5625 MiB to 2,720.25 MiB. `tools/qwen_sparse_cached_generate.py --shared-core-plan --shared-core-budget-mb` can now preload and protect those anchors inside the existing source/packed caches. Runtime smoke `docs/plans/qwen3.6-shared-core64-auto-schedule-raw-france-8tok.json` preserved the exact raw-France 8-token output and stayed under 8 GiB at 3,803,856,896 bytes RSS, but wall time rose from 14.40 s to 21.83 s for a one-off prompt. New suite runner `tools/qwen_sparse_cached_generate_suite.py` keeps caches alive across prompts. Two-prompt suite artifacts `docs/plans/qwen3.6-suite-raw-france-fox-schedule-only.json` and `docs/plans/qwen3.6-suite-raw-france-fox-shared-core64.json` preserved exact token IDs for both prompts; shared-core reduced total wall time from 35.09 s to 30.65 s while peak RSS rose from 3,909,206,016 to 4,106,797,056 bytes. The feature remains opt-in until broader repeated-prompt coverage proves it is consistently useful.
- full known-prompt shared-core suite: `docs/plans/qwen3.6-suite-known4-schedule-only-generate8.json`, `docs/plans/qwen3.6-suite-known4-shared-core64-generate8.json`, and compare artifact `docs/plans/qwen3.6-suite-known4-shared-core64-compare.json` run raw-France, tool-JSON, raw-fox, and raw-code-add in one process. Shared-core preserved exact generated token IDs/text for all four prompts and stayed under 8 GiB. It reduced total wall time from 100.20 s to 98.79 s, but peak RSS rose from 5,079,138,304 to 5,503,188,992 bytes. All post-first prompts hit the 37 shared anchors. This confirms the hook works as repeated-prompt cache reuse, but the small speedup versus RSS cost keeps it opt-in.
- native q4 sparse execution path: `tools/qwen_sparse_prefix_trace.py`, `tools/qwen_sparse_decode_cache_parity.py`, `tools/qwen_sparse_cached_generate.py`, and `tools/qwen_sparse_fidelity_check.py` now expose `--native-q4-experts`, used only with `--direct-q4-experts`. The 4-layer parity artifact `docs/plans/qwen3.6-sparse-decode-cache-parity-4layer-nativeq4-smoke.json` passed under 8 GiB at 1,135,476,736 bytes RSS with final hidden rel L2 about 1.19e-6 and route exact match 1.0. The 40-layer generation artifact `docs/plans/qwen3.6-runtime-profile-raw-france-1tok-nativeq4-smoke.json` generated the same `The capital of France is Paris` token as the Python direct-q4 baseline, stayed under 8 GiB at 1,691,795,456 bytes RSS, and reduced wall time from 27.54 s to 25.57 s. Sparse MoE timing improved from 16.91 s to 14.25 s. Full raw-France local sparse fidelity artifact `docs/plans/qwen3.6-sparse-fidelity-nativeq4-france-full40.json` passed with top-token match, rank regression 0, top-20 overlap 1.0, top-256 JS about 6.0e-13, final hidden rel L2 about 1.10e-6, route exact match 1.0, and peak RSS 2,025,914,368 bytes. Full raw-3 artifact `docs/plans/qwen3.6-sparse-fidelity-nativeq4-raw3-full40.json` passed on France, fox, and arithmetic with peak RSS 2,046,935,040 bytes; all cases had top-token match, rank regression 0, top-20 overlap 1.0, route exact match 1.0, and no missing experts. Worst final hidden rel L2 was about 1.32e-6 and worst top-256 JS was about 6.0e-13. Arithmetic still preserves the local source-quality failure where top token is `5`, not target `4`. This is exact local runtime optimization only, not compression or teacher evidence.
- caveat: K192 is only a local resident scaffold; exact missing top-8 fallback is enabled, so this is not accepted compression

Auto-policy runtime pattern:

```bash
python3 tools/qwen_sparse_cached_generate.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompt 'The capital of France is' \
  --generate 8 \
  --last-tokens 64 \
  --layers 40 \
  --router-topk 8 \
  --logits-topk 20 \
  --chunk-rows 8192 \
  --rmsnorm-mode plain \
  --max-resident-cache-gb 8 \
  --max-rss-gb 8 \
  --load-missing-experts \
  --direct-q4-experts \
  --auto-cache-policy
```

## Reproduce The Local Exact-Sparse Gate

This reproduces sparse fidelity against the local untrusted source. It is not a
teacher or compression acceptance gate.

```bash
python3 tools/qwen_sparse_fidelity_check.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --candidate sparse \
  --layers 40 \
  --last-tokens 64 \
  --router-topk 8 \
  --logits-topk 20 \
  --load-missing-experts \
  --rmsnorm-mode plain \
  --max-rss-gb 8 \
  --enforce
```

Recorded result:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
- three raw prompts passed against the local untrusted plain-RMSNorm source
- exact top-k invariant: passed for every case
- selected/exact routed slots: France 1,600/1,600, fox 1,280/1,280, arithmetic 1,920/1,920
- missing/skipped selected experts: 0
- top-20 overlap: 1.0 for every case
- final hidden relative L2: about 1.07e-6, 1.29e-6, and 1.28e-6
- arithmetic still preserves the local source-quality issue: source top is `5`,
  with target `4` at rank 2
- max RSS: 1,669,316,608 bytes

## Approximate Skipping Status

`--missing-min-weight` is available for explicit diagnostics, but it is not an
accepted compression mode while the official-teacher gate is closed.

Recorded raw-France threshold checks:

- `0.02`: passed, but skipped no fallback experts and saved 0 bytes
- `0.03`: passed, skipped 7 missing layer/experts, and saved 12,386,304 q4 bytes
- `0.04`: same result as `0.03`
- `0.05`: skipped 10 missing layer/experts and saved 17,694,720 q4 bytes, but failed hidden drift with final hidden rel L2 about 1.56e-3
- the recorded passing `0.03`/`0.04` raw-France skips were in layers 10, 11, 16, 25, 26, and 30
- cross-prompt `0.03` failed on `The quick brown fox` and `2 + 2 = `, so it is not an accepted general policy
- protecting early and middle layers helps but is still mostly not enough:
  - min layer 8 failed
  - min layer 12 failed
  - min layer 17 failed
  - min layer 25 failed on `The quick brown fox`
- min layer 26 passed all three raw prompts, saving 3,538,944 q4 bytes per prompt
- min layer 27 also passed, but saved only 1,769,472 q4 bytes per prompt
- the same min layer 26 policy passed the no-thinking chat gate, saving 3,538,944 q4 bytes

Keep exact fallback as the default local exact-sparse mechanics mode:

```bash
--load-missing-experts --missing-min-weight 0.0
```

The smallest recorded local approximate raw-3 policy that passed was:

```bash
--load-missing-experts --missing-min-weight 0.03 --missing-min-layer 26
```

Treat it as evidence that late-layer skipping can be made safe, not as accepted
compression. It skips only two q4 expert slots per raw prompt and three q4
expert slots for the current no-thinking chat gate.

## Reproduce Generation Smoke

```bash
python3 tools/qwen_layer3_logits_probe.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompt 'The capital of France is' \
  --generate 8 \
  --last-tokens 64 \
  --layers 40 \
  --router-topk 8 \
  --logits-topk 20 \
  --chunk-rows 8192 \
  --load-missing-experts \
  --rmsnorm-mode plain
```

Recorded result:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok.json`
- output: `The capital of France is Paris, a city renowned for its iconic`
- max RSS: 1,747,566,592 bytes
- runtime: 193.42 s

This generator recomputes the prefix for every token. It proves quality/mechanics under memory, not speed.

The layer-26 approximate policy also preserves the exact fallback greedy prefix for the first eight raw-France generated tokens:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26.json`
- output: `The capital of France is Paris, a city renowned for its iconic`
- tokens: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- max RSS: 1,921,794,048 bytes
- runtime: 193.15 s

It also preserves the exact fallback greedy prefix for the first three no-thinking chat generated tokens:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok-minlayer26.json`
- tokens: `The`, ` capital`, ` of`
- max RSS: 1,910,882,304 bytes
- runtime: 122.94 s

## Decode Cache Estimate

```bash
python3 tools/qwen_decode_cache_estimate.py \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --trace docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-routes.json \
  --trace docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok-routes.json
```

Recorded result:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate.json`
- raw France cumulative K192-missing slots after 3 generated tokens: 128, about 216.0 MiB q4
- raw France cumulative K192-missing slots after 8 generated tokens: 241, about 406.7 MiB q4
- chat France cumulative K192-missing slots after 3 generated tokens: 143, about 241.3 MiB q4
- top pressure layer in both traces: layer 10
- 8-token raw-France count pressure shifts to layer 28 with 11 missing slots; highest weight pressure is layer 35
- layer-26 approximate policy artifact: `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate-minlayer26.json`
- layer-26 policy skipped 0 last-token decode slots in these traces, so decode-cache size is unchanged
- runtime cache feasibility note: `docs/plans/qwen3.6-runtime-cache-feasibility.md`
- do not cache dequantized experts blindly; cache exact q4 expert slots and dequantize per layer
- q4 slot cache smoke: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-minlayer26-q4cache512.json`
- 512 MiB q4 cache preserved the 3-token raw-France prefix, held 212 entries / 375,128,064 resident bytes, and reported 351 hits / 212 misses / 0 evictions
- 8-token q4 cache smoke: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache512.json`
- 512 MiB q4 cache preserved the 8-token raw-France prefix, held 303 entries / 536,150,016 resident bytes, reported 1,377 hits / 558 misses / 255 evictions, and ran in 180.76 s versus 193.15 s uncached
- 1 GiB q4 cache smoke: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache1024.json`
- 1 GiB q4 cache preserved the same prefix, held 313 entries / 553,844,736 resident bytes, reported 1,622 hits / 313 misses / 0 evictions, and ran in 178.83 s
- profile-guided q4 prefetch smoke: `docs/plans/qwen3.6-rmsnorm-plain-packed-directq4-prefetch16-france.json`
- top-16 global missing-slot prefetch inserted 16 q4 slots / 28,311,552 bytes and preserved the first-token fidelity gate, but a 64 MB cache still churned heavily with 3 / 182 / 145 hits / misses / evictions
- plain route-plan q4 prefetch full gate: `docs/plans/qwen3.6-route-plan-prefetch640-route-replay-plain-full-fidelity.json`
- plain plan: `docs/plans/qwen3.6-chat-exact-route-replay-plan-plain.json`
- the plain plan has 2,320 prompt-local layer/experts and 336 K192-missing layer/experts; prefetch inserted all 336 q4 slots / 594,542,592 bytes, had 0 evictions, and passed the full route-replay fidelity gate with final hidden rel L2 about 1.25e-6
- plain route-plan generation smoke: `docs/plans/qwen3.6-greedy-chat-3tok-plain-routeprefetch640.json`, generated `The`, ` capital`, ` of` with 360 q4 cache entries / 637,009,920 resident bytes / 0 evictions
- decode cache delta: `docs/plans/qwen3.6-routeprefetch640-generation-cache-delta.json`, where the first three generated tokens added 24 q4 fallback slots / 42,467,328 bytes beyond the prefetched prompt route plan
- new decode expert slots: `docs/plans/qwen3.6-routeprefetch608-decode-new-experts.json`, where `The` added 0 new slots beyond prompt prefetch, ` capital` added 10, and ` of` added 14
- tighter q4 cache budget: `docs/plans/qwen3.6-greedy-chat-3tok-plain-routeprefetch608.json` also passes with 360 entries / 637,009,920 resident bytes / 0 evictions, leaving 524,288 bytes slack
- repeatable cache budget plan: `docs/plans/qwen3.6-route-replay-cache-plan-plain-with-decode3.json`, computed by `tools/qwen_route_replay_cache_plan.py --trace`, gives the same 608 MiB prompt-plus-3-token q4 cache minimum
- 5-token cache growth: `docs/plans/qwen3.6-greedy-chat-5tok-plain-routeprefetch704.json` generated `The capital of France is`; planner artifact `docs/plans/qwen3.6-route-replay-cache-plan-plain-with-decode5.json` gives a 650 MiB q4 cache minimum for prompt plus five tokens
- answer-token probe: `docs/plans/qwen3.6-exact-sparse-chat-paris-answer-summary.json` reaches `The capital of France is **Paris`; final no-eviction q4 cache floor is 419 slots / 741,408,768 bytes / 708 MiB
- answer circuit note: `docs/plans/qwen3.6-answer-paris-circuit.md`; `Paris` becomes rank 2 by layer 35 and rank 1 after the layer-39 mixer, before the final MoE sharpens it
- answer ablation summary: `docs/plans/qwen3.6-answer-paris-layer39-ablation-summary.json`; dropping layer-39 routed expert 110 keeps `Paris` top, while dropping the layer-39 shared expert costs about 10.19 score points
- all-single final-layer ablation summary: `docs/plans/qwen3.6-answer-paris-layer39-all-single-ablation-summary.json`; every one-at-a-time layer-39 drop keeps `Paris` top, with worst routed drop about -0.81 score
- local final routed skip: `docs/plans/qwen3.6-answer-paris-layer39-routed-skip-summary.json`; the executable sparse check in `docs/plans/qwen3.6-answer-paris-executable-sparse-routed-skip-summary.json` keeps `Paris` top, skips 8 final-token routed expert calls, and shows no resident q4 cache reduction in the current full-prefix recompute trace: 419 slots / 741,408,768 bytes both with and without the skip
- runtime state estimate: `docs/plans/qwen3.6-runtime-state-estimate-q4cache608.json` and `docs/plans/qwen3.6-runtime-state-estimate-q4cache608-fp32.json`; with the 608 MiB q4 cache plus 1 GiB scratch, estimated resident state is about 1.82 GiB at 8k context in fp16 and 2.02 GiB with fp32 state
- the old HF-offset replay plan remains source-path-specific and fails against the `plain` source path
- current cached 8-token raw-France estimate: `docs/plans/qwen3.6-cached-current-france-8tok-cache-estimate.json`; computed from the cached exact decode trace with q4 cache disabled and exact source fallback enabled, it reaches the same 241 K192-missing slots / 426,442,752 bytes by token 8, skips 0 required slots, and therefore remains exact runtime-cache sizing rather than compression
- direct q4 runtime smoke: `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-directq4.json`
- `--direct-q4-experts` preserved the first raw-France token and score exactly; runtime was effectively tied with q4-cache dequant/BLAS, but max RSS was lower in the smoke
- direct q4 fidelity gate: `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-france.json`
- direct q4 passed raw-France first-token fidelity with top-20 overlap 1.0 and final hidden rel L2 about 4.10e-4
- raw-3 direct q4 fidelity gate: `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-raw3.json`
- direct q4 passed all three raw prompts under the layer-26 policy, with hidden rel L2 in the same range as dequant/BLAS fallback
- route-replay direct q4 smoke: `docs/plans/qwen3.6-route-replay-directq4-hfoffset-smoke.json`
- route replay can now use exact q4 fallback payloads for missing experts instead of dense dequantized fallback matrices
- packed+fallback direct q4 smokes:
  - `docs/plans/qwen3.6-route-replay-packed-directq4-hfoffset-smoke.json`
  - `docs/plans/qwen3.6-sparse-packed-directq4-france-4layer-smoke.json`
- packed+fallback direct q4 full raw-3 gate: `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-fidelity-raw3.json`
- cached packed+fallback direct q4 full raw-3 gate: `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-cache-fidelity-raw3.json`
- `--direct-q4-experts` now covers resident packed experts as well as source fallbacks and passes the full raw-3 first-token fidelity gate
- the packed-q4 cache is per-layer; current raw-3 max layer cache is about 60.2 MB and max RSS is about 1.79 GB
- global packed-q4 cache smoke: `docs/plans/qwen3.6-packed-q4-global-cache-smoke.json`; `--q4-cache-packed-experts` cached 50 resident packed q4 expert slots / 88,473,600 bytes in the global q4 cache with 6 hits and 0 evictions in a 2-layer mechanism check
- full active prompt q4 cache gate: `docs/plans/qwen3.6-route-plan-global-q4-cache-full-fidelity.json`; a 4 GiB global q4 cache holds all 2,320 prompt-local active exact expert slots, 4,105,175,040 resident q4 bytes, 0 evictions, and passes route-replay fidelity with peak RSS about 5.04 GiB
- mixer cache parity: `docs/plans/qwen3.6-mixer-cache-parity-all-layers.json`; token-by-token cached mixers match full-prefix mixer output across all 40 layers, with worst relative L2 about 2.26e-6 and worst max abs about 7.87e-6
- source decode cache parity: `docs/plans/qwen3.6-source-decode-cache-parity-40layer.json`; token-by-token cached source execution through mixers plus exact source MoE matches full-prefix source execution with final hidden rel L2 about 4.41e-6, route exact match 1.0, and peak RSS about 1.10 GiB
- RSS-guarded source decode cache parity: `docs/plans/qwen3.6-source-decode-cache-parity-40layer-rssguard.json`; full-prefix source and token-by-token cached source execution match through all 40 layers with final hidden rel L2 about 4.41e-6, route exact match 1.0, and peak RSS about 1.10 GiB under the 8 GiB guard.
- sparse decode cache parity: `docs/plans/qwen3.6-sparse-decode-cache-parity-40layer.json`; token-by-token cached sparse execution through packed/fallback q4 experts matches full-prefix sparse execution with final hidden rel L2 about 4.25e-6, route exact match 1.0, and peak RSS about 2.08 GiB using a 1 GiB q4 cache
- RSS-guarded sparse decode cache parity with no resident q4 cache: `docs/plans/qwen3.6-sparse-decode-cache-parity-40layer-q4cache0-rssguard.json`; full-prefix sparse and token-by-token cached sparse execution match through all 40 layers with final hidden rel L2 about 4.25e-6, route exact match 1.0, and peak RSS about 1.12 GiB. This uses exact missing-expert source fallback plus direct q4 experts and remains local mechanics evidence.
- cached sparse greedy generation: `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok.json`; generated `The capital of France is Paris, a` without full-prefix recompute per generated token, matched recompute greedy tokens exactly in `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-france-3tok.json`, and used about 2.32 GiB peak RSS with a 1 GiB q4 cache
- cached sparse 4 GiB cache budget check: `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok-cache-budget-compare.json`; the same 3-token cached generation keeps identical tokens/scores and removes q4 cache evictions with a 4 GiB budget, ending at 1,478 entries / 2,615,279,616 resident q4 bytes / about 2.80 GiB peak RSS
- cached sparse no-thinking chat generation: `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-3tok-q4cache4096.json`; generated `The capital of`, matched recompute greedy chat tokens exactly, had max score delta about 1.34e-5, and used about 3.63 GiB peak RSS with a 4 GiB q4 cache; this still had 61 q4 cache evictions, so it is a passing under-8GB cached decode check, not a no-eviction cache floor
- cached sparse no-thinking chat 5-token budget check: `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-5tok-q4cache5120.json`; generated `The capital of France is`, matched recompute tokens exactly, had max score delta about 1.53e-5, and used about 3.84 GiB peak RSS with a 5 GiB q4 cache; this run held 2,590 q4 slots / 4,582,932,480 resident q4 bytes with 0 evictions
- cached sparse no-thinking chat answer-token check: `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-7tok-q4cache6144.json`; generated `The capital of France is **Paris`, matched recompute tokens exactly through `Paris`, had max score delta about 1.53e-5, and used about 4.05 GiB peak RSS with a 6 GiB q4 cache; this run held 2,706 q4 slots / 4,788,191,232 resident q4 bytes with 0 evictions
- cached answer-token route/cache summary: `docs/plans/qwen3.6-cached-chat-answer-token-route-cache-summary.json`; decode after prompt prefill added 386 q4 slots / 683,016,192 resident q4 bytes, and the `Paris` answer step's layer-39 route was experts 146/110/63/46/12/182/243/114
- cached decode slot-reuse summary: `docs/plans/qwen3.6-cached-chat-decode-slot-reuse-summary.json`; observed generated-token routes account for 337 of the 386 post-prefill q4 slots, 269 observed decode-only slots were single-use, and 153 single-use slots had summed route weight below 0.10; treat these as post-use eviction candidates, not accepted pre-use pruning
- cached 8-token slot-attribution check: `docs/plans/qwen3.6-cached-chat-decode-slot-reuse-summary-8tok.json`; generated `The capital of France is **Paris**.`, recorded the route after processing `Paris`, and accounts for all 386 post-prefill slots needed through the `Paris` transition; final cache was 2,789 q4 slots / 4,935,057,408 resident q4 bytes / 0 evictions
- cached 8-token q4 cache floor: `docs/plans/qwen3.6-sparse-cached-chat-8tok-cache-floor-compare.json`; a 4707 MiB q4 cache preserves the same tokens/scores as the 6144 MiB run with 0 evictions, saving 1437 MiB of q4 cache budget and peaking at about 4.17 GiB RSS
- cached 8-token 2 GiB exact-cache tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-2gib-cache-tradeoff.json`; a 2048 MiB q4 cache preserves the same tokens/scores but reloads evicted experts, ending with 2,415 evictions, 1,213 resident q4 entries, 2,146,369,536 resident q4 bytes, and about 3.34 GiB peak RSS
- cached 8-token 1 GiB exact-cache tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-1gib-cache-tradeoff.json`; a 1024 MiB q4 cache also preserves the same tokens/scores, ending with 4,114 evictions, 606 resident q4 entries, 1,072,300,032 resident q4 bytes, and about 2.32 GiB peak RSS
- cached 8-token 512 MiB exact-cache tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-512mib-cache-tradeoff.json`; a 512 MiB q4 cache also preserves the same tokens/scores, ending with 0 hits, 8,640 misses, 8,337 evictions, 303 resident q4 entries, 536,150,016 resident q4 bytes, and about 1.86 GiB peak RSS
- cached 8-token 256 MiB exact-staging tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-256mib-cache-tradeoff.json`; a 256 MiB q4 staging cache also preserves the same tokens/scores, ending with 0 hits, 8,640 misses, 8,489 evictions, 151 resident q4 entries, 267,190,272 resident q4 bytes, and about 1.57 GiB peak RSS
- cached 8-token 128 MiB exact-staging tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-128mib-cache-tradeoff.json`; a 128 MiB q4 staging cache also preserves the same tokens/scores, ending with 0 hits, 8,640 misses, 8,565 evictions, 75 resident q4 entries, 132,710,400 resident q4 bytes, and about 1.44 GiB peak RSS
- cached 8-token 16 MiB exact-staging tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-16mib-cache-tradeoff.json`; a 16 MiB q4 staging cache also preserves the same tokens/scores, ending with 0 hits, 8,640 misses, 8,631 evictions, 9 resident q4 entries, 15,925,248 resident q4 bytes, and about 1.36 GiB peak RSS
- cached 8-token no-cache exact-streaming tradeoff: `docs/plans/qwen3.6-sparse-cached-chat-8tok-no-q4-cache-tradeoff.json`; disabling the resident q4 cache also preserves the same tokens/scores, reports `q4_cache.enabled=false`, and peaks at about 1.45 GiB RSS
- no-cache raw-prompt sweep: `docs/plans/qwen3.6-no-q4-cache-raw3-sweep.json`; exact streaming stayed under 8 GiB on raw France, fox, and arithmetic prompts with max RSS about 1.67 GiB; outputs were `The capital of France is Paris, a`, `The quick brown fox jumps over the`, and `2 + 2 = 5 is a`, so arithmetic remains a local greedy quality failure
- no-cache arithmetic failure summary: `docs/plans/qwen3.6-no-q4-cache-arithmetic-failure-summary.json`; exact streaming scored `5` rank 1 / about 17.34 and `4` rank 2 / about 17.08 on `2 + 2 = `, so the wrong digit wins by about 0.264 logit while q4 cache is disabled
- no-cache golden first-token sweep: `docs/plans/qwen3.6-no-q4-cache-golden-first-token-sweep.json`; exact first-token probes for the remaining golden prompts stayed under 8 GiB with worst RSS about 1.76 GiB. Local source-quality results are mixed: ` a` is rank 1 for the Python return prompt, ` Paris` is rank 2 for Q/A, `{` is rank 4 for tool JSON because `<think>` wins, `def` is rank 2 for coding, and ` Bonjour` is rank 444 for the multilingual prompt.
- no-cache prompt-control sweep: `docs/plans/qwen3.6-no-q4-cache-prompt-control-first-token-sweep.json`; no-thinking chat control fixes several apparent source-quality failures under exact streaming: tool JSON starts with `{` rank 1, coding starts with `def` rank 1, and multilingual starts with `Bonjour` rank 1. Raw return-only phrasing is weaker: JSON remains rank 175 and raw `French:` leaves ` Bonjour` rank 2 behind a newline. Worst RSS was about 1.80 GiB.
- tool JSON prompt-control lens: `docs/plans/qwen3.6-tool-json-prompt-control-lens-summary.json`; source-top8 lens shows the original tool prompt only moves `{` to rank 2 at layer 39 post-mixer and then ends with `<think>` on top, while the no-thinking tool prompt makes `{` rank 1 at layer 39 post-mixer and keeps it rank 1 after the final MoE. Last-token route overlap between those two prompts averages 0.475 across 40 layers, with no exact top-8 route matches. Both lens probes stayed under 8 GiB at about 1.58 GiB RSS.
- RSS-guarded no-cache tool JSON smoke: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-1tok-q4cache0-rssguard.json`; exact cached sparse decode with no resident q4 cache generated `{` as the first token, used exact missing-expert source fallback with direct q4 experts, and passed the 8 GiB guard at about 1.31 GiB RSS. This is local mechanics evidence only.
- no-cache cached tool JSON decode: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-summary.json`; cached sparse decode with no resident q4 cache generated `{\n  "location": "Paris",\n  "` in 12 tokens and peaked at about 1.33 GiB RSS. The route trace used 3,840 routed expert calls and 1,607 unique layer/expert slots; 824 slots were single-use and 783 were reused.
- RSS-guarded no-cache cached tool JSON decode: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache0-rssguard.json`; same 12 generated tokens as the older no-cache run, `{\n  "location": "Paris",\n  "`, with no resident q4 cache, exact missing-expert source fallback, direct q4 experts, and peak RSS about 1.33 GiB under the 8 GiB guard.
- native q4 no-cache cached tool JSON decode: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-nativeq4-q4cache0-rssguard.json`; same 12 generated tokens as the timed direct-q4 no-cache run, `{\n  "location": "Paris",\n  "`, no resident q4 cache, exact missing-expert source fallback, native q4 experts, 179.52 s wall time, and 1,430,290,432 bytes peak RSS under the 8 GiB guard. Timed direct-q4 baseline: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-directq4-q4cache0-rssguard-timed.json`; timed comparison: `docs/plans/qwen3.6-tool-json-no-thinking-12tok-nativeq4-timed-compare.json`; native q4 improves wall time from 209.45 s to 179.52 s with effectively unchanged RSS.
- native q4 exact-cache tool JSON budget curve: `docs/plans/qwen3.6-tool-json-no-thinking-12tok-nativeq4-cache-budget-compare.json`; all cache sizes preserve the same 12 tokens. No-cache runs in 179.52 s at 1,430,290,432 bytes RSS; 256 MiB exact q4 cache runs in 172.50 s at 1,789,181,952 bytes RSS with 151 slots / 267,190,272 bytes, 1,068 hits, 1,057 misses, and 906 evictions; 512 MiB exact q4 cache runs in 167.06 s at 1,981,644,800 bytes RSS with 303 slots / 536,150,016 bytes, 1,390 hits, 735 misses, and 432 evictions.
- native q4 tool JSON route/cache summary: `docs/plans/qwen3.6-nativeq4-tool-json-route-cache-summary.json`; the structured 12-token trace uses 3,840 selected routed slots over 1,607 unique layer/expert slots, a full observed exact q4 active set would cost about 2.65 GiB, the 95% route-mass tier costs 1,278 slots / about 2.11 GiB, K192 covers 1,278 slots and misses 329 slots / about 555.2 MiB, and the top route-mass slot is layer 21 expert 171.
- layer 21 expert 171 route-presence check: `docs/plans/qwen3.6-tool-json-layer21-expert171-route-presence.json`; for the structured no-thinking tool JSON trace it is selected on 10 of 12 generated-token feedback steps, first appears on step 2, is top-1 on steps 4-12, and peaks at route weight about 0.843 on the `":` token. This is route-presence evidence only. The existing first-token last-prompt ablation tool does not fit this slot; a correct causal test needs decode-step replay and ablation on selected steps.
- layer 21 expert 171 decode ablation: `docs/plans/qwen3.6-tool-json-layer21-expert171-decode-ablation-compare.json`; `tools/qwen_sparse_cached_generate.py --ablate-feedback-expert 21:171` preserved the same 12-token structured JSON prefix while skipping the expert on 11 generated-token feedback steps, with summed skipped route weight about 4.756, max selected-token score movement about 0.86, and peak RSS 2,057,732,096 bytes. This makes the slot a lower-priority causal lead for this one prefix only; it is not pruning or compression evidence.
- layer 20 expert 183 decode ablation: `docs/plans/qwen3.6-tool-json-layer20-expert183-decode-ablation-compare.json`; `--ablate-feedback-expert 20:183` preserved the same 12-token structured JSON prefix while skipping 9 feedback selections, 8 of them top-1, with summed skipped route weight about 2.460, max selected-token score movement about 0.371, and peak RSS 1,890,582,528 bytes. This supports exact cache/prefetch treatment, not pruning.
- layer 7 expert 125 decode ablation: `docs/plans/qwen3.6-tool-json-layer7-expert125-decode-ablation-compare.json`; `--ablate-feedback-expert 7:125` preserved the same 12-token structured JSON prefix while skipping 11 feedback selections, 9 of them top-1, with summed skipped route weight about 3.703, max selected-token score movement about 0.600, and peak RSS 1,907,752,960 bytes. This confirms the slot is a cache/prefetch lead, not a pruning approval.
- layer 5 expert 102 decode ablation: `docs/plans/qwen3.6-tool-json-layer5-expert102-decode-ablation-compare.json`; `--ablate-feedback-expert 5:102` preserved the same 12-token structured JSON prefix while skipping 8 feedback selections, 5 of them top-1, with summed skipped route weight about 2.292, max selected-token score movement about 0.421, and peak RSS 1,900,150,784 bytes. This is cache/circuit evidence only.
- layer 14 expert 104 decode ablation: `docs/plans/qwen3.6-tool-json-layer14-expert104-decode-ablation-compare.json`; `--ablate-feedback-expert 14:104` preserved the same 12-token structured JSON prefix while skipping 3 feedback selections, with summed skipped route weight about 0.485, max selected-token score movement about 0.066, and peak RSS 1,888,993,280 bytes. This is exact fallback/cache evidence only while the teacher gate is closed.
- layer 30 expert 223 decode ablation: `docs/plans/qwen3.6-tool-json-layer30-expert223-decode-ablation-compare.json`; `--ablate-feedback-expert 30:223` preserved the same 12-token structured JSON prefix while skipping the most repeated feedback slot on all 12 steps, with summed skipped route weight about 2.186, max selected-token score movement about 0.696, and peak RSS 1,969,913,856 bytes. Repeated route use is a cache signal here, not a pruning criterion.
- hotspot ablation summary: `docs/plans/qwen3.6-tool-json-hotspot-ablation-summary.json`; both the highest route-mass slot and the most repeated slot preserved the 12-token greedy prefix when ablated, so route mass/frequency remain cache signals only until stronger fidelity-gated compression evidence exists.
- low-weight single-use negative control: `docs/plans/qwen3.6-tool-json-layer26-expert61-lowweight-decode-ablation-compare.json`; layer 26 expert 61 was selected once in a late layer with route weight about 0.0478. Dropping it preserved the same 12-token prefix and moved selected-token scores by at most about 0.0175. The compact card is `docs/plans/qwen3.6-tool-json-layer26-expert61-candidate-card.json`. This supports post-use eviction priority only, not pre-use pruning.
- route-signal ablation summary: `docs/plans/qwen3.6-tool-json-route-signal-ablation-summary.json`; high route mass, high reuse, and one late low-weight single-use slot all preserved the short greedy prefix when ablated. Policy remains: route mass/reuse for exact cache and prefetch, low-weight single-use for eviction hints, no standalone pruning gate.
- late low-weight batch ablation: `docs/plans/qwen3.6-tool-json-late-lowweight10-decode-ablation-compare.json`; comma-separated `--ablate-feedback-expert` specs dropped the 10 lowest-weight late single-use candidates as a cumulative local-source probe. The 12-token prefix still matched; 8 of 10 requested candidates were selected under the perturbed trajectory, summed skipped route weight was about 0.452, max selected-token score movement was about 0.277, and peak RSS was 2,054,520,832 bytes. Two requested slots disappeared under perturbation, so route drift still matters.
- late low-weight batch50 ablation: `docs/plans/qwen3.6-tool-json-late-lowweight50-decode-ablation-compare.json`; the 50 lowest-weight late single-use candidates also preserved the same 12-token prefix. It observed 42 skipped uses across 40 unique requested slots, skipped route weight about 4.135, max selected-token score movement about 0.296, and peak RSS 1,980,350,464 bytes. Ten requested baseline slots disappeared under perturbation, while two requested slots became repeated.
- late low-weight batch100 ablation: `docs/plans/qwen3.6-tool-json-late-lowweight100-decode-ablation-compare.json`; the 100 lowest-weight late single-use candidates also preserved the same 12-token prefix. It observed 85 skipped uses across 80 unique requested slots, skipped route weight about 9.301, max selected-token score movement about 0.300, and peak RSS 1,983,856,640 bytes. Twenty requested baseline slots disappeared under perturbation, while four requested slots became repeated.
- low-weight batch summary: `docs/plans/qwen3.6-tool-json-late-lowweight-batch-ablation-summary.json`; batch10, batch50, and batch100 all preserve local token fidelity for this one structured prompt, but route drift grows with batch size. This is compression-candidate evidence only.
- raw-France low-weight100 cross-check: `docs/plans/qwen3.6-raw-france-late-lowweight100-decode-ablation-compare.json`; the same late-low-weight batch method preserved the raw France 8-token prefix, ` Paris, a city renowned for its iconic`, with 99 skipped uses across 79 unique requested slots, skipped route weight about 13.282, max selected-token score movement about 0.100, and peak RSS 1,749,958,656 bytes. Twenty-one requested baseline slots disappeared under perturbation.
- raw-fox low-weight100 cross-check: `docs/plans/qwen3.6-raw-fox-late-lowweight100-decode-ablation-compare.json`; the same method preserved the raw fox 8-token prefix, ` jumps over the lazy dog.\nThe`, with 85 skipped uses across 80 unique requested slots, skipped route weight about 12.959, max selected-token score movement about 0.233, and peak RSS 1,705,869,312 bytes. Twenty requested baseline slots disappeared under perturbation.
- raw-arithmetic low-weight100 counterexample: `docs/plans/qwen3.6-raw-arithmetic-late-lowweight100-decode-ablation-compare.json`; batch100 broke local token fidelity at generated step 2, changing `5 is a famous example of a mathematical` into `5\n\n<think>\nHere's a thinking`. It observed 46 skipped uses across 31 unique requested slots, skipped route weight about 6.533, max selected-token score movement about 19.725, and peak RSS 1,748,451,328 bytes.
- cross-prompt low-weight100 summary: `docs/plans/qwen3.6-late-lowweight100-cross-prompt-ablation-summary.json`; 3 of 4 checked prompts preserve local greedy tokens under batch100 late-low-weight ablation, but raw arithmetic fails. This makes the tier prompt-gated only, not a general pruning policy.
- ablation gate: `docs/plans/qwen3.6-late-lowweight100-ablation-gate.json`; `tools/qwen_ablation_gate.py` requires exact token match, RSS within limit, and max selected-token score delta <= 1.0, so the four-prompt batch100 candidate fails as a general policy and remains per-prompt only.
- tool JSON 512 MiB q4-cache compare: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-cache-compare.json`; a 512 MiB exact q4 cache preserved the same 12 generated tokens and scores exactly, ended with 303 resident q4 entries / 536,150,016 bytes, 1,390 hits, 735 misses, and 432 evictions, and peaked at about 1.85 GiB RSS.
- tool JSON cache budget summary: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-cache-budget-summary.json`; 256 MiB is already a meaningful exact q4 cache for this trace, preserving tokens and scores exactly with 151 resident q4 entries / 267,190,272 bytes, 1,068 hits, 1,057 misses, 906 evictions, and about 1.60 GiB RSS.
- tool JSON cache timeline: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-cache-timeline.json`; prompt prefill already creates most cache pressure. During only the 12 generated-token feedback steps, 256 MiB records 539 hits / 360 misses, while 512 MiB records 675 hits / 224 misses.
- decode route-hotspot tool: `tools/qwen_route_hotspots.py`; reproduces hotspot summaries from cached generation traces without running the model.
- tool JSON decode route hotspots: `docs/plans/qwen3.6-tool-json-decode-route-hotspots.json`; generated-token feedback has 3,840 routed calls over 1,607 unique layer/expert slots, with 824 single-use slots and 783 reused slots. The top repeated slot is layer 30 expert 223, used on all 12 generated-token feedback steps; the top summed-weight slot is layer 21 expert 171 with summed route weight about 4.11. There are 449 single-use slots with summed weight below 0.10, including 141 in layers 24-39. Treat this as an eviction/prefetch-priority map only, not a pruning result.
- RSS-guarded tool JSON decode route hotspots: `docs/plans/qwen3.6-tool-json-decode-route-hotspots-rssguard.json`; same route-slot counts as the older no-cache trace, now tied to the 8 GiB-guarded run. K192 covers 1,278 of 1,607 generated-token layer/expert slots and misses 329, about 555.2 MiB of exact q4 fallback payload. The derived source-fallback ladder says a 256 MiB exact source tier covers 151 missing slots, about 83.3% of missing route mass and 96.1% of missing top-1 route uses; 512 MiB covers 303 missing slots and about 98.6% of missing mass. Treat this as cache/prefetch sizing only.
- chat 8-token decode route hotspots: `docs/plans/qwen3.6-chat-8tok-decode-route-hotspots.json`; generated-token feedback has 2,560 routed calls over 1,342 unique layer/expert slots, with 813 single-use slots and 529 reused slots. The strongest repeated slot is layer 35 expert 152, used on all 8 generated-token feedback steps with summed route weight about 2.45; the next strongest are layer 32 expert 232 and layer 22 expert 196.
- cross-trace decode route hotspots: `docs/plans/qwen3.6-cross-trace-decode-route-hotspots.json`; the tool JSON plus chat traces cover 20 generated-token feedback steps, 6,400 routed calls, and 2,347 unique layer/expert slots in union. 602 slots appear in both traces. The strongest shared slots are layer 21 expert 171, layer 32 expert 232, layer 35 expert 152, layer 20 expert 183, and layer 10 expert 196. These are stronger prefetch/residency candidates than one-prompt hotspots, but still not pruning candidates.
- K192 coverage over cross-trace hotspots: `docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json`; K192 already covers 1,875 of 2,347 union decode slots and misses 472, about 796.5 MiB of exact q4 payload. For the 602 slots shared by both traces, K192 covers 492 and misses 110, about 185.6 MiB. Highest-mass shared missing slots are layer 21 expert 171, layer 35 expert 152, layer 20 expert 183, layer 10 expert 196, layer 29 expert 180, and layer 30 expert 235. The cross-trace ladder says 128 MiB covers 75 shared missing slots and about 90.8% of shared missing mass; 256 MiB covers all shared misses. For all union misses, 512 MiB covers 303 slots and about 92.0% of missing mass, while 640 MiB covers 379 slots and about 96.4%.
- the K192 coverage artifact is directly consumable by cached generation because it exposes `global_top_missing_slots_by_mass` with all 472 union misses, ordered as the 110 shared misses first and then remaining union misses. The current CLI hook is `tools/qwen_sparse_cached_generate.py ... --q4-prefetch-profile docs/plans/qwen3.6-cross-trace-decode-route-hotspots-k192-coverage.json --q4-prefetch-budget-mb N`, with `--q4-prefetch-topn` available as an optional cap. It inserts after prompt prefill.
- budget-prefetch smoke: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-1tok-q4cache512-prefetch-budget128-rssguard.json`; with a 512 MiB q4 cache and `--q4-prefetch-budget-mb 128`, profile prefetch requested 75 slots, inserted 28 new slots after prefill/cache pressure, generated `{`, and peaked at about 1.83 GiB RSS under the 8 GiB guard. This verifies wiring only; it is not an accepted cache policy.
- 12-token budget-prefetch smoke: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache512-prefetch-budget128-rssguard.json`; same 12 token IDs as the guarded no-cache 12-token run, final q4 cache 303 entries / 536,150,016 bytes with 1,474 hits, 726 misses, and 423 evictions, and peak RSS about 1.85 GiB. This preserves the known trajectory but still is not a speed or policy result.
- budget-prefetch comparison: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-budget-prefetch-compare.json`; regenerated by `tools/qwen_cached_generate_compare.py --enforce-token-match` from existing cached-generation artifacts. Compared with the plain 512 MiB run, budget128 adds 84 hits and removes 9 misses / 9 evictions. It is much better than the old eager shared110 artifact but only a modest improvement over no prefetch on this trace.
- eager prefill-time hotspot prefetch is not accepted: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-prefetch-policy-compare.json` shows shared10/shared110 prefetch preserves tokens and scores, but destroys cache locality on the tool JSON trace. 256 MiB no-prefetch had 1,068 hits / 1,057 misses / 906 evictions; 256 MiB shared10 had 0 / 15,690 / 15,539; 256 MiB shared110 had 2 / 15,788 / 15,637; 512 MiB shared110 had 3 / 15,787 / 15,484 versus 512 MiB no-prefetch at 1,390 / 735 / 432. Use the shared-hotspot list for delayed decode prefetch or residency planning, not eager prefill-time LRU insertion.
- after-prefill hotspot prefetch is also not accepted for the tight 256 MiB LRU: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-prefetch-afterprefill-compare.json` shows after-prefill shared10 preserves tokens and scores, but ends at 1 hit / 15,689 misses / 15,538 evictions. The profile needs a protected/reserved residency tier or just-in-time decode prefetch, not insertion into the same small LRU.
- pinned hotspot prefetch works mechanically but is still not accepted as a policy: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-prefetch-pinned-compare.json` shows pinned after-prefill shared10 keeps 10 slots / 17.7 MiB resident and improves over unpinned after-prefill prefetch to 81 hits / 15,609 misses / 15,458 evictions, but plain 256 MiB LRU is still much better at 1,068 / 1,057 / 906. `--q4-prefetch-pin` is a mechanism for future protected-tier experiments, not a default.
- per-key cache stats: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-pinned-prefetch-key-summary.json` shows all 10 pinned source slots were reused, totaling 81 hits. The top pinned slot was layer 21 expert 171 with 11 hits; layer 18 expert 1, layer 20 expert 183, and layer 27 expert 138 each had 10 hits. The dominant misses were unpinned packed experts, so static pinning hurts by displacing the broader packed-expert working set.
- split source/packed q4 cache: `tools/qwen_sparse_cached_generate.py` now supports `--packed-q4-cache-mb`, and `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-split-cache-compare.json` records the first smoke. With 32 MiB source cache plus 256 MiB packed cache, pinned shared10 still preserved tokens/scores under 8 GB. Source cache improved to 113 hits / 2,022 misses / 2,004 evictions, but packed cache still had 0 hits / 13,555 misses / 13,404 evictions. A naive 256 MiB global packed LRU is not an accepted policy.
- layer-sharded packed q4 cache switch: `tools/qwen_sparse_cached_generate.py` now also exposes `--packed-q4-layer-cache-mb`, backed by `configure_packed_q4_layer_cache(total_mb, layers)`. This has only self-test coverage so far. It is a cache-layout mechanism, not a compression result, and should not receive more K192 smoke runs until the official golden-teacher comparison is settled.
- scheduled exact source-fallback cache switch: `tools/qwen_sparse_cached_generate.py` now exposes `--source-cache-schedule`, `--source-cache-schedule-name`, and `--source-cache-schedule-pin`, consuming the `schedule_rows` from `docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json`. The shared q4 cache now has named source-slot eviction, so a schedule can load source experts before the matching route row and evict them after their last scheduled use. Smoke artifact: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-1tok-smoke.json`; it reproduced the earlier raw-France first token exactly (` Paris`, score 17.766307830810547), executed 184 scheduled load requests and 102 scheduled eviction requests, and stayed at 1,693,843,456 bytes RSS. Full raw-France artifacts: `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-8tok-rssguard.json`, `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-pinned-raw-france-8tok-rssguard.json`, and `docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-compare.json`. Both full scheduled modes exactly matched the previous 8-token text, scores, and route timeline. Pinning scheduled source loads made all 326 scheduled source slots survive until their planned eviction rows, but the shared 256 MiB cache still churned packed experts. This is an exact cache mechanism only, not a speed result.
- split scheduled source/packed cache: `docs/plans/qwen3.6-nativeq4-scheduled-source-split-cache-raw-france-compare.json` compares the pinned shared-cache schedule with source256 + packed-layer256 and source256 + packed-layer1024 layouts. Both split layouts preserved the exact raw-France text, token scores, and route timeline. The source cache became schedule-bounded: 326 source loads, 326 scheduled evictions, and zero source entries left resident. Packed-layer256 was too small at 101 hits / 3,171 misses / 3,051 evictions. Packed-layer1024 improved the remaining packed-expert churn to 1,495 hits / 1,777 misses / 1,177 evictions and reduced total loaded cache entries from 3,598 to 2,103 while staying under the 8 GiB guard at 2,692,349,952 bytes RSS. Next useful cache work is packed-expert residency policy, not more static K generation.
- packed-expert schedule: `tools/qwen_route_timeline_cache_floor.py` now emits packed schedules next to source schedules, and `tools/qwen_sparse_cached_generate.py` exposes `--packed-cache-schedule`, `--packed-cache-schedule-name`, and `--packed-cache-schedule-pin`. `docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json` now says raw-France has 1,585 packed K192 slots with a packed no-reload live floor of about 784.7 MiB. `docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-raw-france-compare.json` records the first full raw-France run with both source and packed schedules. With source256 + packed-global1024, the run exactly matched the previous text, token scores, and route timeline; packed cache loaded 1,585 unique packed experts once, served 3,272 packed hits, evicted all 1,585 at scheduled rows, and stayed under the 8 GiB guard at 2,504,671,232 bytes RSS. This is exact cache scheduling, not pruning.
- structured source+packed schedule: `docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-tool-json-compare.json` records the harder no-thinking tool-JSON prompt. With source512 + packed-global2560, the scheduled run exactly matched the previous 12 generated token IDs, token scores, and route timeline. The source schedule loaded/evicted 642 fallback slots, and the packed schedule loaded/evicted 3,411 packed K192 slots while serving 13,555 packed hits. RSS stayed under the 8 GiB guard at 4,113,088,512 bytes, and wall time improved from about 168.17 s to about 140.73 s on this local trace. This is the current strongest exact sparse-runtime evidence, still gated by missing official teacher parity.
- schedule-cache budget recommender: `tools/qwen_schedule_cache_budget.py` reads the route-floor summary and emits cache budgets plus per-trace schedule CLI args. Artifact: `docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json`. With 256 MiB rounding, it recommends source256 + packed1024 for raw-France and raw-fox, source512 + packed1536 for raw-code-add, source512 + packed2560 for tool-JSON, and a measured-set global cache budget of source512 + packed2560 / 3,072 MiB total. Schedule name remains trace-specific; the global recommendation intentionally emits cache sizes only. Arithmetic remains excluded because it is a source-quality control.
- auto scheduled-cache policy: `tools/qwen_sparse_cached_generate.py --auto-schedule-cache-policy` now consumes `docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json` and maps a known prompt to exact source/packed schedules and budgets. Smoke artifact: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-1tok-smoke.json`; it selected `raw_france_8tok`, used source256 + packed1024, and reproduced the known first token ` Paris` with score 17.766307830810547. Unknown prompts fail closed; see `docs/plans/qwen3.6-auto-schedule-cache-policy-unknown-failclosed-smoke.txt`.
- full auto scheduled-cache raw-France run: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-compare.json` compares the original baseline, explicit scheduled run, and auto scheduled run. Auto selected `raw_france_8tok`, source256, and packed1024. It exactly matched the previous 8 generated tokens, token scores, and route timeline, loaded/evicted 326 source slots and 1,585 packed slots, served 3,272 packed hits, stayed under the 8 GiB guard at 2,394,226,688 bytes RSS, and ran in about 45.28 s.
- full auto scheduled-cache tool-JSON run: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-compare.json` compares the original baseline, explicit scheduled run, and auto scheduled run. Auto selected `tool_json_no_thinking_12tok`, source512, and packed2560. It exactly matched the previous 12 generated tokens, token scores, and route timeline, loaded/evicted 642 source slots and 3,411 packed slots, served 13,555 packed hits, stayed under the 8 GiB guard at 4,071,424,000 bytes RSS, and ran in about 138.30 s.
- scheduled-cache timing: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-timing-summary.json` summarizes a profiled raw-France auto-schedule run. The exact trajectory still matched baseline. Wall time was about 45.57 s; packed schedule loads took about 10.89 s, source schedule loads about 3.85 s, linear mixers about 13.95 s, sparse MoE about 10.05 s, and streamed logits about 2.75 s. Current runtime targets are q4 schedule-load overhead and linear mixer kernels.
- batched packed schedule loads: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-batched-packed-load-timing-compare.json` compares the previous profiled raw-France auto-schedule run with the batched packed-loader run. `tools/qwen_sparse_prefix_trace.py` groups packed q4 schedule loads by safetensors shard, and `tools/qwen_sparse_cached_generate.py` uses that loader for `--packed-cache-schedule`. The run preserved the same text, token IDs, token scores, and route timeline as baseline. Wall time improved from about 45.57 s to about 42.52 s, and `packed_cache_schedule.before` improved from about 10.89 s to about 7.84 s with the same 1,585 packed load requests and 3,272 packed hits. This remains exact local runtime work, not compression evidence.
- batched source fallback loads: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-batched-source-packed-load-timing-compare.json` adds source-fallback handle reuse for `--source-cache-schedule`. The same raw-France trajectory still matches baseline exactly. Wall time is now about 40.76 s, and `source_cache_schedule.before` is down to about 1.09 s from the original 3.85 s. Packed load timing was about 9.81 s in this run, still below the original unbatched 10.89 s but noisier than the packed-only timing artifact. This is still exact local runtime work, not compression evidence.
- rejected persistent packed handles: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-persistent-packed-handles-compare.json` shows persistent packed safetensors handles preserved exact output and reduced packed load timing to about 8.53 s, but wall time regressed to about 41.66 s and RSS rose by about 2.47 GiB. The default remains the lower-RSS source+packed batched loader.
- native low-bit qlinear: `tools/qwen_sparse_cached_generate.py --native-lowbit-linear` uses native q4/q8 matvec for batch-1 qlinear projections. Known-prompt `--auto-schedule-cache-policy` now enables it. Raw-France comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-native-lowbit-linear-compare.json`; wall time improved from about 40.76 s to about 24.28 s while preserving text, token IDs, and top-8 route expert IDs. Tool-JSON comparison: `docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-native-lowbit-linear-compare.json`; wall time improved from about 138.30 s to about 84.56 s with the same fidelity checks. This is a local runtime optimization with float-noise-level score/route-weight deltas, not compression evidence.
- low-bit qlinear cache: `tools/qwen_sparse_cached_generate.py --lowbit-linear-cache-mb` caches packed q4/q8 qlinear tensors, not dequantized matrices. Known-prompt `--auto-schedule-cache-policy` now uses 1536 MiB. Summary: `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`. The four covered prompts all preserve text, token IDs, selected-token scores, and top-8 route expert IDs under the 8 GiB guard: raw-France runs in about 14.40 s at 3,926,835,200 bytes RSS, tool-JSON in about 48.00 s at 5,423,906,816 bytes RSS, raw-fox in about 16.71 s at 3,898,867,712 bytes RSS, and raw-code-add in about 19.28 s at 4,491,247,616 bytes RSS. This is the current fastest exact local runtime path under the 8 GB guard.
- raw-fox route-schedule coverage: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-fox-8tok-rssguard.json` records the exact local route timeline for `The quick brown fox`, producing ` jumps over the lazy dog.\nThe` under the 8 GiB guard. `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-fox-lowbit-linear-cache1536-compare.json` verifies that known-prompt auto scheduling selects `raw_fox_8tok`, preserves text, generated token IDs, selected-token scores, and all top-8 route expert IDs, while moving wall time from about 23.64 s to about 16.71 s at 3,898,867,712 bytes RSS. This is exact schedule coverage only.
- raw-code route-schedule coverage: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-code-add-8tok-rssguard.json` records the exact local route timeline for `def add(a, b):\n    return`, producing ` a + b\n\ndef subtract(a,` under the 8 GiB guard. `docs/plans/qwen3.6-route-timeline-cache-floor-raw-code-add-summary.json` gives source280.125 MiB and packed1319.625 MiB live floors, with 396 source entries and 1,775 packed entries. `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-code-add-lowbit-linear-cache1536-compare.json` verifies that known-prompt auto scheduling selects `raw_code_add_8tok`, uses source512 + packed1536, preserves text, generated token IDs, selected-token scores, and all top-8 route expert IDs, while moving wall time from about 28.94 s to about 19.28 s at 4,491,247,616 bytes RSS. This is exact schedule coverage only.
- arithmetic route-timeline control: `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-arithmetic-8tok-rssguard.json` records the current exact native-lowbit route timeline for `2 + 2 = `. `docs/plans/qwen3.6-native-lowbit-cache1536-route-timeline-raw-arithmetic-compare.json` shows it preserves the known local wrong trajectory `2 + 2 = 5 is a famous example of a mathematical` while moving wall time from about 51.72 s to about 23.82 s at 4,129,226,752 bytes RSS. `docs/plans/qwen3.6-route-timeline-cache-floor-raw-arithmetic-control-summary.json` gives source119.8125 MiB and packed757.6875 MiB live floors. This control is deliberately not in the default auto-schedule table because it tracks source-quality failure, not model quality.
- four-prompt route working set: `docs/plans/qwen3.6-four-prompt-decode-route-working-set-summary.json` compares raw France, tool-JSON, raw fox, and arithmetic-control decode routes. Across 36 generated tokens, the model made 11,520 routed calls over 3,788 unique layer/expert slots. Only 62 slots appeared in all four traces, and K192 already contains 58 of those shared slots; the union still leaves 708 K192-missing slots / about 1,194.75 MiB. `docs/plans/qwen3.6-route-timeline-cache-floor-four-prompt-with-control-summary.json` shows the full-timeline max live floors stay at source384.75 MiB and packed2333.8125 MiB, set by tool-JSON. This supports prompt-local exact scheduling over static global pruning.
- per-layer route compression readiness: `docs/plans/qwen3.6-four-prompt-per-layer-route-compression-readiness.json` expands the same four traces across full prompt+decode timelines. The union is 5,751 layer/expert slots, only 495 slots / about 8.6% are shared by all four traces, and K192 misses 1,038 slots / about 1,751.625 MiB. Early layers 0-4 have the largest unions and missing payload; even the best shared-fraction layers only share about 12-14% of their union. This reinforces exact per-prompt scheduling; shared slots are cache hints, not pruning permission.
- hot/missing expert q4 matrix stats: `docs/plans/qwen3.6-hot-missing-expert-q4-matrix-stats.json` samples 5 shared-hot resident experts and 8 hot K192-missing experts. Each expert is 1,769,472 bytes q4 versus 12,582,912 bytes dequantized fp32, about 7.11x smaller. Shared and missing experts have similar q4 code entropy, about 3.70-3.72 bits, and only about 1.9% zero-code nibbles. No sampled 16x64 dequantized block has max abs below 1e-3, so block sparsity is approximate/fidelity-gated, not structural free sparsity.
- hot/missing expert low-rank energy: `docs/plans/qwen3.6-hot-missing-expert-lowrank-energy.json` computes SVD energy for the same sampled routed experts. Rank-128 is only 31.25% of dense projection parameters but captures about 46-54% mean Frobenius energy, with relative Frobenius error about 0.68-0.73. Rank-256 reaches about 73-78% mean energy but is still not an exact replacement. Low-rank fallback stays a later cold-expert experiment, not a default for hot/shared routes.
- cross-prompt top-expert route presence: `docs/plans/qwen3.6-cross-prompt-top-expert-route-presence.json` tracks the top 5 shared-hot resident slots and top 8 K192-missing hot slots across raw France, tool-JSON, raw fox, and arithmetic-control full timelines. All 5 shared-hot slots appear in all four prompts, with 271 uses and summed route weight about 56.30. Only 1 of the 8 missing-hot slots appears in all four prompts, layer 35 expert 152; layer 21 expert 171 is strong but tool-JSON-specific. This makes shared-hot slots cache anchors and missing-hot slots exact fallback targets, not global pruning candidates.
- cross-prompt top-expert route cards: `docs/plans/qwen3.6-cross-prompt-top-expert-route-cards.json` adds token-class context for those same 13 slots. Four of five shared-hot resident slots look like broad word-route anchors; layer 38 expert 209 and layer 21 expert 95 are the strongest. Three missing-hot slots are tool-JSON-specific by this heuristic, including layer 21 expert 171 and layer 7 expert 125. These labels are route-context summaries only, not causal semantics or pruning evidence.
- rejected native low-bit head: `docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-native-lowbit-head-compare.json` shows `--native-lowbit-head` reduced raw-France `decode.logits` from about 2.81 s to about 1.54 s, but end-to-end wall time regressed from about 14.40 s to about 19.02 s. It remains an experiment flag and is not part of known-prompt auto scheduling.
- current expert policy ledger: `docs/plans/qwen3.6-current-expert-policy-ledger.json` converts the saved route/circuit evidence into concrete decisions. Default policy is still prompt-local exact schedules plus on-demand exact fallback. Route mass/frequency are cache and prefetch signals only. Shared experts, exact-mode selected top-8 experts, layer-22 expert `181`, and the known France circuit leads are protected unless a prompt-specific fidelity gate proves otherwise. `31:8` is prompt-local causal/cache-only, not globally prunable. The compression gate remains closed until official teacher parity exists.
- candidate policy checker: `tools/qwen_policy_check.py` checks comma-separated `layer:expert` candidates against the current expert policy ledger. Smoke artifact: `docs/plans/qwen3.6-policy-check-smoke.json`. Known protected slots such as `22:181` and `31:8` return `blocked_for_pruning`; gated candidates such as `39:110` and `26:61` return `prompt_or_teacher_gated_only`; unknown slots require a fidelity gate. `--enforce-pruning` exits nonzero when any candidate is not pruning-allowed.
- cached ablation artifacts now include `ablation_policy_check` from the same ledger when `tools/qwen_sparse_cached_generate.py` runs `--ablate-prefill-expert` or `--ablate-feedback-expert`. This does not block interpretability probes; it prevents protected or unknown drops from being mistaken for pruning approval.
- policy-check runtime smoke: `docs/plans/qwen3.6-ablation-policy-check-runtime-smoke.json` runs raw-France auto-schedule for one token with `--ablate-feedback-expert 22:181,31:8`. It stays under 8 GiB at 3,730,063,360 bytes RSS, generates `The capital of France is Paris`, actually skips both feedback experts, and embeds `blocked_for_pruning` decisions for both slots. This proves the policy annotation survives a real cached sparse run; it is not pruning approval.
- protected expert matrix card: `docs/plans/qwen3.6-protected-expert-matrix-card.json`, generated by `tools/qwen_protected_expert_matrix_card.py`, inspects `22:181` and `31:8` directly from the q4 MLX tensors. Both slots are dense-looking q4 payloads: q4 code entropy is about 3.69-3.72 bits, zero-code fraction is about 1.9%, rank-128 keeps only about 50-57% projection energy, and rank-256 keeps about 76-80%. This supports exact protection for these causal slots; low-rank or block-sparse treatment remains a later fidelity-gated experiment.
- protected expert circuit card: `docs/plans/qwen3.6-protected-expert-circuit-card.json`, generated by `tools/qwen_protected_expert_circuit_card.py`, reduces the France circuit and matrix evidence into one prompt-local card. `22:181` is the layer-22 top-1 route with weight about 0.258; dropping it flips the next token from `iconic` to `rich`. `31:8` is the layer-31 top-1 route with weight about 0.205 and direct `rich`-leaning projection; dropping it rescues `iconic` on this prompt, including after the upstream `22:181` drop. This is a circuit explanation, not global pruning permission.
- gated candidate matrix card: `docs/plans/qwen3.6-gated-candidate-expert-matrix-card.json` inspects `39:110` and `26:61`. Both remain `prompt_or_teacher_gated_only`. `39:110` has somewhat better low-rank energy than the protected slots, with rank-128 keeping about 53-63% and rank-256 about 78-85%; `26:61` stays weak at about 48-52% / 75-77%. Q4 entropy is still high, about 3.68-3.72 bits, so this is candidate triage only, not approximation approval.
- gated candidate compression rank: `docs/plans/qwen3.6-gated-candidate-compression-rank.json`, generated by `tools/qwen_candidate_compression_rank.py`, separates experiment types and now embeds the compact candidate cards. `39:110` is the first low-rank experiment target and points to the 5-rank ladder summary. `26:61` is the first skip/post-use eviction target and points to its candidate card. `compression_approved=false`; both still require teacher/fidelity gates.
- current candidate action gate: `docs/plans/qwen3.6-current-candidate-action-gate.json` reduces the policy ledger, candidate cards, hot-missing policy check, and compression gate into allowed actions. `docs/plans/qwen3.6-current-plain-status.json` surfaces it as `candidate_action_gate` with 10 rows and 0 approved compression actions. `22:181` and `31:8` stay exact/protected. `39:110` is only an untrusted local low-rank probe target with an explicit bypass, not accepted replacement. `26:61` is only a post-use eviction/cache hint after exact selected use. `21:171`, `20:183`, `7:125`, `5:102`, `14:104`, and `30:223` are exact fallback/cache-prefetch leads only. No listed slot has approved compression while `WAITING_FOR_GOLDEN_TEACHER` is active.
- current cache-priority plan: `docs/plans/qwen3.6-current-cache-priority-plan.json` turns the 10 action-gate rows into exact runtime priority tiers. `22:181` and `31:8` are tier-0 protected exact routes when selected; `7:125`, `20:183`, `21:171`, `5:102`, `14:104`, and `30:223` are source-fallback/prefetch leads; `39:110` and `26:61` are packed-schedule exact resident leads. The full 10-slot action-gate set is only about 16.875 MiB at the measured q4 slot size, but this is just a pin/prefetch hint, not the full prompt-local working set and not compression approval. `tools/qwen_sparse_cached_generate.py` can consume it with `--cache-priority-plan docs/plans/qwen3.6-current-cache-priority-plan.json --cache-priority-budget-mb 32`; selected slots are loaded exactly into the existing q4 caches and pinned, and the loader rejects compression-approved plans. The one-token smoke in `docs/plans/qwen3.6-cache-priority-plan-runtime-smoke.json` loaded all 10 selected slots, generated ` Paris`, stayed within the 8 GiB limit at 1,456,717,824 bytes RSS, and still reports `compression_allowed=false`. The paired baseline comparison in `docs/plans/qwen3.6-cache-priority-plan-runtime-compare.json` preserved the same output but increased source q4 misses by 25 and evictions by 25 at the 128 MiB source / 16 MiB packed cache budget. The three-prompt summary in `docs/plans/qwen3.6-cache-priority-cross-prompt-summary.json` covers France, fox, and arithmetic at 256 MiB / 32 MiB: all outputs are preserved under 8 GiB; priority is faster in 2 checks and slower in 1; total source miss delta is +21, source eviction delta is +13, and packed miss/eviction deltas are +6/+6. Priority preloading remains a protected-slot/pinning tool, not a default speed policy.
- priority slot-use readout: `docs/plans/qwen3.6-cache-priority-slot-use-summary.json` mines the generated-step `last_token_routes` from the same three priority runs. In that partial decode view, 5 of 10 priority slots fire: `20:183`, `14:104`, `31:8`, `22:181`, and `5:102`; all appearances are in raw France. `7:125`, `21:171`, `26:61`, `30:223`, and `39:110` are not seen in the logged decode route states, though they may still matter in prefill or other prompts. This reinforces prompt/profile gating and rules out treating the full 10-slot list as a universal resident core.
- reduced decode-seen priority plan: `docs/plans/qwen3.6-cache-priority-decode-seen-plan.json` keeps only those 5 logged decode slots, all source slots, for 8.4375 MiB of exact q4 payload. `docs/plans/qwen3.6-cache-priority-decode-seen-cross-prompt-summary.json` compares no-priority, full 10-slot priority, and reduced 5-slot priority on raw France, fox, and arithmetic. All outputs are preserved; the reduced plan is faster than baseline and full priority in all three single-run checks, with total wall-time deltas of about -16.82s vs baseline and -9.60s vs full priority. It avoids packed-cache pressure entirely and has max RSS about 1.64 GB. This is the best current exact pinning hint for these raw prompts, but still prompt/profile-gated because the slot source is logged decode routes rather than full prefill coverage.
- longer reduced-plan check: `docs/plans/qwen3.6-cache-priority-decode-seen-nativeq4-raw-france-8tok-compare.json` repeats raw France for 8 generated tokens with native q4 and 256 MiB source cache. It preserves `The capital of France is Paris, a city renowned for its iconic`, runs about 0.63s faster than the no-priority native-q4 baseline, and keeps q4 misses/evictions unchanged at 355/204, but raises RSS by about 78 MB. This supports the reduced plan as a small exact pinning hint only.
- unknown-prompt reduced-plan check: `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-once-3tok-compare.json` compares the same reduced 5-slot exact plan on `Once upon a time`. It preserves the 3-token suffix `, there was` under the 8 GiB guard. The reduced plan inserts 5 exact source-q4 slots, moving misses from 124 to 129 with zero evictions; wall time moved from about 34.47s to 32.21s in this single run and RSS was lower by about 82 MB. `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-route-use-summary.json` then checks generated-step routes and finds 0/5 priority slots selected. Treat the timing as noise-level single-run evidence; the policy conclusion is that the reduced plan is still a prompt/profile-gated pinning hint, not a universal core.
- reduced-plan matrix/route card: `docs/plans/qwen3.6-cache-priority-decode-seen-matrix-route-card.json` compacts the reduced 5 slots into one exact-cache card. The selected slots are `22:181`, `31:8`, `20:183`, `5:102`, and `14:104`, for 8.4375 MiB exact q4. Matrix stats do not approve pruning or low-rank replacement: q4 code entropy stays around 3.70-3.72 bits, zero-code fraction is about 1.9%, rank-128 energy is only about 0.43-0.57, and rank-256 is about 0.71-0.80. `5:102` and `14:104` have down/up low-RMS block hints, but gate projections remain dense-looking, so the only allowed next step is a later per-projection block-sparse probe under fidelity gates. All rows remain `compression_approved=false`.
- current circuit ledger: `docs/plans/qwen3.6-current-circuit-ledger.json` folds existing evidence into three local circuit rows. Raw France has a prompt-local `iconic` vs `rich` circuit where feedback top-4 ablation flips token 8; `22:181` is an upstream `iconic` feature, and `31:8` is a later `rich` counter-feature whose removal rescues `iconic` for this prompt. Tool JSON hot slots now all include direct decode-ablation metrics and remain exact cache/prefetch only. Late-lowweight100 remains prompt-gated only because raw arithmetic fails at step 2.
- current circuit-ledger generator: `tools/qwen_current_circuit_ledger.py --out docs/plans/qwen3.6-current-circuit-ledger.json` rebuilds that compact ledger from existing artifacts before `tools/qwen_current_status.py` embeds it.
- gated candidate card for `26:61`: `docs/plans/qwen3.6-tool-json-layer26-expert61-candidate-card.json` summarizes why it is a post-use eviction/cache hint rather than a low-rank or pre-use pruning candidate.
- downstream margin propagation ledger: `docs/plans/qwen3.6-france-e181-margin-propagation-ledger.json` reduces the existing layer-22..39 lens artifacts into mixer/MoE effects. The largest damaging transforms after dropping `22:181` are layer-22 MoE about -0.353, layer-26 MoE about -0.326, and layer-31 MoE about -0.196. The largest compensator is layer-27 MoE about +0.204, and later mixers recover part of the gap. The final layer-39 post-layer `iconic-rich` delta is only about -0.160, but that is enough to flip the top token from `iconic` to `rich`.
- layer-31 MoE ledger: `docs/plans/qwen3.6-france-e181-layer31-moe-margin-ledger.json` adds the contribution split for the third-largest damaging transform. Route IDs are unchanged between baseline and drop, so the loss is not a route-swap or missing-expert effect. Layer 31 enters with the margin already lower by about -0.489; routed recovery is about -0.186 worse. Expert `8` remains the strongest direct `rich`-leaning contributor, while expert `216` loses most of its direct `iconic`-leaning projection, from about +0.0121 to +0.0022.
- layer-31 contribution vector drift: `docs/plans/qwen3.6-france-e181-layer31-contrib-vector-drift.json` compares same-route expert contribution vectors between baseline and the `22:181` drop. Largest vector drifts are expert `70` (cosine about -0.010, direct-margin delta about -0.0052), expert `197` (cosine about 0.028), and expert `94` (cosine about -0.012, direct-margin delta about +0.0056). Expert `8` is vector-stable, cosine about 0.997, but stays the strongest direct `rich`-leaning contributor. This is input-state drift through fixed expert matrices, not a route-closure failure.
- layer-31 expert-8 rescue: `docs/plans/qwen3.6-france-layer31-e8-rescue-ablation-summary.json` uses comma-separated source drops in `tools/qwen_layer3_logits_probe.py`. Dropping `31:8` alone improves the final `iconic-rich` margin from about +0.157 to +0.281. Dropping `22:181` alone flips top-1 to `rich` with margin about -0.0027, but dropping `22:181,31:8` together restores `iconic` top-1 with margin about +0.123. This is prompt-local causal evidence, not a global pruning rule.
- layer-31 expert-8 cross-prompt presence: `docs/plans/qwen3.6-layer31-e8-cross-prompt-route-presence.json` mines existing route artifacts without a model run. Across 7 traces / 114 checked positions, `31:8` appears 15 times and is top-1 3 times. It appears heavily in raw France, once in tool JSON, three times in chat decode, and top-1 in the France adjective probe, but not in the checked raw-fox, raw-code-add, or arithmetic-control timelines. This rules out global pruning based on the France rescue.
- layer-26 MoE margin ledger: `docs/plans/qwen3.6-france-e181-layer26-moe-margin-ledger.json` reduces the existing layer-26 contribution artifacts. In the France `22:181` ablation circuit, layer 26 enters post-mixer with the `iconic-rich` margin already lower by about -0.458; the shared expert effect offsets that by about +0.064, while routed expert recovery is about -0.390 worse, giving the post-layer gap of about -0.784. The route swap is `135 -> 70`, but the loss is distributed across the routed MoE recovery rather than a single large direct projection.
- layer-27 attention-head attribution: `tools/qwen_layer3_logits_probe.py --trace-attn-head-layer 27` now decomposes the full-attention mixer into last-token head contributions. Artifacts: `docs/plans/qwen3.6-france-e181-layer27-attn-head-baseline.json`, `docs/plans/qwen3.6-france-e181-layer27-attn-head-drop.json`, and `docs/plans/qwen3.6-france-e181-layer27-attn-head-summary.json`. In the France `22:181` ablation circuit, the layer-27 `iconic-rich` margin loss is already present before attention, about -0.784 at `attention_input`; the summed attention output direct projection changes only about +0.003 toward `iconic`. This confirms the damaging layer-27 effect is inherited residual state, while the attention output is near-neutral/slightly compensatory. RSS stayed under 1.70 GB.

## Still Not Done

This is a local working path, not a trusted official teacher. The next hard gate is still:

1. get official or MLX-runtime logits/traces for the same prompts
2. compare plain-RMSNorm local source against that teacher
3. only then use the local source path as a compression teacher

The native MLX runtime path is now explicitly tracked:

- plan: `docs/plans/qwen3.6-mlx-runtime-teacher-plan.md`
- smoke wrapper: `tools/qwen_mlx_runtime_smoke.py`
- local Python smoke: `docs/plans/qwen3.6-mlx-runtime-smoke-local-python.json` reports `MLX_MISSING`
- temporary MLX venv smoke: `docs/plans/qwen3.6-mlx-runtime-smoke-tempvenv-1tok.json` reports `RSS_LIMIT`, `mlx_lm 0.31.3`, and max RSS 10,868,162,560 bytes against the 8 GiB cap
- selective sparse runner: `tools/qwen_mlx_sparse_generate.py`
- M3 Pro benchmark: `docs/plans/qwen3.6-m3pro-mlx-sparse-10tps.json`

The stock full-residency `mlx_lm` path still fails the local cap. The selective
runner avoids full routed-expert residency by evaluating the MLX core and
paging every selected source-q4 row into an external LRU. Three clean
raw-France samples reproduced all eight saved local-reference token IDs and had
a stable within-MLX route hash. They resolved and scheduled 4,160 / 4,160
selected slots through the source-q4 path and measured 22.51 token/s median
warm-resident decode plus 11.85 token/s for the measured warm request including
prefill. The 4,160 count includes 320 slots for MLX-LM's final unreturned
lookahead; 3,840 slots contribute to the visible outputs. Peak MLX Metal
allocation was below 6.26 GiB; this artifact does not establish a
total-system-RAM bound. It also does not establish cross-runtime route parity,
bit-exact logits, or hidden states. This does not open the teacher or
compression gate, and unseen routes can pay cold page-in.

The standardized exact-runtime benchmark prompt set is:

```text
docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl
```

Run it after runtime changes, using exact top-8 source fallback and the 8 GiB
guard:

```bash
python3 tools/qwen_sparse_cached_generate.py \
  --benchmark-file docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --generate 32 \
  --q4-cache-mb 256 \
  --max-rss-gb 8 \
  --load-missing-experts \
  --direct-q4-experts \
  --native-q4-experts \
  --profile-timing \
  --out docs/plans/qwen3.6-runtime-benchmark-current.json
```

This benchmark hook is exact-runtime evidence only. It should be used before
more cache-policy tuning and before native layer-level MoE fusion comparisons.
The smoke artifact `docs/plans/qwen3.6-runtime-benchmark-smoke.json` ran two
one-token cases through the benchmark path: raw France generated ` Paris`,
unknown prose generated `,`, both stayed under the 8 GiB guard, and max RSS was
1,768,636,416 bytes. It reports `compression_candidate=false`.

`docs/plans/qwen3.6-runtime-benchmark-smoke-lowbitlinear1428.json` reruns the
same two smoke cases with the current exact native-lowbit baseline:
`--native-lowbit-linear --lowbit-linear-cache-mb 1428`. Raw France generated
` Paris` in about 10.42s at 3,022,454,784 bytes RSS; unknown prose generated
`,` in about 8.64s at 3,142,008,832 bytes RSS. Both rows executed every selected
expert exactly, had zero missing experts, used native lowbit linears, and had
zero lowbit cache evictions.

`docs/plans/qwen3.6-runtime-benchmark-first-token-lowbitlinear1428.json` applies
the same exact setting to all seven standard benchmark prompts for one generated
token each. All rows stayed under the 8 GiB guard, had zero missing experts,
executed selected experts exactly, and had zero lowbit cache evictions. The
first tokens were: raw France ` Paris`, raw fox ` jumps`, arithmetic `5` (the
known local source-quality failure), tool JSON `\n\n`, instruction France
`\n\n`, coding ` a`, and unknown prose `,`. Max RSS was 3,278,241,792 bytes.
Benchmark rows now include compact last-token route summaries. Each first-token
decision used 320 layer/expert slots, with 165-175 distinct expert IDs depending
on prompt; this is route-shape evidence for exact runtime work, not pruning
approval.

`docs/plans/qwen3.6-first-token-route-overlap-lowbitlinear1428.json` aggregates
those first-token route summaries. Across the seven prompts, the union is 1,664
layer/expert slots out of 2,240 selected slots. Only 5 slots are shared by all
seven prompts: `16:130`, `21:95`, `33:127`, `38:209`, and `9:95`. The histogram
by prompt count is 1,291 slots seen in one prompt, 255 in two, 68 in three, 27
in four, 16 in five, 2 in six, and 5 in all seven. The strongest pairwise overlap
is tool JSON vs instruction France at 156 shared slots / Jaccard 0.322. This is
route evidence for exact cache scheduling and prompt-local analysis, not a
compression approval.

`docs/plans/qwen3.6-first-token-shared-slot-route-matrix-card.json` combines that
route overlap with matrix stats from
`docs/plans/qwen3.6-first-token-shared-slot-matrix-card.json` for the five
shared-all slots. Q4 code entropy stays high at about 3.68-3.71 bits. Rank-128
energy ranges from about 0.469 to 0.582, and rank-256 from about 0.740 to 0.805.
The decision is exact cache/residency only: these are cross-prompt route anchors,
not low-rank or block-sparse compression approvals.

`docs/plans/qwen3.6-first-token-k192-coverage-lowbitlinear1428.json` classifies
every weighted first-token route slot against the current K192 manifest. K192
covered 1,930 of 2,240 selected slots and about 87.3% of normalized route mass.
The source-fallback side was 310 selected slots across rows and 271 unique slots
in union, roughly 457.3 MiB of exact q4 payload. Raw France and coding were the
worst of these first-token checks, each with about 19.3% route mass outside K192.
Exact mode must keep loading missing top-8 experts from source rather than
treating K192 retained mass as sufficient.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok.json`
profiles one exact native-q4 raw-France token with `--profile-native-breakdown`.
It generated ` Paris`, stayed under the RSS guard at 1,925,414,912 bytes, and
recorded 1,920 selected routed expert slots, all executed exactly. Of those,
1,585 were packed slots and 335 were source-fallback slots. Sparse MoE accounted
for about 10.02s. Its current phase split is about 1.08s norm/router/top-k,
5.65s routed loop, 2.74s shared expert, and 0.61s shared gate. Inside that
routed loop, packed q4 payload reads accounted for about 0.13s, source q4 cache
loads/get calls about 2.32s, and the fused native C q4 kernel counter accounted
for about 3.05s. The packed exact path now reuses the layer shard handle and
materializes contiguous layer-local slices instead of cloning every packed
payload. This points the next native work toward source-cache load reduction,
layer-level MoE fusion, shared-expert timing, and Python dispatch reduction.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedcache3072.json`
is the matching exact packed-cache control. With `--q4-cache-packed-experts`
and a 3,072 MiB packed q4 cache, the run still generated ` Paris`, stayed under
8 GiB at 2,191,474,688 bytes RSS, and executed all selected expert slots
exactly. It reduced packed q4 payload loads from 1,585 to 1,036 but increased
wall time to about 27.58s and sparse MoE to about 15.46s, so the global packed
cache is not a default speed path for this short smoke.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedlayer2048.json`
is the per-layer packed-cache control. It also preserved ` Paris` and exact
slot coverage, but wall time was about 25.85s and RSS rose to 2,424,242,176
bytes. It reduced repeated packed loads to the same 1,036 unique payload reads,
but cache overhead still lost to the simpler handle-reuse baseline.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1428.json`
is the tight native low-bit linear cache control. It adds
`--native-lowbit-linear --lowbit-linear-cache-mb 1428` to the exact native-q4
path and still generated ` Paris`, stayed under 8 GiB at 2,943,139,840 bytes
RSS, and executed all selected experts exactly. The lowbit cache loaded 310
entries, hit 1,550 times, and had zero evictions with 1,497,088,000 resident
bytes against a 1,497,366,528-byte budget. The latest profiled rerun was about
15.87s and now reports `native_moe_layer_calls=240`, `native_expert_calls=1920`,
`native_compute_s=7.81`, `native_python_dispatch_s_estimate=0.0069`, and
`q4_load_s=0.191`. The 768 MiB control remained exact but had zero cache hits
and 1,691 evictions; 1440 MiB and 1536 MiB were larger no-eviction controls.
This is exact runtime evidence only, and 1428 MiB remains the current tight
one-token lowbit-cache floor.

When a golden dump exists, use the comparator in plain mode:

```bash
python3 tools/qwen_compare_source_to_golden.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --golden-dir golden/qwen3.6-official \
  --rmsnorm-mode plain \
  --enforce
```

The comparator now requires local prompt token IDs, hidden traces, per-layer norm traces, router top-8 traces, and router weights by default. A tokenizer/template mismatch fails before logits are trusted.

Golden-teacher readiness is recorded in `docs/plans/qwen3.6-golden-teacher-readiness.json`:

- prompt-ID package is ready: 10 cases, max length 29, left padding, `add_special_tokens=false`
- copyable handoff bundle is ready: `docs/plans/qwen3.6-golden-teacher-handoff.tar.gz`; it now includes the fail-closed block-sparse probe plan, dry-run estimate, exact runtime invariant smoke, standard runtime matrix coverage, matrix-backed selector smoke, matrix extension-policy consistency audit, matrix-backed runtime smoke summary, arithmetic source-quality control, stale-ablation quarantine audit, and full 40-layer sparse-fidelity artifact used by status regeneration
- wrapper inspection passes: `Qwen3_5MoeForConditionalGeneration`, `tie_word_embeddings=false`, separate root `lm_head`
- sanity checking now requires `final_hidden_last.npy`, `per_layer_last_hidden_norms.npy`, `per_layer_router_top8.npy`, and `per_layer_router_weights.npy` by default
- local cheap checks passed for the prompt-ID dump, golden dump, sanity checker, wrapper inspector, and source-to-golden comparator
- `golden/qwen3.6-official` is still absent locally, so this remains the next external artifact

No new static K packs should be generated until that teacher comparison is settled. Cache-budget and route-hotspot work should stay limited to exact sparse runtime mechanics, not compression claims.

The cached sparse greedy path now exists for raw and no-thinking chat prompts, but it is still a probe. The next priority is importing the official golden dump and comparing the local plain-RMSNorm source against it before treating source quality as trusted.
