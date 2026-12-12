Audit finished; last spot checks done (repack logs, versions, baseline PPL log, C++ dump cross-check). Read-only: nothing modified, no VM run.

## Verdict

**HOLD the push, small fixes first. Evidence itself is sound; commit after fixing 1–4.** No fabricated or inconsistent number found. Problems are wording, one wrong claim, and verify-tool gaps.

Fixes before commit:
1. **Patch size claim wrong.** Report says +134/−1. `results/m11a_head_diet/versions.json` diffstat says `140 insertions(+), 1 deletion(-)`, and patch hunk headers agree with 140. Fix report.
2. **H1 speed wording.** "PASS ≥1.25×" is at threshold, not separated from it. Say "1.27× median, at gate; ≥1.15× robust".
3. **VM home paths in committed evidence.** `/home/user` appears 258 times across 91 files, including `results/m11a_head_diet/report_tables.md` and `downstream_raw.json`. Not macOS leak, but verify only checks macOS prefix. Either scrub or state as accepted.
4. **Reproduce block path.** Report uses `tools/bench_m11a_head_diet.py`; repo path is `tools/m11a_head_diet/bench_m11a_head_diet.py`.
5. Nice-to-have: add `logs/bench/gate_interleaved.jsonl` to `required_cells` in verify (verdicts rest on it, yet verify passes without it).

## 1. Manifest and reproducibility

- **Count:** manifest has 148 file entries + 9 `models_not_committed`; disk has 148 files. Match.
- **macOS home leak:** 0 hits in `results/m11a_head_diet/`, `tools/m11a_head_diet/`, report.
- **Exit codes:** strict. `verify` returns 1 on mismatch, unlisted file, leak, or missing cell; `sys.exit(main())`.
- **Not verified by me:** sha256 and byte sizes. No shell here, so I could not recompute any hash. Run `--verify-manifest` yourself before push.
- **Cross-file consistency:** model hashes and sizes agree across `versions.json`, `manifest.json`, `logs/aux/repack_q8_0.json`, `logs/aux/repack_q4_0.json`.
- **Gap:** `cmd_report` reads VM work-dir layout, not committed `results/` layout. Report tables not regenerable from committed evidence as-is.

## 2. H1 (Q8_0 / Q4_0 head)

- **Body preservation: holds.** Repack copies tensor spans verbatim, re-parses output, compares SHA-256 of every non-head span. Both repack logs show `n_body_tensors: 331`, `body_sha256_all_match: true`, same digest `79f8451f…`. Nit: checks are `assert`, so `python -O` disables them silently.
- **Format: standard.** Quantized by gguf-py reference quantizer, loaded by unpatched binary. Nit: `general.file_type` KV left stale.
- **Quality: solid.** PPL +0.015%, head rel RMSE 0.0057, downstream drop 0.
- **Speed: narrow.** Recomputed 8 paired rounds: 1.240, 1.337, 1.274, 1.109, 1.266, 1.274, 1.328, 1.214. Median 1.270 confirmed, mean ≈1.255, 3 of 8 rounds below 1.25. Gate passes by rule, but "≥1.25×" not statistically established. Sequential 1.339× is the less trustworthy number.
- **Q4_0:** fails on PPL +3.57%, correctly reported.
- **Low baseline (PPL 77.3, confirmed in `logs/ppl_fp16.log`):** does not invalidate deltas. Same body, same tokens, same eval path on both arms. It is a caveat for internal use and a blocker for upstream: degraded eval stack (tokenizer override `llama-bpe` is prime suspect) could mis-state head sensitivity.

`★ Insight ─────────────────────────────────────`
- Paired interleaved rounds cancel slow VM drift, but each ratio still carries noise from both arms. Round 4 (1.109) is fastest fp16 run meeting slowest Q8_0 run: one noisy pair moves median little, mean a lot.
- Gate at 1.25 with estimate 1.27 and ~0.03 standard error is coin-flip-adjacent. Pre-registered gate passed honestly; claim strength should still follow interval, not point.
`─────────────────────────────────────────────────`

## 3. H2 (shortlist patch)

**Thread safety: no race in op logic.** `m11a_topk` strides disjoint columns; `m11a_rerank` gives each thread a disjoint vocab range; dump only from thread 0; `call_once` guards load.

**Robustness defects (fine for experiment, not mergeable):**
- No shape check: `v->ne[0]` vs `n_embd`, `sk->ne[1]` vs `n_vocab`, `v` type. Wrong sidecar gives out-of-bounds read.
- Process-global singleton: one sidecar for every model and context in process.
- Context, gguf, buffer never freed; dump file never closed or flushed.
- NaN scores break `nth_element` ordering, then `GGML_ASSERT(n == M)` aborts.
- LoRA on `tok_embd` silently bypassed.
- At decode (T=1) top-M runs on one thread: likely part of why 1.61× falls short of 1.70×.

**numpy cross-check: validates.** `shortlist_recall.json` shows `cpp_set_overlap` 0.9999969; C++ fallback PPL 118.0547 in `logs/dump_test.log` vs numpy 118.06. Covers stage-1 selection and end-to-end logits. Does not cover `ninf` path timing or multi-context use.

**Calibrated vs plain SVD:**
- Headline 94.0% → 98.97% mixes ranks: plain r=256 vs calibrated r=128. Calibrated r=256 is 99.68%. State same-rank comparison.
- Calibration is in-domain (wikitext train, wikitext test), 8,192 samples for 2560² covariance. Recall likely optimistic off-domain.
- Selection rule coded and uses disjoint train tail. But earlier pilot saw test metrics before final run; same config picked. Disclose.

**Verdict NEITHER: honest and correct.** Speed 1.606× confirmed (6 of 8 rounds below 1.70, all above 1.30). Recall miss 98.97% vs 99.0% is within sampling noise (~0.16 pp SE on 4,080 targets), so recall alone would not sink it. HellaSwag −3.2 pp and fallback PPL +23.6% do. Gap: H2 gate has no PPL criterion.

`★ Insight ─────────────────────────────────────`
- Plain SVD minimizes error over all directions of `E`; hidden states occupy few of them. Whitening by `C^{1/2}` spends rank where `h` lives, hence big recall jump at half rank.
- Top-40 recall measures candidate set, not probability mass. `approx` fill leaves 126k tokens with sketch-quality logits, so full-vocab PPL and multiple-choice scoring degrade even at 99% recall.
`─────────────────────────────────────────────────`

## 4. Upstream readiness (microsoft/BitNet)

**Not PR-ready.** Q8_0 head needs no code patch, which is strong. Missing:
- **Single airtight check: explain baseline PPL 77.3.** Rerun fp16 and Q8_0 with default tokenizer (no `--override-kv`) or against reference numbers for this model; show Q8_0 delta survives at healthy baseline. Without it, maintainer's first question kills the PR.
- Second: one ARM NEON run. bitnet.cpp audience is largely ARM; x86 AVX-512/VNNI result may not transfer.
- Third: quiet bare-metal speed number, since 1.27× on noisy VM invites doubt.

## Track 2 CPU impact: **4/10**

- Real, free, lossless win: ~1.2–1.3× decode at 4T, 308 MB smaller file, zero code. That part alone is 5.
- Marked down: one CPU, one model, tied head only, speed at threshold, ARM unknown, baseline unexplained.
- Shortlist adds nothing shippable yet: 1.6× with measurable quality loss.

Skipped: sha256/size recomputation (no shell), name-by-name manifest-vs-disk diff, full read of `ppl_raw.json`, `downstream_raw.json`, `bench_raw.json`, `vm_setup.sh`, `vm_prep.sh`.
Risk: if `--verify-manifest` fails locally or tokenizer override proves to be cause of PPL 77.3, H1 quality numbers need rerun before any upstream claim.
