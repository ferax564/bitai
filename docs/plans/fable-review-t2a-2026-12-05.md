# T2-A forensic audit: verdict and findings

**Verdict: `CONDITIONAL ACCEPT (local fixes only)`.** All three gate verdicts stand and no re-run is needed. One P0 hygiene break must be fixed before commit: the edit to `tools/bench_m12_cpu_microbench.c` breaks M12's `verify_manifest`.

I had no shell or hash tool in this session, so I recomputed no SHA-256 and did not run `--verify-manifest`. Hash findings below come from comparing manifests against each other and reading sources; all arithmetic was recomputed by hand from the raw JSON.

## Ranked findings

| # | Sev | Finding | Fix |
|---|---|---|---|
| 1 | **P0** | M12 manifest is broken by the C edit (details in section 1). | Restore the M12 source bytes; move the T2-A variant to a new file; regenerate the T2-A manifest. No re-run. |
| 2 | P1 | Headline `f_state` = 1.44% is biased low. The tighter `gdn_only` arm gives 2.4% (95% CI 1.4–3.4%), and state ⊇ gdn. | Report `f` ≈ 2.4–2.7%, 95% upper ≈ 4%, `S_inf` ≤ 1.04. |
| 3 | P1 | The skip patch does not cover recurrent-state copy or glue ops, so `f_state` may be understated. | Add a caveat with the worst-case bound: `f` ≤ ~8%, `S_inf` ≤ 1.09. |
| 4 | P1 | The VM tool hash (`0e2ea099…`) exists only in report prose; no artifact stamps a tool hash. | Disclose as unverifiable; stamp `tool_sha256` in outputs next time. |
| 5 | P1 | M12's 1.893× `G_CPU` does not reproduce at the same size and flags here (0.965×). | Add a host-dependence note to the M12 record. |
| 6 | P2 | `s_real` (0.736 / 0.822) is a hot-loop number; in real decode the state is cold. | Reword; the gate is unaffected. |
| 7 | P2 | `G_CAP` letter-PASS is byte arithmetic on a derived GDN fixed cost, and Astra's full capacity gate is unreachable. | State this in §3 and §5. |
| 8 | P2 | Small errors: RSS note says 4T but the command uses `-t 8`; llama.cpp memory-log fields are all empty; GDN has 3 sizes, not 4; INT8 exponent metadata is undercounted 2×. | Text fixes. |
| 9 | P2 | The Qwen Q/K/V slice order in the fused conv was not checked against the transformers source. | One-line source citation. |
| 10 | P2 | `docs/plans/fable-review-t2a-2026-12-05.md` currently holds two CLI warning lines (one says the sign-in can end by 2026-12-07); the Astra review file is empty. | Strip the warnings; renew the login. |

## 1. Manifest, provenance, hygiene

- **M12 break (P0).** [results/m12_branch_a/manifest.json](results/m12_branch_a/manifest.json) pins `cpu_source` at `d0db77fe…`, and the provenance copy is 17,819 bytes. The T2-A manifest pins the same path at `b3ae7ad5…`, 17,988 bytes. Both cannot verify.
  - The current file has the `#ifndef NH/DK/DV` wrappers plus a comment; the provenance copy has plain `#define`s.
  - Two M12 checks fail: `tools/bench_m12_branch_a.py:981` (manifest hash) and `tools/bench_m12_branch_a.py:647` (`cpu_microbench.json` stamps `source_sha256` `d0db77fe…`).
  - Regenerating the M12 manifest would not fix the second check; only restoring the bytes does.
- **"Bit-for-bit M12 binary" claim.** Plausible, since the preprocessed tokens are identical without `-D` flags, but no artifact shows it. T2-A also built without M12's `-std=gnu11`.
- **T2-A manifest.** 30 files counted, zero weight files, zero home-path leaks (I grepped the results directory and the report). The manifest's tool hash `8be42dd9…` differs from the VM prefix, which is consistent with regeneration after the argparse edit.
- **Argparse edit.** `cmd` is optional and defaults to verify; no measurement code is touched in the current file.
- **Pins.** HF commit SHAs match between `logs/setup.log` (download revision) and [host_and_provenance.json](results/t2a_pretrained_screen/host_and_provenance.json). The three `config.json` hashes match the report.
- **Parity.** 8.1944 / 8.194049 − 1 = +0.0043%, confirmed. BF16 (+0.0104%), Q8_0 (−0.0311%) and Q4_K_M (+4.14%) also recompute. It is one 1,023-token chunk on the batched path.
- **Pre-registration.** Thresholds exist in `docs/plans/astra-road-to-10-2026-12-05.md` and `docs/plans/fable-road-to-10-2026-12-05.md` and match [gates.json](results/t2a_pretrained_screen/gates.json).

`★ Insight ─────────────────────────────────────`
- M12 hashes its C source in two places: the manifest and a stamp inside the result JSON. The second is why "just regenerate the manifest" cannot repair a shared-file edit.
- T2-A's results carry no tool stamp, so its tool provenance rests on prose. M12's pattern is the stronger one to reuse.
`─────────────────────────────────────────────────`

## 2. `G_SPEED`: KILL confirmed

- **Skip method.** [skip_patch.py](results/t2a_pretrained_screen/scripts/skip_patch.py) returns early in the ggml compute dispatch for the masked ops. That is valid as a "delete the op" timing; the paired `noskip` control uses the same binary.
- **Arithmetic.** All recomputes: `f_incl` 1.430%, `S_inf` 1.0145, `S_real` 0.9949 and 1.0069.
- **Noise.** The `skip_state` paired ratios have SD 0.029 over 8 rounds; one outlier round (0.958) coincides with VM drift. The 95% CI on `f` is about −0.9% to +3.8%. So `gdn_only` > `gdn+conv` is noise, and `gdn_only` is the better estimate.
- **BF16 4T (−1.08%).** Four rounds, SE about 2.2 pp. It is uninformative, not a measurement.
- **Uncovered ops.** The decomposition leaves about 3–4% unattributed. Even giving all of it to the recurrence, `f` ≤ ~8%. The gate needs `f` > 23.1%, so the margin is 3–6×.
- **Cross-check.** llama.cpp's GDN op costs about 0.87 ms; the M12 kernel at 18 layers is 0.107 ms hot and about 0.42 ms cold-scaled. The orders agree, and the state is cold in situ.
- **Composed GDN bound.** 24.797 ms rest and 1.068 ms state give 4.13% and 1.043×, confirmed. The param-proportional scaling is supported by Qwen itself: the head is 26% of params and 23% of time. With Q4-class weights `f` would be about 8% (1.09×), still a kill.
- **PyTorch run.** 9.31% and 1.103× recompute. Decode does not scale from 1T to 4T (234 ms both), so it is overhead-dominated and weak evidence.
- **Microbench.** 0.736 (Qwen 18L), 0.822 (GDN 24L), 1.050 (30L), 1.909 (128L) and 2.225 (64L) all match [microbench.json](results/t2a_pretrained_screen/microbench.json). All 42 bit checks pass.
  - GDN 24L FP32 scales 4.55× on 4 threads. That superlinear scaling means effective cache exceeds the guest-reported 32 MiB, so the regime labels are approximate.
- **Hidden-flaw check.** I found none that could move `f` toward 23%. Batched decode does not rescue it by my estimate (batch-1 is already near compute-bound); that is not measured.

## 3. `G_CAP`: letter-PASS confirmed, no value

- **Slopes.** 46.35 MiB/session measured vs 43.64 analytic at 2K; 119.3 vs 115.6 at 8K. Solving the two slopes gives 12.46 KiB/token of KV (analytic 12.29) and about 21.6 MiB context-independent, which confirms FP32 state.
- **Session counts.** All recompute: Qwen 222 / 276 / 276 / 314 (1.138×), falling to 49 / 50 at 16K (1.020×); GDN 207 / 388 / 387 / 686 (1.768×); the 9.17× row gives 1,215 (3.131×).
- **Caveats.** GDN fixed cost and overhead are borrowed from Qwen. The pass survives any per-session overhead up to 12 MiB. GDN's ratio is context-independent, not "at 2K". I did not check that arXiv:2612.02307 exists or claims 9.17×.
- **Call: skip the ≤4 h INT8 smoke test.**
  - Astra's full capacity gate also needs ≥1.25× completed tokens/s at the same p95.
  - This box produces about 27 tok/s at 4T, so 388 sessions are already compute-bound, and state bytes cannot raise tokens/s.
  - The best outcome is a ≤7.5 score dominated by published work.

## 4. `G_L1_ANAT`: KILL confirmed

- **Lag direction.** `lag_of_tap(j, W) = W−1−j`; the selftest asserts index 3 → lag 0 and index 2 → lag 1. The impulse check returns `{0:3, 1:2, 2:1, 3:0}` for all three models. The machinery check leaves only index 2 non-zero for the K lag-1 arm.
  - For the fla models the impulse runs through the tool's patched conv, not fla's original. Sane baseline PPLs (10.23 / 10.37) back the alignment.
- **Anatomy.** Confirmed from [taps.json](results/t2a_pretrained_screen/taps.json): Q at lag 0 in 18/18, 22/24, 20/24 layers; dom K = dom Q + 1 in 94.4% / 91.7% / 70.8%; K = V + 1 in 33% / 0% / 21%.
  - "Both K and V at lag 1" is clean for GDN-pure (24/24) and DeltaNet (20/24), but only 11/18 for Qwen. Qwen's late layers 16–22 put V back at lag 0, which is the M12 `L1` pattern.
- **Ablations.** Confirmed from [ablate.json](results/t2a_pretrained_screen/ablate.json): +58.7% (Qwen, DC-gain), +68.6% (GDN, raw), +82,730% (DeltaNet, raw).
  - The ≤ +3% projection half was close to unpassable without training, so it says nothing about trained `L1`. The report admits this.
  - The DeltaNet blow-up looks like dynamics breakage, not lag evidence.

`★ Insight ─────────────────────────────────────`
- My reading, not measured: delaying both K and V by one token makes the write strictly past, so a query cannot retrieve its own value. That is read-before-write, not the K-shifted association `L1` encodes.
- If that holds, it matters for Track 1: readout would not wait on the update path. It is worth a paragraph in the wiring appendix, labelled as a hypothesis.
`─────────────────────────────────────────────────`

## 5. Track 2 disposition

**Close Track 2 CPU systems cleanly and put remaining VM capacity into Track 1 (`T1-A` + `T1-B` + `T1-C`).**

- **Speed:** dead by 3–6× under worst-case assumptions.
- **Capacity:** passes a byte-ratio screen; the full gate is unreachable on a compute-bound box.
- **`L1`:** the anatomy criterion fails on all three checkpoints. Freeze Track 2 at 6–7 per Fable's pivot trigger and carry the Q0/K1/V1 observation into Track 1 as a wiring appendix.
- **Remaining CPU angle:** none worth a VM under Track 2. The real decode bottleneck found here (LM head 23%, weight GEMVs 66%) is a different project.
- **Before commit:** fix P0, then apply the P1 text edits.

Not checked: any SHA-256 recomputation, `--verify-manifest` on either milestone, the llama.cpp source at the pinned commit, and the arXiv citation. Risk to know: until the M12 C file is restored, M12's verify fails for anyone who runs it.
