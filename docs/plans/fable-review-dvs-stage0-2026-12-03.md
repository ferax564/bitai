# Audit: Track 1 DVS128 `A0` Stage-0 KILL: **ACCEPT KILL**

Read-only audit: no shell here, so SHA-256/byte sizes not recomputed and `--train`/`--eval` not executed. Everything else read or re-derived by hand.

**1. Integrity**
- File set: OK. 7 files + `manifest.json` on disk, matches [manifest.json](results/dvs_a0_idle_skip/manifest.json) exactly.
- SHA-256/sizes: **not verified**. Only `selftest_report.json` hand-counted = 32 bytes, matches. Run `python tools/bench_dvs_a0_idle_skip.py --verify-manifest`.
- Binaries: 0 `.pt`/`.npy`/`.npz`/`.pth`/`.ckpt` under `results/dvs_a0_idle_skip/`.
- Home-path leaks: 0 hits for `/Users/`, `/home/`, `/root/` in tool, report, results. Only `~/dvs_data` (tilde, fine).
- Splits: OK. `FIT/VAL/TEST = range(1,20)/(20,24)/(24,30)` at [tools/bench_dvs_a0_idle_skip.py:50](tools/bench_dvs_a0_idle_skip.py#L50); asserts on 29 subjects and 24 official test dirs at [:263](tools/bench_dvs_a0_idle_skip.py#L263). [test_streams.json](results/dvs_a0_idle_skip/test_streams.json) holds 264 entries, user24–29 only.
- Proxy fit on fit, λ and τ picked on val ([:190](tools/bench_dvs_a0_idle_skip.py#L190)). Test picks best of three validated filters, which biases toward PASS, so KILL is conservative.
- Exit on KILL: `gated_stage` raises `SystemExit(3)` at [:365](tools/bench_dvs_a0_idle_skip.py#L365). Missing pregate JSON gives traceback, also non-zero.
- Self-test 10/10, hygiene report `ok`, no problems.

**2. Numbers and physics** (report vs [stage0_pregate.json](results/dvs_a0_idle_skip/stage0_pregate.json))
- Raw median silent 0.00%: OK (mean 0.016%, max 0.91%, 293 / 1,793,601 empty bins).
- Best gate τ=16, 1.36%: OK (val acc 66.48% vs raw 67.05%, −0.57 pp; retention 98.94%).
- Ceiling 1.014× median / 1.067× aggregate: re-derived, `1161.7 / (0.9864·1156.25 + 5.46) = 1.0138` and `1/(1 − 0.0627·0.995) = 1.0666`.
- Step energy: 43.25 mW × 24.84 µs = 1,074.3 nJ, plus 512 × 4 × 1 mW × 40 ns = 81.9 nJ, total 1,156.2 nJ. OK.
- Retention: 0.441 + 128 × 0.0403 = 5.599 µW, so 5.6 nJ per idle ms. OK.
- Un-gated 1.000×: OK after rounding (1.0004 aggregate, 1.0001 median).
- Sweep claims OK: τ=48 −14.8 pp, τ=64 −22.2 pp, c=8 −12.5 pp. Deadline 380 × 40 ns + 24.84 µs = 40.04 µs.
- Caveats honest: pre-segmented mirror stated in JSON `meta.stream_unit` and report caveat 1.

**Nits, none flip verdict**
- Val is 176 segments, so 1 pp tolerance = 1.76 samples; curve non-monotonic (τ=24 62.5%, τ=32 64.2%). Selection noisy, but margin to 50% is ~35×.
- `--verify-manifest` globs only `*.pt` ([:488](tools/bench_dvs_a0_idle_skip.py#L488)) and leak-checks only the manifest. Report file not in manifest.
- Caveat 1 says half-gap stream "tops out near 2×", which is above the 1.5× bar. So the kill covers gesture segments, not full recordings. My estimate (unverified): 1,794 s / 24 test recordings ≈ 75 s gesture per recording, gaps likely < 50%, and subjects move in gaps. Median gate would still fail.
- Finer bins (toward 25 µs step floor) not discussed. They raise silent fraction but multiply step count; absolute J/decision gets worse. One sentence in caveat 3 would close it.
- "12 min large VM" and "nothing committed" unverifiable from here.

`★ Insight ─────────────────────────────────────`
- With 5.6 nJ idle vs 1,156 nJ step, ceiling ≈ `1/(1−s)`. 1.5× needs s ≈ 33% skippable after `L_f` flush; 10× needs 90%. Workload duty cycle is the only lever.
- Pre-segmented clip datasets are structurally blind to idle: segmentation deletes the thing idle-skip monetises. Same trap in Speech Commands, SHD, N-MNIST.
- Val gated silence (5.3%) is 4× test (1.4%): subject/lighting variance is large, so future Stage-0 should report per-subject spread.
`─────────────────────────────────────────────────`

**3. Verdict: ACCEPT KILL** (conditional on `--verify-manifest` passing locally).

Replacement after `M10b-route`: do not rescue DVS Gesture with full recordings. Pick a stream where the deployed duty cycle is the benchmark:
- **Primary: MLPerf Tiny streaming wake-word.** Long continuous audio, false accepts/rejects scored over the stream, energy per inference already its currency. Needs a delta/level-crossing front end so `n·Δλ` skip has events to skip.
- **DVS-native fallback: a static-camera set such as eTraM** (roadside traffic). Reuses this tool; idle is real when the road is empty.

Both named from memory: check availability, licence and splits. Run `--stage0` on fit/val subjects first with the same 50% / 1.5× gates; zero training before PASS.

Skipped: hash recompute, executing the tool, git state, `dataset_digests.json` per-file split check (trusted code asserts). Risk: if `--verify-manifest` fails, integrity section is void.
