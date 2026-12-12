**ACCEPT KILL for pre-segmented DVS128 Gesture.** Both Stage-0 gates failed on held-out subjects. The best validated filter yielded **1.36% median silence** against a 50% requirement and a **1.014× median energy ceiling** against a 1.5× requirement. [Stage-0 verdict](results/dvs_a0_idle_skip/stage0_pregate.json)

### Package integrity

- The results directory contains exactly seven listed files plus `manifest.json`. I verified all seven SHA-256 digests and byte sizes, and the benchmark tool’s SHA-256. [Manifest](results/dvs_a0_idle_skip/manifest.json)
- I found **0 `.pt` files, 0 `.npy` files, and 0 absolute home-path leaks** in the audit scope. The recorded self-tests passed 10/10, and the hygiene report lists zero problems. [Self-tests](results/dvs_a0_idle_skip/selftest.json) · [Hygiene report](results/dvs_a0_idle_skip/selftest_report.json)
- The 1,341 segment paths confirm disjoint subjects: fit `user01–19` (901), validation `user20–23` (176), and test `user24–29` (264). The test-stream list matches the held-out paths exactly. [Dataset digests](results/dvs_a0_idle_skip/dataset_digests.json) · [Test streams](results/dvs_a0_idle_skip/test_streams.json)
- I invoked `--train` and `--eval` separately. Both read the frozen KILL verdict, printed `REFUSED`, and **exited 3** before starting model work. [Benchmark tool](tools/bench_dvs_a0_idle_skip.py)

### Stage-0 numbers and physics

- **Raw silence:** I recovered **293 empty bins out of 1,793,601** from the per-stream records. The median segment had **0.00%** empty 1 ms bins. [Test streams](results/dvs_a0_idle_skip/test_streams.json)
- **Validated gate:** Sensor `τ=16` retained **98.94%** of test events and yielded **1.36% median silence**. Its validation proxy scored 66.48% versus 67.05% raw, within the allowed 1 percentage point. This measures proxy quality; A0 was never trained. [Sweep and retention](results/dvs_a0_idle_skip/report_tables.md) · [Summary](results/dvs_a0_idle_skip/summary.json)
- **Clock-gated ceiling:** One resident head draws **5.599 µW** in retention, or **5.599 nJ per idle millisecond**, versus **1,156.2 nJ per step**. With zero filter-flush delay, modeled `E_off/E_on` is **1.014× median / 1.067× aggregate**. Genuine idle bins would be cheap; these clips contain too few. [Energy model and tables](results/dvs_a0_idle_skip/report_tables.md)
- **Ungated sensitivity:** The aggregate ratio is **1.0004×**, which rounds to the reported **1.000×**. These are modeled ceilings anchored to post-route power. End-to-end joules per decision remain unmeasured. [Energy tables](results/dvs_a0_idle_skip/report_tables.md)
- **Scope:** The tonic/figshare mirror contains labeled gesture segments and omits inter-gesture pauses. The original continuous recordings were unavailable to this run, so their idle fraction remains unknown. [Report caveats](docs/plans/dvs-a0-idle-skip-report.md#caveats-honest-limits-of-this-kill)

### Track 1 after `M10b-route`

I’d benchmark **continuous doorway-entry detection with a fixed event camera**, using uninterrupted, timestamped sessions that retain empty-room periods, lighting changes, and nuisance motion. Apply the same 1 ms silence and energy gates to held-out sessions before training; if they pass, compare joules per correct entry detection at matched recall and false alarms per hour. [Track 1 report](docs/plans/dvs-a0-idle-skip-report.md#what-this-means-for-track-1)