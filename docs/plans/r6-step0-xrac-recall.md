# Round 6 — Step 0: Two-Seed Associative Recall & LM Verification for `XRAC` and `XRA`

- **Date:** 2026-11-29
- **Hardware:** `boat.dev` `small` VM `r6-step0-xrac` (`bx_ac2tb38t`, 2 vCPU / 4 GB + 2 GB swap), PyTorch `2.15.0+cpu`, NumPy `2.5.4`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. VM is **stopped** (`boat info` → `stopped`; `boat list --all` shows `r6-step0-xrac stopped`). `bx_xae4e3df` not touched.
- **Script:** `tools/bench_r5_m3_ablation.py`, unmodified (VM copy sha256 `daf4f7ab…c480` == local).
- **Data:** `text8` from `mattmahoney.net`, `100,000,000` bytes, sha256 `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7` (verified).
- **Config (all jobs):** `--d 192 --steps 1200 --recall-steps 1200` (same as Round 5 Bet B1).
- **Raw outputs:** local copy at `/tmp/r6_step0_out/r6/{out,log}` (JSONs + logs + `XRAC_lm_s1.pt`).

---

## TL;DR — **PASS: use `XRAC`**

| Gate | Result | Verdict |
|---|---|---|
| **Astra recall:** `XRAC` lag-256 `≥ 85%` on each seed | s0 **`98.83%`**, s1 **`100.0%`** | **PASS** |
| **Fable local-byte-decoder:** `XRAC` lag-32 `≥ 95%` | s0 **`100.0%`**, s1 **`100.0%`** | **PASS** |
| **2-seed LM vs `M1`** | `XRAC` **`2.1303`** mean (spread `0.0151`) vs `M1` `2.1272` (spread `0.0206`): **`+0.0031`** BPB, inside seed noise | **PASS** (parity, not a win) |
| **2-seed LM vs `XRA`** | `XRAC` s0 `2.1227` vs `XRA` s0 `2.1471`: **`−0.0244`**; `XRAC` 2-seed mean still `−0.0168` below `XRA` s0 | **`XRAC` better** |
| **`XRAC` `int32` forward parity, seed 1** | `int` BPB `2.1377` vs sim `2.1378` (**Δ `−0.00006`**), argmax agree `99.918%`, `max|int| = 22,739,305 < 2^31` | **PASS** |
| `XRA` recall seed 1 (for completeness) | `100.0% / 100.0% / 100.0%` (s0 was also 100/100/100 in R5) | `XRA` 2-seed recall confirmed |

**Verdict: PASS — `XRAC` (`fixR + fixA + fixC`) is the zero-multiply candidate going forward.** Recall holds on both seeds, LM BPB is at `M1` parity on 2 seeds and clearly ahead of `XRA`, and the pure-`int32` forward matches the STE sim on the new seed. No reason to fall back to `XRA`.

**Correction to Round 5:** R5 reported `XRAC` as `−0.0045` *better* than `M1` mean using only seed 0. With seed 1 added, `XRAC` is **`+0.0031` worse** on the mean (s0 `+0.0058`, s1 `+0.0003` per-seed vs `M1`). Correct claim: **matches `M1`**, does not beat it.

---

## 1. LM results (`text8`, val BPB)

| Arm | Zero-mul | s0 | s1 | 2-seed mean | Spread (`|s1−s0|`) | Δ mean vs `M1` |
|---|---|---|---|---|---|---|
| `M1` (anchor, R5) | No | 2.1169 | 2.1375 | **2.1272** | 0.0206 | — |
| **`XRAC`** | **Yes** | 2.1227 (R5) | **2.1378** (new) | **2.1303** | 0.0151 | **+0.0031** |
| `XRA` (R5) | Yes | 2.1471 | — | 2.1471 (1 seed) | — | +0.0199 |

`XRAC` seed 1 detail: train BPB (first 50k) `1.7763`, params `1,280,448`, train `1184.7 s`. Retention histogram: `37.8%` of channels at `a = 0.25` (the `fixR` fast-forget level), consistent with R5's `39.6%`.

## 2. `int32` forward parity — `XRAC` seed 1

| Metric | Value |
|---|---|
| Pure `int32` BPB | 2.1377 |
| Δ vs STE-sim BPB | **−0.00006** (R5 seed 0: −0.00059) |
| Argmax agreement | 0.99918 |
| `max |int|` | 22,739,305 (~1.06% of `2^31`) |
| `int32_safe` | `true` |

## 3. Associative recall (lag 32 / 128 / 256, `n = 512`)

| Arm | Seed | lag-32 | lag-128 | lag-256 | Source |
|---|---|---|---|---|---|
| **`XRAC`** | 0 | **100.0%** | **100.0%** | **98.83%** | new (solo rerun, see §4) |
| **`XRAC`** | 1 | **100.0%** | **100.0%** | **100.0%** | new |
| `XRA` | 0 | 100.0% | 100.0% | 100.0% | R5 |
| `XRA` | 1 | **100.0%** | **100.0%** | **100.0%** | new (solo rerun, see §4) |
| `M1` | 0 / 1 | 94.7 / 52.7% | 94.1 / 48.8% | 92.2 / 47.5% | R5 |

Both zero-multiply arms beat `M1` on recall on both seeds; `M1` seed 1 is the unstable one.

## 4. Run log and deviations from the plan

- **Planned:** 2 waves × 2 parallel jobs. **Actual:** 4 waves, because **recall jobs got OOM-killed (`rc=137`) during `eval_recall` when they ran alongside another job's eval** on the 4 GB VM:
  - Wave 1 (20:06–20:27 UTC): `XRAC recall s0` **killed** at the end of training (step 1199, in eval); `XRAC recall s1` finished (it survived once s0 had released its memory).
  - Wave 2 (20:27–20:47): `XRAC lm s1` OK; `XRA recall s1` **killed** in eval while the LM job was evaluating too.
  - Wave 3 (20:47–21:05): `XRAC recall s0` rerun **solo**: OK.
  - Wave 4 (21:05–21:22): `XRA recall s1` rerun **solo**: OK.
- **Cause:** `eval_recall` runs all `n = 512` sequences in one forward pass, so one process peaks near 2 GB RSS. Two such peaks at once, plus training state, go past 4 GB + 2 GB swap. The harness was not edited (file-ownership rule). The reruns use the same seed and code path, so they are valid replacements.
- **For future `small`-VM runs:** run recall jobs one at a time, or pair a recall job only with a job that is still training, never with one that is evaluating. Otherwise use a `default` VM (8 GB), as R5 did.
- **Throughput:** ~0.85–1.0 s/step per single-thread job on the `small` VM (~17–21 min per 1,200-step job).
- Jobs were awaited on explicit PIDs (`wait $A; wait $B`) in a detached driver script; no `wc -l` polling.

## 5. Next step

Use `XRAC` as the zero-multiply backbone in later Round 6 steps. When reporting it, use the 2-seed numbers (`2.1303 ± 0.0076` half-spread, `M1` parity) rather than the R5 seed-0 "better than `M1`" claim. A 3rd seed would be needed to say whether `XRAC` and `M1` actually differ on LM: the current gap (`0.0031`) is well below the seed spread (`0.015–0.021`).
