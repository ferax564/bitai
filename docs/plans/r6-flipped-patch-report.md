# Round 6 — The Flipped BitAi Architecture: Global Patch Attention (`16 / 32` B) + Local Byte Decoder (`V = 256`)

- **Date:** 2026-11-29
- **Code:** `tools/bench_r6_flipped_patch.py` (raw JSONs archived at `/tmp/r6fp/{bench_gpu,bench_cpu,bench_hybrid,train_*_s0}.json`).
- **Execution note:** Step 1 (`16 KB` decode ceiling on GPU, CPU, Hybrid) and **all 6 Seed-0 converged training runs** (`A_s0`, `B16_s0`, `C16_s0`, `D_s0`, `B32_s0`, `C32_s0`, 1,500 steps = `49.15M` raw bytes each) completed cleanly on M3 Pro MLX (`< 2.7 GB` MLX peak, `< 0.78 GB` RSS). Seed-1 runs were stopped early at user request when switching the Mac to battery (0 local compute jobs running).

---

## TL;DR Verdicts

| Gate | Measured Result | Verdict |
|---|---|---|
| **Step 1 Speed-Ceiling Gate** (local byte decoder + `V=256` head `< 10%` of Dense wall time at `16 KB` raw context) | **CPU**: `B_P32_fp_L1_d128` local = `0.060 ms/B` = **`1.6%`** of Dense `V=4096` (`1.4%` of `V=32,768`). `C_P32_xrac_L1_d128` local = `0.073 ms/B` = **`1.9%`**.<br>**Hybrid (GPU global + CPU local)**: local = `0.060 ms/B` = **`9.7%`** of GPU Dense `V=4096` (**`7.6%`** of `V=32,768`). | **PASS** (both CPU & Hybrid!) |
| **End-to-End Inference Speed (`16 KB` raw context, batch-1)** | **CPU**: `P32_L1_d128` hits **`4,220 B/s` (`15.9×` vs `V=4096`, `18.6×` vs `V=32,768`)** (`XRAC`: `4,084 B/s` = **`15.4× / 18.0×`**). `P16_L2_d128` hits `2,002 B/s` (`7.6×`).<br>**Hybrid (GPU global + CPU local)**: `P32_L1_d128` hits **`8,327–10,752 B/s`** (**`5.2–6.7×` vs GPU `V=4096`, `6.6–8.6×` vs GPU `V=32,768`**). | **STRONG PASS (CPU `15–18×`) / PASS (Hybrid `5–8.6×`)** |
| **Step 2 Validity Gate** (`Arm A` beats `Arm D` by `≥ 0.03` test BPB & converges) | `Arm A` (`Dense-BPE-4096`, `49.0M` B): **`1.5347` val / `1.6334` test** vs `Arm D` (`Local-Only`): `1.9081` val / `2.0011` test (**`−0.373` BPB** margin!). | **PASS** (valid converged regime!) |
| **Step 2 Quality Gate (`B ≤ A + 0.03`, `C ≤ B + 0.02`)** | `B16`: **`1.9076` val / `2.0152` test** (`+0.382` vs `A`, **identical to `Local-Only` `D`**!). `B32`: `1.9159 / 2.0215`. `C16 (XRAC)`: **`2.2298 / 2.2990`** (`+0.322` worse than `B16`). `C32 (XRAC)`: `2.2199 / 2.2977`. | **KILL (as wired)** — Fable's `D` within `0.02` of `B` kill rule fires! |
| **Root-Cause Diagnosis** | Two distinct failures exposed: (1) **Global-path saddle point**: zero-initializing `self.proj = mx.zeros(...)` combined with a continuous stateful MLGRU local decoder trapped the global backbone near init (`proj` RMS = `0.0084`, `emb_g` RMS = `0.0201` vs `emb_l` `0.0760`), so `B16/B32` trained as `Local-Only` (`D`). (2) **Tiny-width ternary capacity tax**: at `d_local = 128`, ternary zero-multiply `XRAC` (`C16`, `2.230`) loses `+0.322` BPB against full-FP16 `B16` (`1.908`) — confirming ternary weights need wider `d` (e.g. `≥ 256–384`) or FP weights in a tiny `328K`-param local decoder. | **DIAGNOSED** |

---

## 1. Step 1 — Batch-1 Decode Speed Ceiling at `16 KB` Raw Context (`16,384` B = `4,230` BPE Tokens)

Measured over 256 sequential continuation bytes (67 BPE tokens for Dense; test `3.849 B/tok`). `sync1` = sync every byte/token; `syncP` = sync once per patch (amortizing host sync).

### A. CPU Decode (`bench_cpu.json` — real hardware ceiling without Metal tiny-kernel launch overhead)

| Arm | Params | Local-only `ms/B` (% of Dense V4K) | Full `ms/B` (`sync1`) | **`bytes/sec` (`sync1`)** | **vs Dense `V=4096`** | **vs Dense `V=32,768`** |
|---|---:|---:|---:|---:|---:|---:|
| `A_dense_V4096` | 17.3M | — | 3.778 | 264.7 | 1.00× | — |
| `A_dense_V32768` | 39.3M | — | 4.408 | 226.9 | — | 1.00× |
| `B_P16_fp_L1_d128` | 17.6M | 0.060 (**1.6%**) | 0.469 | 2,133 | **8.06×** | **9.40×** |
| `B_P16_fp_L2_d128` | 17.7M | 0.087 (**2.3%**) | 0.499 | 2,002 | **7.56×** | **8.83×** |
| `C_P16_xrac_L2_d128` | 17.7M | 0.112 (**3.0%**) | 0.518 | 1,930 | **7.29×** | **8.50×** |
| **`B_P32_fp_L1_d128`** | 20.7M | 0.060 (**1.6%**) | 0.237 | **4,220** | **15.94×** | **18.60×** |
| **`C_P32_xrac_L1_d128`** | 20.7M | 0.073 (**1.9%**) | 0.245 | **4,084** | **15.43×** | **18.00×** |
| `B_P32_fp_L2_d128` | 20.9M | 0.086 (**2.3%**) | 0.265 | 3,772 | **14.25×** | **16.63×** |
| `C_P32_xrac_L2_d128` | 20.9M | 0.109 (**2.9%**) | 0.289 | 3,462 | **13.08×** | **15.26×** |

### B. GPU vs Hybrid (GPU Global + CPU Local) Decode (`bench_gpu.json` & `bench_hybrid.json`)

On M3 Pro GPU, pure-GPU byte decode is Metal-launch-bound (`0.24–0.37 ms/B` local-only). Moving the tiny `328K`-param local byte decoder to CPU while keeping the 17M global backbone on GPU (**Hybrid**) cuts local latency `4×` (`0.060 ms/B`) and unlocks **`5.2–8.6×` over GPU Dense**:

| Arm | GPU `B/s` (`sync1 / syncP`) | Hybrid Local `ms/B` (% of GPU Dense V4K) | Hybrid `B/s` (`sync1 / syncP`) | **Hybrid vs GPU Dense `V=4096`** | **Hybrid vs GPU Dense `V=32,768`** |
|---|---:|---:|---:|---:|---:|
| `A_dense_V4096` (GPU) | 1,613 / 1,660 | — | — | 1.00× | — |
| `A_dense_V32768` (GPU) | 1,257 / 1,282 | — | — | — | 1.00× |
| `B_P16_fp_L1_d128` | 2,996 / 6,414 | 0.061 (**9.8%**) | 5,952 / 7,010 | 3.69× / 4.22× | 4.73× / 5.47× |
| `B_P16_fp_L2_d128` | 2,528 / 5,213 | 0.084 (13.6%) | 4,853 / 5,931 | 3.01× / 3.57× | 3.86× / 4.63× |
| **`B_P32_fp_L1_d128`** | 3,478 / 9,598 | 0.060 (**9.7%**) | **8,327 / 10,752** | **5.16× / 6.48×** | **6.62× / 8.39×** |
| **`C_P32_xrac_L1_d128`** | 3,182 / 8,480 | 0.072 (11.7%) | **7,607 / 8,801** | **4.72× / 5.30×** | **6.05× / 6.87×** |
| `B_P32_fp_L2_d128` | 2,867 / 7,121 | 0.087 (14.0%) | 6,996 / 7,950 | 4.34× / 4.79× | 5.56× / 6.20× |
| `C_P32_xrac_L2_d128` | 2,418 / 6,036 | 0.114 (18.5%) | 5,747 / 6,167 | 3.56× / 3.72× | 4.57× / 4.81× |

**Takeaway:** The Flipped Byte-Decoder architecture **decisively solves the `V=32,768` Amdahl wall** — hitting **`15–18×` on CPU** and **`5.2–8.4×` on Hybrid Apple Silicon** at `16 KB` context!

---

## 2. Step 2 — Converged Training Results (`text8[0..50M]`, 1,500 Steps = `49.15M` Raw Bytes, Seed 0)

All arms trained with `B = 32`, `1,024` raw bytes/seq (`256` BPE-4096 tokens for `A`), cosine LR (`lr = 6e-4`, `lr_local = 3e-3` for patch arms).

| Arm | Config | Params | Wall time (`s`) | Step speedup vs `A` | Final Val BPB | **Untouched Test BPB** | Δ Test vs `A` | Δ Test vs `D` (`Local-Only`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`A` (`Dense-BPE-4096`)** | 8L `d=384` | 17.3M | 416.7 | 1.00× | **1.5347** | **1.6334** | — | **−0.3677** |
| `D` (`Byte Local-Only`) | 2L `d=128` FP MLGRU (`g_m=0`) | 0.33M | 94.2 | 4.42× | 1.9081 | 2.0011 | +0.3677 | — |
| `B16` (`Patch-16 + FP`) | 8L `d=384` + 2L `d=128` FP | 17.7M | 207.7 | 2.01× | 1.9076 | 2.0152 | +0.3818 | **+0.0141 (dead global!)** |
| `B32` (`Patch-32 + FP`) | 8L `d=384` + 2L `d=128` FP | 20.9M | 173.0 | 2.41× | 1.9159 | 2.0215 | +0.3881 | **+0.0204 (dead global!)** |
| `C16` (`Patch-16 + XRAC`) | 8L `d=384` + 2L `d=128` XRAC | 17.7M | 213.4 | 1.95× | 2.2298 | 2.2990 | +0.6656 | +0.2979 |
| `C32` (`Patch-32 + XRAC`) | 8L `d=384` + 2L `d=128` XRAC | 20.9M | 177.0 | 2.35× | 2.2199 | 2.2977 | +0.6643 | +0.2966 |

### Diagnostic Evidence (Why `B16`/`B32` Matched `Local-Only` Exactly)
1. **Zero-init `proj` saddle point**: In `tools/bench_r6_flipped_patch.py:520`, `self.proj = mx.zeros((P * dl, dg))` was added after 300-step probes showed non-zero random `proj` initially hurt local training (`2.93` vs `2.59` BPB). Inspecting `ckpt_B16_s0.safetensors` after 1,500 steps confirms the global path never woke up:
   - `emb_g` RMS = `0.0201` (identical to `0.02` init!)
   - `proj` RMS = `0.0084` (`max = 0.048`, barely above zero!)
   - `emb_l` RMS = `0.0760` (`9×` larger than `proj`!)
2. **State-continuity & conditioning bottleneck**: Unlike MegaByte/BLT (which either **resets the local decoder per patch** or injects global context via **cross-attention / per-layer FiLM / direct output-logit residual** so the local decoder *must* read `g_m` at patch boundaries), `PatchLM` ran a continuous cross-patch stateful MLGRU and only added `proj_j(g_m)` at layer-0 input.
3. **Tiny-width ternary penalty (`C16` vs `B16`, `+0.32` BPB)**: In Round 5 Bet B1, `XRAC` matched **ternary** `M1` at `d = 192` (`2.123` vs `2.127`). Here `B16` is **full FP16** at tiny `d = 128` (`328K` params), so ternarizing a tiny 328K local decoder costs `+0.32` BPB while saving virtually zero memory (`< 0.3 MB` vs `17.3M` global backbone!).

---

## 3. Clear Implications for Round 7 (All on `boat.dev`!)

- **The inference speed breakthrough is 100% REAL (`5–18×` at `16 KB` context)** — byte-level `V = 256` local decoding completely broke the `V = 32,768` Amdahl wall!
- **Two surgical fixes to unlock the quality side (and drop unnecessary ternary inside the tiny 328K local decoder)**:
  1. **Keep the tiny `0.3M` local byte decoder in FP16/BF16** (zero memory reason to ternarize 0.3M params — put `T128` / 2-bit compression on the **17M+ global backbone** where 98% of the weights live!).
  2. **Force global-to-local information flow** (BLT/MegaByte style): inject `g_m` via **cross-attention or per-layer FiLM + direct logit/pre-head residual** (and/or reset local state at patch boundaries or train with an auxiliary global next-patch prediction loss so `g_m` CANNOT stay stuck at zero!).
