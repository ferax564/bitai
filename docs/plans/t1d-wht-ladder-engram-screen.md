# T1-D Stage-0 Screen (Unconfirmed): Cactus-Inspired Zero-Multiply Upgrades to BitAi `DN4`

> **Status: Stage-0 screen, unconfirmed.** Single-seed LM runs (`10.24M` tokens vs full `M9` `32.77M`), 2-seed MQAR runs, no integer end-to-end LM audit, no post-route WHT silicon synthesis, and no trigram-interpolation baseline for Engram. Shipped as an exploratory screen; 3-seed confirmation deferred unless external demand appears.

**Date:** 2026-12-09  
**VM:** `bx_27bspzgx` (`bitai-wht-ladder`, `--type large`, **STOPPED** and confirmed absent via `boat list`)  
**Script:** [`tools/bench_t1d_wht_ladder.py`](../../tools/bench_t1d_wht_ladder.py) (`SELF-TEST PASS`: `WHT-256` integer twin `>> 4`, `0 $mul`, max truncation error `0.9375 LSB` (`< 1.0 LSB`) vs `float64` on 1,000×256 unaligned random Q16 inputs; all 10 arms verified causal)  
**Raw artifacts:** [`results/t1d_wht_ladder/out/`](../../results/t1d_wht_ladder/out/) (24 JSON runs: 14 MQAR + 10 FineWeb-Edu LM)

---

## Executive Summary & Honest Verdicts

We ran a Stage-0 screen of three architecture ideas inspired by Cactus Compute (`Needle 3`) — **Walsh-Hadamard MLPs**, **Depth-Ladder multi-depth supervision**, and **Causal Hashed N-gram "Engram" lookup memory** — kept strictly multiplier-free (`0 $mul`) inside BitAi's `DN4` (`d=256 = 2^8`, `L=4`, `H=4`, `d_k=64`) backbone.

1. **`WHT-256` Diagonal MLP (`A1_wht_diag_mlp`) — `PARITY (within Stage-0 noise), FEWER OPS`:**
   - Reduces MLP ops **`24×`**, MLP weights **`192×`**, body ops to **`0.650×`**, and **whole-model ops (including `lm_head`) to `~0.76×`**, with **`-35%`** fewer non-embedding params (`3.43M` vs `4.22M` total on LM; `1.46M` vs `2.24M` on MQAR).
   - **FineWeb-Edu LM (1 seed, `10.24M` tokens):** Val PPL `78.12` vs `80.25`, Test PPL **`83.02`** vs **`83.73`** (`-0.71` PPL — **parity within 1-seed noise**, not a confirmed win).
   - **Shifted MQAR (2 seeds):** `P=64` mean `94.39%` vs `91.46%`; `P=128` mean `67.06%` vs `56.93%` (`s0: 73.05%`, `s1: 61.06%` vs `B0` `59.81% / 54.05%` — promising but unconfirmed at 2 seeds).
   - **Silicon energy caveat:** The table's `Est. Body (µJ/tok)` column is a **linear op-count proxy** (`body_op_ratio × 88.90 µJ/tok`), **NOT** measured silicon energy. In `T1-B`, `xrac_tile_i8` body power was ~94% clock/flop/register-dominated, so cutting MLP combinational ops by `35%` will NOT automatically cut post-route silicon energy by `35%` without synthesizing and routing a `WHT-256` butterfly block.
2. **Causal Hashed Engram + Depth-Ladder (`A9_wht_diag_eng_lad`, `A6_dn4_engram`, `A10_wht_diag_engram`) — `PARAMETER-CONFOUNDED LM SIGNAL (unconfirmed)`:**
   - Adding a static hashed bigram+trigram embedding table (`+4.19M` read-only `int8` parameters = `+4.0 MiB` ROM/flash, nearly doubling total parameters from `4.22M → 7.63M–8.41M`) dropped 1-seed LM Test PPL from `83.73` (`B0`) to `74.49` (`A6`), `74.14` (`A10`), and **`68.81`** (`A9`, with depth-ladder auxiliary loss).
   - **Important confounds:** (a) Total parameter count nearly doubled (`4.22M → 7.63M`), so this is NOT iso-parameter; (b) there is **no simple trigram-interpolation / n-gram LM control** to separate generic n-gram smoothing from architectural synergy; (c) while `A9` (`68.81`) outperformed non-laddered `A10` (`74.14`) and `A4` (`87.74`) on 1 seed, that interaction is an untested single-seed observation, not a proven mechanism.
   - **Fixed-depth slicing (`L=2`)** of `A9` achieved `75.90` Test PPL (`0.325×` body ops) on 1 seed, which **is** valid for streaming inference because layers `3..4` are simply omitted for the entire sequence.
3. **Dynamic per-token early exit (`m2`/`m4`/`m6`) — `INVALID FOR STREAMING DN4 (DROPPED)`:**
   - The `eval_lm_split` early-exit numbers in the raw JSONs evaluate logits emitted from parallel sequence evaluation where all 4 layers still updated their recurrent `DN4` state on every token.
   - **In real streaming `DN4` inference, skipping layers `l+1..4` on token `t` leaves those deeper layers' recurrent associative-memory states stale for all subsequent tokens `t+1..T`.** Dynamic per-token early exit is therefore **invalid for stateful recurrent `DN4`** and is dropped (only **fixed-depth slicing** such as `L=2` is valid).
4. **Pure Block-Ternary WHT without Engram (`A2`, `A3`) — `KILL`:**
   - Replacing dense projections with `4×64` block-diagonal ternary degraded both MQAR and LM (`A2`: `90.16`, `A3`: `100.87` Test PPL). `A7` (`82.68` Test PPL at `0.285×` body ops) only recovered `B0` parity by adding the `+4.19M` parameter Engram table (`6.84M` total params).

---

## Phase A: Shifted MQAR (`d=256, L=4, H=4, d_k=64`, `1,500` steps, 2 seeds, `0 $mul`)

*Note: `Op-Proxy (µJ/tok)` scales `T1-B`'s `88.90 µJ/tok` linearly by body op count; it is NOT post-route silicon energy. Dynamic early-exit rows (`A4`, `A5`, `A8`) are shown only as raw screen artifacts and are invalid for streaming `DN4`.*

| Arm | Seed | Params | Body Ops vs `B0` | Op-Proxy (`µJ/tok`) | `P=8` | `P=16` | `P=32` | `P=64` | `P=128` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_dn4_base` (control) | 0 | 2,239,264 | `1.000×` | 88.90 | 1.0000 | 0.9995 | 0.9954 | 0.9278 | 0.5981 |
| `B0_dn4_base` (control) | 1 | 2,239,264 | `1.000×` | 88.90 | 1.0000 | 0.9990 | 0.9895 | 0.9014 | 0.5405 |
| `A1_wht_diag_mlp` | 0 | 1,456,928 | `0.650×` | 57.82 | 1.0000 | 0.9998 | 0.9977 | 0.9579 | 0.7305 |
| `A1_wht_diag_mlp` | 1 | 1,456,928 | `0.650×` | 57.82 | 1.0000 | 0.9995 | 0.9958 | 0.9299 | 0.6106 |
| `A2_wht_monarch_mlp` | 0 | 1,649,440 | `0.727×` | 64.59 | 1.0000 | 0.9985 | 0.9862 | 0.8951 | 0.5204 |
| `A2_wht_monarch_mlp` | 1 | 1,649,440 | `0.727×` | 64.59 | 1.0000 | 0.9990 | 0.9862 | 0.8749 | 0.5168 |
| `A3_wht_full_body` | 0 | 666,400 | `0.285×` | 25.35 | 0.9995 | 0.9990 | 0.9883 | 0.8843 | 0.5078 |
| `A3_wht_full_body` | 1 | 666,400 | `0.285×` | 25.35 | 0.9995 | 0.9934 | 0.9592 | 0.7404 | 0.3570 |
| `A4_dn4_ladder` (`m6`, *invalid streaming*) | 0 | 2,240,288 | `0.628×` | 55.81 | 0.9990 | 0.9980 | 0.9836 | 0.8710 | 0.5193 |
| `A4_dn4_ladder` (`m6`, *invalid streaming*) | 1 | 2,240,288 | `0.547×` | 48.67 | 0.9995 | 0.9998 | 0.9951 | 0.9240 | 0.5890 |
| `A5_wht_ladder` (`m6`, *invalid streaming*) | 0 | 667,424 | `0.223×` | 19.86 | 0.9976 | 0.9910 | 0.9415 | 0.7612 | 0.3911 |
| `A5_wht_ladder` (`m6`, *invalid streaming*) | 1 | 667,424 | `0.218×` | 19.41 | 0.9990 | 0.9954 | 0.9714 | 0.7875 | 0.3973 |
| `A8_wht_diag_ladder` (`m6`, *invalid streaming*) | 0 | 1,457,952 | `0.377×` | 33.51 | 1.0000 | 0.9998 | 0.9933 | 0.9234 | 0.5977 |
| `A8_wht_diag_ladder` (`m6`, *invalid streaming*) | 1 | 1,457,952 | `0.412×` | 36.66 | 1.0000 | 1.0000 | 0.9971 | 0.9430 | 0.5930 |

---

## Phase B: FineWeb-Edu LM (`d=256, L=4, H=4, d_k=64, V=4096, T=256`, 1 seed, `2,500` steps = `10.24M` non-repeating train tokens, `49,920` test tokens, `0 $mul`)

*Note: Whole-model op ratio includes the `256 × 4096` `lm_head` (`1.05M` ops/tok vs `2.36M` dense body ops/tok for `B0`, so `0.650×` body ≈ `0.76×` whole-model). `Op-Proxy (µJ/tok)` is NOT measured silicon energy. Dynamic early-exit column omitted from claims because per-token layer skipping is invalid for streaming stateful `DN4`.*

| Arm | Total Params | Body Ops vs `B0` | Whole-Model Ops vs `B0` | Op-Proxy (`µJ/tok`) | Val PPL | **Test PPL** | Fixed Depth (`L=2` Test PPL) |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0_dn4_base` (control) | 4,217,120 | `1.000×` | `1.000×` | 88.90 | 80.245 | **83.731** | — |
| `A1_wht_diag_mlp` | 3,434,784 | `0.650×` | `~0.76×` | 57.82 | 78.115 | **83.022** (`-0.71`) | — |
| `A2_wht_monarch_mlp` | 3,627,296 | `0.727×` | `~0.81×` | 64.59 | 85.613 | 90.160 (`+6.43`) | — |
| `A3_wht_full_body` | 2,644,256 | `0.285×` | `~0.51×` | 25.35 | 96.262 | 100.867 (`+17.14`) | — |
| `A4_dn4_ladder` | 4,218,144 | `1.000×` | `1.000×` | 88.90 | 82.406 | 87.744 (`+4.01`) | — |
| `A6_dn4_engram`* | 8,411,426 | `1.000×` | `1.000×` | 88.90* | 71.056 | 74.485 (`-9.25`) | — |
| `A7_wht_eng_ladder`* | 6,839,586 | `0.285×` | `~0.51×` | 25.35* | 78.545 | 82.682 (`-1.05`) | 90.041 (`0.14×` body) |
| `A8_wht_diag_ladder` | 3,435,808 | `0.650×` | `~0.76×` | 57.82 | 79.913 | 84.296 (`+0.57`) | — |
| `A9_wht_diag_eng_lad`* | 7,630,114 | `0.650×` | `~0.76×` | 57.82* | 65.187 | 68.810 (`-14.92`) | `75.895` (`0.325×` body) |
| `A10_wht_diag_engram`* | 7,629,090 | `0.650×` | `~0.76×` | 57.82* | 70.033 | 74.135 (`-9.60`) | — |

*\*Engram arms add `+4.19M` static `int8` parameters (`+4.0 MiB` ROM/flash: 2 × 8,192 × 256 B) accessed via 2 shift-XOR row lookups per token (`0` dense MACs, `0 $mul`). They are NOT iso-parameter with `B0`, and no standalone n-gram interpolation control was run.*

---

## Honest Scope & What Confirmation Would Require (Deferred)

1. **Not confirmed before v1.0 release:** Confirming `A1` or `A9` would require 3 seeds × `32.77M` tokens (matching `M9`), an iso-parameter / trigram-interpolation control for Engram, an end-to-end bit-exact integer inference audit, and post-route Sky130HD/ASAP7 synthesis of the `WHT-256` butterfly block (checking both wiring congestion and real clock/flop-dominated power).
2. **Op-count ≠ silicon energy:** `T1-B` showed that `xrac_tile_i8` body power is ~94% clock-tree and flip-flop switching; op-count scaling is a first-order upper bound, not a silicon measurement.
3. **Dynamic early exit dropped:** Only static depth slicing (`L=2` for the entire stream) is valid for recurrent `DN4`.
