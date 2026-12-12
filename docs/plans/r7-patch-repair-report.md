# Round 7 — Global-Path Repair & Patch-Granularity Falsification

- **Date:** 2026-11-30
- **Code:** `tools/bench_r7_patch_repair.py` (PyTorch 2.15 CPU, fresh port of R6 BPE + MLGRU; no MLX).
- **Compute:** ONE boat.dev `large` VM `r7-patch-repair` (`bx_ckmq8wrn`, 8 vCPU / 16 GB). Zero training/benchmark compute on the Mac. VM **stopped** after the run (`boat list --all` → `stopped`).
- **Raw JSONs:** were on VM `/home/user/r7/`, copied to the Mac at `/tmp/r7_results/r7/` (`train_*_s0.json`, `bench_t{1,4}.json`, `pilot_*.json`, `prep.json`). `/tmp` is not permanent storage.
- **Data:** `text8` 100,000,000 B, sha256 `6e890197040d37d8…` ✓. BPE-4096 trained on `text8[0:2M]`. Exact roundtrip asserted on train/val/test. Bytes/token: train 3.957, val 3.942, test 3.849.

---

## TL;DR — Verdicts

| Gate | Measured (seed 0, test BPB unless noted) | Verdict |
|---|---|---|
| **1. Validity** (`A` beats `D` by ≥0.10 Astra / ≥0.25 Fable) | `A` **1.7951** vs `D` **2.1707** → margin **0.376** | **PASS** (both thresholds) |
| **2. Global Repair** (`P16-fix` shuffle-g Δ ≥ +0.05, target +0.15; `P16-fix` beats `D` by ≥0.05; `P16-old` shuffle-g ≈ 0) | `P16-fix` Δshuffle **+0.563** ✓ (target met); `P16-old` Δshuffle **+0.002** ✓; but `P16-fix` **2.2769** is **0.106 *worse*** than `D` ✗ | **FAIL**. The global path is alive but gives a net loss. |
| **3. Architecture PASS** (`P16/P8-fix` test ≤ A+0.05 = 1.845, and decode ≥2.0× A at 16 KB) | `P16-fix` 2.2769 (**+0.482**), `P8-fix` 2.2904 (**+0.495**). Speed: `P16-fix` 3.33× (1T) / 2.32× (4T) ✓; `P8-fix` 2.07× / 1.58× | **FAIL** (quality) |
| **4. PARTIAL** (only `P4-fix` ≤ A+0.05, global alive) | `P4-fix` 2.2347 (**+0.440**) | **No** |
| **5. KILL** (`P4-fix` > A+0.10 with global alive) | `P4-fix` +0.440 > 0.10, Δshuffle **+2.62** (global alive) | **KILL FIRES** |
| **6. Seed-1 check** (arm within 0.03 of a gate) | Closest gate distance is 0.126 (A−D vs 0.25). Every other arm is ≥0.15 from its threshold. | **Not triggered**, so seed 1 was not run |

**Bottom line.** The 4-part repair fixes the wiring bug: global liveness goes from Δ +0.002 to Δ +0.56–2.6 BPB. But at this CPU-convergent scale the per-patch local reset costs more than the revived global path gives back. All three fixed arms score below the stateful local-only control `D`. They are 0.44–0.50 BPB behind `A` at every patch size, including `P=4`, which matches BPE's global step rate. The protocol says **KILL fixed-patch byte decoding (as wired: reset + BOS)**. See §7 for what the KILL does and does not rule out.

---

## 1. Throughput Pilot (mandatory, run first)

20 warmed training steps (steps 5–24 of 25), `B = 32`, 1,024 raw bytes per window (256 tokens for `A`):

| Config | `A` s/step | `A` raw B/s | `P16-fix` s/step | `P16-fix` raw B/s |
|---|---:|---:|---:|---:|
| `OMP_NUM_THREADS=8`, sequential | 0.584 | 55,682 | 0.533 | 61,458 |
| `OMP_NUM_THREADS=4`, 2 arms in parallel | 1.215 | 26,786 | 0.920 | 35,604 (sum 62,390) |

Time for equal work on both arms: sequential = 1/55.7k + 1/61.5k = **0.0342 s/KB**. Parallel = max(1/26.8k, 1/35.6k) = **0.0373 s/KB**. **Choice: sequential, 8 threads, `B = 32`, 20M raw bytes per arm.** That is 618 steps for `A` and 611 for the byte arms.

Actual training wall time was 355 + 357 + 490 + 381 + 398 + 548 s = **2,529 s ≈ 42 min**, plus about 1 min of evals. That is slightly over the ~40 min target because `P4-fix` and `P16-old` ran slower than the pilot arms.

## 2. Pre-Training `--self-test` (run on the VM): **SELF-TEST ALL PASS**

1. **BPE-4096 roundtrip:** 13 cases (empty, spaces, repeats, random alphabet, full val/test) plus cached val/test tokens ✓.
2. **Global causality:** perturbing a byte in patch `m` leaves `g_0..g_m` and all logits at `< t` **bit-identical (max diff 0.0)**. Checked for `P16-old`, `P16-fix`, `P8-fix`, `P4-fix`, `A` and `D`. The test also asserts `g_{m+1}` *does* change, so it is not vacuous.
3. **Zero-local-shortcut:** perturbing bytes at j ∈ {0, P/2, P−1} of patch `m−1` while holding `g_m` fixed leaves patch-`m` logits **bit-identical (0.0)** for `P16/P8/P4-fix`. Negative control: `P16-old` (with non-zero proj) changes by 1.43 → the shortcut is present, as expected.
4. **Step decode == full forward** (KV-cached global + recurrent local, from an empty context and from a prefilled context, crossing ≥ 4 patch boundaries). Max |Δ| by arm:

   | Arm | max abs diff |
   |---|---:|
   | `A` | 7.2e-7 |
   | `P16-fix` | 2.3e-6 |
   | `P8-fix` | 1.8e-6 |
   | `P4-fix` | 1.6e-6 |
   | `D` | 1.5e-6 |
   | `P16-old` | 2.2e-6 |

   All are below the 1e-4 limit.
5. **BPB accounting:** a uniform byte head gives exactly 8.000 BPB. A uniform dense head gives 12.000 bits/token (11.999998, float32). Shuffle harness: `P16-old` at init (proj = 0) gives Δ = 0 exactly; `P16-fix` at init gives Δ ≠ 0. The derangement has no fixed points.

## 3. Setup (as built)

| Arm | Params (local) | Wiring |
|---|---:|---|
| `A` Dense-BPE-4096 | 4,459,008 | L4 d256 h4 SwiGLU768, RoPE, RMSNorm, tied emb/head |
| `D` local-only | 329,216 (329,216) | 2L d128 FP MLGRU, continuous state, prev-byte input, `g = 0` |
| `P16-old` | 5,378,048 (329,216) | R6 wiring: `proj = 0` on raw `g_m`, continuous local state, prev byte at j=0, no residual |
| `P16-fix` | 5,902,848 (329,216) | reset `h = 0` + `BOS` at j=0; `gn = LayerNorm(g_m)`; `proj_j(gn)` init RMS ≈ RMS(emb_l) ≈ 0.088; `W_res_j(gn)` (init RMS 0.1) added to normed pre-head state |
| `P8-fix` | 4,854,272 | same as `P16-fix`, P = 8 |
| `P4-fix` | 4,329,984 | same as `P16-fix`, P = 4 (256 global steps per KB, like BPE's ~3.9 B/tok) |

All patch arms use the same global path: `emb_g` → `Linear(P·256, 256)` patch encoder → the same L4 d256 stack. `g_m` sees only completed patches `< m` (the `start` vector for m = 0). `P16-fix` is 5.9M params, slightly above the 4.5–5.4M band, because of per-offset proj/res. That is +1.05M parameters with negligible extra FLOPs.

Training: AdamW (β .9/.95, wd 0.1), lr 1.5e-3 global / 3e-3 local (the R6 split, scaled for the smaller model), 5% warmup, cosine to 10%, clip 1.0. Window offsets are identical across arms (`rng(1000+seed)`). Raw bytes are equal per arm (20.02M for byte arms, 20.16M for `A`).

Final norms of the conditioning paths (val):

| Arm | RMS(cond) | RMS(res) |
|---|---:|---:|
| `P16-fix` | 0.070 | 0.348 |
| `P8-fix` | 0.088 | 0.394 |
| `P4-fix` | 0.162 | 0.488 |
| `P16-old` | 0.041 | — |

`P16-old`'s proj did move off zero (RMS 0.041), but shuffle shows it carries no information.

## 4. Six-Arm Results (seed 0, equal raw-byte exposure)

| Arm | Raw bytes | Train wall s | **Val BPB** | **Test BPB** | Test vs `A` | Test vs `D` | Shuffle-g ΔBPB val | Shuffle-g ΔBPB test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 20.16M | 355 | **1.6962** | **1.7951** | — | −0.376 | — | — |
| `D` | 20.02M | 357 | 2.0793 | 2.1707 | +0.376 | — | — | — |
| `P16-old` | 20.02M | 490 | 2.1009 | 2.1786 | +0.384 | +0.008 | **+0.0021** | **+0.0019** |
| `P16-fix` | 20.02M | 381 | 2.2024 | 2.2769 | +0.482 | +0.106 | **+0.5829** | **+0.5634** |
| `P8-fix` | 20.02M | 398 | 2.2152 | 2.2904 | +0.495 | +0.120 | **+1.3061** | **+1.2610** |
| `P4-fix` | 20.02M | 548 | 2.1562 | 2.2347 | +0.440 | +0.064 | **+2.7196** | **+2.6216** |

How shuffle-g works: each window's `g_m` vectors are replaced by those of another window at the same patch index (a cyclic derangement over the 195 full 1,024-byte windows). The single 320-byte zero-padded tail window keeps its own `g`, because its padded-region `g` is out of distribution. Eval windows are 1,024 B (256 tokens for `A`) and start from a fresh state, the same as R6.

### Wall-clock training curves `(wall_sec, raw_bytes_seen, val_bpb)`

| Arm | 0 | 2.5M | 5.0M | 7.5M | 10.0M | 12.5M | 15.0M | 17.5M | 20.0M | Δ over last 2.5M |
|---|---|---|---|---|---|---|---|---|---|---:|
| `A` | 3.061 | 2.293 (45 s) | 2.074 (88) | 1.920 (132) | 1.827 (177) | 1.771 (222) | 1.732 (266) | 1.709 (310) | **1.696** (355) | −0.013 |
| `D` | 8.261 | 2.903 (46) | 2.545 (89) | 2.358 (131) | 2.242 (176) | 2.170 (224) | 2.122 (271) | 2.096 (316) | **2.079** (357) | −0.017 |
| `P16-old` | 8.047 | 3.011 (55) | 2.594 (116) | 2.390 (176) | 2.266 (232) | 2.200 (290) | 2.151 (357) | 2.117 (424) | **2.101** (490) | −0.016 |
| `P16-fix` | 8.350 | 3.166 (43) | 2.742 (90) | 2.532 (139) | 2.398 (189) | 2.315 (237) | 2.259 (284) | 2.220 (333) | **2.202** (381) | −0.018 |
| `P8-fix` | 8.028 | 3.254 (57) | 2.848 (110) | 2.621 (161) | 2.460 (209) | 2.363 (257) | 2.284 (306) | 2.240 (352) | **2.215** (398) | −0.025 |
| `P4-fix` | 8.309 | 3.292 (66) | 2.888 (140) | 2.671 (203) | 2.486 (268) | 2.354 (343) | 2.255 (420) | 2.190 (487) | **2.156** (549) | −0.034 |

(`A` starts at 3.06 because a uniform 4096-way head is 12 bits/token = 3.06 bits/byte; byte arms start at ~8.)

No arm has converged. The fixed arms improve fastest at the end (`P4-fix` −0.034 vs `A` −0.013 per 2.5M B). Even so, a linear extrapolation of the gap to `A` (0.44) would need well over 50M more bytes to close, and the slopes are flattening. At 20M bytes the ranking is clear.

## 5. BPB by In-Patch Byte Offset `j` (intact BPB / shuffle-g ΔBPB)

**`P16-fix`**

| j | val BPB | val Δshuf | test BPB | test Δshuf |
|---:|---:|---:|---:|---:|
| 0 | 2.586 | +4.078 | 2.625 | +4.011 |
| 1 | 2.447 | +2.243 | 2.457 | +2.163 |
| 2 | 2.283 | +1.515 | 2.339 | +1.445 |
| 3 | 2.180 | +0.846 | 2.267 | +0.788 |
| 4 | 2.134 | +0.349 | 2.213 | +0.335 |
| 5 | 2.165 | +0.155 | 2.230 | +0.141 |
| 6 | 2.171 | +0.059 | 2.205 | +0.051 |
| 7 | 2.134 | +0.023 | 2.221 | +0.023 |
| 8 | 2.146 | +0.014 | 2.206 | +0.011 |
| 9 | 2.155 | +0.008 | 2.235 | +0.008 |
| 10 | 2.144 | +0.006 | 2.218 | +0.007 |
| 11 | 2.147 | +0.006 | 2.243 | +0.009 |
| 12 | 2.136 | +0.004 | 2.248 | +0.006 |
| 13 | 2.149 | +0.006 | 2.234 | +0.005 |
| 14 | 2.136 | +0.007 | 2.238 | +0.004 |
| 15 | 2.124 | +0.006 | 2.253 | +0.008 |

**`P8-fix`**

| j | val BPB | val Δshuf | test BPB | test Δshuf |
|---:|---:|---:|---:|---:|
| 0 | 2.355 | +4.748 | 2.408 | +4.627 |
| 1 | 2.283 | +2.487 | 2.343 | +2.391 |
| 2 | 2.201 | +1.615 | 2.266 | +1.580 |
| 3 | 2.162 | +0.877 | 2.253 | +0.829 |
| 4 | 2.150 | +0.371 | 2.246 | +0.352 |
| 5 | 2.180 | +0.187 | 2.255 | +0.165 |
| 6 | 2.203 | +0.102 | 2.264 | +0.085 |
| 7 | 2.187 | +0.062 | 2.288 | +0.060 |

**`P4-fix`**

| j | val BPB | val Δshuf | test BPB | test Δshuf |
|---:|---:|---:|---:|---:|
| 0 | 2.184 | +5.204 | 2.264 | +5.087 |
| 1 | 2.152 | +2.703 | 2.223 | +2.581 |
| 2 | 2.132 | +1.781 | 2.202 | +1.709 |
| 3 | 2.158 | +1.191 | 2.249 | +1.110 |

Reference: `D` per-offset test BPB (j = 0..15) is flat at 2.14–2.20, and `P16-old` is flat at 2.15–2.21. Neither has offset structure.

**Reading the tables:**

- **(a) Global context helps beyond byte 0.** Shuffling hurts every offset. The model leans on `g_m` almost entirely at j = 0 (+4–5 BPB) and decreasingly through j ≈ 5.
- **(b) `g_m` goes stale fast.** By j ≈ 6–7 the shuffle Δ is < 0.06. For `P16-fix`, offsets 7–15 run at ≈ `D` level on test (2.21–2.25 vs `D` 2.14–2.19): after about 6 bytes the local decoder has rebuilt enough context by itself.
- **The loss is front-loaded.** `P16-fix` j = 0..3 averages ≈ 2.42 test BPB vs `D`'s ≈ 2.18. Before the reset, the local state carried the end of the previous word into the next patch. `g_m`, a single 256-d vector from a 4-layer stack trained for 20M bytes, does not replace that yet. Smaller P makes j = 0 cheaper (`P4-fix` 2.26 vs `P16-fix` 2.63) because `g_m` is fresher. But each patch also has fewer late, recovered offsets, so the net gain is small.

## 6. Batch-1 CPU Decode at 16 KB Raw Context (16,384 B = 4,230 BPE tokens)

Greedy decode, 256 continuation bytes (67 tokens for `A`, test 3.849 B/tok). Timing excludes prefill. Each number is the median of 3 runs after a warm run. Eager PyTorch 2.15 CPU on the boat VM. Trained checkpoints are used, except `A (V=32,768)`, which is a random-weight speed control that reuses the V=4096 context token count. That makes it conservative: a real 32K vocabulary would have about 15–20% fewer context tokens.

| Arm | 1 thread B/s | ms/B | **× vs A V4096** | × vs A V32768 | 4 threads B/s | ms/B | **× vs A V4096** | × vs A V32768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` V=4096 | 1,751 | 0.571 | 1.00× | 1.65× | 2,646 | 0.378 | 1.00× | 2.08× |
| `A` V=32,768 | 1,060 | 0.943 | 0.61× | 1.00× | 1,273 | 0.786 | 0.48× | 1.00× |
| **`P16-fix`** | **5,822** | 0.172 | **3.33×** | 5.49× | **6,136** | 0.163 | **2.32×** | 4.82× |
| `P8-fix` | 3,622 | 0.276 | **2.07×** | 3.42× | 4,167 | 0.240 | 1.58× | 3.27× |
| `P4-fix` | 1,544 | 0.648 | 0.88× | 1.46× | 1,897 | 0.527 | 0.72× | 1.49× |
| `D` | 9,809 | 0.102 | 5.60× | 9.25× | 9,843 | 0.102 | 3.72× | 7.73× |
| `P16-old` | 6,052 | 0.165 | 3.46× | 5.71× | 5,229 | 0.191 | 1.98× | 4.11× |

The speed gate (≥ 2.0× `A`) holds for `P16-fix` at both thread counts and for `P8-fix` at 1 thread. `P4-fix` runs a global step every 4 bytes and lands at about `A`'s cost. The speedups are much smaller than R6's 15–18×. That is because the `A` here is small (4.5M, L4 d256), and in eager PyTorch the per-step Python/dispatch overhead dominates both arms.

## 7. Interpretation & What the KILL Covers

1. **Wiring bug vs patch coarseness, separated.** The R6 failure was a wiring bug: `P16-old` reproduces it exactly (Δshuffle +0.002, BPB ≈ `D`). The 4-part repair kills it, and the global path becomes load-bearing at every P. Patch coarseness is a second, separate problem: the gap to `A` barely moves from P = 16 to P = 4 (+0.48 → +0.44). Matching BPE's global step rate does not close it. **The bottleneck is not coarseness. It is the local reset combined with a weak per-patch summary.**
2. **The reset costs more than the global path gives back at this scale.** The fixed arms lose about 0.06–0.12 BPB to `D`, even though they have a live 4M-param global model. The repair turned "global ignored" into "global required", but `g_m` is a worse carrier of cross-patch context than the local recurrent state it replaced.
3. **Scope of the KILL.** Under the protocol, KILL fires: `P4-fix` is +0.44 over `A` with the global path alive. It applies to **fixed-size byte patches with a reset local decoder at ~5M params / 20M bytes on CPU**. These runs do not test:
   - a **non-reset hybrid**: continuous local state *plus* the non-zero `LayerNorm(g)` conditioning and pre-head residual. That keeps `D`'s strength while the global path adds information, with shuffle-g as the liveness check. The danger is that the local cross-patch path lets the global path go dormant again, which is exactly what R6 showed.
   - larger global models or longer training, where MegaByte-style resets are known to pay off.
   - entropy or word-boundary patches. With boundaries at spaces, the reset would cut at points where little local context is lost.
4. **No result reached a gate's seed-noise band.** Every gate decision is at least 0.10 BPB from its threshold, far above the expected seed spread of ~0.015–0.02. That is why seed 1 was skipped.

## 8. Reproduction (on a boat VM, never the Mac)

```bash
python r7.py --prep                     # BPE + token caches (~1 min)
python r7.py --self-test --threads 8    # must print SELF-TEST ALL PASS
python r7.py --pilot A --steps 25 --threads 8       # and P16-fix; 4-thread parallel variant
for a in A D P16-old P16-fix P8-fix P4-fix; do python r7.py --train $a --raw-bytes 20e6 --B 32 --threads 8; done
OMP_NUM_THREADS=1 python r7.py --bench --threads 1; OMP_NUM_THREADS=4 python r7.py --bench --threads 4
python r7.py --summary
```

Out of protocol, run on the dry-run copy only: a 3-step smoke run of train/eval/diagnostics and a bench smoke run before launch. These caught one bug: the RoPE table was built inside `inference_mode` and then reused by autograd. The first launch of `A` crashed because of it. The bug was fixed and the full chain was relaunched cleanly. No result in this report comes from the crashed run.
