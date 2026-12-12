# Round 5 — Bet D: Hierarchical Subword Patching (Astra) — 1-day falsification

Date: 2026-11-29 · Hardware: boat.dev `default` VM `r5-betD-hier-patch` (`bx_aytgabwb`), 4 vCPU AMD EPYC (1 thread/core, AVX-512), 8 GB ·
PyTorch 2.15.0+cpu, fp32, `OMP_NUM_THREADS=MKL_NUM_THREADS=4` for every training arm.
Script: `tools/bench_r5_hierarchical_patch.py` (`--self-test` green on the VM, see §6).
Raw JSON (not committed): `/tmp/r5d_local/{prep,calibrate,train_*,decode}.json`, logs `/tmp/r5d_local/run*.log`.

## Verdicts

Gates are judged at each arm's best measured setting. The preregistered run used LR 2e-3. A robustness check followed, with all arms at LR 1e-3 plus Dense at 5e-4, and true T/3-budget confirmation runs (§4). The training gate **fails at every LR**, so both patch arms are **KILL**.

| Arm | Quality gate (≤ Dense + 0.03 BPB, val + test) | Training gate (≥ 3.0× wall) | Inference gate (≥ 3.0× batch-1 B/s @ L=4096) | Verdict |
|---|---|---|---|---|
| **Patch-4** | LR 2e-3: **FAIL** (2.186 vs 2.135, +0.051). LR 1e-3: **PASS** at equal wall (1.888 vs Dense 2.016 / 1.965; test 1.981 vs 2.097 / 2.055) | **FAIL**. Crosses Dense + 0.03 at 267 s (2.25×) vs Dense@1e-3, and at 320 s (1.87×) vs Dense@5e-4. A real 200 s budget ends at 2.440. Throughput ceiling is only 2.53× (0.673–0.713 vs 1.70–1.81 s/step) | PASS at V=4096 (4.06× 1 thread / 3.55× 4 threads). FAIL at V=32768 (2.78× / 1.80×) | **KILL** |
| **Patch-8** | LR 2e-3: **FAIL** (2.239, +0.104). LR 1e-3: **PASS** at equal wall (1.831 vs 2.016 / 1.965; test 1.923 vs 2.097 / 2.055) | **FAIL**. Crosses at 223 s (2.69×) vs Dense@1e-3, and at 256 s (2.34×) vs Dense@5e-4. A real 200 s budget ends at **2.316**, far from 1.995–2.046 | PASS at V=4096 (8.63× / 6.02×). V=32768: 3.20× at 1 thread, **2.16×** at 4 threads | **KILL** |
| Local-Only (ablation) | Beats every arm at LR 2e-3 (1.747 val), see §3 | n/a | n/a | Exposes the compute-starved regime |

**Bottom line.**
- **Inference: real win.** Patch-8 gives 6–9× batch-1 decode at L=4096 with V=4096, and 25–50× projected when stacked with T128. A large vocab caps it: the V=32768 head is 67 % of Patch-8's decode time, which pushes it down to 2.2–3.2×.
- **Equal-wall quality: real positive (LR 1e-3).** Under a fixed 10-minute CPU budget, Patch-8 ends 0.13–0.19 BPB *better* than the best Dense. Seeing 3.4× more tokens outweighs worse per-token sample efficiency: at equal tokens it is +0.16–0.21 worse.
- **Training gate (≤ 1/3 wall): dead.** Two independent reasons:
  1. **Amdahl on training.** The vocab head and the local decoder run on every token, so the measured step speedup is only 2.53× (P=4) and 3.47× (P=8). Patch-4 cannot reach 3× even in principle.
  2. **The global path is slow to discover.** Every patch run sits on a ~2.55 BPB plateau for 120–200 s. With a true 200 s budget the LR decays before the plateau breaks, so neither arm gets below 2.31. The 223–256 s crossings only exist inside the 600 s schedule.

---

## 1. Setup

### Data and tokenizer
- text8: 100,000,000 bytes, sha256 `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7` (verified).
- Byte-level BPE-4096 trained on `text8[0:2M]` only. Chunks are ` ?[^ ]+| +`. Merges use incremental pair counts with a lazy heap and a deterministic tie-break. Training took 2.6 s. `decode(encode(s)) == s` is asserted on every split.

| Split | Raw bytes | Tokens | Bytes/token |
|---|---|---|---|
| train `text8[0:10M]` | 10,000,000 | 2,512,035 | 3.98 |
| val `text8[90M:90.2M]` | 200,000 | 50,739 | 3.94 |
| test `text8[95M:95.2M]` | 200,000 | 51,957 | 3.85 |

So P=4 ≈ 15.9 B/patch and P=8 ≈ 31.8 B/patch.

- **BPB** = Σ CE (nats) / ln 2 / raw bytes of the split. Each split is cut into windows of T=256 tokens, each starting from a BOS input. Every split token is predicted exactly once; this is asserted (`cnt == len(toks)`) and the tail window is masked. All arms are scored on identical bytes.

### Architectures (all fp32, RoPE + SwiGLU + RMSNorm, untied vocab head `Linear(384, V)` in every arm)

| Arm | Global backbone | Local decoder | Params (total) |
|---|---|---|---|
| Dense-1 | L=8, d=384, 6 heads, mlp 1024 over all 256 subwords (BOS-shifted input) | — | 17.31 M (stack 14.16 M) |
| Patch-4 | Same stack over 64 patch vectors. `e_m = W·concat(emb(x_{mP..mP+P-1}))` (= Σ_j W_j emb(x_j)). Input `u_0 = start`, `u_m = e_{m-1}`, so `g_m` sees only completed patches `< m` | L=2, d=192, 4 heads, mlp 512, causal *within* patch m. Input = emb(previous token; offset 0 sees the last token of patch m-1) + `proj_j(g_m)` (offset-specific). Then `up(192→384)` → RMSNorm → the same `Linear(384, V)` head | 19.94 M |
| Patch-8 | Same, 32 patch vectors | Same, P=8 | 20.82 M |
| Local-Only | none (`g_m = 0`) | Same as Patch-8 (8-token window) | 3.32 M |

The local decoder's transformer layers are 0.886 M = **6.3 %** of the global stack. Counting its embedding, `proj_j` and `up` as well, it is 2.04 M (Patch-4, 14.4 %) or 2.34 M (Patch-8, **16.5 %**, slightly over the < 15 % brief).

### Training protocol
- B=16, T=256 (4,096 tokens/step), AdamW (0.9, 0.95), wd 0.1, clip 1.0, identical data order (`default_rng(1234)` random offsets), seed 0.
- LR peak 2e-3 (preregistered; §4 reruns at 1e-3 and 5e-4), warmup over the first 5 % of the wall budget, cosine to 0.1× by **wall-clock fraction** of each arm's own budget.
- Every arm gets a 600 s training-wall budget (T_dense). The clock pauses during evaluation. Full val **and** test BPB are evaluated every 40 s of training. Each patch arm also takes one extra eval the moment it has seen as many tokens as Dense did in total (the equal-token point).
- Why one budget is enough: every arm decays its LR fully by its own budget. If an arm cannot reach Dense + 0.03 with a budget of T_dense, it cannot with T_dense/3 either. No separate T/3 confirmation run is needed for an arm that never crosses.

**Calibration (20 steps, B=16, 4 threads):** Dense 1.770 s/step · Patch-4 0.636 · Patch-8 0.482 · Local-Only 0.265. The spec's model size was kept. Consequence: in 10 minutes on 4 CPU cores, Dense sees only about 1.36 M tokens (333 steps). It does **not** reach "strong convergence"; see the caveat in §3.

## 2. Training wall-clock curves (LR 2e-3)

Preregistered target: `val_bpb_dense_target = 2.1352` (Dense at T_dense = 601 s, 333 steps, 1,363,968 tokens, 5.43 MB raw). The gate threshold is **2.1652**. Dense itself crossed 2.1652 at 459 s.

val BPB at training-wall seconds (eval every ~40 s):

| wall s | 0 | 41 | 80 | 121 | 162 | 200 | 242 | 281 | 320 | 361 | 400 | 441 | 480 | 521 | 560 | 601 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense-1 | 3.074 | 2.530 | 2.466 | 2.367 | 2.327 | 2.299 | 2.275 | 2.245 | 2.227 | 2.209 | 2.184 | 2.172 | 2.158 | 2.148 | 2.141 | **2.135** |
| Patch-4 | 3.073 | 2.569 | 2.552 | 2.542 | 2.514 | 2.486 | 2.388 | 2.321 | 2.280 | 2.262 | 2.239 | 2.222 | 2.211 | 2.203 | 2.191 | **2.186** |
| Patch-8 | 3.073 | 2.572 | 2.557 | 2.544 | 2.530 | 2.459 | 2.393 | 2.354 | 2.326 | 2.297 | 2.285 | 2.268 | 2.261 | 2.251 | 2.245 | **2.239** |
| Local-Only | 3.071 | 2.079 | 1.965 | 1.897 | 1.883 | 1.856 | 1.834 | 1.821 | 1.803 | 1.795 | 1.784 | 1.769 | 1.759 | 1.755 | 1.754 | **1.747** |

Both patch arms sit on a ~2.55 plateau for 160–200 s, until the global path starts being used. Only then do they drop.

| Arm | Steps | Tokens seen | Raw bytes seen | tok/s (train) | t to Dense target | t to target + 0.03 | Speedup vs T_dense |
|---|---|---|---|---|---|---|---|
| Dense-1 | 333 | 1.36 M | 5.43 MB | 2,269 | 601 s | 459 s | 1.00× |
| Patch-4 | 842 | 3.45 M | 13.7 MB | 5,746 (2.53×) | never | never | **< 1×** |
| Patch-8 | 1,155 | 4.73 M | 18.8 MB | 7,883 (3.47×) | never | never | **< 1×** |
| Local-Only | 2,060 | 8.44 M | 33.6 MB | 14,060 | 38 s | 37 s | 16× (but no backbone) |

### Held-out **test** BPB

| Arm | Equal wall (T = 601 s) | Δ vs Dense | Equal tokens (1.364 M) | Δ vs Dense |
|---|---|---|---|---|
| Dense-1 | **2.1949** | — | 2.1949 | — |
| Patch-4 | 2.2360 | +0.041 | 2.4188 (at 243 s) | +0.224 |
| Patch-8 | 2.2868 | +0.092 | 2.5344 (at 178 s) | +0.340 |
| Local-Only | 1.8435 | −0.351 | 2.0480 (at 94 s) | −0.147 |

The test split confirms the val ordering: both patch arms fail the +0.03 quality gate on test too.

## 3. The Local-Only result and what it means for the bet

The ablation was meant to show how much BPB the global backbone contributes. Instead, the 3.3 M-param Local-Only model (8-token causal window, ~32 bytes of context at most) **beats Dense-1 by 0.39 val BPB at equal wall, and by 0.15 test BPB at equal tokens**. The causality test passes for it too (§6), so this is not leakage. It is the regime:

- With 10 CPU-minutes, a 14 M-param global stack is far from converged. Every arm that carries it (Dense, Patch-4, Patch-8) is in the "model too big for the budget" corner. Short-context n-gram-like statistics are learned fastest by the smallest model.
- LR 2e-3 made this worse for the 14 M stacks. At LR 5e-4 Dense reaches 1.965 and Patch-8 (LR 1e-3) reaches 1.831 (§4). Both are still behind Local-Only at LR 2e-3 (1.747).
- So the comparison Astra asked for is valid as preregistered, but it does **not** tell us whether patching reaches Dense quality *at convergence*. On a laptop-class CPU in one day, we cannot get the 14 M Dense to convergence.
- What *is* robust is the per-token mechanics. (a) The training-throughput ceilings of 2.53× and 3.47× are fixed by Amdahl: head + local decoder run on every token. (b) The patch arms are clearly less sample-efficient early (−0.24/−0.36 BPB at equal tokens), and they need a ~200 s plateau before the global path is used at all.

## 4. LR robustness check (LR 1e-3, all other settings identical)

The Local-Only anomaly (§3) raised a question: was LR 2e-3 too high for the 14 M backbones? Same seeds, data order and budget otherwise. Raw JSON: `train_{dense,patch4,patch8}_lr1e-3.json`, `train_dense_lr5e-4.json`, `train_{patch4,patch8}_lr1e-3_w200.json`.

val BPB curves (training-wall seconds):

| Run | 0 | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 | 400 | 440 | 480 | 520 | 560 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense LR 1e-3 | 3.074 | 2.506 | 2.431 | 2.344 | 2.291 | 2.254 | 2.225 | 2.185 | 2.154 | 2.126 | 2.091 | 2.074 | 2.053 | 2.042 | 2.029 | **2.016** |
| Dense LR 5e-4 | 3.074 | 2.518 | 2.432 | 2.344 | 2.272 | 2.212 | 2.153 | 2.111 | 2.072 | 2.048 | 2.018 | 2.002 | 1.989 | 1.981 | 1.973 | **1.965** |
| Patch-4 LR 1e-3 | 3.073 | 2.582 | 2.535 | 2.489 | 2.352 | 2.221 | 2.101 | 2.017 | 1.994 | 1.963 | 1.941 | 1.926 | 1.913 | 1.904 | 1.891 | **1.888** |
| Patch-8 LR 1e-3 | 3.073 | 2.552 | 2.555 | 2.446 | 2.260 | 2.093 | 2.012 | 1.970 | 1.939 | 1.911 | 1.893 | 1.875 | 1.864 | 1.850 | 1.838 | **1.831** |
| Patch-4 LR 1e-3, **200 s budget** | 3.073 | 2.554 | 2.550 | 2.530 | 2.486 | **2.440** | | | | | | | | | | |
| Patch-8 LR 1e-3, **200 s budget** | 3.073 | 2.549 | 2.550 | 2.523 | 2.420 | **2.316** | | | | | | | | | | |

| Run | Steps | Tokens | tok/s | Final val | Final test | Equal-token val / test (1.45 M tok) |
|---|---|---|---|---|---|---|
| Dense LR 1e-3 | 354 | 1.45 M | 2,414 | 2.0163 | 2.0966 | — |
| Dense LR 5e-4 | 350 | 1.43 M | 2,383 | **1.9647** | **2.0554** | — |
| Patch-4 LR 1e-3 | 892 | 3.65 M | 6,084 | 1.8879 | 1.9805 | 2.0958 / 2.1836 (at 241 s) |
| Patch-8 LR 1e-3 | 1,188 | 4.87 M | 8,105 | **1.8306** | **1.9232** | 2.1752 / 2.2451 (at 177 s) |
| Patch-4 LR 1e-3, 200 s | 300 | 1.23 M | 6,128 | 2.4404 | 2.4865 | — (never reached 1.45 M tokens) |
| Patch-8 LR 1e-3, 200 s | 400 | 1.64 M | 8,179 | 2.3158 | 2.3680 | 2.3849 / 2.4290 (at 178 s) |

Wall time to reach Dense + 0.03 (from the 600 s-schedule curves; linear interpolation between evals):

| Patch arm (LR 1e-3) | vs Dense@1e-3 (threshold 2.046) | vs Dense@5e-4 (threshold 1.995) | With a real T/3 = 200 s budget |
|---|---|---|---|
| Patch-4 | 267 s → 2.25× | 320 s → 1.87× | never (ends 2.440) |
| Patch-8 | 223 s → 2.69× | 256 s → 2.34× | never (ends 2.316) |

Readings:
- LR matters a lot, and it matters *more* for the patch arms. At LR 2e-3 both patch arms lost to Dense at equal wall. At LR 1e-3 both win, by 0.13–0.19 BPB on val and 0.08–0.17 on test. So the preregistered LR 2e-3 quality FAIL was partly an LR artefact. The quality-gate verdict flips to **PASS at equal wall**.
- The training gate does not flip. Even reading crossings off the long-schedule curve (which favours the patch arms), the best case is 2.69×. A Dense LR of 5e-4 tightens the target, and the best case drops to 2.34×. The genuine ≤ 1/3-budget runs are nowhere close. Shortening the budget hurts because the LR decays before the global path escapes the ~2.55 plateau.
- Patch arms at LR 5e-4 and Local-Only at LR 1e-3 were not run. Lower LR may slow the plateau escape further, but this was not measured.

## 5. Batch-1 KV-cached decode at L = 4096 subwords

Protocol: context = first 4,096 test tokens (patch-aligned). Prefill, then generate 128 tokens greedily, one at a time, with full KV cache (global cache over 4,096 tokens or 512/1,024 patches; local cache ≤ P), the local decoder, and the vocab head. The headline number is the median of 3 warm runs; a "cold" run is the first after model build or a thread switch. Bytes/s = tok/s × 3.849 B/tok (test). The tokenizer is identical across arms, so bytes/s ratios equal tok/s ratios. V=4096 uses the trained checkpoints. V=32768 uses random init with the same architecture; speed does not depend on weight values. Generated text at L=4096 is meaningless (RoPE extrapolates 16× past T=256). This measures speed only.

| V | Threads | Arm | tok/s | bytes/s | vs Dense | ms/tok | % global (of which KV-attn) | % local | % head |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | 1 | Dense-1 | 102.7 | 395 | 1.00× | 9.74 | 96.0 (54.3) | — | 3.7 |
| 4096 | 1 | Patch-4 | 416.6 | 1,604 | **4.06×** | 2.40 | 64.7 (17.6) | 21.6 | 12.8 |
| 4096 | 1 | Patch-8 | 885.8 | 3,410 | **8.63×** | 1.13 | 54.7 (8.9) | 28.8 | 15.5 |
| 4096 | 4 | Dense-1 | 148.2 | 570 | 1.00× | 6.75 | 94.1 (34.4) | — | 5.5 |
| 4096 | 4 | Patch-4 | 525.5 | 2,023 | **3.55×** | 1.90 | 62.1 (10.4) | 23.2 | 13.9 |
| 4096 | 4 | Patch-8 | 892.6 | 3,436 | **6.02×** | 1.12 | 53.4 (5.3) | 31.3 | 14.2 |
| 32768 | 1 | Dense-1 | 74.0 | 285 | 1.00× | 13.51 | 77.5 (42.8) | — | 22.1 |
| 32768 | 1 | Patch-4 | 206.0 | 793 | 2.78× | 4.85 | 30.3 (7.7) | 11.5 | 57.4 |
| 32768 | 1 | Patch-8 | 237.1 | 913 | **3.20×** | 4.22 | 17.2 (2.8) | 14.8 | 66.9 |
| 32768 | 4 | Dense-1 | 106.8 | 411 | 1.00× | 9.36 | 69.3 (24.0) | — | 30.1 |
| 32768 | 4 | Patch-4 | 192.4 | 741 | 1.80× | 5.20 | 27.4 (3.9) | 14.0 | 57.4 |
| 32768 | 4 | Patch-8 | 231.0 | 889 | 2.16× | 4.33 | 15.3 (1.5) | 16.7 | 66.6 |

Overhead outside these parts (Python, argmax) is ≤ 1.3 % in every row. Cold runs are within ±12 % of warm runs (Dense V=4096 4 threads: 125 cold vs 148 warm tok/s).

Observations:
- At L=4096, **KV attention is 34–54 % of Dense's decode time**. Patching cuts it by the patch factor twice over: the global step runs P× less often over a P× shorter cache. That is why the inference speedup (8.6×) exceeds the FLOP ratio.
- **The vocab head is the Amdahl ceiling.** The V=32768 head takes 2.8–3.0 ms/token in every arm. It is a 50 MB fp32 mat-vec, memory-bound, and 4 threads do not help. It is 67 % of Patch-8's time, which caps Patch-8 at 13.5/2.82 = **4.8×** even with a free backbone and decoder. Real LLM vocabularies (≥ 32K) put Patch-8 at the 3× gate edge, and below it on 4 threads.
- The local decoder (2 × d192 layers + `up`) costs 0.33–0.72 ms/token. At V=4096 that is ~30 % of Patch-8's time, so it is the next bottleneck after the head.

### Amdahl projection: T128 (1.75 bpw) weights + Patch-8

Model: every weight mat-vec (global linear = global − KV-attn, local − local-attn, head) is sped up by k. KV attention and overhead are unchanged. Three values of k:
- k=4: a realistic packed-ternary CPU kernel vs fp32.
- k=9.14: 16/1.75, the bandwidth ratio vs fp16.
- k=18.3: 32/1.75, ideal bandwidth vs this fp32 baseline.

All speedups below are relative to **Dense fp32** at the same V and thread count.

| V, threads | Dense + T128 (k = 4 / 9.14 / 18.3) | Patch-8 alone | Patch-8 + T128 (k = 4 / 9.14 / 18.3) |
|---|---|---|---|
| 4096, 1 | 1.52× / 1.68× / 1.75× | 8.63× | **25.1× / 39.1× / 50.0×** |
| 4096, 4 | 1.96× / 2.38× / 2.61× | 6.02× | 18.7× / 30.8× / 41.2× |
| 32768, 1 | 1.74× / 2.02× / 2.16× | 3.20× | 11.1× / 20.8× / 31.3× |
| 32768, 4 | 2.30× / 3.05× / 3.49× | 2.16× | 7.7× / 14.6× / 22.6× |

The two levers stack because they hit different parts of the time. T128 alone barely helps Dense at L=4096: KV attention is 34–54 % of its time and T128 does not touch it, so Dense + T128 tops out at ~1.75–2.6×. Patching removes most of that attention, which leaves a weight-bound remainder for T128 to speed up. Caveat: this is a projection. It assumes T128 kernels reach k on 1×384-wide mat-vecs, which has not been measured here.

## 6. Self-test (`--self-test`, run on the VM)

```
bpe roundtrip ok
causality ok dense (P=1): positions 0..t bit-identical for t in boundary/mid-patch
causality ok patch4 (P=4): positions 0..t bit-identical for t in boundary/mid-patch
causality ok patch8 (P=8): positions 0..t bit-identical for t in boundary/mid-patch
causality ok local8 (P=8): positions 0..t bit-identical for t in boundary/mid-patch
decode parity ok dense: max|cached - full| = 2.38e-07
decode parity ok patch4: max|cached - full| = 2.98e-07
decode parity ok patch8: max|cached - full| = 3.28e-07
decode parity ok local8: max|cached - full| = 1.79e-07
bpb accounting ok: uniform 1.783760 == log2(97)*1000/3700
SELF-TEST PASS
```

- **Causality:** perturb y_t for t ∈ {P, 2P (boundary), 8, 11, 2P+3 (mid-patch)}. Assert `max_abs_diff == 0.0` on the logits for **all positions 0..t**, which is stronger than the brief's 0..t−1. Also assert that position t+1 *does* change, so the test is not vacuous.
- **Decode parity:** token-by-token KV-cached decode, from empty context and from a 16-token prefill, crossing several patch boundaries, matches the full forward to < 1e-4 (observed ≤ 3.3e-7).
- **BPB accounting:** a uniform model gives exactly log2(V) × tokens / bytes, with a non-multiple-of-T tail. Tail padding provably does not change the BPB of a patch model.
- BPE: deterministic training, roundtrip on edge cases (empty string, runs of spaces, all 255 non-zero bytes, unseen words). The real BPE-4096 roundtrip is asserted on train/val/test in `--prep`.

## 7. What would change the verdict (not run)

- **Convergence-regime test:** ≥ 10× the compute (GPU), so that Dense beats Local-Only. Then re-measure the equal-token gap. The Amdahl training ceiling (2.53× / 3.47× at V=4096) would still hold. With V=32768 it gets worse, because the head is per-token.
- **Shrink the per-token tax.** Options: a factored or sampled-softmax head; a smaller local decoder (d=128, 1 layer); or a local decoder that predicts bytes, so the head shrinks. Without one of these, Patch-4 cannot pass the 3× training gate by construction.
- **Fix the plateau.** The ~200 s plateau suggests the global path is hard to discover. A sliding local window across the patch boundary, or a lower LR for the backbone, might shorten it.

## 8. Compute hygiene
- One boat.dev `default` VM (4 vCPU / 8 GB), created `--type default --name r5-betD-hier-patch`. No local-Mac training. Other Round 5 VMs (`bx_xae4e3df`, `r5-betB1-*`) were not touched.
- VM stopped at the end (`boat stop bx_aytgabwb`). `boat list` was checked: `boat list --all` shows `bx_aytgabwb r5-betD-hier-patch stopped` (stoppedAt 2026-11-29T16:29:37Z).
