# BitAi → CPU / normal LLM: physics filter + plan

Read all 5 files. One code check: `tools/bench_m9_lm_ablation.py` line 11 defines A1 as "L2 q/k, sigmoid a/b/gate, float W" — **dense float keys, no top-K**.

`★ Insight ─────────────────────────────────────`
- A1's `40.98` PPL is zero evidence for sparse-key state in LMs. Top-K keys are only tested inside the `+53.4%` A2 bundle. The O(K) LLM story rests on an unmeasured cell.
- At `d_k=128` state is ~64 KB/layer: lives in L2. The `7.26×` SRAM ratio buys nothing on CPU. O(K) matters only when state outgrows cache.
- CPU decode currency is DRAM bytes/token. bitnet.cpp 2B4T streams 1.19 GB/token; `55.3%` is the F16 head.
`─────────────────────────────────────────────────`

## 1. Physics filter

**Transfers:**
- **Head compression.** M9: per-row int8 head `+0.0000` BPB. M5A: head = 656.7 MB/token. Biggest proven CPU lever; no new science.
- **Constant state instead of KV cache.** M5A's own numbers: decode drops `20.87 → 7.44` tok/s (1T) and `56.5 → 26.1` (4T) from depth 128 to 4096. Property of the GDN/linear-RNN family, not a BitAi invention.
- **Capacity decoupled from traffic** (sparse key + scalar lazy decay). Transfers only at mega-state (`d_k ≥ ~8K`, state ≫ L2), and only if the LM uses the capacity. P5 says not yet.
- **1.58-bit body + float gated state** (A4: PPL tie with BitNet, `−1.1%` length extrapolation vs `+149%`). Transfers as an ingredient.
- **A1 recipe.** Candidate only: 7 changes, 1 seed, LR at grid edge, 4.2M params.

**Drop (Track 1 only):**
- Strict 0-mul body, CSD gains, pow2 activations, shift-norm, ternary conv4, ternary head. A2 `+53%`; multipliers free on CPU.
- int16 block-exponent, `dead_rule`, saturating λ, extrema tile. On CPU: fp16/bf16 state times one float scalar per head.
- `7.26×`, `10.5–24.3×` cycle ratios, `0 vs 113k` multiplies as CPU claims.
- Unstructured `ReLU²` skipping. M5A: `0.93–0.97×` at 4T, ceiling `+4–13%` even at infinite kernel speedup.
- Hard-key DN4 as LM mixer (`62.08`, P5 negative).

**Physics trap in "Mega-State":** a dense `d → d_k` key projection costs `d·d_k` weights per head per token. At `d=2560, d_k=65536` that is ~42 MB ternary per head, so weight traffic eats the O(K) win. Needs product keys (two `d → √d_k` projections, top-K over pair sums) or hashing.

## 2. Breakthrough proposals

1. **Head diet (two-stage logits).** Untie the head. Stage 1: int8 low-rank sketch (128K × 256 ≈ 33 MB) picks ~2K candidates. Stage 2: exact int8 rerank (~5 MB). Head traffic 657 → ~40 MB; token 1.19 → ~0.57 GB. **Projection** (bandwidth-proportional): ~2× decode at short context. Full int8 head alone: ~1.35× (M5A's own projection).
2. **A1 deconfound + sparse-key cell.** Unlocks or kills everything below.
3. **Product-Key Lazy DeltaNet (PK-DN).** Float, `d_k` 2K–64K, K = 8–16, product-key addressing, scalar lazy decay. Delta rule stores about `d_k` associations (rank limit), so capacity grows linearly at flat ~1–2 KB/token touched. This is a writable-at-inference product-key memory.
4. **Hybrid SWA-256 + mega-state.** P5 read correctly: local context needs a local mechanism; state should own only >256 tokens. KV bounded to the window gives flat RSS at any context.
5. **Retrofit by distillation.** Take a pretrained open 0.5–1B LLM, replace upper-layer global attention with window + PK-DN, distill layerwise. Only affordable route to "normal LLM" without pretraining from scratch.
6. **Ternary block-MoE FFN** (parked). Structured sparsity that streams contiguously: top-1 of 4 expert blocks skips ~75% of FFN bytes. Needs training from scratch; body share only matters after the head is fixed.

Not proposing: sparse chunkwise Triton kernels (premature before #2), and state compression for existing linear LLMs (state already tiny, no bottleneck).

## 3. Ranked top-5 (M10b-route untouched)

| # | Tests / builds | Compute (honest) | PASS / KILL | Outcome if PASS |
|---|---|---|---|---|
| **1** | Head diet on real bitnet.cpp 2B4T: (a) untied int8 head, (b) two-stage shortlist. Measure `tg64` at 1T/4T, depth 128/4096, PPL, top-40 shortlist recall. | CPU only, one boat VM, ~1–2 days. Needs the bf16 checkpoint or a loader patch (fork's `llama-quantize` rejects I2_S). | (a) PASS ≥ 1.25× decode at 4T d=128, PPL ≤ +1%; KILL < 1.10×. (b) PASS ≥ 1.7×, recall ≥ 99%; KILL < 1.3× or recall < 97%. | First shippable CPU result; upstreamable PR. ~1.3–2× decode on any big-vocab small LLM. |
| **2** | M9 protocol, 3 seeds, LR `{2,3,4,6,8}e-3`. Arms: FPGDN, FPTF, A1, three leave-one-out A1 arms (conv4→shift, ReLU²→SwiGLU, out-gate), **A1 + top-8 keys @ `d_k=64`**, **A1 + top-8 @ `d_k=256`**. | ~30 runs × ~2 h on 8-vCPU VMs at 4 lanes ≈ 15–20 VM-hours plus sweeps. CPU fine. | A1: PASS ≥ 5% PPL under tuned FPGDN, 3-seed CI excludes 0; KILL < 2%. Sparse key: PASS ≤ +3% PPL at iso-`d_k`, or ≤ 0% at `d_k=256`; KILL > +8% both. | Converts a 1-seed anecdote into a claim, or ends it. KILL on sparse key means O(K) state stays ASIC-only. |
| **3** | PK-DN capacity law on MQAR: `d_k ∈ {128, 512, 2048, 8192}`, K=8, P up to 4096, float. Fit P@95% vs `d_k`; log touched bytes/token and key-gen weight bytes. | 1 GPU (L4/A100 class), ~15–30 GPU-h. CPU too slow at `d_k ≥ 2048`. | PASS: exponent ≥ 0.8, touched bytes flat ±20%, 3/3 seeds train at 2048. KILL: exponent < 0.5 or product-key recall > 3 pp under dense-key at iso-`d_k`. | Scaling law: memory capacity at zero marginal bandwidth. Publishable alone. |
| **4** | P5 redone with a ceiling: 30–50M params, train T ≥ 2048, long-doc corpus. Arms: FPTF full attention, SWA-256, SWA-256 + GDN, SWA-256 + PK-DN. Metric: fraction of the (FPTF − SWA-256) suffix-NLL gap recovered. | 1 A100, ~60–80 GPU-h (4 arms × 3 seeds). | PASS ≥ 50% recovered, CI excludes 0. KILL < 20%. Guard: ceiling gap < 0.01 nats/tok means benchmark invalid; change task, conclude nothing. | Fixes P5's blind spot (no attention ceiling, 4.2M params, 4,000 steps). PASS gives real long-context LLM memory at O(1) RSS. |
| **5** | Retrofit distill on an open 0.5–1B LLM, then CPU decode at 32K context. Only if #2 sparse-key and #4 pass. | 200–500 A100-hours plus CPU bench days. Biggest spend; gated. | PASS: PPL ≤ +5%, ≥ 70% of teacher on long-context retrieval, ≥ 3× decode at 32K 4T, flat RSS. KILL: PPL > +15% or retrieval < 40%. | The actual "normal LLM" claim. Only this moves Track 2 from 3–4/10 toward 7+. |

Order logic: #1 pays regardless of everything else. #2 is cheap and gates #3–#5. #3 and #4 can run in parallel after #2. Do not spend GPU on #5 before both pass.

Skipped: did not read the other review docs or the STE/model code beyond the A1 definition line; no web check of prior art (product-key memory, hybrid SWA + linear state), so novelty of #3/#4 is unverified. Risk: all speedups in #1 and #5 are bandwidth-proportional projections, not measurements, and the 128K vocab / 2560 width are inferred from M5A byte counts.
