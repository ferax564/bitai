Warning: Code Mode (experimental) isn't available: claude -p and Agent SDK apps get it only when CLAUDE_CODE_EXPERIMENTAL_CODE_MODE is in the env block of --settings (the SDK's settings option). Starting with the ordinary tools.
Warning: this sign-in ends between 2026-12-04 and 2026-12-07 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
**Verdict:** split into two tracks. Strict 0-mul is silicon thesis, not CPU/GPU LLM thesis. Only piece that transfers to big LLMs is O(1) state, and that is not yours alone: FP GatedDeltaNet has it too.

## Q1. What transfers to 100M–3B on CPU/GPU

| Piece | Transfers? | Why |
|---|---|---|
| Ternary + `LUT-81` / add-only matmul | No | `bitnet.cpp` TL1/TL2 and T-MAC already do this. Decode is bandwidth-bound; bytes moved per token is the cost, not MAC type. |
| 0-multiply itself | No | SIMD multipliers are free on CPU, tensor cores on GPU. No gain at any scale. |
| O(1) state | Yes, biggest lever | Kills KV cache growth and the context slowdown. |
| Integer state | No perf gain | `max\|S\|` = 908K needs ~21 bits, so `int32` state is 2x the bytes of BF16. Gain is determinism, not speed. |
| Low-bit `lm_head` | Yes, but known engineering | Biggest cheap win on 2B4T, not from your discoveries. |
| `ReLU²` sparsity | No | You measured it dead. Stay dead. |

- **Context slowdown (my estimate, assuming 2B4T is d=2560, 30 layers, no KV sharing):** FP16 KV cache at ctx 4096 ≈ 1.26 GB, read every token, on top of 1.19 GB weights. That roughly doubles bytes per token and matches your measured 56.5 → 26.1 tok/s.
- **DeltaNet state at same shape:** ~10M entries, 20–40 MB, flat in context. So O(1) state should remove the 2.2x slowdown. Caveat: state is read and written every token, so at ctx 128 it may not beat attention. Crossover context is unmeasured.
- **MQAR gap, two separate gaps:**
  - Float-DN4 → 0-mul DN4 (99.9 → 94.5 at P=32, 95.5 → 71.8 at P=64) is quantization cost: fixed-cardinality ternary keys have more crosstalk. Wider `d_k` should shrink it; it will not vanish.
  - DeltaNet family → Transformer (62–67% vs 94.1% at P=128) is family-level. Even FP GDN has it.
- **Hybrid 3:1:** masks both gaps, since attention layers do exact retrieval. But full attention brings back O(T) KV cache (4x smaller) and softmax. Use sliding-window attention (W=64–256) to keep O(1); it also fixes your gap ∈ {1,2} failure.
- **GPU/CPU answer:** ternary weights + BF16 GDN state is equal or better than integer state. On GPU, strictly better.
- **`lm_head`:** 128K × 2560 × FP16 ≈ 657 MB, and every token reads all of it. Untie it: keep input embedding as is (one row lookup, free), make output head int8 or ternary. Roughly 40% fewer bytes per token at short ctx (estimate).

`★ Insight ─────────────────────────────────────`
- Your own Sky130 numbers show the limit: 3.68x area win becomes 1.40x system energy. Memory already dominates at tile scale; at 100M+ params in DRAM it dominates completely.
- LM table lacks the right baseline. You compare DN4 to Transformer and BitNet, never to FP GatedDeltaNet on LM. Reviewers ask this first.
`─────────────────────────────────────────────────`

## Q2. Insist on 0-mul, or split

- **Split.**
- **Track S (strict 0-mul, silicon):** highest impact at 1M–30M params: MCU without `mul`, iCE40, ASIC always-on. One ~100M model is useful only as a "it scales as LM" proof point.
- **Where 0-mul stops paying:** on commercial CPU/GPU, never pays. On silicon, it stops when weights leave on-chip SRAM, roughly above tens of MB.
- **Track L (LLM efficiency):** ternary weights + O(1) state + sliding-window hybrid + low-bit head. Allow multiplies and FP state. Keep integer path as an option.
- **Would community care about converged 100M–300M 0-mul model?**
  - Current evidence (6M tokens, 1 seed, <1 token per param) is not accepted anywhere. Rankings often flip at convergence.
  - Distilled or GPU-trained is fine; reviewers accept that. CPU-trained 100M is not feasible anyway.
  - Realistic outcome: solid MLSys/DAC/tinyML paper, possible ISCA with silicon. NeurIPS/ICLR only if it matches FP GDN at matched tokens, 3+ seeds, standard evals. Not a breakthrough by itself.

## Q3. One parallel experiment

**Option A (CPU, now): does the PPL gap survive 10x tokens?**
- **Arms:** FP-Transformer, BitNet-b1.58, FP-GatedDeltaNet+shift (new), DN4-I8R2. Same d=384, ~7.87M params, BPE-4096, same corpus.
- **Run:** one VM per arm, as many tokens as 3.5 h allows (target ~60M). Log test PPL at 6M / 12M / 24M / 48M.
- **Kill:** gap vs BitNet under 3% or flipped at the largest budget, or DN4 more than 5% worse than FP GDN. Then the PPL claim is a small-data artifact and Track L has no quality story.
- **Why:** every scale decision rests on that −12.8%. Cheapest way to learn if it is real.

**Option B (one H100, ~$10): 50M params, 300M tokens, FineWeb-Edu.**
- **Arms:** FP-Transformer, BitNet-b1.58 Transformer, FP-GDN+shift, DN4-I8R2 QAT, Hybrid 3:1 DN4 + sliding-window attn (W=128). d=512, 12 layers, T=1024.
- **First step:** 5-minute throughput test per arm. If custom DN4 ops run under ~100K tok/s, cut to 3 arms (BitNet, FP-GDN, Hybrid).
- **Eval:** val PPL, length extrapolation to 4K/8K, shifted-MQAR at P=64/128.
- **Pass:** Hybrid PPL ≤ BitNet and ≤ 1.08x FP-GDN.
- **Kill:** DN4 and Hybrid both over 1.10x BitNet PPL.

## Q4. Positioning

- **Defensible core:** bit-exact, multiply-free, O(1)-state sequence model, verified Python → C → RV32IC → Sky130 RTL, with measured drift bound (≤17.5 LSB over 2,048 tokens). Rare and reproducible.
- **Second asset:** length extrapolation (+1.3% vs +34.7% FP). Likely survives scale better than the PPL number.
- **Honest claim:** efficiency at parity, not accuracy win. Your converged INT8 GRU already matched XRAC on Demo B.
- **Trap:** headline "−14% vs BitNet" or "more efficient LLMs" from 6M tokens and 1 seed. Second trap: scaling params before scaling tokens and adding the FP-GDN LM baseline.

Not checked: no literature search run; 2B4T shape and all throughput/byte figures above are my arithmetic, not measurements. Risk: Option B budget depends on DN4 training throughput, which is unknown until the smoke test.
