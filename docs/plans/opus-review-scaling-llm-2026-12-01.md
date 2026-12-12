Warning: Code Mode (experimental) isn't available: claude -p and Agent SDK apps get it only when CLAUDE_CODE_EXPERIMENTAL_CODE_MODE is in the env block of --settings (the SDK's settings option). Starting with the ordinary tools.
Warning: this sign-in ends between 2026-12-04 and 2026-12-07 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
No repo reads or experiments here. This is analysis only. I took BitNet-2B4T's config and the compute rates from memory and labeled my estimates.

`★ Insight ─────────────────────────────────────`
- On CPUs and GPUs, LLM decode is limited by how many bytes it moves per token, not by multiplies. Your 0-mul work is aimed at the cost that is already cheap there.
- O(1) state carries over to real LLMs. The 0-multiply part does not, except on silicon you design.
- An int32 integer state is 2× bigger than BF16 and the same size as FLA's fp32 accumulators. It is not a memory win as it stands.
`─────────────────────────────────────────────────`

## Q1. What transfers to 100M–3B LLMs on CPUs and GPUs

**Weights (ternary, LUT-81, pow2 int8): nothing here beats bitnet.cpp or T-MAC.**
- LUT-81 is T-MAC/TL2 with a wider group (4 trits instead of 3). Its benefit is fewer instructions. Decode is limited by DRAM, so fewer instructions buy almost nothing.
- Int8 pow2 activations don't help decode either. Activations are tiny next to the weights.
- On GPUs, tensor cores make multiplies effectively free. Ternary weights help only by shrinking bytes (≤2 bits).
- Verdict: no weight-side win.

**The real untapped lever in your own data is the `lm_head`.**
- BitNet-2B4T's tied FP16 head is 128256 × 2560 × 2 B ≈ 657 MB, which is 55% of the bytes read per token. It is read in full every decode step.
- Quantizing only the head and embedding:

  | Head format | Head size | Total model | Upper-bound decode speedup at short context |
  |---|---|---|---|
  | FP16 (today) | ~657 MB | ~1.19 GB | 1.0× |
  | Q6_K | ~270 MB | ~0.80 GB | ~1.48× |
  | Q4 | ~185 MB | ~0.72 GB | ~1.65× |

- That is far bigger than any sparsity trick. Standard llama.cpp quantize has flags for it (`--token-embedding-type` / `--output-tensor-type`).
- A ternary head is a bad idea. The output layer is the most quantization-sensitive layer, which is why BitNet keeps it in FP16.
- Longer-term: smaller vocabularies (32K) for models under 1B.
- This is engineering, not your discovery. It is still the biggest CPU win available.

**The 2.2× slowdown from ctx=128 to ctx=4096 is mostly a kernel problem, not bandwidth.**
- KV cache per token is 30 layers × 2 × 5 KV heads × 128 × 2 B ≈ 77 KB. At 4K tokens that is ≈315 MB extra on top of ~1.19 GB of weights.
- A pure bandwidth model therefore predicts about 1.26× slowdown, not 2.2×. The other ~1.75× is llama.cpp's CPU attention path at 4 threads (my estimate).
- O(1) state removes the slowdown fully. A Q8 KV cache plus a better attention kernel would recover most of it without changing the architecture.

**O(1) state (DN4 / Shift-DeltaNet): yes, this is the part that transfers.**
- The value is what Qwen3-Next, Kimi Linear and Nemotron-H exploit: constant memory per sequence, a big batching gain when serving, and no quadratic prefill.
- That value comes from the delta-rule recurrence. Making the recurrence multiply-free adds nothing on CPUs or GPUs:
  - chunkwise prefill runs on tensor-core matmuls, and ternary keys don't speed those up;
  - decode state traffic is small next to the weights (1B model: about 12 MB read plus 12 MB write per token, vs about 250 MB of ternary weights).

**The int32 state is a liability.**
- `max|S| = 908K` needs at least 21 bits, so the state is int32. That is 2× BF16 and the same size as the fp32 state FLA keeps internally.
- A state-size win needs int16 or int8 with a per-head block exponent (shift-normalised). That is an unproven but real research question.
- Even then it only matters for pure-linear models at large batch. In hybrids, the attention layers' KV cache dominates memory.

**The MQAR gap at scale is my prediction: it narrows but does not close for pure DN4.**
- Larger `d_k` gives more near-orthogonal ternary codes, so the key-collision part shrinks.
- Three other costs don't shrink with size:
  - the fixed-norm constraint on keys;
  - the coarse α grid (decay of the form `1 − 2^-a`);
  - the β grid (write strength of the form `2^-b`).
- A 3:1 hybrid will hide the gap, because the attention layers do the recall. This matches the Jamba, Samba and Nemotron-H results.
- But a hybrid loses both of your selling points:
  - **0-mul:** attention needs QKᵀ and exp.
  - **O(1) memory:** the attention layers bring the KV cache back.
- The honest framing for a hybrid is "efficient LLM", not "multiply-free".

**ReLU² sparsity: dead for CPUs and GPUs, as you already showed.**
- Speedups need more than 85–90% sparsity, structured at whole-neuron granularity, plus a predictor (Deja Vu / PowerInfer style).
- 65% unstructured sparsity will not get there.

## Q2. Strict 0-mul or two tracks?

**Split into two tracks.**

- **Track HW (strict 0-mul):** the highest-impact scale is 1M–50M, possibly up to 100M. This covers keyword spotting, sensors, always-on tiny LMs, ASICs, FPGAs without DSP blocks, and MCUs without `mul`.
  - Above roughly 100M on commercial CPUs and GPUs, "no multipliers" is irrelevant.
  - At 300M–1B it is purely an ASIC thesis, in the Etched/Groq style. You would need a tape-out-class energy story plus competitive quality.
- **Track LLM (efficient, not pure):**
  - ternary weights;
  - a 4–6-bit head;
  - a delta-rule hybrid with BF16 state;
  - quantized KV in the attention layers.
  - Judge it by bytes per token and memory per sequence, not by multiply count.

**Reviewer reality:**
- A 100M model trained on CPU for 6M tokens gets desk-rejected.
- Before any multiply-free LM paper is accepted, reviewers will ask how it compares with **"Scalable MatMul-free Language Modeling" (Zhu et al., 2024)**. That paper scaled ternary weights plus an HGRN recurrence to 2.7B and ran it on an FPGA. Its mixer still uses elementwise products and float gates.
- Your differentiators are:
  - truly zero multiplies, including gates and normalisation;
  - delta-rule recall (MQAR);
  - bit-exact integer inference across Python → C → RV32 → RTL;
  - silicon numbers.
- That is publishable at ISCA, MICRO, DAC, FPGA or MLSys if you add a scaling trend: 3 sizes, at least 20 tokens per parameter, matched baselines, and more than one seed.

**Also brutal:**
- The −14% vs BitNet comes from 1 seed, 6M tokens, 7.9M parameters. Recurrent models learn faster early, and the gap often closes or flips later. Treat it as unproven.
- Check whether the FP baseline used learned absolute positions. If it did, the +34.7% length-extrapolation result is against a strawman.

## Q3. The one parallel experiment

### Option A (CPU, boat.dev, 1–4 h): MQAR gap anatomy

**Question:** can pure DN4 scale for recall, or is the hybrid mandatory?

**Setup:** P=64 MQAR, the same harness as M6. Start from Float-DN4 + shift (95.5%) and add one quantization at a time, each as its own run:
1. ternary fixed-norm keys;
2. the α/β shift-gate grid;
3. I8 activations;
4. ternary weights.

**Then, on full DN4:**
- sweep `d_k ∈ {32, 64, 128}`;
- add a **0-mul ternary-tap depthwise conv4**. It needs adds only, so it stays pure, and it should also fix the gap=1 and gap=2 failures.

**Seeds:** 2 per cell. Each model is tiny, so each run takes minutes.

**Kill criterion:** if DN4 at `d_k=128` with conv4 is still more than 10 pp below Float-DN4 at P=64:
- pure 0-mul DN4 is not an LLM recall layer;
- stop scaling pure DN4;
- scale only as a hybrid, or as the HW track.

**Pass:** if the gap is at most 3 pp, you have a credible pure-recurrent 0-mul LM layer, and Option B goes ahead.

**Why it matters:** it pins the 22 pp gap on a specific component and tells you whether model width fixes it.

*(Do separately, about 30 min: re-quantize BitNet-2B4T's head to Q6_K and Q4 in bitnet.cpp and measure tok/s at ctx 128 and 4096. Predicted 1.4–1.65×. Kill if below 1.2×.)*

### Option B (one rented H100, about $15–25): first real scaling trend

**Arms (3):**
1. DN4-I8R2, trained with fake-quant via the straight-through estimator; bit-exact evaluation afterwards on CPU;
2. BF16 GatedDeltaNet using FLA kernels;
3. a LLaMA-style BitNet-b1.58 transformer with RoPE.

**Data:** FineWeb-Edu with a 32K vocabulary.

**Sizes:** about 30M and 125M parameters, at about 20 tokens per parameter (0.6B and 2.5B tokens). A third size (60M) if budget allows.
- Compute for 125M: 125M × 2.5B × 6 ≈ 1.9e18 FLOPs, about 2–3 h per arm with unfused kernels (estimate).

**Evaluation:**
- validation PPL;
- LAMBADA;
- MQAR;
- length extrapolation to 4× the training context.

**Kill criterion:**
- DN4 more than 5% worse in PPL than BitNet at 125M, **or** the gap widens from 30M to 125M (diverging slope) → no LLM scaling claim; position the work as HW / ≤100M.
- Within ±3% and a parallel slope → justified next step is 350M, or QAT distillation from SmolLM2-360M (LoLCATs / Mamba-in-Llama-style conversion). That is the cheap route to a quality model at 1B.

## Q4. Positioning

- **Defensible breakthrough:** a bit-exact, end-to-end multiply-free *delta-rule* recurrent LM, verified across four stacks down to RTL. It has measured silicon wins (3.68× area, 2.1× f_max, 0 `$mul`) and integer state that stays stable over 2K tokens (Δbpb 4e-5).
  - This is a hardware co-design contribution for sub-100M always-on models.
- **Must-do:** compare directly against Zhu et al. 2024 (MatMul-free LM) on its own terms. Without that, reviewers reject.
- **Trap 1:** claiming CPU or GPU LLM speedups from "0-multiply". On those platforms the lever is bytes. Your own `ffn_down` result showed it: 0.93–0.97× (slower) at 4 threads.
- **Trap 2:** headlining "−14% PPL vs Transformer" or "O(1) + 0-mul at 3B scale" before multi-seed, at least 20-tokens-per-parameter evidence. And never call a 3:1 attention hybrid "multiply-free" or "O(1)".

The head re-quantization, the integer-state compression and the MQAR gap decomposition are all untested. They are hypotheses with a measurement attached, not results.
