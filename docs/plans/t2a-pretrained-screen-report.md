# T2-A — Pretrained 1B–2B systems profile, capacity bound and `L1` tap-anatomy screen

**Status:** complete, **uncommitted** (for independent Fable 5.2 + Astra audits).
**Host:** one `boat.dev` `--type large` VM `t2a-track2-screen` (`bx_9c2a9a76`), stopped after the run.
**Tool:** `tools/bench_t2a_pretrained_screen.py` (+ parameterized C microbench `tools/bench_t2a_cpu_microbench.c`, adding `-DNH/-DDK/-DDV` shape overrides to M12's kernel while keeping `tools/bench_m12_cpu_microbench.c` byte-identical to M12 `d0db77fe…`).
**Artifacts:** `results/t2a_pretrained_screen/` — `host_and_provenance.json`, `microbench.json`, `parity.json`, `speed_llamacpp.json`, `speed_llamacpp_attempt1_unpaired_control.json` (superseded, kept), `rss_llamacpp.json`, `torch_decode_gdn.json`, `taps.json`, `ablate.json`, `gates.json`, `ablate_machinery_check.json`, `selftest.json`, `scripts/`, `logs/` (home paths scrubbed), `manifest.json`.

## 0. Verdicts

| Gate | Verdict | Decisive numbers |
|---|---|---|
| **`G_SPEED`** | **KILL** | Qwen3.5-2B Q8_0, 4T, batch 1, 2K depth: `skip_state` (GDN + conv) = **1.44%** (`S_inf` **1.015×**); tighter `gdn_only` = **2.38%** (95% upper ≈4%, worst-case including all ~4% unattributed ops ≤8% → `S_inf` ≤1.09×). Pure GDN 1.3B (composed projection, omitting short conv): `f` = **4.13%** → `S_inf` **1.043×**. Both primaries fail `S_inf ≥ 1.30` and `S_real ≥ 1.20` by 3–6×. |
| **`G_CAP`** | **PASS (letter of the gate only; INT8 on pure GDN only)** | 12 GiB: pure GDN (context-independent, derived fixed cost) INT8 **685** vs BF16 **388** sessions = **1.765×** (1 B/row metadata; **679 / 388 = 1.750×** at 1 B/64 vals). INT16 vs BF16 = **0.997–1.000×** on both models. Qwen3.5-2B best = **1.138×** (INT8, 2K), falling to **1.020×** at 16K. Published 9.17× shared-value-basis scenario (arXiv:2612.02307, measured on Qwen b=8) projects to **3.131×** on pure GDN. |
| **`G_L1_ANAT`** | **KILL** (anatomy criterion fails on all three checkpoints) | K's dominant weight-energy tap is lag 1 relative to V in **33.3% / 0.0% / 20.8%** of recurrent layers (Qwen3.5-2B / GDN-pure 1.3B / DeltaNet 1.3B), far below 70%. Joint `Q=0, K=1, V=1` appears in **11/18, 22/24, 14/24** layers (`dom K = dom Q + 1` in **94.4% / 91.7% / 70.8%**). Zero-training projections: best K→lag-1-only arm **+58.7%** (Qwen) / **+68.6%** (GDN) / **+82,730%** (DeltaNet) vs ≤+3%; L1 projection ≥ +1,903%. |

**Recommendation: do not fund `T2-B`/`T2-C` AVX-512 work; cleanly close Track 2 systems.** The speed route — the only route Astra scores ≥8.5 — is dead by an order of magnitude: the recurrence is 1–4% of real decode, so even deleting it buys ≤1.04×. The capacity gate passes by its letter, but only through plain INT8 on the pure-GDN checkpoint (a 2× storage ratio that Astra scores ≤7.5 and that the published 9.17× method dominates); INT16 — the representation M12 actually built — gives exactly 1.00× over BF16. If the auditors want to honor the letter of the capacity pass, the only defensible follow-up is a ≤4 h INT8-vs-BF16 quality smoke test on pure GDN (T2-B step 1, 32 docs, ≤0.5% PPL), explicitly scored ≤7.5. §5 has the full reasoning.

## 1. Step 0 — Host, toolchain and checkpoint pins

| Item | Value |
|---|---|
| CPU | `AMD EPYC`, family 26 (0x1A) model 2 stepping 1 (**Zen 5**), KVM guest, 8 vCPU = 8 cores × 1 thread, 1 socket, 1 NUMA node |
| ISA | `avx2 fma f16c avx512f/dq/bw/vl/cd avx512_vnni avx512_bf16 avx512ifma avx512vbmi avx512_vbmi2 avx512_bitalg avx512_vpopcntdq avx_vnni gfni vaes`; **no** `avx512_fp16`, **no** AMX |
| Caches (sysfs, cpu0) | L1d 48 KiB 12-way · L1i 32 KiB · **L2 1 MiB/core** 16-way · **L3 32 MiB shared** (cpus 0–7) 16-way · 64 B lines |
| RAM / swap | 16,374,764 kB; **swap disabled** (`swapoff -a`, SwapTotal 0 kB) |
| Kernel / compiler | Linux 6.8.0-117-generic · GCC 13.3.0 (Ubuntu 24.04) · Python 3.12.3 |
| Python stack | torch 2.11.0+cpu (cpu_capability AVX512) · transformers 5.26.0 · flash-linear-attention (fla) 0.6.1 · triton 3.9.0 (import only) · numpy 2.2.6 |
| llama.cpp | `ggml-org/llama.cpp` @ `0a069810e605f3d5486bfea489164dba46647614` (2026-12-05), CMake Release, `GGML_NATIVE=ON`, `-O3 -march=native` (GCC default `-ffp-contract=fast`: **FMA on**). Native `qwen35` arch with fused `GGML_OP_GATED_DELTA_NET`. |

| Checkpoint | HTTP | HF commit SHA | `config.json` SHA-256 | safetensors bytes |
|---|---|---|---|---|
| `Qwen/Qwen3.5-2B-Base` | 200 | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | `ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4` | 4,548,221,488 (BF16) |
| `m-a-p/1.3B-100B-GatedDeltaNet-pure` | 200 | `930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa` | `ba28e5b038a719b54b078af85dd2bc81415b33ee6ac9eb7a972d54481e8d26a6` | 5,865,425,320 (FP32) |
| `fla-hub/delta_net-1.3B-100B` | 200 | `b4dcbbafd4fde802717bdec3008d4aba9cb3a1f8` | `506e45ed5e44aad13566ddd797dc16367bd00b30342697748e62e0fc6f57cff6` | 2,731,391,664 (BF16) |

All three repos were public and downloaded at the pinned commit; no substitution. Per-file SHA-256 for every safetensors/json file is in `host_and_provenance.json`. GGUFs (`qwen35-2b-{f32,bf16,q8_0,q4_k_m}.gguf`) were converted on the VM with `convert_hf_to_gguf.py` / `llama-quantize` at the pinned llama.cpp commit; their SHA-256 are recorded and **none is committed**.

**Model-loading notes.** (i) **Qwen3.5-2B**: llama.cpp supports it natively (`qwen35`), CPU-only, no patches. (ii) **fla models on CPU**: fla's kernels are Triton/GPU-only, so the tool replaces them with fla's own PyTorch references (`naive_chunk_gated_delta_rule` for prefill, `naive_recurrent_gated_delta_rule` for single-token decode, `naive_gdn_gate`), a torch `F.conv1d` short conv, torch RMSNorm/gated RMSNorm/SwiGLU. Validation: chunked prefill logits vs token-by-token recurrent decode agree to **1.04e-6 (GDN) / 9.1e-7 (DeltaNet)** max relative error. (iii) The m-a-p checkpoint carries a per-layer `attn.D` tensor that fla 0.6.1 no longer defines; it is **exactly 0.0 in all 24 layers × 8 heads**, so dropping it is exact under any skip-connection semantics. (iv) There is **no llama.cpp loader** for fla `GatedDeltaNet`; per Astra's rule that is an engineering blocker, not a zero baseline, so the pure-GDN speed number is an explicitly labeled, deliberately **optimistic** composed bound (§2.3) plus a measured PyTorch profile.

**Parity (llama.cpp vs HF, pinned 2,048-token WikiText-2 sample):** see §2.1.

## 2. Step 1 — Batch-1 decode profile and Amdahl speed bound (`G_SPEED`)

### 2.1 Reference parity
Sample: the first 4,096 Qwen tokens of the joined WikiText-2 raw test text (text SHA-256 `696cca6b65a171b0…`, file SHA-256 `55e1e29f7dec43dd…`, first-2,048 token-id SHA-256 `435403d28163c7cd…`). llama.cpp's tokenizer reproduces the HF token ids for **all 4,096 tokens** (`tokenization_match = True`). `llama-perplexity -c 2048 -b 2048 --chunks 1` scores the second half of the first 2,048-token chunk (1,023 predictions, tokens 1025–2047); the HF reference scores the same positions in one teacher-forced pass. llama-perplexity prints 4 decimals (resolution ≈ ±0.0006%).

| Runtime · weights | PPL | rel. vs HF FP32 |
|---|---|---|
| HF transformers 5.26 · FP32 (reference) | 8.19405 | — |
| HF transformers · BF16 | 8.19530 | +0.0152% |
| **llama.cpp · F32 GGUF** (identical precision) | 8.1944 | **+0.0043%** → parity **PASS** (≤0.1%) |
| llama.cpp · BF16 GGUF | 8.1949 | +0.0104% (-0.0048% vs HF BF16) |
| **llama.cpp · Q8_0 GGUF** (deployment weights profiled in §2.2) | 8.1915 | -0.0311% |
| llama.cpp · Q4_K_M GGUF (not used for the gate) | 8.5335 | +4.14% |

Q8_0 is quality-qualified against the BF16-original reference (−0.03%), so the speed profile uses Q8_0 as the primary deployment cell and BF16 as the secondary cell.

### 2.2 Qwen3.5-2B in llama.cpp: per-component decode fractions

Protocol: `llama-bench -p 0 -n 256 -d 2048 -fa 1 -r 1`, batch 1, warm weights (llama-bench warmup + page cache), **8 paired rounds** (Q8_0; 4 for BF16), variant order rotated each round. To decompose time, a second build of the same commit (`llama.cpp-skip`, patch in `scripts/skip_patch.py`) skips selected ggml ops when `T2A_SKIP` is set: `gdn` = `GGML_OP_GATED_DELTA_NET`, `conv` = `GGML_OP_SSM_CONV`, `attn` = `GGML_OP_FLASH_ATTN_EXT`, `head` = the `result_output` mat-mul, `proj` = all other mat-muls. Outputs of skipped ops are stale, so these are **timing-only** ablations: `S_inf = t_noskip / t_skip_state` is a *measurement* of "delete the recurrence entirely". `noskip` (skip build, nothing skipped) is a paired variant and the baseline for every fraction; it matches the production build (`noskip/full` = 0.994 at 4T, 0.981 at 1T).

| Weights · threads | production ms/tok | `noskip` ms/tok | **state (GDN+conv)** | GDN op only | full attention | LM head | projections+FFN | rest |
|---|---|---|---|---|---|---|---|---|
| **Q8_0 · 4T** | 37.37 (26.8 tok/s) | 36.70 | **1.44%** | 2.38% | 4.85% | **23.32%** | **66.12%** | ≈4% |
| Q8_0 · 1T | 84.81 | 83.41 | **3.61%** | — | — | 22.14% | — | — |
| BF16 · 4T | 59.67 | 62.10 | **−1.08%** (noise floor) | — | — | — | — | — |
| BF16 · 1T | 105.60 | 101.31 | **1.42%** | — | — | — | — | — |

Fractions are medians of paired per-round ratios. Round-to-round drift on the shared VM is ~±5% in absolute ms/tok; paired ratios remove most of it, and the residual noise floor on a single fraction is about ±1–2 pp (BF16 4T comes out slightly negative; GDN-only exceeds GDN+conv at Q8_0 4T). Sampling (`llama-completion`, default sampler chain, 248k vocab) costs **0.21 ms/token** (53.6 ms / 256 at 4T; 0.22 ms at 1T) and is added to the denominator. The first speed attempt (`speed_llamacpp_attempt1_unpaired_control.json`) measured a similar f (2.7%, against the production build) but ran the build control unpaired at the end, where a 5% drift appeared; it was replaced by the paired design above rather than corrected post hoc.

**What actually dominates decode:** weight-streaming GEMVs (66%) and the 248,320 × 2,048 tied **LM head (22–23%)**. The six full-attention layers at 2K cost ~5%. The 18 GDN layers' complete recurrence is ~1.5% at 4T.

### 2.3 Pure GDN 1.3B: two bounds, both labeled

1. **Optimistic composed bound (gate input).** `t_state` = the M12 FP32 kernel at the real shape (24 layers × 8 heads × 256×256, FMA on), taking the *larger* of the hot real-shape time and the cold time scaled from the 64-layer run (state evicted by weight streaming): 1.068 ms at 4T (2.040 ms at 1T). `t_rest` = Qwen's measured non-state, **non-attention** time, scaled by weight parameters streamed per token (GDN 1.401 B = 1.466 B total minus the untied input embedding; Qwen 1.943 B): 24.80 ms at 4T. → `f` = **4.13%** (4T), 3.57% (1T).
2. **Measured PyTorch FP32 decode (supporting, non-production).** fla model with the reference ops above, recurrence and conv timed inside the patched functions, 2K prompt + 64 tokens, 2 rounds: 234.5 ms/tok, `f` = **9.31%** at 4T (12.0% at 1T). PyTorch's per-op overhead on three separate depthwise convs (≈11 ms/token alone) inflates `f`; even so `S_inf` = 1.10×.

### 2.4 FMA-on vs FMA-off kernel microbench (`s_real`)

`tools/bench_m12_cpu_microbench.c` unchanged except compile-time shape; built `-O3 -march=native -fopenmp` with `-ffp-contract=fast` (FMA on) and `-ffp-contract=off`; 12 paired rounds × 60 steps; 1T and 4T inside each run; every kernel bit-checked 4T == 1T == scalar no-vectorize reference (**all 42 checks — 14 runs × 3 kernels — pass, including FMA on**). Regime labels assume the 32 MiB L3.

| shape | layers | state FP32/INT16 MiB | regime | thr | FMA | FP32 ms | INT16 ms | **INT16/FP32** | dyadic/FP32 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen 16×128² | 4 | 4 / 2 | both fit L3 | 1T | on | 0.063 | 0.099 | 0.641 | 0.693 |
| | 4 | | | 1T | off | 0.064 | 0.107 | 0.594 | 0.642 |
| | 4 | | | 4T | on | 0.018 | 0.025 | 0.713 | 0.768 |
| | 4 | | | 4T | off | 0.020 | 0.031 | 0.646 | 0.690 |
| | **18 (real)** | 18 / 9 | both fit (borderline) | 1T | on | 0.308 | 0.438 | **0.696** | 0.767 |
| | 18 | | | 1T | off | 0.333 | 0.491 | 0.679 | 0.724 |
| | 18 | | | 4T | on | 0.107 | 0.145 | **0.736** | 0.783 |
| | 18 | | | 4T | off | 0.108 | 0.156 | 0.709 | 0.753 |
| | 30 (M12 size) | 30 / 15 | only INT16 fits | 1T | on | 0.627 | 0.771 | 0.825 | 0.906 |
| | 30 | | | 1T | off | 0.713 | 0.829 | 0.859 | 0.917 |
| | 30 | | | 4T | on | 0.246 | 0.250 | **1.050** | 1.110 |
| | 30 | | | 4T | off | 0.256 | 0.265 | 0.965 | 1.015 |
| | 128 | 128 / 64 | neither fits | 1T | on | 4.849 | 4.400 | 1.109 | 1.147 |
| | 128 | | | 1T | off | 5.336 | 4.819 | 1.112 | 1.142 |
| | 128 | | | 4T | on | 2.958 | 1.568 | **1.909** | 1.863 |
| | 128 | | | 4T | off | 2.998 | 1.641 | 1.712 | 1.836 |
| GDN 8×256² | 2 | 4 / 2 | both fit L3 | 1T | on | 0.063 | 0.098 | 0.639 | 0.703 |
| | 2 | | | 1T | off | 0.062 | 0.109 | 0.565 | 0.617 |
| | 2 | | | 4T | on | 0.018 | 0.026 | 0.682 | 0.743 |
| | 2 | | | 4T | off | 0.023 | 0.033 | 0.690 | 0.723 |
| | **24 (real)** | 48 / 24 | only INT16 fits | 1T | on | 1.408 | 1.372 | **1.030** | 1.119 |
| | 24 | | | 1T | off | 1.395 | 1.414 | 0.997 | 1.058 |
| | 24 | | | 4T | on | 0.309 | 0.376 | **0.822** | 0.873 |
| | 24 | | | 4T | off | 0.315 | 0.409 | 0.765 | 0.805 |
| | 64 | 128 / 64 | neither fits | 1T | on | 5.439 | 4.480 | 1.203 | 1.365 |
| | 64 | | | 1T | off | 5.210 | 4.605 | 1.114 | 1.205 |
| | 64 | | | 4T | on | 2.848 | 1.297 | **2.225** | 2.392 |
| | 64 | | | 4T | off | 2.443 | 1.356 | 1.751 | 1.909 |

**`s_real` (FMA on, 4T, real layer count) = 0.736 (Qwen) and 0.822 (GDN): INT16 is *slower* than FP32 at the real shapes on this host.** INT16 wins only when neither format fits L3 (1.91× / 2.23×), which is the regime M12's 30-layer run sat in on its host. On this Zen 5 with 32 MiB L3, the M12 30-layer size gives 1.05×, not 1.893×. For the Amdahl bound I report both `s_real` and the optimistic `s_opt` = the maximum over all measured sizes (1.909 / 2.225).

### 2.5 Amdahl bounds and gate

| Checkpoint · cell | `f_state` (incl. sampling) | `S_inf = 1/(1−f)` | `S_real` @ `s_real` | `S_real` @ `s_opt` |
|---|---|---|---|---|
| **Qwen3.5-2B Q8_0 · 4T** (primary) | 1.43% | **1.015** | 0.995 | **1.007** |
| Qwen3.5-2B Q8_0 · 1T | 3.60% | 1.037 | 0.987 | 1.018 |
| Qwen3.5-2B BF16 · 4T | −1.08% (≈0) | 0.989 | 1.004 | 0.995 |
| Qwen3.5-2B BF16 · 1T | 1.42% | 1.014 | 0.995 | 1.007 |
| **GDN-pure 1.3B composed Q8_0 · 4T** (primary, optimistic) | 4.13% | **1.043** | 0.991 | **1.023** |
| GDN-pure 1.3B composed Q8_0 · 1T | 3.57% | 1.037 | 0.992 | 1.020 |
| GDN-pure 1.3B PyTorch FP32 · 4T (supporting) | 9.31% | 1.103 | 0.980 | 1.054 |
| GDN-pure 1.3B PyTorch FP32 · 1T (supporting) | 11.97% | 1.136 | 0.975 | 1.071 |

Astra's thresholds: `S_inf ≥ 1.30` needs `f > 23.1%`; at M12's 1.893× kernel it needs `f ≥ 48.9%`. The measured `f` is 1–4% in production-class runtimes and ≤12% even in an overhead-inflated PyTorch loop. **`G_SPEED` = KILL on both primaries.** This confirms Fable's arithmetic estimate (~1%) with measurement.

## 3. Step 2 — 12 GiB concurrent-session capacity bound (`G_CAP`)

**Measured RSS** (`llama-batched-bench`, Q8_0, mmap, `-fa on -kvu`, 8T, `/usr/bin/time -v` peak RSS):

| prompt P | sessions N | ctx | peak RSS MiB |
|---|---|---|---|
| 2048 | 1 | 2,080 | 2,117.1 |
| 2048 | 4 | 8,320 | 2,251.7 |
| 2048 | 16 | 33,280 | 2,812.4 |
| 8192 | 1 | 8,224 | 2,197.0 |
| 8192 | 4 | 32,896 | 2,555.0 |

Measured slope at P=2048: **46.35 MiB/session** vs analytic 43.64 MiB (F16 KV 6 layers × 2 × 2 heads × 256 × 2 B = 12 KiB/token × 2,080 = 24.4 MiB; FP32 matrix state 18 × 16 × 128² × 4 B = **18.0 MiB**; FP32 conv state 18 × 6,144 × 3 × 4 B = 1.27 MiB); the 2.71 MiB remainder (per-sequence logits/output buffer, allocator slack) is carried as per-session overhead. At P=8192 the slope is 119.3 MiB vs 115.7 analytic. Fixed (weights + runtime + compute buffers) = 2,070.8 MiB. INT formats add one exponent byte per (layer, head, d_v row): 0.4% of INT16 state at d_k=128, 0.2% at d_k=256.

| Model · ctx | FP32 N (MiB/sess) | BF16 N | INT16 N | INT8 N | INT16/BF16 | **INT8/BF16** | 9.17× SVB N (÷BF16) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B · 2K | 222 (45.98) | 276 (36.98) | 276 | 314 | 1.000 | **1.138** | 341 (1.236) |
| Qwen3.5-2B · 4K | 146 | 167 | 167 | 180 | 1.000 | 1.078 | 189 (1.132) |
| Qwen3.5-2B · 8K | 86 | 93 | 93 | 97 | 1.000 | 1.043 | 100 (1.075) |
| Qwen3.5-2B · 16K | 47 | 49 | 49 | 50 | 1.000 | 1.020 | 51 (1.041) |
| **GDN-pure 1.3B · 2K** | 207 (51.57) | 388 (27.57) | 387 | **685** (15.62) | 0.997 | **1.765** | 1,215 (3.131) |

GDN-pure has no llama.cpp loader, so its fixed cost = Qwen's measured runtime overhead − Qwen Q8_0 weights + 1.466 B params × 8.5 bits (Q8_0-equivalent); its per-session state is 24 × 8 × 256² × 4 B = 48 MiB FP32, constant in context, no KV.

**`G_CAP` = PASS by the letter of the pre-registered gate** (INT8 ≥ 1.5× BF16 on ≥1 primary) — but only via plain **INT8** on the **pure-GDN** checkpoint at 2K. INT16, the representation M12 actually built, is **1.00×** vs BF16 on both models. On the commercial hybrid, KV dominates and no state format reaches 1.15×, vanishing with context. The published shared-value-basis method already bounds at 3.13× on the pure model, so INT8 is neither the strongest nor a novel representation.

## 4. Step 3 — Zero-training `L1` short-conv tap anatomy and projection (`G_L1_ANAT`)

### 4.1 Tap anatomy (all accessible checkpoints, all recurrent layers)

Conv kernel size **4** in every model. Lag indexing was verified by an impulse through each model's own conv code path (transformers `causal_conv1d_fn` for Qwen; the fla `ShortConvolution` module as patched — an `nn.Conv1d` subclass with `padding = W−1`): weight index `j` acts on lag `3 − j` (index 3 = current token) in all three. Qwen fuses Q|K|V into one 6,144-channel conv (split 2,048/2,048/2,048 as in the HF forward); fla models have separate `q/k/v_conv1d`. Energy = normalized Σw² per lag; all per-layer energies, L1 masses, mean lags, per-channel dominant-lag histograms and head-norm stats are in `taps.json`.

| Model | recurrent layers | dominant lag hist **Q** [0,1,2,3] | **K** | **V** | layers K=V+1 (gate, ≥70%) | mean-lag K−V ≥ 0.5 | channels with dom K = dom V + 1 | layers dom K = dom Q + 1 (non-gate) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 18 | [18, 0, 0, 0] | [1, 17, 0, 0] | [7, 11, 0, 0] | **33.3%** (6/18) | 0.0% | 13.9% | **94.4%** (17/18) |
| GDN-pure 1.3B | 24 | [22, 2, 0, 0] | [0, 24, 0, 0] | [0, 24, 0, 0] | **0.0%** | 0.0% | 17.7% | **91.7%** (22/24) |
| DeltaNet 1.3B | 24 | [20, 4, 0, 0] | [2, 19, 3, 0] | [4, 20, 0, 0] | **20.8%** (5/24) | 12.5% | 25.4% | **70.8%** (17/24) |

Mean per-lag energy (Q / K / V, lag 0 → lag 1) is in `gates.json → L1_anatomy.*.observation_non_gate`. Representative layers: GDN-pure layer 11 Q 0.88/0.10/0.01/0.01, K 0.25/0.70/0.04/0.01, V 0.12/0.85/0.02/0.01; Qwen layer 13 Q 0.94/0.04, K 0.12/0.86, V 0.09/0.89.

**Reading.** The pretrained models do learn a lag-1 component in K, but they learn it in **V too**: the dominant structure is *the query reads the current token while the key and the value are both written from the previous token*. The relative K-vs-V lag that M12's `L1` arm encodes (K lag 1, Q and V lag 0) appears only in Qwen's late layers (16–22: V back at lag 0) and DeltaNet layers 4–6, 16, 19. That is a reportable observation, but it is not the pre-registered criterion.

**Head RMSNorm / readout.** Present in all three (`Qwen3_5RMSNormGated`, fla `FusedRMSNormGated` with swish gate, fla `RMSNorm` for DeltaNet). Per-layer weight-mean ranges: Qwen 0.79–1.06; DeltaNet 0.19–2.23; GDN-pure **−0.020–0.014** (near-zero mean, signed weights). RMS of the recurrent readout entering the head norm, per layer, on the orig arm: `ablate.json → <model>.readout_rms_into_head_norm`.

### 4.2 Forward-only K-conv projection ablation (zero training)

Data: `Salesforce/wikitext` `wikitext-2-raw-v1` test, joined with `\n\n` (text SHA-256 `696cca6b…fae83`), first 32 × 2,048 tokens per model's own tokenizer, no BOS, 32 non-overlapping windows, each scored on positions 1..2047 = **65,504 predictions**; FP32. CIs: paired-window bootstrap (10k) of Δ NLL, mapped to relative PPL. Single-tap arms keep either the raw tap (`_raw`) or a single tap carrying the channel's DC gain Σ taps (`_dc`).

| Arm | DeltaNet 1.3B | Qwen3.5-2B | GDN-pure 1.3B |
|---|---|---|---|
| (a) original | **10.2345** | **10.1322** | **10.3668** |
| (b) K → lag-1 tap only, raw | 8,477.24 (+82,730.1% [+73,824.4%, +92,861.8%]) | 22.80 (+125.1% [+118.9%, +131.5%]) | 17.48 (+68.6% [+61.5%, +76.6%]) |
| (b′) K → lag-1 tap only, DC-gain | 36,860.64 (+360,061.0% [+296,824.6%, +440,569.5%]) | 16.08 (+58.7% [+55.3%, +62.3%]) | 18.51 (+78.5% [+69.1%, +89.7%]) |
| (c) control: K → lag-0 tap only, raw | 129.58 (+1,166.1% [+1,066.4%, +1,289.5%]) | 29.61 (+192.2% [+182.3%, +202.7%]) | 91.01 (+777.9% [+697.4%, +872.5%]) |
| (c′) control: K → lag-0 only, DC-gain | 431.65 (+4,117.6% [+3,706.6%, +4,618.5%]) | 28.57 (+182.0% [+170.8%, +196.1%]) | 526.04 (+4,974.3% [+4,681.2%, +5,305.6%]) |
| (d) L1 projection (K lag 1; Q, V lag 0), raw | 5,142.51 (+50,146.9% [+44,401.2%, +56,600.0%]) | 2,229.66 (+21,905.7% [+19,252.1%, +25,228.2%]) | 424.52 (+3,995.0% [+3,795.3%, +4,190.2%]) |
| (d′) L1 projection, DC-gain | 1,671,156.09 (+16,328,570.5% [+12,321,925.2%, +22,049,841.0%]) | 7,075.37 (+69,730.5% [+61,635.5%, +79,865.9%]) | 207.62 (+1,902.7% [+1,765.1%, +2,051.1%]) |

Cells: PPL (relative to original [paired-window 95% bootstrap CI]). 65,504 scored tokens per cell. Token streams: DeltaNet and GDN-pure tokenize identically (same 32,000-entry vocabulary; verified by identical token SHA-256 `7d69fc9af6cdc372…`); Qwen `cb7213afe339ad76…`.

**Machinery check** (`ablate_machinery_check.json`): on DeltaNet window 0, `orig → K1_raw → orig` reproduces the recorded per-window NLLs to ≤7.2e-7 (batch-1 vs batch-4 GEMM rounding), restored conv weights are bit-exact, and the K1_raw arm leaves exactly one non-zero K tap (weight index 2 = lag 1) with Q and V untouched.

**Gate evaluation** (best K-lag-1 arm, matched-normalization K-lag-0 control):

| Model | layers K=V+1 | best K1 arm | K1 rel PPL | matched K0 rel PPL | ≤ +3%? | K0 materially worse? | pass |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 33.3% | K1_dc | +58.7% | +182.0% | no | yes | **no** |
| GDN-pure 1.3B | 0.0% | K1_raw | +68.6% | +777.9% | no | yes | **no** |
| DeltaNet 1.3B | 20.8% | K1_raw | +82,730% | +1,166% | no | **no (inverted)** | **no** |

**Reading.** Both halves of `G_L1_ANAT` fail on every checkpoint. Zero-training single-tap projections are far outside +3%: the smallest K-lag-1 damage is +58.7% (Qwen, DC-gain) and the zero-parameter L1 projection (d/d′) costs +1,903% to +16,328,570%. There is one directional signal. On the two Gated-DeltaNet models, keeping only K's lag-1 tap hurts far less than keeping only its lag-0 tap (GDN-pure +68.6% vs +778%; Qwen +58.7% vs +182%). That matches the anatomy: K's lag-1 tap carries most of K's information. On the plain-DeltaNet checkpoint the ordering inverts and every single-tap arm is catastrophic. The DC-gain variants show the taps are not interchangeable gains. Collapsing to one tap destroys the multi-tap filter the downstream weights were trained against, and no forward-only projection can test "L1 at scale". That needs training (Fable's T2-B, GPU).

**Readout magnitudes** (RMS of the recurrent readout entering the head norm, orig arm, min–max over layers): DeltaNet 0.0964–0.2388; Qwen3.5-2B 0.0007–0.0123; GDN-pure 0.0004–0.0029. The Gated-DeltaNet readouts are 1–3 orders of magnitude below unit scale and rely on the head RMSNorm to restore scale. That is consistent with M12's finding that head-norm presence is a first-order design variable, but it says nothing causal about removing it.

## 5. Recommendation

1. **`T2-B`/`T2-C` speed route: close.** Measured on a production runtime (llama.cpp, FMA-on, parity-verified), the Qwen3.5-2B recurrence is 1.4% (4T) to 3.6% (1T) of batch-1 decode. Deleting it entirely gives 1.015–1.037×. Under deliberately optimistic assumptions the pure-GDN model reaches only 4.1% → 1.043×. Reaching 1.30× would need `f > 23.1%`, which is 5–16× more than measured. No AVX-512 kernel can change this. The bottleneck is weight-streaming GEMVs (66%) and the 248k-vocab LM head (23%), not the state. In addition, the measured real-shape INT16 kernel is *slower* than FP32 on this 32 MiB-L3 host (0.74×/0.82×). M12's 1.893× was a cache-cliff effect of that host and working-set size.
2. **Capacity route: passes the letter of the gate, but does not justify implementation work.** Only plain INT8 on the pure-GDN checkpoint clears 1.5× vs BF16 (1.77× upper bound at 2K). INT16 gives 1.00×. On the commercial hybrid the best case is 1.14×, falling to 1.02× at 16K because KV dominates. Astra's own scoring caps a 2–4× byte reduction at ≤7.5, and the published shared-value-basis method already bounds at 3.13× on the same budget. Per the pre-registration this branch is not killed. My recommendation is not to fund it beyond, at most, T2-B step 1 as a ≤4 h CPU smoke test: frozen real-layer INT8 state, 32 docs, ≤0.5% PPL. Anything more would have to beat a CPU port of arXiv:2612.02307 under the same quality constraint, and nothing measured here suggests it can.
3. **`L1` architecture route: anatomy KILL at pretrained scale.** No checkpoint shows a K-vs-V lag-1 offset in ≥70% of layers (33% / 0% / 21%). Zero-training projections cost ≥+58.7%. The pretrained models do learn a robust **Q-at-lag-0 vs K-at-lag-1** offset (94% / 92% / 71% of layers), but V shifts with K. M12's specific `L1` wiring (K delayed, V not) is therefore not what 1.3–2B models converge to. Per Fable's pivot trigger, freeze Track 2 at ~6–7. `L1` becomes a Track 1 wiring appendix. Any GPU follow-up should test "Q lag 0, K and V lag 1" as the pretrained-consistent variant alongside `L1`, not `L1` alone.
4. **Net:** stop allocating CPU VMs to a Track 2 9.5 claim and release this slot to Track 1 (Astra's schedule, row 1 "If T2-A dies"). The two systems branches fail decisively (speed) or survive only on a non-novel, ≤7.5-scored technicality (capacity).

## 6. Caveats

- **One host.** Zen 5, 32 MiB L3, KVM guest. The microbench regime boundaries and the INT16 slowdown at real shapes are cache-size dependent; on a host with a much smaller L3 the 18 MiB / 48 MiB states would be "cold" and INT16 would approach the 1.9–2.2× column. The whole-model bound would still be ≤1.03–1.05× because `f` is tiny; `S_inf` caps the gain regardless of `s`.
- **Skip-op timing ablation** removes the op's compute *and* its cache footprint; it measures "delete the recurrence", the quantity `S_inf` is defined by. Stale outputs could in principle change downstream timing (e.g., denormals); the noise floor (~±1–2 pp) bounds that effect, and the `noskip` control matches production to 0.6% at 4T.
- **Pure GDN speed is a composed bound,** not a native runtime (no llama.cpp loader). It is deliberately optimistic: it uses the cold-cache state time, drops attention, and keeps Qwen's per-byte GEMV efficiency. The PyTorch run is non-production.
- **Capacity** is an analytic upper bound anchored on measured RSS slopes for Qwen; pure GDN's fixed cost is derived. Real INT8 serving still needs the T2-B quality gate (≤0.5% PPL), no fallback and ≤5% p95 latency regression — none of which is shown here.
- **Anatomy gate definition.** Primary = dominant-tap (argmax over the 4 lags of channel-summed energy); secondary = energy-weighted mean lag K − V ≥ 0.5. Both give ≤33%. A per-channel criterion gives 14–25%. No reasonable variant reaches 70%.
- **fla on CPU** uses fla's own reference ops, not its Triton kernels. Chunked prefill vs recurrent decode agree to ~1e-6, but there is no GPU reference here to compare absolute PPL against.
- **Not done:** `perf`-counter attribution (skip ablations replace it); FineWeb sample for parity (WikiText-2 only); BF16-KV variants (llama.cpp default F16 KV is already 2 bytes).

## 7. Reproduce (on the VM)

```
bash scripts/setup.sh                                   # venv, llama.cpp @0a069810, checkpoint downloads at pinned SHAs
bash scripts/stage_llama.sh                             # skip build, GGUF F32/BF16/Q8_0/Q4_K_M
bash scripts/run_microbench.sh                          # 2 shapes x 4 sizes x FMA on/off, 12 paired rounds
python tools/bench_t2a_pretrained_screen.py selftest|inventory|microbench|parity|speed|rss|torch-decode|taps|ablate|gates --work ~/t2a --out out
python tools/bench_t2a_pretrained_screen.py manifest --root . && python tools/bench_t2a_pretrained_screen.py --verify-manifest --root .
```

The tool that ran on the VM had SHA-256 prefix `0e2ea099e66fe9df` (byte-identical to the local copy at pull time). The only later edit is the argparse line that makes `cmd` optional, so a bare `--verify-manifest` works. No measurement code changed.
