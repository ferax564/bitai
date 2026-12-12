# Escha-W2 native MLX port

## Objective

Run `EschaLabs/Qwen3.6-35B-A3B-Escha-W2` directly from its packed 2/3-bit
safetensors on Apple Silicon. Do not expand routed experts to MLX q4 or dense
weights in the serving path.

The first target is correct single-stream generation on the M3 Pro 18 GB at a
2K–8K context. Exact greedy parity, full-checkpoint residency, and
token-batched prefill are now implemented.

## Licensing and publication boundary

BitAi's original code is licensed under Apache-2.0. The repository includes
the complete license in `LICENSE`, the required attribution and modification
statement in `NOTICE`, and a dependency inventory in
`THIRD_PARTY_LICENSES.md`.

The Escha model and runtime and the underlying Qwen model are Apache-2.0.
MLX and MLX-LM are MIT. BitAi does not redistribute model weights, runtime
binaries, or extracted PTX. Users download those components from their
upstream publishers. The implementation is an independent Apple-Silicon
runtime and is not affiliated with or endorsed by Escha Labs.

## Confirmed public format

Each routed projection has:

```text
escha_code    int16 [experts, in/16, out/16, 16*K]
escha_config  int32 [9]
escha_rin     float16 [experts, in]
escha_rout    float16 [experts, out]
escha_s_in    float32 [experts, in]
escha_s_out   float32 [experts, out]
```

`gate_up_proj` uses `K=2`; `down_proj` uses `K=3`. The code geometry consumes
exactly K bits per weight. Exported `escha_s_in` and `escha_s_out` are ones;
their trained recovery values have already been folded into `rin` and `rout`.

The reference projection is:

```text
xh = T128(x * rin)
z  = xh @ decode(code)
y  = T128(z) * rout
```

`T128` is a normalized Sylvester-Hadamard transform applied independently to
each 128-wide block. Qwen uses a contiguous gate/up split followed by
`silu(gate) * up`.

Selected top-8 router probabilities are divided by their selected sum
(`norm_topk_prob=true`). The shipped Escha 1.0.2 SGLang adapter injects this
field because native Qwen3.5/3.6 renormalizes top-k unconditionally.

## Implemented foundation

- `tools/escha_mlx_format.py`
  - validates every packed projection and companion tensor from safetensor
    headers;
  - accounts for resident and per-token routed bytes;
  - rejects incompatible routing semantics;
  - can HTTP-range-read only one expert's code and transform scales.
- `tools/escha_mlx_reference.py`
  - scalar block-Hadamard oracle;
  - MLX block-Hadamard implementation;
  - instruction-exact K2/K3 cbA trellis decoder and CUDA lane map;
  - dense decoded-weight projection used only for small parity fixtures;
  - contiguous SwiGLU and renormalized top-k routing.
- `tools/escha_mlx_kernels.py`
  - correctness-first packed block decode and direct block matvec;
  - full packed projection without dense reconstruction;
  - one-launch fused T128 with pre-`rin` or post-`rout` scaling;
  - batched selected-expert gate/up, SwiGLU, and down;
  - device-indexed resident expert banks and router-weighted reduction;
  - expert-sorted, output-major prefill scheduling for weight-row reuse.
- `tools/escha_mlx_runtime.py`
  - token-batched MLX-LM `SwitchGLU` replacement;
  - optional GPU global-id-to-resident-slot lookup;
  - forces the enclosing sparse block to `norm_topk_prob=true`.
- `tools/escha_mlx_int8.py`
  - token-batched, output-major symmetric-int8 matvec;
  - direct int8 embedding gather;
  - linear/embedding modules and checkpoint-path installer.
- `tools/escha_mlx_generate.py`
  - chunked prompt evaluation with a persistent KV cache;
  - projects only the final prompt position through the 248K-token LM head;
  - optional right-padding to fixed compile buckets with hybrid-cache repair;
  - reports compile warmup, steady prefill, decode, parity, and memory.
- `tools/escha_mlx_prefill_benchmark.py`
  - repeatable fresh-cache prefill benchmark at exact prompt lengths.
- `tools/escha_mlx_cold_profile.py`
  - separates int8 custom kernels, packed experts, layer-by-layer first use,
    and the remaining full-graph cold path.
- `tools/escha_mlx_loader_plan.py`
  - header-only coverage for packed, int8, plain, MTP, and folded-recovery
    families;
  - validates all int8 pairs and predicts serving residency before download.
- `tools/escha_mlx_expert_probe.py`
  - range-reads and executes one real expert in native Escha layout.
- `tools/escha_mlx_topk_probe.py`
  - range-reads eight real experts;
  - compares individual, contiguous-batched, and device-indexed execution.
- `tools/test_escha_mlx.py`
  - synthetic format, transform, decode, projection, batching, indexed-bank,
    and routing tests.

Inspect the public headers and range-probe one expert without downloading the
checkpoint:

```bash
.venv/bin/python tools/escha_mlx_format.py \
  --model EschaLabs/Qwen3.6-35B-A3B-Escha-W2 \
  --probe-layer 0 --probe-expert 0 --json
```

Run the Metal parity suite:

```bash
.venv/bin/python -m unittest tools/test_escha_mlx.py
```

Probe one real expert or a real eight-expert bank without downloading the
checkpoint:

```bash
.venv/bin/python tools/escha_mlx_expert_probe.py \
  --layer 0 --expert 0 --warmup 5 --iterations 21

.venv/bin/python tools/escha_mlx_topk_probe.py \
  --layer 0 --experts 0,1,2,3,4,5,6,7 \
  --warmup 4 --iterations 15

.venv/bin/python tools/escha_mlx_loader_plan.py \
  --memory-gib 18

.venv/bin/python tools/escha_mlx_prefill_benchmark.py \
  --local-dir /path/to/Qwen3.6-35B-A3B-Escha-W2 \
  --lengths 5,32,128 --iterations 3

.venv/bin/python tools/escha_mlx_cold_profile.py \
  --local-dir /path/to/Qwen3.6-35B-A3B-Escha-W2 \
  --prewarm all --layerwise --measured-runs 3

.venv/bin/python tools/escha_mlx_generate.py \
  --local-dir /path/to/Qwen3.6-35B-A3B-Escha-W2 \
  --generate 64 --prefill-warmups 2

# Optional for a resident service with a bounded prompt-shape set.
.venv/bin/python tools/escha_mlx_generate.py \
  --local-dir /path/to/Qwen3.6-35B-A3B-Escha-W2 \
  --prefill-buckets 8,16,32,64,128 --prefill-warmups 2
```

## Recovered decode contract

The public Python reference delegates only one operation to the compiled CUDA
extension:

```text
escham_reconstruct(code, in_features, out_features, K, cbA, mul1)
```

The Apache runtime wheel contains sm_120 PTX. Extracting it established:

- the checkpoint's `escha_config` is
  `[16, K, 2, 1, E, in_f, out_f, in_p, out_p]`;
- codebook ID 1 selects `cbA`;
- cbA is a trellis decoder, not a scalar `2^K`-entry codebook;
- every reconstructed fp16 value consumes a sliding 16-bit state;
- the exact integer multiply/mask/xor/fp16-add decode;
- the circular K2/K3 state extraction and 16x16 CUDA lane permutation.

`tools/escha_mlx_reference.py` now contains a scalar decoder for one complete
16x16 K2 or K3 block and Metal implements the same instructions directly.
This removes the NVIDIA machine as an inference prerequisite. A row-major
K-bit field repack is deliberately rejected: it changes overlapping trellis
states and therefore changes the model.

## Measured Apple-Silicon gates

Measured on the 11-core CPU / 14-core GPU M3 Pro MacBook Pro with 18 GB
unified memory, macOS 26.5.1, MLX 0.32.0, on 2026-07-30.

| Gate | Result |
|---|---:|
| CPU + Metal unit suite | 29 tests pass |
| Real L0/E0 gate/up cosine vs independent q4 | 0.9656 |
| Real L0/E0 down cosine vs independent q4 | 0.9933 |
| Eight independent corrected experts | 2.805 ms median |
| One device-indexed corrected top-8 bank | 1.108 ms median |
| Indexed top-8 speedup | 2.53x |
| Individual vs batched max abs error | 0 |
| Permuted device-slot max abs error | 0 |
| Router-weighted reduction max abs error | 3.90e-8 |
| Full checkpoint load | 31.29 s |
| Resident Metal model bytes | 11.164 GiB |
| Peak Metal bytes during 64-token generation | 11.269 GiB |
| Peak Metal bytes during 128-token prefill | 11.754 GiB |
| Greedy q4 token-prefix parity | 8/8 exact |
| Sustained decode, final regression run | 20.14 tok/s, 63 samples |
| Best sustained decode observed | 21.86 tok/s, 63 samples |
| Five-token old sequential/cold path | 10.23 s, 0.49 tok/s |
| Five-token batched steady median | 0.1060 s, 47.18 tok/s |
| 32-token batched steady median | 0.6872 s, 46.57 tok/s |
| 128-token batched steady median | 2.5337 s, 50.52 tok/s |

The prefill figures use three measured fresh-cache runs after a disposable
shape warmup. The first five-token Metal shape compilation took 12.42 s, and
the first measured transition sample was still 0.54 s before the next two
settled at about 0.105 s. Therefore 47–51 tok/s is the repeatable warm
throughput, not first-process request latency. Compared with the original
0.49 tok/s path, the steady five-token gate improved by about 96x.

A separate normal-generator check with two disposable startup passes reached
0.1069 s / 46.77 tok/s for the same five-token prompt, retained 8/8 q4 token
parity, and decoded at 20.33 tok/s. This confirms that the benchmark's steady
rate is reachable by the serving path; it does not remove the startup wait.

## Runtime boundary now implemented

The routed path can remain entirely device-side after top-k:

```text
router logits
  -> softmax over all 256 experts
  -> top-8 ids + selected-probability renormalization
  -> GPU id-to-slot map
  -> gather only selected rin/rout rows
  -> fused T128 + batched packed K2 gate/up
  -> contiguous SwiGLU
  -> fused T128 + batched packed K3 down
  -> fused T128/rout
  -> router-score weighted sum
```

Packed code is addressed in place through GPU expert slot IDs; it is not
gathered or reconstructed.

For the parity prompt `The capital of France is`, Escha MLX and the known-good
Unsloth MLX q4 checkpoint both greedily produce:

```text
token ids: [11751, 11, 264, 3177, 34756, 364, 1141, 25438]
text: " Paris, a city renowned for its iconic"
```

## Full-checkpoint loader inventory

The public index has 1,362 tensors in three safetensor shards and 11.452 GiB of
payload. Header-only validation found:

| Family | Count / bytes |
|---|---:|
| Routed `escha_code` | 80 tensors, 8.750 GiB |
| Routed `rin` + `rout` needed at runtime | 80 + 80 tensors, 110 MiB |
| Folded `s_in` + `s_out` removable after validation | 80 + 80 tensors, 220 MiB |
| `escha_config` removable after validation | 80 tensors, 2,880 bytes |
| Non-expert `weight_int8` + per-row `weight_scale` | 252 pairs |
| Plain fp16 tensors | 318 `weight` tensors plus GDN state tensors |
| MTP removable for target-only generation | 17 tensors, 75.0 MiB |

Dropping MTP, folded float32 recovery scales, and projection configs leaves an
estimated 11.164 GiB serving payload before allocator/cache/KV overhead. This
is plausible on 18 GB unified memory, but the loader must avoid simultaneous
NumPy, dequantized-fp16, and MLX copies.

The header-only loader gate passes all three current conditions: Escha
geometry, 252/252 complete int8 pairs, and at least 4 GiB predicted headroom.

## Prefill implementation and rejected optimization paths

The first prefill pass removes four avoidable bottlenecks:

1. The transformer now receives prompt chunks instead of one token at a time.
2. Int8 non-expert projections operate on the whole token batch.
3. Routed token/expert pairs are sorted by expert for sufficiently large
   batches and scheduled output-major, increasing packed-weight cache reuse.
4. Only the final prompt position is sent through the large vocabulary head.

At 32 prompt tokens, the real layer-0 top-8 expert microbenchmark fell from
10.77 ms to 8.15 ms, a 24% improvement. Small prompts retain the decode
schedule because sorting 40 or fewer token/expert pairs costs more than it
saves.

Fixed right-padding buckets are implemented as an opt-in serving feature.
Full-attention KV entries for padding are trimmed, Gated Delta padding is
masked before its recurrent state update, and logits are selected at the last
real token. The padded five-token parity check remained 8/8 exact. Buckets are
not the CLI default because an eight-token cold bucket measured 13.99 s versus
11.72 s for the exact five-token control: fixed shapes amortize compilation in
a resident service but do not make process startup cheaper.

Several apparently promising paths were measured and rejected rather than
left in the runtime:

| Experiment | Result |
|---|---:|
| 32-lane SIMD broadcast tile, 128-token expert probe | 1,412 tok/s |
| Feature-major `float4` four-token tile | 2,994 tok/s |
| Existing sorted output-major kernel | 3,134 tok/s |
| Prompt-length-independent template indexing | ~39 tok/s full prefill |
| Existing specialized indexing | ~47–51 tok/s full prefill |
| Expand 2.26 GiB non-expert int8 to fp16 | stopped after >3 min |
| Compile expert kernels concurrently with loading | 11.84 s cold |
| No-overlap control | 11.72 s cold |

The tile loses because the 128-token router produces only about four selected
rows per expert on average (128 tokens x top-8 / 256 experts). SIMD broadcast
masks most lanes, while scalar/vector tiles serialize work. A useful matrix
kernel needs enough tokens per expert to populate Metal matrix fragments and
should target longer prompts, not the short-prompt gate.

MLX documents that each custom Metal library may be JIT compiled and
recommends constructing it once and reusing it. The runtime already follows
that rule within a process, while MLX 0.32 exposes no precompiled-Metal
counterpart to its precompiled CUDA kernel API. See the
[MLX custom Metal kernel documentation](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html).

### Cold-start attribution

The original working assumption that the complete 10–12 second cliff was
custom-Metal compilation is now rejected. A requested Grok CLI review
recommended splitting source compilation, pipeline creation, graph
specialization, and GPU execution before building a C++/metallib extension.
The new cold profiler did that split on the full checkpoint:

| Fresh-process experiment | Custom warmup | Following first prefill |
|---|---:|---:|
| Int8 geometries only | 2.27 s | 11.45 s |
| Packed expert path only | 0.16 s | 13.33 s |
| Both custom families | 1.97 s | 11.34 s |
| Layer-by-layer after both | 11.05 s total | 1.03 s transition |

The layer-by-layer 11.05 seconds were distributed across ordinary decoder
layers rather than concentrated in the packed K2/K3 kernels. A macOS process
sample during cold prefill found the main thread predominantly blocked in
`IOSurfaceSharedEvent` waiting for submitted GPU work. Source-library and
pipeline-creation frames appeared only as isolated samples, and Metal was
already consulting its filesystem compiler cache. An isolated masked Gated
Delta kernel compiled and ran in 0.105 s.

This changes the engineering decision: a prebuilt metallib remains a valid
packaging path, but it cannot plausibly remove the measured full cliff on this
machine. It would address at most the custom-kernel portion while adding an
MLX C++ ABI pin, per-Python wheels, Metal-toolchain builds, and OS/GPU
compatibility work.

Other cold-start experiments were rejected:

| Experiment | Result |
|---|---:|
| `MLX_DISABLE_COMPILE=1` | small cold change; transition/warm path worse |
| Sparse one-read-per-16-KiB GPU page touch | +16.20 s; caused 11–16 s repeated prefill |
| Batched tensor evaluation during load | no material load-time reduction |
| 256-MiB / 100-op command buffers | +~87 MiB peak; four transition passes |
| `MLX_METAL_FAST_SYNCH=1` | inconclusive cold change; warm path worse |

The page-touch result is especially important on an 18-GB unified-memory
machine: aggressively forcing the whole 11.16-GiB model working set through
the GPU can make residency churn worse. Do not add a blanket prefetch pass.

Fresh-process timings also became invalid while WindowServer and the Codex
renderer were consuming substantial CPU/GPU time. In that state identical
already-compiled shapes varied from 0.15 seconds to tens of seconds. The
clean 47–51 tok/s prefill and 20–22 tok/s decode results above remain the
performance baseline; throttled runs are diagnostic evidence, not a new
throughput claim.

## Next optimization milestone

1. Capture a clean Metal System Trace with other GPU clients quiesced and
   quantify command execution, residency faults, and pipeline creation
   separately. Do not call the whole interval compilation.
2. Use a resident process with explicit warm/readiness gates for deployment,
   while reporting its full time-to-ready separately from request latency.
3. Build a metallib/MLX C++ extension only if a clean trace shows source or
   pipeline creation above 20% of cold wall time.
4. Prototype an 8x8 simdgroup-matrix trellis kernel only for prompt lengths
   where measured routes provide at least eight rows per active expert.
5. Fuse T128/scale and trellis projection boundaries where doing so reduces
   launch and intermediate-buffer traffic.
6. Capture an official CUDA-runtime logit fixture when an NVIDIA host is
   available. The current evidence is instruction parity with shipped PTX,
   random-block CPU/Metal parity, real-expert agreement, and 8/8 greedy parity
   against the independent q4 checkpoint.
7. Re-run the 30 tok/s decode gate after the next winning kernel, before
   adding PLD or prefix reuse.

## Memory rules for the 18 GB Mac

- Memory-map safetensors and avoid NumPy-plus-MLX resident duplicates.
- Never reconstruct a full expert or layer in the serving path.
- Preallocate scratch buffers and evaluate layer-by-layer during initial load.
- Start with one stream and a 2K context; raise to 8K only after measuring peak
  Metal allocation and process RSS.
- Keep MTP disabled until the target model is stable.
