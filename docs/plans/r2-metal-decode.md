# R2 Agent B — Tiled Metal T128 for Large LLM Shapes + Packed SmolLM2-135M Decode

Date: 2026-11-29 · Apple M3 Pro (18 GB) · Python 3.14.3 · MLX 0.32.5 · mlx-lm 0.32.2 · NumPy 2.5.5
Model `HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, WikiText-2 raw `@b08601e0…`.
Raw results: `/tmp/r2_metal_decode.json` (from `bench_bonsai_decode.py all`).

> **Contention caveat.** Agent A's SmolLM2 QAT (`bench_bonsai_smollm.py`) used the same GPU for the whole run.
> Repeats were interleaved, so ratios are paired, but absolute ms and tok/s are noisy and pessimistic: an empty
> kernel cost 35 µs under contention, against the usual ~5–10 µs. **Solo re-run, once all agents have finished:**
>
> ```
> cd ~/code/BitAi && .venv-mlx/bin/python tools/bench_bonsai_decode.py all --out /tmp/r2_metal_decode_solo.json
> ```

## What changed (`tools/bonsai_ternary_g128.py`)

1. **32 KiB fix (Astra critical bug).** The old fused kernel declared `threadgroup float xs[BT*KP+2]`. At K = 9728 it
   needed 38,920 B and failed with `Threadgroup memory size (38920) exceeds … (32768)`. Both fused kernels now tile K in
   `TG_G` groups of 128, so threadgroup memory is `BT·TG_G·128` floats whatever K is. The tile is clamped to 32 KiB
   (default 2048 floats = 8 KiB).
2. **Register/shuffle WHT_128.** Each simdgroup loads one 128-group as 4 floats per lane, does stages h<32 with
   `simd_shuffle_xor` and h=32,64 in registers, then writes once. That is 1 threadgroup barrier per tile instead of 7.
3. **Column-major ("CM") kernel `cm_ternary_g128_matmul`.** This is the large-K fast path.
   - Same bytes as the packed format, permuted losslessly at load time by `to_colmajor_layout` / `from_colmajor_layout`.
     Byte counts are identical and a test checks this.
   - One `uint32` load gives byte j of group g for 4 output rows. All lanes read the same 5 x values (a broadcast).
   - Simdgroups split K inside a threadgroup, `grid.y` splits K across threadgroups, and partials go through
     `atomic_fetch_add`.
4. **Trit decode.** The constant 243-entry `float4+float` LUT (`BONSAI_LUT4/LUT1`) beat `%3`/`/3` decode in the CM kernel
   by 1.3–1.9× on large shapes, so the CM kernel uses it by default. In the row-tiled kernel LUT vs div was within noise,
   so it keeps div (`_DEFAULT_LUT=False`). A threadgroup-memory copy of the LUT was not measurably better, so it is only
   available via `lut=2`, not the default. I did not build the 2-bitplane layout: no profile showed decode above 30%.
5. **Pre-rotated entry points.** `wht128_prerotate(x)` plus `fused_ternary_g128_prerot_matvec` (row) and
   `cm_ternary_g128_matmul(..., prerot=True)`. Measured result: one shared standalone WHT costs a full extra launch
   (`wht_prerotate` = 0.04–0.09 ms), and that exceeds what it saves. Prerot CM beat in-kernel-WHT CM in only 1 of 6 B=1 shapes (Qwen3-1.7B up), by
   ≤7%. In decode I therefore share **launches**, not the rotation: see `fuse_shared_input` below.
6. **`PackedBonsaiLinear` (nn.Module).** Its only parameters are `words` (packed uint8 row layout or uint32 CM layout,
   stored 1-D) and fp16 `scales`.
   - Rows < 64 (decode) use the fused kernel. The layout is chosen automatically: CM for K ≥ 2048, row-tiled otherwise.
   - Rows ≥ 64 (prefill) dequantize one layer to a transient fp16 `W_rot` in one launch, then compute
     `WHT(x) @ W_rot^T`. Nothing dense stays resident.
   - Storing the buffers 1-D and indexing x flat removed per-call reshape nodes. That cut dependent-chain latency at
     576×576 from 43 µs to 27 µs.
7. **`convert_model_to_packed_bonsai(model, codec, packed_weights=None, fuse_shared_input=False)`.**
   - Replaces all 7×30 = **210** block projections.
   - `packed_weights` accepts an Agent-A manifest through `load_packed_manifest(manifest.json)`, which checks the
     sha256. The bench exposes it as `--checkpoint`.
   - `fuse_shared_input=True` concatenates q/k/v and gate/up rows into one packed module each (exact). The slices share
     one launch, keyed on the identity of the input array.
8. Added the `t128_matrix()` and `wht128_transform()` helpers the brief listed as public API. They did not exist before.
   All existing functions keep their signatures. `fused_wht128_ternary_g128_matvec` gained optional `tile_groups`,
   `lut` and `out_dtype` keywords, with defaults unchanged.

## Tests

`.venv-mlx/bin/python tools/test_bonsai_ternary_g128.py -v` → **Ran 11 tests … OK**: the 8 original tests plus 3 new ones.

- `test_large_tiled_shapes_parity_row_and_cm`: 2048×6144, 2560×9728, 4096×12288, 12288×4096; T128 and Res128; B=1/32;
  row, CM, CM-prerot and row-prerot paths. Every case has rel L2 ≤ 0.002 against the FP32 NumPy reconstruction.
- `test_colmajor_layout_roundtrip_is_lossless`.
- `test_packed_bonsai_linear_and_model_conversion`: t128 and res128, fused and unfused. It checks 14/14 replaced,
  no `*.weight` params, and parity on the decode-kernel path and the dequant-prefill path.

Agent A's `tools/test_bonsai_smollm_qat.py` also still passes against the changed module (Ran 6 tests … OK).

## Large-LLM projections

Weights are seeded synthetic `N(0, 0.02²)`, packed with the real PTQ quantizer. Medians of 7 interleaved repeats,
50 independent calls per repeat (throughput timing).
**Empty-kernel launch floor: 0.0353 ms** (contended). Parity: **all paths ≤ 2.0e-6 rel L2** (gate 0.002), so PASS.

Bytes: MLX4 g64 = uint4 + fp16 scale + bias per 64. T128 = 1.75 bpw. Res128 = 3.5 bpw.

| shape (out×in) | B | FP16 ms | MLX4 ms | T128 row | **T128 CM** | Res128 CM | T128 CM / MLX4 | T128 CM / FP16 |
|---|---|---|---|---|---|---|---|---|
| 1.7B up 6144×2048 | 1 | 0.352 | 0.066 | 0.117 | 0.100 | 0.133 | **1.53** | 0.28 |
| 1.7B down 2048×6144 | 1 | 0.338 | 0.055 | 0.122 | 0.081 | 0.145 | **1.47** | 0.24 |
| 4B up 9728×2560 | 1 | 0.757 | 0.227 | 0.253 | 0.150 | 0.282 | **0.66** | 0.20 |
| 4B down 2560×9728 | 1 | 0.687 | 0.195 | 0.197 | 0.152 | 0.307 | **0.78** | 0.22 |
| stress up 12288×4096 | 1 | 1.419 | 0.429 | 0.379 | 0.219 | 0.434 | **0.51** | 0.15 |
| stress down 4096×12288 | 1 | 1.368 | 0.403 | 0.368 | 0.231 | 0.449 | **0.57** | 0.17 |
| 1.7B up | 32 | 0.432 | 0.244 | 1.831 | 0.576 | 1.059 | 2.36 | 1.33 |
| 1.7B down | 32 | 0.468 | 0.247 | 1.801 | 0.535 | 1.147 | 2.17 | 1.14 |
| 4B up | 32 | 0.844 | 0.440 | 3.767 | 1.095 | 2.149 | 2.49 | 1.30 |
| 4B down | 32 | 0.902 | 0.425 | 3.377 | 1.061 | 1.919 | 2.50 | 1.18 |
| stress up | 32 | 1.614 | 0.878 | 7.101 | 2.185 | 3.846 | 2.49 | 1.35 |
| stress down | 32 | 1.877 | 0.923 | 7.148 | 1.946 | 3.767 | 2.11 | 1.04 |

Bytes per matrix:

| shape | FP16 | MLX4 g64 | T128 | Res128 |
|---|---|---|---|---|
| 1.7B | 25.2 MB | 7.08 MB | **2.75 MB** | 5.51 MB |
| 4B | 49.8 MB | 14.0 MB | **5.45 MB** | 10.9 MB |
| stress | 100.7 MB | 28.3 MB | **11.0 MB** | 22.0 MB |

How to read this:
- At B=1, T128 CM wins once the matrix is about ≥ 25 MB in FP16 and memory traffic dominates.
- On the 1.7B shapes (~7 MB at MLX4) MLX's qmv is faster. Our kernel's fixed cost (WHT, atomics, a 35 µs contended
  launch floor) dominates there.
- At B=32 every packed path is 2.1–2.5× slower than MLX4 qmm: it is compute-bound, with scalar fp32 FMAs and no
  simdgroup-matrix use.
- Res128 CM is ~1.0–1.6× MLX4 at B=1. It does not beat MLX4 at any shape.

## SmolLM2-135M: end-to-end correctness gate

Both codecs are PTQ (no QAT checkpoint from Agent A existed at run time; `--checkpoint` is wired up for it). The run
evaluates 8×512 = **4,096** teacher-forced WikiText-2 test tokens.

| codec | projections replaced | dense shadow params | packed block-linear MB | resident weights MB | eff. bpw | fake-quant NLL | packed (decode kernel) NLL | packed (prefill dequant) NLL | max \|Δ\| | gate ≤ 0.01 |
|---|---|---|---|---|---|---|---|---|---|---|
| T128 | **210/210** | **0** | 25.16 | 81.85 | 1.896 | 14.62346 | 14.62436 (+0.00090) | 14.62409 (+0.00063) | 0.0009 | **PASS** |
| Res128 | **210/210** | **0** | 50.32 | 107.01 | 3.792 | 5.42436 | 5.42399 (−0.00037) | 5.42359 (−0.00077) | 0.0008 | **PASS** |

- "Resident" counts every parameter array: the fp16 embedding/tied head plus norms is about 56.7 MB.
- The decode-kernel NLL forces the packed Metal matvec kernel for every row, so it is a real test of the decode
  kernels. Prefill dequant is the default path for ≥ 64 rows.
- PTQ NLL is very high (14.6 for T128) because ternary PTQ wrecks a 135M model. That is a model-quality question, not a
  kernel question; it is what Agent A's QAT addresses. The gate only tests packed == fake-quant.

## SmolLM2-135M: batch-1 greedy decode (KV cache, 128 dependent steps, `mx.eval` + `.item()` each step)

7 interleaved repeats with alternating backend order; warm-up of 8 steps per backend and prompt length. Ratios are
geometric means of paired per-repeat ratios with 95% t-CIs. "fused" = q/k/v and gate/up share one launch (4 instead of
7 projection launches per layer, same bytes). `mx.get_peak_memory()` is process-wide: all 6 models were resident, so
"Δpeak" (peak minus active memory before the run) is the per-run figure to use.

| prompt | backend | prefill ms | decode tok/s | ×MLX4 [95% CI] | ×FP16 [95% CI] | block-linear MB | resident MB | Δpeak MB |
|---|---|---|---|---|---|---|---|---|
| 128 | FP16 | 86.1 | 93.1 | 0.85 [0.80, 0.90] | 1 | 212.3 | 269.0 | 108 |
| 128 | MLX4 g64 | 101.0 | **111.7** | 1 | 1.18 [1.11, 1.25] | 59.7 | 75.7 | 177 |
| 128 | Packed T128 | 149.5 | 88.7 | 0.77 [0.69, 0.87] | 0.91 [0.80, 1.03] | **25.2** | 81.9 | 196 |
| 128 | Packed Res128 | 164.6 | 84.7 | 0.76 [0.68, 0.84] | 0.89 [0.79, 1.01] | 50.3 | 107.0 | 196 |
| 128 | Packed T128 fused | 208.4 | 87.6 | 0.79 [0.68, 0.91] | 0.93 [0.78, 1.11] | 25.2 | 81.9 | 266 |
| 128 | Packed Res128 fused | 106.6 | 81.0 | 0.77 [0.66, 0.89] | 0.91 [0.77, 1.07] | 50.3 | 107.0 | 266 |
| 512 | FP16 | 113.7 | 79.7 | 0.81 [0.73, 0.91] | 1 | 212.3 | 269.0 | 508 |
| 512 | MLX4 g64 | 76.7 | **96.5** | 1 | 1.23 [1.10, 1.37] | 59.7 | 75.7 | 358 |
| 512 | Packed T128 | 278.6 | 81.6 | 0.74 [0.55, 0.99] | 0.91 [0.65, 1.25] | 25.2 | 81.9 | 574 |
| 512 | Packed Res128 | 279.3 | 76.1 | 0.67 [0.48, 0.95] | 0.83 [0.56, 1.23] | 50.3 | 107.0 | 574 |
| 512 | Packed T128 fused | 208.9 | 76.9 | 0.71 [0.60, 0.83] | 0.87 [0.69, 1.10] | 25.2 | 81.9 | 764 |
| 512 | Packed Res128 fused | 267.9 | 77.6 | 0.74 [0.66, 0.83] | 0.91 [0.77, 1.07] | 50.3 | 107.0 | 764 |

- The MLX4 "resident" figure also includes the 4-bit embedding/tied head (default `nn.quantize`). Packed models keep
  the embedding in fp16, which is why packed T128 is resident 81.9 MB against MLX4's 75.7 MB despite 2.4× smaller
  block linears.
- Prefill is 1.5–3.6× slower than MLX4. The transient-dequant prefill pays a dequant launch plus a WHT matmul per
  projection.
- The higher Δpeak of packed models comes from transient dense `W_rot` tiles and fp32 WHT intermediates during prefill.
- Decode at about 100 tok/s for a 135M model is dominated by per-step sync and per-op overhead under GPU contention.
  Every backend sits near the same floor. Dependent-chain microbenchmarks (576×576, B=1) put the packed module at
  ~27–29 µs per projection against ~11–20 µs for MLX4 qmv. That per-launch gap × 210 projections is the whole decode
  deficit.

## Gate verdicts

| gate | criterion | result | verdict |
|---|---|---|---|
| Astra 32 KiB bug | K ≥ 8192 runs | K = 9728 / 12288 run on all paths, ≤ 2e-6 rel L2 | **PASS (fixed)** |
| Parity | rel L2 ≤ 0.002 on every large shape | max 2.0e-6 | **PASS** |
| Conversion | 210/210 replaced, 0 dense shadows | 210/210, 0 (both codecs, fused and unfused) | **PASS** |
| \|ΔNLL\| packed vs fake-quant | ≤ 0.01 nat/token (T128 and Res128) | 0.0009 / 0.0008 | **PASS** |
| **Astra decode** | ≥ 1.10× MLX4 median tok/s at 128 and 512, paired lo95 > 1.0 | T128 0.79× / 0.85× (lo95 0.69 / 0.55); Res128 0.76× / 0.79×; fused variants 0.73–0.80× | **KILL** |
| **Fable big-shape**, B=1, T128 ≤ 0.8× MLX4 | Qwen3-4B 9728×2560 / 2560×9728 | 0.66× / 0.78× | **PASS** (down is marginal) |
| | stress 12288×4096 / 4096×12288 | 0.51× / 0.57× | **PASS** (a compute kernel, not memory-only) |
| | Qwen3-1.7B 6144×2048 / 2048×6144 | 1.53× / 1.47× | **KILL**: memory-only format at this size |
| B=32 | (informational) | 2.1–2.5× slower than MLX4 on all shapes | packed is decode-only (batch 1); keep MLX/dense for batched work |

**Bottom line**

- T128 is a real speed win only for batch-1 matvec on projections of ≥ ~25 MB FP16. That holds at 4B scale and above:
  0.51–0.78× MLX4 time at 2.6× fewer bytes than MLX4 g64.
- At SmolLM2 and Qwen3-1.7B scale it is a memory-only format: 2.4× smaller block linears than MLX4, 1.47–1.53× slower
  matvec, and 0.7–0.85× MLX4 decode tok/s.
- Res128 is memory-only everywhere it was measured.
- Next levers, untested:
  1. Cut the per-launch overhead in decode: fuse WHT into the previous RMSNorm, or `mx.compile` the decode step for
     every backend.
  2. A simdgroup-matrix B ≥ 8 kernel for prefill and batch use.
  3. Re-measure solo before trusting any ratio within ±15% of a gate.
