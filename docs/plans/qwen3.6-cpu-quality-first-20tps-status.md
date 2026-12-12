# Qwen3.6-35B-A3B quality-first CPU status

Date: 2026-07-18

## Decision

The 20 token/s sustained CPU target is **not met on the 18 GB M3 Pro**. The
accepted implementation retains the source affine Q4/Q8 weights, every routed
top-8 expert, FP32 activations, and each output row's accumulation order. Its
measured 32-token decode rate is 1.859 token/s. Do not report the short hybrid
MLX/Metal result or any approximate activation experiment as CPU success.

## Upstream conclusion

- BitNet's current I2_S/TL1 kernels are for native ternary, scale-only weights.
  Converting this checkpoint's affine Q4 weights to ternary changes the model
  and is outside the quality constraint.
- T-MAC is the relevant upstream design for conventional asymmetric Q4. It can
  preserve the stored weight function, but its normal A8/FP16 LUT execution is
  not bit-exact against the current FP32 path and therefore still needs the
  unavailable golden-teacher gate.
- The safe reusable idea today is native ARM vectorization and independent-row
  scheduling, not ternarizing this checkpoint.

## Implemented

1. `qwen_sparse_prefix_trace.py` now has scalar and explicit ARM64 NEON affine
   Q4/Q8 kernels with `auto|scalar|neon` selection and separate timing.
2. `qwen_sparse_cached_generate.py` exposes the backend and records it in its
   benchmark output.
3. `qwen_mlx_sparse_generate.py` supports a real CPU device, replaces mlx-lm's
   import-time GPU generation stream, bypasses only the GPU wired-memory guard,
   and records both the default device and generation-stream device.
4. `patches/mlx-0.32.0-cpu-affine-qmm-parallel.patch` parallelizes independent
   affine-Q4/Q8 output rows while retaining the original per-row SIMD body.
5. `tools/build_mlx_cpu_parallel.sh` builds that pinned MLX 0.32.0 CPU-only
   runtime and runs its CPU self-test.
6. A nonzero throughput target now requires at least 32 generated tokens and a
   configurable last/first-quartile stability ratio (0.9 by default).

## Measurements

| Candidate | Scope | Decode token/s | Fidelity decision |
|---|---|---:|---|
| Native affine NEON | 8-token end-to-end profiled control | 0.486 | Accepted; 8/8 tokens and 4,160/4,160 expert slots match |
| MLX CPU, exact row-parallel, 8 workers | 8-token warm decode | 4.289 | Accepted as a short microbenchmark |
| MLX CPU, exact row-parallel, 8 workers | 32-token warm soak | **1.859** | Accepted implementation; 20 token/s gate failed |
| MLX BF16 activations | 8-token warm decode | 11.805 hybrid-era measurement | Rejected; eighth token and route hash changed |
| Experimental A16 integer dot | 8-token true CPU decode | 5.203 | Rejected; route hash changed |
| Import-time GPU-stream leak | 8-token warm decode | 10.981 | Invalid CPU result; fixed and withdrawn |

The accepted 32-token soak produced:

- known first eight token IDs: exact match;
- average decode: 1.859 token/s;
- first quartile: 1.796 token/s;
- last quartile: 1.655 token/s;
- last/first ratio: 0.922 (stability gate passed);
- 20 token/s gate: failed;
- peak RSS: 9,425,666,048 bytes;
- measured cache misses/evictions: 2,426 / 2,426;
- exact expert bytes reloaded during the measured pass: 4,769,710,080;
- selected routed expert slots: 11,840.

## Why the local target is blocked

The checkpoint payload is about 20.15 GiB, including about 19.32 GiB for the
language model, on a machine with 18 GiB unified memory. A 4 GB routed-expert
cache is already near the practical process budget but churns during a 32-token
decode. Keeping the complete exact working set resident requires more memory;
closing the remaining 10.76x sustained throughput gap also requires a different
low-bit arithmetic kernel. Expert dropping, route approximation, requantizing
to a smaller GGUF, BF16/A16 activation changes, and ternarization were rejected
under the quality-first rule.

## Reproduce the accepted path

```bash
./tools/build_mlx_cpu_parallel.sh

.venv/bin/python tools/qwen_mlx_sparse_generate.py \
  --device cpu \
  --cpu-qmm-threads 8 \
  --local-dir /path/to/Qwen3.6-35B-A3B-UD-MLX-4bit \
  --prompt "The capital of France is" \
  --generate 32 \
  --expert-cache-mb 4000 \
  --warmup-runs 1 \
  --target-tps 20 \
  --sustain-min-tokens 32 \
  --sustain-min-ratio 0.9 \
  --max-rss-gb 10
```

The process must exit nonzero until every quality, memory, sustainability, and
20 token/s condition passes.

## Remaining route to 20 token/s

Use a CPU host with at least 32 GB available memory and substantially higher
sustained memory bandwidth, then integrate a T-MAC-derived asymmetric-Q4 A8
kernel behind the same gate. That kernel may only graduate after official
golden logits, route IDs, task-quality evaluations, and a 32+ token thermal soak
all pass. A native BitNet model is a separate continued-training/distillation
project, not a lossless conversion of this Qwen checkpoint.
