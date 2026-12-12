# Execution Plan: Phase 6 + 7a (Parallel-Ready)

## Problem

Phase 6 (Generation & Evaluation) and Phase 7a (int8 Inference) both modify the same files:
`main.rs`, `binary_lm.rs`, `binary_esn.rs`, `binary_attention.rs`.

Direct parallelization would cause merge conflicts. Instead, we decompose into
**file-disjoint work units** that can be dispatched to parallel agents.

---

## Decomposition into Parallel Work Units

### Batch 1: Infrastructure (parallel, file-disjoint)

| Agent | Task | Files | Description |
|-------|------|-------|-------------|
| **A** | BPB + sampling utilities | `stats.rs` (new functions) | Add `log_sum_exp_i32()`, `bpb_from_scores()`, top-k sampling helper `sample_top_k()` as standalone functions. These are pure utility functions with no model dependencies. |
| **B** | int8 SIMD kernel | `simd.rs` | Add `dot_i8_i8()` NEON-accelerated kernel for int8 activations × int8 weights → i32. Follows existing `dot_i8_i16()` pattern. Scalar fallback for non-aarch64. |

**No file conflicts.** Both can run simultaneously.

### Batch 2: Model methods (parallel across model files)

After Batch 1 merges, add methods to each model struct. Each agent owns one file exclusively.

| Agent | Task | File | Methods to Add |
|-------|------|------|----------------|
| **C** | ELM + Perceptron + Stacked methods | `binary_lm.rs` | `evaluate_bpb()`, `generate_sampled()`, `quantize_to_i8()`, `score_averaged_i8_into()` for `BinaryLmElm`, `BinaryLmPerceptron`, `BinaryLmStackedElm` |
| **D** | ESN methods | `binary_esn.rs` | Same methods for `BinaryLmEsn` |
| **E** | Attention methods | `binary_attention.rs` | Same methods for `BinaryLmAttentionElm` |
| **F** | Float32 methods | `float32_lm.rs` | `evaluate_bpb()`, `generate_sampled()` (no quantization needed) |

**No file conflicts.** C, D, E, F can all run simultaneously.

### Batch 3: CLI + Benchmark Integration (sequential, single agent)

After Batch 2 merges, one agent updates `main.rs`:

| Agent | Task | File | Changes |
|-------|------|------|---------|
| **G** | CLI + benchmark wiring | `main.rs` | Add `--generate N`, `--generate-seed TEXT`, `--sample-k N`, `--eval-bpb`, `--weight-bits N`. Wire BPB evaluation into each benchmark block. Add generation demo with sampling. Add post-training quantization step. |

**Must be sequential** — single file, depends on all model methods existing.

---

## Detailed Method Specifications

### `evaluate_bpb(contexts, targets) -> f64`
```
For each sample:
  1. Forward pass → get raw integer scores[256]
  2. BPB = -log2(P(target)) where P computed via log-sum-exp:
     log_sum = log_sum_exp(scores)
     log_prob = scores[target] - log_sum
     bpb -= log_prob / ln(2)
  3. Average over all samples
Note: f64 used for metrics only, NOT training (consistent with project philosophy)
```

### `generate_sampled(seed_context, n_bytes, k, rng) -> Vec<u8>`
```
For each byte:
  1. Forward pass → get scores[256]
  2. Find top-k scores
  3. Convert to positive weights: w[i] = score[i] - min_top_k_score
  4. Weighted random selection using integer weights (no softmax)
  5. Append selected byte to context
```

### `quantize_to_i8()`
```
Post-training method:
  1. Find max absolute value in avg_weights
  2. Scale factor = 127.0 / max_abs (or just clamp since weights are already in [-127,127])
  3. Store quantized_i8_weights: Vec<i8> = avg_weights.iter().map(|&w| w as i8).collect()
  4. Set use_i8 = true flag
Note: Since our weights are already clipped to [-127,127] as i16, direct cast to i8 works
      when values are in [-127,127] range. No scaling needed.
```

### `score_averaged_i8_into(hidden, scores)` (optional, for speed)
```
Uses dot_i8_i8() SIMD kernel with quantized weights.
Falls back to score_averaged_into() if not quantized.
```

---

## Expected Impact

### Phase 6 Deliverables
- BPB metric enables comparison with published LM benchmarks
- Top-k sampling produces more natural generated text (vs greedy argmax)
- Standard evaluation infrastructure for all future experiments

### Phase 7a Deliverables
- Halved model-on-disk size (i16 → i8 for inference weights)
- Validates the precision cascade thesis (can we lose precision without accuracy loss?)
- Paves the way for Phase 7b/7c/7d

---

## Execution Timeline

```
Batch 1: [Agent A: stats.rs] + [Agent B: simd.rs]         ← parallel
          ↓ merge
Batch 2: [Agent C: binary_lm.rs] + [Agent D: binary_esn.rs]
        + [Agent E: binary_attention.rs] + [Agent F: float32_lm.rs]  ← parallel (4-way)
          ↓ merge
Batch 3: [Agent G: main.rs]                                ← sequential
          ↓ merge
Verify:  cargo build --release
         --lm --approach all --seeds 3 --epochs 15 --eval-bpb --weight-bits 8
         Compare BPB, accuracy before/after quantization
```

## Key Constraints
- Zero external crates (all implementations from scratch)
- Deterministic (seeded RNG only)
- f64 allowed for METRICS only (BPB, log-sum-exp), never for training
- int16 weights clipped to [-127,127] — direct i8 cast is lossless for most values
