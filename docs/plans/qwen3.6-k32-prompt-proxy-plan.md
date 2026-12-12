# Qwen3.6 K32 Prompt-Proxy Plan

Date: 2026-06-30

This plan replaces the first router-row-norm K32 seed with a prompt-conditioned
proxy plan.

It routes calibration prompt tokens through:

```text
quantized embedding row -> layer RMSNorm -> layer router
```

for all 40 layers, then keeps the top 32 experts/layer by accumulated router
top-8 probability mass.

This is still not true MoE firing because it does not run attention or prior
layers. It is better than static router-row norms because it depends on prompt
tokens.

## Calibration

Built-in calibration prompts:

```text
coding
agent/tool wording
general MoE explanation
Rust build repair
failing-test repair
```

Total routed proxy tokens: 88.
Unique token IDs: 67.

## Coverage

| Plan | Top-1 Keep Rate | Avg Top-8 Mass Retained |
|---|---:|---:|
| Router-row norm K32 | 31.99% | 26.66% |
| Prompt-proxy K32 | 74.06% | 61.03% |

Layer 0 coverage improved from 26.14% to 78.41% top-1 keep rate.

Layer keep-list overlap versus the router-norm plan after correcting RMSNorm:

| Layer | Overlap |
|---:|---:|
| 0 | 8 / 32 |
| 1 | 8 / 32 |
| 39 | 16 / 32 |

## Generated Artifacts

Plan:

```text
docs/plans/qwen3.6-k32-prompt-proxy-plan.json
```

Routed pack:

```text
generated_packs/qwen3.6-k32-prompt-proxy-routed
```

Pack details:

```text
40 layer shards
32 routed experts/layer
full router tensor/layer
about 2.1 GiB on disk
extractor peak RSS: about 407 MB
```

## Coding Prompt Spot Check

Using the prompt-proxy K32 pack on:

```text
Write a Python function to parse JSON safely and return useful errors.
```

Layer-0 embedding-proxy routing after correcting Qwen RMSNorm to use
`(1 + weight)`:

```text
top1_keep_rate: 76.92%
avg_top8_mass_in_keep: 63.53%
```

Sparse MLP proxy over the final four prompt tokens:

| Token | Kept Experts In Router Top-8 | Computed Expert Outputs |
|---|---|---|
| `Ġreturn` | `[236, 106, 220, 199]` | `(236, 5.770)`, `(106, 2.342)` |
| `Ġuseful` | `[250, 5, 220]` | `(250, 2.939)`, `(5, 2.799)` |
| `Ġerrors` | `[76, 131, 124, 5, 220, 147]` | `(76, 6.657)`, `(131, 2.194)` |
| `.` | `[123]` | `(123, 0.665)` |

## Next Step

Use this prompt-proxy pack as the local sparse-runner target. The next quality
upgrade is true hidden-state tracing, not another proxy heuristic.
