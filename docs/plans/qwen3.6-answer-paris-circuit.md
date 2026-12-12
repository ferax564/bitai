# Qwen3.6 Paris Answer Circuit Note

Date: 2026-07-01

Artifacts:

- `docs/plans/qwen3.6-answer-paris-layer39-circuit.json`
- `docs/plans/qwen3.6-answer-paris-circuit-summary.json`
- `docs/plans/qwen3.6-answer-paris-layer39-ablation-summary.json`
- `docs/plans/qwen3.6-answer-paris-layer39-all-single-ablations.json`
- `docs/plans/qwen3.6-answer-paris-layer39-all-single-ablation-summary.json`
- `docs/plans/qwen3.6-answer-paris-layer39-routed-skip-summary.json`
- `docs/plans/qwen3.6-answer-paris-sparse-skip-layer39-routed.json`
- `docs/plans/qwen3.6-answer-paris-executable-sparse-routed-skip-summary.json`
- `docs/plans/qwen3.6-answer-paris-drop-layer39-expert110.json`
- `docs/plans/qwen3.6-answer-paris-drop-layer39-shared.json`
- answer generation summary: `docs/plans/qwen3.6-exact-sparse-chat-paris-answer-summary.json`

Prompt state:

```text
<|im_start|>assistant
<think>

</think>

The capital of France is **
```

Final next token:

- top token: `Paris`
- token id: 57590
- score: 35.0791
- rank: 1

## Where Paris Appears

| Stage | `Paris` rank | `Paris` score | Top token |
|---|---:|---:|---|
| layer 31 post mixer | 8,404 | 4.5063 | `新加坡` |
| layer 31 post layer | 7,810 | 4.0776 | `新加坡` |
| layer 35 post mixer | 2 | 12.3656 | ` Paris` |
| layer 35 post layer | 2 | 16.9895 | ` Paris` |
| layer 39 post mixer | 1 | 21.5255 | `Paris` |
| layer 39 shared expert applied | 1 | 33.3428 | `Paris` |
| layer 39 post layer | 1 | 35.0791 | `Paris` |

Interpretation:

- The answer is not created only by the final MoE layer.
- By layer 35, the residual stream already strongly points to the Paris answer family.
- By layer 39 after the token mixer, `Paris` is already the top token.
- The final shared and routed experts preserve and sharpen the answer.

## Final Layer Route

Layer 39 last-token routed experts:

| Rank | Expert | Router weight | Expert output norm |
|---:|---:|---:|---:|
| 1 | 146 | 0.25795 | 4.6884 |
| 2 | 110 | 0.14305 | 17.1666 |
| 3 | 63 | 0.11735 | 2.6492 |
| 4 | 46 | 0.10441 | 4.0978 |
| 5 | 12 | 0.10406 | 7.1789 |
| 6 | 182 | 0.10376 | 10.7468 |
| 7 | 243 | 0.09678 | 6.6551 |
| 8 | 114 | 0.07264 | 3.4634 |

The largest routed expert by router weight is not necessarily the answer driver:

- removing expert 146 slightly raises the `Paris` score in this trace
- expert 110 has the largest output norm and the largest direct `Paris` logit among routed experts
- expert 12 also has a high direct `Paris` rank, but all routed direct contributions are small compared with the residual/shared state

## Final Layer Ablations

| Ablation | Top token | `Paris` score delta | Result |
|---|---|---:|---|
| Drop routed expert 110 | `Paris` | -0.8134 | Answer survives |
| Drop shared expert | `Paris` | -10.1853 | Answer survives but confidence drops sharply |
| Drop all routed experts | `Paris` | -1.7363 | Answer survives |

Interpretation:

- routed expert 110 is locally skippable for this one final token
- all single routed-expert drops keep `Paris` as the top token in the one-pass ablation
- the worst single routed-expert score drop is expert 110 at -0.8134
- skipping all layer-39 routed experts for this token is also top-token safe, because the shared-only state already has `Paris` at rank 1
- in the K192 sparse path this saves eight routed expert calls but only one q4 fallback slot, since seven of those experts are already resident in the pack
- executable sparse runner check confirms the same top token: `Paris` score 33.3428 after skipping all layer-39 routed experts for the final token
- in the current full-prefix recompute trace, resident q4 cache does not shrink because the cache still needs 419 slots / 741,408,768 bytes for earlier prefix work
- the shared expert is not safe to treat as cheap or optional; it carries much larger answer confidence
- this supports the current policy: keep shared experts exact, and only test routed-expert skipping under a fidelity gate

## Current Takeaway

For this answer state, the model has already built a Paris-readable residual direction before the final MoE. The final layer is better described as answer stabilization than answer creation. This is useful for compression: preserving late-layer route fidelity matters, but early/mid layers around layer 35 are where the answer family first becomes linearly visible.
