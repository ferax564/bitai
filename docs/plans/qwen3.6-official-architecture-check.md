# Qwen3.6 Official Architecture Check

Date: 2026-07-01

Sources checked:

- https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- https://huggingface.co/docs/transformers/en/model_doc/qwen3_5_moe

Official shape:

- 35B total parameters, 3B active parameters
- 40 language layers
- hidden size 2048
- padded vocab / lm head size 248,320
- 10 repeats of 3 Gated DeltaNet blocks followed by 1 Gated Attention block
- 256 MoE experts
- 8 routed experts plus 1 shared expert per token
- expert intermediate size 512
- native context length 262,144
- Qwen3.6 shares the Qwen3.5-MoE architecture and classes

Local Unsloth MLX 4-bit snapshot check:

- architecture: `Qwen3_5MoeForConditionalGeneration`
- text model type: `qwen3_5_moe_text`
- hidden size: 2048
- layers: 40
- layer layout: 30 `linear_attention`, 10 `full_attention`
- layer pattern: `linear_attention`, `linear_attention`, `linear_attention`, `full_attention`, repeated 10 times
- routed experts: 256
- routed experts per token: 8
- expert intermediate size: 512
- vocab size: 248,320
- `tie_word_embeddings`: false
- root `lm_head` is present
- shared expert tensors are present in every layer:
  - `language_model.model.layers.N.mlp.shared_expert.*`
  - `language_model.model.layers.N.mlp.shared_expert_gate.weight`

Compression consequences:

- Treat the local `num_shared_experts: null` config value as not authoritative for runtime sparsity; the tensors prove one shared expert path per layer.
- Do not approximate shared experts before the trusted-teacher gate passes.
- Exact sparse execution must preserve 8 routed experts plus the shared expert for each active token.
- Cache validation must include Gated DeltaNet recurrent/conv state, not just full-attention K/V state.
- The separate root `lm_head` must remain in the wrapper path; embedding/head tying is invalid for this checkpoint.
