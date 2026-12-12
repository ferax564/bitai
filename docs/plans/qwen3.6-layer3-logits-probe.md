# Qwen3.6 Layer-3 Logits Probe

Date: 2026-06-30

Tool:

```bash
python3 tools/qwen_layer3_logits_probe.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k160-sparse-prefix-plus-layer3-routed \
  --prompt "Write a Python function to parse JSON safely." \
  --last-tokens 4 --layers 4 --logits-topk 10 --chunk-rows 8192
```

What it does:

```text
run sparse layers 0-3
take the final sampled token hidden state
apply language_model.model.norm
stream quantized language_model.lm_head in vocab chunks
keep global top-k logits
```

The `lm_head` tensor is too large to dequantize casually:

```text
weight: [248320, 512] uint32
scales: [248320, 32] bf16
biases: [248320, 32] bf16
dequantized logical shape: [248320, 2048]
```

The probe dequantizes only `chunk_rows` vocab rows at a time.

## Measured Runs

Coding prompt:

```text
prompt: Write a Python function to parse JSON safely.
context suffix: Ġparse ĠJSON Ġsafely .
wall time: about 3.6 s
max RSS: about 1.66 GB
layer-3 retained routed mass: 89.44%
```

Top logits after only 4 layers:

| Rank | Token id | Token | Score |
|---:|---:|---|---:|
| 1 | 446 | `up` | 11.425 |
| 2 | 6154 | `mo` | 9.970 |
| 3 | 1798 | `ats` | 9.506 |
| 4 | 5 | `&` | 9.252 |
| 5 | 789 | `io` | 9.243 |
| 6 | 2204 | `md` | 8.797 |
| 7 | 63 | ``` ` ``` | 8.603 |
| 8 | 951 | `to` | 8.603 |
| 9 | 27 | `<` | 8.587 |
| 10 | 198 | newline | 8.573 |

Unseen technical prompt:

```text
prompt: Design a small CLI that prints memory usage for each loaded tensor and exits cleanly.
context suffix: Ġand Ġexits Ġcleanly .
wall time: about 2.8 s
max RSS: about 1.66 GB
layer-3 retained routed mass: 78.16%
```

Top logits after only 4 layers:

| Rank | Token id | Token | Score |
|---:|---:|---|---:|
| 1 | 198 | newline | 10.964 |
| 2 | 71 | `h` | 10.093 |
| 3 | 81 | `r` | 9.953 |
| 4 | 11557 | `elly` | 9.777 |
| 5 | 63 | ``` ` ``` | 9.748 |
| 6 | 267 | `st` | 9.674 |
| 7 | 14400 | `Ġstrategies` | 9.530 |
| 8 | 789 | `io` | 8.968 |
| 9 | 95726 | `çļĦ` | 8.673 |
| 10 | 4460 | `Ġ(*` | 8.644 |

## Conclusion

Streaming `lm_head` works under the RAM cap and gives a real token-ranking
signal from the sparse runner. The ranking is not good yet because only 4 of
40 layers are run, and full attention still attends only over the sampled
suffix, not the omitted prompt prefix.

Next minimal step: extend the same sparse runner through layers 4-7, because
that adds three more linear-attention layers and the second full-attention
layer before spending time on sampling or token generation.
