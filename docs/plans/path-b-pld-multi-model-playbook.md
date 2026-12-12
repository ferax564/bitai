# Path B + PLD multi-model playbook

Date: 2026-07-22

## Rationalization

### Two orthogonal techniques

| Technique | Applies to | What it does | Accuracy |
|---|---|---|---|
| **Path B (expert bank)** | **MoE only** | Keep dense core resident; page exact q4 expert rows; after cold fill freeze a compact bank + GPU id→slot map | Exact top-k if every selected expert is source-q4 |
| **PLD (prompt-lookup decode)** | **Any causal LM** | Draft from earlier n-gram continuations; verify with multi-token target forward | Exact greedy if verify accepts/rejects correctly |

They compose: Path B shrinks **memory**, PLD reduces **forwards** when generation is self-similar.

### What worked

| Item | Evidence |
|---|---|
| Expert strip + safetensor row load | LFM core ~0.4 GB vs ~4.8 GB full |
| Compact bank + device lookup | Qwen Path B ~37 tok/s; LFM Path B ~110 tok/s |
| Free LRU after finalize | Avoids 2× expert residency |
| Multi-token warm before finalize | Banks experts used by PLD shapes |
| `trust_complete` after miss-free validation | Avoids per-layer host `mx.any` sync tax |
| PLD on hybrid LFM (conv+GQA+MoE) | 100% accept on France loop; ~188 tok/s, 2.08× |
| Fidelity gates (token ids + top-k) | Comparable runs, not vibes |

### What did **not** work

| Item | Why |
|---|---|
| Expect Path B alone to give 2× speed | Active FLOPs still top-k; ~1.2× typical |
| Draft-model speculative on LFM | `ArraysCache` not trimmable in stock mlx_lm; ~0% accept with 1.2B draft on greedy France |
| Silent `-1 → uint32` bank miss | Corrupts multi-token verify (fixed with miss check / trust) |
| Full KV snapshot every PLD step | Killed throughput; optimistic accept + rebuild-on-reject |
| Claiming absolute SOTA from France loop | PLD inflated by repetitive greedy text |
| External draft for general quality | Different family ≠ token match |

### Applicable model matrix

| Model family | Path B | PLD | Notes |
|---|---|---|---|
| LFM2/2.5-*-A1B (32 experts, top-4) | Yes | Yes | Dense first 2 layers |
| Qwen3.5/3.6-35B-A3B (256 experts, top-8) | Yes | Yes | `qwen3_5_moe` MLX type |
| Dense (Qwen 9B, Gemma E4B, …) | **No** (no experts) | Yes | Memory win N/A |
| Gemma-4-26B-A4B | Yes if SwitchGLU q4 layout maps | Yes | Adapter TBD |
| Official BF16 teacher | Offline only | Offline | Freeze gate separate |

Adapters: `tools/bitai_moe_adapters.py`  
Shared PLD: `tools/bitai_pld.py`

## How to run

### LFM2.5-8B-A1B (Path B + PLD)

```bash
.venv/bin/python tools/bitai_infer.py lfm-generate --profile perf \
  --generate 64 --warm-samples 5 --pld --pld-max-draft 32 \
  --baseline-metal-bytes 4772574286 --baseline-decode-tps 90.578
```

### Qwen3.5/3.6-35B-A3B (Path B + PLD)

```bash
# Uses unsloth Qwen3.6-35B-A3B-UD-MLX-4bit (model_type qwen3_5_moe)
.venv/bin/python tools/qwen_mlx_sparse_generate.py \
  --device gpu --profile perf \
  --generate 32 --warm-samples 3 --warmup-runs 1 \
  --pld --pld-max-draft 16 \
  --sustain-min-tokens 8 \
  --out /tmp/qwen_pathb_pld.json
```

### Dense models (PLD only)

Use stock `mlx_lm.generate` or call `bitai_pld.generate_pld(model, tokenizer, ids, mx=mx, ...)`.

## Measured results (M3 Pro 18 GB, 2026-07-22)

### LFM2.5-8B-A1B MLX-4bit

| Mode | Median tok/s | Resident | Fidelity |
|---|---:|---:|---|
| Full-resident MLX | ~90.6 | ~4.77 GB | reference |
| Path B only | ~110 | ~2.2–2.4 GB | exact |
| **Path B + PLD** | **~188** (best ~195) | **~2.39 GB** | exact, PLD accept **100%** on France loop |

Artifact: `docs/plans/lfm2.5-path-b-pld-result.json`

### Qwen3.6-35B-A3B (= Qwen3.5 MoE family, `model_type=qwen3_5_moe`) UD-MLX-4bit

Checkpoint: `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit` (~21.7 GB on disk, 256 experts, top-8).

| Mode | Median tok/s | Peak Metal | Fidelity | Notes |
|---|---:|---:|---|---|
| Path B + PLD (this run) | **~21.0** (best ~25.8) | ~8.0 GB | **exact France tokens + top-8** | PLD **accept 0%** (diverse “Paris…” text → no n-gram drafts) |
| Path B only (miss-checked) | ~10 | ~8.2 GB | exact | Host miss-check tax when bank incomplete |
| Path B historical (trusted bank) | **~37** | ~6.3 GB | exact | Documented Path B ≥30 gate; same-route complete bank |

Artifacts: `docs/plans/qwen3.6-35b-path-b-pld-result.json`, `docs/plans/qwen3.6-35b-path-b-only-result.json`

**Interpretation for Qwen 35B:**

- Same technique **runs and is exact** (token prefix match + top-8 invariant).
- **PLD does not speed Qwen on this prompt** — generation is not self-similar, so drafted_tokens=0.
- Speed is **lower than the historical ~37 tok/s trusted-bank Path B** when residual bank misses force host sync / cold reloads. Next engineering step: **grow bank on miss** (merge newly loaded experts into CompactLayerBank) so warm converges to the trusted ~37 tok/s path.
- Core after expert strip ~2.8 GB; peak ~8 GB with bank+KV — still far below loading the full ~20 GB pack.

### Side-by-side technique applicability

| Lever | LFM 8B-A1B | Qwen 35B-A3B | Dense 4–9B |
|---|---|---|---|
| Path B expert bank | **Works (big RAM win)** | **Works (exact); speed needs full warm bank** | N/A |
| PLD | **Works (2× when accept≈1)** | **Works; 0 gain on diverse text** | Works |
| Draft-model speculative | Broken (ArraysCache) | Possible (KVCache trimmable) | Possible |

## Playbook rules

1. **Never drop top-k** for “speed” under the exactness gate.
2. **Warm multi-token before bank finalize** if PLD is on.
3. **Only set `trust_complete` after a miss-free validation** — otherwise gather slot −1 corrupts tokens.
4. **Grow bank on miss** (TODO) so residual routes do not pay host sync forever.
5. **Report median and best** warm decode; separate cold TTFT.
6. **Disclose PLD accept rate** — high only on self-similar text.
7. **Path B does not replace golden teacher** for compression quality claims.
