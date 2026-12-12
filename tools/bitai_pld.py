#!/usr/bin/env python3
"""Lossless prompt-lookup decoding (PLD) — model-agnostic.

Works with any MLX causal LM that supports make_prompt_cache + multi-token
forward. Exact greedy identity: drafts are verified by the target model;
rejected prefixes rebuild the cache from committed tokens.

This is orthogonal to Path B expert paging:
  - Path B cuts *resident expert memory* (MoE only)
  - PLD cuts *decode forwards* when context is self-similar (any model)
"""

from __future__ import annotations

import time
from typing import Any


def lookup_draft(
    seq: list[int], max_ngram: int = 8, max_draft: int = 6
) -> list[int]:
    """Draft tokens that followed an earlier copy of the current suffix.

    Prefers longer n-grams; within a length, the match with the longest
    continuation (usually the earliest occurrence of a repeating pattern).
    """
    if len(seq) < 2:
        return []
    upper = min(max_ngram, len(seq) - 1)
    for n in range(upper, 0, -1):
        if len(seq) <= n + 1:
            continue
        needle = seq[-n:]
        max_start = len(seq) - 2 * n
        if max_start < 0:
            continue
        best: list[int] = []
        for i in range(0, max_start + 1):
            if seq[i : i + n] == needle:
                cont = list(seq[i + n : i + n + max_draft])
                if len(cont) > len(best):
                    best = cont
        if best:
            return best
    return []


def prefill_tokens(
    model: Any, cache: list[Any], token_ids: list[int], mx: Any, step: int
) -> Any:
    y = mx.array(token_ids, dtype=mx.uint32)
    while int(y.size) > 1:
        n = min(step, int(y.size) - 1)
        model(y[:n][None], cache=cache)
        mx.eval([c.state for c in cache])
        y = y[n:]
    return y


def generate_pld(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    mx: Any,
    max_tokens: int,
    prefill_step: int = 64,
    max_draft: int = 16,
    max_ngram: int = 12,
    reset_peak_after_prefill: bool = True,
) -> tuple[list[int], list[float], float, str, dict[str, Any]]:
    """Lossless PLD with exact target verification.

    Optimistic path: no deep cache snapshot. On full draft accept, keep the
    multi-token forward. On partial reject, rebuild cache from prompt+commit.
    """
    from mlx_lm.models.cache import make_prompt_cache

    started = time.perf_counter()
    cache = make_prompt_cache(model)
    y = prefill_tokens(model, cache, prompt_ids, mx, prefill_step)
    logits = model(y[None], cache=cache)
    mx.eval(logits)
    token = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    if reset_peak_after_prefill and hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    out = [token]
    times = [time.perf_counter()]
    ctx = list(prompt_ids) + [token]
    drafted = 0
    accepted = 0
    verify_forwards = 0
    single_forwards = 0
    rewinds = 0

    while len(out) < max_tokens:
        drafts = lookup_draft(ctx, max_ngram=max_ngram, max_draft=max_draft)
        if not drafts:
            single_forwards += 1
            logits = model(mx.array([[token]], dtype=mx.uint32), cache=cache)
            token = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            mx.eval(mx.array(token))
            out.append(token)
            times.append(time.perf_counter())
            ctx.append(token)
            continue

        drafted += len(drafts)
        verify_forwards += 1
        seq = [token] + drafts
        logits = model(mx.array([seq], dtype=mx.uint32), cache=cache)
        mx.eval(logits)
        preds = [int(x) for x in mx.argmax(logits[0], axis=-1).tolist()]
        acc = 0
        while acc < len(drafts) and preds[acc] == drafts[acc]:
            acc += 1
        accepted += acc
        next_tok = preds[acc]

        if acc < len(drafts):
            rewinds += 1
            rebuild = list(prompt_ids) + out + drafts[:acc]
            cache = make_prompt_cache(model)
            y = prefill_tokens(model, cache, rebuild, mx, prefill_step)
            logits_r = model(y[None], cache=cache)
            mx.eval(logits_r)
            next_tok = int(mx.argmax(logits_r[:, -1, :], axis=-1).item())

        for t in drafts[:acc]:
            if len(out) >= max_tokens:
                break
            out.append(int(t))
            times.append(time.perf_counter())
            ctx.append(int(t))
        if len(out) < max_tokens:
            out.append(int(next_tok))
            times.append(time.perf_counter())
            ctx.append(int(next_tok))
        token = int(next_tok)

    token_ids = out[:max_tokens]
    generation_s = time.perf_counter() - started
    try:
        suffix = tokenizer.decode(token_ids)
    except Exception:
        suffix = ""
    stats = {
        "enabled": True,
        "max_draft": max_draft,
        "max_ngram": max_ngram,
        "drafted_tokens": drafted,
        "accepted_draft_tokens": accepted,
        "accept_rate": (accepted / drafted) if drafted else 0.0,
        "verify_forwards": verify_forwards,
        "single_forwards": single_forwards,
        "rewinds": rewinds,
    }
    return token_ids, times, generation_s, suffix, stats


def decode_tps(times: list[float]) -> float:
    if len(times) > 1 and times[-1] > times[0]:
        return (len(times) - 1) / (times[-1] - times[0])
    return 0.0
