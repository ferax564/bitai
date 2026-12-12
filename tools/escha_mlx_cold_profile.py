#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Attribute process-cold Escha-W2 latency to custom Metal kernel families."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from escha_mlx_generate import (
    DEFAULT_PROMPT,
    _evaluate_prefill_chunk,
)
from escha_mlx_int8 import SymmetricInt8Embedding, SymmetricInt8Linear
from escha_mlx_load import load_escha_model
from escha_mlx_runtime import EschaSwitchGLU


def _timed_eval(name: str, output: Any) -> dict[str, Any]:
    started = time.perf_counter()
    mx.eval(output)
    return {
        "name": name,
        "seconds": time.perf_counter() - started,
        "active_metal_bytes": int(mx.get_active_memory()),
        "peak_metal_bytes": int(mx.get_peak_memory()),
    }


def prewarm_int8(
    model: Any,
    prompt_ids: list[int],
) -> list[dict[str, Any]]:
    """Compile one representative of every int8 geometry used by prefill."""

    representatives: dict[tuple[str, int, int, int], tuple[str, Any]] = {}
    for path, module in model.named_modules():
        if isinstance(module, SymmetricInt8Embedding):
            key = (
                "embedding",
                module.num_embeddings,
                module.dims,
                len(prompt_ids),
            )
        elif isinstance(module, SymmetricInt8Linear):
            tokens = 1 if path.endswith("lm_head") else len(prompt_ids)
            key = (
                "linear",
                module.output_dims,
                module.input_dims,
                tokens,
            )
        else:
            continue
        representatives.setdefault(key, (path, module))

    rows = []
    for key, (path, module) in sorted(representatives.items()):
        kind, rows_or_out, input_or_embed, token_count = key
        if kind == "embedding":
            ids = mx.array(prompt_ids, dtype=mx.uint32)
            output = module(ids)
        else:
            inputs = mx.zeros((token_count, input_or_embed), dtype=mx.float16)
            output = module(inputs)
        row = _timed_eval(
            f"{kind}:{rows_or_out}x{input_or_embed}:tokens={token_count}",
            output,
        )
        row["module_path"] = path
        rows.append(row)
    return rows


def prewarm_experts(
    model: Any,
    prompt_tokens: int,
    experts_per_token: int,
) -> list[dict[str, Any]]:
    """Compile the two packed projections and both T128 modes for one shape."""

    representative = next(
        module
        for _, module in model.named_modules()
        if isinstance(module, EschaSwitchGLU)
    )
    selected = prompt_tokens * experts_per_token
    inputs = mx.zeros(
        (selected, representative.input_features),
        dtype=mx.float16,
    )
    expert_ids = mx.zeros((selected,), dtype=mx.uint32)
    output = representative(inputs, expert_ids)
    return [
        _timed_eval(
            f"packed-experts:selected={selected}",
            output,
        )
    ]


def prefill_once(
    model: Any,
    prompt_ids: list[int],
) -> tuple[float, int]:
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    started = time.perf_counter()
    output = _evaluate_prefill_chunk(
        model,
        prompt_ids,
        cache,
        valid_tokens=len(prompt_ids),
        return_logits=True,
    )
    token = mx.argmax(output[:, -1, :], axis=-1)
    mx.eval(token)
    elapsed = time.perf_counter() - started
    return elapsed, int(token.item())


def profile_layerwise_prefill(
    model: Any,
    prompt_ids: list[int],
) -> tuple[list[dict[str, Any]], int]:
    """Materialize each decoder layer to expose first-use compile hotspots."""

    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from mlx_lm.models.cache import make_prompt_cache

    language_model = model.language_model
    backbone = language_model.model
    cache = make_prompt_cache(model)
    rows = []

    started = time.perf_counter()
    hidden = backbone.embed_tokens(
        mx.array([prompt_ids], dtype=mx.uint32)
    )
    mx.eval(hidden)
    rows.append(
        {
            "name": "embedding",
            "seconds": time.perf_counter() - started,
        }
    )

    fa_mask = create_attention_mask(hidden, cache[backbone.fa_idx])
    ssm_mask = create_ssm_mask(hidden, cache[backbone.ssm_idx])
    for layer_index, (layer, layer_cache) in enumerate(
        zip(backbone.layers, cache)
    ):
        started = time.perf_counter()
        mask = ssm_mask if layer.is_linear else fa_mask
        hidden = layer(hidden, mask=mask, cache=layer_cache)
        mx.eval(hidden, layer_cache.state)
        rows.append(
            {
                "name": f"layer:{layer_index}",
                "layer_type": (
                    "linear_attention" if layer.is_linear else "full_attention"
                ),
                "seconds": time.perf_counter() - started,
            }
        )

    started = time.perf_counter()
    hidden = backbone.norm(hidden)
    last_hidden = hidden[..., -1:, :]
    if language_model.args.tie_word_embeddings:
        logits = backbone.embed_tokens.as_linear(last_hidden)
    else:
        logits = language_model.lm_head(last_hidden)
    token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(token)
    rows.append(
        {
            "name": "norm_lm_head_argmax",
            "seconds": time.perf_counter() - started,
        }
    )
    return rows, int(token.item())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attribute Escha-W2 process-cold MLX latency"
    )
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--prewarm",
        choices=("none", "int8", "experts", "all"),
        default="none",
    )
    parser.add_argument(
        "--layerwise",
        action="store_true",
        help="materialize and time every layer before the measured full graph",
    )
    parser.add_argument("--measured-runs", type=int, default=2)
    parser.add_argument(
        "--pause-before-prefill",
        type=float,
        default=0.0,
        help="profiling delay after optional warmups; prints the process ID",
    )
    parser.add_argument("--memory-limit-gib", type=float, default=17.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.measured_runs <= 0:
        parser.error("--measured-runs must be positive")
    if args.pause_before_prefill < 0:
        parser.error("--pause-before-prefill must be non-negative")

    from mlx_lm.utils import load_tokenizer

    process_started = time.perf_counter()
    model, config, load_report = load_escha_model(
        Path(args.local_dir),
        progress=not args.quiet,
        memory_limit_gib=args.memory_limit_gib,
    )
    text_config = config.get("text_config", config)
    tokenizer = load_tokenizer(
        args.local_dir,
        eos_token_ids=text_config.get("eos_token_id"),
    )
    prompt_ids = [
        int(value)
        for value in tokenizer.encode(
            args.prompt,
            add_special_tokens=False,
        )
    ]
    experts_per_token = int(text_config["num_experts_per_tok"])

    mx.reset_peak_memory()
    prewarm_rows = []
    if args.prewarm in {"int8", "all"}:
        prewarm_rows.extend(prewarm_int8(model, prompt_ids))
    if args.prewarm in {"experts", "all"}:
        prewarm_rows.extend(
            prewarm_experts(model, len(prompt_ids), experts_per_token)
        )

    layerwise_rows = []
    layerwise_token_id = None
    if args.layerwise:
        layerwise_rows, layerwise_token_id = profile_layerwise_prefill(
            model,
            prompt_ids,
        )

    if args.pause_before_prefill:
        print(
            f"[escha-cold-profile] pid={os.getpid()} "
            f"prefill-in={args.pause_before_prefill:.1f}s",
            flush=True,
        )
        time.sleep(args.pause_before_prefill)

    samples = []
    token_ids = []
    for _ in range(args.measured_runs):
        elapsed, token_id = prefill_once(model, prompt_ids)
        samples.append(elapsed)
        token_ids.append(token_id)

    report = {
        "kind": "escha_w2_mlx_cold_profile",
        "prewarm": args.prewarm,
        "prompt_token_count": len(prompt_ids),
        "prewarm_rows": prewarm_rows,
        "prewarm_seconds": sum(row["seconds"] for row in prewarm_rows),
        "layerwise_rows": layerwise_rows,
        "layerwise_seconds": sum(
            row["seconds"] for row in layerwise_rows
        ),
        "layerwise_token_id": layerwise_token_id,
        "prefill_samples_seconds": samples,
        "prefill_median_seconds": statistics.median(samples),
        "token_ids": token_ids,
        "process_seconds": time.perf_counter() - process_started,
        "peak_metal_bytes": int(mx.get_peak_memory()),
        "load": load_report,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
