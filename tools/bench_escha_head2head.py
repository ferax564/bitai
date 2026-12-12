#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Repeatable BitAi-vs-upstream Escha-W2 benchmark and warm-decode profiler.

Run ONE runtime per process (the 11.2 GiB model must never be resident twice
on an 18 GB Mac):

    # BitAi runtime (.venv-mlx)
    .venv-mlx/bin/python tools/bench_escha_head2head.py bench --runtime bitai \
        --local-dir ~/models/escha-w2 --out /tmp/h2h_bitai.json \
        --logits-dir /tmp/h2h_logits_bitai

    # upstream EschaLabs/escha-mlx (separate venv with escha_mlx installed)
    /tmp/venv-escha-upstream/bin/python tools/bench_escha_head2head.py bench \
        --runtime upstream --local-dir ~/models/escha-w2 \
        --out /tmp/h2h_upstream.json --logits-dir /tmp/h2h_logits_upstream

    # parity between two logit dumps (no model load)
    python tools/bench_escha_head2head.py compare \
        /tmp/h2h_logits_bitai /tmp/h2h_logits_upstream

    # op-level warm decode breakdown (BitAi runtime)
    .venv-mlx/bin/python tools/bench_escha_head2head.py profile \
        --local-dir ~/models/escha-w2 --out /tmp/h2h_profile.json
"""

from __future__ import annotations

import time

PROCESS_START = time.perf_counter()

import argparse
import gc
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

TOOLS = Path(__file__).resolve().parent
WIRED_GB = 0.0  # set from --wired-gb
FRANCE = "The capital of France is"
WIKITEXT = Path("/tmp/wikitext2_test.txt")
QUALITY_PROMPTS = [
    "What is 17*23? Answer directly.",
    "Write a Python function `fib(n)` that returns the n-th Fibonacci number "
    "iteratively. Only output code.",
    "Who wrote 'Pride and Prejudice', and in what year was it first published?",
    "A train leaves at 14:10 and arrives at 17:45. How long is the trip? "
    "Answer in one sentence.",
]


def swap_used_mb() -> float:
    out = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True
    ).stdout
    # "total = 3072.00M  used = 1901.31M  free = ..."
    return float(out.split("used =")[1].split("M")[0])


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


# --------------------------------------------------------------------------
# runtime loading
# --------------------------------------------------------------------------


def load_runtime(name: str, local_dir: str) -> tuple[Any, Any, dict]:
    import mlx.core as mx

    if WIRED_GB:
        # identical for both runtimes: keep weights out of the compressor
        mx.set_wired_limit(int(WIRED_GB * 1e9))
    started = time.perf_counter()
    if name == "bitai":
        sys.path.insert(0, str(TOOLS))
        from escha_mlx_load import load_escha_model
        from mlx_lm.utils import load_tokenizer

        model, config, report = load_escha_model(
            local_dir, progress=False, memory_limit_gib=17.0
        )
        text_config = config.get("text_config", config)
        tokenizer = load_tokenizer(
            local_dir, eos_token_ids=text_config.get("eos_token_id")
        )
        info = {"bitai_load_report_keys": sorted(report)}
    elif name == "upstream":
        from escha_mlx.loader import load

        model, tokenizer = load(local_dir)
        info = {}
    else:
        raise ValueError(name)
    mx.synchronize()
    info["load_s"] = time.perf_counter() - started
    return model, tokenizer, info


def lm_head(model: Any) -> Any:
    head = model.language_model.lm_head
    return getattr(head, "inner", head)  # upstream wraps in LastPositionHead


def prefill(model: Any, ids: list[int], chunk: int) -> tuple[Any, Any]:
    """Fresh-cache chunked prefill; LM head on the final position only."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    backbone = model.language_model.model
    hidden = None
    for start in range(0, len(ids), chunk):
        hidden = backbone(mx.array([ids[start : start + chunk]]), cache=cache)
        mx.eval(hidden, [c.state for c in cache])
    logits = lm_head(model)(hidden[:, -1:, :])
    mx.eval(logits)
    return logits, cache


def decode(
    model: Any, logits: Any, cache: Any, steps: int, keep_logits: bool
) -> tuple[list[int], list[float], list[Any]]:
    import mlx.core as mx
    import numpy as np

    tokens, latencies, dumps = [], [], []
    for index in range(steps):
        if keep_logits:
            dumps.append(np.array(logits[0, -1].astype(mx.float32)))
        token = int(mx.argmax(logits[0, -1]).item())
        tokens.append(token)
        if index + 1 == steps:
            break
        started = time.perf_counter()
        logits = model(mx.array([[token]]), cache=cache)
        mx.eval(logits, [c.state for c in cache])
        latencies.append(time.perf_counter() - started)
    return tokens, latencies, dumps


def build_prompts(tokenizer: Any, lengths: list[int]) -> dict[str, list[int]]:
    prompts = {"france": tokenizer.encode(FRANCE, add_special_tokens=False)}
    ids = tokenizer.encode(WIKITEXT.read_text()[:200_000], add_special_tokens=False)
    for length in lengths:
        prompts[f"wiki{length}"] = ids[:length]
    return prompts


# --------------------------------------------------------------------------
# bench
# --------------------------------------------------------------------------


def run_bench(args: argparse.Namespace) -> dict:
    import mlx.core as mx
    import numpy as np

    swap_before = swap_used_mb()
    import_s = time.perf_counter() - PROCESS_START
    model, tokenizer, info = load_runtime(args.runtime, args.local_dir)
    resident = int(mx.get_active_memory())
    chunk = args.prefill_chunk or (128 if args.runtime == "bitai" else 256)
    prompts = build_prompts(tokenizer, args.lengths)

    # cold: first real request = France prefill + one decode token
    started = time.perf_counter()
    logits, cache = prefill(model, prompts["france"], chunk)
    decode(model, logits, cache, 2, False)
    first_request_s = time.perf_counter() - started
    del logits, cache
    report: dict[str, Any] = {
        "runtime": args.runtime,
        "mlx": mx.__version__,
        "prefill_chunk": chunk,
        "cold": {
            "imports_s": import_s,
            "load_s": info["load_s"],
            "first_request_s": first_request_s,
            "time_to_ready_s": time.perf_counter() - PROCESS_START,
        },
        "resident_metal_bytes": resident,
        "swap_used_before_mb": swap_before,
        "prompts": {},
    }
    print(json.dumps(report["cold"]), flush=True)
    logits_dir = Path(args.logits_dir) if args.logits_dir else None
    if logits_dir:
        logits_dir.mkdir(parents=True, exist_ok=True)

    names = ["france"] + [f"wiki{n}" for n in args.lengths]
    for name in names:
        ids = prompts[name]
        decode_steps = args.decode if name in args.decode_prompts else 0
        entry: dict[str, Any] = {"tokens": len(ids), "runs": []}
        mx.clear_cache()
        mx.reset_peak_memory()
        for run in range(args.warmups + args.runs):
            mx.clear_cache()
            started = time.perf_counter()
            logits, cache = prefill(model, ids, chunk)
            prefill_s = time.perf_counter() - started
            tokens, latencies = [], []
            if decode_steps:
                # 64 greedy tokens = 63 timed decode steps after the prefill
                tokens, latencies, _ = decode(
                    model, logits, cache, decode_steps, False
                )
            del logits, cache
            if run >= args.warmups:
                entry["runs"].append(
                    {
                        "prefill_s": prefill_s,
                        "decode_median_s": median(latencies),
                        "decode_mean_s": (
                            sum(latencies) / len(latencies) if latencies else None
                        ),
                        "tokens": tokens,
                    }
                )
        entry["peak_metal_bytes"] = int(mx.get_peak_memory())
        runs = entry["runs"]
        entry["prefill_tok_s_median"] = len(ids) / median(
            [r["prefill_s"] for r in runs]
        )
        if decode_steps:
            entry["decode_tok_s_median"] = 1.0 / median(
                [r["decode_median_s"] for r in runs]
            )
            entry["decode_tok_s_per_run"] = [1.0 / r["decode_median_s"] for r in runs]
            entry["greedy_tokens"] = runs[0]["tokens"]
            entry["greedy_text"] = tokenizer.decode(runs[0]["tokens"])
            entry["greedy_deterministic"] = all(
                r["tokens"] == runs[0]["tokens"] for r in runs
            )
            if logits_dir:
                logits, cache = prefill(model, ids, chunk)
                tokens, _, dumps = decode(model, logits, cache, decode_steps, True)
                np.save(logits_dir / f"{name}.npy", np.stack(dumps).astype(np.float32))
                (logits_dir / f"{name}.tokens.json").write_text(json.dumps(tokens))
                del logits, cache, dumps
        report["prompts"][name] = entry
        print(
            name,
            json.dumps(
                {k: v for k, v in entry.items() if k not in ("runs", "greedy_tokens")}
            ),
            flush=True,
        )
        gc.collect()

    if args.quality:
        report["quality"] = run_quality(model, tokenizer, chunk, args)
    report["peak_metal_bytes_overall"] = int(mx.get_peak_memory())
    report["swap_used_after_mb"] = swap_used_mb()
    report["swap_delta_mb"] = report["swap_used_after_mb"] - swap_before
    return report


def run_quality(model: Any, tokenizer: Any, chunk: int, args) -> dict:
    import mlx.core as mx
    import numpy as np

    answers = []
    for prompt in QUALITY_PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        logits, cache = prefill(model, ids, chunk)
        out = []
        eos = set(getattr(tokenizer, "eos_token_ids", []) or [])
        for _ in range(args.quality_tokens):
            token = int(mx.argmax(logits[0, -1]).item())
            if token in eos:
                break
            out.append(token)
            logits = model(mx.array([[token]]), cache=cache)
        answers.append({"prompt": prompt, "answer": tokenizer.decode(out)})
        print("QA", json.dumps(answers[-1]), flush=True)
        del logits, cache

    # WikiText-2 test PPL over contiguous windows (each window: fresh cache)
    from mlx_lm.models.cache import make_prompt_cache

    ids = tokenizer.encode(WIKITEXT.read_text()[:200_000], add_special_tokens=False)
    window, nll, count = args.ppl_window, 0.0, 0
    backbone, head = model.language_model.model, lm_head(model)
    for w in range(args.ppl_windows):
        seq = ids[w * window : (w + 1) * window + 1]
        cache = make_prompt_cache(model)
        for start in range(0, window, 128):
            piece = seq[start : start + 128]
            hidden = backbone(mx.array([piece]), cache=cache)
            logits = head(hidden).astype(mx.float32)[0]
            targets = mx.array(seq[start + 1 : start + 1 + len(piece)])
            lse = mx.logsumexp(logits, axis=-1)
            picked = mx.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
            nll += float(mx.sum(lse - picked).item())
            count += len(piece)
            mx.eval([c.state for c in cache])
        del cache
        mx.clear_cache()
    ppl = float(np.exp(nll / count))
    print("PPL", ppl, count, flush=True)
    return {"answers": answers, "wikitext2_ppl": ppl, "ppl_tokens": count}


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------


def run_compare(args: argparse.Namespace) -> dict:
    import numpy as np

    a_dir, b_dir = Path(args.a), Path(args.b)
    result = {}
    for path in sorted(a_dir.glob("*.npy")):
        name = path.stem
        a, b = np.load(path), np.load(b_dir / path.name)
        ta = json.loads((a_dir / f"{name}.tokens.json").read_text())
        tb = json.loads((b_dir / f"{name}.tokens.json").read_text())
        prefix = 0
        while prefix < min(len(ta), len(tb)) and ta[prefix] == tb[prefix]:
            prefix += 1
        # logits at step i depend only on tokens < i: valid while inputs agree
        steps = min(prefix + 1, len(a), len(b))
        diff = np.abs(a[:steps] - b[:steps])
        cos = [
            float(
                np.dot(a[i], b[i]) / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]))
            )
            for i in range(steps)
        ]
        result[name] = {
            "greedy_prefix_match": prefix,
            "greedy_tokens": len(ta),
            "compared_steps": steps,
            "first_step_max_abs": float(diff[0].max()),
            "first_step_cosine": cos[0],
            "max_abs_over_steps": float(diff.max()),
            "min_cosine_over_steps": min(cos),
            "top1_agree_steps": int(
                (a[:steps].argmax(-1) == b[:steps].argmax(-1)).sum()
            ),
        }
        print(name, json.dumps(result[name]))
    return result


# --------------------------------------------------------------------------
# profile (BitAi runtime only: it decomposes BitAi's expert path)
# --------------------------------------------------------------------------


def timed(fn: Callable[[Any], Any], seed: Any, reps: int, trials: int) -> float:
    """Median per-call seconds of `reps` serially-chained calls in one eval.

    Each call consumes a zero-weighted scalar of the previous output, so Metal
    cannot overlap the repetitions; one sync is amortized over `reps` calls.
    """
    import mlx.core as mx

    samples = []
    for _ in range(trials):
        prev = seed
        outs = []
        for _ in range(reps):
            prev = fn(prev)
            outs.append(prev)
        mx.eval(seed)
        started = time.perf_counter()
        mx.eval(outs)
        mx.synchronize()
        samples.append((time.perf_counter() - started) / reps)
    return median(samples)


def chain(x: Any, prev: Any) -> Any:
    """x + 0*prev[0]: a serial dependency costing two tiny kernels."""
    import mlx.core as mx

    if prev is None:
        return x
    first = prev[0] if isinstance(prev, (tuple, list)) else prev
    return x + (first.reshape(-1)[:1] * 0).astype(x.dtype)


def run_profile(args: argparse.Namespace) -> dict:
    import mlx.core as mx

    sys.path.insert(0, str(TOOLS))
    import escha_mlx_kernels as K

    model, tokenizer, info = load_runtime("bitai", args.local_dir)
    ids = tokenizer.encode(FRANCE, add_special_tokens=False)
    lm = model.language_model
    backbone = lm.model
    layers = backbone.layers
    reps, trials = args.reps, args.trials

    # warm prefill + decode to the profiled context position
    logits, cache = prefill(model, ids, 128)
    tokens, latencies, _ = decode(model, logits, cache, args.warm_tokens, False)
    token = tokens[-1]
    wall_s = median(latencies[len(latencies) // 2 :])

    # -- faithful staged forward of one decode step, capturing stage inputs --
    tok = mx.array([[token]])
    h = backbone.embed_tokens(tok)
    captures = []
    for i, layer in enumerate(layers):
        x_attn = layer.input_layernorm(h)
        attn = layer.linear_attn if layer.is_linear else layer.self_attn
        r = attn(x_attn, None, cache[i])
        h_mid = h + r
        mlp = layer.mlp
        x_mlp = layer.post_attention_layernorm(h_mid)
        h = h_mid + mlp(x_mlp)
        mx.eval(h, x_attn, x_mlp, h_mid, cache[i].state)
        captures.append((x_attn, h_mid, x_mlp))
    staged_logits = lm_head(model)(backbone.norm(h))
    mx.eval(staged_logits)

    # reference: same step through the normal model call on a cache copy is
    # not available, so compare against a fresh prefill+decode to that token
    ref_logits, ref_cache = prefill(model, ids, 128)
    ref_tokens, _, _ = decode(model, ref_logits, ref_cache, args.warm_tokens, False)
    ref_step = model(mx.array([[ref_tokens[-1]]]), cache=ref_cache)
    mx.eval(ref_step)
    staged_max_abs = float(
        mx.max(mx.abs(ref_step[0, -1] - staged_logits[0, -1].astype(ref_step.dtype)))
    )
    del ref_cache, ref_logits, ref_step

    zero = mx.zeros((1,), dtype=mx.float32)
    stages: dict[str, float] = {}
    sub: dict[str, float] = {}

    def add(table: dict, key: str, seconds: float) -> None:
        table[key] = table.get(key, 0.0) + seconds

    for i, layer in enumerate(layers):
        x_attn, h_mid, x_mlp = captures[i]
        attn = layer.linear_attn if layer.is_linear else layer.self_attn
        c = cache[i]
        kind = "gdn" if layer.is_linear else "full_attn"

        # 1. attention block (norm + mixer incl. int8 projections + residual)
        add(
            stages,
            "1_attention_total",
            timed(
                lambda p: attn(layer.input_layernorm(chain(x_attn, p)), None, c),
                None, reps, trials,
            ),
        )
        projections = (
            ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
            if layer.is_linear
            else ["q_proj", "k_proj", "v_proj", "o_proj"]
        )
        for pname in projections:
            proj = getattr(attn, pname)
            width = int(getattr(proj, "input_dims", x_attn.shape[-1]))
            x_in = (
                x_attn
                if width == x_attn.shape[-1]
                else mx.zeros((1, 1, width), dtype=x_attn.dtype)
            )
            add(
                sub,
                f"1a_{kind}_int8_proj",
                timed(lambda p, f=proj, x=x_in: f(chain(x, p)), None, reps, trials),
            )

        mlp = layer.mlp
        sw = mlp.switch_mlp

        # 2. router: norm + gate + softmax + top-8 + renorm + slot lookup + gathers
        def router(p):
            xm = layer.post_attention_layernorm(chain(h_mid, p))
            g = mx.softmax(mlp.gate(xm), axis=-1, precise=True)
            inds = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]
            sc = mx.take_along_axis(g, inds, axis=-1)
            sc = sc / sc.sum(axis=-1, keepdims=True)
            sel = inds.reshape(8).astype(mx.uint32)
            if sw.expert_lookup is not None:
                sel = mx.take(sw.expert_lookup, sel, axis=0)
            return (
                sel, sc,
                mx.take(sw.gate_up_rin, sel, axis=0),
                mx.take(sw.gate_up_rout, sel, axis=0),
                mx.take(sw.down_rin, sel, axis=0),
                mx.take(sw.down_rout, sel, axis=0),
            )

        add(stages, "2_router_topk_lookup_gather", timed(router, None, reps, trials))
        sel, scores, g_rin, g_rout, d_rin, d_rout = router(None)
        mx.eval(sel, scores, g_rin, g_rout, d_rin, d_rout)

        hidden = int(sw.input_features)
        gu_feat = int(sw.gate_up_rout.shape[-1])
        inter = gu_feat // 2
        x_bank = mx.broadcast_to(x_mlp.reshape(1, hidden), (8, hidden))
        x_pre = K.t128_scale_metal(
            x_bank.reshape(-1), g_rin.reshape(-1), scale_before=True, mx=mx
        )
        gu_raw = K.packed_indexed_projection_matvec_metal(
            x_pre, sw.gate_up_code, sel, 2, slots=sw.slots,
            in_features=hidden, out_features=gu_feat, mx=mx,
        )
        gu = K.t128_scale_metal(
            gu_raw.reshape(-1), g_rout.reshape(-1), scale_before=False, mx=mx
        ).reshape(8, gu_feat)
        act = K.contiguous_swiglu_mlx(gu)
        d_pre = K.t128_scale_metal(
            act.reshape(-1), d_rin.reshape(-1), scale_before=True, mx=mx
        )
        dn_raw = K.packed_indexed_projection_matvec_metal(
            d_pre, sw.down_code, sel, 3, slots=sw.slots,
            in_features=inter, out_features=hidden, mx=mx,
        )
        mx.eval(x_pre, gu_raw, gu, act, d_pre, dn_raw)

        # 3. the four fused T128 launches
        add(stages, "3_t128_transforms", timed(
            lambda p: K.t128_scale_metal(chain(x_bank.reshape(-1), p),
                                         g_rin.reshape(-1), scale_before=True, mx=mx),
            None, reps, trials))
        add(stages, "3_t128_transforms", timed(
            lambda p: K.t128_scale_metal(chain(gu_raw.reshape(-1), p),
                                         g_rout.reshape(-1), scale_before=False, mx=mx),
            None, reps, trials))
        add(stages, "3_t128_transforms", timed(
            lambda p: K.t128_scale_metal(chain(act.reshape(-1), p),
                                         d_rin.reshape(-1), scale_before=True, mx=mx),
            None, reps, trials))
        add(stages, "3_t128_transforms", timed(
            lambda p: K.t128_scale_metal(chain(dn_raw.reshape(-1), p),
                                         d_rout.reshape(-1), scale_before=False, mx=mx),
            None, reps, trials))
        # 4. K2 gate/up
        add(stages, "4_k2_gate_up", timed(
            lambda p: K.packed_indexed_projection_matvec_metal(
                chain(x_pre, p), sw.gate_up_code, sel, 2, slots=sw.slots,
                in_features=hidden, out_features=gu_feat, mx=mx),
            None, reps, trials))
        # 5. SwiGLU
        add(stages, "5_swiglu", timed(
            lambda p: K.contiguous_swiglu_mlx(chain(gu, p)), None, reps, trials))
        # 6. K3 down + router-weighted sum
        add(stages, "6_k3_down", timed(
            lambda p: K.packed_indexed_projection_matvec_metal(
                chain(d_pre, p), sw.down_code, sel, 3, slots=sw.slots,
                in_features=inter, out_features=hidden, mx=mx),
            None, reps, trials))
        dn = dn_raw.reshape(8, hidden)
        add(stages, "6_weighted_sum", timed(
            lambda p: (chain(dn, p) * scores.reshape(8, 1)).sum(axis=0),
            None, reps, trials))
        # 7a. shared expert (int8 gate/up/down + sigmoid gate) + residual adds
        add(stages, "7_shared_expert", timed(
            lambda p: h_mid + mx.sigmoid(mlp.shared_expert_gate(chain(x_mlp, p)))
            * mlp.shared_expert(x_mlp),
            None, reps, trials))

    # 7b. embedding + final norm + 248K LM head (once per token)
    hidden_out = backbone.norm(h)
    add(stages, "7_embed_norm_lm_head", timed(
        lambda p: backbone.embed_tokens(tok), None, reps, trials))
    add(stages, "7_embed_norm_lm_head", timed(
        lambda p: lm_head(model)(backbone.norm(chain(h, p))), None, reps, trials))
    sub["7b_lm_head_only"] = timed(
        lambda p: lm_head(model)(chain(hidden_out, p)), None, reps, trials)

    # chain() overhead: identity op chained the same way, once per timed call
    chain_cost = timed(lambda p: chain(zero, p), None, reps, trials)
    calls = {
        "1_attention_total": len(layers),
        "2_router_topk_lookup_gather": len(layers),
        "3_t128_transforms": 4 * len(layers),
        "4_k2_gate_up": len(layers),
        "5_swiglu": len(layers),
        "6_k3_down": len(layers),
        "6_weighted_sum": len(layers),
        "7_shared_expert": len(layers),
        "7_embed_norm_lm_head": 1,  # embed has no chain
    }
    corrected = {
        k: max(0.0, v - chain_cost * calls.get(k, 0)) for k, v in stages.items()
    }
    isolated = sum(corrected.values())
    report = {
        "runtime": "bitai",
        "context_tokens": len(ids) + args.warm_tokens,
        "reps": reps,
        "trials": trials,
        "chain_overhead_s_per_call": chain_cost,
        "staged_vs_model_logit_max_abs": staged_max_abs,
        "wall_decode_s": wall_s,
        "wall_decode_tok_s": 1.0 / wall_s,
        "stages_ms": {k: 1e3 * v for k, v in corrected.items()},
        "isolated_sum_ms": 1e3 * isolated,
        "8_dispatch_overhead_ms": 1e3 * (wall_s - isolated),
        "sub_ms": {k: 1e3 * v for k, v in sub.items()},
    }
    report["stages_pct_of_wall"] = {
        k: 100 * v / wall_s for k, v in corrected.items()
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("--runtime", choices=["bitai", "upstream"], required=True)
    bench.add_argument("--local-dir", required=True)
    bench.add_argument("--lengths", type=lambda s: [int(v) for v in s.split(",")],
                       default=[128, 512, 2048])
    bench.add_argument("--decode-prompts", default="france,wiki512,wiki2048")
    bench.add_argument("--decode", type=int, default=64)
    bench.add_argument("--runs", type=int, default=5)
    bench.add_argument("--warmups", type=int, default=1)
    bench.add_argument("--prefill-chunk", type=int, default=0)
    bench.add_argument("--logits-dir")
    bench.add_argument("--quality", action="store_true")
    bench.add_argument("--quality-tokens", type=int, default=96)
    bench.add_argument("--ppl-window", type=int, default=512)
    bench.add_argument("--ppl-windows", type=int, default=4)
    bench.add_argument("--out")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("a")
    cmp_.add_argument("b")
    cmp_.add_argument("--out")
    prof = sub.add_parser("profile")
    prof.add_argument("--local-dir", required=True)
    prof.add_argument("--warm-tokens", type=int, default=16)
    prof.add_argument("--reps", type=int, default=16)
    prof.add_argument("--trials", type=int, default=5)
    prof.add_argument("--out")
    parser.add_argument("--wired-gb", type=float, default=0.0,
                        help="mx.set_wired_limit for either runtime (decimal GB)")
    args = parser.parse_args(argv)
    global WIRED_GB
    WIRED_GB = args.wired_gb

    if args.cmd == "bench":
        args.decode_prompts = set(args.decode_prompts.split(","))
        report = run_bench(args)
    elif args.cmd == "compare":
        report = run_compare(args)
    else:
        report = run_profile(args)
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(encoded + "\n", encoding="utf-8")
    print(encoded if args.cmd != "bench" else json.dumps(
        {k: v for k, v in report.items() if k != "prompts"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
