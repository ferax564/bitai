#!/usr/bin/env python3
"""Compare local Qwen source-top8 logits against a golden teacher dump."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_layer3_logits_probe as probe  # noqa: E402
from qwen_rmsnorm_mode_probe import patch_rms_norm  # noqa: E402


EXPECTED_MODEL = "Qwen/Qwen3.6-35B-A3B"
EXPECTED_CASE_COUNT = 10


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_manifest(golden_dir: str) -> dict | None:
    path = os.path.join(golden_dir, "manifest.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_teacher_topk(golden_dir: str) -> list[list[dict]]:
    json_path = os.path.join(golden_dir, "final_logits_top1024.json")
    if os.path.exists(json_path):
        data = json.load(open(json_path, "r", encoding="utf-8"))
        return [row["top_logits"] for row in data["cases"]]

    pair_path = os.path.join(golden_dir, "final_logits_top1024.npy")
    if os.path.exists(pair_path):
        arr = np.load(pair_path)
        if arr.ndim != 3 or arr.shape[2] != 2:
            raise ValueError("final_logits_top1024.npy must have shape [cases, topk, 2] with token_id, score")
        return [
            [{"token_id": int(tok), "score": float(score)} for tok, score in case]
            for case in arr
        ]

    ids_path = os.path.join(golden_dir, "final_logits_top1024_token_ids.npy")
    scores_path = os.path.join(golden_dir, "final_logits_top1024_scores.npy")
    if os.path.exists(ids_path) and os.path.exists(scores_path):
        ids = np.load(ids_path)
        scores = np.load(scores_path)
        if ids.shape != scores.shape:
            raise ValueError("token id and score arrays must have the same shape")
        return [
            [{"token_id": int(tok), "score": float(score)} for tok, score in zip(id_row, score_row)]
            for id_row, score_row in zip(ids, scores)
        ]

    raise FileNotFoundError("golden dir needs final_logits_top1024.json or supported .npy files")


def load_teacher_case_meta(golden_dir: str, count: int) -> list[dict]:
    json_path = os.path.join(golden_dir, "final_logits_top1024.json")
    if not os.path.exists(json_path):
        return [{} for _ in range(count)]
    data = json.load(open(json_path, "r", encoding="utf-8"))
    return [
        {
            "name": row.get("name", ""),
            "prompt_length": row.get("prompt_length"),
        }
        for row in data.get("cases", [])
    ]


def load_prompt_input_ids(golden_dir: str) -> list[list[int]] | None:
    forward_path = os.path.join(golden_dir, "forward_input_ids.json")
    if os.path.exists(forward_path):
        data = json.load(open(forward_path, "r", encoding="utf-8"))
        return [[int(x) for x in row.get("input_ids", [])] for row in data.get("cases", [])]

    ids_path = os.path.join(golden_dir, "input_ids.npy")
    mask_path = os.path.join(golden_dir, "attention_mask.npy")
    if not (os.path.exists(ids_path) and os.path.exists(mask_path)):
        return None
    ids = np.load(ids_path)
    mask = np.load(mask_path).astype(bool)
    if ids.shape != mask.shape:
        raise ValueError("input_ids.npy and attention_mask.npy must have the same shape")
    return [[int(x) for x in row[row_mask].tolist()] for row, row_mask in zip(ids, mask)]


def load_teacher_routes(golden_dir: str) -> np.ndarray | None:
    path = os.path.join(golden_dir, "per_layer_router_top8.npy")
    if not os.path.exists(path):
        return None
    arr = np.load(path)
    if arr.ndim != 4:
        raise ValueError("per_layer_router_top8.npy must have shape [cases, layers, seq, topk]")
    return arr


def load_optional_array(golden_dir: str, name: str, ndim: int) -> np.ndarray | None:
    path = os.path.join(golden_dir, name)
    if not os.path.exists(path):
        return None
    arr = np.load(path)
    if arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    return arr


def missing_required_evidence(
    teacher_routes: np.ndarray | None,
    teacher_weights: np.ndarray | None,
    teacher_hidden: np.ndarray | None,
    teacher_norms: np.ndarray | None,
    teacher_input_ids: list[list[int]] | None,
) -> list[str]:
    missing = []
    if teacher_routes is None:
        missing.append("per_layer_router_top8.npy")
    if teacher_weights is None:
        missing.append("per_layer_router_weights.npy")
    if teacher_hidden is None:
        missing.append("final_hidden_last.npy")
    if teacher_norms is None:
        missing.append("per_layer_last_hidden_norms.npy")
    if teacher_input_ids is None:
        missing.append("forward_input_ids.json or input_ids.npy+attention_mask.npy")
    return missing


def top_ids(rows: list[dict], n: int) -> set[int]:
    return {int(row["token_id"]) for row in rows[:n]}


def top_overlap(a: list[dict], b: list[dict], n: int) -> float:
    denom = max(1, min(n, len(a), len(b)))
    return len(top_ids(a, denom) & top_ids(b, denom)) / denom


def softmax_map(rows: list[dict], ids: set[int]) -> dict[int, float]:
    scores = {int(row["token_id"]): float(row["score"]) for row in rows if int(row["token_id"]) in ids}
    floor = min(scores.values(), default=0.0) - 50.0
    vals = {i: scores.get(i, floor) for i in ids}
    m = max(vals.values(), default=0.0)
    exps = {i: math.exp(v - m) for i, v in vals.items()}
    z = sum(exps.values()) or 1.0
    return {i: v / z for i, v in exps.items()}


def js_divergence(a: list[dict], b: list[dict], n: int) -> float:
    ids = top_ids(a, n) | top_ids(b, n)
    pa = softmax_map(a, ids)
    pb = softmax_map(b, ids)
    m = {i: 0.5 * (pa[i] + pb[i]) for i in ids}

    def kl(p: dict[int, float], q: dict[int, float]) -> float:
        return sum(p[i] * math.log(max(p[i], 1e-30) / max(q[i], 1e-30)) for i in ids)

    return 0.5 * kl(pa, m) + 0.5 * kl(pb, m)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a)) or 1.0
    return float(np.linalg.norm(a - b) / denom)


def hidden_metrics(local: dict, teacher_hidden: np.ndarray | None, case_idx: int) -> dict | None:
    if teacher_hidden is None or "final_hidden" not in local:
        return None
    if case_idx >= teacher_hidden.shape[0]:
        return None
    local_hidden = np.asarray(local["final_hidden"], dtype=np.float32)
    teacher = teacher_hidden[case_idx].astype(np.float32)
    if local_hidden.shape != teacher.shape:
        raise ValueError(f"local hidden shape {local_hidden.shape} != teacher hidden shape {teacher.shape}")
    delta = np.abs(local_hidden - teacher)
    return {
        "rel_l2": rel_l2(teacher, local_hidden),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
    }


def norm_metrics(local: dict, teacher_norms: np.ndarray | None, case_idx: int) -> dict | None:
    if teacher_norms is None or "per_layer_last_hidden_norms" not in local:
        return None
    if case_idx >= teacher_norms.shape[0]:
        return None
    local_norms = np.asarray(local["per_layer_last_hidden_norms"], dtype=np.float32)
    teacher = teacher_norms[case_idx].astype(np.float32)
    n = min(local_norms.shape[0], teacher.shape[0])
    if n == 0:
        return None
    local_norms = local_norms[:n]
    teacher = teacher[:n]
    delta = np.abs(local_norms - teacher)
    rel = delta / np.maximum(np.abs(teacher), 1e-6)
    worst = int(rel.argmax())
    return {
        "compared_count": int(n),
        "local_count": int(len(local["per_layer_last_hidden_norms"])),
        "teacher_count": int(teacher_norms.shape[1]),
        "max_abs": float(delta.max()),
        "max_rel": float(rel.max()),
        "worst_index": worst,
        "teacher_norm": float(teacher[worst]),
        "local_norm": float(local_norms[worst]),
    }


def target_summary(result: dict, target: str) -> dict | None:
    if not target:
        return None
    return result["scored_texts"][0]["tokens"][0]


def teacher_target_summary(tokenizer: Tokenizer, teacher_topk: list[dict], target: str) -> dict | None:
    if not target:
        return None
    token_id = int(tokenizer.encode(target, add_special_tokens=False).ids[0])
    for rank, row in enumerate(teacher_topk, start=1):
        if int(row["token_id"]) == token_id:
            return {
                "token_id": token_id,
                "text": tokenizer.decode([token_id], skip_special_tokens=False),
                "rank": rank,
                "score": float(row["score"]),
                "missing_from_topk": False,
            }
    return {
        "token_id": token_id,
        "text": tokenizer.decode([token_id], skip_special_tokens=False),
        "rank": None,
        "score": None,
        "missing_from_topk": True,
    }


def route_metrics(
    local: dict,
    teacher_routes: np.ndarray | None,
    teacher_weights: np.ndarray | None,
    case_idx: int,
    prompt_len: int | None,
) -> dict | None:
    if teacher_routes is None or prompt_len is None:
        return None
    if case_idx >= teacher_routes.shape[0]:
        return None
    token_idx = int(prompt_len) - 1
    if token_idx < 0 or token_idx >= teacher_routes.shape[2]:
        return None

    overlaps = []
    top1_matches = []
    exact_matches = []
    weight_l1s = []
    weight_max_abs = []
    worst = None
    for layer_doc in local.get("layer_route_summary", []):
        layer = int(layer_doc["layer"])
        if layer >= teacher_routes.shape[1] or "last_token_route" not in layer_doc:
            continue
        teacher = [int(x) for x in teacher_routes[case_idx, layer, token_idx].tolist() if int(x) >= 0]
        local_ids = [int(x) for x in layer_doc["last_token_route"].get("top_experts", [])]
        if not teacher or not local_ids:
            continue
        denom = max(1, min(len(teacher), len(local_ids)))
        overlap = len(set(teacher) & set(local_ids)) / denom
        overlaps.append(overlap)
        top1_matches.append(teacher[0] == local_ids[0])
        exact_matches.append(teacher == local_ids[: len(teacher)])
        if teacher_weights is not None and teacher_weights.shape == teacher_routes.shape:
            teacher_w = [float(w) for e, w in zip(teacher_routes[case_idx, layer, token_idx].tolist(), teacher_weights[case_idx, layer, token_idx].tolist()) if int(e) >= 0]
            local_w = [float(w) for w in layer_doc["last_token_route"].get("weights", [])]
            if len(teacher_w) == len(teacher) and len(local_w) == len(local_ids):
                tw = dict(zip(teacher, teacher_w))
                lw = dict(zip(local_ids, local_w))
                ids = set(tw) | set(lw)
                diffs = [abs(tw.get(i, 0.0) - lw.get(i, 0.0)) for i in ids]
                weight_l1s.append(float(sum(diffs)))
                weight_max_abs.append(float(max(diffs, default=0.0)))
        if worst is None or overlap < worst["overlap"]:
            worst = {"layer": layer, "overlap": overlap, "teacher": teacher, "local": local_ids}

    if not overlaps:
        return None
    row = {
        "mean_overlap": sum(overlaps) / len(overlaps),
        "min_overlap": min(overlaps),
        "top1_match_rate": sum(top1_matches) / len(top1_matches),
        "exact_match_rate": sum(exact_matches) / len(exact_matches),
        "layer_count": len(overlaps),
        "worst_layer": worst,
    }
    if weight_l1s:
        row["mean_weight_l1"] = sum(weight_l1s) / len(weight_l1s)
        row["max_weight_l1"] = max(weight_l1s)
        row["max_weight_abs"] = max(weight_max_abs)
    return row


def run_local(args, prompt: str, target: str) -> dict:
    return probe.run(
        local_dir=args.local_dir,
        pack_dir="",
        prompt=prompt,
        last_tokens=args.last_tokens,
        layers=args.layers,
        router_topk=args.router_topk,
        logits_topk=max(args.logits_topk, 256),
        chunk_rows=args.chunk_rows,
        source_top8=True,
        source_prompt_cache_k=0,
        source_prompt_cache_layers="",
        trace_logit_lens_layers="",
        trace_logit_lens_stages=False,
        trace_moe_contrib_layer=-1,
        source_drop_last_token_expert="",
        score_texts_arg=[target] if target else [],
        compare_embed_head=False,
        compare_normalized_head=False,
        include_hidden_vector=True,
        include_layer_norms=True,
    )


def compare_case(
    args,
    case_idx: int,
    prompt_row: dict,
    teacher_topk: list[dict],
    teacher_meta: dict,
    teacher_routes: np.ndarray | None,
    teacher_weights: np.ndarray | None,
    teacher_hidden: np.ndarray | None,
    teacher_norms: np.ndarray | None,
    teacher_input_ids: list[int] | None,
    tokenizer: Tokenizer,
) -> dict:
    local = run_local(args, prompt_row["prompt"], prompt_row.get("target", ""))
    local_top = local["top_logits"]
    local_target = target_summary(local, prompt_row.get("target", ""))
    teacher_target = teacher_target_summary(tokenizer, teacher_topk, prompt_row.get("target", ""))
    teacher_target_rank = (
        int(teacher_target["rank"])
        if teacher_target is not None and teacher_target.get("rank") is not None
        else prompt_row.get("teacher_target_rank")
    )
    target_rank_delta = None
    if teacher_target_rank is not None and local_target is not None:
        target_rank_delta = local_target["rank"] - int(teacher_target_rank)
    routes = route_metrics(local, teacher_routes, teacher_weights, case_idx, teacher_meta.get("prompt_length"))
    hidden = hidden_metrics(local, teacher_hidden, case_idx)
    norms = norm_metrics(local, teacher_norms, case_idx)
    local_input_ids = [int(x) for x in tokenizer.encode(prompt_row["prompt"]).ids]
    input_ids_match = None if teacher_input_ids is None else local_input_ids == teacher_input_ids
    row = {
        "name": prompt_row.get("name", ""),
        "kind": prompt_row.get("kind", ""),
        "target": prompt_row.get("target", ""),
        "input_ids_match": input_ids_match,
        "local_input_length": len(local_input_ids),
        "teacher_input_length": len(teacher_input_ids) if teacher_input_ids is not None else None,
        "teacher_top_token_id": int(teacher_topk[0]["token_id"]),
        "local_top_token_id": int(local_top[0]["token_id"]),
        "top_match": int(teacher_topk[0]["token_id"]) == int(local_top[0]["token_id"]),
        "top20_overlap": top_overlap(teacher_topk, local_top, 20),
        "top256_js": js_divergence(teacher_topk, local_top, 256),
        "local_target": local_target,
        "teacher_target": teacher_target,
        "teacher_target_rank": teacher_target_rank,
        "target_rank_delta": target_rank_delta,
        "route_metrics": routes,
        "hidden_metrics": hidden,
        "norm_metrics": norms,
    }
    row["pass"] = (
        row["top_match"]
        and row["top20_overlap"] >= args.min_top20_overlap
        and row["top256_js"] <= args.max_top256_js
        and (
            not prompt_row.get("target", "")
            or (target_rank_delta is not None and abs(target_rank_delta) <= args.max_target_rank_delta)
        )
        and input_ids_match is not False
        and (
            routes is None
            or (
                routes["min_overlap"] >= args.min_route_overlap
                and routes["top1_match_rate"] >= args.min_route_top1_match_rate
            )
        )
        and (hidden is None or hidden["rel_l2"] <= args.max_hidden_rel_l2)
        and (norms is None or norms["max_rel"] <= args.max_layer_norm_relerr)
    )
    return row


def self_test() -> None:
    a = [{"token_id": 1, "score": 3.0}, {"token_id": 2, "score": 2.0}]
    b = [{"token_id": 1, "score": 2.5}, {"token_id": 3, "score": 2.0}]
    assert top_overlap(a, b, 2) == 0.5
    assert js_divergence(a, a, 2) < 1e-12
    assert js_divergence(a, b, 2) >= 0.0
    assert missing_required_evidence(None, None, None, None, None) == [
        "per_layer_router_top8.npy",
        "per_layer_router_weights.npy",
        "final_hidden_last.npy",
        "per_layer_last_hidden_norms.npy",
        "forward_input_ids.json or input_ids.npy+attention_mask.npy",
    ]
    assert missing_required_evidence(np.zeros((1, 1, 1, 1)), np.zeros((1, 1, 1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), [[1]]) == []
    local = {
        "layer_route_summary": [
            {"layer": 0, "last_token_route": {"top_experts": [1, 2, 3]}},
            {"layer": 1, "last_token_route": {"top_experts": [4, 5, 6]}},
        ]
    }
    routes = np.array([[[[1, 2, 9], [1, 2, 3]], [[4, 5, 6], [4, 6, 7]]]], dtype=np.int64)
    weights = np.array([[[[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]], [[0.5, 0.3, 0.2], [0.5, 0.25, 0.25]]]], dtype=np.float32)
    local["layer_route_summary"][0]["last_token_route"]["weights"] = [0.6, 0.3, 0.1]
    local["layer_route_summary"][1]["last_token_route"]["weights"] = [0.5, 0.3, 0.2]
    metrics = route_metrics(local, routes, weights, 0, 2)
    assert metrics is not None
    assert metrics["layer_count"] == 2
    assert metrics["min_overlap"] == 2 / 3
    assert metrics["max_weight_l1"] > 0.0
    hm = hidden_metrics({"final_hidden": [1.0, 2.0]}, np.array([[1.0, 2.0]], dtype=np.float32), 0)
    assert hm is not None and hm["rel_l2"] == 0.0
    nm = norm_metrics({"per_layer_last_hidden_norms": [2.0, 4.0]}, np.array([[2.0, 5.0]], dtype=np.float32), 0)
    assert nm is not None and nm["worst_index"] == 1
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        assert load_manifest(d) is None
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"model": EXPECTED_MODEL}, f)
        assert load_manifest(d)["model"] == EXPECTED_MODEL
        np.save(os.path.join(d, "input_ids.npy"), np.array([[0, 7, 8], [9, 0, 0]], dtype=np.int64))
        np.save(os.path.join(d, "attention_mask.npy"), np.array([[0, 1, 1], [1, 0, 0]], dtype=np.int64))
        assert load_prompt_input_ids(d) == [[7, 8], [9]]
        with open(os.path.join(d, "forward_input_ids.json"), "w", encoding="utf-8") as f:
            json.dump({"cases": [{"input_ids": [1, 2]}]}, f)
        assert load_prompt_input_ids(d) == [[1, 2]]
    tokenizer = Tokenizer.from_str('{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"hello":0},"unk_token":"hello"}}')
    target = teacher_target_summary(tokenizer, [{"token_id": 0, "score": 4.0}], "hello")
    assert target is not None and target["rank"] == 1
    patch_rms_norm("plain")
    patch_rms_norm("hf-offset")
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--golden-dir")
    p.add_argument("--prompts", default="")
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="hf-offset")
    p.add_argument("--min-top20-overlap", type=float, default=0.9)
    p.add_argument("--max-top256-js", type=float, default=0.05)
    p.add_argument("--max-target-rank-delta", type=int, default=20)
    p.add_argument("--max-hidden-rel-l2", type=float, default=1e-3)
    p.add_argument("--max-layer-norm-relerr", type=float, default=1e-3)
    p.add_argument("--min-route-overlap", type=float, default=0.95)
    p.add_argument("--min-route-top1-match-rate", type=float, default=0.95)
    p.add_argument("--out")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--allow-incomplete-golden", action="store_true", help="Allow logits-only debugging without hidden/router/input-id evidence.")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir or not args.golden_dir:
        p.error("--local-dir and --golden-dir are required unless --self-test is used")
    patch_rms_norm(args.rmsnorm_mode)

    prompt_path = args.prompts or os.path.join(args.golden_dir, "prompts.jsonl")
    manifest = load_manifest(args.golden_dir)
    manifest_model = manifest.get("model") if manifest else None
    manifest_model_ok = manifest_model == EXPECTED_MODEL
    if not manifest_model_ok and not args.allow_incomplete_golden:
        raise ValueError(f"golden manifest model must be {EXPECTED_MODEL}, got {manifest_model}")
    prompts = load_jsonl(prompt_path)
    teacher = load_teacher_topk(args.golden_dir)
    teacher_meta = load_teacher_case_meta(args.golden_dir, len(teacher))
    teacher_routes = load_teacher_routes(args.golden_dir)
    teacher_weights = load_optional_array(args.golden_dir, "per_layer_router_weights.npy", 4)
    teacher_hidden = load_optional_array(args.golden_dir, "final_hidden_last.npy", 2)
    teacher_norms = load_optional_array(args.golden_dir, "per_layer_last_hidden_norms.npy", 2)
    teacher_input_ids = load_prompt_input_ids(args.golden_dir)
    missing = missing_required_evidence(teacher_routes, teacher_weights, teacher_hidden, teacher_norms, teacher_input_ids)
    if missing and not args.allow_incomplete_golden:
        raise FileNotFoundError("golden dump is missing required evidence: " + ", ".join(missing))
    tokenizer = Tokenizer.from_file(os.path.join(args.local_dir, "tokenizer.json"))
    if len(prompts) != len(teacher):
        raise ValueError(f"prompt count {len(prompts)} != teacher count {len(teacher)}")
    if len(teacher_meta) != len(teacher):
        raise ValueError(f"teacher metadata count {len(teacher_meta)} != teacher count {len(teacher)}")

    if teacher_input_ids is not None and len(teacher_input_ids) != len(teacher):
        raise ValueError(f"teacher input-id count {len(teacher_input_ids)} != teacher count {len(teacher)}")

    rows = [
        compare_case(
            args,
            idx,
            prompt,
            topk,
            meta,
            teacher_routes,
            teacher_weights,
            teacher_hidden,
            teacher_norms,
            teacher_input_ids[idx] if teacher_input_ids is not None else None,
            tokenizer,
        )
        for idx, (prompt, topk, meta) in enumerate(zip(prompts, teacher, teacher_meta))
    ]
    doc = {
        "kind": "qwen_source_to_golden_compare",
        "local_dir": args.local_dir,
        "golden_dir": args.golden_dir,
        "golden_manifest_model": manifest_model,
        "golden_manifest_model_ok": manifest_model_ok,
        "case_count": len(rows),
        "expected_case_count": EXPECTED_CASE_COUNT,
        "case_count_ok": len(rows) == EXPECTED_CASE_COUNT,
        "rmsnorm_mode": args.rmsnorm_mode,
        "prompts": prompt_path,
        "teacher_routes": os.path.join(args.golden_dir, "per_layer_router_top8.npy") if teacher_routes is not None else None,
        "teacher_route_weights": os.path.join(args.golden_dir, "per_layer_router_weights.npy") if teacher_weights is not None else None,
        "teacher_hidden": os.path.join(args.golden_dir, "final_hidden_last.npy") if teacher_hidden is not None else None,
        "teacher_norms": os.path.join(args.golden_dir, "per_layer_last_hidden_norms.npy") if teacher_norms is not None else None,
        "teacher_input_ids": os.path.join(args.golden_dir, "forward_input_ids.json") if teacher_input_ids is not None else None,
        "allow_incomplete_golden": args.allow_incomplete_golden,
        "missing_required_evidence": missing,
        "pass": len(rows) == EXPECTED_CASE_COUNT and all(row["pass"] for row in rows),
        "thresholds": {
            "min_top20_overlap": args.min_top20_overlap,
            "max_top256_js": args.max_top256_js,
            "max_target_rank_delta": args.max_target_rank_delta,
            "max_hidden_rel_l2": args.max_hidden_rel_l2,
            "max_layer_norm_relerr": args.max_layer_norm_relerr,
            "min_route_overlap": args.min_route_overlap,
            "min_route_top1_match_rate": args.min_route_top1_match_rate,
        },
        "cases": rows,
    }
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 1 if args.enforce and not doc["pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
