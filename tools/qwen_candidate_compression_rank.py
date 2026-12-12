#!/usr/bin/env python3
"""Rank gated Qwen expert candidates for future compression experiments."""

from __future__ import annotations

import argparse
import json
import sys


def load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def slot_matrix_summary(slot: dict) -> dict:
    rank128 = []
    rank256 = []
    entropies = []
    block_low = []
    for proj in slot["projections"].values():
        entropies.append(proj["q_code"]["entropy_bits"])
        block_low.append(proj["block16x64"]["low_rms_lt_1e_2_fraction"])
        ranks = {r["rank"]: r["energy_fraction"] for r in proj["lowrank"] if "rank" in r}
        rank128.append(ranks[128])
        rank256.append(ranks[256])
    return {
        "rank128_energy_min": min(rank128),
        "rank128_energy_max": max(rank128),
        "rank256_energy_min": min(rank256),
        "rank256_energy_max": max(rank256),
        "q_code_entropy_min": min(entropies),
        "q_code_entropy_max": max(entropies),
        "block16x64_low_rms_lt_1e_2_max": max(block_low),
    }


def ablation_summaries(paris: dict, tool: dict) -> dict[str, dict]:
    out = {}
    for row in paris.get("ablations", []):
        dropped = row.get("dropped_last_token_expert") or {}
        if "layer" in dropped and "expert" in dropped:
            out[f"{dropped['layer']}:{dropped['expert']}"] = {
                "source": "paris_layer39",
                "token_ids_match": row.get("paris_rank") in (1, 2),
                "score_delta_abs": abs(float(row.get("paris_score_delta", 0.0))),
                "skipped_count": 1,
                "skipped_weight_sum": dropped.get("weight"),
            }
    for row in tool.get("rows", []):
        out[f"{row['layer']}:{row['expert']}"] = {
            "source": "tool_json_route_signal",
            "token_ids_match": row.get("token_ids_match"),
            "score_delta_abs": abs(float(row.get("max_abs_selected_token_score_delta", 0.0))),
            "skipped_count": row.get("skipped_count"),
            "skipped_weight_sum": row.get("skipped_weight_sum"),
            "signal": row.get("signal"),
        }
    return out


def card_summary(card: dict, artifact: str) -> dict:
    decision = card.get("current_decision") or {}
    ladder = card.get("rank_ladder") or []
    decode = card.get("decode_ablation") or {}
    return {
        "artifact": artifact,
        "kind": card.get("kind"),
        "policy": card.get("policy") or decision.get("policy"),
        "compression_approved": bool(card.get("compression_approved") or decision.get("compression_approved")),
        "rank_ladder_count": len(ladder),
        "best_rank_tested": max((row.get("rank", 0) for row in ladder), default=None),
        "min_param_ratio_tested": min((row.get("lowrank_param_ratio", 1.0) for row in ladder), default=None),
        "decode_token_ids_match": decode.get("token_ids_match"),
        "max_abs_selected_token_score_delta": decode.get("max_abs_selected_token_score_delta"),
    }


def build(matrix: dict, paris: dict, tool: dict, candidate_cards: dict[str, tuple[dict, str]] | None = None) -> dict:
    decisions = {row["slot"]: row["decision"] for row in matrix["policy_check"]["rows"]}
    ablations = ablation_summaries(paris, tool)
    candidate_cards = candidate_cards or {}
    rows = []
    for slot in matrix["slots"]:
        slot_id = slot["slot"]
        stats = slot_matrix_summary(slot)
        ablation = ablations.get(slot_id, {})
        row = {
            "slot": slot_id,
            "policy_decision": decisions.get(slot_id, "unknown"),
            "matrix": stats,
            "ablation": ablation,
            "lowrank_priority_score": stats["rank256_energy_max"],
            "skip_priority_score": 1.0 / (1.0 + ablation.get("score_delta_abs", 999.0)),
        }
        if slot_id in candidate_cards:
            card, artifact = candidate_cards[slot_id]
            row["candidate_card"] = card_summary(card, artifact)
        rows.append(row)
    return {
        "kind": "qwen_candidate_compression_rank",
        "compression_approved": False,
        "warning": "Ranking is for next local experiments only; teacher/fidelity gates still decide acceptance.",
        "lowrank_order": sorted(rows, key=lambda r: r["lowrank_priority_score"], reverse=True),
        "skip_or_eviction_order": sorted(rows, key=lambda r: r["skip_priority_score"], reverse=True),
    }


def self_test() -> None:
    slot = {
        "projections": {
            "a": {"q_code": {"entropy_bits": 3.0}, "block16x64": {"low_rms_lt_1e_2_fraction": 0.1}, "lowrank": [{"rank": 128, "energy_fraction": 0.5}, {"rank": 256, "energy_fraction": 0.8}]},
            "b": {"q_code": {"entropy_bits": 3.5}, "block16x64": {"low_rms_lt_1e_2_fraction": 0.2}, "lowrank": [{"rank": 128, "energy_fraction": 0.6}, {"rank": 256, "energy_fraction": 0.9}]},
        }
    }
    s = slot_matrix_summary(slot)
    assert s["rank128_energy_min"] == 0.5 and s["rank256_energy_max"] == 0.9
    c = card_summary({"rank_ladder": [{"rank": 16, "lowrank_param_ratio": 0.1}], "current_decision": {"policy": "x"}}, "card.json")
    assert c["best_rank_tested"] == 16 and c["min_param_ratio_tested"] == 0.1
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--matrix-card", default="docs/plans/qwen3.6-gated-candidate-expert-matrix-card.json")
    p.add_argument("--paris-ablation", default="docs/plans/qwen3.6-answer-paris-layer39-ablation-summary.json")
    p.add_argument("--tool-ablation", default="docs/plans/qwen3.6-tool-json-route-signal-ablation-summary.json")
    p.add_argument("--candidate-card", action="append", default=[])
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    cards = {}
    for artifact in args.candidate_card:
        card = load(artifact)
        slot = card.get("slot")
        if not slot and "layer" in card and "expert" in card:
            slot = f"{card['layer']}:{card['expert']}"
        if slot:
            cards[slot] = (card, artifact)
    doc = build(load(args.matrix_card), load(args.paris_ablation), load(args.tool_ablation), cards)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
