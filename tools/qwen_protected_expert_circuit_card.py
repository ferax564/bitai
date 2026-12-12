#!/usr/bin/env python3
"""Reduce protected Qwen expert artifacts into one prompt-local circuit card."""

from __future__ import annotations

import argparse
import json
import sys


DEFAULTS = {
    "circuit": "docs/plans/qwen3.6-france-e181-circuit-summary.json",
    "layer31": "docs/plans/qwen3.6-france-e181-layer31-moe-margin-ledger.json",
    "rescue": "docs/plans/qwen3.6-france-layer31-e8-rescue-ablation-summary.json",
    "matrix": "docs/plans/qwen3.6-protected-expert-matrix-card.json",
}


def load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_by_name(doc: dict, name: str) -> dict:
    for row in doc["runs"]:
        if row["name"] == name:
            return row
    raise KeyError(name)


def expert_row(doc: dict, run: str, expert: int) -> dict:
    for row in doc["expert_rows"]:
        if row["run"] == run and row["expert"] == expert:
            return row
    raise KeyError((run, expert))


def matrix_summary(matrix: dict, slot: str) -> dict:
    row = next(s for s in matrix["slots"] if s["slot"] == slot)
    entropies = []
    zeros = []
    rank128 = []
    rank256 = []
    block_low = []
    for proj in row["projections"].values():
        entropies.append(proj["q_code"]["entropy_bits"])
        zeros.append(proj["q_code"]["zero_code_fraction"])
        block_low.append(proj["block16x64"]["low_rms_lt_1e_2_fraction"])
        ranks = {r["rank"]: r for r in proj["lowrank"] if "rank" in r}
        rank128.append(ranks[128]["energy_fraction"])
        rank256.append(ranks[256]["energy_fraction"])
    return {
        "q4_payload_bytes": row["q4_payload_bytes"],
        "router_row_norm_rank_desc": row["router"]["row_norm_rank_desc"],
        "router_row_norm_percentile": row["router"]["row_norm_percentile"],
        "q_code_entropy_bits_range": [min(entropies), max(entropies)],
        "zero_code_fraction_range": [min(zeros), max(zeros)],
        "block16x64_low_rms_lt_1e_2_range": [min(block_low), max(block_low)],
        "rank128_energy_range": [min(rank128), max(rank128)],
        "rank256_energy_range": [min(rank256), max(rank256)],
    }


def build(paths: dict[str, str]) -> dict:
    circuit = load(paths["circuit"])
    layer31 = load(paths["layer31"])
    rescue = load(paths["rescue"])
    matrix = load(paths["matrix"])
    baseline = run_by_name(rescue, "baseline")
    drop22 = run_by_name(rescue, "drop_22_181")
    drop31 = run_by_name(rescue, "drop_31_8")
    combo = run_by_name(rescue, "drop_22_181_plus_31_8")
    e8_base = expert_row(layer31, "baseline", 8)
    e8_drop = expert_row(layer31, "drop", 8)
    return {
        "kind": "qwen_protected_expert_circuit_card",
        "context": circuit["context"],
        "artifacts": paths,
        "baseline_next_token": baseline["top1"],
        "tracked_margin": "iconic_minus_rich",
        "cards": [
            {
                "slot": "22:181",
                "role": "upstream France adjective iconic feature",
                "route": circuit["route_on_last_token"],
                "direct_contribution_projection": circuit["direct_contribution_projection"],
                "drop_effect": {
                    "top1_when_dropped": drop22["top1"],
                    "iconic_minus_rich_after_drop": drop22["iconic_minus_rich"],
                    "margin_delta_vs_baseline": drop22["margin_delta_vs_baseline"],
                    "closed_loop_effect": circuit["closed_loop_effect"],
                },
                "matrix": matrix_summary(matrix, "22:181"),
                "interpretation": "Small direct iconic-over-rich projection becomes decisive through downstream recurrence/MoE amplification; keep exact when selected.",
            },
            {
                "slot": "31:8",
                "role": "downstream rich-leaning counter-feature on this prompt",
                "route": {
                    "rank": e8_base["rank"],
                    "weight": e8_base["weight"],
                    "contrib_norm": e8_base["contrib_norm"],
                    "direct_iconic_minus_rich": e8_base["direct_iconic_minus_rich"],
                    "remove_this_expert_margin_delta": e8_base["remove_this_expert_margin_delta"],
                },
                "upstream_drop_route": {
                    "rank": e8_drop["rank"],
                    "weight": e8_drop["weight"],
                    "contrib_norm": e8_drop["contrib_norm"],
                    "direct_iconic_minus_rich": e8_drop["direct_iconic_minus_rich"],
                    "remove_this_expert_margin_delta": e8_drop["remove_this_expert_margin_delta"],
                },
                "drop_effect": {
                    "drop_31_8_iconic_minus_rich": drop31["iconic_minus_rich"],
                    "drop_31_8_top1": drop31["top1"],
                    "drop_22_181_plus_31_8_iconic_minus_rich": combo["iconic_minus_rich"],
                    "drop_22_181_plus_31_8_top1": combo["top1"],
                },
                "layer31_moe_effect": layer31["drop_minus_baseline"],
                "matrix": matrix_summary(matrix, "31:8"),
                "interpretation": "Dropping this prompt-local rich-leaning route rescues iconic here, but cross-prompt route presence and dense matrix stats block global pruning.",
            },
        ],
        "warning": "Local-source interpretability card only; compression and teacher gates remain closed.",
    }


def self_test() -> None:
    doc = {"runs": [{"name": "a", "x": 1}]}
    assert run_by_name(doc, "a")["x"] == 1
    rows = {"expert_rows": [{"run": "r", "expert": 2, "x": 3}]}
    assert expert_row(rows, "r", 2)["x"] == 3
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    for key, default in DEFAULTS.items():
        p.add_argument(f"--{key}", default=default)
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    paths = {key: getattr(args, key) for key in DEFAULTS}
    text = json.dumps(build(paths), indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
