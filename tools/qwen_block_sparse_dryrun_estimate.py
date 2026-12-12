#!/usr/bin/env python3
"""Estimate future block-sparse storage from existing Qwen matrix cards."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys


def load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def projection_estimate(slot: dict, candidate: dict) -> dict:
    proj = candidate["projection"]
    pdata = slot["projections"][proj]
    block = pdata["block16x64"]
    blocks = int(block["blocks"])
    low = float(candidate["block16x64_low_rms_lt_1e_2_fraction"])
    dropped = round(blocks * low)
    kept = blocks - dropped
    rows = int(pdata["dequant_weight"]["shape"][0])
    block_rows = int(block["block_rows"])
    row_ptr_bytes = (rows // block_rows + 1) * 4
    # ponytail: dry-run storage model; replace with real kernel layout after teacher-gated fidelity works.
    estimated_bsr = kept * 516 + row_ptr_bytes
    dense_projection = int(slot["q4_payload_bytes"]) // 3
    return {
        "slot": slot["slot"],
        "projection": proj,
        "probe_priority": candidate["probe_priority"],
        "blocks16x64": blocks,
        "low_rms_lt_1e_2_fraction": low,
        "estimated_dropped_blocks": dropped,
        "estimated_kept_blocks": kept,
        "dense_q4_projection_payload_bytes": dense_projection,
        "estimated_bsr16x64_payload_bytes": estimated_bsr,
        "estimated_payload_ratio_vs_dense_projection": estimated_bsr / dense_projection,
        "estimated_payload_savings_fraction": 1.0 - estimated_bsr / dense_projection,
    }


def totals(rows: list[dict]) -> dict:
    dense = sum(row["dense_q4_projection_payload_bytes"] for row in rows)
    bsr = sum(row["estimated_bsr16x64_payload_bytes"] for row in rows)
    return {
        "candidate_count": len(rows),
        "high_priority_count": sum(1 for row in rows if row["probe_priority"] == "high"),
        "dense_projection_payload_bytes": dense,
        "estimated_bsr16x64_payload_bytes": bsr,
        "estimated_dropped_blocks": sum(row["estimated_dropped_blocks"] for row in rows),
        "estimated_kept_blocks": sum(row["estimated_kept_blocks"] for row in rows),
        "estimated_payload_ratio_vs_dense_projection": bsr / dense,
        "estimated_payload_savings_fraction": 1.0 - bsr / dense,
    }


def build(probe_plan: dict, matrix_card: dict, probe_plan_path: str, matrix_card_path: str, date: str) -> dict:
    slots = {row["slot"]: row for row in matrix_card["slots"]}
    rows = [
        projection_estimate(slots[probe["slot"]], candidate)
        for probe in probe_plan["rows"]
        for candidate in probe["projection_candidates"]
    ]
    high = [row for row in rows if row["probe_priority"] == "high"]
    return {
        "kind": "qwen_block_sparse_dryrun_estimate",
        "date": date,
        "inputs": {
            "probe_plan": probe_plan_path,
            "matrix_card": matrix_card_path,
        },
        "scope": "Descriptive storage estimate for future teacher-gated block-sparse probes only. This is not runtime compression evidence.",
        "compression_approved": False,
        "accepted_block_sparse_replacement_allowed": False,
        "exact_runtime_only_now": True,
        "assumptions": {
            "block_shape": "16x64",
            "candidate_drop_rule": "count blocks with block RMS < 1e-2 as hypothetical dropped/approximated blocks",
            "estimated_kept_block_bytes": 516,
            "estimated_kept_block_bytes_breakdown": "512 q4 packed data + 2 byte col index + 2 byte scale",
            "row_ptr_bytes": "4 bytes per BSR block row plus one sentinel",
            "dense_projection_payload_bytes_source": "slot q4_payload_bytes / 3 from matrix card",
            "known_limit": "low-RMS blocks are not exact zero blocks; fidelity and wall-clock speed remain untested until official teacher gate opens",
        },
        "rows": rows,
        "totals": totals(rows),
        "high_priority_totals": totals(high),
        "current_decision": "Do not replace these projections now. Keep exact q4 experts; use this only to size future teacher-gated block-sparse probes.",
    }


def self_test() -> None:
    card = {
        "slots": [{
            "slot": "1:2",
            "q4_payload_bytes": 3000,
            "projections": {
                "down_proj": {
                    "dequant_weight": {"shape": [32, 64]},
                    "block16x64": {"blocks": 4, "block_rows": 16},
                }
            },
        }]
    }
    plan = {"rows": [{"slot": "1:2", "projection_candidates": [{"projection": "down_proj", "probe_priority": "high", "block16x64_low_rms_lt_1e_2_fraction": 0.5}]}]}
    doc = build(plan, card, "plan.json", "card.json", "2026-07-03")
    row = doc["rows"][0]
    assert row["estimated_dropped_blocks"] == 2
    assert row["estimated_kept_blocks"] == 2
    assert row["estimated_bsr16x64_payload_bytes"] == 1044
    assert doc["high_priority_totals"]["candidate_count"] == 1
    assert doc["compression_approved"] is False
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--probe-plan", default="docs/plans/qwen3.6-block-sparse-probe-plan.json")
    p.add_argument("--matrix-card", default="docs/plans/qwen3.6-last-token-missing-top5-matrix-card.json")
    p.add_argument("--date", default=dt.date.today().isoformat())
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = build(load(args.probe_plan), load(args.matrix_card), args.probe_plan, args.matrix_card, args.date)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
