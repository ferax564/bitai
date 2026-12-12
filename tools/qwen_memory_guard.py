#!/usr/bin/env python3
"""Small cache-budget guard for local Qwen sparse probes."""

from __future__ import annotations

GIB = 1024**3
MIB = 1024**2


def cache_budget_bytes(*mb_values: int) -> int:
    return sum(max(0, int(value)) * MIB for value in mb_values)


def enforce_cache_budget(max_gb: float, *mb_values: int) -> None:
    budget = cache_budget_bytes(*mb_values)
    limit = int(float(max_gb) * GIB)
    if budget > limit:
        raise SystemExit(
            f"configured resident q4 cache budget {budget} bytes exceeds "
            f"{limit} bytes ({max_gb:g} GiB)"
        )


def annotate_rss(doc: dict, max_gb: float) -> None:
    limit = int(float(max_gb) * GIB)
    rss = int(doc.get("max_rss_bytes", 0))
    doc["max_rss_limit_bytes"] = limit
    doc["max_rss_within_limit"] = rss <= limit


def self_test() -> None:
    assert cache_budget_bytes(1, -2, 3) == 4 * MIB
    enforce_cache_budget(1, 512)
    try:
        enforce_cache_budget(1, 1025)
    except SystemExit:
        pass
    else:
        raise AssertionError("oversized cache budget was not rejected")
    doc = {"max_rss_bytes": 2 * GIB}
    annotate_rss(doc, 1)
    assert doc["max_rss_within_limit"] is False
    print("self-test passed")


if __name__ == "__main__":
    self_test()
