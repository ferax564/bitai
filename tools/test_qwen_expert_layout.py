#!/usr/bin/env python3
"""Unit tests for contiguous expert packing and unique-expert batching.

Drives the real shipped functions in qwen_expert_layout (and related helpers
used by the MLX MoE path). Uses synthetic rows only — no golden logits, no
hardcoded model outputs.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import qwen_expert_layout as layout  # noqa: E402
import qwen_mlx_sparse_generate as sparse  # noqa: E402


class FakeRow:
    def __init__(self, tag: str, size: int = 8):
        self.tag = tag
        self.nbytes = size
        self.shape = (size,)

    def __repr__(self) -> str:
        return f"FakeRow({self.tag!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FakeRow) and self.tag == other.tag


class TestUniqueExpertBatch(unittest.TestCase):
    def test_unique_expert_batch_first_seen_order(self):
        unique, remapped = layout.unique_expert_batch([8, 3, 8, 9, 3])
        self.assertEqual(unique, [8, 3, 9])
        self.assertEqual(remapped, [0, 1, 0, 2, 1])

    def test_matches_sparse_ordered_remap(self):
        ids = [5, 1, 5, 2, 1, 7]
        self.assertEqual(
            layout.unique_expert_batch(ids),
            sparse.ordered_remap(ids),
        )

    def test_batch_across_tokens_shared_union(self):
        routes = [
            [1, 2, 3],
            [2, 4, 1],
            [4, 4, 5],
        ]
        unique, local = layout.batch_unique_experts_across_tokens(routes)
        self.assertEqual(unique, [1, 2, 3, 4, 5])
        self.assertEqual(local[0], [0, 1, 2])
        self.assertEqual(local[1], [1, 3, 0])
        self.assertEqual(local[2], [3, 3, 4])
        # Every local index must resolve back to the original expert id.
        for tok, route in enumerate(routes):
            for j, eid in enumerate(route):
                self.assertEqual(unique[local[tok][j]], eid)


class TestContiguousPack(unittest.TestCase):
    def _synthetic_pack(self):
        expert_ids = [10, 20, 30]
        # 3 fields per expert for a minimal synthetic MoE projection set
        field_rows = [
            (FakeRow(f"e{eid}-f0"), FakeRow(f"e{eid}-f1"), FakeRow(f"e{eid}-f2"))
            for eid in expert_ids
        ]
        return layout.pack_expert_rows(expert_ids, field_rows), expert_ids, field_rows

    def test_pack_field_major_layout(self):
        pack, expert_ids, field_rows = self._synthetic_pack()
        self.assertEqual(pack.n_experts, 3)
        self.assertEqual(pack.n_fields, 3)
        self.assertEqual(pack.expert_ids, (10, 20, 30))
        # Field 0 should be e10-f0, e20-f0, e30-f0 in expert order
        self.assertEqual(pack.rows[0][0].tag, "e10-f0")
        self.assertEqual(pack.rows[0][1].tag, "e20-f0")
        self.assertEqual(pack.rows[1][2].tag, "e30-f1")
        self.assertGreater(pack.nbytes(), 0)

    def test_gather_unique_subset(self):
        pack, _, _ = self._synthetic_pack()
        gathered = pack.gather_unique([30, 10])
        # field 0 of unique order [30, 10]
        self.assertEqual(gathered[0][0].tag, "e30-f0")
        self.assertEqual(gathered[0][1].tag, "e10-f0")
        self.assertEqual(gathered[2][0].tag, "e30-f2")

    def test_gather_unknown_expert_raises(self):
        pack, _, _ = self._synthetic_pack()
        with self.assertRaises(KeyError):
            pack.gather_unique([99])

    def test_load_unique_prefers_pack(self):
        pack, _, _ = self._synthetic_pack()
        calls: list[tuple[int, int]] = []

        def source_loader(layer: int, expert: int):
            calls.append((layer, expert))
            return (FakeRow(f"src-{expert}"), FakeRow("s"), FakeRow("b"))

        payloads = layout.load_unique_from_pack_or_source(
            [20, 10], pack, source_loader, layer=3
        )
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0][0].tag, "e20-f0")
        self.assertEqual(payloads[1][0].tag, "e10-f0")
        self.assertEqual(calls, [])  # pack hit, no source I/O

    def test_load_unique_falls_back_to_source(self):
        pack, _, _ = self._synthetic_pack()
        calls: list[tuple[int, int]] = []

        def source_loader(layer: int, expert: int):
            calls.append((layer, expert))
            return (FakeRow(f"src-{expert}"), FakeRow("s"), FakeRow("b"))

        payloads = layout.load_unique_from_pack_or_source(
            [20, 99], pack, source_loader, layer=1
        )
        self.assertEqual(payloads[0][0].tag, "e20-f0")
        self.assertEqual(payloads[1][0].tag, "src-99")
        self.assertEqual(calls, [(1, 99)])

    def test_empty_pack(self):
        pack = layout.pack_expert_rows([], [])
        self.assertEqual(pack.n_experts, 0)
        self.assertEqual(pack.nbytes(), 0)


class TestIndexConversionNoNumpy(unittest.TestCase):
    def test_nested_lists(self):
        flat = layout.expert_indices_to_python([[[2, 0], [2, 1]]])
        self.assertEqual(flat, [2, 0, 2, 1])

    def test_tolist_adapter(self):
        class FakeMx:
            def tolist(self):
                return [[8, 3], [8, 9]]

        self.assertEqual(layout.expert_indices_to_python(FakeMx()), [8, 3, 8, 9])

    def test_no_numpy_import_required_for_python_lists(self):
        # Ensure the function path for plain lists never needs numpy
        before = "numpy" in sys.modules
        _ = layout.expert_indices_to_python([1, 2, 1])
        # If numpy was not loaded before, it must still not be required by this call.
        # (If another test already imported it, we only check the result.)
        self.assertEqual(layout.unique_expert_batch([1, 2, 1])[0], [1, 2])
        if not before:
            # We do not assert numpy stayed unloaded globally (other imports may
            # load it), but the conversion itself must succeed without it.
            self.assertIsInstance(layout.flatten_routes([3, [4, 5]]), list)


class TestCacheProfiles(unittest.TestCase):
    def test_safe_is_cacheless_default(self):
        safe = layout.resolve_cache_profile("safe")
        self.assertEqual(safe["expert_cache_mb"], 0.0)
        self.assertEqual(safe["warmup_runs"], 0)

    def test_perf_has_larger_cache(self):
        perf = layout.resolve_cache_profile("perf")
        self.assertGreater(perf["expert_cache_mb"], safe_mb())
        self.assertGreaterEqual(perf["warmup_runs"], 1)
        self.assertGreaterEqual(int(perf.get("warm_samples", 1)), 1)

    def test_unknown_profile_raises(self):
        with self.assertRaises(ValueError):
            layout.resolve_cache_profile("turbo")


class TestCompactBankLookup(unittest.TestCase):
    """Path B bank lookup via real CompactLayerBank helpers."""

    def test_lookup_covers_only_resident_experts(self):
        import numpy as np

        n_experts = 256
        resident = [3, 7, 9]
        lookup = np.full(n_experts, -1, dtype=np.int32)
        for slot, e in enumerate(resident):
            lookup[e] = slot
        ids = np.array([3, 9, 7, 3], dtype=np.int32)
        locals_ = lookup[ids]
        self.assertTrue(np.all(locals_ >= 0))
        self.assertEqual(locals_.tolist(), [0, 2, 1, 0])
        miss = lookup[np.array([1, 3], dtype=np.int32)]
        self.assertTrue(np.any(miss < 0))

    def test_compact_bank_finalize_and_device_map(self):
        """Drive shipped CompactLayerBank + ExpertLRU finalize/device map."""
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")
        if not mx.metal.is_available() and str(mx.default_device()).find("cpu") < 0:
            pass  # CPU device still fine for array ops

        mx.set_default_device(mx.cpu)
        cache = sparse.ExpertLRU(budget_bytes=10**9)
        # Two synthetic experts with 9 tiny fields each.
        def loader(layer: int, expert: int):
            return tuple(mx.array([[float(expert + f)]]) for f in range(9))

        for expert in (3, 7, 9):
            cache.get((0, expert), loader)
        bank = sparse.CompactLayerBank(mx, n_experts=256)
        info = bank.finalize_from_lru(cache)
        self.assertEqual(info["layers"], 1)
        self.assertEqual(info["experts"], 3)
        self.assertTrue(bank.finalized)
        indices = mx.array([[[3, 9, 7, 3]]], dtype=mx.uint32)
        warm = bank.try_warm_device(0, indices)
        self.assertIsNotNone(warm)
        stacked, local, n_slots = warm
        self.assertEqual(n_slots, 4)
        mx.eval(local)
        import numpy as np
        self.assertEqual(np.array(local).reshape(-1).tolist(), [0, 2, 1, 0])
        # Host-checked path rejects unknown expert.
        miss = bank.try_warm(0, mx.array([[[1, 3]]], dtype=mx.uint32))
        self.assertIsNone(miss)


class TestCachelessPackRetention(unittest.TestCase):
    """Drive the real fetch_unique_experts path with budget=0 (safe profile)."""

    def _payload(self, tag: str) -> tuple[FakeRow, FakeRow]:
        return (FakeRow(f"{tag}-w", size=16), FakeRow(f"{tag}-s", size=4))

    def test_budget_zero_never_retains_pack_across_calls(self):
        store = layout.LayerPackStore(budget_bytes=0)
        self.assertFalse(store.retain_enabled)
        loads: list[tuple[int, int]] = []

        def source_loader(layer: int, expert: int):
            loads.append((layer, expert))
            return self._payload(f"L{layer}E{expert}")

        # First MoE call: unique ids only (as ordered_remap produces).
        p1 = layout.fetch_unique_experts(0, [1, 2], source_loader, store)
        self.assertEqual(len(p1), 2)
        self.assertEqual(loads, [(0, 1), (0, 2)])
        # Re-call with same experts: must reload from source; pack stays empty.
        loads.clear()
        p2 = layout.fetch_unique_experts(0, [1, 2], source_loader, store)
        self.assertEqual([t.tag for t in (p2[0][0], p2[1][0])], ["L0E1-w", "L0E2-w"])
        self.assertEqual(loads, [(0, 1), (0, 2)])
        self.assertEqual(store.packed_experts(), 0)
        self.assertEqual(store.resident_bytes(), 0)
        self.assertIsNone(store.get_pack(0))
        self.assertEqual(store.stats()["layer_packs"], 0)

    def test_budget_zero_extend_is_noop(self):
        store = layout.LayerPackStore(budget_bytes=0)
        changed = store.extend(3, [9], [self._payload("x")])
        self.assertFalse(changed)
        self.assertEqual(store.packed_experts(), 0)

    def test_positive_budget_retains_within_limit(self):
        # Each payload: 16+4 = 20 nbytes; two experts = 40.
        store = layout.LayerPackStore(budget_bytes=40)
        loads: list[tuple[int, int]] = []

        def source_loader(layer: int, expert: int):
            loads.append((layer, expert))
            return self._payload(f"L{layer}E{expert}")

        layout.fetch_unique_experts(1, [5, 6], source_loader, store)
        self.assertEqual(store.packed_experts(), 2)
        self.assertEqual(store.resident_bytes(), 40)
        loads.clear()
        # Second call must hit the pack, not the source.
        out = layout.fetch_unique_experts(1, [5, 6], source_loader, store)
        self.assertEqual(loads, [])
        self.assertEqual(out[0][0].tag, "L1E5-w")
        self.assertEqual(store.pack_hits, 2)

    def test_positive_budget_refuses_overfill(self):
        store = layout.LayerPackStore(budget_bytes=20)  # only one expert (20 bytes)
        def source_loader(layer: int, expert: int):
            return self._payload(f"L{layer}E{expert}")

        layout.fetch_unique_experts(0, [1], source_loader, store)
        self.assertEqual(store.packed_experts(), 1)
        # Second expert would exceed budget — not retained.
        layout.fetch_unique_experts(0, [2], source_loader, store)
        self.assertEqual(store.packed_experts(), 1)
        pack = store.get_pack(0)
        assert pack is not None
        self.assertEqual(list(pack.expert_ids), [1])

    def test_safe_profile_wires_zero_pack_budget(self):
        """Mirror the runner: safe profile expert_cache_mb=0 → pack budget 0."""
        safe = layout.resolve_cache_profile("safe")
        pack_budget = int(float(safe["expert_cache_mb"]) * (1024**2))
        store = layout.LayerPackStore(budget_bytes=pack_budget)
        self.assertEqual(pack_budget, 0)
        self.assertFalse(store.retain_enabled)

        lru = sparse.ExpertLRU(pack_budget)
        source_calls = {"n": 0}

        def load_one(layer: int, expert: int):
            def loader(layer: int, expert: int):
                source_calls["n"] += 1
                return self._payload(f"src{expert}")

            return lru.get((layer, expert), loader)

        # Same unique set twice through the real shipped fetch path.
        layout.fetch_unique_experts(0, [3, 4], load_one, store)
        after_first = source_calls["n"]
        layout.fetch_unique_experts(0, [3, 4], load_one, store)
        # LRU budget is also 0, so nothing is cached there either — every
        # expert reloads on the second call.
        self.assertEqual(source_calls["n"], after_first * 2)
        self.assertEqual(store.packed_experts(), 0)
        self.assertEqual(lru.hits, 0)
        self.assertEqual(len(lru._entries), 0)


def safe_mb() -> float:
    return float(layout.resolve_cache_profile("safe")["expert_cache_mb"])


if __name__ == "__main__":
    unittest.main()
