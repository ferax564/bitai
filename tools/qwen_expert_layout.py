#!/usr/bin/env python3
"""Layout-friendly expert packing and unique-expert batching for sparse MoE.

Pure helpers kept free of full model load so unit tests can exercise the real
shipped functions on synthetic rows without Metal or a 20 GB checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ContiguousExpertPack:
    """Dense packing of expert field rows for one layer (or synthetic block).

    Fields are stored as lists of row payloads in expert-id order so a batch of
    unique experts can be gathered with contiguous indexing rather than random
    per-call safetensor row I/O.
    """

    n_experts: int
    n_fields: int
    # rows[field_idx][expert_id] -> payload (array-like with .shape / nbytes)
    rows: tuple[tuple[Any, ...], ...]
    expert_ids: tuple[int, ...]

    def nbytes(self) -> int:
        total = 0
        for field_rows in self.rows:
            for row in field_rows:
                total += int(getattr(row, "nbytes", 0) or 0)
        return total

    def gather_unique(self, unique_expert_ids: Sequence[int]) -> tuple[tuple[Any, ...], ...]:
        """Return stacked-ready tuples: one tuple per field, length = |unique|."""
        gathered: list[tuple[Any, ...]] = []
        id_to_local = {eid: i for i, eid in enumerate(self.expert_ids)}
        for field_rows in self.rows:
            selected = []
            for eid in unique_expert_ids:
                local = id_to_local.get(eid)
                if local is None:
                    raise KeyError(f"expert {eid} not in pack (known={list(self.expert_ids)})")
                selected.append(field_rows[local])
            gathered.append(tuple(selected))
        return tuple(gathered)


def pack_expert_rows(
    expert_ids: Sequence[int],
    field_rows_by_expert: Sequence[Sequence[Any]],
) -> ContiguousExpertPack:
    """Pack per-expert field tuples into a contiguous expert-major layout.

    Args:
        expert_ids: global expert ids in the same order as field_rows_by_expert
        field_rows_by_expert: for each expert, a sequence of field payloads
            (e.g. weight/scales/biases for up, gate, down — 9 fields)

    Returns:
        ContiguousExpertPack with rows[field][local_expert]
    """
    if len(expert_ids) != len(field_rows_by_expert):
        raise ValueError("expert_ids and field_rows_by_expert length mismatch")
    if not expert_ids:
        return ContiguousExpertPack(n_experts=0, n_fields=0, rows=(), expert_ids=())

    n_fields = len(field_rows_by_expert[0])
    if n_fields == 0:
        raise ValueError("each expert must contribute at least one field row")
    for fields in field_rows_by_expert:
        if len(fields) != n_fields:
            raise ValueError("inconsistent field count across experts")

    by_field: list[list[Any]] = [[] for _ in range(n_fields)]
    for fields in field_rows_by_expert:
        for f, row in enumerate(fields):
            by_field[f].append(row)

    return ContiguousExpertPack(
        n_experts=len(expert_ids),
        n_fields=n_fields,
        rows=tuple(tuple(col) for col in by_field),
        expert_ids=tuple(int(e) for e in expert_ids),
    )


def unique_expert_batch(expert_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    """First-seen unique experts and remapped local indices (stable order).

    Same contract as ordered_remap used by the MLX MoE path: unique list is
    first-occurrence order; remapped[i] points into unique for expert_ids[i].
    """
    unique: list[int] = []
    positions: dict[int, int] = {}
    remapped: list[int] = []
    for expert in expert_ids:
        eid = int(expert)
        local = positions.get(eid)
        if local is None:
            local = len(unique)
            positions[eid] = local
            unique.append(eid)
        remapped.append(local)
    return unique, remapped


def batch_unique_experts_across_tokens(
    routes_per_token: Sequence[Sequence[int]],
) -> tuple[list[int], list[list[int]]]:
    """Union unique experts across a prefill chunk and per-token local maps.

    For each token's selected expert list, produce local indices into a single
    shared unique list so one gather/load covers the whole chunk.
    """
    unique: list[int] = []
    positions: dict[int, int] = {}
    local_routes: list[list[int]] = []
    for token_experts in routes_per_token:
        local: list[int] = []
        for expert in token_experts:
            eid = int(expert)
            idx = positions.get(eid)
            if idx is None:
                idx = len(unique)
                positions[eid] = idx
                unique.append(eid)
            local.append(idx)
        local_routes.append(local)
    return unique, local_routes


def flatten_routes(routes: Any) -> list[int]:
    """Flatten nested list/tuple route structures to a list of int expert ids.

    Accepts Python sequences only (no NumPy dependency) so the Metal hot path
    can convert mx.array → list once via a thin adapter without np.asarray.
    """
    out: list[int] = []

    def walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for item in node:
                walk(item)
            return
        # leaf: int-like
        out.append(int(node))

    walk(routes)
    return out


def expert_indices_to_python(indices: Any) -> list[int]:
    """Convert MLX/device indices to a flat Python list without NumPy.

    Uses only list/tuple, .tolist(), .reshape(-1), or iteration — never numpy.
    """
    if indices is None:
        return []
    if isinstance(indices, (list, tuple)):
        return flatten_routes(indices)
    # MLX arrays and similar expose tolist()
    tolist = getattr(indices, "tolist", None)
    if callable(tolist):
        return flatten_routes(tolist())
    # Fallback: iterate if possible
    try:
        return [int(x) for x in indices]
    except TypeError as exc:
        raise TypeError(
            f"cannot convert expert indices of type {type(indices)!r} without NumPy"
        ) from exc


def load_unique_from_pack_or_source(
    unique_ids: Sequence[int],
    pack: ContiguousExpertPack | None,
    source_loader: Any,
    layer: int,
) -> list[tuple[Any, ...]]:
    """Load unique expert payloads preferring a contiguous pack when present.

    source_loader(layer, expert) -> field tuple, used only for misses.
    Returns one field-tuple per unique expert (expert-major), matching the
    historical fetch contract used by stacking into gather_qmm inputs.
    """
    if pack is None:
        return [source_loader(layer, int(eid)) for eid in unique_ids]

    id_to_local = {eid: i for i, eid in enumerate(pack.expert_ids)}
    payloads: list[tuple[Any, ...]] = []
    for eid in unique_ids:
        local = id_to_local.get(int(eid))
        if local is None:
            payloads.append(source_loader(layer, int(eid)))
            continue
        # Reconstruct expert-major field tuple from field-major pack
        payloads.append(tuple(pack.rows[f][local] for f in range(pack.n_fields)))
    return payloads


class LayerPackStore:
    """Optional across-call contiguous pack retention, budget-gated.

    When ``budget_bytes == 0`` (safe / cacheless profile), packs are never
    retained: every fetch reloads via the source loader and no resident pack
    state accumulates. When budget is positive, packs may grow until the total
    resident nbytes would exceed the budget.
    """

    def __init__(self, budget_bytes: int = 0):
        self.budget_bytes = max(0, int(budget_bytes))
        self._layer_packs: dict[int, ContiguousExpertPack] = {}
        self.pack_hits = 0
        self.pack_misses = 0

    @property
    def retain_enabled(self) -> bool:
        return self.budget_bytes > 0

    def clear(self) -> None:
        self._layer_packs.clear()

    def get_pack(self, layer: int) -> ContiguousExpertPack | None:
        if not self.retain_enabled:
            return None
        return self._layer_packs.get(layer)

    def packed_experts(self) -> int:
        return sum(p.n_experts for p in self._layer_packs.values())

    def resident_bytes(self) -> int:
        return sum(p.nbytes() for p in self._layer_packs.values())

    def stats(self) -> dict[str, Any]:
        return {
            "layer_packs": len(self._layer_packs),
            "pack_hits": self.pack_hits,
            "pack_misses": self.pack_misses,
            "packed_experts": self.packed_experts(),
            "pack_budget_bytes": self.budget_bytes,
            "pack_resident_bytes": self.resident_bytes(),
            "pack_retain_enabled": self.retain_enabled,
        }

    def extend(
        self,
        layer: int,
        unique_ids: Sequence[int],
        payloads: Sequence[tuple[Any, ...]],
    ) -> bool:
        """Try to retain unique experts for ``layer``. No-op when budget is 0.

        Returns True if the store changed.
        """
        if not self.retain_enabled:
            return False
        if not unique_ids:
            return False

        existing = self._layer_packs.get(layer)
        if existing is None:
            candidate = pack_expert_rows(list(unique_ids), list(payloads))
            other = self.resident_bytes()
            if other + candidate.nbytes() > self.budget_bytes:
                return False
            self._layer_packs[layer] = candidate
            return True

        known = set(existing.expert_ids)
        new_ids: list[int] = []
        new_payloads: list[tuple[Any, ...]] = []
        for eid, payload in zip(unique_ids, payloads):
            if int(eid) in known:
                continue
            new_ids.append(int(eid))
            new_payloads.append(payload)
        if not new_ids:
            return False

        merged_ids = list(existing.expert_ids) + new_ids
        merged_payloads: list[tuple[Any, ...]] = [
            tuple(existing.rows[f][i] for f in range(existing.n_fields))
            for i in range(existing.n_experts)
        ]
        merged_payloads.extend(new_payloads)
        candidate = pack_expert_rows(merged_ids, merged_payloads)
        other = sum(
            p.nbytes() for lid, p in self._layer_packs.items() if lid != layer
        )
        if other + candidate.nbytes() > self.budget_bytes:
            return False
        self._layer_packs[layer] = candidate
        return True


def fetch_unique_experts(
    layer: int,
    unique_ids: Sequence[int],
    source_loader: Any,
    pack_store: LayerPackStore,
) -> list[tuple[Any, ...]]:
    """Real MoE unique-expert fetch path: optional pack + source loader.

    This is the shipped fetch contract used by the MLX runner. Tests should
    drive this function (not a reimplementation) to prove cacheless behavior.
    """
    pack = pack_store.get_pack(layer)
    known = set(pack.expert_ids) if pack is not None else set()
    for eid in unique_ids:
        if int(eid) in known:
            pack_store.pack_hits += 1
        else:
            pack_store.pack_misses += 1
    payloads = load_unique_from_pack_or_source(
        unique_ids,
        pack,
        source_loader,
        layer,
    )
    pack_store.extend(layer, unique_ids, payloads)
    return payloads


PROFILE_SAFE = "safe"
PROFILE_PERF = "perf"

# Cache profiles: safe is cacheless default; perf uses a larger resident budget.
# Perf RSS ceiling is 9 GiB: Apple unified-memory RSS can sit a bit above the
# ~6.25 GiB Metal peak while still matching the historical claim envelope.
CACHE_PROFILES: dict[str, dict[str, float | int]] = {
    PROFILE_SAFE: {
        "expert_cache_mb": 0.0,
        "warmup_runs": 0,
        "max_metal_memory_gb": 5.0,
        "max_rss_gb": 5.0,
    },
    PROFILE_PERF: {
        "expert_cache_mb": 4000.0,
        "warmup_runs": 2,
        "warm_samples": 5,
        # Compact bank + core peaks ~6–10 GiB Metal on M3 Pro 18 GB; RSS a bit higher.
        "max_metal_memory_gb": 10.0,
        "max_rss_gb": 10.0,
    },
}


def resolve_cache_profile(name: str) -> dict[str, float | int]:
    key = (name or PROFILE_SAFE).strip().lower()
    if key not in CACHE_PROFILES:
        raise ValueError(
            f"unknown cache profile {name!r}; choose from {sorted(CACHE_PROFILES)}"
        )
    return dict(CACHE_PROFILES[key])
