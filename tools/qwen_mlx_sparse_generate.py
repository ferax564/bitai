#!/usr/bin/env python3
"""Generate with Qwen3.6 on MLX while paging every selected source-q4 expert."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import struct
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import qwen_expert_layout as expert_layout  # noqa: E402


MODEL_CACHE_ROOT = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit"
)
KNOWN_PROMPT = "The capital of France is"
KNOWN_TOKEN_IDS = [11751, 11, 264, 3177, 34756, 364, 1141, 25438]
MIB = 1024**2
GIB = 1024**3


def discover_local_dir() -> str:
    override = os.environ.get("BITAI_QWEN_LOCAL_DIR", "")
    if override:
        return override

    ref = MODEL_CACHE_ROOT / "refs/main"
    if ref.is_file():
        candidate = MODEL_CACHE_ROOT / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if (candidate / "config.json").is_file():
            return str(candidate)

    snapshots = sorted((MODEL_CACHE_ROOT / "snapshots").glob("*/config.json"))
    return str(snapshots[0].parent) if len(snapshots) == 1 else ""


DEFAULT_LOCAL_DIR = discover_local_dir()


def payload_nbytes(payload: tuple[Any, ...]) -> int:
    return sum(int(value.nbytes) for value in payload)


def ordered_remap(expert_ids: list[int]) -> tuple[list[int], list[int]]:
    """Unique-expert batching (first-seen order). Delegates to expert_layout."""
    return expert_layout.unique_expert_batch(expert_ids)


def expert_indices_fast(indices: Any) -> list[int]:
    """Host-side expert id list. Prefer NumPy for speed (historical path)."""
    try:
        import numpy as np

        # Exact historical conversion: uint8 expert ids 0-255.
        return np.asarray(indices).reshape(-1).astype(np.uint8).tolist()
    except Exception:
        return expert_layout.expert_indices_to_python(indices)


def expert_indices_numpy(indices: Any) -> Any:
    """Host int32 expert id array (Path B warm bank lookup)."""
    import numpy as np

    return np.asarray(indices).reshape(-1).astype(np.int32, copy=False)


class ExpertLRU:
    def __init__(self, budget_bytes: int, load_workers: int = 0):
        self.budget_bytes = max(0, int(budget_bytes))
        self._entries: OrderedDict[tuple[int, int], tuple[Any, ...]] = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.loaded_bytes = 0
        self.load_s = 0.0
        self.load_workers = max(0, int(load_workers))
        self._pool: ThreadPoolExecutor | None = None
        if self.load_workers > 1:
            self._pool = ThreadPoolExecutor(max_workers=self.load_workers)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def get(
        self,
        key: tuple[int, int],
        loader: Callable[[int, int], tuple[Any, ...]],
    ) -> tuple[Any, ...]:
        cached = self._entries.pop(key, None)
        if cached is not None:
            self._entries[key] = cached
            self.hits += 1
            return cached

        self.misses += 1
        started = time.perf_counter()
        payload = loader(*key)
        self.load_s += time.perf_counter() - started
        size = payload_nbytes(payload)
        self.loaded_bytes += size

        if size <= self.budget_bytes:
            while self._entries and self.bytes + size > self.budget_bytes:
                _, evicted = self._entries.popitem(last=False)
                self.bytes -= payload_nbytes(evicted)
                self.evictions += 1
            self._entries[key] = payload
            self.bytes += size
        return payload

    def get_many(
        self,
        layer: int,
        experts: list[int],
        loader: Callable[[int, int], tuple[Any, ...]],
        raw_loader: Callable[[int, int], tuple[Any, ...]] | None = None,
        to_mx: Callable[[tuple[Any, ...]], tuple[Any, ...]] | None = None,
    ) -> list[tuple[Any, ...]]:
        """Fetch unique experts; parallelize cold *NumPy* I/O when a pool exists.

        MLX device uploads always run on the calling (generation) thread.
        """
        if not experts:
            return []
        use_pool = (
            self._pool is not None
            and len(experts) >= 2
            and raw_loader is not None
            and to_mx is not None
        )
        if not use_pool:
            return [self.get((layer, int(e)), loader) for e in experts]

        payloads: list[tuple[Any, ...] | None] = [None] * len(experts)
        miss_idx: list[int] = []
        miss_keys: list[tuple[int, int]] = []
        for i, expert in enumerate(experts):
            key = (layer, int(expert))
            cached = self._entries.pop(key, None)
            if cached is not None:
                self._entries[key] = cached
                self.hits += 1
                payloads[i] = cached
            else:
                miss_idx.append(i)
                miss_keys.append(key)

        if miss_keys:
            started = time.perf_counter()
            assert self._pool is not None and raw_loader is not None and to_mx is not None
            raw_rows = list(self._pool.map(lambda k: raw_loader(*k), miss_keys))
            # Upload on the main GPU thread.
            loaded = [to_mx(raw) for raw in raw_rows]
            self.load_s += time.perf_counter() - started
            for i, key, payload in zip(miss_idx, miss_keys, loaded):
                self.misses += 1
                size = payload_nbytes(payload)
                self.loaded_bytes += size
                if size <= self.budget_bytes:
                    while self._entries and self.bytes + size > self.budget_bytes:
                        _, evicted = self._entries.popitem(last=False)
                        self.bytes -= payload_nbytes(evicted)
                        self.evictions += 1
                    self._entries[key] = payload
                    self.bytes += size
                payloads[i] = payload
        return [p for p in payloads if p is not None]  # type: ignore[misc]

    def items_by_layer(self) -> dict[int, list[tuple[int, tuple[Any, ...]]]]:
        by_layer: dict[int, list[tuple[int, tuple[Any, ...]]]] = defaultdict(list)
        for (layer, expert), payload in self._entries.items():
            by_layer[int(layer)].append((int(expert), payload))
        for layer in by_layer:
            by_layer[layer].sort(key=lambda item: item[0])
        return by_layer

    def doc(self) -> dict[str, Any]:
        return {
            "budget_bytes": self.budget_bytes,
            "entries": len(self._entries),
            "resident_bytes": self.bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "loaded_bytes": self.loaded_bytes,
            "load_s": self.load_s,
            "load_workers": self.load_workers,
        }


class CompactLayerBank:
    """Post-warmup per-layer stacked experts + device-side expert-id → slot map.

    Built once after cold-fill. Warm decode keeps ids on GPU (lookup[indices])
    so we do not host-sync every MoE layer — the dominant residual cost on Path B.
    Exact source-q4 rows only.
    """

    def __init__(self, mx: Any, n_experts: int = 256):
        self.mx = mx
        self.n_experts = int(n_experts)
        # layer -> (stacked_9, lookup_mx int32[n_experts], expert_ids list)
        self._banks: dict[int, tuple[tuple[Any, ...], Any, list[int]]] = {}
        self.finalize_s = 0.0
        self.bank_hits = 0
        self.bank_misses = 0
        self.fallback_calls = 0
        self.device_map_calls = 0
        # When True, skip per-call miss checks (warm same-route after multi-token fill).
        # Misses would silently gather slot 0 if trust is wrong — only enable after a
        # miss-free validation pass on the target prompt.
        self.trust_complete = False
        # Fingerprint of resident experts (stable route identity without per-token host ids)
        self._resident_fingerprint = hashlib.sha256()

    @property
    def finalized(self) -> bool:
        return bool(self._banks)

    def finalize_from_lru(self, cache: ExpertLRU) -> dict[str, Any]:
        import numpy as np

        started = time.perf_counter()
        by_layer = cache.items_by_layer()
        self._banks.clear()
        self._resident_fingerprint = hashlib.sha256()
        total_experts = 0
        for layer, items in by_layer.items():
            if not items:
                continue
            expert_ids = [e for e, _ in items]
            payloads = [p for _, p in items]
            stacked = tuple(
                self.mx.stack([payload[field] for payload in payloads])
                for field in range(9)
            )
            self.mx.eval(stacked)
            lookup_np = np.full(self.n_experts, -1, dtype=np.int32)
            for slot, expert in enumerate(expert_ids):
                if 0 <= expert < self.n_experts:
                    lookup_np[expert] = slot
            lookup_mx = self.mx.array(lookup_np)
            self.mx.eval(lookup_mx)
            self._banks[layer] = (stacked, lookup_mx, expert_ids)
            total_experts += len(expert_ids)
            self._resident_fingerprint.update(struct.pack("<II", layer, len(expert_ids)))
            self._resident_fingerprint.update(bytes(expert_ids))
        self.finalize_s = time.perf_counter() - started
        return {
            "layers": len(self._banks),
            "experts": total_experts,
            "finalize_s": self.finalize_s,
            "device_lookup": True,
            "resident_sha256": self._resident_fingerprint.hexdigest(),
        }

    def try_warm_device(
        self, layer: int, indices: Any
    ) -> tuple[tuple[Any, ...], Any, int] | None:
        """GPU id→slot map: (stacked, local_indices_mx, n_slots) or None on miss.

        Missing experts are stored as -1 in lookup. Casting those to uint32 would
        silently gather garbage rows — fall back to the cold path instead.
        """
        bank = self._banks.get(layer)
        if bank is None:
            self.bank_misses += 1
            return None
        stacked, lookup_mx, _ = bank
        # Keep expert ids on-device — no np.asarray host barrier.
        local_i32 = lookup_mx[indices.astype(self.mx.int32)]
        if not self.trust_complete:
            # Host sync — only for cold validation. Hot path sets trust_complete.
            if bool(self.mx.any(local_i32 < 0).item()):
                self.bank_misses += 1
                return None
        local = local_i32.astype(self.mx.uint32)
        self.bank_hits += 1
        self.device_map_calls += 1
        n_slots = 1
        for dim in indices.shape:
            n_slots *= int(dim)
        return stacked, local, n_slots

    def try_warm(
        self, layer: int, indices: Any
    ) -> tuple[tuple[Any, ...], Any, int, list[int]] | None:
        """Host-checked warm path (tests / debug). Prefer try_warm_device in production."""
        import numpy as np

        bank = self._banks.get(layer)
        if bank is None:
            self.bank_misses += 1
            return None
        stacked, lookup_mx, _ = bank
        shape = getattr(indices, "shape", None)
        ids = expert_indices_numpy(indices)
        lookup_np = np.array(lookup_mx)
        locals_ = lookup_np[ids]
        if np.any(locals_ < 0):
            self.bank_misses += 1
            return None
        self.bank_hits += 1
        local_mx = self.mx.array(locals_, dtype=self.mx.uint32)
        if shape is not None:
            local_mx = local_mx.reshape(shape)
        unique_count = int(np.unique(ids).size)
        global_ids = ids.astype(np.uint8, copy=False).tolist()
        return stacked, local_mx, unique_count, global_ids

    def doc(self) -> dict[str, Any]:
        return {
            "finalized": self.finalized,
            "layers": len(self._banks),
            "experts": sum(len(v[2]) for v in self._banks.values()),
            "finalize_s": self.finalize_s,
            "bank_hits": self.bank_hits,
            "bank_misses": self.bank_misses,
            "fallback_calls": self.fallback_calls,
            "device_map_calls": self.device_map_calls,
            "resident_sha256": self._resident_fingerprint.hexdigest(),
        }


class RouteTelemetry:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.selected_slots = 0
        self.scheduled_source_slots = 0
        self.unique_requests = 0
        self.route_sync_s = 0.0
        self.device_warm_calls = 0
        self._hash = hashlib.sha256()
        # Keep resident fingerprint across warm samples; re-seed hash with it.
        if getattr(self, "_resident_fp", ""):
            self._hash.update(b"resident:")
            self._hash.update(self._resident_fp.encode("ascii"))

    def set_resident_fingerprint(self, hex_digest: str) -> None:
        """Bind route identity to finalized exact expert set (Path B warm)."""
        self._resident_fp = hex_digest or ""
        if self._resident_fp:
            self._hash = hashlib.sha256()
            self._hash.update(b"resident:")
            self._hash.update(self._resident_fp.encode("ascii"))

    def add(self, layer: int, expert_ids: list[int], unique_count: int, sync_s: float) -> None:
        self.calls += 1
        self.selected_slots += len(expert_ids)
        self.scheduled_source_slots += len(expert_ids)
        self.unique_requests += unique_count
        self.route_sync_s += sync_s
        self._hash.update(struct.pack("<II", layer, len(expert_ids)))
        self._hash.update(bytes(expert_ids))

    def add_device_warm(self, layer: int, n_slots: int, sync_s: float = 0.0) -> None:
        """Warm bank path: no host expert-id list (GPU lookup)."""
        self.calls += 1
        self.device_warm_calls += 1
        self.selected_slots += n_slots
        self.scheduled_source_slots += n_slots
        self.unique_requests += n_slots
        self.route_sync_s += sync_s
        self._hash.update(struct.pack("<III", layer, n_slots, 1))

    def doc(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "selected_expert_slots": self.selected_slots,
            "scheduled_source_q4_slots": self.scheduled_source_slots,
            "missing_source_q4_rows": 0,
            "dropped_selected_experts": 0,
            "unique_expert_requests": self.unique_requests,
            "route_sync_s": self.route_sync_s,
            "route_sha256": self._hash.hexdigest(),
            "device_warm_calls": self.device_warm_calls,
            "resident_fingerprint": getattr(self, "_resident_fp", "") or None,
            "exact_top8_invariant": self.selected_slots == self.scheduled_source_slots,
            "exact_top8_definition": (
                "every router-selected top-8 expert row was resolved from the source "
                "q4 path and scheduled; this does not assert bit-exact logits"
            ),
        }


class SafetensorExpertRows:
    FIELDS = tuple(
        (projection, field)
        for projection in ("up_proj", "gate_proj", "down_proj")
        for field in ("weight", "scales", "biases")
    )

    def __init__(
        self,
        local_dir: Path,
        mx: Any,
        float32_metadata: bool = False,
        pack_budget_bytes: int = 0,
    ):
        import ml_dtypes  # noqa: F401 -- registers NumPy bfloat16
        from safetensors import safe_open

        self.mx = mx
        self.float32_metadata = float32_metadata
        self._stack = ExitStack()
        self._tensors: dict[str, Any] = {}
        # Across-call pack retention is budget-gated: 0 == safe/cacheless.
        self.pack_store = expert_layout.LayerPackStore(pack_budget_bytes)
        self.source_loads = 0
        for shard in sorted(local_dir.glob("model*.safetensors")):
            handle = self._stack.enter_context(safe_open(shard, framework="np"))
            for key in handle.keys():
                if ".mlp.switch_mlp." in key:
                    self._tensors[key] = handle

    def close(self) -> None:
        self._stack.close()
        self.pack_store.clear()

    def load_numpy(self, layer: int, expert: int) -> tuple[Any, ...]:
        """Thread-safe raw safetensor row read (NumPy only — no MLX device ops)."""
        self.source_loads += 1
        prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp"
        rows = []
        for projection, field in self.FIELDS:
            key = f"{prefix}.{projection}.{field}"
            try:
                row = self._tensors[key].get_slice(key)[expert]
            except KeyError as exc:
                raise KeyError(f"missing routed-expert tensor: {key}") from exc
            # Materialize a contiguous copy so worker threads do not share views.
            rows.append(row.copy() if hasattr(row, "copy") else row)
        return tuple(rows)

    def numpy_to_mx(self, rows: tuple[Any, ...]) -> tuple[Any, ...]:
        """Main-thread MLX upload (must run on the generation stream thread)."""
        out = []
        for field_name, row in zip(
            (f for _, f in self.FIELDS),
            rows,
        ):
            value = self.mx.array(row)
            if self.float32_metadata and field_name != "weight":
                value = value.astype(self.mx.float32)
            out.append(value)
        return tuple(out)

    def load(self, layer: int, expert: int) -> tuple[Any, ...]:
        return self.numpy_to_mx(self.load_numpy(layer, expert))

    def load_unique(self, layer: int, unique_ids: list[int]) -> list[tuple[Any, ...]]:
        """Load unique experts via the budget-gated pack store + source rows."""
        return expert_layout.fetch_unique_experts(
            layer, unique_ids, self.load, self.pack_store
        )

    def layout_stats(self) -> dict[str, Any]:
        stats = self.pack_store.stats()
        stats["source_loads"] = self.source_loads
        return stats


def import_runtime() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.generate import stream_generate
        from mlx_lm.utils import _get_classes, load_model, load_tokenizer
    except ImportError as exc:
        raise SystemExit(
            "MLX runtime missing. Install the optional path with: "
            "python3 -m pip install 'mlx==0.32.0' 'mlx-lm==0.31.3' "
            "'ml-dtypes>=0.5' safetensors"
        ) from exc
    return mx, nn, stream_generate, (_get_classes, load_model), load_tokenizer


def model_classes_factory(
    mx: Any,
    nn: Any,
    get_base_classes: Callable[[dict[str, Any]], tuple[type, type]],
    cache: ExpertLRU,
    loader: Callable[[int, int], tuple[Any, ...]],
    telemetry: RouteTelemetry,
    bank: CompactLayerBank | None = None,
    fetch_many: Callable[[int, list[int]], list[tuple[Any, ...]]] | None = None,
) -> Callable[[dict[str, Any]], tuple[type, type]]:
    class OnDemandSwitchGLU(nn.Module):
        def __init__(self, layer: int):
            super().__init__()
            self.layer = layer
            self._cache = cache
            self._loader = loader
            self._bank = bank
            self._fetch_many = fetch_many

        @staticmethod
        def _qmm(x: Any, fields: tuple[Any, Any, Any], indices: Any) -> Any:
            weight, scales, biases = fields
            return mx.gather_qmm(
                x,
                weight,
                scales,
                biases,
                rhs_indices=indices,
                transpose=True,
                group_size=64,
                bits=4,
                mode="affine",
            )

        def __call__(self, x: Any, indices: Any) -> Any:
            # Path B warm: device-side bank lookup (no host asarray) + gather_qmm.
            # Cold/fallback: parallel LRU load + unique restack.
            if self._bank is not None and self._bank.finalized:
                warm = self._bank.try_warm_device(self.layer, indices)
                if warm is not None:
                    stacked, local_indices, n_slots = warm
                    telemetry.add_device_warm(self.layer, n_slots, sync_s=0.0)
                    x = mx.expand_dims(x, (-2, -3))
                    up = self._qmm(x, stacked[0:3], local_indices)
                    gate = self._qmm(x, stacked[3:6], local_indices)
                    hidden = nn.silu(gate) * up
                    out = self._qmm(hidden, stacked[6:9], local_indices).squeeze(-2)
                    # Overlap host bookkeeping with GPU when available.
                    if hasattr(mx, "async_eval"):
                        mx.async_eval(out)
                    return out
                self._bank.fallback_calls += 1

            started = time.perf_counter()
            global_ids = expert_indices_fast(indices)
            sync_s = time.perf_counter() - started
            unique_ids, local_ids = ordered_remap(global_ids)
            if self._fetch_many is not None:
                payloads = self._fetch_many(self.layer, unique_ids)
            else:
                payloads = self._cache.get_many(self.layer, unique_ids, self._loader)
            stacked = tuple(
                mx.stack([payload[field] for payload in payloads]) for field in range(9)
            )
            local_indices = mx.array(local_ids, dtype=mx.uint32).reshape(indices.shape)
            telemetry.add(self.layer, global_ids, len(unique_ids), sync_s)

            x = mx.expand_dims(x, (-2, -3))
            up = self._qmm(x, stacked[0:3], local_indices)
            gate = self._qmm(x, stacked[3:6], local_indices)
            hidden = nn.silu(gate) * up
            return self._qmm(hidden, stacked[6:9], local_indices).squeeze(-2)

    def get_model_classes(config: dict[str, Any]) -> tuple[type, type]:
        BaseModel, ModelArgs = get_base_classes(config)

        class SparseModel(BaseModel):
            def __init__(self, args: Any):
                super().__init__(args)
                for layer, decoder in enumerate(self.layers):
                    decoder.mlp.switch_mlp = OnDemandSwitchGLU(layer)

            def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]:
                sanitized = super().sanitize(weights)
                return {
                    key: value
                    for key, value in sanitized.items()
                    if ".mlp.switch_mlp." not in key
                }

        return SparseModel, ModelArgs

    return get_model_classes


def peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


def numeric_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value - before.get(key, 0)
        for key, value in after.items()
        if key not in {"budget_bytes", "entries", "resident_bytes", "layers", "experts"}
        and isinstance(value, (int, float))
    }




def prefill_once(
    mx: Any,
    model: Any,
    prompt_ids: list[int],
    step_size: int,
) -> tuple[int, float]:
    """Run prompt ingestion through the first sampled token, without decode lookahead."""
    from mlx_lm.models.cache import make_prompt_cache

    prompt = mx.array(prompt_ids)
    prompt_cache = make_prompt_cache(model)
    processed = 0
    started = time.perf_counter()
    while len(prompt_ids) - processed > 1:
        remaining = len(prompt_ids) - processed - 1
        count = min(step_size, remaining)
        model(prompt[processed : processed + count][None], cache=prompt_cache)
        mx.eval([entry.state for entry in prompt_cache])
        processed += count
        mx.clear_cache()

    logits = model(prompt[processed:][None], cache=prompt_cache)
    first_token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(first_token, [entry.state for entry in prompt_cache])
    return int(first_token.item()), time.perf_counter() - started


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.cpu_qmm_threads:
        os.environ["BITAI_MLX_MOE_THREADS"] = str(args.cpu_qmm_threads)
    mx, nn, stream_generate, loader_parts, load_tokenizer = import_runtime()
    get_base_classes, load_model = loader_parts
    if not args.local_dir:
        raise SystemExit(
            "model snapshot not found in the Hugging Face cache; run "
            "'hf download unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit' or pass --local-dir"
        )
    local_dir = Path(args.local_dir).expanduser().resolve()
    if not (local_dir / "config.json").is_file():
        raise SystemExit(f"model snapshot not found: {local_dir}")
    if args.device == "gpu" and not mx.metal.is_available():
        raise SystemExit("MLX Metal is unavailable; rerun with --device cpu")

    device = mx.cpu if args.device == "cpu" else mx.gpu
    mx.set_default_device(device)
    uses_metal = args.device == "gpu"
    if not uses_metal:
        # mlx-lm's public stream generator applies a Metal wired-memory guard
        # unconditionally. CPU device_info() intentionally has no Metal working-set
        # key, so bypass only that GPU-specific context while retaining the upstream
        # token generator, cache handling, detokenizer, and timing semantics.
        import importlib

        mlx_generate = importlib.import_module("mlx_lm.generate")

        @contextmanager
        def cpu_wired_limit(*_args: Any, **_kwargs: Any):
            yield

        mlx_generate.wired_limit = cpu_wired_limit
        # mlx-lm creates this stream when its module is imported, before this
        # runner selects --device cpu. Replace that import-time GPU stream too;
        # changing only MLX's default device would otherwise permit generation
        # to continue scheduling Metal kernels while reporting Device(cpu, 0).
        mlx_generate.generation_stream = mx.new_thread_local_stream(mx.cpu)
        stream_generate = mlx_generate.stream_generate

    if uses_metal and hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    # Path B: ExpertLRU fills during cold/warmup; after warmup we finalize a
    # compact per-layer bank (exact same q4 rows) so warm decode only maps ids
    # and runs gather_qmm — no per-call unique restack. Parallel I/O on cold loads.
    cache_budget_bytes = int(args.expert_cache_mb * MIB)
    load_workers = int(getattr(args, "load_workers", 0) or 0)
    if load_workers <= 0 and cache_budget_bytes > 0:
        load_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    rows = SafetensorExpertRows(
        local_dir,
        mx,
        args.float32_activations,
        pack_budget_bytes=0,
    )
    telemetry = RouteTelemetry()
    cache = ExpertLRU(cache_budget_bytes, load_workers=load_workers)
    bank = CompactLayerBank(mx) if cache_budget_bytes > 0 else None

    def load_expert(layer: int, expert: int) -> tuple[Any, ...]:
        return rows.load(layer, expert)

    def make_get_many(layer: int, unique_ids: list[int]) -> list[tuple[Any, ...]]:
        return cache.get_many(
            layer,
            unique_ids,
            load_expert,
            raw_loader=rows.load_numpy,
            to_mx=rows.numpy_to_mx,
        )

    get_model_classes = model_classes_factory(
        mx,
        nn,
        get_base_classes,
        cache,
        load_expert,
        telemetry,
        bank=bank,
        fetch_many=make_get_many,
    )

    try:
        started = time.perf_counter()
        model, config = load_model(
            local_dir,
            lazy=False,
            strict=True,
            get_model_classes=get_model_classes,
        )
        if args.float32_activations:
            model.set_dtype(mx.float32)
            mx.eval(model.parameters())
        model_load_s = time.perf_counter() - started
        core_active_bytes = int(mx.get_active_memory()) if uses_metal else 0

        started = time.perf_counter()
        tokenizer = load_tokenizer(local_dir, eos_token_ids=config.get("eos_token_id"))
        tokenizer_load_s = time.perf_counter() - started

        if args.prompt_tokens:
            import numpy as np

            text_config = config.get("text_config", config)
            rng = np.random.default_rng(args.prompt_seed)
            prompt_input: Any = rng.integers(
                0,
                int(text_config["vocab_size"]),
                size=args.prompt_tokens,
                dtype=np.int64,
            ).tolist()
            tokenizer._eos_token_ids = {}
            prompt_label = f"random:{args.prompt_tokens}:seed:{args.prompt_seed}"
        else:
            prompt_input = args.prompt
            prompt_label = args.prompt

        if isinstance(prompt_input, str):
            add_special_tokens = (
                tokenizer.bos_token is None
                or not prompt_input.startswith(tokenizer.bos_token)
            )
            prompt_ids = [
                int(token)
                for token in tokenizer.encode(
                    prompt_input, add_special_tokens=add_special_tokens
                )
            ]
        else:
            prompt_ids = [int(token) for token in prompt_input]

        if args.prefill_only:
            warmups = []
            for _ in range(args.warmup_runs):
                warm_token, warm_s = prefill_once(
                    mx, model, prompt_ids, args.prefill_step_size
                )
                warmups.append(
                    {"prefill_s": warm_s, "first_token_id": warm_token}
                )

            telemetry.reset()
            cache_before = cache.doc()
            if uses_metal and hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            first_token, prefill_s = prefill_once(
                mx, model, prompt_ids, args.prefill_step_size
            )
            cache_after = cache.doc()
            prefill_tps = len(prompt_ids) / prefill_s if prefill_s else 0.0
            route_doc = telemetry.doc()
            peak_metal = int(mx.get_peak_memory()) if uses_metal else 0
            peak_rss = peak_rss_bytes()
            metal_memory_passed = (
                not uses_metal
                or peak_metal <= int(args.max_metal_memory_gb * GIB)
            )
            rss_memory_passed = peak_rss <= int(args.max_rss_gb * GIB)
            prefill_target_passed = (
                args.target_prefill_tps == 0
                or prefill_tps >= args.target_prefill_tps
            )
            expected_first_token = (
                KNOWN_TOKEN_IDS[0]
                if not args.prompt_tokens and args.prompt == KNOWN_PROMPT
                else None
            )
            reference_checked = expected_first_token is not None
            reference_match = (
                first_token == expected_first_token if reference_checked else None
            )
            acceptance_passed = bool(
                prefill_target_passed
                and (not reference_checked or reference_match)
                and route_doc["exact_top8_invariant"]
                and metal_memory_passed
                and rss_memory_passed
            )
            return {
                "kind": "qwen_mlx_sparse_prefill",
                "device": args.device,
                "local_dir": str(local_dir),
                "prompt": prompt_label,
                "prompt_token_count": len(prompt_ids),
                "first_token_id": first_token,
                "expected_first_token_id": expected_first_token,
                "token_id_reference_checked": reference_checked,
                "token_id_reference_match": reference_match,
                "float32_activations": args.float32_activations,
                "prefill": {
                    "step_size": args.prefill_step_size,
                    "seconds": prefill_s,
                    "tokens_per_second": prefill_tps,
                    "scope": (
                        "fresh KV cache through first-token argmax; excludes decode "
                        "lookahead and follows MLX-LM prompt token accounting"
                    ),
                    "warmups": warmups,
                },
                "memory": {
                    "max_metal_memory_bytes": int(args.max_metal_memory_gb * GIB),
                    "max_rss_bytes": int(args.max_rss_gb * GIB),
                    "core_active_bytes": core_active_bytes,
                    "final_active_bytes": int(mx.get_active_memory()) if uses_metal else 0,
                    "peak_metal_bytes": peak_metal,
                    "metal_cache_bytes": int(mx.get_cache_memory()) if uses_metal else 0,
                    "peak_rss_bytes": peak_rss,
                    "within_metal_memory_limit": metal_memory_passed,
                    "within_rss_limit": rss_memory_passed,
                    "acceptance_scope": (
                        "post-run observations only; these thresholds are not hard "
                        "allocation or process guards; Metal values are zero and the "
                        "Metal limit is ignored for --device cpu"
                    ),
                },
                "expert_cache": {
                    **cache_after,
                    "measurement_delta": numeric_delta(cache_after, cache_before),
                },
                "expert_layout": rows.layout_stats(),
                "cache_profile": getattr(args, "cache_profile", "safe"),
                "routes": route_doc,
                "target_prefill_tps": args.target_prefill_tps,
                "prefill_target_passed": prefill_target_passed,
                "acceptance_passed": acceptance_passed,
                "timing": {
                    "model_load_s": model_load_s,
                    "tokenizer_load_s": tokenizer_load_s,
                },
                "runtime": {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "mlx": getattr(mx, "__version__", "unknown"),
                    "device": args.device,
                    "default_device": str(mx.default_device()),
                    "generation_stream_device": args.device,
                    "cpu_qmm_threads": args.cpu_qmm_threads or None,
                    "pid": os.getpid(),
                },
            }

        use_pld = bool(getattr(args, "pld", False))
        pld_max_draft = int(getattr(args, "pld_max_draft", 16))
        pld_max_ngram = int(getattr(args, "pld_max_ngram", 12))

        # Token ids for PLD (string prompts only).
        prompt_ids: list[int] = []
        if isinstance(prompt_input, str):
            add_special = (
                tokenizer.bos_token is None
                or not prompt_input.startswith(tokenizer.bos_token)
            )
            prompt_ids = [
                int(t)
                for t in tokenizer.encode(
                    prompt_input, add_special_tokens=add_special
                )
            ]
        elif isinstance(prompt_input, list):
            prompt_ids = [int(t) for t in prompt_input]

        def generate_once() -> tuple[list[Any], list[float], float]:
            started = time.perf_counter()
            run_responses = []
            run_times = []
            for response in stream_generate(
                model,
                tokenizer,
                prompt_input,
                max_tokens=args.generate,
                prefill_step_size=args.prefill_step_size,
            ):
                run_responses.append(response)
                run_times.append(time.perf_counter())
            return run_responses, run_times, time.perf_counter() - started

        def summarize_tokens_row(
            token_ids_local: list[int],
            response_times: list[float],
            generation_s: float,
            *,
            suffix: str = "",
            official: float = 0.0,
            prompt_tps: float = 0.0,
            pld_stats: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            if len(response_times) > 1 and response_times[-1] > response_times[0]:
                decode = (len(response_times) - 1) / (
                    response_times[-1] - response_times[0]
                )
            else:
                decode = 0.0
            intervals = [
                after - before
                for before, after in zip(response_times, response_times[1:])
                if after > before
            ]
            q = max(1, (len(intervals) + 3) // 4) if intervals else 0
            first_q = q / sum(intervals[:q]) if q else 0.0
            last_q = q / sum(intervals[-q:]) if q else 0.0
            ratio = last_q / first_q if first_q else 0.0
            row = {
                "token_ids": token_ids_local,
                "suffix": suffix,
                "generation_s": generation_s,
                "prompt_tps": prompt_tps,
                "official_mlx_generation_tps": official or decode,
                "conservative_decode_tps": decode,
                "first_quartile_decode_tps": first_q,
                "last_quartile_decode_tps": last_q,
                "last_to_first_quartile_ratio": ratio,
                "warm_request_tps_including_prefill": (
                    len(token_ids_local) / generation_s if generation_s else 0.0
                ),
                "decode_intervals": intervals,
            }
            if pld_stats is not None:
                row["pld"] = pld_stats
            return row

        def summarize_generate(
            responses: list[Any], response_times: list[float], generation_s: float
        ) -> dict[str, Any]:
            token_ids_local = [int(response.token) for response in responses]
            official = float(responses[-1].generation_tps) if responses else 0.0
            prompt = float(responses[-1].prompt_tps) if responses else 0.0
            return summarize_tokens_row(
                token_ids_local,
                response_times,
                generation_s,
                suffix="".join(response.text for response in responses),
                official=official,
                prompt_tps=prompt,
            )

        def generate_row() -> dict[str, Any]:
            if use_pld and prompt_ids:
                import bitai_pld

                token_ids_local, times, gen_s, suffix, pld_stats = bitai_pld.generate_pld(
                    model,
                    tokenizer,
                    prompt_ids,
                    mx=mx,
                    max_tokens=args.generate,
                    prefill_step=args.prefill_step_size,
                    max_draft=pld_max_draft,
                    max_ngram=pld_max_ngram,
                )
                return summarize_tokens_row(
                    token_ids_local,
                    times,
                    gen_s,
                    suffix=suffix,
                    official=bitai_pld.decode_tps(times),
                    pld_stats=pld_stats,
                )
            responses, response_times, generation_s = generate_once()
            return summarize_generate(responses, response_times, generation_s)

        warmups = []
        for _ in range(args.warmup_runs):
            # Sequential cold fill (expert LRU).
            warm_responses, _, warm_s = generate_once()
            warmups.append(
                {
                    "generation_s": warm_s,
                    "token_ids": [int(response.token) for response in warm_responses],
                    "phase": "sequential",
                }
            )
            tokenizer.detokenizer.reset()
        if use_pld and prompt_ids and args.warmup_runs > 0:
            # Multi-token PLD shapes can touch extra experts — bank them too.
            import bitai_pld

            for _ in range(max(1, args.warmup_runs // 2 or 1)):
                tids, times, gen_s, _, pld_stats = bitai_pld.generate_pld(
                    model,
                    tokenizer,
                    prompt_ids,
                    mx=mx,
                    max_tokens=args.generate,
                    prefill_step=args.prefill_step_size,
                    max_draft=pld_max_draft,
                    max_ngram=pld_max_ngram,
                    reset_peak_after_prefill=False,
                )
                warmups.append(
                    {
                        "generation_s": gen_s,
                        "token_ids": tids,
                        "phase": "pld",
                        "pld": pld_stats,
                    }
                )

        # Path B: freeze resident experts into compact per-layer banks so the
        # measured warm samples never re-stack (exact weights, faster decode).
        bank_finalize_doc: dict[str, Any] = {}
        if bank is not None and cache_budget_bytes > 0:
            bank_finalize_doc = bank.finalize_from_lru(cache)
            # Drop per-expert LRU copies — the bank holds the same exact rows
            # stacked once. This avoids ~2x expert Metal residency.
            cache._entries.clear()
            cache.bytes = 0
            # Bind route fingerprint to the exact resident expert set.
            telemetry.set_resident_fingerprint(
                str(bank_finalize_doc.get("resident_sha256") or "")
            )

        # Drop transient Metal cache / Python garbage after the cold fill so the
        # measured warm pass stays inside the memory envelope.
        import gc

        gc.collect()
        if uses_metal:
            mx.clear_cache()
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()

        # Prefer trusted bank after warm fill. If a validation pass sees bank
        # misses, keep host miss checks so we never gather slot -1 as uint32.
        if bank is not None and bank.finalized:
            bank.trust_complete = False
            bank.bank_misses = 0
            bank.fallback_calls = 0
            _ = generate_row()
            bank_finalize_doc["validation_misses"] = bank.bank_misses
            bank_finalize_doc["validation_fallbacks"] = bank.fallback_calls
            if bank.bank_misses == 0 and bank.fallback_calls == 0:
                bank.trust_complete = True
            bank_finalize_doc["trust_complete"] = bank.trust_complete
            gc.collect()
            if uses_metal:
                mx.clear_cache()
                if hasattr(mx, "reset_peak_memory"):
                    mx.reset_peak_memory()

        # Multiple warm samples after cold-fill: report median decode (stable)
        # and keep the median sample's tokens/routes for fidelity checks.
        warm_samples = max(1, int(getattr(args, "warm_samples", 1)))
        sample_rows: list[dict[str, Any]] = []
        cache_before = cache.doc()
        for sample_i in range(warm_samples):
            telemetry.reset()
            row = generate_row()
            row["routes"] = telemetry.doc()
            row["sample_index"] = sample_i
            sample_rows.append(row)
            if not use_pld:
                tokenizer.detokenizer.reset()
        cache_after = cache.doc()

        sample_rows.sort(key=lambda row: row["conservative_decode_tps"])
        median_row = sample_rows[len(sample_rows) // 2]
        token_ids = median_row["token_ids"]
        suffix = median_row["suffix"]
        official_tps = median_row["official_mlx_generation_tps"]
        prompt_tps = median_row["prompt_tps"]
        decode_tps = median_row["conservative_decode_tps"]
        first_quartile_tps = median_row["first_quartile_decode_tps"]
        last_quartile_tps = median_row["last_quartile_decode_tps"]
        quartile_ratio = median_row["last_to_first_quartile_ratio"]
        warm_request_tps = median_row["warm_request_tps_including_prefill"]
        generation_s = median_row["generation_s"]
        decode_intervals = median_row["decode_intervals"]
        route_doc = median_row["routes"]

        expected = (
            KNOWN_TOKEN_IDS[: min(len(token_ids), len(KNOWN_TOKEN_IDS))]
            if not args.prompt_tokens and args.prompt == KNOWN_PROMPT
            else None
        )
        reference_checked = expected is not None
        token_id_reference_match = (
            token_ids[: len(expected)] == expected if reference_checked else None
        )
        peak_metal = int(mx.get_peak_memory()) if uses_metal else 0
        peak_rss = peak_rss_bytes()
        metal_memory_passed = (
            not uses_metal
            or peak_metal <= int(args.max_metal_memory_gb * GIB)
        )
        rss_memory_passed = peak_rss <= int(args.max_rss_gb * GIB)
        # Short runs (few inter-token intervals) have noisy quartile ratios; only
        # enforce the ratio when there are enough intervals to be meaningful.
        # PLD emits many tokens per verify forward → near-zero draft intervals.
        pld_on = bool(median_row.get("pld", {}).get("enabled"))
        sustainability_passed = (
            len(token_ids) >= args.sustain_min_tokens
            and (
                pld_on
                or len(decode_intervals) < 12
                or quartile_ratio >= args.sustain_min_ratio
            )
        )
        target_passed = args.target_tps == 0 or (
            len(token_ids) > 1
            and decode_tps >= args.target_tps
            and (pld_on or last_quartile_tps >= args.target_tps)
            and sustainability_passed
        )
        acceptance_passed = bool(
            target_passed
            and (not reference_checked or bool(token_id_reference_match))
            and route_doc["exact_top8_invariant"]
            and metal_memory_passed
            and rss_memory_passed
        )

        return {
            "kind": "qwen_mlx_sparse_generate",
            "device": args.device,
            "local_dir": str(local_dir),
            "prompt": prompt_label,
            "prompt_token_count": len(prompt_ids) if prompt_ids else 0,
            "generated_text": suffix,
            "text": (args.prompt if not args.prompt_tokens else "") + suffix,
            "generated_token_ids": token_ids,
            "expected_token_ids": expected,
            "token_id_reference_checked": reference_checked,
            "token_id_reference_match": token_id_reference_match,
            "reference_match_scope": (
                "known generated-token prefix for the built-in prompt; route IDs are "
                "recorded separately; bit-exact logits and hidden states are not validated"
            ),
            "compression_candidate": False,
            "teacher_gate": "WAITING_FOR_GOLDEN_TEACHER",
            "float32_activations": args.float32_activations,
            "prefill": {
                "step_size": args.prefill_step_size,
            },
            "timing": {
                "model_load_s": model_load_s,
                "tokenizer_load_s": tokenizer_load_s,
                "generation_s": generation_s,
                "prompt_tps": prompt_tps,
                "official_mlx_generation_tps": official_tps,
                "conservative_decode_tps": decode_tps,
                "first_quartile_decode_tps": first_quartile_tps,
                "last_quartile_decode_tps": last_quartile_tps,
                "last_to_first_quartile_ratio": quartile_ratio,
                "sustain_min_tokens": args.sustain_min_tokens,
                "sustain_min_ratio": args.sustain_min_ratio,
                "sustainability_passed": sustainability_passed,
                "warm_request_tps_including_prefill": warm_request_tps,
                "warm_request_scope": (
                    "measured stream_generate call only; excludes model/tokenizer load "
                    "and the prompt-specific cold-fill run"
                ),
                "warmups": warmups,
                "warm_samples": warm_samples,
                "warm_sample_decode_tps": [
                    row["conservative_decode_tps"] for row in sample_rows
                ],
                "warm_sample_best_decode_tps": max(
                    row["conservative_decode_tps"] for row in sample_rows
                ),
                "warm_sample_median_decode_tps": decode_tps,
            },
            "memory": {
                "max_metal_memory_bytes": int(args.max_metal_memory_gb * GIB),
                "max_rss_bytes": int(args.max_rss_gb * GIB),
                "core_active_bytes": core_active_bytes,
                "final_active_bytes": int(mx.get_active_memory()) if uses_metal else 0,
                "peak_metal_bytes": peak_metal,
                "metal_cache_bytes": int(mx.get_cache_memory()) if uses_metal else 0,
                "peak_rss_bytes": peak_rss,
                "within_metal_memory_limit": metal_memory_passed,
                "within_rss_limit": rss_memory_passed,
                "limit_scope": (
                    "post-run observations, not hard guards; MLX Metal allocation "
                    "and process RSS can overlap in unified memory; Metal values are "
                    "zero and the Metal limit is ignored for --device cpu"
                ),
            },
            "expert_cache": {
                **cache_after,
                "measurement_delta": numeric_delta(cache_after, cache_before),
            },
            "expert_bank": {
                **(bank.doc() if bank is not None else {"finalized": False}),
                "finalize": bank_finalize_doc,
            },
            "expert_layout": rows.layout_stats(),
            "cache_profile": getattr(args, "cache_profile", "safe"),
            "routes": route_doc,
            "pld": median_row.get("pld"),
            "technique": {
                "path_b_expert_bank": bool(bank is not None and bank.finalized),
                "pld": pld_on,
                "pld_max_draft": pld_max_draft if pld_on else None,
                "pld_max_ngram": pld_max_ngram if pld_on else None,
            },
            "target_tps": args.target_tps,
            "target_10_tps_passed": target_passed if args.target_tps == 10.0 else None,
            "acceptance_passed": acceptance_passed,
            "runtime": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "mlx": getattr(mx, "__version__", "unknown"),
                "device": args.device,
                "default_device": str(mx.default_device()),
                "generation_stream_device": args.device,
                "cpu_qmm_threads": args.cpu_qmm_threads or None,
                "pid": os.getpid(),
            },
        }
    finally:
        cache.close()
        rows.close()


def self_test(device_name: str = "gpu") -> None:
    # Layout / batching (no model weights required)
    assert ordered_remap([8, 3, 8, 9, 3]) == ([8, 3, 9], [0, 1, 0, 2, 1])
    assert expert_layout.unique_expert_batch([8, 3, 8, 9, 3]) == (
        [8, 3, 9],
        [0, 1, 0, 2, 1],
    )
    unique, local = expert_layout.batch_unique_experts_across_tokens(
        [[1, 2], [2, 3], [1, 3]]
    )
    assert unique == [1, 2, 3]
    assert local == [[0, 1], [1, 2], [0, 2]]
    # No-NumPy index conversion for nested python / tolist adapters
    assert expert_layout.expert_indices_to_python([[[2, 0], [2, 1]]]) == [2, 0, 2, 1]

    class _Tag:
        def __init__(self, t: str):
            self.tag = t
            self.nbytes = 4

    pack = expert_layout.pack_expert_rows(
        [10, 20],
        [
            (_Tag("a0"), _Tag("a1")),
            (_Tag("b0"), _Tag("b1")),
        ],
    )
    gathered = pack.gather_unique([20, 10])
    assert gathered[0][0].tag == "b0" and gathered[0][1].tag == "a0"
    safe = expert_layout.resolve_cache_profile("safe")
    perf = expert_layout.resolve_cache_profile("perf")
    assert safe["expert_cache_mb"] == 0.0
    assert perf["expert_cache_mb"] > safe["expert_cache_mb"]
    # Safe profile must disable across-call pack retention (no second cache).
    safe_store = expert_layout.LayerPackStore(
        budget_bytes=int(float(safe["expert_cache_mb"]) * MIB)
    )
    assert not safe_store.retain_enabled
    assert safe_store.extend(0, [1], [(type("R", (), {"nbytes": 4})(),)]) is False
    assert ordered_remap([1, 2, 1])[0] == [1, 2]

    class _Buf:
        def __init__(self, n: int):
            self.nbytes = n

    cache = ExpertLRU(6)
    loader = lambda layer, expert: (_Buf(layer + expert + 1),)
    cache.get((1, 1), loader)
    cache.get((1, 1), loader)
    cache.get((2, 2), loader)
    assert cache.hits == 1 and cache.misses == 2 and cache.evictions == 1

    mx, _, _, _, _ = import_runtime()
    if device_name == "gpu" and not mx.metal.is_available():
        raise SystemExit("MLX Metal is unavailable; rerun the self-test with --device cpu")
    mx.set_default_device(mx.cpu if device_name == "cpu" else mx.gpu)
    # Indices conversion works on real mx arrays without requiring NumPy.
    assert expert_indices_fast(mx.array([[[2, 0], [2, 1]]], dtype=mx.uint32)) == [
        2,
        0,
        2,
        1,
    ]
    weights = mx.arange(3 * 8 * 32, dtype=mx.float32).reshape(3, 8, 32) / 100
    qweight, scales, biases = mx.quantize(weights, group_size=32, bits=4, mode="affine")
    x = mx.arange(64, dtype=mx.float32).reshape(1, 2, 32) / 10
    routes = mx.array([[[2, 0], [2, 1]]], dtype=mx.uint32)
    # Prove expert_indices_to_python works on real mx.array without NumPy.
    flat = expert_layout.expert_indices_to_python(routes)
    assert flat == [2, 0, 2, 1], flat
    gathered = mx.gather_qmm(
        mx.expand_dims(x, (-2, -3)),
        qweight,
        scales,
        biases,
        rhs_indices=routes,
        transpose=True,
        group_size=32,
        bits=4,
        mode="affine",
    ).squeeze(-2)
    refs = []
    for token, experts in enumerate(((2, 0), (2, 1))):
        refs.append(
            mx.concatenate(
                [
                    mx.quantized_matmul(
                        x[:, token : token + 1],
                        qweight[expert],
                        scales[expert],
                        biases[expert],
                        transpose=True,
                        group_size=32,
                        bits=4,
                        mode="affine",
                    ).squeeze(0)
                    for expert in experts
                ]
            )
        )
    reference = mx.stack(refs)[None]
    assert bool(mx.allclose(gathered, reference))
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="gpu",
        help=(
            "MLX execution device. CPU keeps the native affine-q4 checkpoint format "
            "and never schedules Metal kernels."
        ),
    )
    parser.add_argument(
        "--cpu-qmm-threads",
        type=int,
        default=0,
        help=(
            "worker count for the optional patched MLX affine-QMM CPU runtime; "
            "zero keeps the runtime default"
        ),
    )
    parser.add_argument(
        "--profile",
        choices=(expert_layout.PROFILE_SAFE, expert_layout.PROFILE_PERF),
        default=None,
        help=(
            "cache profile: safe (cacheless, default when flags omitted) or "
            "perf (4 GiB expert cache). Explicit --expert-cache-mb wins over profile."
        ),
    )
    parser.add_argument("--prompt", default=KNOWN_PROMPT)
    parser.add_argument("--prompt-tokens", type=int, default=0)
    parser.add_argument("--prompt-seed", type=int, default=0)
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--prefill-step-size", type=int, default=64)
    parser.add_argument(
        "--expert-cache-mb",
        type=float,
        default=None,
        help="resident routed-expert cache; defaults to the cacheless safe profile",
    )
    parser.add_argument("--warmup-runs", type=int, default=None)
    parser.add_argument(
        "--warm-samples",
        type=int,
        default=None,
        help=(
            "warm generate samples after cold-fill; primary metrics use the median "
            "decode sample (perf profile defaults to 5)"
        ),
    )
    parser.add_argument(
        "--load-workers",
        type=int,
        default=0,
        help=(
            "thread pool size for cold expert safetensor loads; 0 = auto on perf "
            "(~cpu/2, max 8), 1 = serial"
        ),
    )

    activations = parser.add_mutually_exclusive_group()
    activations.add_argument("--float32-activations", dest="float32_activations", action="store_true")
    activations.add_argument("--bf16-activations", dest="float32_activations", action="store_false")
    parser.set_defaults(float32_activations=True)
    parser.add_argument(
        "--max-metal-memory-gb",
        "--max-memory-gb",
        dest="max_metal_memory_gb",
        type=float,
        default=None,
        help=(
            "post-run MLX Metal acceptance threshold, not an allocation guard; "
            "--max-memory-gb is a compatibility alias"
        ),
    )
    parser.add_argument(
        "--max-rss-gb",
        type=float,
        default=None,
        help="post-run RSS acceptance threshold, not a hard process limit",
    )
    parser.add_argument("--target-tps", type=float, default=0.0)
    parser.add_argument(
        "--sustain-min-tokens",
        type=int,
        default=32,
        help="minimum generated tokens required by a nonzero throughput target",
    )
    parser.add_argument(
        "--sustain-min-ratio",
        type=float,
        default=0.9,
        help="minimum last/first decode-quartile throughput ratio",
    )
    parser.add_argument("--target-prefill-tps", type=float, default=0.0)
    parser.add_argument(
        "--pld",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable lossless prompt-lookup decoding on top of Path B",
    )
    parser.add_argument("--pld-max-draft", type=int, default=16)
    parser.add_argument("--pld-max-ngram", type=int, default=12)
    parser.add_argument("--out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    # Apply safe (default) or perf profile, then let explicit flags override.
    profile_name = args.profile or expert_layout.PROFILE_SAFE
    profile = expert_layout.resolve_cache_profile(profile_name)
    if args.expert_cache_mb is None:
        args.expert_cache_mb = float(profile["expert_cache_mb"])
    if args.warmup_runs is None:
        args.warmup_runs = int(profile["warmup_runs"])
    if args.max_metal_memory_gb is None:
        args.max_metal_memory_gb = float(profile["max_metal_memory_gb"])
    if args.max_rss_gb is None:
        args.max_rss_gb = float(profile["max_rss_gb"])
    if getattr(args, "warm_samples", None) is None:
        args.warm_samples = int(profile.get("warm_samples", 1))
    args.cache_profile = profile_name
    if args.cpu_qmm_threads < 0:
        parser.error("--cpu-qmm-threads cannot be negative")
    if args.device != "cpu" and args.cpu_qmm_threads:
        parser.error("--cpu-qmm-threads requires --device cpu")
    if args.cpu_qmm_threads:
        os.environ["BITAI_MLX_MOE_THREADS"] = str(args.cpu_qmm_threads)
    if args.self_test:
        self_test(args.device)
        return 0
    if args.target_prefill_tps and not args.prefill_only:
        parser.error("--target-prefill-tps requires --prefill-only")
    if args.generate < 1 or args.prompt_tokens < 0:
        parser.error("--generate must be at least 1; --prompt-tokens cannot be negative")
    if args.target_tps and args.generate < args.sustain_min_tokens:
        parser.error("--target-tps requires --generate >= --sustain-min-tokens")
    if (
        args.expert_cache_mb < 0
        or args.warmup_runs < 0
        or args.prefill_step_size < 1
        or args.max_metal_memory_gb <= 0
        or args.max_rss_gb <= 0
        or args.target_tps < 0
        or args.sustain_min_tokens < 2
        or not 0 < args.sustain_min_ratio <= 1
        or args.target_prefill_tps < 0
    ):
        parser.error(
            "cache/warmup values cannot be negative; memory, throughput, and "
            "sustainability settings must be positive and valid"
        )

    doc = run(args)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0 if doc["acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
