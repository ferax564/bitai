#!/usr/bin/env python3
"""Environment / health check for BitAi Qwen MLX sparse inference on Apple Silicon.

Reports Metal availability, required packages, and whether the Unsloth
Qwen3.6 MLX-4bit snapshot is present. Exits 0 when all required prereqs for
the selected device are available; non-zero with an explicit missing-prereq
report (never a stack trace for a missing model alone).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any


MODEL_CACHE_ROOT = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit"
)
REQUIRED_MODEL_FILES = ("config.json",)


def discover_local_dir(override: str = "") -> str:
    if override:
        return str(Path(override).expanduser().resolve())
    env = os.environ.get("BITAI_QWEN_LOCAL_DIR", "")
    if env:
        return str(Path(env).expanduser().resolve())

    ref = MODEL_CACHE_ROOT / "refs/main"
    if ref.is_file():
        candidate = MODEL_CACHE_ROOT / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if (candidate / "config.json").is_file():
            return str(candidate)

    snapshots = sorted((MODEL_CACHE_ROOT / "snapshots").glob("*/config.json"))
    if len(snapshots) == 1:
        return str(snapshots[0].parent)
    return ""


def _try_import(name: str) -> tuple[bool, str | None, str | None]:
    try:
        mod = __import__(name)
        version = getattr(mod, "__version__", None)
        if version is None and name == "mlx":
            try:
                import mlx.core as mx  # noqa: F401

                version = getattr(mx, "__version__", "present")
            except Exception:
                version = "present"
        return True, version if version is None else str(version), None
    except Exception as exc:  # ImportError and optional native load errors
        return False, None, f"{type(exc).__name__}: {exc}"


def probe_metal() -> dict[str, Any]:
    ok, ver, err = _try_import("mlx")
    if not ok:
        return {
            "mlx_import_ok": False,
            "mlx_version": None,
            "metal_available": False,
            "default_device": None,
            "error": err,
        }
    try:
        import mlx.core as mx

        metal_mod = getattr(mx, "metal", None)
        metal_available = bool(metal_mod is not None and metal_mod.is_available())
        default_device = str(mx.default_device())
        device_info = {}
        if hasattr(mx, "device_info"):
            try:
                device_info = dict(mx.device_info()) if callable(mx.device_info) else {}
            except Exception:
                device_info = {}
        return {
            "mlx_import_ok": True,
            "mlx_version": ver,
            "metal_available": metal_available,
            "default_device": default_device,
            "device_info": device_info,
            "error": None,
        }
    except Exception as exc:
        return {
            "mlx_import_ok": True,
            "mlx_version": ver,
            "metal_available": False,
            "default_device": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_packages() -> dict[str, Any]:
    packages = {}
    for name in ("mlx", "mlx_lm", "safetensors", "ml_dtypes"):
        ok, ver, err = _try_import(name)
        packages[name] = {"ok": ok, "version": ver, "error": err}
    return packages


def probe_model(local_dir: str) -> dict[str, Any]:
    path = Path(local_dir) if local_dir else Path("")
    present = path.is_dir() and all((path / name).is_file() for name in REQUIRED_MODEL_FILES)
    shards = sorted(path.glob("model*.safetensors")) if path.is_dir() else []
    return {
        "local_dir": str(path) if local_dir else "",
        "present": present,
        "config_present": (path / "config.json").is_file() if path else False,
        "shard_count": len(shards),
        "missing_prereq": (
            None
            if present
            else (
                "model snapshot not found; run "
                "'hf download unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit' or set "
                "BITAI_QWEN_LOCAL_DIR / --local-dir"
            )
        ),
    }


def run_env_check(
    local_dir: str = "",
    require_metal: bool = False,
    require_model: bool = False,
    require_mlx: bool = True,
) -> dict[str, Any]:
    """Build a structured health report.

    Exit policy (applied by main):
    - missing optional model alone → non-zero only if require_model
    - missing mlx packages → non-zero if require_mlx
    - metal unavailable → non-zero only if require_metal
    Never raises for missing model alone.
    """
    discovered = discover_local_dir(local_dir)
    packages = probe_packages()
    metal = probe_metal()
    model = probe_model(discovered)

    missing: list[str] = []
    if require_mlx:
        for name in ("mlx", "mlx_lm", "safetensors"):
            if not packages.get(name, {}).get("ok"):
                missing.append(f"package:{name}")
    if require_metal and not metal.get("metal_available"):
        missing.append("metal_unavailable")
    if require_model and not model.get("present"):
        missing.append("model_snapshot")

    ready_for_gpu = bool(
        packages.get("mlx", {}).get("ok")
        and packages.get("mlx_lm", {}).get("ok")
        and packages.get("safetensors", {}).get("ok")
        and metal.get("metal_available")
        and model.get("present")
    )
    ready_for_cpu_self_test = bool(
        packages.get("mlx", {}).get("ok") and packages.get("mlx_lm", {}).get("ok")
    )

    return {
        "kind": "qwen_mlx_env_check",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "packages": packages,
        "metal": metal,
        "model": model,
        "ready_for_gpu_inference": ready_for_gpu,
        "ready_for_cpu_self_test": ready_for_cpu_self_test,
        "missing_prereqs": missing,
        "ok": len(missing) == 0,
        "hints": {
            "install_mlx_metal": (
                "python3 -m pip install -r requirements-mlx.txt  "
                "# default: Metal-capable mlx; do not force MLX_BUILD_METAL=OFF"
            ),
            "optional_cpu_parallel_profile": (
                "./tools/build_mlx_cpu_parallel.sh  # optional CPU-only patched build"
            ),
            "download_model": "hf download unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BitAi Qwen MLX environment check")
    parser.add_argument("--local-dir", default="")
    parser.add_argument(
        "--require-metal",
        action="store_true",
        help="fail if Metal is not available",
    )
    parser.add_argument(
        "--require-model",
        action="store_true",
        help="fail if the Unsloth Qwen3.6 MLX-4bit snapshot is missing",
    )
    parser.add_argument(
        "--require-mlx",
        action="store_true",
        default=True,
        help="fail if mlx / mlx_lm / safetensors cannot be imported (default)",
    )
    parser.add_argument(
        "--no-require-mlx",
        action="store_false",
        dest="require_mlx",
        help="do not fail solely because mlx packages are missing",
    )
    parser.add_argument("--out", default="", help="write JSON report to this path")
    parser.add_argument(
        "--json",
        action="store_true",
        help="print full JSON report to stdout",
    )
    args = parser.parse_args(argv)

    report = run_env_check(
        local_dir=args.local_dir,
        require_metal=args.require_metal,
        require_model=args.require_model,
        require_mlx=args.require_mlx,
    )

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    if args.json or not args.out:
        print(text, end="")

    if report["ok"]:
        print(
            "env-check ok: "
            f"metal={report['metal'].get('metal_available')} "
            f"model_present={report['model'].get('present')} "
            f"gpu_ready={report['ready_for_gpu_inference']}",
            file=sys.stderr,
        )
        return 0

    missing = ", ".join(report["missing_prereqs"]) or "unknown"
    print(f"missing-prereq: {missing}", file=sys.stderr)
    if "model_snapshot" in report["missing_prereqs"]:
        print(report["model"]["missing_prereq"], file=sys.stderr)
    if "metal_unavailable" in report["missing_prereqs"]:
        print(
            "Metal unavailable: install Metal-capable mlx via requirements-mlx.txt "
            "(do not use the optional CPU-only MLX_BUILD_METAL=OFF profile for GPU work)",
            file=sys.stderr,
        )
    for name, info in report["packages"].items():
        if not info.get("ok") and f"package:{name}" in report["missing_prereqs"]:
            print(f"package missing: {name} ({info.get('error')})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
