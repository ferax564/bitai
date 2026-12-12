#!/usr/bin/env python3
"""Single launchable entrypoint for BitAi M-chip sparse MLX inference.

Wraps Qwen and LFM Path B generators plus environment health checks.

Examples:
  python3 tools/bitai_infer.py env-check
  python3 tools/bitai_infer.py self-test
  python3 tools/bitai_infer.py generate --profile safe --generate 8
  python3 tools/bitai_infer.py generate --profile perf --generate 8
  python3 tools/bitai_infer.py lfm-self-test
  python3 tools/bitai_infer.py lfm-generate --profile perf --generate 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python3 tools/bitai_infer.py` from repo root or tools/.
_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import qwen_env_check  # noqa: E402
import qwen_expert_layout as layout  # noqa: E402
import qwen_mlx_sparse_generate as sparse  # noqa: E402


def cmd_env_check(argv: list[str]) -> int:
    return qwen_env_check.main(argv)


def cmd_self_test(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bitai_infer self-test")
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu", "auto"),
        default="auto",
        help="auto prefers GPU when Metal is available, else CPU",
    )
    args, rest = parser.parse_known_args(argv)
    device = args.device
    if device == "auto":
        metal = qwen_env_check.probe_metal()
        device = "gpu" if metal.get("metal_available") else "cpu"
        print(f"self-test device={device} (auto)", file=sys.stderr)
    # Prefer Metal GPU when requested; fall back only if user chose auto and metal missing.
    return sparse.main(["--device", device, "--self-test", *rest])


def cmd_generate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bitai_infer generate")
    parser.add_argument(
        "--profile",
        choices=(layout.PROFILE_SAFE, layout.PROFILE_PERF),
        default=layout.PROFILE_SAFE,
        help="safe (default, cacheless) or perf (larger expert cache)",
    )
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument(
        "--pld",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="lossless prompt-lookup decoding on top of Qwen Path B",
    )
    # Parse known profile/device first so remaining flags pass through to sparse.
    args, rest = parser.parse_known_args(argv)
    profile = layout.resolve_cache_profile(args.profile)
    # Strip flags owned by the profile so profile defaults apply unless the
    # user also passed them after --profile (we drop duplicates for argparse).
    owned = {
        "--expert-cache-mb",
        "--warmup-runs",
        "--max-metal-memory-gb",
        "--max-memory-gb",
        "--max-rss-gb",
        "--device",
        "--profile",
    }
    cleaned_rest: list[str] = []
    skip_next = False
    for i, tok in enumerate(rest):
        if skip_next:
            skip_next = False
            continue
        if tok in owned:
            if i + 1 < len(rest) and not rest[i + 1].startswith("-"):
                skip_next = True
            continue
        cleaned_rest.append(tok)
    forwarded = [
        "--device",
        args.device,
        "--profile",
        args.profile,
        "--expert-cache-mb",
        str(profile["expert_cache_mb"]),
        "--warmup-runs",
        str(int(profile["warmup_runs"])),
        "--max-metal-memory-gb",
        str(profile["max_metal_memory_gb"]),
        "--max-rss-gb",
        str(profile["max_rss_gb"]),
        *(["--pld"] if args.pld else ["--no-pld"]),
        *cleaned_rest,
    ]
    print(
        f"profile={args.profile} expert_cache_mb={profile['expert_cache_mb']} "
        f"device={args.device} pld={args.pld}",
        file=sys.stderr,
    )
    return sparse.main(forwarded)


def cmd_lfm_self_test(argv: list[str]) -> int:
    import lfm_mlx_sparse_generate as lfm

    parser = argparse.ArgumentParser(prog="bitai_infer lfm-self-test")
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    args, rest = parser.parse_known_args(argv)
    device = args.device
    if device == "auto":
        metal = qwen_env_check.probe_metal()
        device = "gpu" if metal.get("metal_available") else "cpu"
        print(f"lfm-self-test device={device} (auto)", file=sys.stderr)
    return lfm.main(["--device", device, "--self-test", *rest])


def cmd_lfm_generate(argv: list[str]) -> int:
    import lfm_mlx_sparse_generate as lfm

    parser = argparse.ArgumentParser(prog="bitai_infer lfm-generate")
    parser.add_argument(
        "--profile",
        choices=(layout.PROFILE_SAFE, layout.PROFILE_PERF),
        default=layout.PROFILE_PERF,
        help="perf (default for LFM Path B) or safe cacheless",
    )
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args, rest = parser.parse_known_args(argv)
    print(f"lfm profile={args.profile} device={args.device}", file=sys.stderr)
    return lfm.main(["--device", args.device, "--profile", args.profile, *rest])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="bitai_infer",
        description="BitAi M-chip sparse MLX inference (Qwen + LFM Path B)",
    )
    parser.add_argument(
        "command",
        choices=(
            "env-check",
            "self-test",
            "generate",
            "lfm-self-test",
            "lfm-generate",
            "help",
        ),
        help="env-check | self-test | generate | lfm-self-test | lfm-generate",
    )
    if not argv:
        parser.print_help()
        return 2
    # Allow `bitai_infer.py --self-test` as a convenience alias.
    if argv[0] in ("--self-test",):
        return cmd_self_test(["--device", "auto"])
    if argv[0] in ("--env-check",):
        return cmd_env_check([])

    args, rest = parser.parse_known_args(argv)
    if args.command == "help":
        parser.print_help()
        return 0
    if args.command == "env-check":
        return cmd_env_check(rest)
    if args.command == "self-test":
        return cmd_self_test(rest)
    if args.command == "generate":
        return cmd_generate(rest)
    if args.command == "lfm-self-test":
        return cmd_lfm_self_test(rest)
    if args.command == "lfm-generate":
        return cmd_lfm_generate(rest)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
