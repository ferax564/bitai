#!/usr/bin/env python3
"""Import and verify a returned official Qwen golden-teacher bundle."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


DEFAULT_LOCAL_DIR = str(Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f")
DEFAULT_ARCHIVE = "qwen3.6-official-golden-return.tar.gz"
REQUIRED_LOCAL_FILES = [
    "tools/qwen_check_golden_sanity.py",
    "tools/qwen_compare_source_to_golden.py",
    "tools/qwen_current_status.py",
    "tools/qwen_goal_gap_audit.py",
    "tools/qwen_layer3_logits_probe.py",
    "tools/qwen_memory_guard.py",
    "tools/qwen_rmsnorm_mode_probe.py",
    "tools/qwen_sparse_prefix_trace.py",
]


def clean_tar_path(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe tar path: {name}")
    return path.as_posix().rstrip("/")


def parent_dirs(path: str) -> set[str]:
    parts = PurePosixPath(path).parts
    return {"/".join(parts[:i]) for i in range(1, len(parts))}


def member_allowed(name: str, golden_dir: str, official_cache_parity: str) -> bool:
    name = clean_tar_path(name)
    golden_dir = clean_tar_path(golden_dir)
    official_cache_parity = clean_tar_path(official_cache_parity)
    allowed_dirs = parent_dirs(golden_dir) | parent_dirs(official_cache_parity)
    return (
        name in allowed_dirs
        or name == golden_dir
        or name.startswith(golden_dir + "/")
        or name == official_cache_parity
    )


def safe_extract(archive: Path, root: Path, golden_dir: str, official_cache_parity: str) -> None:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported tar entry: {member.name}")
            if not member_allowed(member.name, golden_dir, official_cache_parity):
                raise ValueError(f"unexpected tar path: {member.name}")
            target = (root / member.name).resolve()
            if not str(target).startswith(str(root) + "/"):
                raise ValueError(f"unsafe tar path: {member.name}")
            if member.isdir():
                continue
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"unreadable tar file: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source, open(target, "wb") as f:
                f.write(source.read())


def run(cmd: list[str], cwd: Path) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def repo_path(root: Path, rel_path: str) -> Path:
    return (root / clean_tar_path(rel_path)).resolve()


def import_targets(root: Path, golden_dir: str, official_cache_parity: str) -> list[Path]:
    return [repo_path(root, golden_dir), repo_path(root, official_cache_parity)]


def existing_import_targets(root: Path, golden_dir: str, official_cache_parity: str) -> list[Path]:
    return [path for path in import_targets(root, golden_dir, official_cache_parity) if path.exists()]


def remove_import_targets(root: Path, golden_dir: str, official_cache_parity: str) -> None:
    for path in import_targets(root, golden_dir, official_cache_parity):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def move_existing_import_targets(src_root: Path, dst_root: Path, golden_dir: str, official_cache_parity: str) -> None:
    for rel_path in (golden_dir, official_cache_parity):
        src = repo_path(src_root, rel_path)
        if not src.exists():
            continue
        dst = repo_path(dst_root, rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))


def copy_import_targets(src_root: Path, dst_root: Path, golden_dir: str, official_cache_parity: str) -> None:
    for rel_path in (golden_dir, official_cache_parity):
        src = repo_path(src_root, rel_path)
        dst = repo_path(dst_root, rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.is_file():
            shutil.copy2(src, dst)
        else:
            raise FileNotFoundError(f"staged import target missing: {src}")


def require_returned_files(root: Path, golden_dir: str, official_cache_parity: str) -> None:
    missing = [
        str(path)
        for path in (repo_path(root, golden_dir) / "manifest.json", repo_path(root, official_cache_parity))
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("returned archive is missing: " + ", ".join(missing))


def require_local_workspace(root: Path, required_artifacts: list[str]) -> None:
    required = REQUIRED_LOCAL_FILES + required_artifacts
    missing = [str(root / path) for path in required if not (root / clean_tar_path(path)).is_file()]
    if missing:
        raise FileNotFoundError("local import must run from the full BitAi checkout; missing: " + ", ".join(missing))


def resolve_archive(archive_arg: str, root: Path, home: Path | None = None) -> Path:
    archive = Path(archive_arg)
    if archive.is_absolute():
        return archive
    archive = root / archive
    if archive.is_file() or archive_arg != DEFAULT_ARCHIVE:
        return archive
    home = home or Path.home()
    hits = [p for p in (archive, home / "Downloads" / DEFAULT_ARCHIVE, home / "Desktop" / DEFAULT_ARCHIVE) if p.is_file()]
    if len(hits) > 1:
        raise RuntimeError("multiple return archives found: " + ", ".join(str(p) for p in hits))
    return hits[0] if hits else archive


def stage_and_commit(
    archive: Path,
    root: Path,
    golden_dir: str,
    official_cache_parity: str,
    existing: list[Path],
    validate_stage,
) -> None:
    with tempfile.TemporaryDirectory() as d:
        stage = Path(d) / "return"
        safe_extract(archive, stage, golden_dir, official_cache_parity)
        require_returned_files(stage, golden_dir, official_cache_parity)
        validate_stage(stage)
        if existing:
            backup = Path(d) / "backup"
            move_existing_import_targets(root, backup, golden_dir, official_cache_parity)
        try:
            copy_import_targets(stage, root, golden_dir, official_cache_parity)
        except Exception:
            if existing:
                remove_import_targets(root, golden_dir, official_cache_parity)
                move_existing_import_targets(backup, root, golden_dir, official_cache_parity)
            raise


def current_status_cmd(
    py: str,
    args: argparse.Namespace,
    golden_dir: str,
    golden_sanity: str,
    source_vs_golden: str,
    official_cache_parity: str,
    status_out: str,
) -> list[str]:
    return [
        py,
        "tools/qwen_current_status.py",
        "--fidelity",
        args.fidelity,
        "--policy",
        "",
        "--local-source-untrusted",
        "--local-dir",
        args.local_dir,
        "--golden-dir",
        golden_dir,
        "--source-vs-golden",
        source_vs_golden,
        "--golden-sanity",
        golden_sanity,
        "--official-cache-parity",
        official_cache_parity,
        "--block-sparse-probe-plan",
        args.block_sparse_probe_plan,
        "--block-sparse-dryrun-estimate",
        args.block_sparse_dryrun_estimate,
        "--q4-native-stage-probe",
        args.q4_native_stage_probe,
        "--circuit-ledger",
        args.circuit_ledger,
        "--prompt-behavior-readout",
        args.prompt_behavior_readout,
        "--arithmetic-source-quality",
        args.arithmetic_source_quality,
        "--candidate-action-gate",
        args.candidate_action_gate,
        "--extension-profile-gate",
        args.extension_profile_gate,
        "--benchmark-prompts",
        args.benchmark_prompts,
        "--benchmark-auto-gate-summary",
        args.benchmark_auto_gate_summary,
        "--route-overlap",
        args.route_overlap,
        "--exact-runtime-invariant-smoke",
        args.exact_runtime_invariant_smoke,
        "--native-moe-layer-gate",
        args.native_moe_layer_gate,
        "--standard-runtime-matrix-coverage",
        args.standard_runtime_matrix_coverage,
        "--standard-runtime-cache-policy-selector",
        args.standard_runtime_cache_policy_selector,
        "--matrix-auto-cache-policy-runtime-smoke",
        args.matrix_auto_cache_policy_runtime_smoke,
        "--matrix-extension-policy-consistency",
        args.matrix_extension_policy_consistency,
        "--combined-auto-cache-extension-runtime-smoke",
        args.combined_auto_cache_extension_runtime_smoke,
        "--lowbit-linear-cache-summary",
        args.lowbit_linear_cache_summary,
        "--stale-ablation-audit",
        args.stale_ablation_audit,
        "--out",
        status_out,
        "--enforce-compression-gate",
    ]


def run_teacher_gate_checks(
    py: str,
    root: Path,
    args: argparse.Namespace,
    golden_dir: str,
    golden_sanity: str,
    source_vs_golden: str,
    official_cache_parity: str,
    status_out: str,
) -> None:
    run([
        py,
        "tools/qwen_check_golden_sanity.py",
        "--golden-dir",
        golden_dir,
        "--local-dir",
        args.local_dir,
        "--out",
        golden_sanity,
        "--enforce",
    ], root)
    run([
        py,
        "tools/qwen_compare_source_to_golden.py",
        "--local-dir",
        args.local_dir,
        "--golden-dir",
        golden_dir,
        "--rmsnorm-mode",
        args.rmsnorm_mode,
        "--out",
        source_vs_golden,
        "--enforce",
    ], root)
    run(current_status_cmd(py, args, golden_dir, golden_sanity, source_vs_golden, official_cache_parity, status_out), root)


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        good = root / "good.tar.gz"
        (root / "src/golden/qwen3.6-official").mkdir(parents=True)
        (root / "src/golden/qwen3.6-official/manifest.json").write_text("{}", encoding="utf-8")
        (root / "src/docs/plans").mkdir(parents=True)
        (root / "src/docs/plans/qwen3.6-official-cache-parity.json").write_text("{}", encoding="utf-8")
        with tarfile.open(good, "w:gz") as tar:
            tar.add(root / "src/golden", arcname="golden")
            tar.add(root / "src/docs", arcname="docs")
        safe_extract(good, root / "out", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        assert (root / "out/golden/qwen3.6-official/manifest.json").is_file()
        require_returned_files(root / "out", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        assert len(existing_import_targets(root / "out", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")) == 2
        copy_import_targets(root / "out", root / "copied", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        require_returned_files(root / "copied", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        validated = []
        stage_and_commit(
            good,
            root / "txn",
            "golden/qwen3.6-official",
            "docs/plans/qwen3.6-official-cache-parity.json",
            [],
            lambda stage: validated.append((stage / "golden/qwen3.6-official/manifest.json").is_file()),
        )
        assert validated == [True]
        require_returned_files(root / "txn", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        try:
            stage_and_commit(
                good,
                root / "failed-txn",
                "golden/qwen3.6-official",
                "docs/plans/qwen3.6-official-cache-parity.json",
                [],
                lambda _stage: (_ for _ in ()).throw(RuntimeError("fail")),
            )
            raise AssertionError("failed staged validation committed files")
        except RuntimeError:
            pass
        assert not (root / "failed-txn/golden/qwen3.6-official/manifest.json").exists()
        old_root = root / "old"
        (old_root / "golden/qwen3.6-official").mkdir(parents=True)
        (old_root / "golden/qwen3.6-official/manifest.json").write_text("old", encoding="utf-8")
        (old_root / "docs/plans").mkdir(parents=True)
        (old_root / "docs/plans/qwen3.6-official-cache-parity.json").write_text("old", encoding="utf-8")
        try:
            stage_and_commit(
                good,
                old_root,
                "golden/qwen3.6-official",
                "docs/plans/qwen3.6-official-cache-parity.json",
                existing_import_targets(old_root, "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json"),
                lambda _stage: (_ for _ in ()).throw(RuntimeError("fail")),
            )
            raise AssertionError("failed overwrite validation replaced files")
        except RuntimeError:
            pass
        assert (old_root / "golden/qwen3.6-official/manifest.json").read_text(encoding="utf-8") == "old"
        try:
            stage_and_commit(
                good,
                old_root,
                "golden/qwen3.6-official",
                "docs/plans/qwen3.6-official-cache-parity.json",
                existing_import_targets(old_root, "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json"),
                lambda _stage: shutil.rmtree(_stage / "docs"),
            )
            raise AssertionError("failed overwrite copy did not raise")
        except FileNotFoundError:
            pass
        assert (old_root / "golden/qwen3.6-official/manifest.json").read_text(encoding="utf-8") == "old"
        assert (old_root / "docs/plans/qwen3.6-official-cache-parity.json").read_text(encoding="utf-8") == "old"
        remove_import_targets(root / "out", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        assert not existing_import_targets(root / "out", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        safe_extract(good, root / "out", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")

        bad = root / "bad.tar.gz"
        evil = root / "evil"
        evil.write_text("x", encoding="utf-8")
        with tarfile.open(bad, "w:gz") as tar:
            tar.add(evil, arcname="../evil")
        try:
            safe_extract(bad, root / "out2", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
            raise AssertionError("unsafe tar path accepted")
        except ValueError:
            pass
        unexpected = root / "unexpected.tar.gz"
        with tarfile.open(unexpected, "w:gz") as tar:
            tar.add(evil, arcname="README.md")
        try:
            safe_extract(unexpected, root / "out3", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
            raise AssertionError("unexpected tar path accepted")
        except ValueError:
            pass
        assert member_allowed("golden/qwen3.6-official/manifest.json", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        assert member_allowed("docs/plans/qwen3.6-official-cache-parity.json", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        assert not member_allowed("docs/plans/other.json", "golden/qwen3.6-official", "docs/plans/qwen3.6-official-cache-parity.json")
        try:
            require_returned_files(root / "out", "golden/qwen3.6-official", "missing.json")
            raise AssertionError("missing returned file accepted")
        except FileNotFoundError:
            pass
        local_artifacts = [
            "readiness.json",
            "fidelity.json",
            "block-sparse-probe-plan.json",
            "block-sparse-dryrun-estimate.json",
            "q4-native-stage-probe.json",
            "circuit-ledger.json",
            "prompt-behavior.json",
            "arithmetic-source-quality.json",
            "candidate-action-gate.json",
            "extension-profile-gate.json",
            "benchmark-prompts.jsonl",
            "benchmark-summary.json",
            "route-overlap.json",
            "thinking.md",
            "exact-runtime-invariant-smoke.json",
            "native-moe-layer-gate.json",
            "standard-runtime-matrix-coverage.json",
            "standard-runtime-cache-policy-selector-smoke.json",
            "matrix-auto-cache-policy-runtime-smoke-summary.json",
            "matrix-extension-policy-consistency.json",
            "combined-auto-cache-extension-runtime-smoke-summary.json",
            "lowbit-linear-cache-summary.json",
            "stale-ablation-audit.json",
        ]
        try:
            require_local_workspace(root / "out", local_artifacts)
            raise AssertionError("missing local workspace accepted")
        except FileNotFoundError:
            pass
        for rel in REQUIRED_LOCAL_FILES + local_artifacts:
            path = root / "out" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        require_local_workspace(root / "out", local_artifacts)
        home = root / "home"
        (home / "Downloads").mkdir(parents=True)
        (home / "Downloads" / DEFAULT_ARCHIVE).write_text("x", encoding="utf-8")
        assert resolve_archive(DEFAULT_ARCHIVE, root / "repo", home) == home / "Downloads" / DEFAULT_ARCHIVE
        (home / "Desktop").mkdir()
        (home / "Desktop" / DEFAULT_ARCHIVE).write_text("x", encoding="utf-8")
        try:
            resolve_archive(DEFAULT_ARCHIVE, root / "repo", home)
            raise AssertionError("ambiguous return archives accepted")
        except RuntimeError:
            pass
        assert resolve_archive("custom.tar.gz", root / "repo", home) == root / "repo" / "custom.tar.gz"
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default=DEFAULT_ARCHIVE)
    p.add_argument("--repo-root", default=".")
    p.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--status-out", default="docs/plans/qwen3.6-current-plain-status.json")
    p.add_argument("--goal-gap-audit-out", default="docs/plans/qwen3.6-goal-gap-audit.json")
    p.add_argument("--readiness", default="docs/plans/qwen3.6-golden-teacher-readiness.json")
    p.add_argument("--fidelity", default="docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json")
    p.add_argument("--block-sparse-probe-plan", default="docs/plans/qwen3.6-block-sparse-probe-plan.json")
    p.add_argument("--block-sparse-dryrun-estimate", default="docs/plans/qwen3.6-block-sparse-dryrun-estimate.json")
    p.add_argument("--q4-native-stage-probe", default="docs/plans/qwen3.6-q4-native-stage-probe-summary.json")
    p.add_argument("--circuit-ledger", default="docs/plans/qwen3.6-current-circuit-ledger.json")
    p.add_argument("--prompt-behavior-readout", default="docs/plans/qwen3.6-prompt-behavior-current.json")
    p.add_argument("--arithmetic-source-quality", default="docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json")
    p.add_argument("--candidate-action-gate", default="docs/plans/qwen3.6-current-candidate-action-gate.json")
    p.add_argument("--extension-profile-gate", default="docs/plans/qwen3.6-extension-pack-profile-gate.json")
    p.add_argument("--benchmark-prompts", default="docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl")
    p.add_argument("--benchmark-auto-gate-summary", default="docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json")
    p.add_argument("--route-overlap", default="docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json")
    p.add_argument("--thinking-map", default="docs/plans/qwen3.6-thinking-map-current.md")
    p.add_argument("--exact-runtime-invariant-smoke", default="docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json")
    p.add_argument("--native-moe-layer-gate", default="docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-vs-moe-layer-accumdown-compare.json")
    p.add_argument("--standard-runtime-matrix-coverage", default="docs/plans/qwen3.6-standard-runtime-matrix-coverage.json")
    p.add_argument("--standard-runtime-cache-policy-selector", default="docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json")
    p.add_argument("--matrix-auto-cache-policy-runtime-smoke", default="docs/plans/qwen3.6-matrix-auto-cache-policy-runtime-smoke-summary.json")
    p.add_argument("--matrix-extension-policy-consistency", default="docs/plans/qwen3.6-matrix-extension-policy-consistency.json")
    p.add_argument("--combined-auto-cache-extension-runtime-smoke", default="docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json")
    p.add_argument("--lowbit-linear-cache-summary", default="docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json")
    p.add_argument("--stale-ablation-audit", default="docs/plans/qwen3.6-stale-ablation-metadata-audit.json")
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    root = Path(args.repo_root).resolve()
    required_artifacts = [
        args.readiness,
        args.fidelity,
        args.block_sparse_probe_plan,
        args.block_sparse_dryrun_estimate,
        args.q4_native_stage_probe,
        args.circuit_ledger,
        args.prompt_behavior_readout,
        args.arithmetic_source_quality,
        args.candidate_action_gate,
        args.extension_profile_gate,
        args.benchmark_prompts,
        args.benchmark_auto_gate_summary,
        args.route_overlap,
        args.thinking_map,
        args.exact_runtime_invariant_smoke,
        args.native_moe_layer_gate,
        args.standard_runtime_matrix_coverage,
        args.standard_runtime_cache_policy_selector,
        args.matrix_auto_cache_policy_runtime_smoke,
        args.matrix_extension_policy_consistency,
        args.combined_auto_cache_extension_runtime_smoke,
        args.lowbit_linear_cache_summary,
        args.stale_ablation_audit,
    ]
    try:
        require_local_workspace(root, required_artifacts)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 7
    try:
        archive = resolve_archive(args.archive, root)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 4
    if not archive.is_file():
        print(f"missing archive: {archive}", file=sys.stderr)
        return 2

    existing = existing_import_targets(root, args.golden_dir, args.official_cache_parity)
    if existing and not args.overwrite:
        print("refusing to overwrite existing import targets: " + ", ".join(str(p) for p in existing), file=sys.stderr)
        return 6
    py = sys.executable

    def validate_stage(stage: Path) -> None:
        validation_dir = stage / ".validation"
        validation_dir.mkdir(parents=True, exist_ok=True)
        run_teacher_gate_checks(
            py,
            root,
            args,
            str(repo_path(stage, args.golden_dir)),
            str(validation_dir / "golden-sanity.json"),
            str(validation_dir / "source-vs-golden.json"),
            str(repo_path(stage, args.official_cache_parity)),
            str(validation_dir / "current-status.json"),
        )

    try:
        stage_and_commit(archive, root, args.golden_dir, args.official_cache_parity, existing, validate_stage)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 5
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    run_teacher_gate_checks(
        py,
        root,
        args,
        args.golden_dir,
        args.golden_sanity,
        args.source_vs_golden,
        args.official_cache_parity,
        args.status_out,
    )
    run([
        py,
        "tools/qwen_goal_gap_audit.py",
        "--status",
        args.status_out,
        "--prompt-behavior",
        args.prompt_behavior_readout,
        "--readiness",
        args.readiness,
        "--thinking-map",
        args.thinking_map,
        "--stale-ablation-audit",
        args.stale_ablation_audit,
        "--out",
        args.goal_gap_audit_out,
    ], root)
    status = json.loads((root / args.status_out).read_text(encoding="utf-8"))["compression_gate"]
    print(f"status={status['status']}")
    print(f"compression_allowed={str(status['compression_allowed']).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
