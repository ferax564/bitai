#!/usr/bin/env python3
"""Run a bounded native mlx_lm smoke for the local Qwen3.6 MLX checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_LOCAL_DIR = str(Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f")
GIB = 1024**3


def rss_bytes(pid: int) -> int:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out or "0") * 1024
    except Exception:
        return 0


def module_status(python: str) -> dict:
    code = """
import json
mods={}
for name in ('mlx','mlx_lm'):
    try:
        mod=__import__(name)
        mods[name]={'present': True, 'version': getattr(mod, '__version__', 'unknown')}
    except Exception as exc:
        mods[name]={'present': False, 'error': type(exc).__name__ + ': ' + str(exc)}
print(json.dumps(mods, sort_keys=True))
"""
    proc = subprocess.run([python, "-c", code], text=True, capture_output=True)
    if proc.returncode:
        return {"error": proc.stderr.strip() or proc.stdout.strip(), "present": False}
    return json.loads(proc.stdout)


def generate_code(args: argparse.Namespace) -> str:
    return f"""
import json, time
from mlx_lm import load, generate

model_path = {args.local_dir!r}
prompt = {args.prompt!r}
t0 = time.time()
model, tokenizer = load(model_path, lazy=True)
loaded_s = time.time() - t0
t1 = time.time()
text = generate(model, tokenizer, prompt=prompt, max_tokens={int(args.max_tokens)}, verbose=False)
generated_s = time.time() - t1
print(json.dumps({{'loaded_s': loaded_s, 'generated_s': generated_s, 'text': text}}, ensure_ascii=False))
"""


def run_smoke(args: argparse.Namespace) -> dict:
    modules = module_status(args.python)
    doc = {
        "kind": "qwen_mlx_runtime_smoke",
        "python": args.python,
        "local_dir": args.local_dir,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "timeout_s": args.timeout_s,
        "max_rss_limit_bytes": int(args.max_rss_gb * GIB),
        "modules": modules,
        "pass": False,
    }
    if not modules.get("mlx", {}).get("present") or not modules.get("mlx_lm", {}).get("present"):
        doc["status"] = "MLX_MISSING"
        return doc

    started = time.time()
    proc = subprocess.Popen(
        [args.python, "-c", generate_code(args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "TOKENIZERS_PARALLELISM": "false"},
    )
    max_rss = 0
    status = "RUNNING"
    while proc.poll() is None:
        max_rss = max(max_rss, rss_bytes(proc.pid))
        if max_rss > doc["max_rss_limit_bytes"]:
            proc.kill()
            status = "RSS_LIMIT"
            break
        if time.time() - started > args.timeout_s:
            proc.kill()
            status = "TIMEOUT"
            break
        time.sleep(0.25)
    stdout, stderr = proc.communicate()
    max_rss = max(max_rss, rss_bytes(proc.pid))
    doc.update({
        "status": status if status != "RUNNING" else ("OK" if proc.returncode == 0 else "FAILED"),
        "returncode": proc.returncode,
        "wall_s": time.time() - started,
        "max_rss_bytes": max_rss,
        "max_rss_within_limit": max_rss <= doc["max_rss_limit_bytes"],
        "stdout": stdout.strip()[-4000:],
        "stderr": stderr.strip()[-4000:],
    })
    if proc.returncode == 0 and doc["max_rss_within_limit"]:
        try:
            payload = json.loads(stdout)
            doc["generated_text"] = payload.get("text", "")
            doc["loaded_s"] = payload.get("loaded_s")
            doc["generated_s"] = payload.get("generated_s")
            doc["pass"] = True
        except Exception as exc:
            doc["parse_error"] = str(exc)
    return doc


def self_test() -> None:
    assert rss_bytes(os.getpid()) > 0
    assert "mlx" in module_status(sys.executable)
    ns = argparse.Namespace(local_dir="x", prompt="p", max_tokens=1)
    code = generate_code(ns)
    assert "mlx_lm" in code and "max_tokens=1" in code and "temp=" not in code
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--timeout-s", type=float, default=120.0)
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = run_smoke(args)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0 if doc.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
