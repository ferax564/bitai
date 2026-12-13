#!/usr/bin/env python3
"""Experiment A: low-bit output head for slvDev/esp32-ai (28.9M PLE TinyStories LM).

The shipped ESP32-S3 runtime spends ~59 of 95 ms/token in the tied output head,
which is PSRAM-bandwidth-bound (2.43 MB int8 read per token). BitAi's ESP8266EX
result says bytes per token, not multiplies, decide MCU speed. This script tests
whether the head can be stored at 2 bits or ternary without losing quality.

Only the head is trained (QAT with a straight-through estimator). Every other
weight is the released 4-bit model.bin, dequantized exactly as the C runtime
does, and frozen. The input embedding stays int4 (it is read one row per token,
so it costs nothing to keep), which unties it from the head.

Subcommands
  prepare  download the first 300 MiB of TinyStories + TinyStories-valid.txt,
           tokenize with the released tokenizer, write train/val/valid2 bins
  run      evaluate PTQ and QAT arms, write one JSON per arm
  report   summarise the arm JSONs against the pre-registered gates

Pre-registered gates: tools/esp32ai_head/GATES.md (written before any run).
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TOKENIZER_SHA = "4e28163669f2249af31a528a54fc25064dcbd0a34edbfa7bedb16d2d600ec7ae"
MODEL_SHA = "1d8326c05c383ccfa615f5455575802817cb453dbc7ab28875d41a9dbb45477e"
TS_TRAIN = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
TS_VALID = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
SLICE_BYTES = 300 * 1024 * 1024  # identical to esp32-ai research/tinystories/prepare.py
VAL_FRACTION = 0.005
PSRAM_MBPS = 60.7  # measured by esp32-ai on the N16R8 (RESULTS.md)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- data
def cmd_prepare(a):
    import requests
    from tokenizers import Tokenizer

    out = Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    if sha256(a.tokenizer) != TOKENIZER_SHA:
        raise SystemExit("tokenizer.json is not the released one")
    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")

    def fetch(url, dst, limit=None):
        if dst.exists() and (limit is None or dst.stat().st_size == limit):
            return
        got = 0
        with requests.get(url, stream=True, timeout=60) as r, open(dst, "wb") as f:
            r.raise_for_status()
            for ch in r.iter_content(1 << 20):
                if limit is not None and got + len(ch) > limit:
                    ch = ch[: limit - got]
                f.write(ch)
                got += len(ch)
                if limit is not None and got >= limit:
                    break
        print(f"downloaded {dst} ({got / 1e6:.0f} MB)", flush=True)

    def encode(text):
        docs = [d for d in text.split("<|endoftext|>") if d.strip()]
        ids = []
        for i in range(0, len(docs), 20000):
            for enc in tok.encode_batch(docs[i : i + 20000]):
                ids.extend(enc.ids)
                ids.append(eot)
        return np.array(ids, dtype=np.uint16)

    raw = out / "tinystories-train-first-300MiB.txt"
    fetch(TS_TRAIN, raw, SLICE_BYTES)
    text = raw.read_text(encoding="utf-8", errors="ignore")
    text = text[: text.rfind("<|endoftext|>") + len("<|endoftext|>")]
    arr = encode(text)
    n_val = int(len(arr) * VAL_FRACTION)
    arr[:-n_val].tofile(out / "train.bin")
    arr[-n_val:].tofile(out / "val.bin")  # same split rule as esp32-ai prepare.py
    print(f"train {len(arr) - n_val:,} / val {n_val:,} tokens")

    rv = out / "TinyStories-valid.txt"
    fetch(TS_VALID, rv)
    v2 = encode(rv.read_text(encoding="utf-8", errors="ignore"))
    v2.tofile(out / "valid2.bin")
    print(f"valid2 (official TinyStories-valid) {len(v2):,} tokens")


# --------------------------------------------------------------------------- model
def load_released(model_bin, esp32ai_src):
    """Parse esp32-ai model.bin (format v1) into a dequantized TinyLM.

    Mirrors runtime/llm.h llm_bind(): ragged int4 nibbles (code-8), one fp16
    scale per group along the last dim, tensors in the exporter's fixed order.
    """
    sys.path.insert(0, str(esp32ai_src))
    from model import Config, TinyLM  # noqa: E402

    buf = open(model_bin, "rb").read()
    magic, ver, hbytes, flags = struct.unpack_from("<IIII", buf, 0)
    assert magic == 0x00454C50 and ver == 1 and flags & 1, "unexpected model.bin header"
    vocab, out_vocab = struct.unpack_from("<II", buf, 16)
    D, L, H, Fh, P, S, G = struct.unpack_from("<7i", buf, 24)
    (theta,) = struct.unpack_from("<f", buf, 52)
    off = hbytes

    def q(rows, cols):
        nonlocal off
        (g,) = struct.unpack_from("<i", buf, off)
        off += 4
        rb = (cols + 1) // 2
        packed = np.frombuffer(buf, np.uint8, rows * rb, off).reshape(rows, rb)
        off += rows * rb
        ng = (cols + g - 1) // g
        sc = np.frombuffer(buf, np.float16, rows * ng, off).reshape(rows, ng).astype(np.float32)
        off += rows * ng * 2
        codes = np.empty((rows, rb * 2), np.int16)
        codes[:, 0::2] = packed & 0xF
        codes[:, 1::2] = packed >> 4
        w = (codes[:, :cols] - 8).astype(np.float32)
        for gi in range(ng):
            w[:, gi * g : (gi + 1) * g] *= sc[:, gi : gi + 1]
        return torch.from_numpy(w)

    def f(n):
        nonlocal off
        t = torch.from_numpy(np.frombuffer(buf, np.float32, n, off).copy())
        off += 4 * n
        return t

    sd = {}
    sd["tok_emb.weight"] = q(vocab, D)
    sd["ple_model_proj.weight"] = q(L * P, D)
    sd["ple_proj_norm.weight"] = f(P)
    sd["ple_table.weight"] = q(vocab, L * P)
    for i in range(L):
        p = f"blocks.{i}."
        sd[p + "attn_norm.weight"] = f(D)
        sd[p + "attn.qkv.weight"] = q(3 * D, D)
        sd[p + "attn.proj.weight"] = q(D, D)
        sd[p + "ffn_norm.weight"] = f(D)
        sd[p + "ffn.gate.weight"] = q(Fh, D)
        sd[p + "ffn.up.weight"] = q(Fh, D)
        sd[p + "ffn.down.weight"] = q(D, Fh)
        sd[p + "ple_gate.weight"] = q(P, D)
        sd[p + "ple_proj.weight"] = q(D, P)
        sd[p + "ple_norm.weight"] = f(D)
    sd["out_norm.weight"] = f(D)
    assert off == len(buf), f"parsed {off} of {len(buf)} bytes"
    sd["head.weight"] = sd["tok_emb.weight"]

    cfg = Config(arm="ple", vocab_size=vocab, d_model=D, n_layers=L, n_heads=H,
                 ffn_hidden=Fh, seq_len=S, ple_dim=P, rope_theta=theta)
    m = TinyLM(cfg)
    m.load_state_dict(sd)
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m, out_vocab


@torch.no_grad()
def hidden(m, idx):
    """TinyLM.forward up to (and including) out_norm, without the head."""
    cfg = m.cfg
    x = m.tok_emb(idx)
    B, T = idx.shape
    ple = m.ple_model_proj(x) * (cfg.d_model ** -0.5)
    ple = m.ple_proj_norm(ple.view(B, T, cfg.n_layers, cfg.ple_dim))
    table = m.ple_table(idx).view(B, T, cfg.n_layers, cfg.ple_dim)
    ple = (ple + table * (cfg.ple_dim ** 0.5)) * (2 ** -0.5)
    for i, blk in enumerate(m.blocks):
        x = blk(x, m.cos, m.sin, ple[:, :, i])
    return m.out_norm(x)


# --------------------------------------------------------------------------- head formats
def _groups(w, g):
    V, D = w.shape
    g = D if g in (0, None) else g
    assert D % g == 0
    return w.reshape(V, D // g, g), g


def quant_head(w, fmt, g):
    """Return the dequantized head for a storage format. Pure function of w."""
    x, g = _groups(w, g)
    if fmt == "int4":  # esp32-ai's own: symmetric, absmax/7, fp16 scale
        s = (x.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-8).half().float()
        qv = torch.clamp(torch.round(x / s), -7, 7)
    elif fmt == "int2":  # 4 uniform levels {-1.5,-0.5,0.5,1.5}*s, s = rms
        s = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8).half().float()
        qv = torch.clamp(torch.floor(x / s), -2, 1) + 0.5
    elif fmt == "tern":  # BitNet b1.58 absmean ternary
        s = x.abs().mean(-1, keepdim=True).clamp_min(1e-8).half().float()
        qv = torch.clamp(torch.round(x / s), -1, 1)
    else:
        raise ValueError(fmt)
    return (qv * s).reshape(w.shape)


def head_bytes(fmt, g, V, D):
    g = D if g in (0, None) else g
    scales = 2 * (D // g)
    data = {"int8": D, "int4": (D + 1) // 2, "int2": (D + 3) // 4,
            "tern": math.ceil(D / 5), "tern4": math.ceil(D / 4)}[fmt]
    return V * (data + (0 if fmt == "int8" else scales))


class STEHead(torch.nn.Module):
    def __init__(self, w0, fmt, g):
        super().__init__()
        self.w = torch.nn.Parameter(w0.clone())
        self.fmt, self.g = fmt, g

    def forward(self, h):
        wq = quant_head(self.w, self.fmt, self.g)
        return h @ (self.w + (wq - self.w).detach()).t()

    @torch.no_grad()
    def deployed(self):
        return quant_head(self.w, self.fmt, self.g)


# --------------------------------------------------------------------------- eval / train
def windows(data, T, limit):
    n = min((len(data) - 1) // T, limit)
    for i in range(n):
        yield i * T


@torch.no_grad()
def evaluate(m, W, data, T, limit, bs, ref_top1=None):
    """Mean NLL over non-overlapping T-token windows; also top-1 ids."""
    tot, cnt, top1, agree = 0.0, 0, [], 0
    starts = list(windows(data, T, limit))
    for b in range(0, len(starts), bs):
        ss = starts[b : b + bs]
        x = torch.from_numpy(np.stack([data[s : s + T] for s in ss]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[s + 1 : s + 1 + T] for s in ss]).astype(np.int64))
        logits = hidden(m, x) @ W.t()
        tot += F.cross_entropy(logits.reshape(-1, W.shape[0]), y.reshape(-1), reduction="sum").item()
        cnt += y.numel()
        top1.append(logits.argmax(-1).reshape(-1))
    top1 = torch.cat(top1)
    if ref_top1 is not None:
        agree = (top1 == ref_top1).float().mean().item()
    return tot / cnt, top1, agree


def lr_at(step, total, peak, warm):
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * p))


def cmd_run(a):
    torch.set_num_threads(a.threads)
    if not a.allow_other_model and sha256(a.model) != MODEL_SHA:
        raise SystemExit("model.bin is not the released one")
    m, OV = load_released(a.model, a.esp32ai_src)
    D = m.cfg.d_model
    data = Path(a.data)
    tr = np.memmap(data / "train.bin", np.uint16, mode="r")
    val = np.memmap(data / "val.bin", np.uint16, mode="r")
    v2 = np.memmap(data / "valid2.bin", np.uint16, mode="r")
    for arr in (tr, val, v2):
        assert int(arr.max()) < OV, "token id outside output vocab"
    W0 = m.tok_emb.weight[:OV].clone()  # int4-dequantized: exactly what ships
    T = m.cfg.seq_len
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    def ev(W, ref=None):
        r = {}
        for name, d in (("val", val), ("valid2", v2)):
            nll, top1, agree = evaluate(m, W, d, T, a.eval_windows, a.eval_bs,
                                        None if ref is None else ref[name])
            r[name] = {"nll": nll, "ppl": math.exp(nll), "top1_agree_vs_shipped": agree}
            r["_top1_" + name] = top1
        return r

    t0 = time.time()
    base = ev(W0)
    ref = {k: base.pop("_top1_" + k) for k in ("val", "valid2")}
    meta = {"out_vocab": OV, "d_model": D, "seq_len": T, "eval_windows": a.eval_windows,
            "model_sha256": MODEL_SHA, "tokenizer_sha256": TOKENIZER_SHA}

    def dump(name, res):
        res = {k: v for k, v in res.items() if not k.startswith("_")}
        res.update(meta)
        (outdir / f"{name}.json").write_text(json.dumps(res, indent=2))
        print(f"[{name}] val ppl {res['val']['ppl']:.3f}  valid2 ppl {res['valid2']['ppl']:.3f}  "
              f"agree {res['valid2']['top1_agree_vs_shipped']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    base.update({"arm": "shipped_int4", "kind": "baseline", "fmt": "int4", "group": 0,
                 "head_bytes": head_bytes("int4", 0, OV, D),
                 "head_bytes_runtime_int8": head_bytes("int8", 0, OV, D)})
    base["val"]["top1_agree_vs_shipped"] = base["valid2"]["top1_agree_vs_shipped"] = 1.0
    dump("shipped_int4", base)

    arms = [s.split(":") for s in a.arms.split(",")]  # fmt:group:seed
    for fmt, g, seed in arms:
        g, seed = int(g), int(seed)
        tag = f"{fmt}_g{g or D}"
        nbytes = head_bytes(fmt, g, OV, D)
        if seed == 0:  # PTQ is deterministic; do it once
            r = ev(quant_head(W0, fmt, g), ref)
            r.update({"arm": f"ptq_{tag}", "kind": "ptq", "fmt": fmt, "group": g, "head_bytes": nbytes})
            dump(f"ptq_{tag}", r)
        torch.manual_seed(seed)
        rng = np.random.default_rng(1000 + seed)
        head = STEHead(W0, fmt, g)
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        hist = []
        for step in range(a.steps):
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
            ix = rng.integers(0, len(tr) - T - 1, a.bs)
            x = torch.from_numpy(np.stack([tr[i : i + T] for i in ix]).astype(np.int64))
            y = torch.from_numpy(np.stack([tr[i + 1 : i + 1 + T] for i in ix]).astype(np.int64))
            loss = F.cross_entropy(head(hidden(m, x)).reshape(-1, OV), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == a.steps - 1:
                hist.append({"step": step, "train_nll": loss.item()})
                print(f"  {tag} s{seed} step {step} train {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        r = ev(head.deployed(), ref)
        r.update({"arm": f"qat_{tag}_s{seed}", "kind": "qat", "fmt": fmt, "group": g, "seed": seed,
                  "head_bytes": nbytes, "steps": a.steps, "bs": a.bs, "lr": a.lr,
                  "train_tokens": a.steps * a.bs * T, "history": hist})
        dump(f"qat_{tag}_s{seed}", r)


# --------------------------------------------------------------------------- report
def cmd_report(a):
    rs = {p.stem: json.loads(p.read_text()) for p in sorted(Path(a.out).glob("*.json")) if p.stem != "summary"}
    base = rs["shipped_int4"]
    b8 = base["head_bytes_runtime_int8"]
    ctrl = [r for r in rs.values() if r["kind"] == "qat" and r["fmt"] == "int4"]
    ctrl_ppl = min(r["val"]["ppl"] for r in ctrl) if ctrl else None
    rows = []
    for k, r in rs.items():
        dv = r["val"]["ppl"] / base["val"]["ppl"] - 1
        d2 = r["valid2"]["ppl"] / base["valid2"]["ppl"] - 1
        worst = max(dv, d2)
        small = r["head_bytes"] <= 0.55 * base["head_bytes"]
        if r["kind"] == "baseline" or r["fmt"] == "int4":
            verdict = "control"
        elif worst <= 0.02 and small:
            verdict = "PASS"
        elif worst > 0.05:
            verdict = "KILL"
        else:
            verdict = "NEITHER"
        rows.append({"arm": k, "kind": r["kind"], "fmt": r["fmt"], "group": r["group"],
                     "val_ppl": r["val"]["ppl"], "valid2_ppl": r["valid2"]["ppl"],
                     "d_val": dv, "d_valid2": d2,
                     "top1_agree": r["valid2"]["top1_agree_vs_shipped"],
                     "head_MB": r["head_bytes"] / 1e6,
                     "bw_floor_ms": r["head_bytes"] / 1e6 / PSRAM_MBPS * 1e3,
                     "bytes_vs_runtime_int8": r["head_bytes"] / b8,
                     "vs_int4_qat_ctrl": None if ctrl_ppl is None else r["val"]["ppl"] / ctrl_ppl - 1,
                     "verdict": verdict})
    Path(a.out, "summary.json").write_text(json.dumps(rows, indent=2))
    hdr = "| arm | val PPL | Δ val | valid2 PPL | Δ valid2 | top-1 agree | head MB | PSRAM floor ms | vs int4-QAT | verdict |"
    print(hdr + "\n|" + "---|" * 10)
    for r in rows:
        vc = "—" if r["vs_int4_qat_ctrl"] is None else f"{r['vs_int4_qat_ctrl']:+.2%}"
        print(f"| {r['arm']} | {r['val_ppl']:.3f} | {r['d_val']:+.2%} | {r['valid2_ppl']:.3f} | {r['d_valid2']:+.2%} | "
              f"{r['top1_agree']:.2%} | {r['head_MB']:.2f} | {r['bw_floor_ms']:.1f} | {vc} | {r['verdict']} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", default="data")
    p = sp.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--esp32ai-src", required=True, help="path to esp32-ai/src (model.py)")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="out")
    p.add_argument("--arms", default="int4:0:0,int2:0:0,tern:0:0,tern:32:0")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--eval-windows", type=int, default=600)
    p.add_argument("--eval-bs", type=int, default=16)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--allow-other-model", action="store_true", help="self-test only")
    p = sp.add_parser("report")
    p.add_argument("--out", default="out")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
