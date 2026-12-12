#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Milestone 5A, Part 2 helpers: real ReLU^2 sparsity of microsoft/BitNet-b1.58-2B-4T ffn_down inputs
(bitnet.cpp, measured by tools/m5a_bitnet_sparsity_probe.cpp) + Amdahl projection for a sparse ffn_down.
Numpy only (no torch); dependency-free GGUF parser.

  --gguf-info  GGUF                      tensor byte breakdown (bytes streamed per decoded token by class)
  --extract    GGUF OUT                  raw I2_S bytes of the 30 blk.*.ffn_down.weight (2560 x 1728 B each)
  --stats      NAME=STATS.jsonl ...      per-layer % exact zeros / % zero I8_S codes (min / mean / max)
  --reorg      STATS DUMP OUT NTOK       probe dump -> token-major [tok][layer]{int8[6912], f32, i32} for the C bench
  --amdahl     KERNEL.jsonl BENCH.jsonl  end-to-end projection from measured ffn_down + measured llama-bench decode
"""
import json
import struct
import sys

import numpy as np

NL, NFF, NE = 30, 6912, 2560


# ------------------------------------------------------------------ minimal GGUF (v2/v3) reader
def gguf_tensors(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    rs = lambda: f.read(rd("Q")).decode("utf-8", "replace")
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = rd("I"), rd("Q"), rd("Q")
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t in scal:
            return rd(scal[t])
        if t == 8:
            return rs()
        if t == 9:
            it, n = rd("I"), rd("Q")
            return [val(it) for _ in range(n)]
        raise ValueError(t)

    kv = {}
    for _ in range(nkv):
        k = rs()
        v = val(rd("I"))
        kv[k] = v if not isinstance(v, list) or len(v) < 64 else f"<array {len(v)}>"
    tens = []
    for _ in range(nt):
        name = rs()
        dims = [rd("Q") for _ in range(rd("I"))]
        tens.append({"name": name, "dims": dims, "type": rd("I"), "offset": rd("Q")})
    align = int(kv.get("general.alignment", 32))
    base = (f.tell() + align - 1) // align * align
    end = f.seek(0, 2)
    offs = sorted(t["offset"] for t in tens) + [end - base]
    nxt = {o: offs[i + 1] for i, o in enumerate(offs[:-1])}
    for t in tens:
        t["bytes"] = nxt[t["offset"]] - t["offset"]     # incl. alignment padding / I2_S scale tail
        t["abs_offset"] = base + t["offset"]
    return {"version": ver, "kv": kv, "tensors": tens, "file_bytes": end}


def cls(name):
    if name.startswith("token_embd") or name.startswith("output."):
        return name.split(".")[0]
    if "ffn_down" in name and name.endswith("weight"):
        return "ffn_down"
    if any(k in name for k in ("attn_q.", "attn_k.", "attn_v.", "attn_output.", "ffn_gate.", "ffn_up.")) and name.endswith("weight"):
        return "other_ternary_matmul"
    return "norms_scales"


def gguf_info(path):
    g = gguf_tensors(path)
    by = {}
    for t in g["tensors"]:
        c = cls(t["name"])
        e = by.setdefault(c, {"n": 0, "bytes": 0, "types": set()})
        e["n"] += 1; e["bytes"] += t["bytes"]; e["types"].add(t["type"])
    for e in by.values():
        e["types"] = sorted(e["types"])
    kvs = {k: v for k, v in g["kv"].items() if not k.startswith("tokenizer.")}
    out = {"file_bytes": g["file_bytes"], "classes": by, "kv": kvs,
           "ffn_down_example": next(t for t in g["tensors"] if t["name"] == "blk.0.ffn_down.weight"),
           "token_embd": next(t for t in g["tensors"] if t["name"].startswith("token_embd")),
           "has_output_tensor": any(t["name"].startswith("output.weight") for t in g["tensors"])}
    print(json.dumps(out, indent=1, default=str))


def extract(path, out):
    g = gguf_tensors(path)
    f, o = open(path, "rb"), open(out, "wb")
    for l in range(NL):
        t = next(t for t in g["tensors"] if t["name"] == f"blk.{l}.ffn_down.weight")
        assert t["dims"] == [NFF, NE], t
        f.seek(t["abs_offset"])
        o.write(f.read(NE * NFF // 4))   # 2-bit codes only; the per-tensor scale tail is not needed for int sums
    print(json.dumps({"extracted_layers": NL, "bytes_per_layer": NE * NFF // 4, "type": t["type"]}))


# ------------------------------------------------------------------ sparsity statistics
def load_stats(p):
    return [json.loads(ln) for ln in open(p) if ln.strip()]


def stats(specs):
    res = {}
    for spec in specs:
        name, p = spec.split("=", 1)
        S = load_stats(p)
        per = {}
        for s in S:
            e = per.setdefault(s["layer"], {"ex": [], "q8": []})
            e["ex"] += [z / s["n_ff"] for z in s["zero_exact"]]
            e["q8"] += [z / s["n_ff"] for z in s["zero_q8"]]
        L = {}
        for l, e in sorted(per.items()):
            ex, q8 = np.array(e["ex"]), np.array(e["q8"])
            L[l] = {"tokens": len(ex), "exact_mean": ex.mean(), "exact_min": ex.min(), "exact_max": ex.max(),
                    "q8_mean": q8.mean(), "q8_min": q8.min(), "q8_max": q8.max(),
                    "q8_mean_excl_tok0": q8[1:].mean() if len(q8) > 1 else q8.mean()}
        allq = np.concatenate([np.array(e["q8"]) for e in per.values()])
        alle = np.concatenate([np.array(e["ex"]) for e in per.values()])
        res[name] = {"tokens": L[0]["tokens"], "layers": L,
                     "overall_exact_mean": alle.mean(), "overall_q8_mean": allq.mean(),
                     "layer_mean_q8_min": min(v["q8_mean"] for v in L.values()),
                     "layer_mean_q8_max": max(v["q8_mean"] for v in L.values()),
                     "layer_mean_exact_min": min(v["exact_mean"] for v in L.values()),
                     "layer_mean_exact_max": max(v["exact_mean"] for v in L.values())}
    print(json.dumps(res, default=float))


def reorg(statsf, dumpf, out, ntok):
    S = load_stats(statsf)
    rec = NFF + 8
    D = np.memmap(dumpf, dtype=np.uint8, mode="r")
    pos, tok0, rows_u = 0, {}, {}
    idx = {}                                # (token, layer) -> byte offset
    for s in S:
        u, l, r = s["ubatch"], s["layer"], s["rows"]
        if u not in tok0:
            tok0[u] = sum(rows_u.values())
            rows_u[u] = r
        for i in range(r):
            idx[(tok0[u] + i, l)] = pos + i * rec
        pos += r * rec
    assert pos == D.size, (pos, D.size)
    ntot = sum(rows_u.values())
    first = 1                               # skip token 0 (BOS) for the replay: it is not a decode-time row
    ntok = min(ntok, ntot - first)
    with open(out, "wb") as o:
        for t in range(first, first + ntok):
            for l in range(NL):
                o.write(D[idx[(t, l)]: idx[(t, l)] + rec].tobytes())
    print(json.dumps({"tokens_written": ntok, "tokens_in_dump": ntot, "skipped_bos": first}))


# ------------------------------------------------------------------ Amdahl
def amdahl(kf, bf):
    K = [json.loads(ln) for ln in open(kf) if ln.strip()]
    B = [json.loads(ln) for ln in open(bf) if ln.strip()]
    out = []
    for k in K:
        th = k["threads"]
        for b in B:
            if b.get("n_threads") != th or b.get("n_gen", 0) == 0:
                continue
            ms_tok = 1e3 / b["avg_ts"]
            f = k["dense_bitnet_ms_tok"] / ms_tok
            s = k["speedup_sparse_vs_dense"]
            out.append({"threads": th, "depth": b.get("n_depth", 0), "decode_tok_s": b["avg_ts"], "decode_ms_tok": ms_tok,
                        "ffn_down_dense_ms_tok": k["dense_bitnet_ms_tok"], "ffn_down_frac_f": f, "kernel_speedup_s": s,
                        "e2e_speedup": 1 / ((1 - f) + f / s), "e2e_speedup_limit_s_inf": 1 / (1 - f) if f < 1 else None})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--gguf-info":
        gguf_info(a[1])
    elif a[0] == "--extract":
        extract(a[1], a[2])
    elif a[0] == "--stats":
        stats(a[1:])
    elif a[0] == "--reorg":
        reorg(a[1], a[2], a[3], int(a[4]))
    elif a[0] == "--amdahl":
        amdahl(a[1], a[2])
    else:
        sys.exit(__doc__)
