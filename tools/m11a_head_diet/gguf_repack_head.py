#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M11a GGUF head surgery for bitnet.cpp BitNet-b1.58-2B-4T (I2_S body).

bitnet.cpp's llama-quantize refuses I2_S models, so this does the surgery by hand on the raw GGUF v3 bytes:

  repack  SRC DST --type q8_0|q4_0
      Copies the KV header and every non-`token_embd.weight` tensor VERBATIM (byte spans, so the I2_S body
      and its trailing per-tensor scales are untouched) and re-quantizes only the tied FP16 token_embd /
      lm_head with gguf-py's reference (= ggml *_ref) quantizer. Afterwards the DST file is re-parsed and
      the SHA-256 of every body tensor is asserted equal to SRC; the run aborts otherwise.

  sketch  SRC OUTDIR --ranks 128,256,512
      Exact (uncentered) truncated SVD of the FP16 token_embd E (n_vocab x n_embd) via the n_embd x n_embd
      Gram matrix in float64: E^T E = V S^2 V^T, U_r S_r = E V_r. Writes one sidecar GGUF per rank with
        m11a.v       F16  ne=[n_embd, r]   (z = V_r^T h  ==  ggml_mul_mat(m11a.v, h))
        m11a.sketch  Q8_0 ne=[r, n_vocab]  (stage-1 scores = ggml_mul_mat(m11a.sketch, z))
      consumed by tools/m11a_head_diet/bitnet_head_diet.patch via env M11A_SHORTLIST=<file>.
      --calib H.bin (hidden states dumped by the patch's M11A_DUMP on WikiText-2 *train*, never test):
      calibrated variant that minimises the expected logit error E||E h - A P^T h||^2 instead of ||E - E_r||_F:
      C = E[h h^T] (+ridge), SVD of E C^{1/2} via its Gram C^{1/2} G C^{1/2} = W S^2 W^T,
      P = C^{-1/2} W_r (stored as m11a.v), A = E C^{1/2} W_r (stored as m11a.sketch). Files: shortlist_cal_r<r>.gguf
"""
import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize, quantize

HEAD = "token_embd.weight"
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Raw:
    """Minimal GGUF v3 parser that keeps the raw KV bytes and each tensor's raw byte span."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.mm = f.read()
        b, p = self.mm, 0
        magic, ver, nt, nkv = struct.unpack_from("<4sIQQ", b, p)
        assert magic == b"GGUF" and ver == 3, (magic, ver)
        p = 24
        self.kv_start, self.kv, self.alignment = p, {}, 32
        for _ in range(nkv):
            key, p = self._str(p)
            vt = struct.unpack_from("<I", b, p)[0]
            val, p = self._val(vt, p + 4)
            self.kv[key] = val
        self.kv_end = p
        self.alignment = int(self.kv.get("general.alignment", 32))
        self.tensors = []
        for _ in range(nt):
            name, p = self._str(p)
            nd = struct.unpack_from("<I", b, p)[0]
            dims = list(struct.unpack_from("<%dQ" % nd, b, p + 4))
            p += 4 + 8 * nd
            tt, off = struct.unpack_from("<IQ", b, p)
            p += 12
            self.tensors.append({"name": name, "dims": dims, "type": tt, "offset": off})
        self.data_start = -(-p // self.alignment) * self.alignment
        offs = sorted(t["offset"] for t in self.tensors) + [len(b) - self.data_start]
        nxt = {o: offs[i + 1] for i, o in enumerate(offs[:-1])}
        for t in self.tensors:
            t["span"] = nxt[t["offset"]] - t["offset"]  # tensor bytes + alignment padding, copied verbatim

    def _str(self, p):
        n = struct.unpack_from("<Q", self.mm, p)[0]
        return bytes(self.mm[p + 8:p + 8 + n]).decode("utf-8", "replace"), p + 8 + n

    def _val(self, vt, p):
        if vt == 8:
            return self._str(p)
        if vt == 9:
            at, n = struct.unpack_from("<IQ", self.mm, p)
            p += 12
            out = []
            for _ in range(n):
                v, p = self._val(at, p)
                out.append(v)
            return (out if n <= 16 else "<array n=%d>" % n), p
        fmt = _SCALAR[vt]
        return struct.unpack_from(fmt, self.mm, p)[0], p + struct.calcsize(fmt)

    def data(self, t):
        a = self.data_start + t["offset"]
        return self.mm[a:a + t["span"]]

    def tensor(self, name):
        return next(t for t in self.tensors if t["name"] == name)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_head_f32(src):
    t = src.tensor(HEAD)
    assert t["type"] == 1, "expected FP16 token_embd (type 1), got %d" % t["type"]
    n_embd, n_vocab = t["dims"]
    a = src.data_start + t["offset"]
    return np.frombuffer(src.mm, dtype=np.float16, count=n_embd * n_vocab, offset=a).reshape(n_vocab, n_embd)


def repack(args):
    qt = {"q8_0": GGMLQuantizationType.Q8_0, "q4_0": GGMLQuantizationType.Q4_0}[args.type]
    src = Raw(args.src)
    E16 = load_head_f32(src)
    n_vocab, n_embd = E16.shape
    Q = np.concatenate([quantize(E16[i:i + 8192].astype(np.float32), qt) for i in range(0, n_vocab, 8192)])
    qbytes = Q.tobytes()
    pad = (-len(qbytes)) % src.alignment
    # header: identical KV block; tensor infos with token_embd's type changed and offsets recomputed
    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(src.tensors), len(src.kv)))
    out += src.mm[src.kv_start:src.kv_end]
    off, spans = 0, []
    for t in src.tensors:
        span = len(qbytes) + pad if t["name"] == HEAD else t["span"]
        nb = t["name"].encode()
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
        out += struct.pack("<%dQ" % len(t["dims"]), *t["dims"])
        out += struct.pack("<IQ", int(qt) if t["name"] == HEAD else t["type"], off)
        spans.append((t, off))
        off += span
    out += b"\0" * ((-len(out)) % src.alignment)
    with open(args.dst, "wb") as f:
        f.write(out)
        for t, _ in sorted(spans, key=lambda x: x[1]):
            f.write(qbytes + b"\0" * pad if t["name"] == HEAD else src.data(t))
    # ---- verification: re-parse DST, check every body tensor's bytes are SHA-256-identical (never bypassed by -O)
    dst = Raw(args.dst)
    if (dst.kv_end - dst.kv_start != src.kv_end - src.kv_start
            or dst.mm[dst.kv_start:dst.kv_end] != src.mm[src.kv_start:src.kv_end]):
        raise RuntimeError("KV block changed during repack")
    if [t["name"] for t in dst.tensors] != [t["name"] for t in src.tensors]:
        raise RuntimeError("Tensor list changed during repack")
    body = {}
    for ts, td in zip(src.tensors, dst.tensors):
        if ts["dims"] != td["dims"]:
            raise RuntimeError("Tensor dims changed: " + ts["name"])
        if ts["name"] == HEAD:
            continue
        hs, hd = sha(src.data(ts)), sha(dst.data(td))
        if ts["type"] != td["type"] or hs != hd:
            raise RuntimeError("BODY TENSOR CHANGED: " + ts["name"])
        body[ts["name"]] = hs
    th = dst.tensor(HEAD)
    rq = np.frombuffer(dst.data(th)[:len(qbytes)], dtype=np.uint8).reshape(n_vocab, -1)
    err = {}
    for i in range(0, n_vocab, 16384):  # dequant error of the new head vs FP16 source
        ref = E16[i:i + 16384].astype(np.float32)
        d = dequantize(rq[i:i + 16384], qt).reshape(ref.shape) - ref
        err.setdefault("sq", 0.0)
        err["sq"] += float((d * d).sum())
        err.setdefault("ref", 0.0)
        err["ref"] += float((ref * ref).sum())
        err["maxabs"] = max(err.get("maxabs", 0.0), float(np.abs(d).max()))
    rep = {
        "src": os.path.basename(args.src), "dst": os.path.basename(args.dst), "head_type": args.type,
        "src_bytes": len(src.mm), "dst_bytes": os.path.getsize(args.dst),
        "head_bytes_src": src.tensor(HEAD)["span"], "head_bytes_dst": th["span"],
        "n_body_tensors": len(body), "body_sha256_all_match": True,
        "body_sha256_digest": sha("".join(body[k] for k in sorted(body)).encode()),
        "head_rel_rmse": (err["sq"] / err["ref"]) ** 0.5, "head_max_abs_err": err["maxabs"],
        "dst_sha256": sha(dst.mm),
    }
    print(json.dumps(rep, indent=1))
    if args.report:
        json.dump({**rep, "body_sha256": body}, open(args.report, "w"), indent=1)


def sketch(args):
    src = Raw(args.src)
    E16 = load_head_f32(src)
    n_vocab, n_embd = E16.shape
    G = np.zeros((n_embd, n_embd), np.float64)
    for i in range(0, n_vocab, 8192):
        c = E16[i:i + 8192].astype(np.float64)
        G += c.T @ c
    tag, Cs, Cis = "", np.eye(n_embd), np.eye(n_embd)
    if args.calib:  # whitening by the calibration second moment of h
        rec = n_embd + args.calib_m  # dump record: n_embd f32 then M i32
        H = np.fromfile(args.calib, dtype=np.float32).reshape(-1, rec)[:, :n_embd].astype(np.float64)
        C = H.T @ H / len(H)
        C += np.eye(n_embd) * 1e-6 * np.trace(C) / n_embd
        lc, Qc = np.linalg.eigh(C)
        Cs, Cis = (Qc * np.sqrt(lc)) @ Qc.T, (Qc / np.sqrt(lc)) @ Qc.T
        G = Cs @ G @ Cs
        tag = "cal_"
    w, V = np.linalg.eigh(G)
    w, V = w[::-1], V[:, ::-1]  # descending singular values^2
    tot = float(w.sum())
    os.makedirs(args.outdir, exist_ok=True)
    info = {"n_vocab": n_vocab, "n_embd": n_embd, "calibrated": bool(args.calib),
            "calib_tokens": int(len(H)) if args.calib else 0, "ranks": {}}
    for r in [int(x) for x in args.ranks.split(",")]:
        Pr, Ar = Cis @ V[:, :r], Cs @ V[:, :r]  # projection for h, and for the rows of E
        A = np.concatenate([(E16[i:i + 8192].astype(np.float64) @ Ar).astype(np.float32)
                            for i in range(0, n_vocab, 8192)])  # U_r S_r, n_vocab x r
        Vr = Pr
        assert r % 32 == 0
        path = os.path.join(args.outdir, "shortlist_%sr%d.gguf" % (tag, r))
        w_ = GGUFWriter(path, "m11a-shortlist")
        w_.add_uint32("m11a.rank", r)
        w_.add_tensor("m11a.v", np.ascontiguousarray(Vr.T).astype(np.float16))  # ne = [n_embd, r]
        w_.add_tensor("m11a.sketch", quantize(A, GGMLQuantizationType.Q8_0), raw_shape=A.shape,
                      raw_dtype=GGMLQuantizationType.Q8_0)  # ne = [r, n_vocab]
        w_.write_header_to_file()
        w_.write_kv_data_to_file()
        w_.write_tensors_to_file()
        w_.close()
        info["ranks"][r] = {"file": os.path.basename(path), "bytes": os.path.getsize(path),
                            "energy_frac": float(w[:r].sum() / tot), "sigma_r": float(np.sqrt(max(w[r - 1], 0)))}
        print(r, info["ranks"][r], flush=True)
    json.dump(info, open(os.path.join(args.outdir, "sketch_%sinfo.json" % tag), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("repack")
    a.add_argument("src")
    a.add_argument("dst")
    a.add_argument("--type", required=True, choices=["q8_0", "q4_0"])
    a.add_argument("--report")
    b = sp.add_parser("sketch")
    b.add_argument("src")
    b.add_argument("outdir")
    b.add_argument("--ranks", default="128,256,512")
    b.add_argument("--calib", help="M11A_DUMP file of WikiText-2 train hidden states")
    b.add_argument("--calib-m", type=int, default=2048, help="M used when the calib dump was written")
    args = ap.parse_args()
    {"repack": repack, "sketch": sketch}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
