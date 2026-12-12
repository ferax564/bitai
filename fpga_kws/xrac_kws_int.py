#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M7 XRAC-I8-KWS pure-integer reference + hardware export + 4-target hash reference.

  int_forward(W, feats)   numpy, structural (independent of the C / RTL interpreters): +, -, shifts, compares,
                          selects only (ternary matvec evaluated with float64 BLAS as an exact adder, as in M4/M5)
  export(m)               -> SPRAM flash image (16-bit words: packed 2-bit trits, int32 biases, CSD norm gains),
                             microprogram (shared by c/kws_core.h and rtl/xrac_kws_core.sv), C header, RTL svh/hex
  trace / fnv64           per clip: [front-end words: (f_b, d_b) x 64 frames] then [core words: per frame
                             hs_l (d each layer), then (logit_k, pooled_k) k < 12]; FNV-1a 64 over LE bytes
  --eval                  official test set (exact int features + int model), int vs float, negative-stream FAR,
                          end-to-end PDM -> CIC -> FFT front-end -> model on the FULL official test set
  --export                write build/ artifacts + the 20 hash clips (PDM bits) + Python reference hash
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import data_sc  # noqa: E402
import shift_frontend as FE  # noqa: E402
import train_kws as TK  # noqa: E402
import bench_r5_m3_ablation as r5  # noqa: E402
import bench_m4_int8_shift_deltanet as m4  # noqa: E402

FRAC = 16
NCLS = 12
BUILD = os.path.join(HERE, "build")
OUT = os.path.join(HERE, "..", "results", "m7_ice40_kws")
FEAT_SH = 12  # feature f (int8) means f * 2^-4 = f * 2^(12 - 16)


# ===================================================================================== integer ops with range audit
class Ops(r5.IntOps):
    """r5.IntOps (+, -, >>, <<, compares, selects) + audit of every shift operand / csd term / accumulator."""

    def __init__(self):
        super().__init__()
        self.peak = {}

    def note(self, k, x):
        v = int(np.abs(x).max()) if np.size(x) else 0
        self.peak[k] = max(self.peak.get(k, 0), v)
        return x

    def csd(self, x, e1, s, e2):
        self.note("csd_in", x)
        a = self.note("csd_t1", self.shift(x, e1))
        lo = self.note("csd_t2", self.shift(x, e2))
        return self.note("csd_out", a + np.where(s > 0, lo, np.where(s < 0, -lo, 0)))

    def tern(self, x, P, N):
        self.note("mv_in", x)
        return self.note("mv_acc", super().tern(x, P, N))


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TK.XracKWS(ck["fin"], d=ck["d"], layers=ck["layers"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def export_w(m):
    return {"inp": m4.exp_lin(m.inp), "head": m4.exp_lin(m.head), "nf": m4.exp_norm(m.nf), "d": m.d, "fin": m.fin,
            "blocks": [{"n1": m4.exp_norm(b.n1), "n2": m4.exp_norm(b.n2), **{k: m4.exp_lin(getattr(b, k)) for k in b.LIN}}
                       for b in m.blocks]}


def int_forward(W, X, ops=None, want_hs=False):
    """X int (n, T, F) features -> (frame logits (n, T, 12) Q16, [hs per layer (n, T, d)])."""
    ops = ops or Ops()
    d, rs = W["d"], ops.rshift
    two = np.int64(2 << FRAC)

    def L(xs, Lw):
        x, sh = xs
        y = ops.tern(x, Lw["P"], Lw["N"])
        e1, s, e2 = Lw["sc"]
        y = ops.csd(y, e1 + sh, s, e2 + sh)
        return y if Lw["b"] is None else ops.note("bias_add", y + Lw["b"])

    def Q(x):
        ops.note("q8_in", x)
        return m4.q8i(x)

    def norm(x, G):
        ops.note("norm_sum", np.abs(x).sum(-1))
        return ops.norm(x, G, True, d)

    def gate(g, y):
        j = sum((g <= t).astype(np.int64) for t in m4.GTHR)
        return np.where(j <= 3, rs(y, np.minimum(j, 3)), 0)

    X = np.asarray(X, dtype=np.int64)
    n, T, _ = X.shape
    h = ops.note("h", L((X, np.int64(FEAT_SH)), W["inp"]))
    hs_all = []
    for Bk in W["blocks"]:
        xs = Q(norm(h, Bk["n1"]))
        f, c, g = L(xs, Bk["wf"]), L(xs, Bk["wc"]), L(xs, Bk["wg"])
        u = np.clip(c, -two, two)
        kk = sum((f >= t).astype(np.int64) for t in m4.KTHR)
        k1, k2 = m4.RK1[kk], m4.RK2[kk]
        hs, hseq = np.zeros((n, d), dtype=np.int64), np.empty_like(u)
        for t in range(T):
            dd = ops.note("rec_dd", u[:, t] - hs)
            hs = hs + rs(dd, k1[:, t]) + np.where(k2[:, t] > 0, rs(dd, k2[:, t]), 0)
            hseq[:, t] = ops.note("hs", hs)
        hs_all.append(hseq)
        o = gate(g, hseq)
        h = ops.note("h", h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(norm(h, Bk["n2"])), Bk["w1"]), 0)
        h = ops.note("h", h + L(Q(z), Bk["w2"]))
    lg = L(Q(norm(h, W["nf"])), W["head"])
    return (lg, hs_all) if want_hs else lg


def int_logits_batched(W, X, bs=256, ops=None):
    return np.concatenate([int_forward(W, X[i:i + bs], ops) for i in range(0, len(X), bs)])


def clip_scores(lg):
    """pooled integer logits (sum over frames) and float probabilities (scoring only)."""
    pooled = lg.sum(1)
    return pooled, F.softmax(torch.from_numpy(pooled.astype(np.float64) / (lg.shape[1] * 2.0 ** FRAC)), -1).numpy()


# ===================================================================================== hash / trace
FNV_OFF, FNV_PRIME, M64 = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1


def fnv64(words, h=FNV_OFF):
    b = np.asarray(words, dtype=np.int64).astype(np.uint32).astype("<u4").tobytes()
    for x in b:
        h = ((h ^ x) * FNV_PRIME) & M64
    return h


def clip_trace(feats, lg, hs_all):
    """feats (T, F) int, lg (T, 12) frame logits, hs_all [L x (T, d)] -> (fe words, core words)."""
    fe = np.asarray(feats).reshape(-1)
    pooled = np.cumsum(lg[:, :NCLS], 0)
    core = []
    for t in range(lg.shape[0]):
        for hs in hs_all:
            core.append(hs[t])
        core.append(np.stack([lg[t, :NCLS], pooled[t]], -1).reshape(-1))
    return fe, np.concatenate(core)


# ===================================================================================== hardware export
OP = {"MV": 1, "NORM": 2, "Q8": 3, "REC": 4, "POOL": 5, "END": 7}
PROG_WORDS = 1024  # 64 instructions x 16 words at SPRAM word 0 (PROG_BASE)
MODE = {"WRITE": 0, "ADD": 1, "RELU": 2}
FEAT_SRC, XQ_SRC = 1, 0
NOB_LANES = 8



def prog_words(p):
    """10 SPRAM words of one instruction (layout == rtl/xrac_kws_core.sv S_FETCH)."""
    sc = 1 if p.get("s", 0) > 0 else (2 if p.get("s", 0) < 0 else 0)
    w = [(OP[p["op"]] << 13) | (p.get("mode", 0) << 11) | (sc << 9) | (p.get("xsrc", 0) << 8) | (p.get("shfix", 0) << 7),
         p.get("wbase", p.get("gbase", 0)), p.get("bbase", 0xFFFF),
         ((p.get("e1", 0) & 255) << 8) | (p.get("e2", 0) & 255),
         p.get("dst", p.get("hs", 0)), p.get("src", p.get("f", 0)), p.get("nin", p.get("n", 0)), p.get("nout", 0),
         p.get("c", 0), p.get("g", 0)]
    return np.array([int(v) & 0xFFFF for v in w], dtype=np.uint16)


def trit_words(Lw):
    """(in, out) masks -> SPRAM words: for ob, for i: 8 trits (lane l at bits 2l+1:2l, 01=+1, 10=-1)."""
    t = Lw["P"].astype(np.int64) - Lw["N"].astype(np.int64)  # (in, out)
    nin, nout = t.shape
    nob = (nout + 7) // 8
    tp = np.zeros((nin, nob * 8), dtype=np.int64)
    tp[:, :nout] = t
    code = np.where(tp == 1, 1, np.where(tp == -1, 2, 0)).reshape(nin, nob, 8)
    w = (code << (2 * np.arange(8))).sum(-1)          # (nin, nob) -- offline packing, not the deployed path
    return w.T.reshape(-1).astype(np.uint16), nob


def gain_words(G):
    e1, s, e2 = (np.asarray(v, dtype=np.int64) for v in G)
    assert e1.min() >= -32 and e1.max() <= 31 and e2.min() >= -32 and e2.max() <= 31, (e1.min(), e1.max(), e2.min(), e2.max())
    sc = np.where(s > 0, 1, np.where(s < 0, 2, 0))
    return (((e1 & 63) << 10) | (sc << 8) | (e2 & 63)).astype(np.uint16)


def build_image(W):
    d, nl = W["d"], len(W["blocks"])
    A = {"H": 0, **{f"HS{l}": d * (1 + l) for l in range(nl)}}
    A["F"] = d * (1 + nl); A["C"] = A["F"] + d; A["G"] = A["C"] + d; A["HN"] = A["G"] + d
    A["Z"] = A["F"]; A["LOGIT"] = A["HN"] + d; A["POOL"] = A["LOGIT"] + 16
    assert A["POOL"] + 16 <= 1024 and 2 * d <= 256
    words, prog = [np.zeros(PROG_WORDS, dtype=np.uint16)], []   # microprogram region first (filled below)

    def alloc(ws):
        base = sum(len(w) for w in words)
        words.append(np.asarray(ws, dtype=np.uint16))
        return base

    def mv(Lw, src, dst, mode, nout, shfix):
        ws, nob = trit_words(Lw)
        wb = alloc(ws)
        bb = 0xFFFF
        if Lw["b"] is not None:
            b = np.asarray(Lw["b"], dtype=np.int64).astype(np.uint32)
            bb = alloc(np.stack([b & 0xFFFF, b >> 16], -1).reshape(-1))
        e1, s, e2 = Lw["sc"]
        prog.append(dict(op="MV", wbase=wb, nin=Lw["P"].shape[0], nob=nob, nout=nout, xsrc=src, shfix=shfix,
                         e1=int(e1), s=int(s), e2=int(e2), bbase=bb, dst=dst, mode=MODE[mode]))

    def norm(G, src, dst):
        prog.append(dict(op="NORM", src=src, dst=dst, n=d, gbase=alloc(gain_words(G))))

    mv(W["inp"], FEAT_SRC, A["H"], "WRITE", d, 1)
    for l, Bk in enumerate(W["blocks"]):
        norm(Bk["n1"], A["H"], A["HN"]); prog.append(dict(op="Q8", src=A["HN"], n=d))
        mv(Bk["wf"], XQ_SRC, A["F"], "WRITE", d, 0)
        mv(Bk["wc"], XQ_SRC, A["C"], "WRITE", d, 0)
        mv(Bk["wg"], XQ_SRC, A["G"], "WRITE", d, 0)
        prog.append(dict(op="REC", f=A["F"], c=A["C"], g=A["G"], hs=A[f"HS{l}"], n=d))
        prog.append(dict(op="Q8", src=A["G"], n=d))
        mv(Bk["wo"], XQ_SRC, A["H"], "ADD", d, 0)
        norm(Bk["n2"], A["H"], A["HN"]); prog.append(dict(op="Q8", src=A["HN"], n=d))
        mv(Bk["w1"], XQ_SRC, A["Z"], "RELU", 2 * d, 0)
        prog.append(dict(op="Q8", src=A["Z"], n=2 * d))
        mv(Bk["w2"], XQ_SRC, A["H"], "ADD", d, 0)
    norm(W["nf"], A["H"], A["HN"]); prog.append(dict(op="Q8", src=A["HN"], n=d))
    mv(W["head"], XQ_SRC, A["LOGIT"], "WRITE", NCLS, 0)
    prog.append(dict(op="POOL", src=A["LOGIT"], dst=A["POOL"], n=NCLS))
    prog.append(dict(op="END"))
    img = np.concatenate(words)
    assert len(img) <= 65536 and 16 * len(prog) <= PROG_WORDS
    for k, p in enumerate(prog):
        img[16 * k:16 * k + 10] = prog_words(p)
    return img, prog, A


def write_artifacts(W, img, prog, A, outdir=BUILD):
    os.makedirs(outdir, exist_ok=True)
    img.astype("<u2").tofile(f"{outdir}/kws_flash.bin")
    open(f"{outdir}/kws_flash.hex", "w").write("\n".join(f"{v:04x}" for v in img) + "\n")
    fields = ["op", "wbase", "nin", "nob", "nout", "xsrc", "shfix", "e1", "s", "e2", "bbase", "dst", "mode",
              "src", "n", "gbase", "f", "c", "g", "hs"]
    # C header: model image + program table + thresholds (shared interpreter c/kws_core.h)
    L = ["// generated by fpga_kws/xrac_kws_int.py --export -- do not edit", "#pragma once", "#include <stdint.h>",
         f"#define KWS_D {W['d']}", f"#define KWS_NL {len(W['blocks'])}", f"#define KWS_FIN {W['fin']}",
         f"#define KWS_NPROG {len(prog)}", f"#define KWS_IMG_WORDS {len(img)}", f"#define KWS_DSH {int(math.ceil(math.log2(W['d'])))}",
         f"#define KWS_POOL {A['POOL']}", f"#define KWS_LOGIT {A['LOGIT']}",
         "static const uint16_t kws_img[%d] = {%s};" % (len(img), ",".join(str(int(v)) for v in img)),
         "typedef struct { int32_t %s; int32_t pad_[%d]; } kws_ins;  // 32 words: power-of-two stride" % (", ".join(fields), 32 - len(fields)),
         "static const kws_ins kws_prog[%d] = {%s};" % (len(prog), ",\n".join(
             "{" + ",".join(str(OP[p["op"]]) if f == "op" else str(int(p.get(f, 0))) for f in fields) + ",{0}}" for p in prog)),
         "static const int32_t kws_kthr[15] = {%s};" % ",".join(str(int(v)) for v in m4.KTHR),
         "static const int32_t kws_rk1[16] = {%s};" % ",".join(str(int(v)) for v in m4.RK1),
         "static const int32_t kws_rk2[16] = {%s};" % ",".join(str(int(v)) for v in m4.RK2),
         "static const int32_t kws_gthr[4] = {%s};" % ",".join(str(int(v)) for v in m4.GTHR)]
    open(f"{outdir}/kws_model.h", "w").write("\n".join(L) + "\n")
    # RTL: thresholds / leak tables as case functions; the microprogram itself is in SPRAM (prog_words)
    h32 = lambda v: f"32'h{int(v) & 0xFFFFFFFF:08x}"
    S = ["// generated by fpga_kws/xrac_kws_int.py --export -- do not edit",
         f"localparam int NPROG = {len(prog)};", f"localparam int IMG_WORDS = {len(img)};",
         f"localparam int DSH = {int(math.ceil(math.log2(W['d'])))};",
         "localparam logic [15:0] PROG_BASE = 16'd0;"]
    S += ["function automatic logic signed [31:0] kthr(input logic [3:0] t);", "  case (t)"]
    S += [f"    4'd{i}: kthr = {h32(v)};" for i, v in enumerate(m4.KTHR)]
    S += ["    default: kthr = 32'h7fffffff;", "  endcase", "endfunction",
          "function automatic logic signed [31:0] gthr(input logic [1:0] t);", "  case (t)"]
    S += [f"    2'd{i}: gthr = {h32(v)};" for i, v in enumerate(m4.GTHR)]
    S += ["    default: gthr = 32'h0;", "  endcase", "endfunction"]
    for nm, arr in (("rk1", m4.RK1), ("rk2", m4.RK2)):
        S += [f"function automatic logic [3:0] {nm}(input logic [3:0] k);", "  case (k)"]
        S += [f"    4'd{i}: {nm} = 4'd{int(v)};" for i, v in enumerate(arr)]
        S += [f"    default: {nm} = 4'd0;", "  endcase", "endfunction"]
    open(f"{outdir}/kws_prog.svh", "w").write("\n".join(S) + "\n")
    FE.write_rtl_tables(outdir)
    json.dump({"prog": prog, "addr": A, "img_words": int(len(img)), "img_bytes": int(2 * len(img))},
              open(f"{outdir}/kws_export.json", "w"), indent=1, default=int)


# ===================================================================================== hash clips
def hash_clips(D, n=20):
    """20 real spoken official-test clips, evenly spread over the 12 classes (deterministic)."""
    idx = np.linspace(0, len(D["te_y"]) - 1, n).round().astype(int)
    return idx


def write_pdm(bits, path):
    """PDM bits (n, nb) -> packed bytes, bit k of clip = (byte[k >> 3] >> (k & 7)) & 1."""
    np.packbits(bits, axis=1, bitorder="little").tofile(path)


def python_reference_hash(W, bits):
    """Python pure-integer reference from PDM bits: cic_int -> features_int(exact torch FFT) -> int_forward."""
    pcm = FE.cic_int(bits)
    feats = FE.features_int(pcm, exact=True)
    lg, hs_all = int_forward(W, feats, want_hs=True)
    h, per = FNV_OFF, []
    for i in range(len(bits)):
        fe, core = clip_trace(feats[i], lg[i], [hs[i] for hs in hs_all])
        h = fnv64(core, fnv64(fe, h))
        if i == 0:
            fe.astype("<i4").tofile(f"{BUILD}/py_fe0.bin")
            core.astype("<i4").tofile(f"{BUILD}/py_core0.bin")
        per.append({"pred": int(lg[i, :, :NCLS].sum(0).argmax()), "hash_after": f"{h:016x}"})
    return h, per, feats, pcm


# ===================================================================================== main
def evaluate(a):
    D = data_sc.get()
    m = load_model(a.ckpt)
    W = export_w(m)
    res = {"ckpt": os.path.relpath(a.ckpt, os.path.join(HERE, ".."))}
    ops = Ops()
    t0 = time.time()
    Xte = FE.features_c(np.asarray(D["te_x"]))
    chk = FE.features_int(FE.pad_clip(np.asarray(D["te_x"][:200])), exact=True)
    res["feat_c_eq_python_200"] = bool((chk == Xte[:200]).all())
    lg = int_logits_batched(W, Xte, ops=ops)
    pooled, pint = clip_scores(lg)
    with torch.no_grad():
        lf = m.frame_logits(torch.from_numpy(Xte.astype(np.float32) / 16)).double().numpy()
    yte = np.asarray(D["te_y"])
    res["test_int"] = TK.classify_report(yte, pooled)
    res["test_float_sim"] = TK.classify_report(yte, lf.mean(1))
    res["int_vs_float_argmax_agree"] = float(np.mean(pooled.argmax(1) == lf.mean(1).argmax(1)))
    res["int_vs_float_max_abs_frame_logit"] = float(np.abs(lg / 2.0 ** FRAC - lf).max())
    res["int_vs_float_mean_abs_frame_logit"] = float(np.abs(lg / 2.0 ** FRAC - lf).mean())
    res["test_eval_s"] = time.time() - t0
    print("test int", res["test_int"]["acc"], "float", res["test_float_sim"]["acc"], "agree", res["int_vs_float_argmax_agree"], flush=True)
    # negative stream FAR (exact int path)
    stream = TK.build_stream(D)
    starts, hours = TK.stream_windows(stream)
    ps = []
    for i in range(0, len(starts), 2048):
        w = stream[starts[i:i + 2048, None] + np.arange(16000)[None]]
        ps.append(clip_scores(int_logits_batched(W, FE.features_c(w), ops=ops))[1])
    ps = np.concatenate(ps)
    pos = yte >= 2
    res["far_int"] = TK.far_curve(ps, pint[pos], yte[pos], hours)
    print("FAR int", {k: v for k, v in res["far_int"].items() if k.startswith("TAR")}, flush=True)
    # end-to-end PDM on the full official test set
    t0 = time.time()
    pl = []
    agree_feat = 0
    for i in range(0, len(yte), 64):
        x = FE.pad_clip(np.asarray(D["te_x"][i:i + 64]))
        _, fpdm = FE.pdm_features_c(FE.pcm_to_pdm(x))
        agree_feat += int((fpdm == Xte[i:i + 64]).sum())
        pl.append(clip_scores(int_logits_batched(W, fpdm, ops=ops))[0])
    pl = np.concatenate(pl)
    res["test_int_pdm_end_to_end"] = TK.classify_report(yte, pl)
    res["pdm_vs_pcm_feature_equal_frac"] = agree_feat / Xte.size
    res["pdm_vs_pcm_pred_agree"] = float(np.mean(pl.argmax(1) == pooled.argmax(1)))
    res["pdm_eval_s"] = time.time() - t0
    print("PDM e2e", res["test_int_pdm_end_to_end"]["acc"], flush=True)
    res["range_peaks"] = ops.peak
    res["range_ok_lt_2^30"] = bool(max(v for k, v in ops.peak.items() if k != "norm_sum") < 2 ** 30 and ops.peak["norm_sum"] < 2 ** 31)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/xrac_fft_int_scores.npz", pooled=pooled, stream_probs=ps.astype(np.float32), pdm_pooled=pl)
    json.dump(res, open(f"{OUT}/xrac_fft_int_eval.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("far_int",)}, default=float)[:3000])


def export_all(a):
    D = data_sc.get()
    if a.random:  # untrained model through the identical flow: RTL / C debugging before training finishes
        torch.manual_seed(0)
        m = TK.XracKWS(2 * (len(FE.FEDGES) - 1))
        m.eval()
    else:
        m = load_model(a.ckpt)
    W = export_w(m)
    img, prog, A = build_image(W)
    write_artifacts(W, img, prog, A)
    FE.write_c_tables(f"{BUILD}/kws_fe_tables.h")
    idx = hash_clips(D)
    x = FE.pad_clip(np.asarray(D["te_x"][idx]))
    bits = FE.pcm_to_pdm(x)
    write_pdm(bits, f"{BUILD}/hash20_pdm.bin")
    pk = np.packbits(bits, axis=1, bitorder="little")
    with open(f"{BUILD}/hash20_pdm.h", "w") as fh:
        fh.write(f"#pragma once\n#include <stdint.h>\n#define HASH_NCLIP {pk.shape[0]}\n#define HASH_NBYTES {pk.shape[1]}\n"
                 "static const uint8_t pdm20[] = {" + ",".join(map(str, pk.reshape(-1).tolist())) + "};\n")
    h, per, feats, pcm = python_reference_hash(W, bits)
    pc, fc = FE.pdm_features_c(bits)
    res = {"clips": [str(D["te_names"][i]) for i in idx], "labels": [int(D["te_y"][i]) for i in idx],
           "pdm_bits_per_clip": int(bits.shape[1]), "python_hash": f"{h:016x}", "per_clip": per,
           "c_twin_pcm_eq": bool((pc == pcm).all()), "c_twin_feat_eq": bool((fc == feats).all()),
           "img_words": int(len(img)), "prog_len": len(prog)}
    json.dump(res, open(f"{OUT}/hash_python.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(OUT, "xrac_fft", "model.pt"))
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--random", action="store_true")
    a = ap.parse_args()
    if a.export:
        export_all(a)
    if a.eval:
        evaluate(a)
