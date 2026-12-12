#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M7 head-to-head KWS (Google Speech Commands v0.02, 12-class, official test set) + negative-stream FAR audit.

  --arm xrac_fwht  HERO: 0-mul FWHT-L1-log2 int8 features + XRAC-I8 (fixR+fixA+fixC, int8 pow2 inputs, ternary)
  --arm xrac_mel   ablation: SAME backbone on float log-Mel (same 512/256 framing, NB bins + delta)
  --arm dscnn64    MLPerf-Tiny DS-CNN (C=64) on 49x10 MFCC, float train -> BN fold -> QAT int8 (per-channel w, 8-bit acts)
  --arm dscnn144   same, C=144: iso-byte (<= 96 KB int8 weights)
  --sanity         2-minute front-end discriminability check (tiny float GRU, 4 epochs, 8k clips)

Backbone classes are imported read-only from tools/bench_m4_int8_shift_deltanet.py (XBlock = r5 XRAC block + q8).
Clip logits = mean over the T=64 frame logits (integer target: running sum; argmax identical).
FAR protocol (identical for every arm): 1 s windows every 2048 samples (128 ms) over the negative stream,
an event = run of windows with p_k >= theta for one keyword (runs < 1 s apart merged); TAR = fraction of
official-test keyword clips with p_true >= theta.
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
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import data_sc  # noqa: E402
import shift_frontend as FE  # noqa: E402
import bench_r5_m3_ablation as r5  # noqa: E402
import bench_m4_int8_shift_deltanet as m4  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
NCLS = 12
WIN_HOP = 2048


# ===================================================================================== models
class XracKWS(nn.Module):
    """int8 frame features -> ternary input projection -> L x XRAC-I8 block -> fixA norm -> q8 -> ternary head."""

    def __init__(self, fin, d=128, layers=2, ncls=NCLS):
        super().__init__()
        self.fin, self.d, self.layers = fin, d, layers
        self.inp = r5.TLinear(fin, d, m4.XCFG, bias=True)
        self.blocks = nn.ModuleList([m4.XBlock(d, 2 * d, True, False) for _ in range(layers)])
        self.nf = r5.Norm(d, m4.XCFG)
        self.head = r5.TLinear(d, ncls, m4.XCFG, bias=True)

    def frame_logits(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(m4.q8(self.nf(h)))

    def forward(self, x):
        return self.frame_logits(x).mean(1)


class DSCNN(nn.Module):
    def __init__(self, C=64, ncls=NCLS):
        super().__init__()
        L = [nn.Conv2d(1, C, (10, 4), (2, 2), (5, 1)), nn.BatchNorm2d(C), nn.ReLU()]
        for _ in range(4):
            L += [nn.Conv2d(C, C, 3, 1, 1, groups=C), nn.BatchNorm2d(C), nn.ReLU(),
                  nn.Conv2d(C, C, 1), nn.BatchNorm2d(C), nn.ReLU()]
        self.f = nn.Sequential(*L)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(C, ncls)
        self.aq = None

    def forward(self, x):
        x = x[:, None]
        if self.aq is not None:
            x = self.aq[0](x)
        qi = 1
        for m in self.f:
            x = m(x)
            if self.aq is not None and isinstance(m, nn.ReLU):
                x = self.aq[qi](x)
                qi += 1
        return self.fc(self.drop(x.mean((2, 3))))


class FakeQ(nn.Module):
    """per-tensor activation fake-quant; EMA max calibration while training, frozen in eval. unsigned=post-ReLU."""

    def __init__(self, unsigned):
        super().__init__()
        self.unsigned = unsigned
        self.register_buffer("mx", torch.zeros(()))

    def forward(self, x):
        if self.training:
            m = x.detach().abs().max()
            self.mx.copy_(m if self.mx == 0 else 0.99 * self.mx + 0.01 * m)
        q = 255 if self.unsigned else 127
        s = self.mx.clamp(min=1e-8) / q
        lo = 0 if self.unsigned else -q
        return x + (torch.clamp(torch.round(x / s), lo, q) * s - x).detach()


def fold_bn_qat(m: DSCNN):
    """Fold every BN into the preceding conv, then fake-quant conv/fc weights per output channel (int8, symmetric)."""
    L, out = list(m.f), []
    i = 0
    while i < len(L):
        c, bn = L[i], L[i + 1]
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        c.weight.data = c.weight.data * s.reshape(-1, 1, 1, 1)
        c.bias.data = (c.bias.data - bn.running_mean) * s + bn.bias.data
        out += [c, L[i + 2]]
        i += 3
    m.f = nn.Sequential(*out)
    for mod in list(m.f) + [m.fc]:
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight
            mod.register_parameter("w_fp", nn.Parameter(w.data.clone()))
            del mod.weight

            def pre(module, inp):
                wf = module.w_fp
                sc = wf.detach().abs().reshape(wf.shape[0], -1).max(1).values.clamp(min=1e-8) / 127
                sc = sc.reshape(-1, *([1] * (wf.dim() - 1)))
                module.weight = wf + (torch.clamp(torch.round(wf / sc), -127, 127) * sc - wf).detach()
            mod.register_forward_pre_hook(pre)
    m.aq = nn.ModuleList([FakeQ(False)] + [FakeQ(True) for _ in range(9)])
    return m


def int8_weight_bytes(m):
    return sum(p.numel() for n, p in m.named_parameters() if p.dim() > 1)


# ===================================================================================== data / features
class Feat:
    def __init__(self, arm, norm=None, exact=False):
        self.arm, self.norm, self.exact = arm, norm, exact

    def __call__(self, x16):
        """x16 int16 (B, 16000) -> float tensor model input."""
        if self.arm in ("xrac_fft", "xrac_fwht"):
            assert FE.MODE == self.arm[5:], (FE.MODE, self.arm)
            # exact integer features (C twin of the RTL front-end for the FFT hero, numpy FWHT for the spec arm)
            fx = FE.features_c(x16) if self.arm == "xrac_fft" else FE.features_int(FE.pad_clip(x16))
            return torch.from_numpy(fx.astype(np.float32) / 16.0)
        xf = FE.pad_clip(x16).astype(np.float32) / 32768.0
        f = FE.logmel_torch(xf) if self.arm == "xrac_mel" else FE.mfcc_torch(xf)
        return f if self.norm is None else (f - self.norm[0]) / self.norm[1]


def augment(x16, y, bg, rng):
    """TF speech_commands augmentation: +-100 ms shift, bg noise (p=0.8, vol U(0,0.1); silence U(0,1))."""
    x = x16.astype(np.float32) / 32768.0
    out = np.zeros_like(x)
    for i in range(len(x)):
        s = int(rng.integers(-1600, 1601))
        if s >= 0:
            out[i, s:] = x[i, :16000 - s]
        else:
            out[i, :16000 + s] = x[i, -s:]
        if y[i] == 0 or rng.random() < 0.8:
            b = bg[rng.integers(len(bg))]
            o = rng.integers(len(b) - 16000)
            out[i] += b[o:o + 16000] * (rng.uniform(0, 1) if y[i] == 0 else rng.uniform(0, 0.1))
    return np.clip(np.round(out * 32768), -32768, 32767).astype(np.int16)


def epoch_set(D, rng):
    n_kw = len(D["tr_kw_y"])
    n10 = int(round(n_kw / 0.8 * 0.1))
    ui = rng.choice(len(D["tr_unk_x"]), n10, replace=False)
    src = np.concatenate([np.zeros(n_kw, int), np.ones(n10, int), np.full(n10, 2)])
    idx = np.concatenate([np.arange(n_kw), ui, np.zeros(n10, int)])
    y = np.concatenate([D["tr_kw_y"], np.ones(n10, int), np.zeros(n10, int)])
    p = rng.permutation(len(y))
    return EpochX(D, src[p], idx[p]), y[p]


class EpochX:
    """lazy rows of the epoch set (gathers from the memory-mapped cache per batch)."""

    def __init__(self, D, src, idx):
        self.D, self.src, self.idx = D, src, idx

    def __getitem__(self, sl):
        s, i = self.src[sl], self.idx[sl]
        out = np.zeros((len(s), 16000), np.int16)
        for k, name in ((0, "tr_kw_x"), (1, "tr_unk_x")):
            m = s == k
            if m.any():
                o = np.argsort(i[m])
                rows = self.D[name][np.sort(i[m])]
                tmp = np.empty_like(rows)
                tmp[o] = rows
                out[m] = tmp
        return out


def batched(fn, X, bs=512):
    return torch.cat([fn(X[i:i + bs]) for i in range(0, len(X), bs)])


# ===================================================================================== metrics
def macro_f1(y, p, n=NCLS):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f))


def build_stream(D, seed=0):
    """negative stream = never-trained non-keyword utterances + official-test silence, shuffled, concatenated."""
    rng = np.random.default_rng(seed)
    sil = D["te_x"][D["te_y"] == 0]
    clips = np.concatenate([D["neg_x"], sil])
    return clips[rng.permutation(len(clips))].reshape(-1)


def stream_windows(stream, win=16000):
    starts = np.arange(0, len(stream) - win + 1, WIN_HOP)
    return starts, len(stream) / FE.FS / 3600.0


def far_curve(p_stream, p_pos, y_pos, hours):
    """p_stream (W, 12) window probs on the negative stream; p_pos (n, 12), y_pos labels in 2..11."""
    th = np.unique(np.concatenate([np.linspace(0, 1, 401), 1 - np.logspace(-7, -0.5, 400)]))
    gap = math.ceil(FE.FS / WIN_HOP)  # runs closer than 1 s merge
    fa, tar = [], []
    pt = p_pos[np.arange(len(y_pos)), y_pos]
    for t in th:
        ev = 0
        for k in range(2, NCLS):
            on = np.flatnonzero(p_stream[:, k] >= t)
            if len(on):
                ev += 1 + int(np.sum(np.diff(on) > gap))
        fa.append(ev / hours)
        tar.append(float(np.mean(pt >= t)))
    fa, tar = np.array(fa), np.array(tar)
    res = {"hours": hours, "fa_per_hr_resolution": 1.0 / hours}
    for tgt in (0.1, 0.5, 1.0):
        ok = fa <= tgt + 1e-12
        res[f"TAR@{tgt}FA/hr"] = float(tar[ok].max()) if ok.any() else 0.0
        res[f"thr@{tgt}FA/hr"] = float(th[ok][np.argmax(tar[ok])]) if ok.any() else None
    res["curve"] = {"theta": th.tolist(), "fa_hr": fa.tolist(), "tar": tar.tolist()}
    return res


def classify_report(y, logits):
    p = logits.argmax(1)
    return {"acc": float(np.mean(p == y)), "macro_f1": macro_f1(y, p), "n": int(len(y)),
            "per_class_acc": [float(np.mean(p[y == c] == c)) for c in range(NCLS)]}


# ===================================================================================== train
def make_model(arm, fin):
    if arm.startswith("xrac"):
        return XracKWS(fin, d=int(os.environ.get("KWS_D", "128")), layers=int(os.environ.get("KWS_L", "2")))
    return DSCNN(C=int(arm[5:]))


def run_epochs(m, D, feat, bg, epochs, lr, rng, bs, log, qat=False):
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01 if not qat else 0.0)
    steps_ep = int(math.ceil(len(D["tr_kw_y"]) * 1.25 / bs))
    tot, it = epochs * steps_ep, 0
    Xv = batched(feat, D["va_x"])
    best, best_state = -1.0, None
    for ep in range(epochs):
        m.train()
        x, y = epoch_set(D, rng)
        t0, tl = time.time(), 0.0
        for s in range(0, len(y), bs):
            lr_t = lr * min(1.0, (it + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(it, tot) / tot))
            for g in opt.param_groups:
                g["lr"] = lr_t
            xb = feat(augment(x[s:s + bs], y[s:s + bs], bg, rng))
            loss = F.cross_entropy(m(xb), torch.from_numpy(y[s:s + bs]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item()
            it += 1
        m.eval()
        with torch.no_grad():
            va = float((batched(m, Xv).argmax(1).numpy() == D["va_y"]).mean())
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in m.state_dict().items()}
        log(f"ep {ep} loss {tl / max(1, it - ep * steps_ep):.4f} val {va:.4f} best {best:.4f} {time.time() - t0:.0f}s")
    m.load_state_dict(best_state)
    return best


def main_train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = os.path.join(a.outdir, a.arm)
    os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/train.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    D = data_sc.get()
    bg = data_sc.bg_noise()
    norm = None
    if not a.arm.startswith(("xrac_fft", "xrac_fwht")):
        f0 = Feat(a.arm)(D["tr_kw_x"][rng.choice(len(D["tr_kw_y"]), 2000, replace=False)])
        norm = (f0.mean((0, 1)), f0.std((0, 1)) + 1e-5)
    feat = Feat(a.arm, norm)
    fin = feat(D["va_x"][:2]).shape[-1]
    m = make_model(a.arm, fin)
    log(f"arm {a.arm} fin {fin} params {sum(p.numel() for p in m.parameters())} epochs {a.epochs}")
    t0 = time.time()
    run_epochs(m, D, feat, bg, a.epochs, a.lr, rng, a.bs, log)
    if a.arm.startswith("dscnn"):
        log(f"float best val reached; BN fold + QAT int8 for {a.qat_epochs} epochs")
        m = fold_bn_qat(m)
        m.train()
        with torch.no_grad():  # calibrate activation ranges
            x, y = epoch_set(D, rng)
            for s in range(0, 4096, a.bs):
                m(feat(augment(x[s:s + a.bs], y[s:s + a.bs], bg, rng)))
        run_epochs(m, D, feat, bg, a.qat_epochs, a.lr * 0.1, rng, a.bs, log, qat=True)
    train_s = time.time() - t0
    m.eval()
    torch.save({"state": m.state_dict(), "arm": a.arm, "fin": fin, "norm": norm,
                "d": getattr(m, "d", None), "layers": getattr(m, "layers", None)}, f"{out}/model.pt")
    with torch.no_grad():
        lt = batched(lambda z: m(feat(z)), D["te_x"]).numpy()
        res = {"arm": a.arm, "train_s": train_s, "test": classify_report(D["te_y"], lt)}
        stream = build_stream(D)
        starts, hours = stream_windows(stream)
        ps = []
        for i in range(0, len(starts), 1024):
            w = stream[starts[i:i + 1024, None] + np.arange(16000)[None]]
            ps.append(F.softmax(m(feat(w)), -1).numpy())
        ps = np.concatenate(ps)
    pos = D["te_y"] >= 2
    pp = F.softmax(torch.from_numpy(lt), -1).numpy()
    res["far"] = far_curve(ps, pp[pos], D["te_y"][pos], hours)
    res["stream_windows"] = int(len(starts))
    if a.arm.startswith("xrac"):
        res["ternary_weights"] = sum(p.numel() for n, p in m.named_parameters() if n.endswith("weight") and p.dim() == 2)
        res["packed_KB_2bit"] = res["ternary_weights"] * 2 / 8 / 1024
    else:
        res["int8_weight_bytes"] = int(sum(p.numel() for n, p in m.named_parameters() if n.endswith("w_fp")))
        res["int8_weight_KB"] = res["int8_weight_bytes"] / 1024
    np.savez(f"{out}/scores.npz", test_logits=lt, stream_probs=ps.astype(np.float32))
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    t = res["test"]
    log(f"TEST acc {t['acc']:.4f} macroF1 {t['macro_f1']:.4f} | " +
        " ".join(f"{k} {v:.4f}" for k, v in res["far"].items() if k.startswith("TAR")) + f" | stream {hours:.2f} h")


# ===================================================================================== sanity
def sanity(a):
    """Tiny float GRU on 8k train clips, 4 epochs: FWHT-int8 (pre-emph on/off) vs float log-Mel. Same model/budget."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    D = data_sc.get()
    n = 8000
    ki = rng.choice(len(D["tr_kw_y"]), n, replace=False)
    ui = rng.choice(len(D["tr_unk_x"]), 1000, replace=False)
    X = np.concatenate([D["tr_kw_x"][ki], D["tr_unk_x"][ui], np.zeros((1000, 16000), np.int16)])
    Y = np.concatenate([D["tr_kw_y"][ki], np.ones(1000, int), np.zeros(1000, int)])
    bg = data_sc.bg_noise()
    Xa = augment(X, Y, bg, rng)
    vx, vy = D["va_x"], D["va_y"]
    res = {}

    def fft_l1_proxy(z, nb=24, win=True):
        if len(z) > 512:
            return torch.cat([fft_l1_proxy(z[i:i + 512], nb, win) for i in range(0, len(z), 512)])
        """float proxy of a shift-add FFT front-end: |re|+|im|, rectangular mel L1 pools, log2q, int8 clip."""
        x = FE.preemph(FE.pad_clip(z).astype(np.int64)).astype(np.float64)
        idx = np.arange(FE.T)[:, None] * FE.HOP + np.arange(FE.N)[None]
        fr = x[:, idx] * (np.hanning(FE.N) if win else 1.0)
        X = np.fft.rfft(fr)
        A = (np.abs(X.real) + np.abs(X.imag)).astype(np.int64) >> 4
        e = FE.band_edges(nb)  # sequency edges == 2 x FFT-bin edges (same Hz) -> halve
        eb = np.maximum.accumulate(np.maximum(e // 2, np.arange(nb + 1) + 1))
        eb[-1] = FE.N // 2 + 1
        E = np.add.reduceat(A[..., eb[0]:], eb[:-1] - eb[0], axis=-1)
        f = np.clip(FE.log2q(E) - FE.OFF, -127, 127)
        fp = np.concatenate([np.zeros_like(f[:, :1]), f[:, :-1]], 1)
        return torch.from_numpy(np.stack([f, (f - fp) >> 1], -1).reshape(len(z), FE.T, 2 * nb).astype(np.float32) / 16)

    variants = [("fwht_pre1", 1), ("fwht_pre0", 0), ("fwht_nb32", 1), ("fwht_win", 1), ("fftL1_proxy", None),
                ("fftL1_nowin", None), ("logmel", None)]
    if os.environ.get("SANITY_ONLY"):
        variants = [v for v in variants if v[0] in os.environ["SANITY_ONLY"].split(",")]
    for name, pre in variants:
        t0 = time.time()
        if name.startswith("fftL1"):
            ftr, fva = fft_l1_proxy(Xa, win=name == "fftL1_proxy"), fft_l1_proxy(vx, win=name == "fftL1_proxy")
        elif pre is not None:
            if name == "fwht_nb32":
                FE.EDGES = FE.band_edges(32)
            FE.WIN = name == "fwht_win"
            FE.PRE = pre
            st = {}
            ftr = torch.from_numpy(FE.features_int(FE.pad_clip(Xa), st).astype(np.float32) / 16)
            fva = torch.from_numpy(FE.features_int(FE.pad_clip(vx)).astype(np.float32) / 16)
            raw = ftr[..., 0::2].numpy() * 16
            res[name + "_stats"] = {"f_pct_1_50_99": np.percentile(raw, [1, 50, 99]).tolist(),
                                    "clip_frac": float(np.mean(np.abs(raw) >= 127)), **st}
        else:
            nb = lambda z: FE.logmel_torch(FE.pad_clip(z).astype(np.float32) / 32768)
            ftr, fva = nb(Xa), nb(vx)
            mu, sd = ftr.mean((0, 1)), ftr.std((0, 1))
            ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
        FE.PRE, FE.EDGES, FE.WIN = 1, FE.band_edges(FE.NB), False
        g = nn.GRU(ftr.shape[-1], 96, batch_first=True)
        fc = nn.Linear(96, NCLS)
        opt = torch.optim.Adam(list(g.parameters()) + list(fc.parameters()), 3e-3)
        for ep in range(int(os.environ.get("SANITY_EP", "4"))):
            p = torch.randperm(len(Y))
            for s in range(0, len(Y), 128):
                i = p[s:s + 128]
                loss = F.cross_entropy(fc(g(ftr[i])[0].mean(1)), torch.from_numpy(Y[i.numpy()]))
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = float((fc(g(fva)[0].mean(1)).argmax(1).numpy() == vy).mean())
        res[name] = acc
        print(f"{name}: val acc {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(res, open(f"{a.outdir}/sanity_frontend.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="xrac_fwht")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--qat_epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(HERE, "..", "results", "m7_ice40_kws"))
    ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args()
    sanity(a) if a.sanity else main_train(a)
