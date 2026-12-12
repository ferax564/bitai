#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-D Stage-0 Screen: Cactus-inspired zero-multiply upgrades to BitAi DN4 (d=256, L=4, H=4, d_k=64).

Tests three architecture upgrades integrated into BitAi's exact 0-mul Shift-DeltaNet (DN4) backbone:
  1. Walsh-Hadamard (WHT) Body (0 $mul):
       - A1_wht_diag_mlp    : replaces dense ternary MLP with 2-branch WHT-256 + 2-term CSD diagonals (24x fewer MLP ops)
       - A2_wht_monarch_mlp : replaces dense ternary MLP with WHT-256 + 4x(64->96->64) block-ternary (3.7x fewer MLP ops)
       - A3_wht_full_body   : Monarch-WHT on BOTH MLP and all 5 mixer projections wq/wk/wv/wg/wo (3.56x fewer body ops)
  2. Depth Ladder (early-exit / sliceable depth L=1..4 with 0-mul top1-top2 logit-margin gating):
       - A4_dn4_ladder      : B0_dn4_base trained as a 4-depth ladder
       - A5_wht_ladder      : A3_wht_full_body trained as a 4-depth ladder
  3. Hashed N-gram Engram static lookup memory (LM only, pure shift-XOR hash + CSD scale, 0 $mul):
       - A6_dn4_engram      : B0_dn4_base + causal hashed bigram/trigram table (8192 rows each)
       - A7_wht_eng_ladder  : A3_wht_full_body + Engram + Depth Ladder (all three combined)

All integer inference ops are strictly multiplier-free (+, -, shifts, compares, selects, LUT).
At d=256 = 2^8, orthonormal WHT_256 = butterfly_8stages >> 4 (exact power-of-2 normalization!).

Usage:
  python bench_t1d_wht_ladder.py --self-test
  python bench_t1d_wht_ladder.py --run --task mqar --arm A3_wht_full_body --seed 0 --steps 1500 --outdir OUT
  python bench_t1d_wht_ladder.py --run --task lm   --arm A7_wht_eng_ladder --data DATA --seed 0 --steps 2000 --outdir OUT
  python bench_t1d_wht_ladder.py --report --outdir OUT
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m4_int8_shift_deltanet as m4  # noqa: E402
import bench_m8b_mqar_anatomy_hybrid as m8b  # noqa: E402

r5, sg, FRAC = m4.r5, m4.sg, m4.FRAC
XC = m4.XCFG
D_MODEL, N_LAYERS, N_HEADS, DK, K_TOPK = 256, 4, 4, 64, 8
HID_BASE = 384
FAIR_P = (8, 16, 32, 64, 128)
LADDER_W = (0.15, 0.20, 0.25, 0.40)


# ============================================================================ 0-mul WHT & CSD building blocks
def fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along last dim (d must be power of 2).
    At d=256, scale = 1/sqrt(256) = 1/16 == exact arithmetic right shift >> 4."""
    orig = x.shape
    d = orig[-1]
    assert (d & (d - 1)) == 0 and d > 0
    h = x.reshape(-1, d)
    step = 1
    while step < d:
        h = h.reshape(-1, d // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        step *= 2
    return h.reshape(orig) * (d ** -0.5)


def fwht_int(x: np.ndarray) -> np.ndarray:
    """Exact 0-multiply integer WHT for d=256 (8 butterfly stages + >> 4)."""
    orig = x.shape
    d = orig[-1]
    assert d == 256
    h = x.reshape(-1, d).astype(np.int64, copy=True)
    step = 1
    while step < d:
        v = h.reshape(-1, d // (2 * step), 2, step)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        step *= 2
    # arithmetic right shift by 4 (exact division by sqrt(256)=16)
    return (h >> 4).reshape(orig)


def csd_signed_ste(w: torch.Tensor, min_abs: float = 2.0 ** -8) -> torch.Tensor:
    """Signed 2-term CSD quantization with STE: 0 if |w| < min_abs else sign(w) * (2^e1 +- 2^e2)."""
    aw = w.abs()
    qmag = torch.where(aw < min_abs, torch.zeros_like(aw), r5.csd2_val(aw.clamp(min=min_abs)))
    q = torch.sign(w) * qmag
    return w + sg(q - w)


class CSDDiag(nn.Module):
    """Per-channel 0-mul signed 2-term CSD diagonal scale."""

    def __init__(self, d: int, init_scale: float = 1.0):
        super().__init__()
        self.w = nn.Parameter(torch.empty(d).uniform_(-init_scale, init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * csd_signed_ste(self.w)


class BlockTernaryLinear(nn.Module):
    """G independent block-diagonal ternary CSD linears: (..., G*bi) -> (..., G*bo). 0 $mul."""

    def __init__(self, d_in: int, d_out: int, groups: int = 4):
        super().__init__()
        assert d_in % groups == 0 and d_out % groups == 0
        self.groups, self.bi, self.bo = groups, d_in // groups, d_out // groups
        self.weight = nn.Parameter(torch.empty(groups, self.bo, self.bi).uniform_(-self.bi ** -0.5, self.bi ** -0.5))

    def qweight(self) -> torch.Tensor:
        w = self.weight
        g = w.abs().mean(dim=(1, 2), keepdim=True) + 1e-8
        t = torch.clamp(torch.round(w / g), -1, 1)
        s = r5.csd2_val(g)
        return w + sg(t * s - w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        xg = x.reshape(*orig, self.groups, self.bi)
        y = torch.einsum("...gi,goi->...go", xg, self.qweight())
        return y.reshape(*orig, self.groups * self.bo)


class MonarchWHTLinear(nn.Module):
    """0-mul Monarch-WHT projection: y = WHT_256(BlockTernary_4x64(q8(WHT_256(x)))).
    If pre_wht=True, assumes caller already applied q8(WHT_256(x)) so multiple projections share one WHT."""

    def __init__(self, d: int = 256, groups: int = 4, pre_wht: bool = False):
        super().__init__()
        self.d, self.groups, self.pre_wht = d, groups, pre_wht
        self.blk = BlockTernaryLinear(d, d, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x if self.pre_wht else m4.q8(fwht(x))
        return fwht(self.blk(h))


def relu2_lut_ste(z: torch.Tensor) -> torch.Tensor:
    """Exact M4 I8R2 ReLU^2 LUT quantization path (0 $mul)."""
    z = F.relu(z)
    zq, shz = m4.q8_parts(z)
    sq = zq * zq
    s2 = torch.clamp(torch.ceil(torch.log2(torch.clamp(sq.amax(-1, keepdim=True) / 127, min=1e-30))), min=0)
    q2 = torch.clamp(torch.floor(sq / 2 ** s2 + 0.5), -127, 127)
    zh = z + sg(zq * 2.0 ** (shz - FRAC) - z)
    soft = zh * zh
    return soft + sg(q2 * 2.0 ** (s2 + 2 * shz - 2 * FRAC) - soft)


class WHTDiagMLP(nn.Module):
    """Cactus-inspired 2-branch Monarch Walsh-Hadamard MLP with pure CSD diagonals (0 $mul).
    24x fewer MLP ops and 192x fewer MLP weights than dense 256->384->256 ternary MLP."""

    def __init__(self, d: int = 256, branches: int = 2):
        super().__init__()
        self.d, self.branches = d, branches
        self.s1 = nn.ModuleList([CSDDiag(d, 0.5) for _ in range(branches)])
        self.s2 = nn.ModuleList([CSDDiag(d, 0.5) for _ in range(branches)])

    def forward(self, xq: torch.Tensor) -> torch.Tensor:
        hx = m4.q8(fwht(xq))
        acc = 0.0
        for s1, s2 in zip(self.s1, self.s2):
            u = fwht(s1(hx))
            u = relu2_lut_ste(u)
            acc = acc + s2(fwht(u))
        return fwht(acc)


class WHTMonarchMLP(nn.Module):
    """Monarch-WHT block-ternary MLP: WHT -> 4x(64->96) -> ReLU^2 LUT -> 4x(96->64) -> WHT (0 $mul).
    4x fewer MLP weights and ~3.7x fewer MLP ops than dense 256->384->256 ternary MLP."""

    def __init__(self, d: int = 256, hid: int = 384, groups: int = 4):
        super().__init__()
        self.w1 = BlockTernaryLinear(d, hid, groups=groups)
        self.w2 = BlockTernaryLinear(hid, d, groups=groups)

    def forward(self, xq: torch.Tensor) -> torch.Tensor:
        hx = m4.q8(fwht(xq))
        z = relu2_lut_ste(self.w1(hx))
        return fwht(self.w2(z))


class EngramTable(nn.Module):
    """Causal hashed bigram + trigram static lookup memory (0 $mul even in the hash!)."""

    def __init__(self, d: int = 256, n_rows: int = 8192):
        super().__init__()
        assert (n_rows & (n_rows - 1)) == 0
        self.mask = n_rows - 1
        self.bi = nn.Embedding(n_rows, d)
        self.tri = nn.Embedding(n_rows, d)
        nn.init.normal_(self.bi.weight, std=0.02)
        nn.init.normal_(self.tri.weight, std=0.02)
        self.s_bi = nn.Parameter(torch.tensor(0.25))
        self.s_tri = nn.Parameter(torch.tensor(0.25))

    def _hashes(self, x: torch.Tensor):
        # strictly causal, pure bit-shifts + XOR (0 $mul!)
        x1 = F.pad(x[:, :-1], (1, 0), value=0)
        x2 = F.pad(x[:, :-2], (2, 0), value=0)
        h2 = ((x1 << 5) ^ (x1 >> 2) ^ (x << 1) ^ x) & self.mask
        h3 = ((x2 << 7) ^ (x2 >> 1) ^ (x1 << 3) ^ (x1 >> 3) ^ (x << 2) ^ x) & self.mask
        return h2, h3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h2, h3 = self._hashes(x)
        # per-row q8 pow2 static weights + CSD gate scale
        eb = m4.q8(self.bi(h2)) * csd_signed_ste(self.s_bi)
        et = m4.q8(self.tri(h3)) * csd_signed_ste(self.s_tri)
        return eb + et


# ============================================================================ DN4 block & full model
class T1DBlock(nn.Module):
    """Exact 0-mul DN4 block with pluggable mixer projection & MLP family."""

    def __init__(self, d=D_MODEL, hid=HID_BASE, H=N_HEADS, K=K_TOPK,
                 mixer_mode="dense", mlp_mode="dense", use_conv=False):
        super().__init__()
        self.d, self.hid, self.H, self.K, self.dk = d, hid, H, K, d // H
        self.mixer_mode, self.mlp_mode, self.use_conv = mixer_mode, mlp_mode, use_conv
        self.n1, self.n2 = r5.Norm(d, XC), r5.Norm(d, XC)
        if mixer_mode == "dense":
            self.wq, self.wk, self.wv = (r5.TLinear(d, d, XC) for _ in range(3))
            self.wg, self.wo = r5.TLinear(d, d, XC), r5.TLinear(d, d, XC)
        elif mixer_mode == "monarch_wht":
            self.wq = MonarchWHTLinear(d, groups=4, pre_wht=True)
            self.wk = MonarchWHTLinear(d, groups=4, pre_wht=True)
            self.wv = MonarchWHTLinear(d, groups=4, pre_wht=True)
            self.wg = MonarchWHTLinear(d, groups=4, pre_wht=True)
            self.wo = MonarchWHTLinear(d, groups=4, pre_wht=False)
        else:
            raise ValueError(mixer_mode)
        self.wa = r5.TLinear(d, H, XC, bias=True, bias_init=3.0)
        self.wb = r5.TLinear(d, H, XC, bias=True, bias_init=0.0)
        self.conv = m8b.Conv4(m8b.conv_init(d), tern=True) if use_conv else None
        if mlp_mode == "dense":
            self.w1, self.w2 = r5.TLinear(d, hid, XC), r5.TLinear(hid, d, XC)
        elif mlp_mode == "wht_diag":
            self.mlp_mod = WHTDiagMLP(d, branches=2)
        elif mlp_mode == "wht_monarch":
            self.mlp_mod = WHTMonarchMLP(d, hid=hid, groups=4)
        else:
            raise ValueError(mlp_mode)

    def mix(self, xq: torch.Tensor) -> torch.Tensor:
        B, T, d = xq.shape
        H, dk = self.H, self.dk
        hd = lambda t: t.view(B, T, H, dk).transpose(1, 2)
        xp = m4.q8(fwht(xq)) if self.mixer_mode == "monarch_wht" else xq
        qr, kr, vr = self.wq(xp), self.wk(xp), self.wv(xp)
        if self.conv is not None:
            qkv = self.conv(torch.cat([qr, kr, vr], dim=-1))
            qr, kr, vr = qkv.chunk(3, dim=-1)
        q = m8b.tern_topk_safe(hd(qr), self.K)
        k = m8b.tern_topk_safe(hd(kr), self.K)
        v = hd(torch.clamp(vr, -2.0, 2.0))
        fa = self.wa(xq)
        ac = torch.clamp(torch.sigmoid(fa), min=m4.A_MIN)
        lv = torch.tensor([x for x, _, _ in m4.DN_LV], device=fa.device)[sum((fa >= t).long() for t in m4.DN_THR)]
        gl = torch.log(ac + sg(1 - lv - ac))
        fb = self.wb(xq)
        bc = torch.sigmoid(fb)
        j = torch.round(F.softplus(-fb) / m4.LN2)
        beta = bc + sg(torch.where(j <= 4, torch.pow(2.0, -j), torch.zeros_like(j)) - bc)
        y = m4.gdr_chunk(q, k, v, gl.transpose(1, 2), beta.transpose(1, 2))
        return m4.pow2_gate(self.wg(xp)) * y.transpose(1, 2).reshape(B, T, d)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        xq = m4.q8(self.n2(x))
        if self.mlp_mode == "dense":
            return self.w2(relu2_lut_ste(self.w1(xq)))
        return self.mlp_mod(xq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.n1(x)
        xq = m4.q8(xn if self.use_conv else m4.tshift(xn))
        x = x + self.wo(m4.q8(self.mix(xq)))
        return x + self.mlp(x)


class T1DModel(nn.Module):
    def __init__(self, vocab: int, mixer_mode="dense", mlp_mode="dense",
                 ladder=False, engram=False, use_conv=False, fp_head=False):
        super().__init__()
        self.vocab, self.d, self.layers = vocab, D_MODEL, N_LAYERS
        self.mixer_mode, self.mlp_mode = mixer_mode, mlp_mode
        self.ladder, self.use_engram, self.use_conv, self.fp_head = ladder, engram, use_conv, fp_head
        self.emb = nn.Embedding(vocab, D_MODEL)
        nn.init.normal_(self.emb.weight, std=D_MODEL ** -0.5)
        self.engram = EngramTable(D_MODEL, 8192) if engram else None
        self.blocks = nn.ModuleList([
            T1DBlock(D_MODEL, HID_BASE, N_HEADS, K_TOPK, mixer_mode, mlp_mode, use_conv)
            for _ in range(N_LAYERS)
        ])
        self.nfs = nn.ModuleList([r5.Norm(D_MODEL, XC) for _ in range(N_LAYERS)]) if ladder else None
        self.nf = r5.Norm(D_MODEL, XC)
        self.head = nn.Linear(D_MODEL, vocab, bias=False) if fp_head else r5.TLinear(D_MODEL, vocab, XC)

    def forward(self, x: torch.Tensor, return_all: bool = False):
        h = self.emb(x)
        if self.engram is not None:
            h = h + self.engram(x)
        outs = []
        for i, b in enumerate(self.blocks):
            h = b(h)
            if return_all:
                nrm = self.nfs[i] if self.ladder else self.nf
                outs.append(self.head(m4.q8(nrm(h))))
        if return_all:
            return outs
        nrm = self.nfs[-1] if self.ladder else self.nf
        return self.head(m4.q8(nrm(h)))


def body_op_ledger(mixer_mode: str, mlp_mode: str, avg_layers: float = 4.0) -> dict:
    """Exact per-token body 0-mul op & weight-read accounting (per layer and scaled by avg_layers)."""
    d, hid = D_MODEL, HID_BASE
    wht_adds = d * int(round(math.log2(d)))  # 256 * 8 = 2048 butterfly adds
    if mixer_mode == "dense":
        mix_tern = 5 * d * d
        mix_wht = 0
        mix_w = 5 * d * d
    else:
        # 1 shared input WHT + 4 output WHTs (q,k,v,g) + 2 WHTs on wo = 7 WHTs; 5 x 4x(64x64) ternary
        mix_tern = 5 * (d * d // 4)
        mix_wht = 7 * wht_adds
        mix_w = 5 * (d * d // 4)
    if mlp_mode == "dense":
        mlp_tern = 2 * d * hid
        mlp_wht = 0
        mlp_w = 2 * d * hid
    elif mlp_mode == "wht_diag":
        # 1 shared input WHT + 2 branches * 2 WHT + 1 output WHT = 6 WHTs; 4*256 CSD diag scales
        mlp_tern = 4 * d
        mlp_wht = 6 * wht_adds
        mlp_w = 4 * d
    else:  # wht_monarch
        mlp_tern = 2 * (d * hid // 4)
        mlp_wht = 2 * wht_adds
        mlp_w = 2 * (d * hid // 4)
    per_layer_ops = mix_tern + mix_wht + mlp_tern + mlp_wht
    per_layer_w = mix_w + mlp_w
    base_per_layer = 5 * d * d + 2 * d * hid  # 524,288
    scale = avg_layers / N_LAYERS
    return {
        "per_layer_tern_ops": mix_tern + mlp_tern,
        "per_layer_wht_adds": mix_wht + mlp_wht,
        "per_layer_total_ops": per_layer_ops,
        "per_layer_body_weights": per_layer_w,
        "effective_layers": round(avg_layers, 3),
        "body_op_ratio_vs_base": round((per_layer_ops * scale) / base_per_layer, 4),
        "body_weight_ratio_vs_base": round(per_layer_w / base_per_layer, 4),
        "est_body_uJ_per_tok_C128": round(88.9 * (per_layer_ops * scale) / base_per_layer, 2),
    }


ARMS = {
    "B0_dn4_base":          dict(mixer_mode="dense",       mlp_mode="dense",       ladder=False, engram=False),
    "A1_wht_diag_mlp":      dict(mixer_mode="dense",       mlp_mode="wht_diag",    ladder=False, engram=False),
    "A2_wht_monarch_mlp":   dict(mixer_mode="dense",       mlp_mode="wht_monarch", ladder=False, engram=False),
    "A3_wht_full_body":     dict(mixer_mode="monarch_wht", mlp_mode="wht_monarch", ladder=False, engram=False),
    "A4_dn4_ladder":        dict(mixer_mode="dense",       mlp_mode="dense",       ladder=True,  engram=False),
    "A5_wht_ladder":        dict(mixer_mode="monarch_wht", mlp_mode="wht_monarch", ladder=True,  engram=False),
    "A6_dn4_engram":        dict(mixer_mode="dense",       mlp_mode="dense",       ladder=False, engram=True),
    "A7_wht_eng_ladder":    dict(mixer_mode="monarch_wht", mlp_mode="wht_monarch", ladder=True,  engram=True),
    "A8_wht_diag_ladder":   dict(mixer_mode="dense",       mlp_mode="wht_diag",    ladder=True,  engram=False),
    "A9_wht_diag_eng_lad":  dict(mixer_mode="dense",       mlp_mode="wht_diag",    ladder=True,  engram=True),
    "A10_wht_diag_engram":  dict(mixer_mode="dense",       mlp_mode="wht_diag",    ladder=False, engram=True),
}


def build_arm(arm: str, task: str, seed: int) -> T1DModel:
    torch.manual_seed(seed)
    cfg = dict(ARMS[arm])
    if task == "mqar":
        return T1DModel(vocab=m4.MQ_V, use_conv=False, fp_head=False, **cfg)
    if task == "lm":
        return T1DModel(vocab=4096, use_conv=True, fp_head=True, **cfg)
    raise ValueError(task)


# ============================================================================ training & evaluation
def step_loss(m: T1DModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not m.ladder:
        logits = m(x)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
    outs = m(x, return_all=True)
    return sum(w * F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100)
               for w, lg in zip(LADDER_W, outs))


@torch.no_grad()
def eval_mqar_all(m: T1DModel, n: int = 256, seed: int = 999) -> dict:
    m.eval()
    res = {}
    for P in FAIR_P:
        x_np, y_np = m4.mqar_batch(np.random.default_rng(seed + P), n, P)
        mask = y_np != -100
        if not m.ladder:
            preds = np.concatenate([m(torch.from_numpy(x_np[s:s + 64])).argmax(-1).numpy() for s in range(0, n, 64)])
            res[str(P)] = {"acc": round(float((preds[mask] == y_np[mask]).mean()), 4)}
        else:
            depth_logits = [[] for _ in range(N_LAYERS)]
            for s in range(0, n, 64):
                outs = m(torch.from_numpy(x_np[s:s + 64]), return_all=True)
                for li in range(N_LAYERS):
                    depth_logits[li].append(outs[li].numpy())
            d_lg = [np.concatenate(chunks, axis=0) for chunks in depth_logits]
            entry = {}
            for li in range(N_LAYERS):
                pr = d_lg[li].argmax(-1)
                entry[f"acc_L{li + 1}"] = round(float((pr[mask] == y_np[mask]).mean()), 4)
            entry["acc"] = entry[f"acc_L{N_LAYERS}"]
            # 0-mul top1-top2 logit margin early exit on query positions
            ee = {}
            for margin in (2.0, 4.0, 6.0, 8.0, 10.0):
                chosen = np.full(y_np.shape, -1, dtype=np.int64)
                exited = np.zeros(y_np.shape, dtype=bool)
                used_l = np.full(y_np.shape, N_LAYERS, dtype=np.int64)
                for li in range(N_LAYERS):
                    lg = d_lg[li]
                    top2 = np.partition(lg, -2, axis=-1)[..., -2:]
                    mrg = top2[..., 1] - top2[..., 0]
                    pr = lg.argmax(-1)
                    take = (~exited) & ((mrg >= margin) if li < N_LAYERS - 1 else True)
                    chosen[take] = pr[take]
                    used_l[take] = li + 1
                    exited |= take
                ee[f"m{margin:g}"] = {
                    "acc": round(float((chosen[mask] == y_np[mask]).mean()), 4),
                    "avg_L": round(float(used_l[mask].mean()), 3),
                }
            entry["early_exit"] = ee
            res[str(P)] = entry
    return res


def run_mqar(arm: str, seed: int, steps: int, lr: float, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    m = build_arm(arm, "mqar", seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed + 1000)
    B = 32
    t0 = time.time()
    m.train()
    for st in range(1, steps + 1):
        # exact m4 progressive MQAR curriculum
        frac = st / steps
        if frac < 0.25:
            P = int(rng.choice([4, 8]))
        elif frac < 0.50:
            P = int(rng.choice([8, 16]))
        elif frac < 0.75:
            P = int(rng.choice([16, 32]))
        else:
            P = int(rng.choice([16, 32, 64]))
        x_np, y_np = m4.mqar_batch(rng, B, P)
        # warmup + cosine
        wu = max(1, int(0.05 * steps))
        cur_lr = lr * (st / wu) if st <= wu else lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (st - wu) / max(1, steps - wu))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss = step_loss(m, torch.from_numpy(x_np), torch.from_numpy(y_np))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if st % 250 == 0 or st == steps:
            print(f"[mqar {arm} s{seed}] step {st}/{steps} P={P} loss={loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    dt = time.time() - t0
    ev = eval_mqar_all(m)
    avg_l = N_LAYERS
    if m.ladder:
        avg_l = ev["64"]["early_exit"]["m6"]["avg_L"]
    rec = {
        "task": "mqar", "arm": arm, "seed": seed, "steps": steps, "lr": lr,
        "params": sum(p.numel() for p in m.parameters()),
        "train_s": round(dt, 1),
        "body_ledger": body_op_ledger(m.mixer_mode, m.mlp_mode, avg_l),
        "mqar": ev,
    }
    out = os.path.join(outdir, f"mqar_{arm}_s{seed}_n{steps}.json")
    json.dump(rec, open(out, "w"), indent=1)
    print("DONE", out, json.dumps({k: v["acc"] for k, v in ev.items()}), flush=True)


@torch.no_grad()
def eval_lm_split(m: T1DModel, arr: np.ndarray, T: int = 256, B: int = 16) -> dict:
    m.eval()
    n = (len(arr) - 1) // T
    if not m.ladder:
        tot_nll, tot_tok = 0.0, 0
        for i in range(0, n, B):
            j = min(n, i + B)
            blk = np.stack([arr[k * T:(k + 1) * T + 1] for k in range(i, j)])
            x = torch.from_numpy(blk[:, :-1].astype(np.int64))
            y = torch.from_numpy(blk[:, 1:].astype(np.int64))
            lg = m(x)
            tot_nll += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item()
            tot_tok += y.numel()
        return {"ppl": round(math.exp(tot_nll / tot_tok), 3), "tokens": tot_tok}
    d_nll = [0.0] * N_LAYERS
    ee_nll = {mg: 0.0 for mg in (2.0, 4.0, 6.0, 8.0)}
    ee_l = {mg: 0.0 for mg in (2.0, 4.0, 6.0, 8.0)}
    tot_tok = 0
    for i in range(0, n, B):
        j = min(n, i + B)
        blk = np.stack([arr[k * T:(k + 1) * T + 1] for k in range(i, j)])
        x = torch.from_numpy(blk[:, :-1].astype(np.int64))
        y = torch.from_numpy(blk[:, 1:].astype(np.int64))
        outs = m(x, return_all=True)
        for li in range(N_LAYERS):
            d_nll[li] += F.cross_entropy(outs[li].reshape(-1, outs[li].shape[-1]), y.reshape(-1), reduction="sum").item()
        for mg in ee_nll:
            chosen = torch.empty_like(outs[0])
            exited = torch.zeros(y.shape, dtype=torch.bool)
            used = torch.full(y.shape, N_LAYERS, dtype=torch.float32)
            for li in range(N_LAYERS):
                top2 = outs[li].topk(2, dim=-1).values
                margin = top2[..., 0] - top2[..., 1]
                take = (~exited) & ((margin >= mg) if li < N_LAYERS - 1 else torch.ones_like(exited))
                chosen[take] = outs[li][take]
                used[take] = li + 1
                exited |= take
            ee_nll[mg] += F.cross_entropy(chosen.reshape(-1, chosen.shape[-1]), y.reshape(-1), reduction="sum").item()
            ee_l[mg] += used.sum().item()
        tot_tok += y.numel()
    res = {f"ppl_L{li + 1}": round(math.exp(d_nll[li] / tot_tok), 3) for li in range(N_LAYERS)}
    res["ppl"] = res[f"ppl_L{N_LAYERS}"]
    res["tokens"] = tot_tok
    res["early_exit"] = {
        f"m{mg:g}": {"ppl": round(math.exp(ee_nll[mg] / tot_tok), 3), "avg_L": round(ee_l[mg] / tot_tok, 3)}
        for mg in ee_nll
    }
    return res


def run_lm(arm: str, datadir: str, seed: int, steps: int, lr: float, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    tr = np.load(os.path.join(datadir, "train.npy"), mmap_mode="r")
    va = np.load(os.path.join(datadir, "val.npy"), mmap_mode="r")
    te = np.load(os.path.join(datadir, "test.npy"), mmap_mode="r")
    T, B = 256, 16
    nw = (len(tr) - 1) // T
    perm = np.random.default_rng(seed + 42).permutation(nw)
    m = build_arm(arm, "lm", seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    m.train()
    cursor = 0
    for st in range(1, steps + 1):
        idxs = perm[cursor:cursor + B]
        cursor += B
        if len(idxs) < B:
            cursor = 0
            idxs = perm[cursor:cursor + B]
            cursor += B
        blk = np.stack([tr[k * T:(k + 1) * T + 1] for k in idxs])
        x = torch.from_numpy(blk[:, :-1].astype(np.int64))
        y = torch.from_numpy(blk[:, 1:].astype(np.int64))
        wu = max(1, int(0.05 * steps))
        cur_lr = lr * (st / wu) if st <= wu else lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (st - wu) / max(1, steps - wu))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss = step_loss(m, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if st % 250 == 0 or st == steps:
            print(f"[lm {arm} s{seed}] step {st}/{steps} loss={loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    dt = time.time() - t0
    val_r = eval_lm_split(m, va)
    test_r = eval_lm_split(m, te)
    avg_l = test_r["early_exit"]["m4"]["avg_L"] if m.ladder else N_LAYERS
    rec = {
        "task": "lm", "arm": arm, "seed": seed, "steps": steps, "tokens_seen": steps * B * T, "lr": lr,
        "params": sum(p.numel() for p in m.parameters()),
        "train_s": round(dt, 1),
        "body_ledger": body_op_ledger(m.mixer_mode, m.mlp_mode, avg_l),
        "val": val_r, "test": test_r,
    }
    out = os.path.join(outdir, f"lm_{arm}_s{seed}_n{steps}.json")
    json.dump(rec, open(out, "w"), indent=1)
    print("DONE", out, "val_ppl=", val_r["ppl"], "test_ppl=", test_r["ppl"], flush=True)


def self_test():
    # 1. Exact integer WHT_256 (>> 4) parity vs float fwht on realistic unaligned integers
    rng = np.random.default_rng(0)
    xi = rng.integers(-32768, 32768, size=(1000, 256), dtype=np.int64)  # arbitrary Q16 (non-multiples of 256)
    yi = fwht_int(xi)
    yf = fwht(torch.from_numpy(xi.astype(np.float64))).numpy()
    max_err = float(np.abs(yi - yf).max())
    assert max_err < 1.0, f"WHT int parity err {max_err}"
    # involution: WHT(WHT(x)) == x
    x2 = fwht(fwht(torch.randn(4, 256)))
    assert torch.allclose(x2, fwht(fwht(x2)), atol=1e-5)
    print(f"ok  WHT-256 int (>> 4, 0 $mul) unaligned Q16 (1000x256) max_err={max_err:.4f} LSB (< 1.0 LSB) vs float64")
    # 2. Causality across ALL 8 arms (including Engram + Ladder + Conv4)
    X = torch.randint(0, 256, (2, 16))
    X2 = X.clone()
    X2[:, 7:] = 1
    for arm in ARMS:
        for task in ("mqar", "lm"):
            if ARMS[arm]["engram"] and task == "mqar":
                continue
            m = build_arm(arm, task, 0)
            m.eval()
            with torch.no_grad():
                y1, y2 = m(X), m(X2)
                assert torch.allclose(y1[:, :7], y2[:, :7], atol=1e-5), f"causality failed {arm} {task}"
                if m.ladder:
                    o1 = m(X, return_all=True)
                    assert len(o1) == N_LAYERS
        led = body_op_ledger(ARMS[arm]["mixer_mode"], ARMS[arm]["mlp_mode"])
        print(f"ok  {arm:18s} body_ops_ratio={led['body_op_ratio_vs_base']:.3f}x  est_C128_body={led['est_body_uJ_per_tok_C128']:5.2f} uJ/tok")
    print("SELF-TEST PASS")


def report(outdir: str):
    files = sorted(glob.glob(os.path.join(outdir, "*.json")))
    recs = [json.load(open(f)) for f in files]
    mq = [r for r in recs if r.get("task") == "mqar"]
    lm = [r for r in recs if r.get("task") == "lm"]
    if mq:
        print("## T1-D Phase A: Shifted MQAR (d=256, L=4, H=4, d_k=64, 0 $mul)")
        print("| Arm | Seed | Params | Body Ops vs B0 | Est Body uJ/tok | P=8 | P=16 | P=32 | P=64 | P=128 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in mq:
            bl = r["body_ledger"]
            ps = " | ".join(f"{r['mqar'][str(P)]['acc']:.4f}" for P in FAIR_P)
            print(f"| {r['arm']} | {r['seed']} | {r['params']:,} | {bl['body_op_ratio_vs_base']:.3f}x | {bl['est_body_uJ_per_tok_C128']:.2f} | {ps} |")
    if lm:
        print("\n## T1-D Phase B: FineWeb-Edu LM (d=256, L=4, H=4, d_k=64, V=4096, 0 $mul)")
        print("| Arm | Seed | Steps | Params | Body Ops vs B0 | Est Body uJ/tok | Val PPL | Test PPL | Early-Exit (m4) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in lm:
            bl = r["body_ledger"]
            ee = r["test"].get("early_exit", {}).get("m4")
            ees = f"PPL {ee['ppl']} @ avg L={ee['avg_L']}" if ee else "—"
            print(f"| {r['arm']} | {r['seed']} | {r['steps']} | {r['params']:,} | {bl['body_op_ratio_vs_base']:.3f}x | {bl['est_body_uJ_per_tok_C128']:.2f} | {r['val']['ppl']} | {r['test']['ppl']} | {ees} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--task", choices=("mqar", "lm"), default="mqar")
    ap.add_argument("--arm", default="B0_dn4_base")
    ap.add_argument("--data", default="results/t1d_wht_ladder/data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--outdir", default="results/t1d_wht_ladder/out")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.run:
        if a.task == "mqar":
            run_mqar(a.arm, a.seed, a.steps, a.lr, a.outdir)
        else:
            run_lm(a.arm, a.data, a.seed, a.steps, a.lr, a.outdir)
    if a.report:
        report(a.outdir)


if __name__ == "__main__":
    main()
