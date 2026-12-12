#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M6 Part 1: fair shifted-MQAR control matrix + variable key-value gap test.

Everything (MQAR generator, curriculum {4,8}->{8,16}->{16,32}->{16,32,64}, lengths, d=192, 4 layers, B=32,
AdamW + warmup/cosine schedule, DN4 / FPGDN / FPTF model code, integer forward) is imported READ-ONLY from
tools/bench_m4_int8_shift_deltanet.py. This file only adds:
  * the half-channel 1-token shift (m4.tshift) on the normalised mixer input of the FP baselines (FPBlockS),
  * DN4 without the shift (DNBlockNS),
  * Float-DN4: the exact DN4 block in float32 (float linears, L2-normalised q/k, float sigmoid alpha/beta/gate,
    float RMSNorm, same v clip, same ReLU MLP, same shift),
  * a variable-gap MQAR generator (gap in {0,1,2} filler tokens between k_i and v_i, L = L(P) + 2P).
Shift / no-shift variants of one arm are built from the same seed and only swap the block class, so the init and
the batch stream are identical (paired).

  --self-test
  --time --arm A [--task fair|gap] [--fixp P]
  --run --arm A --seed S --steps N --lr LR --task fair|gap --outdir DIR
  --report --outdir DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m4_int8_shift_deltanet as m4  # noqa: E402  (read-only import)

FAIR_P = (8, 16, 32, 64, 128)
GAP_P = (8, 16, 32, 64)
GAP_LEN = {P: m4.MQ_LEN[P] + 2 * P for P in m4.MQ_LEN}  # room for up to 2 fillers per pair


# ============================================================================ model variants
class DNBlockNS(m4.DNBlock):
    """DN4 block with the 1-token shift removed (ablation)."""

    def forward(self, x):
        x = x + self.wo(self.qa(self.mix(self.qa(self.n1(x)))))
        return x + self.mlp(x)


class FPBlockS(m4.FPBlock):
    """M4 FP block (GDN or RoPE attention) + the same half-channel 1-token shift on the normalised mixer input."""

    def forward(self, x):
        x = x + self.mixer(m4.tshift(self.n1(x)))
        return x + self.w2(F.silu(self.w1(self.n2(x))))


class FDNBlock(nn.Module):
    """Float-DN4: DNBlock with every quantiser removed (the quantisation upper bound of DN4)."""

    def __init__(self, d, hid, H=6, shift=True):
        super().__init__()
        self.H, self.dk, self.shift = H, d // H, shift
        self.n1, self.n2 = m4.RMS(d), m4.RMS(d)
        self.wq, self.wk, self.wv = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.wa, self.wb = nn.Linear(d, H), nn.Linear(d, H)
        nn.init.constant_(self.wa.bias, 3.0)  # same bias init as DN4's wa/wb
        nn.init.constant_(self.wb.bias, 0.0)
        self.wg, self.wo = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.w1, self.w2 = nn.Linear(d, hid, bias=False), nn.Linear(hid, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        xs = self.n1(x)
        xs = m4.tshift(xs) if self.shift else xs
        hd = lambda t: t.view(B, T, self.H, self.dk).transpose(1, 2)
        q, k = F.normalize(hd(self.wq(xs)), dim=-1), F.normalize(hd(self.wk(xs)), dim=-1)
        v = hd(torch.clamp(self.wv(xs), -2.0, 2.0))
        gl = torch.log(torch.clamp(torch.sigmoid(self.wa(xs)), min=m4.A_MIN))
        beta = torch.sigmoid(self.wb(xs))
        y = m4.gdr_chunk(q, k, v, gl.transpose(1, 2), beta.transpose(1, 2))
        x = x + self.wo(torch.sigmoid(self.wg(xs)) * y.transpose(1, 2).reshape(B, T, d))
        return x + self.w2(F.relu(self.w1(self.n2(x))))


class FDNLM(nn.Module):
    def __init__(self, d=192, layers=4, vocab=m4.MQ_V, H=6, shift=True):
        super().__init__()
        self.pattern = "F" * layers
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.blocks = nn.ModuleList([FDNBlock(d, 2 * d, H, shift) for _ in range(layers)])
        self.nf, self.head = m4.RMS(d), nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.nf(h))


# arm -> (builder, zero-multiply integer model?)
def build(arm, seed):
    if arm in ("DN4S", "DN4N"):
        m = m4.build("DN4", "mqar", seed)
        if arm == "DN4N":
            for b in m.blocks:
                b.__class__ = DNBlockNS
        return m
    if arm == "FDN4S":
        torch.manual_seed(seed)
        return FDNLM(shift=True)
    if arm in ("FPGDNS", "FPGDNN", "FPTFS", "FPTFN"):
        m = m4.build("FPGDN" if arm.startswith("FPGDN") else "FPTF", "mqar", seed)
        if arm.endswith("S"):
            for b in m.blocks:
                b.__class__ = FPBlockS
        return m
    raise ValueError(arm)


ARMS = ("DN4S", "DN4N", "FDN4S", "FPGDNS", "FPGDNN", "FPTFS", "FPTFN")


# ============================================================================ variable-gap MQAR
def gap_batch(rng, n, P, ret_gap=False):
    """Like m4.mqar_batch, but each (k_i, v_i) pair has gap_i in {0,1,2} filler tokens between key and value."""
    L = GAP_LEN[P]
    keys = np.argsort(rng.random((n, 128)), 1)[:, :P]
    vals = rng.integers(128, 256, size=(n, P))
    gaps = rng.integers(0, 3, size=(n, P))
    x = np.full((n, L), 256, dtype=np.int64)
    y = np.full((n, L), -100, dtype=np.int64)
    gq = np.full((n, L), -1, dtype=np.int64)
    for i in range(n):
        kpos = np.concatenate([[0], np.cumsum(2 + gaps[i])[:-1]])
        x[i, kpos], x[i, kpos + 1 + gaps[i]] = keys[i], vals[i]
        end = int(kpos[-1] + 2 + gaps[i, -1])
        pos = np.sort(rng.choice(np.arange(end, L), P, replace=False))
        perm = rng.permutation(P)
        x[i, pos], y[i, pos], gq[i, pos] = keys[i, perm], vals[i, perm], gaps[i, perm]
    return (x, y, gq) if ret_gap else (x, y)


@torch.no_grad()
def eval_gap(m, P, n=256, seed=999):
    x, y, gq = gap_batch(np.random.default_rng(seed + P), n, P, ret_gap=True)
    pf = np.concatenate([m(torch.from_numpy(x[s:s + 64])).argmax(-1).numpy() for s in range(0, n, 64)])
    mask = y != -100
    r = {"acc_float": round(float((pf[mask] == y[mask]).mean()), 4)}
    for g in range(3):
        mg = mask & (gq == g)
        r[f"acc_gap{g}"] = round(float((pf[mg] == y[mg]).mean()), 4)
        r[f"n_gap{g}"] = int(mg.sum())
    return r


# ============================================================================ run / report
def run_one(arm, seed, steps, lr, task, outdir):
    os.makedirs(outdir, exist_ok=True)
    out = f"{outdir}/{task}_{arm}_s{seed}_n{steps}_lr{lr:g}.json"
    if task == "gap":
        m4.mqar_batch = gap_batch  # m4.train draws its batches through this module global
    m = build(arm, seed)
    dt = m4.train(m, steps, "mqar", seed, lr=lr, log=100)
    r = {"arm": arm, "task": task, "seed": seed, "steps": steps, "lr": lr, "params": m4.nparams(m),
         "train_s": round(dt, 1), "torch": torch.__version__, "threads": torch.get_num_threads()}
    m.eval()
    t = time.time()
    if task == "fair":
        r["mqar"] = {str(P): m4.eval_mqar(m, P, do_int=(arm == "DN4S" and P >= 16)) for P in FAIR_P}
    else:
        r["gap"] = {str(P): eval_gap(m, P) for P in GAP_P}
    r["eval_s"] = round(time.time() - t, 1)
    torch.save(m.state_dict(), out.replace(".json", ".pt"))
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r), flush=True)


def ms(v):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "") + f" (n={len(v)})"


def report(outdir):
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{outdir}/**/*.json", recursive=True)) if "arm" in open(f).read(200)]
    groups = {}
    for r in R:
        groups.setdefault((r["task"], r["arm"], r["steps"], r["lr"]), []).append(r)
    print("## 1A fair MQAR, float accuracy mean ± σ over seeds\n| arm | steps | lr | seeds | params | "
          + " | ".join(f"P={P}" for P in FAIR_P) + " |\n|" + "---|" * (5 + len(FAIR_P)))
    for (task, arm, steps, lr), rs in sorted(groups.items()):
        if task != "fair":
            continue
        cells = [ms([r["mqar"][str(P)]["acc_float"] for r in rs]) for P in FAIR_P]
        print(f"| {arm} | {steps} | {lr:g} | {sorted(r['seed'] for r in rs)} | {rs[0]['params']:,} | " + " | ".join(cells) + " |")
    print("\n## 1A per-seed float accuracy\n| arm | steps | lr | seed | train s | " + " | ".join(f"P={P}" for P in FAIR_P)
          + " |\n|" + "---|" * (5 + len(FAIR_P)))
    for r in sorted(R, key=lambda r: (r["task"], r["arm"], r["steps"], r["lr"], r["seed"])):
        if r["task"] == "fair":
            print(f"| {r['arm']} | {r['steps']} | {r['lr']:g} | {r['seed']} | {r['train_s']} | "
                  + " | ".join(f"{r['mqar'][str(P)]['acc_float']:.4f}" for P in FAIR_P) + " |")
    print("\n## 1A DN4S pure-integer audit (P>=16)\n| seed | P | acc float | acc int | |Δ| | int/float pred agree | "
          "max|S| per layer | drift LSB (P>=64) |\n|---|---|---|---|---|---|---|---|")
    for r in R:
        if r["task"] == "fair" and r["arm"] == "DN4S":
            for P in FAIR_P:
                e = r["mqar"][str(P)]
                if "acc_int" in e:
                    S = [e.get(f"L{i}_maxS") for i in range(4)]
                    dr = [e.get(f"L{i}_drift_lsb") for i in range(4)]
                    print(f"| {r['seed']} | {P} | {e['acc_float']:.4f} | {e['acc_int']:.4f} | "
                          f"{abs(e['acc_int'] - e['acc_float']):.4f} | {e['int_float_pred_agree']:.4f} | {S} | "
                          f"{dr if dr[0] is not None else '—'} |")
    print("\n## 1B variable-gap MQAR (gap in {0,1,2}), float accuracy by gap of the queried pair\n"
          "| arm | seed | P | all | gap=0 | gap=1 | gap=2 |\n|---|---|---|---|---|---|---|")
    for r in sorted(R, key=lambda r: (r["arm"], r["seed"])):
        if r["task"] == "gap":
            for P in GAP_P:
                e = r["gap"][str(P)]
                print(f"| {r['arm']} | {r['seed']} | {P} | {e['acc_float']:.4f} | {e['acc_gap0']:.4f} | "
                      f"{e['acc_gap1']:.4f} | {e['acc_gap2']:.4f} |")


# ============================================================================ self test
def self_test():
    # gap generator: every query label is the value bound to its key; gaps really are 0/1/2 fillers
    for P in GAP_P:
        x, y, gq = gap_batch(np.random.default_rng(P), 8, P, ret_gap=True)
        assert x.shape[1] == GAP_LEN[P]
        for i in range(8):
            kv, p, gs = {}, 0, []
            while len(kv) < P:
                k = x[i, p]
                g = next(j for j in range(3) if x[i, p + 1 + j] != 256)
                assert all(x[i, p + 1 + j] == 256 for j in range(g)) and k < 128 <= x[i, p + 1 + g] < 256
                kv[k] = x[i, p + 1 + g]
                gs.append(g)
                p += 2 + g
            pos = np.where(y[i] != -100)[0]
            assert len(pos) == P and pos.min() >= p and all(kv[x[i, q]] == y[i, q] for q in pos)
            assert all(gq[i, q] == gs[list(kv).index(x[i, q])] for q in pos)
    print("ok  gap generator: labels bound, gaps in {0,1,2} fillers, queries after the context")
    X = torch.from_numpy(m4.mqar_batch(np.random.default_rng(0), 2, 16)[0])
    a, b = build("DN4S", 3), build("DN4N", 3)
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    with torch.no_grad():
        assert not torch.equal(a(X), b(X))
    a, b = build("FPGDNN", 3), build("FPGDNS", 3)
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    with torch.no_grad():
        assert not torch.equal(a(X), b(X))
    print("ok  shift / no-shift pairs share the exact init (DN4, FPGDN) and differ only by the shift")
    for arm in ARMS:
        m = build(arm, 0)
        with torch.no_grad():
            assert m(X).shape == (2, X.shape[1], m4.MQ_V)
        print(f"ok  {arm}: {m4.nparams(m):,} params")
    # Float-DN4 shares DN4's shift: output at t=0 must not depend on x[1:] and t must not depend on t+1
    m = build("FDN4S", 0)
    with torch.no_grad():
        X2 = X.clone()
        X2[:, 5:] = 256
        assert torch.allclose(m(X)[:, :5], m(X2)[:, :5], atol=1e-5)
    print("ok  Float-DN4 is causal")
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arm", default="DN4S")
    ap.add_argument("--task", default="fair", choices=("fair", "gap"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--fixp", type=int, default=16, help="--time: fixed P (16 ~ curriculum-average length)")
    ap.add_argument("--outdir", default="results/m6_mqar_dn_rtl/mqar")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.time:
        if a.task == "gap":
            m4.mqar_batch = gap_batch
        m4.MQ_FIX = a.fixp
        m = build(a.arm, 0)
        dt = m4.train(m, a.steps, "mqar", 0, max_steps=6, log=10 ** 9)
        print(json.dumps({"arm": a.arm, "task": a.task, "P": a.fixp, "threads": torch.get_num_threads(),
                          "s_per_step": round(dt / 6, 3)}), flush=True)
    if a.run:
        run_one(a.arm, a.seed, a.steps, a.lr, a.task, a.outdir)
    if a.report:
        report(a.outdir)


if __name__ == "__main__":
    sys.exit(main())
