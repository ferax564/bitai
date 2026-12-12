#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 5 Bet A — contextual MLP sparsity on Qwen2.5-3B-4bit (+ SmolLM2-135M) and a sparse Metal MLP stack.

  --self-test  sparse 4-bit / T128 Metal kernels == dense reference, WHT identity, 2-bit sketch + scalar
               threshold predictor, oracle pruning identity (p=100% == dense), requantized W_down^T path
  --gate0      zero-shot oracle top-p% MLP sparsity, exact end-to-end PPL (scores: full|act|gate)
  --gate0b     SmolLM2-135M trained-in sparsity (ReLU/SiLU + top-p mask) short finetune vs dense finetune
  --gate1      2-bit randomized-WHT sketch of W_gate (+W_up) + per-layer scalar tau: oracle mass recall,
               end-to-end PPL with predicted masks, predictor latency vs dense MLP
  --gate2      sparse 4-bit and sparse T128 Metal MLP kernels vs dense MLX 4-bit / FP16, full pipeline
               (predictor -> thresholded gate/up -> skip-row down), measured end-to-end decode

Sparse MLP layout: active neuron i needs row i of W_gate, W_up and column i of W_down. W_down^T [H, D] is
re-quantized along D so all three are row gathers. Kernels take the predictor score and a scalar tau directly
(no argpartition, no sort, no index compaction, no host sync): inactive simdgroups exit early, and the down
kernel skips rows with a uniform branch. Only small cached models are loaded (SmolLM2-135M, Qwen2.5-3B-4bit).
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import resource
import sys
import time

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bonsai_ternary_g128 import pack_ternary_g128, t128_numpy, unpack_ternary_g128  # noqa: E402

SMOL = "HuggingFaceTB/SmolLM2-135M"
QWEN = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ALLOWED = {SMOL, QWEN}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT8 = "/tmp/text8_dl/text8"
PS = (0.05, 0.10, 0.15, 0.25, 0.35, 0.50)
METRICS = ("full", "act", "gate")
L_EVAL, N_WIN = 2048, 2
mx.set_cache_limit(512 << 20)
mx.set_memory_limit(int(3.6 * 2**30))  # hard-ish ceiling: never freeze the 18 GB Mac


# ============================================================================ memory / io
def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # macOS: bytes


def mem_report() -> dict:
    return {"peak_rss_gb": round(rss_gb(), 3), "mlx_peak_gb": round(mx.get_peak_memory() / 2**30, 3)}


def guard_mem(tag: str, limit_gb: float = 3.9) -> None:
    m = max(rss_gb(), mx.get_peak_memory() / 2**30)
    if m > limit_gb:
        raise SystemExit(f"[{tag}] memory {m:.2f} GB > {limit_gb} GB safety limit — abort")


def grad_checkpoint(layer):  # mlx_lm.tuner.trainer pattern: recompute block activations in backward
    fn = type(layer).__call__
    if getattr(fn, "_ckpt", False):
        return

    def ck(model, *args, **kwargs):
        def inner(params, *a, **k):
            model.update(params)
            return fn(model, *a, **k)
        return mx.checkpoint(inner)(model.trainable_parameters(), *args, **kwargs)

    ck._ckpt = True
    type(layer).__call__ = ck


def free() -> None:
    gc.collect()
    mx.clear_cache()


def load_model(name: str):
    assert name in ALLOWED, f"model {name} not in allow-list"
    from mlx_lm import load
    return load(name)


def docs_ids(tok, name: str) -> list[int]:
    """docs/**/*.md tokenized; snapshot cached so concurrent doc edits never shift the eval text."""
    path = f"/tmp/r5_docs_{name.split('/')[-1]}.npy"
    if os.path.exists(path):
        return np.load(path).tolist()
    files = sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True))
    files = [f for f in files if "r5-betA-betB2" not in f]
    ids = tok.encode("\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files))
    np.save(path, np.array(ids, dtype=np.int32))
    return ids


def text8_ids(tok, lo: int, hi: int) -> list[int]:
    with open(TEXT8, "rb") as f:
        f.seek(lo)
        return tok.encode(f.read(hi - lo).decode("ascii"))


def dequant(lin) -> mx.array:
    if isinstance(lin, nn.QuantizedLinear):
        return mx.dequantize(lin.weight, lin.scales, lin.biases, lin.group_size, lin.bits).astype(mx.float32)
    return lin.weight.astype(mx.float32)


def windows(ids, L=L_EVAL, n=N_WIN, off=0):
    return [ids[off + i * L: off + (i + 1) * L] for i in range(n)]


# ============================================================================ patched MLP (gate 0 / gate 1)
class Cfg:
    mode = "dense"  # dense | oracle | pred
    p = 1.0
    metric = "full"
    m = 1.5  # overselect (pred)
    wdt = False  # use requantized W_down^T (row-gather layout)
    wdt_gs, wdt_bits = 64, 4
    record = None
    active: list = []


CFG = Cfg()


class PatchedMLP(nn.Module):
    def __init__(self, inner, idx: int):
        super().__init__()
        self.inner, self.idx = inner, idx
        self.colnorm = mx.linalg.norm(dequant(inner.down_proj), axis=0)  # ||W_down[:, i]||_2
        mx.eval(self.colnorm)  # one dequantized [D, H] fp32 transient at a time
        self.sk = None
        self.wdt = None

    def __call__(self, x):
        if CFG.record is not None:
            CFG.record[self.idx] = x[0].astype(mx.float16)
        if x.shape[1] <= 512:
            return self._mlp(x)
        out = []  # MLP is per-token: chunk + eval to bound [L, H] temporaries (Qwen 2048 x 11008)
        for s in range(0, x.shape[1], 512):
            out.append(self._mlp(x[:, s: s + 512]))
            mx.eval(out[-1], CFG.active)
        return mx.concatenate(out, axis=1)

    def _mlp(self, x):
        m = self.inner
        g, u = m.gate_proj(x), m.up_proj(x)
        a = nn.silu(g) * u
        if CFG.mode == "oracle" and CFG.p < 1.0:
            s = {"full": mx.abs(a) * self.colnorm, "act": mx.abs(a), "gate": mx.abs(g)}[CFG.metric]
            k = max(1, int(round(CFG.p * a.shape[-1])))
            thr = mx.min(mx.topk(s.astype(mx.float32), k, axis=-1), axis=-1, keepdims=True)
            a = mx.where(s >= thr, a, 0)
        elif CFG.mode == "pred":
            keep = sketch_score(self.sk, x.astype(mx.float32), self.colnorm) > self.sk["tau"][(CFG.p, CFG.m)]
            CFG.active.append(mx.mean(keep))
            a = mx.where(keep, a, 0)
        if CFG.wdt and self.wdt is not None:
            wq, sc, bi = self.wdt
            return mx.quantized_matmul(a, wq, sc, bi, transpose=False, group_size=CFG.wdt_gs, bits=CFG.wdt_bits)
        return m.down_proj(a)


def patch(model) -> list[PatchedMLP]:
    out = []
    for i, layer in enumerate(model.model.layers):
        layer.mlp = PatchedMLP(layer.mlp, i)
        out.append(layer.mlp)
    mx.eval([p.colnorm for p in out])
    return out


def head(model, h):
    return model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)


def nll_tokens(model, ids) -> np.ndarray:
    h = model.model(mx.array(ids)[None])
    mx.eval(h)
    tgt = mx.array(ids[1:])
    out = []
    for s in range(0, len(ids) - 1, 512):
        lg = head(model, h[:, s: min(len(ids) - 1, s + 512)])[0].astype(mx.float32)
        t = tgt[s: s + lg.shape[0]]
        nll = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0]
        mx.eval(nll)
        out.append(np.array(nll))
    return np.concatenate(out)


def ppl(model, wins) -> float:
    return float(np.exp(np.concatenate([nll_tokens(model, w) for w in wins]).mean()))


# ============================================================================ gate 0
def gate0(names=(SMOL, QWEN)) -> dict:
    res = {}
    for name in names:
        model, tok = load_model(name)
        mlps = patch(model)
        wins = windows(docs_ids(tok, name))
        CFG.mode = "dense"
        t0 = time.time()
        base = ppl(model, wins)
        r = {"dense_ppl": base, "tokens": N_WIN * L_EVAL, "H": int(mlps[0].colnorm.shape[0]), "rows": []}
        print(f"[g0] {name} dense PPL {base:.4f} ({time.time() - t0:.1f}s)", flush=True)
        CFG.mode = "oracle"
        for metric in METRICS:
            CFG.metric = metric
            for p in PS:
                CFG.p = p
                v = ppl(model, wins)
                r["rows"].append({"metric": metric, "p": p, "ppl": v, "dppl_pct": 100 * (v / base - 1)})
                print(f"[g0] {name.split('/')[-1]} {metric:4s} p={p:.2f} PPL {v:.4f} ({100 * (v / base - 1):+.2f}%)",
                      flush=True)
                guard_mem("g0")
        CFG.p = 1.0
        if name == QWEN:  # cost of re-quantizing W_down^T along D (the sparse row-gather layout)
            r["wdt_requant"] = []
            for gs, bits in ((64, 4), (32, 4), (64, 8)):
                for mm in mlps:
                    mm.wdt = mx.quantize(dequant(mm.inner.down_proj).T, group_size=gs, bits=bits)
                    mx.eval(mm.wdt)
                CFG.wdt, CFG.wdt_gs, CFG.wdt_bits = True, gs, bits
                v = ppl(model, wins)
                CFG.wdt = False
                r["wdt_requant"].append({"group": gs, "bits": bits, "ppl": v, "dppl_pct": 100 * (v / base - 1)})
                print(f"[g0] W_down^T requant g{gs} {bits}-bit PPL {v:.4f} ({100 * (v / base - 1):+.3f}%)", flush=True)
            for mm in mlps:
                mm.wdt = None
        for metric in METRICS:
            ok = [x["p"] for x in r["rows"] if x["metric"] == metric and x["dppl_pct"] <= 1.0]
            r[f"min_p_le1pct_{metric}"] = min(ok) if ok else None
        r["mem"] = mem_report()
        res[name] = r
        CFG.mode = "dense"
        del model, mlps
        free()
    return res


# ============================================================================ gate 0B (SmolLM trained sparsity)
class TrainMLP(nn.Module):
    def __init__(self, inner, act: str, p: float):
        super().__init__()
        self.gate_proj = nn.Linear(1, 1, bias=False)
        self.up_proj = nn.Linear(1, 1, bias=False)
        self.down_proj = nn.Linear(1, 1, bias=False)
        for n in ("gate_proj", "up_proj", "down_proj"):
            getattr(self, n).weight = getattr(inner, n).weight.astype(mx.float32)
        self.act, self.p = act, p
        self.stats = None

    def __call__(self, x):
        g, u = self.gate_proj(x), self.up_proj(x)
        a = (nn.relu(g) if self.act == "relu" else nn.silu(g)) * u
        if self.stats is not None and self.act == "relu":
            self.stats.append(mx.mean(g > 0))
        if self.p < 1.0:
            s = mx.stop_gradient(mx.abs(a) * mx.linalg.norm(self.down_proj.weight, axis=0))
            k = max(1, int(round(self.p * a.shape[-1])))
            thr = mx.min(mx.topk(s, k, axis=-1), axis=-1, keepdims=True)
            a = mx.where(s >= thr, a, 0)
        if self.stats is not None:
            self.stats.append(mx.mean(a != 0))
        return self.down_proj(a)


def gate0b(arms=(("silu", 1.0), ("silu", 0.25), ("relu", 0.25), ("relu", 0.15)), steps=500, B=4, T=512,
           lr=2e-4, seed=0) -> dict:
    from mlx_lm import load
    _, tok = load(SMOL)
    d_ids = docs_ids(tok, SMOL)
    t8_tr = np.array(text8_ids(tok, 0, 5_000_000), dtype=np.int32)
    t8_ev = text8_ids(tok, 99_000_000, 99_040_000)
    d_tr = np.array(d_ids[3 * L_EVAL * N_WIN:], dtype=np.int32)  # eval windows (first 4096 tok) held out
    ev = {"docs": windows(d_ids), "text8": windows(t8_ev)}
    del _
    res = {"steps": steps, "batch_tokens": B * T, "train_tokens": steps * B * T, "lr": lr, "arms": []}

    def eval_all(model, mlps):
        out = {}
        for k, w in ev.items():
            for mm in mlps:
                mm.stats = []
            out[f"ppl_{k}"] = ppl(model, w)
            act = np.array([float(s) for mm in mlps for s in mm.stats])
            if mlps[0].act == "relu":
                out[f"relu_pos_frac_{k}"] = float(act[0::2].mean())
                act = act[1::2]
            out[f"active_frac_{k}"] = float(act.mean())
            for mm in mlps:
                mm.stats = None
        return out

    # zero-shot rows (no finetune) for every arm config
    for act, p in arms:
        model, _ = load(SMOL)
        model.freeze()
        mlps = []
        for layer in model.model.layers:
            layer.mlp = TrainMLP(layer.mlp, act, p)
            mlps.append(layer.mlp)
        rng = np.random.default_rng(seed)
        for layer in model.model.layers:
            grad_checkpoint(layer)
        zs = eval_all(model, mlps)
        print(f"[g0b] {act} p={p} zero-shot {zs}", flush=True)
        model.freeze()
        for mm in mlps:
            mm.unfreeze()

        def loss_fn(mdl, x, y):
            return nn.losses.cross_entropy(mdl(x).astype(mx.float32), y, reduction="mean")

        sched = optim.join_schedules([optim.linear_schedule(1e-7, lr, 30), optim.cosine_decay(lr, steps - 30, lr * 0.1)],
                                     [30])
        opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
        vg = nn.value_and_grad(model, loss_fn)
        t0, losses = time.time(), []
        for it in range(steps):
            src = t8_tr if it % 2 == 0 else d_tr
            st = rng.integers(0, len(src) - T - 1, B)
            xb = np.stack([src[s: s + T + 1] for s in st])
            loss, grads = vg(model, mx.array(xb[:, :-1]), mx.array(xb[:, 1:]))
            opt.update(model, grads)
            mx.eval(model.trainable_parameters(), opt.state, loss)
            losses.append(float(loss))
            if it % 100 == 0 or it == steps - 1:
                print(f"[g0b] {act} p={p} step {it} loss {np.mean(losses[-50:]):.4f} {time.time() - t0:.0f}s "
                      f"{mem_report()}", flush=True)
                guard_mem("g0b")
        ft = eval_all(model, mlps)
        row = {"act": act, "p": p, "zero_shot": zs, "finetuned": ft, "train_s": round(time.time() - t0, 1),
               "final_loss": float(np.mean(losses[-50:])), "mem": mem_report()}
        print(f"[g0b] {act} p={p} finetuned {ft}", flush=True)
        res["arms"].append(row)
        del model, mlps, opt, vg, grads
        free()
    base = next(a for a in res["arms"] if a["act"] == "silu" and a["p"] == 1.0)
    for a in res["arms"]:
        for k in ("docs", "text8"):
            a[f"dppl_vs_dense_ft_{k}_pct"] = 100 * (a["finetuned"][f"ppl_{k}"] / base["finetuned"][f"ppl_{k}"] - 1)
            a[f"dppl_vs_teacher_{k}_pct"] = 100 * (a["finetuned"][f"ppl_{k}"] / base["zero_shot"][f"ppl_{k}"] - 1)
    return res


# ============================================================================ gate 1: 2-bit randomized-WHT sketch
def make_sketch(wg: mx.array, wu: mx.array | None, ds: int, wht: bool, seed: int = 0, bits: int = 2,
                group: int = 64) -> dict:
    """W rows -> Q_bits(H_D(sigma * W)[:, :ds]) (randomized Hadamard + coordinate subsample)."""
    D = wg.shape[1]
    sigma = mx.array(np.random.default_rng(seed).choice([-1.0, 1.0], D).astype(np.float32))
    sk = {"ds": ds, "wht": wht, "sigma": sigma, "D": D, "bits": bits, "group": group, "tau": {}}

    def q(w):
        wr = mx.hadamard_transform(w * sigma, scale=1 / math.sqrt(D))[:, :ds] if wht else w[:, :ds]
        return mx.quantize(wr, group_size=group, bits=bits)

    sk["g"] = q(wg)
    sk["u"] = q(wu) if wu is not None else None
    mx.eval(sk["g"], sk["u"])
    return sk


def sketch_rot(sk, x):
    if not sk["wht"]:
        return x[..., : sk["ds"]]
    return mx.hadamard_transform(x * sk["sigma"], scale=1 / math.sqrt(sk["D"]))[..., : sk["ds"]]


def sketch_score(sk, x, colnorm=None):
    xr = sketch_rot(sk, x)
    f = sk["D"] / sk["ds"]
    gh = f * mx.quantized_matmul(xr, *sk["g"], transpose=True, group_size=sk["group"], bits=sk["bits"])
    if sk["u"] is None:
        return gh  # silu monotone on g>0; neurons with g<0 contribute |silu| <= 0.28|u|
    uh = f * mx.quantized_matmul(xr, *sk["u"], transpose=True, group_size=sk["group"], bits=sk["bits"])
    return mx.abs(nn.silu(gh) * uh) * colnorm


def calib_tau(score_cal: np.ndarray, frac: float) -> float:
    flat = score_cal.reshape(-1)
    k = int(round((1 - min(frac, 1.0)) * (flat.size - 1)))
    return float(np.partition(flat, k)[k])


def recall_stats(s_star: np.ndarray, top: np.ndarray, sel: np.ndarray) -> dict:
    """mass recall = sum_{sel & top} s* / sum_{top} s*, per token then mean."""
    mt = (s_star * top).sum(-1)
    rec = (s_star * top * sel).sum(-1) / np.maximum(mt, 1e-30)
    tot = (s_star * sel).sum(-1) / np.maximum(s_star.sum(-1), 1e-30)
    return {"mass_recall": float(rec.mean()), "mass_recall_p10": float(np.percentile(rec, 10)),
            "set_recall": float(((top & sel).sum(-1) / np.maximum(top.sum(-1), 1)).mean()),
            "total_mass": float(tot.mean()), "sel_frac": float(sel.mean())}


SK_CFGS = (("gate", 2048, False), ("gate", 2048, True), ("gate", 1024, True), ("gate", 512, True),
           ("gateup", 1024, True), ("gateup", 512, True))
G1_PS = (0.10, 0.25, 0.50)
G1_MS = (1.0, 1.5, 2.0)


def gate1(recall_only=False, n_cal=512, n_test=512, ppl_cfgs=(("gate", 1024, True), ("gateup", 512, True)),
          ppl_pm=((0.25, 1.5), (0.25, 2.0), (0.50, 1.0), (0.50, 1.5))) -> dict:
    model, tok = load_model(QWEN)
    mlps = patch(model)
    ids = docs_ids(tok, QWEN)
    off = 3 * L_EVAL * N_WIN  # calibration text disjoint from the PPL eval windows
    CFG.record = {}
    model.model(mx.array(ids[off: off + n_cal + n_test])[None])
    mx.eval(list(CFG.record.values()))
    X = dict(CFG.record)
    CFG.record = None
    nL = len(mlps)
    agg = {}  # (cfg, p, m) -> list of per-layer stats
    keep_sk = {c: [] for c in ppl_cfgs}
    t0 = time.time()
    for li, mm in enumerate(mlps):
        x = X[li].astype(mx.float32)
        wg, wu = dequant(mm.inner.gate_proj), dequant(mm.inner.up_proj)
        g = x @ wg.T
        a = nn.silu(g) * (x @ wu.T)
        s_star = np.array(mx.abs(a) * mm.colnorm)
        st, sc = s_star[n_cal:], None
        tops = {}
        for p in G1_PS:
            k = int(round(p * st.shape[1]))
            thr = -np.partition(-st, k - 1, axis=1)[:, k - 1: k]
            tops[p] = st >= thr
        # ceilings: exact fp gate / exact oracle score under one global per-layer tau (isolates scalar-tau cost)
        for cfg, sc in ((("exact_gate", 2048, False), np.array(g)), (("exact_oracle", 2048, False), s_star)):
            for p in G1_PS:
                for m in G1_MS:
                    tau = calib_tau(sc[:n_cal], m * p)
                    agg.setdefault((cfg, p, m), []).append(recall_stats(st, tops[p], sc[n_cal:] > tau))
        for cfg in SK_CFGS:
            mode, ds, wht = cfg
            sk = make_sketch(wg, wu if mode == "gateup" else None, ds, wht)
            sc = np.array(sketch_score(sk, x, mm.colnorm))
            for p in G1_PS:
                for m in G1_MS:
                    tau = calib_tau(sc[:n_cal], m * p)
                    sk["tau"][(p, m)] = tau
                    agg.setdefault((cfg, p, m), []).append(recall_stats(st, tops[p], sc[n_cal:] > tau))
            if cfg in keep_sk:
                keep_sk[cfg].append({k: v for k, v in sk.items()})
        del wg, wu, g, a, x
        free()
        guard_mem("g1")
        if li % 6 == 0:
            print(f"[g1] layer {li}/{nL} {time.time() - t0:.0f}s {mem_report()}", flush=True)
    rows = []
    for (cfg, p, m), L in agg.items():
        mr = np.array([d["mass_recall"] for d in L])
        rows.append({"mode": cfg[0], "ds": cfg[1], "wht": cfg[2], "p": p, "overselect": m,
                     "mass_recall_mean": float(mr.mean()), "mass_recall_min_layer": float(mr.min()),
                     "layers_ge95": int((mr >= 0.95).sum()),
                     "mass_recall_p10_tok": float(np.mean([d["mass_recall_p10"] for d in L])),
                     "set_recall": float(np.mean([d["set_recall"] for d in L])),
                     "total_mass": float(np.mean([d["total_mass"] for d in L])),
                     "sel_frac": float(np.mean([d["sel_frac"] for d in L])),
                     "sketch_bpw": cfg[1] / 2048 * (2 + 32 / 64) * (2 if cfg[0] == "gateup" else 1)})
    for r in rows:
        print(f"[g1] {r['mode']:6s} ds={r['ds']:4d} wht={int(r['wht'])} p={r['p']:.2f} m={r['overselect']:.1f} "
              f"recall {r['mass_recall_mean']:.3f} (min {r['mass_recall_min_layer']:.3f}, >=.95: {r['layers_ge95']}) "
              f"sel {r['sel_frac']:.3f}", flush=True)
    if recall_only:
        del model, mlps, X
        free()
        return {"n_cal": n_cal, "n_test": n_test, "rows": rows, "mem": mem_report()}
    # end-to-end PPL with predicted masks (all 36 layers)
    wins = windows(ids)
    CFG.mode = "dense"
    base = ppl(model, wins)
    pp = []
    for cfg in ppl_cfgs:
        for li, mm in enumerate(mlps):
            mm.sk = keep_sk[cfg][li]
        for p, m in ppl_pm:
            CFG.mode, CFG.p, CFG.m, CFG.active = "pred", p, m, []
            v = ppl(model, wins)
            act = float(np.mean([float(z) for z in CFG.active]))
            pp.append({"mode": cfg[0], "ds": cfg[1], "p": p, "overselect": m, "ppl": v,
                       "dppl_pct": 100 * (v / base - 1), "active_frac": act})
            print(f"[g1] PPL pred {cfg} p={p} m={m}: {v:.4f} ({100 * (v / base - 1):+.2f}%) active {act:.3f}",
                  flush=True)
    CFG.mode, CFG.active = "dense", []
    # predictor latency vs dense MLP (batch-1 decode, distinct layers)
    lat = {}
    xs = [mx.random.normal((1, 1, 2048)).astype(mx.bfloat16) for _ in range(nL)]
    lat["dense_mlp_ms"] = time_calls(lambda i: mlps[i].inner(xs[i]), range(nL))
    for cfg in SK_CFGS[1:]:
        sks = [make_sketch(dequant(mm.inner.gate_proj), dequant(mm.inner.up_proj) if cfg[0] == "gateup" else None,
                           cfg[1], cfg[2]) for mm in mlps[:12]]
        ms = time_calls(lambda i: sketch_score(sks[i], xs[i].astype(mx.float32), mlps[i].colnorm) > 0.0, range(12))
        lat[f"{cfg[0]}_ds{cfg[1]}_ms"] = ms
        lat[f"{cfg[0]}_ds{cfg[1]}_pct_of_mlp"] = 100 * ms / lat["dense_mlp_ms"]
        del sks
        free()
    print(f"[g1] latency {lat}", flush=True)
    out = {"n_cal": n_cal, "n_test": n_test, "rows": rows, "dense_ppl": base, "ppl_pred": pp, "latency": lat,
           "mem": mem_report()}
    del model, mlps, X
    free()
    return out


# ============================================================================ timing
def time_calls(fn, idx, reps=30) -> float:
    """ms per call, cycling through distinct layer buffers (idx); one eval per rep batch."""
    idx = list(idx)
    mx.eval([fn(i) for i in idx])
    mx.synchronize()
    best = []
    for _ in range(3):
        t = time.perf_counter()
        outs = [fn(i) for _ in range(reps) for i in idx]
        mx.eval(outs)
        mx.synchronize()
        best.append((time.perf_counter() - t) / (reps * len(idx)) * 1e3)
        del outs
    return float(np.median(best))


# ============================================================================ Metal kernels
_K: dict = {}

_SRC_Q4_GU = """
    uint tid = thread_position_in_grid.x;
    uint row = tid >> 5u;
    uint lane = tid & 31u;
    if (row >= H) return;
    if (!(score[row] > tau[0])) { if (lane == 0u) a[row] = 0.0f; return; }
    constexpr uint W4 = D / 32u;     // uint4 per row (32 elements each)
    constexpr uint G = D / 64u;
    const device uint4* pg = (const device uint4*)wg + row * W4;
    const device uint4* pu = (const device uint4*)wu + row * W4;
    float ag = 0.0f, au = 0.0f;
    for (uint w = lane; w < W4; w += 32u) {
        uint grp = w >> 1u;
        const device float4* xp = (const device float4*)(x) + 8u * w;
        uint4 qg = pg[w], qu = pu[w];
        float dg = 0.0f, du = 0.0f, xs = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            float4 x0 = xp[2u * c], x1 = xp[2u * c + 1u];
            xs += x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            uint vg = qg[c], vu = qu[c];
            dg += dot(float4(vg & 15u, (vg >> 4u) & 15u, (vg >> 8u) & 15u, (vg >> 12u) & 15u), x0)
                + dot(float4((vg >> 16u) & 15u, (vg >> 20u) & 15u, (vg >> 24u) & 15u, vg >> 28u), x1);
            du += dot(float4(vu & 15u, (vu >> 4u) & 15u, (vu >> 8u) & 15u, (vu >> 12u) & 15u), x0)
                + dot(float4((vu >> 16u) & 15u, (vu >> 20u) & 15u, (vu >> 24u) & 15u, vu >> 28u), x1);
        }
        ag += float(sg[row * G + grp]) * dg + float(bg[row * G + grp]) * xs;
        au += float(su[row * G + grp]) * du + float(bu[row * G + grp]) * xs;
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) a[row] = ag / (1.0f + metal::exp(-ag)) * au;
"""

_SRC_Q4_DOWN = """
    uint w = thread_position_in_threadgroup.x;         // one uint32 word (8 outputs) per thread
    uint j0 = threadgroup_position_in_grid.y * CH;
    uint j1 = min(j0 + uint(CH), uint(H));
    constexpr uint W = D / 8u;
    constexpr uint G = D / uint(GS);
    uint grp = (8u * w) / uint(GS);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float t = tau[0];
    for (uint j = j0; j < j1; ++j) {
        if (!(score[j] > t)) continue;                  // uniform across the threadgroup
        float aj = a[j];
        uint q = wd[j * W + w];
        float s = float(sd[j * G + grp]) * aj, b = float(bd[j * G + grp]) * aj;
        for (uint k = 0u; k < 8u; ++k) acc[k] += s * float((q >> (4u * k)) & 15u) + b;
    }
    for (uint k = 0u; k < 8u; ++k) atomic_fetch_add_explicit(&y[8u * w + k], acc[k], memory_order_relaxed);
"""

_SRC_T_GU = """
    uint tid = thread_position_in_grid.x;
    uint row = tid >> 5u;
    uint lane = tid & 31u;
    if (row >= H) return;
    if (!(score[row] > tau[0])) { if (lane == 0u) a[row] = 0.0f; return; }
    constexpr uint NG = D / 128u;
    constexpr uint NW = NG * 26u / 4u;                 // uint32 words per packed row
    const device uint* pg = (const device uint*)wg + row * NW;
    const device uint* pu = (const device uint*)wu + row * NW;
    float ag = 0.0f, au = 0.0f;
    for (uint w = lane; w < NW; w += 32u) {
        uint vg = pg[w], vu = pu[w];
        for (uint i = 0u; i < 4u; ++i) {
            uint b = 4u * w + i;
            uint g = b / 26u, jj = b - 26u * g;
            uint base = g * 128u + jj * 5u;
            uint cg = (vg >> (8u * i)) & 255u, cu = (vu >> (8u * i)) & 255u;
            uint nk = jj == 25u ? 3u : 5u;
            float dg = 0.0f, du = 0.0f;
            for (uint k = 0u; k < nk; ++k) {
                float xv = x[base + k];
                dg += float(int(cg % 3u) - 1) * xv; cg /= 3u;
                du += float(int(cu % 3u) - 1) * xv; cu /= 3u;
            }
            ag += float(sg[row * NG + g]) * dg;
            au += float(su[row * NG + g]) * du;
        }
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) a[row] = ag / (1.0f + metal::exp(-ag)) * au;
"""

_SRC_T_DOWN = """
    uint w = thread_position_in_threadgroup.x;          // one uint32 word = 4 packed bytes = <=20 outputs
    constexpr uint NG = D / 128u;
    constexpr uint NW = NG * 26u / 4u;
    if (w >= NW) return;
    uint j0 = threadgroup_position_in_grid.y * CH;
    uint j1 = min(j0 + uint(CH), uint(H));
    float acc[20];
    for (uint k = 0u; k < 20u; ++k) acc[k] = 0.0f;
    uint gi[4], ji[4];
    for (uint i = 0u; i < 4u; ++i) { uint b = 4u * w + i; gi[i] = b / 26u; ji[i] = b - 26u * gi[i]; }
    float t = tau[0];
    for (uint j = j0; j < j1; ++j) {
        if (!(score[j] > t)) continue;
        float aj = a[j];
        uint v = wd[j * NW + w];
        for (uint i = 0u; i < 4u; ++i) {
            uint c = (v >> (8u * i)) & 255u;
            float s = float(sd[j * NG + gi[i]]) * aj;
            for (uint k = 0u; k < 5u; ++k) { acc[5u * i + k] += s * float(int(c % 3u) - 1); c /= 3u; }
        }
    }
    for (uint i = 0u; i < 4u; ++i) {
        uint nk = ji[i] == 25u ? 3u : 5u;
        uint base = gi[i] * 128u + ji[i] * 5u;
        for (uint k = 0u; k < nk; ++k)
            atomic_fetch_add_explicit(&y[base + k], acc[5u * i + k], memory_order_relaxed);
    }
"""


def _kernel(name):
    if name not in _K:
        gu = name.endswith("gu")
        src = {"q4gu": _SRC_Q4_GU, "q4down": _SRC_Q4_DOWN, "tgu": _SRC_T_GU, "tdown": _SRC_T_DOWN}[name]
        ins = (["x", "score", "tau", "wg", "sg", "bg", "wu", "su", "bu"] if name == "q4gu" else
               ["a", "score", "tau", "wd", "sd", "bd"] if name == "q4down" else
               ["x", "score", "tau", "wg", "sg", "wu", "su"] if name == "tgu" else ["a", "score", "tau", "wd", "sd"])
        _K[name] = mx.fast.metal_kernel(name=f"r5_{name}", input_names=ins, output_names=["a" if gu else "y"],
                                        source=src, atomic_outputs=not gu)
    return _K[name]


DT_GS = 32  # W_down^T requant group: g64 costs +1.64% PPL on Qwen-3B, g32 +0.64% (gate 0)


def q4_sparse_mlp(x, score, tau, P, ch=64, gs=DT_GS):
    """x fp32 [D]; P = dict(g=(w,s,b), u=(w,s,b), dT=(w,s,b)) MLX 4-bit g64; returns (a [H], y [D]) fp32."""
    H, D = int(P["g"][0].shape[0]), int(x.shape[-1])
    a = _kernel("q4gu")(inputs=[x, score, tau, *P["g"], *P["u"]], template=[("D", D), ("H", H)],
                        grid=(32 * H, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(H,)],
                        output_dtypes=[mx.float32])[0]
    y = _kernel("q4down")(inputs=[a, score, tau, *P["dT"]], template=[("D", D), ("H", H), ("CH", ch), ("GS", gs)],
                          grid=(D // 8, -(-H // ch), 1), threadgroup=(D // 8, 1, 1), output_shapes=[(D,)],
                          output_dtypes=[mx.float32], init_value=0)[0]
    return a, y


def t128_rot(v):  # blockwise normalized WHT_128 (== t128_numpy, self-inverse)
    return mx.hadamard_transform(v.reshape(-1, 128), scale=1 / math.sqrt(128)).reshape(v.shape)


def t_sparse_mlp(x, score, tau, P, ch=64):
    """P = dict(g=(u32 words, fp16 scales), u=..., dT=...) from pack_ternary_g128 (rows pre-rotated)."""
    H, D = int(P["g"][1].shape[0]), int(x.shape[-1])
    NW = D // 128 * 26 // 4
    xr = t128_rot(x)
    a = _kernel("tgu")(inputs=[xr, score, tau, *P["g"], *P["u"]], template=[("D", D), ("H", H)],
                       grid=(32 * H, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(H,)],
                       output_dtypes=[mx.float32])[0]
    yr = _kernel("tdown")(inputs=[a, score, tau, *P["dT"]], template=[("D", D), ("H", H), ("CH", ch)],
                          grid=(-(-NW // 32) * 32, -(-H // ch), 1), threadgroup=(-(-NW // 32) * 32, 1, 1),
                          output_shapes=[(D,)], output_dtypes=[mx.float32], init_value=0)[0]
    return a, t128_rot(yr)


def pack_t(w: np.ndarray, chunk=2048):
    """[out, in] -> (uint32 words [out*in/128*26/4], fp16 scales [out, in/128]); row-chunked to bound RAM."""
    ps, ss = zip(*[pack_ternary_g128(w[i: i + chunk]) for i in range(0, w.shape[0], chunk)])
    p, s = np.concatenate(ps), np.concatenate(ss)
    return mx.array(np.ascontiguousarray(p).reshape(-1).view(np.uint32)), mx.array(s)


def unpack_t(P1, out_f, in_f):
    words, sc = P1
    p = np.array(words).view(np.uint8).reshape(out_f, in_f // 128, 26)
    return unpack_ternary_g128(p, np.array(sc))


# ============================================================================ gate 2
G2_PS = (0.10, 0.20, 0.25, 0.50, 1.00)


def mask_for(H, p, seed):
    s = mx.array(np.random.default_rng(seed).random(H).astype(np.float32))
    return s, mx.array([1.0 - p], dtype=mx.float32)


def gate2(n_layers=6, e2e=True, pred_cfg=("gate", 1024, True)) -> dict:
    model, tok = load_model(QWEN)
    layers = model.model.layers
    nL_all = len(layers)
    D, H = 2048, 11008
    res = {"n_layers_timed": n_layers, "D": D, "H": H}
    # ---- weights for n distinct layers
    Q4, F16, T, XS = [], [], [], []
    t0 = time.time()
    for li in range(n_layers):
        m = layers[li * (nL_all // n_layers)].mlp
        wg, wu, wd = dequant(m.gate_proj), dequant(m.up_proj), dequant(m.down_proj)
        Q4.append({"g": (m.gate_proj.weight, m.gate_proj.scales, m.gate_proj.biases),
                   "u": (m.up_proj.weight, m.up_proj.scales, m.up_proj.biases),
                   "dT": tuple(mx.quantize(wd.T, group_size=DT_GS, bits=4)), "mlp": m})
        F16.append(tuple(w.astype(mx.float16) for w in (wg, wu, wd)))
        mx.eval(Q4[-1]["dT"], F16[-1])
        T.append({"g": pack_t(np.array(wg)), "u": pack_t(np.array(wu)), "dT": pack_t(np.array(wd.T))})
        XS.append(mx.random.normal((D,)) * 0.5)
        del wg, wu, wd
        free()
        guard_mem("g2-pack")
    print(f"[g2] packed {n_layers} layers in {time.time() - t0:.0f}s {mem_report()}", flush=True)
    # ---- exactness at p=0.25 on layer 0 (kernel vs dense dequantized reference)
    sc, tau = mask_for(H, 0.25, 1)
    keep = np.array(sc) > float(tau[0])
    x = XS[0]
    for kind in ("q4", "t128"):
        if kind == "q4":
            a, y = q4_sparse_mlp(x, sc, tau, Q4[0])
            f32 = lambda t: (t[0], t[1].astype(mx.float32), t[2].astype(mx.float32))  # noqa: E731 bf16 scales: fp32 ref
            Wg, Wu = (np.array(mx.dequantize(*f32(Q4[0][k]), 64, 4)) for k in ("g", "u"))
            WdT = np.array(mx.dequantize(*f32(Q4[0]["dT"]), DT_GS, 4))
            xr = np.array(x)
        else:
            a, y = t_sparse_mlp(x, sc, tau, T[0])
            Wg, Wu, WdT = (unpack_t(T[0][k], H, D) for k in ("g", "u", "dT"))
            xr = np.array(x)
        gg, uu = Wg @ xr, Wu @ xr
        a_ref = np.where(keep, gg / (1 + np.exp(-gg)) * uu, 0)
        y_ref = a_ref @ WdT
        res[f"exact_{kind}_relL2_a"] = float(np.linalg.norm(np.array(a) - a_ref) / np.linalg.norm(a_ref))
        res[f"exact_{kind}_relL2_y"] = float(np.linalg.norm(np.array(y) - y_ref) / np.linalg.norm(y_ref))
    print(f"[g2] exactness {[(k, v) for k, v in res.items() if k.startswith('exact')]}", flush=True)
    # ---- dense baselines (batch-1 decode MLP)
    idx = range(n_layers)
    xb = [x.astype(mx.bfloat16)[None, None] for x in XS]
    xh = [x.astype(mx.float16)[None] for x in XS]
    tm = {}
    tm["dense_q4_mlx"] = time_calls(lambda i: Q4[i]["mlp"](xb[i]), idx)
    tm["dense_fp16"] = time_calls(lambda i: (nn.silu(xh[i] @ F16[i][0].T) * (xh[i] @ F16[i][1].T)) @ F16[i][2].T, idx)
    # ---- down-kernel split sweep (CH) at p=0.25
    sc, tau = mask_for(H, 0.25, 2)
    sweep = {}
    for ch in (16, 32, 64, 128, 256):
        sweep[f"q4_ch{ch}"] = time_calls(lambda i: q4_sparse_mlp(XS[i], sc, tau, Q4[i], ch)[1], idx)
        sweep[f"t128_ch{ch}"] = time_calls(lambda i: t_sparse_mlp(XS[i], sc, tau, T[i], ch)[1], idx)
    chq = int(min((k for k in sweep if k.startswith("q4")), key=sweep.get)[5:])
    cht = int(min((k for k in sweep if k.startswith("t128")), key=sweep.get)[7:])
    res["ch_sweep_p25_ms"], res["ch_best"] = sweep, {"q4": chq, "t128": cht}
    print(f"[g2] CH sweep {sweep}", flush=True)
    rows = []
    for p in G2_PS:
        sc, tau = mask_for(H, p, 3)
        if p >= 1.0:
            tau = mx.array([-1.0], dtype=mx.float32)
        r = {"p": p}
        r["sparse_q4_ms"] = time_calls(lambda i: q4_sparse_mlp(XS[i], sc, tau, Q4[i], chq)[1], idx)
        r["sparse_t128_ms"] = time_calls(lambda i: t_sparse_mlp(XS[i], sc, tau, T[i], cht)[1], idx)
        for k in ("q4", "t128"):
            r[f"{k}_x_vs_q4mlx"] = tm["dense_q4_mlx"] / r[f"sparse_{k}_ms"]
            r[f"{k}_x_vs_fp16"] = tm["dense_fp16"] / r[f"sparse_{k}_ms"]
        # theoretical bytes: dense MLX 4-bit (4.5 bpw incl. scale+bias) vs sparse (p of rows) 4.5 / 1.75 bpw
        r["theory_q4_x_vs_q4"] = 4.5 / (p * (2 * 4.5 + 5.0) / 3)  # gate/up g64 4.5 bpw, down^T g32 5.0 bpw
        r["theory_t128_x_vs_q4"] = 4.5 / (1.75 * p)
        r["theory_t128_x_vs_fp16"] = 16 / (1.75 * p)
        rows.append(r)
        print(f"[g2] p={p:.2f} sparse q4 {r['sparse_q4_ms']:.3f} ms ({r['q4_x_vs_q4mlx']:.2f}x vs MLX q4, "
              f"{r['q4_x_vs_fp16']:.2f}x vs fp16) | sparse T128 {r['sparse_t128_ms']:.3f} ms "
              f"({r['t128_x_vs_q4mlx']:.2f}x vs q4, {r['t128_x_vs_fp16']:.2f}x vs fp16)", flush=True)
    res["dense_ms"], res["rows"] = tm, rows
    # ---- full pipeline: 2-bit predictor + thresholded kernels (real activations, calibrated tau)
    sks = [make_sketch(F16[i][0].astype(mx.float32), None, pred_cfg[1], pred_cfg[2]) for i in idx]
    res["pred_ms"] = time_calls(lambda i: sketch_score(sks[i], XS[i][None])[0], idx)
    pipe = {}
    for p in (0.10, 0.25, 0.50):
        taus = []
        for i in idx:  # tau from 64 random-but-real-scale inputs: selects ~2p (m=2) here
            cal = np.array(sketch_score(sks[i], mx.random.normal((64, D)) * 0.5))
            taus.append(mx.array([calib_tau(cal, 2 * p)], dtype=mx.float32))
        for k, fn, PP, ch in (("q4", q4_sparse_mlp, Q4, chq), ("t128", t_sparse_mlp, T, cht)):
            ms = time_calls(lambda i: fn(XS[i], sketch_score(sks[i], XS[i][None])[0], taus[i], PP[i], ch)[1], idx)
            pipe[f"{k}_p{p}_m2"] = {"ms": ms, "x_vs_q4mlx": tm["dense_q4_mlx"] / ms, "x_vs_fp16": tm["dense_fp16"] / ms}
    res["pipeline"] = pipe
    print(f"[g2] pred {res['pred_ms']:.3f} ms; pipeline {pipe}", flush=True)
    del F16, T, sks
    free()
    if e2e:
        res["e2e"] = e2e_decode(model, tok, chq)
    res["mem"] = mem_report()
    del model, Q4
    free()
    return res


class DecodeSparseMLP(nn.Module):
    """Batch-1 decode: 2-bit sketch -> tau -> sparse 4-bit kernels. Prefill (L>1) stays dense."""

    def __init__(self, inner, sk, ch):
        super().__init__()
        self.inner, self.sk, self.ch = inner, sk, ch
        self.P = {"g": (inner.gate_proj.weight, inner.gate_proj.scales, inner.gate_proj.biases),
                  "u": (inner.up_proj.weight, inner.up_proj.scales, inner.up_proj.biases),
                  "dT": tuple(mx.quantize(dequant(inner.down_proj).T, group_size=DT_GS, bits=4))}
        self.tau = None
        self.on = True

    def __call__(self, x):
        if not self.on or x.shape[1] != 1:
            return self.inner(x)
        xf = x.reshape(-1).astype(mx.float32)
        _, y = q4_sparse_mlp(xf, sketch_score(self.sk, xf[None])[0], self.tau, self.P, self.ch)
        return y.astype(x.dtype).reshape(x.shape)


def e2e_decode(model, tok, ch, ctx=512, steps=48, cfgs=((0.25, 2.0), (0.50, 2.0), (0.10, 2.0))) -> dict:
    from mlx_lm.models.cache import make_prompt_cache
    ids = docs_ids(tok, QWEN)
    off = 3 * L_EVAL * N_WIN
    mlps = []
    CFG.record = {}
    for i, layer in enumerate(model.model.layers):  # record calibration inputs via a light patch
        pm = PatchedMLP(layer.mlp, i)
        layer.mlp = pm
    model.model(mx.array(ids[off: off + 512])[None])
    mx.eval(list(CFG.record.values()))
    rec, CFG.record = dict(CFG.record), None
    for i, layer in enumerate(model.model.layers):
        inner = layer.mlp.inner
        sk = make_sketch(dequant(inner.gate_proj), None, 1024, True)
        layer.mlp = DecodeSparseMLP(inner, sk, ch)
        layer.mlp.cal = np.array(sketch_score(sk, rec[i].astype(mx.float32)))
        mx.eval(layer.mlp.P["dT"])
        mlps.append(layer.mlp)
        guard_mem("e2e-build")
    del rec
    free()
    prompt = mx.array(ids[:ctx])[None]

    def run(on):
        for mm in mlps:
            mm.on = on
        cache = make_prompt_cache(model)
        lg = model(prompt, cache=cache)
        y = mx.argmax(lg[:, -1], axis=-1)
        mx.eval(y)
        toks, t = [], None
        for s in range(steps + 4):
            if s == 4:
                mx.synchronize()
                t = time.perf_counter()
            y = mx.argmax(model(y[:, None], cache=cache)[:, -1], axis=-1)
            mx.async_eval(y)
            toks.append(y)
        mx.eval(toks)
        mx.synchronize()
        return (time.perf_counter() - t) / steps * 1e3, [int(v.item()) for v in toks]

    out = {"ctx": ctx, "steps": steps}
    out["dense_ms_tok"], dtoks = run(False)
    out["dense_ms_tok"] = min(out["dense_ms_tok"], run(False)[0])
    for p, m in cfgs:
        for mm in mlps:
            mm.tau = mx.array([calib_tau(mm.cal, m * p)], dtype=mx.float32)
        ms, stoks = min(run(True), run(True))
        out[f"sparse_p{p}_m{m}_ms_tok"] = ms
        out[f"sparse_p{p}_m{m}_speedup"] = out["dense_ms_tok"] / ms
        out[f"sparse_p{p}_m{m}_greedy_agree"] = float(np.mean(np.array(stoks[:steps]) == np.array(dtoks[:steps])))
        print(f"[e2e] p={p} m={m}: {ms:.2f} ms/tok vs dense {out['dense_ms_tok']:.2f} "
              f"({out['dense_ms_tok'] / ms:.2f}x), greedy agree {out[f'sparse_p{p}_m{m}_greedy_agree']:.2f}",
              flush=True)
    for mm in mlps:
        mm.on = False
    out["mem"] = mem_report()
    return out


# ============================================================================ self-test
def self_test() -> None:
    rng = np.random.default_rng(0)
    ok = True

    def check(name, cond, val=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {val}")

    print("self-test: kernels")
    D, H = 2048, 1536
    x = mx.array(rng.normal(size=D).astype(np.float32))
    Wg, Wu, Wd = (rng.normal(size=s).astype(np.float32) * 0.03 for s in ((H, D), (H, D), (D, H)))
    for p in (0.3, 1.0):
        sc = mx.array(rng.random(H).astype(np.float32))
        tau = mx.array([1 - p if p < 1 else -1.0], dtype=mx.float32)
        keep = np.array(sc) > float(tau[0])
        P = {"g": tuple(mx.quantize(mx.array(Wg), 64, 4)), "u": tuple(mx.quantize(mx.array(Wu), 64, 4)),
             "dT": tuple(mx.quantize(mx.array(Wd.T.copy()), DT_GS, 4))}
        a, y = q4_sparse_mlp(x, sc, tau, P, ch=32)
        g_, u_ = (np.array(mx.dequantize(*P[k], 64, 4)) @ np.array(x) for k in ("g", "u"))
        a_ref = np.where(keep, g_ / (1 + np.exp(-g_)) * u_, 0)
        y_ref = a_ref @ np.array(mx.dequantize(*P["dT"], DT_GS, 4))
        ea = np.linalg.norm(np.array(a) - a_ref) / np.linalg.norm(a_ref)
        ey = np.linalg.norm(np.array(y) - y_ref) / np.linalg.norm(y_ref)
        check(f"sparse 4-bit MLP p={p} (rel L2 a/y < 1e-4)", ea < 1e-4 and ey < 1e-4, f"{ea:.1e}/{ey:.1e}")
        check(f"sparse 4-bit inactive rows exactly 0 (p={p})", np.all(np.array(a)[~keep] == 0))
        T = {"g": pack_t(Wg), "u": pack_t(Wu), "dT": pack_t(Wd.T.copy())}
        a, y = t_sparse_mlp(x, sc, tau, T, ch=32)
        g_, u_ = (unpack_t(T[k], H, D) @ np.array(x) for k in ("g", "u"))
        a_ref = np.where(keep, g_ / (1 + np.exp(-g_)) * u_, 0)
        y_ref = a_ref @ unpack_t(T["dT"], H, D)
        ea = np.linalg.norm(np.array(a) - a_ref) / np.linalg.norm(a_ref)
        ey = np.linalg.norm(np.array(y) - y_ref) / np.linalg.norm(y_ref)
        check(f"sparse T128 MLP p={p} (rel L2 a/y < 1e-4)", ea < 1e-4 and ey < 1e-4, f"{ea:.1e}/{ey:.1e}")
    v = rng.normal(size=(3, 256)).astype(np.float32)
    check("mx.hadamard_transform blocks == t128_numpy", np.allclose(np.array(t128_rot(mx.array(v))), t128_numpy(v),
                                                                     atol=1e-5))

    print("self-test: 2-bit WHT sketch + scalar threshold predictor")
    w = mx.array(rng.normal(size=(512, 1024)).astype(np.float32))
    xx = mx.array(rng.normal(size=(64, 1024)).astype(np.float32))
    sk8 = make_sketch(w, None, 1024, True, bits=8)
    exact = np.array(xx @ w.T)
    e8 = np.linalg.norm(np.array(sketch_score(sk8, xx)) - exact) / np.linalg.norm(exact)
    check("WHT identity: 8-bit full-dim sketch == x.W^T (rel < 1e-2)", e8 < 1e-2, f"{e8:.1e}")
    sk2 = make_sketch(w, None, 512, True)
    s2 = np.array(sketch_score(sk2, xx))
    corr = np.corrcoef(s2.reshape(-1), exact.reshape(-1))[0, 1]
    check("2-bit ds=D/2 sketch correlates with exact gate (r > 0.6)", corr > 0.6, f"r={corr:.3f}")
    tau = calib_tau(s2, 0.2)
    check("scalar tau hits target fraction on calibration", abs((s2 > tau).mean() - 0.2) < 0.01,
          f"{(s2 > tau).mean():.3f}")
    st = np.array([[4.0, 3.0, 2.0, 1.0]])
    top = st >= 3.0
    r = recall_stats(st, top, np.array([[True, False, True, False]]))
    check("mass recall bookkeeping (4/(4+3))", abs(r["mass_recall"] - 4 / 7) < 1e-9 and r["sel_frac"] == 0.5)

    print("self-test: oracle pruning identity (SmolLM2-135M)")
    model, tok = load_model(SMOL)
    ids = docs_ids(tok, SMOL)[:256]
    base = ppl(model, [ids])
    mlps = patch(model)
    CFG.mode, CFG.p = "dense", 1.0
    pd = ppl(model, [ids])
    CFG.mode = "oracle"
    CFG.p = 1.0
    p1 = ppl(model, [ids])
    check("patched dense == unpatched PPL", abs(pd - base) < 1e-6, f"{pd:.5f} vs {base:.5f}")
    check("oracle p=100% == dense PPL", abs(p1 - base) < 1e-6)
    CFG.p, CFG.metric = 0.25, "full"
    xx = mx.random.normal((1, 7, 576)).astype(mx.bfloat16)
    CFG.record = {}
    mlps[0](xx)
    CFG.record = None
    mm = mlps[0]
    g = mm.inner.gate_proj(xx)
    a = nn.silu(g) * mm.inner.up_proj(xx)
    s = mx.abs(a) * mm.colnorm
    k = int(round(0.25 * 1536))
    thr = mx.min(mx.topk(s.astype(mx.float32), k, axis=-1), axis=-1, keepdims=True)
    nkeep = np.array(mx.sum(s >= thr, axis=-1))
    check("oracle keeps exactly k=round(p*H) neurons per token", np.all(nkeep == k), f"{nkeep.ravel()[:3]} k={k}")
    p25 = ppl(model, [ids])
    check("oracle p=25% changes PPL (mask active)", p25 > base, f"{p25:.4f} > {base:.4f}")
    wq = mx.quantize(dequant(mm.inner.down_proj).T, group_size=64, bits=4)
    av = mx.random.normal((5, 1536))
    ref = av @ mx.dequantize(*wq, 64, 4)
    got = mx.quantized_matmul(av, *wq, transpose=False, group_size=64, bits=4)
    e = float(mx.linalg.norm(got - ref) / mx.linalg.norm(ref))
    check("requantized W_down^T quantized_matmul(transpose=False) == a @ deq(W_down^T)", e < 1e-4, f"{e:.1e}")
    CFG.mode = "dense"
    print(f"self-test {'ALL GREEN' if ok else 'FAILED'} {mem_report()}")
    if not ok:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    for f in ("self-test", "gate0", "gate0b", "gate1", "gate2"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--g1-recall-only", action="store_true", help="recall table only (incl. exact ceilings)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--out", default="/tmp/r5_betA.json")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}

    def save(k, v):
        res[k] = v
        json.dump(res, open(a.out, "w"), indent=1, default=str)

    if a.gate0:
        g0 = res.get("gate0", {})
        for name in (SMOL, QWEN):
            if name not in g0:
                g0.update(gate0((name,)))
                save("gate0", g0)
                mx.reset_peak_memory()
    if a.gate0b:
        save("gate0b", gate0b(steps=a.steps))
    if a.gate1:
        if a.g1_recall_only:
            save("gate1_recall", gate1(recall_only=True))
        else:
            save("gate1", gate1())
    if a.gate2:
        save("gate2", gate2(e2e=not a.no_e2e))


if __name__ == "__main__":
    main()
