#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 5 Bet B2 — distil SmolLM2-135M attention into O(1)-state MLGRU mixers (m1 / m3) vs from-scratch.

  --self-test  chunked linear scan == sequential recurrence, recurrent step-decode == parallel forward
               (fixed-size state), frozen-MLP/embedding gradient isolation, O(1) state-byte accounting
  --run        teacher eval; S1 (m1-distill), S2 (m3-distill): Stage 1 per-layer MSE transfer +
               Stage 2 end-to-end logit KD; S-scratch (same m1 net, random init, CE, same tokens, + extension)

Student mixer (per layer, d=576, replaces GQA attention; embeddings, norms, MLPs, LM head copied + frozen):
  f, c, g = W_f x + b_f, W_c x, W_g x       (ternary {-1,0,+1} * absmean scale, STE)
  m1: a = sigmoid(f)                         m3: a = 1 - 2^-k, k = clip(round(softplus(f)/ln2), 1, 8) (STE)
  h_t = a_t h_{t-1} + (1 - a_t) c_t          (m3 == h <- h + ((c - h) >> k): shift-leak, no multiply)
  y = W_o (sigmoid(g) * h)
Init (RADLADS-style transfer): W_c <- GQA-expanded teacher v_proj, W_o <- teacher o_proj, b_f spreads
k = 1..8 time scales over channels. Only small cached SmolLM2-135M is loaded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_r5_mlp_sparsity import SMOL, TEXT8, docs_ids, free, grad_checkpoint, guard_mem, mem_report, ppl  # noqa: E402

LN2 = math.log(2.0)
CH = 32  # scan chunk: mid-referenced |cumsum log a| <= 16*ln(2^7) = 78 < 88 -> exp() stays finite in fp32
A_MIN = 2.0 ** -7
sg = mx.stop_gradient
D, NL, KV_HEADS, HD = 576, 30, 3, 64
EVAL_HOLDOUT = 100_000  # last text8 tokens never trained on


# ============================================================================ mixer
def ternary(w):
    g = mx.mean(mx.abs(w)) + 1e-8
    return w + sg(mx.clip(mx.round(w / g), -1, 1) * g - w)


class TLin(nn.Module):
    def __init__(self, w, b=None):
        super().__init__()
        self.weight = w
        if b is not None:
            self.bias = b

    def __call__(self, x):
        y = x @ ternary(self.weight).T
        return y + self.bias if "bias" in self else y


def scan(a, b, h0=None):
    """h_t = a_t*h_{t-1} + b_t along axis 1; chunked closed form (cumsum within CH steps)."""
    B, T, Dd = a.shape
    la = mx.log(mx.maximum(a, A_MIN))
    h = mx.zeros((B, Dd)) if h0 is None else h0
    out = []
    for s in range(0, T, CH):
        cl = mx.cumsum(la[:, s:s + CH], axis=1)
        c = cl - sg(cl[:, (cl.shape[1] - 1) // 2: (cl.shape[1] + 1) // 2])
        hs = mx.exp(c) * mx.cumsum(b[:, s:s + CH] * mx.exp(-c), axis=1) + mx.exp(cl) * h[:, None]
        h = hs[:, -1]
        out.append(hs)
    return mx.concatenate(out, axis=1)


class Mixer(nn.Module):
    def __init__(self, arm: str, attn=None, d: int = D):
        super().__init__()
        assert arm in ("m1", "m3")
        self.arm = arm
        rnd = lambda s=1.0: mx.random.normal((d, d)) * (s * d ** -0.5)  # noqa: E731
        bias = mx.log(mx.power(2.0, mx.linspace(1.0, 8.0, d)) - 1.0)  # sigmoid(b)=1-2^-k, softplus(b)/ln2=k
        if attn is not None:
            wv = attn.v_proj.weight.astype(mx.float32).reshape(KV_HEADS, 1, HD, d)
            wc = mx.broadcast_to(wv, (KV_HEADS, d // HD // KV_HEADS, HD, d)).reshape(d, d)  # q-head h -> kv h//3
            wo = attn.o_proj.weight.astype(mx.float32)
        else:
            wc, wo = rnd(), rnd()
        self.wf, self.wc, self.wg, self.wo = TLin(rnd(0.1), bias), TLin(wc), TLin(rnd()), TLin(wo)

    def coeffs(self, x):
        f, c, g = self.wf(x), self.wc(x), mx.sigmoid(self.wg(x))
        ac = mx.maximum(mx.sigmoid(f), A_MIN)
        if self.arm == "m1":
            a = ac
        else:
            k = mx.clip(mx.round(nn.softplus(f) / LN2), 1, 8)
            a = ac + sg(1 - mx.power(2.0, -k) - ac)
        return a, (1 - a) * c, g

    def forward32(self, x):
        a, b, g = self.coeffs(x.astype(mx.float32))
        return self.wo(g * scan(a, b))

    def __call__(self, x, mask=None, cache=None):
        return self.forward32(x).astype(x.dtype)

    def step(self, x_t, h):
        """Recurrent decode: x_t [B, d], fixed-size state h [B, d] -> (y_t, h')."""
        a, b, g = self.coeffs(x_t.astype(mx.float32))
        h = a * h + b
        return self.wo(g * h), h


def state_bytes(L: int, dtype_bytes: int = 2) -> dict:
    return {"L": L, "teacher_kv_bytes": NL * 2 * KV_HEADS * HD * L * dtype_bytes,
            "student_state_bytes": NL * D * dtype_bytes}


# ============================================================================ models / data
class Rec(nn.Module):
    store: list = []

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def __call__(self, x, mask=None, cache=None):
        y = self.inner(x, mask, cache)
        Rec.store.append((x, y))
        return y


class Norm(nn.Module):
    """RMSNorm with an fp32 master weight that computes in the input dtype (bf16 frozen-MLP matmuls stay bf16)."""

    def __init__(self, w, eps):
        super().__init__()
        self.weight, self.eps = w.astype(mx.float32), eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


def load_smol():
    from mlx_lm import load
    return load(SMOL)


def make_student(arm: str, distill: bool):
    model, tok = load_smol()
    if not distill:  # from-scratch control: same architecture, every weight re-initialized
        def reinit(m):
            if isinstance(m, nn.Linear):
                i = m.weight.shape[1]
                m.weight = mx.random.uniform(-i ** -0.5, i ** -0.5, m.weight.shape)
            elif isinstance(m, nn.Embedding):
                m.weight = mx.random.normal(m.weight.shape) * 0.02
            elif isinstance(m, nn.RMSNorm):
                m.weight = mx.ones(m.weight.shape)
        for _, m in model.named_modules():
            reinit(m)
    for layer in model.model.layers:
        layer.self_attn = Mixer(arm, layer.self_attn if distill else None)
        for n in ("input_layernorm", "post_attention_layernorm"):
            setattr(layer, n, Norm(getattr(layer, n).weight, getattr(layer, n).eps))
    model.model.norm = Norm(model.model.norm.weight, model.model.norm.eps)
    if not distill:
        model.update(tree_map(lambda v: v.astype(mx.float32), model.parameters()))
    mx.eval(model.parameters())
    model.freeze()
    return model, tok


def set_trainable(model, what: str):
    model.freeze()
    for layer in model.model.layers:
        layer.self_attn.unfreeze()
        if what in ("mixers+norms", "all"):
            layer.input_layernorm.unfreeze()
            layer.post_attention_layernorm.unfreeze()
    if what == "mixers+norms":
        model.model.norm.unfreeze()
    if what == "all":
        model.unfreeze()


def text8_tokens(tok) -> np.ndarray:
    """All of text8 (100M chars) tokenized once with the SmolLM2 tokenizer, cached."""
    path = "/tmp/r5_text8_smol_all.npy"
    if os.path.exists(path):
        return np.load(path)
    raw = open(TEXT8, "rb").read().decode("ascii")
    ids, step, s = [], 1_000_000, 0
    while s < len(raw):
        e = min(len(raw), s + step)
        e = raw.rfind(" ", s, e) if e < len(raw) else e
        ids.extend(tok.encode(raw[s:e], add_special_tokens=False))
        s = e
    arr = np.array(ids, dtype=np.int32)
    np.save(path, arr)
    return arr


class Stream:
    """Fixed-seed permutation of non-overlapping (T+1)-token windows; identical stream for every arm."""

    def __init__(self, toks, T, seed=0):
        self.toks, self.T = toks, T
        self.order = np.random.default_rng(seed).permutation(len(toks) // (T + 1))
        self.pos, self.seen = 0, 0

    def next(self, B):
        if self.pos + B > len(self.order):
            raise SystemExit("token stream exhausted")
        w = self.order[self.pos: self.pos + B]
        self.pos += B
        self.seen += B * self.T
        return np.stack([self.toks[i * (self.T + 1): (i + 1) * (self.T + 1)] for i in w])


def eval_sets(tok):
    t8 = text8_tokens(tok)[-8192:].tolist()  # held out: training uses tokens[:-EVAL_HOLDOUT]
    dd = docs_ids(tok, SMOL)[:8192]
    return {"text8": t8, "docs": dd}


def eval_model(model, ev, Ls=(512, 2048), quick=False) -> dict:
    out = {}
    for name, ids in ev.items():
        for L in Ls:
            if quick and (name != "text8" or L != 512):
                continue
            n = (len(ids) // L) if not quick else 4096 // L
            out[f"{name}_L{L}"] = ppl(model, [ids[i * L:(i + 1) * L] for i in range(n)])
    return out


def lr_sched(lr, steps, warm):
    warm = max(1, min(warm, steps // 10))
    return optim.join_schedules([optim.linear_schedule(lr * 0.01, lr, warm),
                                 optim.cosine_decay(lr, max(1, steps - warm), lr * 0.1)], [warm])


# ============================================================================ stages
def stage1(teacher, student, stream, tokens, B=8, lr=1e-3, log=None):
    """Per-layer attention->recurrence transfer: teacher-forced inputs, normalized MSE on block outputs."""
    for layer in teacher.model.layers:
        if not isinstance(layer.self_attn, Rec):
            layer.self_attn = Rec(layer.self_attn)
    mixers = [layer.self_attn for layer in student.model.layers]
    holder = nn.Module()
    holder.layers = mixers
    for mz in mixers:
        mz.unfreeze()
    steps = max(1, tokens // (B * stream.T))
    opt = optim.Adam(learning_rate=lr_sched(lr, steps, 20))

    def loss_fn(mz, xi, yo):  # layers are independent (teacher-forced): grads one layer at a time bound memory
        yo = yo.astype(mx.float32)
        return mx.mean((mz.forward32(xi) - yo) ** 2) / (mx.mean(yo ** 2) + 1e-6)

    def vg(h, ins, outs):
        tot, gs = 0.0, []
        for mz, xi, yo in zip(h.layers, ins, outs):
            l_, g_ = nn.value_and_grad(mz, loss_fn)(mz, xi, yo)
            mx.eval(l_, g_)
            tot, gs = tot + float(l_), gs + [g_]
        n = len(gs)
        return tot / n, {"layers": [tree_map(lambda v: v / n, g_) for g_ in gs]}

    t0, hist = time.time(), []
    for it in range(steps):
        xb = mx.array(stream.next(B)[:, :-1])
        Rec.store = []
        teacher.model(xb)
        ins, outs = [sg(x) for x, _ in Rec.store], [sg(y) for _, y in Rec.store]
        mx.eval(ins, outs)
        loss, g = vg(holder, ins, outs)
        opt.update(holder, g)
        mx.eval(holder.parameters(), opt.state)
        hist.append(loss)
        if it % 50 == 0 or it == steps - 1:
            print(f"  [s1] step {it}/{steps} nmse {np.mean(hist[-20:]):.4f} tok {stream.seen} "
                  f"{time.time() - t0:.0f}s {mem_report()}", flush=True)
            guard_mem("s1")
    Rec.store = []
    for layer in teacher.model.layers:
        layer.self_attn = layer.self_attn.inner
    return {"steps": steps, "tokens": steps * B * stream.T, "final_nmse": float(np.mean(hist[-20:])),
            "s": round(time.time() - t0, 1)}


def train_e2e(model, stream, tokens, loss_kind, teacher=None, B=2, lr=1e-4, ev=None, n_evals=4, tag=""):
    """Stage 2 (logit KD, KL(teacher||student)) or from-scratch CE; trajectory evals on text8 L=512."""
    for layer in model.model.layers:
        grad_checkpoint(layer)
    steps = max(1, tokens // (B * stream.T))
    opt = optim.Adam(learning_rate=lr_sched(lr, steps, 100))

    def loss_fn(m, x, y, tl):
        lg = m(x).astype(mx.float32)
        if loss_kind == "ce":
            return nn.losses.cross_entropy(lg, y, reduction="mean")
        lt, ls = tl - mx.logsumexp(tl, -1, keepdims=True), lg - mx.logsumexp(lg, -1, keepdims=True)
        return mx.mean(mx.sum(mx.exp(lt) * (lt - ls), -1))

    vg = nn.value_and_grad(model, loss_fn)
    traj, hist, t0 = [], [], time.time()
    marks = {int(round(steps * (i + 1) / n_evals)) - 1 for i in range(n_evals)}
    tok0 = stream.seen
    for it in range(steps):
        xb = stream.next(B)
        x, y = mx.array(xb[:, :-1]), mx.array(xb[:, 1:])
        tl = sg(teacher(x).astype(mx.float32)) if teacher is not None else None
        loss, g = vg(model, x, y, tl)
        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        hist.append(float(loss))
        if it % 200 == 0 or it in marks:
            print(f"  [{tag}] step {it}/{steps} loss {np.mean(hist[-50:]):.4f} tok {stream.seen} "
                  f"{time.time() - t0:.0f}s {mem_report()}", flush=True)
            guard_mem(tag)
        if it in marks and ev is not None:
            q = eval_model(model, ev, quick=True)
            traj.append({"stage_tokens": stream.seen - tok0, "stream_tokens": stream.seen, **q})
            print(f"  [{tag}] eval {traj[-1]}", flush=True)
    return {"steps": steps, "tokens": steps * B * stream.T, "final_loss": float(np.mean(hist[-50:])),
            "s": round(time.time() - t0, 1), "traj": traj}


def run(s1_tokens, s2_tokens, scratch_mult, arms=("m1", "m3"), out_path=None) -> dict:
    res = json.load(open(out_path)) if out_path and os.path.exists(out_path) else {}

    def save():
        if out_path:
            json.dump(res, open(out_path, "w"), indent=1, default=str)

    T = 512
    teacher, tok = load_smol()
    teacher.freeze()
    ev = eval_sets(tok)
    toks = text8_tokens(tok)[:-EVAL_HOLDOUT]
    budget = s1_tokens + s2_tokens
    res["config"] = {"T": T, "s1_tokens": s1_tokens, "s2_tokens": s2_tokens, "T_distill": budget,
                     "train_corpus_tokens": int(len(toks)),
                     "eval_tokens_per_set": 8192, "scratch_mult": scratch_mult}
    res["state"] = [state_bytes(L) for L in (2048, 8192, 32768)]
    if "teacher" not in res:
        res["teacher"] = eval_model(teacher, ev)
        print(f"[teacher] {res['teacher']}", flush=True)
        save()
    for arm in arms:
        key = f"S_{arm}_distill"
        if key in res:
            continue
        stream = Stream(toks, T)
        student, _ = make_student(arm, distill=True)
        r = {"init": eval_model(student, ev, quick=True)}
        print(f"[{key}] init {r['init']}", flush=True)
        r["stage1"] = stage1(teacher, student, stream, s1_tokens)
        r["after_stage1"] = eval_model(student, ev)
        print(f"[{key}] after stage1 {r['after_stage1']}", flush=True)
        set_trainable(student, "mixers+norms")
        r["stage2"] = train_e2e(student, stream, s2_tokens, "kd", teacher=teacher, ev=ev, tag=f"{arm}-s2")
        r["final"] = eval_model(student, ev)
        r["tokens_seen"] = stream.seen
        r["trainable_params"] = sum(v.size for _, v in tree_flatten(student.trainable_parameters()))
        r["mem"] = mem_report()
        print(f"[{key}] final {r['final']} tokens {stream.seen}", flush=True)
        res[key] = r
        save()
        del student
        free()
    if "S_scratch" not in res:
        stream = Stream(toks, T)
        model, _ = make_student("m1", distill=False)
        set_trainable(model, "all")
        r = {"trainable_params": sum(v.size for _, v in tree_flatten(model.trainable_parameters()))}
        r["train"] = train_e2e(model, stream, int(budget * scratch_mult), "ce", lr=1e-3, ev=ev,
                               n_evals=4 * scratch_mult, tag="scratch")
        r["final"] = eval_model(model, ev)
        r["tokens_seen"] = stream.seen
        r["mem"] = mem_report()
        print(f"[scratch] final {r['final']} tokens {stream.seen}", flush=True)
        res["S_scratch"] = r
        save()
        del model
        free()
    return res


# ============================================================================ self-test
def self_test() -> None:
    ok = True

    def check(name, cond, val=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {val}")

    mx.random.seed(0)
    print("self-test: MLGRU linear scan")
    a = mx.random.uniform(0.3, 0.999, (2, 77, 8))
    b = mx.random.normal((2, 77, 8))
    h, seq = mx.zeros((2, 8)), []
    for t in range(77):
        h = a[:, t] * h + b[:, t]
        seq.append(h)
    e = float(mx.max(mx.abs(scan(a, b) - mx.stack(seq, 1))))
    check("chunked scan == sequential recurrence (max |err| < 1e-4)", e < 1e-4, f"{e:.1e}")
    for arm in ("m1", "m3"):
        mz = Mixer(arm, d=64)
        x = mx.random.normal((2, 40, 64))
        par = mz(x)
        h, ys = mx.zeros((2, 64)), []
        for t in range(40):
            y, h = mz.step(x[:, t], h)
            ys.append(y)
        e = float(mx.max(mx.abs(par - mx.stack(ys, 1))))
        check(f"{arm}: recurrent step-decode == parallel scan (fixed [B,d] state)", e < 1e-4 and h.shape == (2, 64),
              f"{e:.1e}")
    mz = Mixer("m3", d=64)
    a, _, _ = mz.coeffs(mx.random.normal((1, 5, 64)))
    k = -mx.log2(1 - a)
    check("m3 decay is exactly 1 - 2^-k, k integer in [1, 8]",
          bool(mx.all(mx.abs(k - mx.round(k)) < 1e-4)) and float(k.min()) >= 1 and float(k.max()) <= 8)

    print("self-test: frozen-MLP gradient isolation (SmolLM2-135M student)")
    model, tok = make_student("m1", distill=True)
    set_trainable(model, "mixers+norms")
    names = [n for n, _ in tree_flatten(model.trainable_parameters())]
    check("trainable = mixers + norms only (no mlp/embed)",
          all(("self_attn" in n) or ("norm" in n) for n in names) and not any("mlp" in n or "embed" in n
                                                                               for n in names), f"{len(names)} tensors")
    x = mx.array(docs_ids(tok, SMOL)[:65])[None]
    before = {n: mx.array(v) for n, v in tree_flatten(model.parameters()) if "mlp" in n or "embed" in n}
    mix0 = mx.array(model.model.layers[3].self_attn.wc.weight)
    grad_checkpoint(model.model.layers[0])

    def lf(m, x):
        return nn.losses.cross_entropy(m(x[:, :-1]).astype(mx.float32), x[:, 1:], reduction="mean")

    loss, g = nn.value_and_grad(model, lf)(model, x)
    gnames = [n for n, _ in tree_flatten(g)]
    check("gradient tree has no MLP / embedding entries", not any("mlp" in n or "embed" in n for n in gnames))
    opt = optim.Adam(learning_rate=1e-3)
    opt.update(model, g)
    mx.eval(model.parameters())
    after = dict(tree_flatten(model.parameters()))
    check("MLP + embedding weights bit-identical after an optimizer step",
          all(bool(mx.array_equal(before[n], after[n])) for n in before), f"{len(before)} tensors")
    check("mixer weights moved", not bool(mx.array_equal(mix0, model.model.layers[3].self_attn.wc.weight)))
    teacher, _ = load_smol()
    yt = teacher.model.layers[0].self_attn.v_proj(mx.ones((1, D)).astype(mx.bfloat16))
    st = make_student("m1", distill=True)[0].model.layers[0].self_attn.wc.weight
    check("W_c init == GQA-expanded teacher v_proj (head 4 <- kv 1)",
          bool(mx.allclose(st[4 * HD:5 * HD], teacher.model.layers[0].self_attn.v_proj.weight[HD:2 * HD]
                           .astype(mx.float32))) and yt.shape == (1, KV_HEADS * HD))

    print("self-test: O(1) state accounting")
    sb = [state_bytes(L) for L in (2048, 8192, 32768)]
    check("student state constant in L (30*576*2 B = 34,560 B)",
          len({s["student_state_bytes"] for s in sb}) == 1 and sb[0]["student_state_bytes"] == 34560)
    check("teacher KV = 23,040 B/token (matches R4)", sb[0]["teacher_kv_bytes"] == 23040 * 2048)
    print(f"self-test {'ALL GREEN' if ok else 'FAILED'} {mem_report()}")
    if not ok:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--s1-tokens", type=int, default=1_000_000)
    ap.add_argument("--s2-tokens", type=int, default=1_500_000)
    ap.add_argument("--scratch-mult", type=int, default=3)
    ap.add_argument("--arms", default="m1,m3")
    ap.add_argument("--out", default="/tmp/r5_betB2.json")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.run:
        run(a.s1_tokens, a.s2_tokens, a.scratch_mult, tuple(a.arms.split(",")), a.out)


if __name__ == "__main__":
    main()
