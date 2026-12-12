#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M5B Experiment 5B-3: matched-budget text8 byte-level BPE-4096 LM, d=384, 4 layers, ~7.9M params per arm.

Arms (all untied embedding + head, V=4096, T_train=256, same token stream per seed, AdamW wd=0, clip 1.0,
linear warmup min(100, steps/4) then cosine to 1e-5 -- the M4 schedule):
  FP     float Transformer: pre-RMSNorm, RoPE, H=6 (d_h=64), SwiGLU FFN hid=512, float head
  BITNET BitNet b1.58 recipe at matched scale: every q/k/v/o/gate/up/down linear is ternary absmean {-1,0,+1}
         with per-token absmax int8 input activations (STE); SubLN RMSNorm before o_proj and down_proj;
         ReLU^2-GLU FFN hid=512; float RMSNorm / RoPE / softmax attention; float embedding + head
  XRAC   M4 XRAC-I8R2: 4x XBlock (fixR scalar recurrence + fixA shift-norm + fixC CSD scales), int8 pow2 inputs to
         every ternary projection incl. head, ReLU^2 via 128-entry SQ_LUT, hid=768. 0 mul / 0 float at inference.
  DN4    M4 DN4-I8R2: 4x DNBlock (Shift-DeltaNet, H=6, d_k=64, top-8 trits, 1-token half-channel shift) + the same
         I8R2 MLP with hid=576 (param match). 0 mul / 0 float at inference.

  --prep DATA                       train BPE-4096 on text8, encode train [0,80M) / val [90M,90.2M) / test [95M,95.2M)
  --self-test DATA                  tokenizer round trip, param match, causality, quantizer codes, int parity (random init)
  --pilot --arm A --B 16            s/step (5 timed steps after 1 warm-up)
  --sweep --arm A --lrs a,b,c --steps 300   short LR sweep, picks min val BPB -> OUT/sweep_A.json
  --run --arm A --lr X|auto --steps N --seed S   train + full eval -> OUT/lm_A_sS.json
  --report OUT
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
import bench_m4_int8_shift_deltanet as m4  # noqa: E402  (read-only import; brings r5)

r5, sg, LN2, FRAC = m4.r5, m4.sg, m4.LN2, m4.FRAC
TEXT8 = r5.TEXT8
V, D, L, H, T_TRAIN = 4096, 384, 4, 6, 256
SPANS = {"train": (0, 80_000_000), "val": (90_000_000, 90_200_000), "test": (95_000_000, 95_200_000)}
LONG_T, BUCKETS = 2048, ((0, 256), (256, 512), (512, 1024), (1024, 2048))
PROMPTS = ["the history of the", "in one nine eight four the", "the theory of relativity", "he was born in"]


# ============================================================================ data
def cmd_prep(data):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    os.makedirs(data, exist_ok=True)
    raw = open(TEXT8, "rb").read().decode("ascii")

    def chunks(lo, hi, n=1_000_000):  # cut only before a space so ByteLevel pre-tokens == whole-string pre-tokens
        out, a = [], lo
        while a < hi:
            b = min(hi, a + n)
            while b < hi and raw[b] != " ":
                b += 1
            out.append(raw[a:b])
            a = b
        return out

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    t0 = time.time()
    tok.train_from_iterator(chunks(0, 20_000_000), trainers.BpeTrainer(
        vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    assert tok.get_vocab_size() == V, tok.get_vocab_size()
    tok.save(f"{data}/bpe4096.json")
    info = {"tok_train_chars": 20_000_000, "tok_train_s": round(time.time() - t0, 1)}
    for name, (lo, hi) in SPANS.items():
        ids = np.concatenate([np.array(e.ids, np.uint16) for e in tok.encode_batch(chunks(lo, hi))])
        np.save(f"{data}/{name}.npy", ids)
        info[name] = {"chars": hi - lo, "tokens": int(ids.size), "chars_per_token": round((hi - lo) / ids.size, 4)}
        if name != "train":
            assert tok.decode(ids.tolist()) == raw[lo:hi], f"{name} round trip"
    tl = np.array([len(tok.decode([i])) for i in range(V)], np.int64)
    np.save(f"{data}/toklen.npy", tl)
    for name in ("val", "test"):  # BPB denominator == chars of the span exactly
        assert int(tl[np.load(f"{data}/{name}.npy")].sum()) == SPANS[name][1] - SPANS[name][0], name
    info["prep_s"] = round(time.time() - t0, 1)
    json.dump(info, open(f"{data}/prep.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def load(data):
    return {k: np.load(f"{data}/{k}.npy").astype(np.int64) for k in ("train", "val", "test", "toklen")}


# ============================================================================ transformer arms
def wq_tern(w):  # BitNet b1.58 absmean ternary weights, STE
    g = w.abs().mean().clamp_min(1e-5)
    return w + sg((w / g).round().clamp(-1, 1) * g - w)


def aq8(x):  # BitNet per-token absmax int8 activations, STE
    s = 127.0 / x.abs().amax(-1, keepdim=True).clamp_min(1e-5)
    return x + sg((x * s).round().clamp(-128, 127) / s - x)


class QLinear(nn.Linear):
    def __init__(self, i, o, bit):
        super().__init__(i, o, bias=False)
        self.bit = bit

    def forward(self, x):
        return F.linear(aq8(x), wq_tern(self.weight)) if self.bit else F.linear(x, self.weight)


class TBlock(nn.Module):
    def __init__(self, d, hid, bit):
        super().__init__()
        self.bit = bit
        self.n1, self.n2 = m4.RMS(d), m4.RMS(d)
        self.qkv, self.o = QLinear(d, 3 * d, bit), QLinear(d, d, bit)
        self.gu, self.dn = QLinear(d, 2 * hid, bit), QLinear(hid, d, bit)
        self.sa, self.sf = (m4.RMS(d), m4.RMS(hid)) if bit else (nn.Identity(), nn.Identity())  # SubLN (BitNet)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(m4.rope(q), m4.rope(k), v, is_causal=True)
        x = x + self.o(self.sa(y.transpose(1, 2).reshape(B, T, d)))
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        a = F.relu(g).square() * u if self.bit else F.silu(g) * u
        return x + self.dn(self.sf(a))


class TLM(nn.Module):
    def __init__(self, bit, d=D, layers=L, hid=512, vocab=V):
        super().__init__()
        self.pattern = ("BITNET" if bit else "FP") + f"x{layers}"
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.blocks = nn.ModuleList([TBlock(d, hid, bit) for _ in range(layers)])
        self.nf, self.head = m4.RMS(d), nn.Linear(d, vocab, bias=False)  # BitNet keeps emb/head full precision

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.nf(h))


ARMS = {"FP": lambda: TLM(False), "BITNET": lambda: TLM(True),
        "XRAC": lambda: m4.LMv2("XXXX", d=D, hid=2 * D, vocab=V, q8on=True, relu2=True),
        "DN4": lambda: m4.LMv2("DDDD", d=D, hid=3 * D // 2, vocab=V, q8on=True, relu2=True, H=H, K=8)}
ZERO_MUL = ("XRAC", "DN4")


def build(arm, seed):
    torch.manual_seed(seed)
    return ARMS[arm]()


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================ train / eval
def train(m, tr, steps, lr, seed, B, T=T_TRAIN, log=100, max_steps=None):
    rng = np.random.default_rng(seed)
    wu = min(100, steps // 4)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)

    def lr_at(it):
        if it < wu:
            return 1e-5 + (lr - 1e-5) * it / wu
        p = min(1.0, (it - wu) / max(1, steps - wu))
        return 1e-5 + (lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * p))

    m.train()
    curve, t0, run = [], time.time(), []
    for it in range(steps if max_steps is None else max_steps):
        ix = rng.integers(0, len(tr) - T - 1, size=B)
        xb = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in ix]))
        for gp in opt.param_groups:
            gp["lr"] = lr_at(it)
        lg = m(xb[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        if it % log == 0 or it == steps - 1:
            curve.append((it, round(float(np.mean(run)), 4)))  # mean train loss since last log (nats/token)
            run = []
            print(f"  step {it} loss {curve[-1][1]:.4f}  {time.time() - t0:.0f}s", flush=True)
    m.eval()
    return time.time() - t0, curve


def windows(ids, T, nmax=None):
    n = (len(ids) - 1) // T
    n = n if nmax is None else min(n, nmax)
    return ids[: n * T].reshape(n, T), ids[1: n * T + 1].reshape(n, T)


@torch.no_grad()
def per_tok_nll(m, X, Y, bs):
    out = []
    for s in range(0, len(X), bs):
        lg = m(torch.from_numpy(X[s:s + bs]))
        out.append(F.cross_entropy(lg.transpose(1, 2), torch.from_numpy(Y[s:s + bs]), reduction="none").double().numpy())
    return np.concatenate(out)


def score(nll, Y, tl):
    """nll in nats per token -> BPB (bits per text8 char) and token PPL."""
    return {"bpb": round(float(nll.sum() / LN2 / tl[Y].sum()), 4), "ppl": round(float(np.exp(nll.mean())), 3),
            "tokens": int(Y.size), "chars": int(tl[Y].sum())}


def int_eval(m, X, Y, tl, bs=16, shadow=False):
    """Exact pure-integer forward (0 mul, 0 float; float only for scoring) on windows X -> BPB, parity, ranges."""
    W, ops, st = m4.export_v2(m), m4.Ops8(), {}
    bits = sim_bits = 0.0
    agree = 0
    t = time.time()
    for s in range(0, len(X), bs):
        lg = m4.int_forward_v2(W, X[s:s + bs], ops, st, shadow).astype(np.float64) / 2 ** FRAC
        with torch.no_grad():
            sim = m(torch.from_numpy(X[s:s + bs])).double().numpy()
        bits += r5.nll_bits(lg, Y[s:s + bs])
        sim_bits += r5.nll_bits(sim, Y[s:s + bs])
        agree += int((lg.argmax(-1) == sim.argmax(-1)).sum())
    ch = tl[Y].sum()
    r = {"int_bpb": round(bits / ch, 5), "sim_bpb": round(sim_bits / ch, 5), "int_vs_sim_bpb": round((bits - sim_bits) / ch, 5),
         "int_argmax_agree": round(agree / Y.size, 5), "int_max_abs": ops.maxabs, "int32_safe": ops.maxabs < 2 ** 31,
         "acc_max_abs": ops.accmax, "matmul_in_max_abs": ops.inmax, "int_eval_s": round(time.time() - t, 1),
         "active_frac_int": [round(v[0] / v[1], 4) for k, v in sorted(st.items()) if k.endswith("_nz")],
         **{k: v for k, v in st.items() if not k.endswith("_nz")}}
    return r


@torch.no_grad()
def generate(m, tok, prompt, n=40, temp=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = tok.encode(prompt).ids
    for _ in range(n):
        lg = m(torch.tensor([ids[-LONG_T:]]))[0, -1].double()
        nxt = int(lg.argmax()) if temp == 0 else int(torch.multinomial(torch.softmax(lg / temp, -1), 1, generator=g))
        ids.append(nxt)
    return tok.decode(ids)


def full_eval(m, arm, dat, data):
    from tokenizers import Tokenizer
    tl, r = dat["toklen"], {}
    bs = 8 if arm in ("FP", "BITNET") else 16
    t = time.time()
    for split in ("val", "test"):
        X, Y = windows(dat[split], T_TRAIN)
        r[f"{split}_T256"] = score(per_tok_nll(m, X, Y, bs), Y, tl)
    X, Y = windows(dat["test"], LONG_T)
    nl = per_tok_nll(m, X, Y, 1)
    r["test_long"] = {"T_eval": LONG_T, "windows": len(X), "full": score(nl, Y, tl),
                      **{f"[{a},{b})": score(nl[:, a:b], Y[:, a:b], tl) for a, b in BUCKETS}}
    r["float_eval_s"] = round(time.time() - t, 1)
    if arm in ZERO_MUL:
        X, Y = windows(dat["test"], T_TRAIN)
        r["int_test_T256"] = int_eval(m, X, Y, tl)
        X, Y = windows(dat["test"], LONG_T, nmax=4)  # long-context integer drift: 4 x 2048-token windows
        il = int_eval(m, X, Y, tl, bs=2, shadow=arm == "DN4")
        r["int_test_T2048_4win"] = il
    tok = Tokenizer.from_file(f"{data}/bpe4096.json")
    r["samples"] = [{"prompt": p, "greedy": generate(m, tok, p), "t0.7": generate(m, tok, p, temp=0.7, seed=i)}
                    for i, p in enumerate(PROMPTS)]
    return r


# ============================================================================ commands
def cmd_pilot(arm, data, B):
    dat = load(data)
    m = build(arm, 0)
    train(m, dat["train"], 1000, 1e-3, 0, B, max_steps=1, log=10 ** 9)  # warm-up
    dt, _ = train(m, dat["train"], 1000, 1e-3, 0, B, max_steps=5, log=10 ** 9)
    print(json.dumps({"arm": arm, "B": B, "params": nparams(m), "s_per_step": round(dt / 5, 3),
                      "tok_per_s": round(5 * B * T_TRAIN / dt, 1), "threads": torch.get_num_threads()}), flush=True)


def cmd_sweep(arm, data, lrs, steps, B, out):
    dat = load(data)
    X, Y = windows(dat["val"], T_TRAIN)
    res = []
    for lr in lrs:
        m = build(arm, 0)
        dt, curve = train(m, dat["train"], steps, lr, 0, B)
        res.append({"lr": lr, "val": score(per_tok_nll(m, X, Y, 8), Y, dat["toklen"]), "curve": curve, "train_s": round(dt, 1)})
        print(json.dumps(res[-1]), flush=True)
    best = min(res, key=lambda e: e["val"]["bpb"])["lr"]
    os.makedirs(out, exist_ok=True)
    json.dump({"arm": arm, "steps": steps, "B": B, "runs": res, "best_lr": best}, open(f"{out}/sweep_{arm}.json", "w"), indent=1)


def cmd_run(arm, data, lr, steps, seed, B, out):
    if lr == "auto":
        lr = json.load(open(f"{out}/sweep_{arm}.json"))["best_lr"]
    lr = float(lr)
    dat = load(data)
    m = build(arm, seed)
    dt, curve = train(m, dat["train"], steps, lr, seed, B)
    r = {"arm": arm, "seed": seed, "steps": steps, "B": B, "T": T_TRAIN, "train_tokens": steps * B * T_TRAIN, "lr": lr,
         "params": nparams(m), "pattern": getattr(m, "pattern", arm), "train_s": round(dt, 1), "curve": curve,
         "torch": torch.__version__, "threads": torch.get_num_threads()}
    r.update(full_eval(m, arm, dat, data))
    os.makedirs(out, exist_ok=True)
    torch.save(m.state_dict(), f"{out}/lm_{arm}_s{seed}.pt")
    json.dump(r, open(f"{out}/lm_{arm}_s{seed}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("curve", "samples")}), flush=True)


def self_test(data):
    dat = load(data)
    tl = dat["toklen"]
    for s in ("val", "test"):
        assert tl[dat[s]].sum() == SPANS[s][1] - SPANS[s][0]
    print(f"ok  BPE-4096 spans: train {dat['train'].size:,} tok, val {dat['val'].size:,}, test {dat['test'].size:,}; "
          f"toklen sums == span chars")
    P = {a: nparams(build(a, 0)) for a in ARMS}
    lo, hi = min(P.values()), max(P.values())
    assert hi / lo < 1.05, P
    print(f"ok  param match within {100 * (hi / lo - 1):.2f}%: {P}")
    x = torch.from_numpy(dat["val"][:2 * 64].reshape(2, 64))
    for a in ARMS:  # causality: perturbing token t' must not change logits at t < t'
        m = build(a, 1).eval()
        with torch.no_grad():
            y0 = m(x)
            x2 = x.clone()
            x2[:, 40:] = (x2[:, 40:] + 7) % V
            y1 = m(x2)
        assert torch.allclose(y0[:, :40], y1[:, :40], atol=1e-5), a
        assert not torch.allclose(y0[:, 40:], y1[:, 40:]), a
    print("ok  causality: future-token perturbation leaves earlier logits unchanged for all 4 arms")
    w = torch.randn(64, 64)
    xx = torch.randn(5, 64) * 3
    assert set(((wq_tern(w) / w.abs().mean()).round().unique().tolist())) <= {-1.0, 0.0, 1.0}
    s = 127.0 / xx.abs().amax(-1, keepdim=True)
    c = aq8(xx) * s
    assert torch.allclose(c, c.round(), atol=1e-3) and c.abs().max() <= 128
    print("ok  BitNet quantizers: weights in {-1,0,+1}*absmean, activations int8 codes per token")
    X, Y = windows(dat["val"], 64, nmax=4)
    for a in ZERO_MUL:  # random-init integer parity at d=384, V=4096 (DN4 random-init: report only, as in M4)
        r = int_eval(build(a, 1).eval(), X, Y, tl, bs=4)
        ok = abs(r["int_vs_sim_bpb"]) < 0.005 and r["int32_safe"]
        print(f"{'ok ' if ok else 'WARN'} {a} random-init int vs sim: {r['int_bpb']:.4f} vs {r['sim_bpb']:.4f}, "
              f"max|acc| {r['acc_max_abs']}, max|int| {r['int_max_abs']}")
        assert ok or a == "DN4", (a, r)
    print("SELF-TEST PASS")


def report(out):
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/lm_*.json"))]
    print("| arm | seed | params | lr | tokens | train s | val BPB | val PPL | test BPB | test PPL | " +
          " | ".join(f"PPL {a}-{b}" for a, b in BUCKETS) + " |")
    for r in R:
        tlg = r["test_long"]
        print(f"| {r['arm']} | {r['seed']} | {r['params']:,} | {r['lr']} | {r['train_tokens']:,} | {r['train_s']} | "
              f"{r['val_T256']['bpb']} | {r['val_T256']['ppl']} | {r['test_T256']['bpb']} | {r['test_T256']['ppl']} | " +
              " | ".join(f"{tlg[f'[{a},{b})']['ppl']}" for a, b in BUCKETS) + " |")
    for r in R:
        if "int_test_T256" in r:
            print(r["arm"], json.dumps(r["int_test_T256"]), json.dumps(r["int_test_T2048_4win"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("prep", "self-test", "pilot", "sweep", "run", "report"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--data", default=os.path.expanduser("~/m5b_data"))
    ap.add_argument("--out", default="results/m5b_scale/bpe")
    ap.add_argument("--arm", default="FP")
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", default="2e-3")
    ap.add_argument("--lrs", default="1e-3,2e-3,3e-3")
    a = ap.parse_args()
    if a.prep:
        cmd_prep(a.data)
    if a.self_test:
        self_test(a.data)
    if a.pilot:
        cmd_pilot(a.arm, a.data, a.B)
    if a.sweep:
        cmd_sweep(a.arm, a.data, [float(v) for v in a.lrs.split(",")], a.steps, a.B, a.out)
    if a.run:
        cmd_run(a.arm, a.data, a.lr, a.steps, a.seed, a.B, a.out)
    if a.report:
        report(a.out)


if __name__ == "__main__":
    sys.exit(main())
