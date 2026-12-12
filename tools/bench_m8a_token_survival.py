#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M8A (Gate A1): 10x token-budget survival + the missing FP-GatedDeltaNet+shift LM baseline.

FineWeb-Edu (sample-10BT, streamed; WikiText-103 fallback) -> byte-level BPE-4096 (M5B tokenizer config) ->
non-overlapping doc-level splits: val 50k tok, test 50k tok, long_test 16 docs x 2049 tok, train >= 50M tok.
Every train window is used at most once (seeded permutation of non-overlapping T-windows): zero repeated tokens.

Arms (d=256, L=4, H=4, d_k=64, untied V=4096 emb+head, T=256, B=16, AdamW wd 0, clip 1, M5B warmup+cosine):
  FPTF    M5B FP Transformer (pre-RMSNorm, RoPE theta 1e4, SDPA, SwiGLU hid 344)
  BITNET  M5B BitNet b1.58 (RoPE, SubLN, absmean ternary W, per-token absmax int8 A STE, ReLU^2-GLU hid 344)
  FPGDN   M6 FPGDNS mixer (m4.FPGDN: short conv + SiLU, L2 q/k, sigmoid alpha/beta, head RMSNorm, SiLU out-gate)
          on the same half-channel 1-token shift as DN4, + float SwiGLU FFN hid 252
  DN4     M4/M5B DN4-I8R2 (m4.LMv2 "DDDD", H=4, top-8 trits, ReLU^2 LUT MLP hid 384): 0 mul / 0 float inference
All model code is imported READ-ONLY from bench_m5b_converged_scale / bench_m4_int8_shift_deltanet.

  --prep --data D               fetch corpus, train tokenizer, encode, split, round-trip + byte-sum asserts
  --self-test --data D          RoPE, param match <= 3%, causality (4 arms), DN4 random-init int parity <= 0.002
  --pilot --arm A               s/step (1 warm + 5 timed)
  --sweep --arm A --lrs x[,y]   300-step LR check -> OUT/sweep_A_lrX.json
  --run --arm A --lr X|auto --steps N   train with val checkpoints + full eval -> OUT/lm_A.json
  --report                      summary.json + gates G1..G4
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m5b_converged_scale as m5b  # noqa: E402  (read-only import; brings m4, r5)

m4, r5 = m5b.m4, m5b.r5
LN2, FRAC = m4.LN2, m4.FRAC
V, D, NL, H, T_TRAIN, B = 4096, 256, 4, 4, 256, 16
m5b.H = H  # TBlock reads the module-global head count at call time (d=256 is not divisible by M5B's 6)
N_VAL = N_TEST = 50_000
N_LONG, LONG_T, N_LONG_SPEC = 16, 2048, 4
BUCKETS = m5b.BUCKETS
MARKS = (1_500_000, 3_000_000, 6_000_000, 12_000_000, 18_000_000, 24_000_000, 36_000_000, 48_000_000)
FETCH_BYTES = 300_000_000
TOK_TRAIN_BYTES = 20_000_000


# ============================================================================ data
def fetch_docs(target):
    """Stream FineWeb-Edu sample-10BT; fall back to WikiText-103 if it is unreachable or slow after 2 min."""
    from datasets import load_dataset

    def grab(name, it, key, t_lim):
        docs, nb, t0 = [], 0, time.time()
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("first doc > 120 s")))
        signal.alarm(120)
        for i, ex in enumerate(it):
            if i == 0:
                signal.alarm(0)
            s = ex[key]
            if not s.strip():
                continue
            docs.append(s)
            nb += len(s.encode())
            if t_lim and time.time() - t0 > 120 and nb < target * 0.25:
                raise TimeoutError(f"slow: {nb / 1e6:.0f} MB in 120 s")
            if nb >= target:
                break
        signal.alarm(0)
        print(f"  {name}: {len(docs):,} docs, {nb / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)
        return docs, nb
    try:
        it = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        docs, nb = grab("fineweb-edu", it, "text", True)
        return docs, {"corpus": "HuggingFaceFW/fineweb-edu sample-10BT (streamed, first docs)", "bytes": nb}
    except Exception as e:  # documented fallback
        print(f"  FineWeb-Edu failed ({e!r}); falling back to WikiText-103", flush=True)
        it = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        # wikitext lines -> articles (a new article starts at a " = Title = " line)
        arts, cur = [], []
        for ex in it:
            s = ex["text"]
            if s.startswith(" = ") and not s.startswith(" = = ") and cur:
                arts.append("".join(cur))
                cur = []
            cur.append(s)
        arts.append("".join(cur))
        docs, nb = grab("wikitext-103", iter([{"text": a} for a in arts]), "text", False)
        return docs, {"corpus": "Salesforce/wikitext wikitext-103-raw-v1 (FALLBACK)", "bytes": nb, "fineweb_error": repr(e)}


def cmd_prep(data):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    os.makedirs(data, exist_ok=True)
    t0 = time.time()
    docs, info = fetch_docs(FETCH_BYTES)
    docs = [d + "\n\n" for d in docs]  # document separator (plain text, no special token)
    info["fetch_s"] = round(time.time() - t0, 1)
    # held-out docs come first in stream order; the tokenizer is trained only on train docs
    n_held = 0
    nb = 0
    while nb < 3_000_000:  # ~600k tokens of candidate held-out docs (val/test/long), the rest is train
        nb += len(docs[n_held].encode())
        n_held += 1
    held, train_docs = docs[:n_held], docs[n_held:]
    tok_text, nb = [], 0
    for d in train_docs:
        if nb >= TOK_TRAIN_BYTES:
            break
        tok_text.append(d)
        nb += len(d.encode())
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # == M5B config
    tok.decoder = decoders.ByteLevel()
    t1 = time.time()
    tok.train_from_iterator(tok_text, trainers.BpeTrainer(
        vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    assert tok.get_vocab_size() == V
    tok.save(f"{data}/bpe4096.json")
    info.update(tok_train_bytes=nb, tok_train_docs=len(tok_text), tok_train_s=round(time.time() - t1, 1))
    # ByteLevel: every vocab char is exactly one byte -> exact byte length per token
    tl = np.array([len(tok.id_to_token(i)) for i in range(V)], np.int64)
    np.save(f"{data}/toklen.npy", tl)

    enc = lambda ds: [np.array(e.ids, np.uint16) for e in tok.encode_batch(ds)]
    hid = enc(held)
    splits, used, i = {}, set(), 0
    for name, n in (("val", N_VAL), ("test", N_TEST)):
        ids, txt = [], []
        while sum(map(len, ids)) < n:
            ids.append(hid[i]), txt.append(held[i]), used.add(i)
            i += 1
        full = np.concatenate(ids)
        assert tok.decode(full.tolist()) == "".join(txt), f"{name} round trip"
        assert int(tl[full].sum()) == len("".join(txt).encode()), f"{name} byte sum"
        splits[name] = full[:n]
    long = []
    for j in range(i, len(held)):
        if len(long) < N_LONG and len(hid[j]) >= LONG_T + 1:
            assert tok.decode(hid[j].tolist()) == held[j], "long round trip"
            long.append(hid[j][:LONG_T + 1])
            used.add(j)
    assert len(long) == N_LONG, f"only {len(long)} long docs in the held-out pool"
    splits["long_test"] = np.stack(long)
    # unused held-out docs are discarded (not trained on) to keep the eval pool cleanly separated
    t2 = time.time()
    tr = enc(train_docs)
    probe = slice(0, 2000)
    assert tok.decode(np.concatenate(tr[probe]).tolist()) == "".join(train_docs[probe]), "train round trip"
    splits["train"] = np.concatenate(tr)
    info["train_encode_s"] = round(time.time() - t2, 1)
    for k, v in splits.items():
        np.save(f"{data}/{k}.npy", v)
        info[k] = {"tokens": int(v.size), "bytes": int(tl[v].sum()), "bytes_per_token": round(float(tl[v].mean()), 4)}
    info["held_docs_used"] = len(used)
    info["train_docs"] = len(train_docs)
    info["prep_s"] = round(time.time() - t0, 1)
    json.dump(info, open(f"{data}/prep.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def load(data):
    return {k: np.load(f"{data}/{k}.npy").astype(np.int64) for k in ("train", "val", "test", "long_test", "toklen")}


# ============================================================================ arms
class GDNSBlock(nn.Module):
    """M6 FPGDNS mixer (m4.FPGDN on the shifted, normalised input) + float SwiGLU FFN."""

    def __init__(self, d, hid):
        super().__init__()
        self.n1, self.n2 = m4.RMS(d), m4.RMS(d)
        self.mixer = m4.FPGDN(d, H)
        self.gu, self.dn = nn.Linear(d, 2 * hid, bias=False), nn.Linear(hid, d, bias=False)

    def forward(self, x):
        x = x + self.mixer(m4.tshift(self.n1(x)))
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        return x + self.dn(F.silu(g) * u)


class GDNLM(nn.Module):
    def __init__(self, d=D, layers=NL, hid=252, vocab=V):
        super().__init__()
        self.pattern = f"FPGDNSx{layers}"
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.blocks = nn.ModuleList([GDNSBlock(d, hid) for _ in range(layers)])
        self.nf, self.head = m4.RMS(d), nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.nf(h))


ARMS = {"FPTF": lambda: m5b.TLM(False, d=D, layers=NL, hid=344, vocab=V),
        "BITNET": lambda: m5b.TLM(True, d=D, layers=NL, hid=344, vocab=V),
        "FPGDN": lambda: GDNLM(),
        "DN4": lambda: m4.LMv2("DDDD", d=D, hid=3 * D // 2, vocab=V, q8on=True, relu2=True, H=H, K=8)}
DEFAULT_LR = {"FPTF": 2e-3, "BITNET": 3e-3}  # M5B interior optima


def build(arm, seed):
    torch.manual_seed(seed)
    return ARMS[arm]()


nparams = m5b.nparams


# ============================================================================ train / eval
def window_order(n_train, steps, seed):
    """Seeded permutation of non-overlapping T-windows; each used at most once -> zero repeated input tokens."""
    nwin = (n_train - 1) // T_TRAIN
    assert steps * B <= nwin, f"{steps} steps x {B} need {steps * B} windows, train has {nwin}"
    return np.random.default_rng(seed).permutation(nwin)[: steps * B] * T_TRAIN


def evaluate(m, X, Y, tl, bs=16):
    was = m.training
    m.eval()
    r = m5b.score(m5b.per_tok_nll(m, X, Y, bs), Y, tl)
    m.train(was)
    return r


def train(m, dat, steps, lr, seed, max_steps=None, ckpt=None, log=200):
    tr, starts = dat["train"], window_order(len(dat["train"]), steps, seed)
    wu = min(100, steps // 4)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    lr_at = lambda it: (1e-5 + (lr - 1e-5) * it / wu if it < wu else
                        1e-5 + (lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * min(1.0, (it - wu) / max(1, steps - wu)))))
    ck_steps = {} if ckpt is None else {max(1, round(t / (B * T_TRAIN))): t for t in MARKS if t / (B * T_TRAIN) <= steps}
    if ckpt is not None:
        ck_steps[steps] = steps * B * T_TRAIN
        Xv, Yv = m5b.windows(dat["val"], T_TRAIN)
    m.train()
    curve, traj, run, t0, t_eval = [], [], [], time.time(), 0.0
    for it in range(steps if max_steps is None else max_steps):
        s = starts[it * B:(it + 1) * B]
        xb = torch.from_numpy(np.stack([tr[i:i + T_TRAIN + 1] for i in s]))
        for gp in opt.param_groups:
            gp["lr"] = lr_at(it)
        loss = F.cross_entropy(m(xb[:, :-1]).reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        if it % log == 0 or it == steps - 1:
            curve.append((it, round(float(np.mean(run)), 4)))
            run = []
            print(f"  step {it} loss {curve[-1][1]:.4f}  {time.time() - t0 - t_eval:.0f}s", flush=True)
        if (it + 1) in ck_steps:
            te = time.time()
            v = evaluate(m, Xv, Yv, dat["toklen"])
            t_eval += time.time() - te
            traj.append({"step": it + 1, "tokens": (it + 1) * B * T_TRAIN, "mark": ck_steps[it + 1], **v,
                         "train_s": round(time.time() - t0 - t_eval, 1)})
            print("  CKPT " + json.dumps(traj[-1]), flush=True)
    m.eval()
    return time.time() - t0 - t_eval, curve, traj


def long_eval(m, L, tl):
    X, Y = L[:, :-1], L[:, 1:]
    nl = m5b.per_tok_nll(m, X, Y, 1)
    out = {}
    for tag, n in (("spec4", N_LONG_SPEC), ("all16", len(X))):
        b = {f"[{a},{c})": m5b.score(nl[:n, a:c], Y[:n, a:c], tl) for a, c in BUCKETS}
        out[tag] = {"windows": n, "full": m5b.score(nl[:n], Y[:n], tl), **b,
                    "ppl_ratio_last_over_first": round(b["[1024,2048)"]["ppl"] / b["[0,256)"]["ppl"], 4)}
    return out


# ---------------------------------------------------------------- int16 block-exponent state probe (DN4 only)
def int_forward_s16(W, X, ops, st):
    """Copy of m4.int_forward_v2 (D blocks only) with the state held as int16 + per-head shared shift exponent:
    S_true = S16 << e[n,h]; after each write, any head with max|S16| > 16384 is right-shifted (e += k).
    Still only +, -, shifts, compares, selects, LUT."""
    d, rs = W["d"], ops.rshift
    two = np.int64(2 << FRAC)
    Q = m4.q8i

    def L(xs, Lw):
        x, sh = xs
        y = ops.tern(x, Lw["P"], Lw["N"])
        e1, s, e2 = Lw["sc"]
        y = ops.csd(y, e1 + sh, s, e2 + sh)
        return y if Lw["b"] is None else y + Lw["b"]

    def gate(g, y):
        j = sum((g <= t).astype(np.int64) for t in m4.GTHR)
        return np.where(j <= 3, rs(y, np.minimum(j, 3)), 0)

    h = ops.chk(W["emb"][X])
    n, T, _ = h.shape
    for li, Bk in enumerate(W["blocks"]):
        assert Bk["type"] == "D"
        xs = Q(m4.tshift_i(ops.norm(h, Bk["n1"], True, d)))
        Hh, K, dk = Bk["H"], Bk["K"], Bk["dk"]
        mm = int(round(math.log2(K)))
        qr, kr = L(xs, Bk["wq"]).reshape(n, T, Hh, dk), L(xs, Bk["wk"]).reshape(n, T, Hh, dk)
        v = np.clip(L(xs, Bk["wv"]), -two, two).reshape(n, T, Hh, dk)
        fa, fb, g = L(xs, Bk["wa"]), L(xs, Bk["wb"]), L(xs, Bk["wg"])
        ki, ks = m4.topk_i(kr, K)
        qi, qs = m4.topk_i(qr, K)
        di = sum((fa >= t).astype(np.int64) for t in m4.DTHR)
        k1, k2 = m4.DK1[di], m4.DK2[di]
        bj = sum((fb <= t).astype(np.int64) for t in m4.BTHR)
        S = np.zeros((n, Hh, dk, dk), dtype=np.int64)  # int16 values (asserted below)
        e = np.zeros((n, Hh), dtype=np.int64)
        y = np.empty((n, T, Hh, dk), dtype=np.int64)
        sat = 0
        for t in range(T):
            a1, a2 = k1[:, t, :, None, None], k2[:, t, :, None, None]
            S = S - np.where(a1 > 0, rs(S, a1), 0) - np.where(a2 > 0, rs(S, a2), 0)
            ix = np.broadcast_to(ki[:, t][..., None], (n, Hh, K, dk))
            sgn = ks[:, t][..., None]
            rows = np.take_along_axis(S, ix, 2)
            rd = rs(np.left_shift(np.where(sgn > 0, rows, -rows).sum(2), e[..., None]), mm)
            err = v[:, t] - rd
            dl = np.where((bj[:, t] >= 5)[..., None], 0, rs(err, bj[:, t][..., None]))
            dl = rs(dl, e[..., None])[:, :, None, :]  # true scale -> S16 scale
            new = rows + np.where(sgn > 0, dl, -dl)
            sat += int((np.abs(new) > 32767).sum())
            np.put_along_axis(S, ix, np.clip(new, -32768, 32767), 2)
            mx = np.abs(S).max((2, 3))
            k = sum((mx > (np.int64(16384) << i)).astype(np.int64) for i in range(17))
            if k.any():
                S = rs(S, k[..., None, None])
                e = e + k
            assert np.abs(S).max() <= 32767
            qx = np.broadcast_to(qi[:, t][..., None], (n, Hh, K, dk))
            qrow = np.take_along_axis(S, qx, 2)
            y[:, t] = rs(np.left_shift(np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2), e[..., None]), mm)
        st[f"L{li}_s16_sat"] = st.get(f"L{li}_s16_sat", 0) + sat
        st[f"L{li}_s16_emax"] = max(st.get(f"L{li}_s16_emax", 0), int(e.max()))
        o = gate(g, y.reshape(n, T, d))
        h = ops.chk(h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(ops.norm(h, Bk["n2"], True, d)), Bk["w1"]), 0)
        zq, shz = Q(z)
        q2, s2 = Q(m4.SQ_LUT[zq])
        h = ops.chk(h + L((q2, s2 + 2 * shz - FRAC), Bk["w2"]))
    return L(Q(ops.norm(h, W["nf"], True, d)), W["head"])


def s16_eval(m, X, Y, tl, bs=16):
    W, ops, st, bits, t = m4.export_v2(m), m4.Ops8(), {}, 0.0, time.time()
    for s in range(0, len(X), bs):
        bits += r5.nll_bits(int_forward_s16(W, X[s:s + bs], ops, st).astype(np.float64) / 2 ** FRAC, Y[s:s + bs])
    return {"s16_bpb": round(bits / tl[Y].sum(), 5), "s16_eval_s": round(time.time() - t, 1), **st}


def int_block(m, X, Y, tl, bs, shadow):
    r = m5b.int_eval(m, X, Y, tl, bs=bs, shadow=shadow)
    r["int_max_abs_pct_2p31"] = round(100 * r["int_max_abs"] / 2 ** 31, 4)
    r["acc_max_abs_pct_2p31"] = round(100 * r["acc_max_abs"] / 2 ** 31, 6)
    S = [r.get(f"L{i}_maxS", 0) for i in range(NL)]
    r["maxS_all"] = max(S)
    r["maxS_pct_2p31"] = round(100 * max(S) / 2 ** 31, 4)
    r["S_fits_int16"] = max(S) <= 32767
    s = s16_eval(m, X, Y, tl, bs)
    s["s16_minus_int_bpb"] = round(s["s16_bpb"] - r["int_bpb"], 5)
    r["int16_block_exp"] = s
    return r


def full_eval(m, arm, dat):
    tl, r, t = dat["toklen"], {}, time.time()
    for split in ("val", "test"):
        X, Y = m5b.windows(dat[split], T_TRAIN)
        r[f"{split}_T256"] = evaluate(m, X, Y, tl)
    r["long"] = long_eval(m, dat["long_test"], tl)
    r["float_eval_s"] = round(time.time() - t, 1)
    if arm == "DN4":
        X, Y = m5b.windows(dat["test"], T_TRAIN)
        r["int_test_T256"] = int_block(m, X, Y, tl, 16, False)
        L = dat["long_test"][:N_LONG_SPEC]
        r["int_long_T2048_4win"] = int_block(m, L[:, :-1], L[:, 1:], tl, 2, True)
    return r


# ============================================================================ commands
def cmd_pilot(arm, data):
    dat = load(data)
    m = build(arm, 0)
    train(m, dat, 1000, 1e-3, 0, max_steps=1, log=10 ** 9)
    dt, _, _ = train(m, dat, 1000, 1e-3, 0, max_steps=5, log=10 ** 9)
    print(json.dumps({"arm": arm, "B": B, "params": nparams(m), "s_per_step": round(dt / 5, 3),
                      "tok_per_s": round(5 * B * T_TRAIN / dt, 1), "threads": torch.get_num_threads()}), flush=True)


def cmd_sweep(arm, data, lrs, steps, out):
    dat = load(data)
    X, Y = m5b.windows(dat["val"], T_TRAIN)
    os.makedirs(out, exist_ok=True)
    for lr in lrs:
        m = build(arm, 0)
        dt, curve, _ = train(m, dat, steps, lr, 0)
        r = {"arm": arm, "lr": lr, "steps": steps, "val": evaluate(m, X, Y, dat["toklen"]), "curve": curve, "train_s": round(dt, 1)}
        json.dump(r, open(f"{out}/sweep_{arm}_lr{lr:g}.json", "w"), indent=1)
        print(json.dumps(r), flush=True)


def pick_lr(arm, out):
    S = [json.load(open(f)) for f in glob.glob(f"{out}/sweep_{arm}_lr*.json")]
    if not S:
        return DEFAULT_LR[arm]
    return min(S, key=lambda r: r["val"]["bpb"])["lr"]


def cmd_run(arm, data, lr, steps, seed, out):
    lr = pick_lr(arm, out) if lr == "auto" else float(lr)
    dat = load(data)
    m = build(arm, seed)
    dt, curve, traj = train(m, dat, steps, lr, seed, ckpt=True)
    r = {"arm": arm, "seed": seed, "steps": steps, "B": B, "T": T_TRAIN, "train_tokens": steps * B * T_TRAIN, "lr": lr,
         "params": nparams(m), "tokens_per_param": round(steps * B * T_TRAIN / nparams(m), 2),
         "pattern": getattr(m, "pattern", arm), "train_s": round(dt, 1), "s_per_step": round(dt / steps, 3),
         "curve": curve, "trajectory": traj, "torch": torch.__version__, "threads": torch.get_num_threads()}
    os.makedirs(out, exist_ok=True)
    torch.save(m.state_dict(), f"{out}/lm_{arm}.pt")
    json.dump(r, open(f"{out}/traj_{arm}.json", "w"), indent=1)  # trajectory saved before the long final eval
    r.update(full_eval(m, arm, dat))
    json.dump(r, open(f"{out}/lm_{arm}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("curve", "trajectory")}), flush=True)


def self_test(data):
    dat = load(data)
    tl = dat["toklen"]
    assert dat["val"].size == N_VAL and dat["test"].size == N_TEST and dat["long_test"].shape == (N_LONG, LONG_T + 1)
    print(f"ok  splits: train {dat['train'].size:,} tok, val {N_VAL:,}, test {N_TEST:,}, long {N_LONG}x{LONG_T + 1}")
    # RoPE: q.k after m4.rope depends only on the relative offset (and FPTF has no positional parameters)
    q, k = torch.randn(1, 1, 64, 64), torch.randn(1, 1, 64, 64)
    q[:, :, :] = q[:, :, :1]
    k[:, :, :] = k[:, :, :1]
    a = (m4.rope(q)[0, 0] @ m4.rope(k)[0, 0].T)
    assert torch.allclose(a[10, 3], a[40, 33], atol=1e-4) and not torch.allclose(a[10, 3], a[10, 9], atol=1e-4)
    fp = build("FPTF", 0)
    assert not any("pos" in n for n, _ in fp.named_parameters()) and fp.blocks[0].qkv.weight.shape == (3 * D, D)
    print("ok  RoPE (theta 1e4): q.k depends on relative offset only; no learned positional embedding")
    P = {a: nparams(build(a, 0)) for a in ARMS}
    lo, hi = min(P.values()), max(P.values())
    assert hi / lo <= 1.03, P
    print(f"ok  param match within {100 * (hi / lo - 1):.3f}%: {P}")
    x = torch.from_numpy(dat["val"][:2 * 64].reshape(2, 64))
    for a in ARMS:
        m = build(a, 1).eval()
        with torch.no_grad():
            y0 = m(x)
            x2 = x.clone()
            x2[:, 41:] = (x2[:, 41:] + 7) % V  # perturb token t+1 = 41 onward
            y1 = m(x2)
        assert torch.allclose(y0[:, :41], y1[:, :41], atol=1e-5), a
        assert not torch.allclose(y0[:, 41:], y1[:, 41:]), a
    print("ok  causality: perturbing tokens >= t+1 leaves logits <= t unchanged for all 4 arms")
    # zero-repetition window stream
    st = window_order(len(dat["train"]), 100, 0)
    assert len(np.unique(st)) == st.size and np.all(np.diff(np.sort(st)) >= T_TRAIN)
    print("ok  train window stream: non-overlapping, each window used once")
    X, Y = m5b.windows(dat["val"], 64, nmax=4)
    r = m5b.int_eval(build("DN4", 1).eval(), X, Y, tl, bs=4)
    print(f"{'ok ' if abs(r['int_vs_sim_bpb']) <= 0.002 else 'FAIL'} DN4 random-init int vs sim: {r['int_bpb']:.5f} vs "
          f"{r['sim_bpb']:.5f} (|d| {abs(r['int_vs_sim_bpb']):.5f}), max|acc| {r['acc_max_abs']}, max|int| {r['int_max_abs']}")
    assert abs(r["int_vs_sim_bpb"]) <= 0.002 and r["int32_safe"], r
    s = s16_eval(build("DN4", 1).eval(), X, Y, tl, bs=4)
    print(f"ok  int16 block-exponent path runs: s16 BPB {s['s16_bpb']:.5f} vs int {r['int_bpb']:.5f}")
    print("SELF-TEST PASS")


# ============================================================================ report / gates
def rel(a, b):
    return round(100 * (a / b - 1), 3)


def report(out, data):
    R = {r["arm"]: r for r in (json.load(open(f)) for f in sorted(glob.glob(f"{out}/lm_*.json")))}
    S = {"arms": {}, "gates": {}}
    if os.path.exists(f"{data}/prep.json"):
        S["prep"] = json.load(open(f"{data}/prep.json"))
    for a, r in R.items():
        S["arms"][a] = {k: r[k] for k in ("params", "lr", "steps", "train_tokens", "tokens_per_param", "train_s", "s_per_step",
                                          "val_T256", "test_T256", "long", "trajectory")}
        for k in ("int_test_T256", "int_long_T2048_4win"):
            if k in r:
                S["arms"][a][k] = r[k]
    print("| arm | params | lr | tokens | tok/param | s/step | val PPL | test BPB | test PPL |")
    for a, r in R.items():
        print(f"| {a} | {r['params']:,} | {r['lr']:g} | {r['train_tokens']:,} | {r['tokens_per_param']} | {r['s_per_step']} | "
              f"{r['val_T256']['ppl']} | {r['test_T256']['bpb']} | {r['test_T256']['ppl']} |")
    if not all(a in R for a in ARMS):
        json.dump(S, open(f"{out}/summary.json", "w"), indent=1)
        return
    tj = {a: {p["mark"]: p for p in R[a]["trajectory"]} for a in ARMS}
    marks = sorted(set.intersection(*(set(v) for v in tj.values())))
    S["trajectory_table"] = [{"tokens": t, **{a: tj[a][t]["ppl"] for a in ARMS},
                              "DN4_vs_BITNET_pct": rel(tj["DN4"][t]["ppl"], tj["BITNET"][t]["ppl"]),
                              "DN4_vs_FPGDN_pct": rel(tj["DN4"][t]["ppl"], tj["FPGDN"][t]["ppl"]),
                              "DN4_vs_FPTF_pct": rel(tj["DN4"][t]["ppl"], tj["FPTF"][t]["ppl"])} for t in marks]
    print("\n| tokens | " + " | ".join(ARMS) + " | DN4-BIT % | DN4-FPGDN % | DN4-FPTF % |")
    for row in S["trajectory_table"]:
        print(f"| {row['tokens']:,} | " + " | ".join(str(row[a]) for a in ARMS) +
              f" | {row['DN4_vs_BITNET_pct']:+} | {row['DN4_vs_FPGDN_pct']:+} | {row['DN4_vs_FPTF_pct']:+} |")
    tp = {a: R[a]["test_T256"]["ppl"] for a in ARMS}
    # G1: final test PPL gap vs BitNet; trajectory kill: gap worsens monotonically 6M->12M->24M->final and flips sign
    g1 = rel(tp["DN4"], tp["BITNET"])
    seq_m = [t for t in (6_000_000, 12_000_000, 24_000_000) if t in tj["DN4"]] + [max(tj["DN4"])]
    seq = [rel(tj["DN4"][t]["ppl"], tj["BITNET"][t]["ppl"]) for t in seq_m]
    mono = all(b > a for a, b in zip(seq, seq[1:]))
    flip = seq[0] < 0 < seq[-1]
    S["gates"]["G1"] = {"DN4_vs_BITNET_test_ppl_pct": g1, "val_gap_seq_pct": dict(zip(map(str, seq_m), seq)),
                        "monotone_worsening": mono, "flips_to_dn4_worse": flip,
                        "verdict": "KILL" if (g1 > 5 or (mono and flip)) else ("PASS" if g1 <= 3 else "WARN (+3..+5%)")}
    g2 = rel(tp["DN4"], tp["FPGDN"])
    S["gates"]["G2"] = {"DN4_vs_FPGDN_test_ppl_pct": g2, "verdict": "PASS" if g2 <= 5 else ("WARN" if g2 <= 10 else "KILL")}
    ex = {a: {t: round(100 * (R[a]["long"][t]["ppl_ratio_last_over_first"] - 1), 2) for t in ("spec4", "all16")} for a in ARMS}
    d4 = ex["DN4"]["spec4"]
    S["gates"]["G3"] = {"extrap_pct_[0,256)->[1024,2048)": ex,
                        "DN4_flat": d4 <= 5, "DN4_vs_FPGDN_pp": round(d4 - ex["FPGDN"]["spec4"], 2),
                        "verdict": "PASS" if d4 <= 5 and d4 <= ex["FPTF"]["spec4"] and d4 <= ex["BITNET"]["spec4"] else "FAIL"}
    i1, i2 = R["DN4"]["int_test_T256"], R["DN4"]["int_long_T2048_4win"]
    S["gates"]["G4"] = {"T256_int_minus_sim_bpb": i1["int_vs_sim_bpb"], "T2048_int_minus_sim_bpb": i2["int_vs_sim_bpb"],
                        "int32_safe": i1["int32_safe"] and i2["int32_safe"],
                        "verdict": "PASS" if max(abs(i1["int_vs_sim_bpb"]), abs(i2["int_vs_sim_bpb"])) <= 0.002
                        and i1["int32_safe"] and i2["int32_safe"] else "FAIL"}
    S["int16_probe"] = {"T256_s16_minus_int_bpb": i1["int16_block_exp"]["s16_minus_int_bpb"],
                        "T2048_s16_minus_int_bpb": i2["int16_block_exp"]["s16_minus_int_bpb"]}
    S["int16_probe"]["verdict"] = "PASS" if max(abs(v) for v in S["int16_probe"].values()) <= 0.005 else "FAIL"
    print("\n" + json.dumps(S["gates"], indent=1) + "\n" + json.dumps(S["int16_probe"]))
    json.dump(S, open(f"{out}/summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("prep", "self-test", "pilot", "sweep", "run", "report"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--data", default=os.path.expanduser("~/m8a_data"))
    ap.add_argument("--out", default="results/m8a_token_survival")
    ap.add_argument("--arm", default="DN4")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", default="auto")
    ap.add_argument("--lrs", default="2e-3")
    a = ap.parse_args()
    if a.prep:
        cmd_prep(a.data)
    if a.self_test:
        self_test(a.data)
    if a.pilot:
        cmd_pilot(a.arm, a.data)
    if a.sweep:
        cmd_sweep(a.arm, a.data, [float(v) for v in a.lrs.split(",")], a.steps, a.out)
    if a.run:
        cmd_run(a.arm, a.data, a.lr, a.steps, a.seed, a.out)
    if a.report:
        report(a.out, a.data)


if __name__ == "__main__":
    sys.exit(main())
