#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""INT8 GRU baseline for Demo B: same task, split, steps, batch, optimizer and schedule as train_smarthome_xrac.py.

Model: embedding(128, d) -> nn.GRU(d, d, layers) -> linear(d, 128). QAT: per-row symmetric int8 fake-quant (STE) on
every GRU and head weight matrix and per-tensor int8 on the embedding, for all steps. Deployment is the integer
pipeline of int8_gru_infer.h; int_step() below is its bit-exact numpy reference, and all reported GRU accuracies are
measured on that integer pipeline (== the rv32imc binary, verified by check).

  python baseline_int8_gru.py train OUTDIR --d 76 [--steps 3000]  -> gru_d76.pt, gru_d76_weights.h, int8_gru_tables.h,
                                                                     gru_d76_train.json, gru_d76_golden.json
  python baseline_int8_gru.py check OUTDIR QEMU_LOG --d 76         -> bit-exact check of the QEMU run
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_smarthome_xrac as SH  # noqa: E402
from export_xrac_c import carr, xhash  # noqa: E402

Q, SHIFT, VOCAB, LAYERS = 12, 24, SH.VOCAB, SH.LAYERS
SIG = np.round(1 / (1 + np.exp(-(-8 + np.arange(257) / 16))) * 2 ** Q).astype(np.int64)
TANH = np.round(np.tanh(-4 + np.arange(257) / 32) * 2 ** Q).astype(np.int64)


def fq_rows(w):  # per-output-row symmetric int8 fake quant, straight-through gradient
    s = w.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return w + ((w / s).round().clamp(-127, 127) * s - w).detach()


def fq_tensor(w):
    s = w.detach().abs().max().clamp_min(1e-8) / 127
    return w + ((w / s).round().clamp(-127, 127) * s - w).detach()


class GRULM(nn.Module):
    def __init__(self, d, layers=LAYERS, vocab=VOCAB):
        super().__init__()
        self.d, self.layers = d, layers
        self.emb = nn.Embedding(vocab, d)
        self.gru = nn.GRU(d, d, layers, batch_first=True)
        self.head = nn.Linear(d, vocab)

    def forward(self, X):
        x = F.embedding(X, fq_tensor(self.emb.weight))
        ws = [fq_rows(w) if w.dim() == 2 else w for w in self.gru._flat_weights]
        h0 = x.new_zeros(self.layers, X.shape[0], self.d)
        y, _ = torch._VF.gru(x, h0, ws, True, self.layers, 0.0, self.training, False, True)
        return F.linear(y, fq_rows(self.head.weight), self.head.bias)


# ---------------------------------------------------------------------------- integer model
def qrows(w):
    s = np.maximum(np.abs(w).max(1), 1e-8) / 127
    return np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int64), s


def mk_lin(w, s_in, b):
    w8, s = qrows(w)
    m = np.round(s * s_in * 2 ** Q * 2 ** SHIFT).astype(np.int64)
    assert 0 < m.min() and m.max() < 2 ** 31, (m.min(), m.max())
    return {"w": w8, "m": m, "b": np.round(b * 2 ** Q).astype(np.int64)}


def export_int(m):
    g = {k: v.detach().double().numpy() for k, v in m.gru.named_parameters()}
    E = m.emb.weight.detach().double().numpy()
    se = max(np.abs(E).max(), 1e-8) / 127
    W = {"d": m.d, "emb": np.clip(np.round(E / se), -127, 127).astype(np.int64), "layers": []}
    d = m.d
    for l in range(m.layers):
        bi, bh = g[f"bias_ih_l{l}"], g[f"bias_hh_l{l}"]
        b_wi = np.concatenate([bi[:2 * d] + bh[:2 * d], bi[2 * d:]])  # r, z biases merged; b_in stays outside r*
        b_wh = np.concatenate([np.zeros(2 * d), bh[2 * d:]])          # only b_hn is multiplied by r
        W["layers"].append({"wi": mk_lin(g[f"weight_ih_l{l}"], se if l == 0 else 2.0 ** -Q, b_wi),
                            "wh": mk_lin(g[f"weight_hh_l{l}"], 2.0 ** -Q, b_wh)})
    W["head"] = mk_lin(m.head.weight.detach().double().numpy(), 2.0 ** -Q, m.head.bias.detach().double().numpy())
    return W


I32 = 2 ** 31


def lin(L, x):
    acc = x @ L["w"].T
    assert np.abs(acc).max() < I32
    p = acc * L["m"]
    assert np.abs(p).max() < 2 ** 62
    y = ((p + (1 << (SHIFT - 1))) >> SHIFT) + L["b"]
    assert np.abs(y).max() < I32
    return y


def lut(T, p, off, lo_bits, umax):
    u = np.clip(p + (off << Q), 0, umax)
    i, f = u >> lo_bits, u & ((1 << lo_bits) - 1)
    return T[i] + (((T[i + 1] - T[i]) * f) >> lo_bits)


def int_step(W, H, toks):
    """Batched mirror of i8gru_step: H list of (N, d) int64 states (updated in place), toks (N,) -> (N, vocab)."""
    d = W["d"]
    x = W["emb"][toks]
    for l, G in enumerate(W["layers"]):
        gi, gh = lin(G["wi"], x), lin(G["wh"], H[l])
        r = lut(SIG, gi[:, :d] + gh[:, :d], 8, 8, 65535)
        z = lut(SIG, gi[:, d:2 * d] + gh[:, d:2 * d], 8, 8, 65535)
        rh = r * gh[:, 2 * d:]
        assert np.abs(rh).max() < I32 and np.abs(gi[:, 2 * d:] + (rh >> Q)).max() < I32
        n = lut(TANH, gi[:, 2 * d:] + (rh >> Q), 4, 7, 32767)
        H[l] = n + ((z * (H[l] - n)) >> Q)
        assert np.abs(H[l]).max() < 2 ** 15
        x = H[l]
    return lin(W["head"], x)


def int_greedy(W, prompts, known):
    """Exact mirror of the main_qemu.c Demo B loop: feed prompt, greedy decode to '\\n' or GEN_MAX, hash every step."""
    N, d, M32 = len(prompts), W["d"], 0xFFFFFFFF
    fmap = np.array([t if t in known else ord(SH.PAD) for t in range(VOCAB)])
    seqs = [SH.encode(p) for p in prompts]
    H = [np.zeros((N, d), np.int64) for _ in W["layers"]]
    hsh = np.full(N, 2166136261, np.uint64)
    out = [[] for _ in range(N)]
    live = np.ones(N, bool)
    nxt = np.zeros(N, np.int64)
    t = 0
    while live.any():
        feed = np.zeros(N, np.int64)
        act = live.copy()
        last = np.zeros(N, bool)
        for i in np.nonzero(live)[0]:
            if t < len(seqs[i]):
                feed[i] = seqs[i][t]
                continue
            out[i].append(int(nxt[i]))
            if nxt[i] == ord(SH.EOS):
                act[i] = live[i] = False
                continue
            feed[i] = nxt[i]
            last[i] = len(out[i]) >= SH.GEN_MAX
        if not act.any():
            break
        lg = int_step(W, H, fmap[feed])
        u = lg.astype(np.int64) & M32
        h = hsh.copy()
        for k in range(VOCAB):  # vectorized xhash over the batch
            h = ((((h << np.uint64(5)) | (h >> np.uint64(27))) & np.uint64(M32)) ^ u[:, k].astype(np.uint64))
            h = (h + np.uint64(0x9E3779B9)) & np.uint64(M32)
        hsh = np.where(act, h, hsh)
        nxt = np.where(act, lg.argmax(-1), nxt)
        live &= ~last
        t += 1
    txt = [bytes(o).decode("ascii", "replace").rstrip(SH.EOS) for o in out]
    return txt, [int(v) for v in hsh]


def selftest_hash():
    v = np.array([3, -7, 2 ** 31 - 1, -2 ** 31, 0], np.int64)
    M32 = 0xFFFFFFFF
    h = np.full(1, 2166136261, np.uint64)
    for k in range(v.size):
        h = ((((h << np.uint64(5)) | (h >> np.uint64(27))) & np.uint64(M32)) ^ np.uint64(int(v[k]) & M32))
        h = (h + np.uint64(0x9E3779B9)) & np.uint64(M32)
    assert int(h[0]) == xhash(v), "vectorized hash != export_xrac_c.xhash"


# ---------------------------------------------------------------------------- C export
def write_tables(outdir):
    a = lambda v: ", ".join(str(int(x)) for x in v)
    with open(os.path.join(outdir, "int8_gru_tables.h"), "w") as f:
        f.write("/* generated by baseline_int8_gru.py -- do not edit */\n#ifndef INT8_GRU_TABLES_H\n#define INT8_GRU_TABLES_H\n"
                "#include <stdint.h>\n/* Q12 sigmoid at x = -8 + k/16 and tanh at x = -4 + k/32, k = 0..256 */\n"
                f"static const int16_t I8GRU_SIG[257] = {{{a(SIG)}}};\n"
                f"static const int16_t I8GRU_TANH[257] = {{{a(TANH)}}};\n#endif\n")


def write_header(W, path, alphabet):
    d, nm = W["d"], "gru"
    assert d % 4 == 0
    off = np.full(VOCAB, alphabet.index(ord(SH.PAD)) * d, np.int64)
    for r, t in enumerate(alphabet):
        off[t] = r * d
    out = [f"/* generated by baseline_int8_gru.py: INT8 GRU d={d} layers={len(W['layers'])} vocab={VOCAB} -- do not edit */\n"
           f"#ifndef GRU_WEIGHTS_H\n#define GRU_WEIGHTS_H\n#ifndef I8GRU_MAX_D\n#define I8GRU_MAX_D {d}\n#endif\n"
           f"#include \"int8_gru_infer.h\"\n#if I8GRU_MAX_D < {d}\n#error \"raise I8GRU_MAX_D\"\n#endif\n",
           carr("int8_t", f"{nm}_emb", W["emb"][alphabet], 32), carr("uint32_t", f"{nm}_emb_off", off, 16)]
    nbytes = {"int8_weights": 0, "emb": len(alphabet) * d, "int32_m_b": 0, "emb_off": VOCAB * 4}

    def L(p, Lw):
        out.append(carr("int8_t", f"{p}_w", Lw["w"], 32))
        out.append(carr("int32_t", f"{p}_m", Lw["m"], 16))
        out.append(carr("int32_t", f"{p}_b", Lw["b"], 16))
        nbytes["int8_weights"] += Lw["w"].size
        nbytes["int32_m_b"] += 8 * Lw["m"].size
        o, i = Lw["w"].shape
        return f"{{{p}_w, {p}_m, {p}_b, {i}, {o}}}"
    ls = [f"  {{{L(f'{nm}_l{l}_wi', G['wi'])}, {L(f'{nm}_l{l}_wh', G['wh'])}}}" for l, G in enumerate(W["layers"])]
    hd = L(f"{nm}_head", W["head"])
    out.append(f"static const i8gru_layer_t {nm}_layers[{len(ls)}] = {{\n" + ",\n".join(ls) + "\n};\n")
    out.append(f"static const i8gru_model_t {nm} = {{{d}, {VOCAB}, {len(ls)}, {nm}_emb, {nm}_emb_off, {nm}_layers, {hd}}};\n#endif\n")
    open(path, "w").write("".join(out))
    return nbytes


def load(outdir, d):
    m = GRULM(d)
    m.load_state_dict(torch.load(os.path.join(outdir, f"gru_d{d}.pt"), map_location="cpu", weights_only=True))
    return m.eval()


def int_eval(m, outdir, d):
    test, _ = SH.build_split()
    alphabet, prompts = SH.alphabet_and_prompts(test)
    W = export_int(m)
    t = time.time()
    preds, hashes = int_greedy(W, prompts, set(alphabet))
    golds = [j for _, j, _ in test]
    res = {"int_all": SH.metrics(preds[:SH.N_TEST], golds),
           "int_held_pairs": SH.metrics(preds[:SH.N_HELD_PAIR_TEST], golds[:SH.N_HELD_PAIR_TEST]),
           "int_seen_pairs": SH.metrics(preds[SH.N_HELD_PAIR_TEST:SH.N_TEST], golds[SH.N_HELD_PAIR_TEST:]),
           "int_eval_s": round(time.time() - t, 1),
           "demo": [{"prompt": p, "int_json": preds[SH.N_TEST + k]} for k, p in enumerate(SH.DEMO_PROMPTS)]}
    json.dump([{"i": i, "prompt": p, "hash": hashes[i], "json": preds[i]} for i, p in enumerate(prompts)],
              open(os.path.join(outdir, f"gru_d{d}_golden.json"), "w"))
    write_tables(outdir)
    res["bytes"] = write_header(W, os.path.join(outdir, f"gru_d{d}_weights.h"), alphabet)
    return res


def cmd_train(outdir, d, steps, B, lr, seed):
    os.makedirs(outdir, exist_ok=True)
    selftest_hash()
    test, keys = SH.build_split()
    gen = SH.train_stream(random.Random(seed), keys)
    torch.manual_seed(seed)
    m = GRULM(d)
    npar = sum(p.numel() for p in m.parameters())
    print(f"d={d} params {npar}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for it in range(steps):
        X, Mk = SH.batch(gen, B)
        for gp in opt.param_groups:
            gp["lr"] = SH.lr_at(it, steps, lr)
        lg = m(X[:, :-1])
        ce = F.cross_entropy(lg.reshape(-1, VOCAB), X[:, 1:].reshape(-1), reduction="none")
        loss = (ce * Mk.reshape(-1)).sum() / Mk.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % 100 == 0 or it == steps - 1:
            print(f"step {it} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    m.eval()
    torch.save(m.state_dict(), os.path.join(outdir, f"gru_d{d}.pt"))
    preds = SH.greedy_float(m, [p for p, _, _ in test])
    golds = [j for _, j, _ in test]
    res = {"d": d, "layers": LAYERS, "params": npar, "train_s": round(time.time() - t0, 1), "steps": steps, "B": B,
           "lr": lr, "qat_fakequant_all": SH.metrics(preds, golds),
           "qat_fakequant_held_pairs": SH.metrics(preds[:SH.N_HELD_PAIR_TEST], golds[:SH.N_HELD_PAIR_TEST])}
    res.update(int_eval(m, outdir, d))
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(os.path.join(outdir, f"gru_d{d}_train.json"), "w"), indent=1)


def cmd_check(outdir, log, d):
    gold = json.load(open(os.path.join(outdir, f"gru_d{d}_golden.json")))
    rows = {}
    for ln in open(log, errors="replace"):
        if ln.startswith("P "):
            _, i, h, *rest = ln.rstrip("\n").split(" ", 3)
            rows[int(i, 16)] = (int(h, 16), rest[0] if rest else "")
    assert len(rows) == len(gold), (len(rows), len(gold))
    hb = sum(rows[g["i"]][0] != g["hash"] for g in gold)
    jb = sum(rows[g["i"]][1] != g["json"] for g in gold)
    res = {"prompts": len(gold), "hash_mismatches": hb, "json_mismatches": jb}
    print(json.dumps(res))
    return hb + jb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--d", type=int, default=76)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a.args[0], a.d, a.steps, a.B, a.lr, a.seed)
    elif a.cmd == "check":
        sys.exit(1 if cmd_check(a.args[0], a.args[1], a.d) else 0)
    else:
        raise SystemExit(__doc__)
