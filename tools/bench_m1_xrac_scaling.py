#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Milestone 1 — XRAC ML credibility gate: width scaling (d = 192/384/512) vs real FP baselines.

Reuses the exact XRAC / M1 math of tools/bench_r5_m3_ablation.py (imported, not copied):
  XRAC   = fixR (16-level half-octave shift-leak, a in [0.25, 0.9961]) + fixA (CSD half-step L1 shift-norm)
           + fixC (2-term CSD projection scales) + ternary weights + ReLU/clip + pow2 output gate. 0 multiplies.
  XRAC10 = XRAC with k_max = 10 leak levels (a up to 1 - 2^-10 = 0.99902), still 0 multiplies (recall only).
  M1     = ternary STE projections (fp absmean scale) + fp sigmoid recurrence + RMSNorm + SiLU.
  FPGRU  = M1 with full fp32 projections (no ternary quantization).
  FPTF   = pre-norm causal Transformer (RoPE + SwiGLU + RMSNorm), L = 4, SwiGLU hidden ~4d/3 -> param-matched.

  --self-test                          scan, int32 parity d=192/384/512, BPE roundtrip, param match, causality
  --prep-bpe                           train BPE-4096 on text8[0..2M], encode splits -> $M1_BPE
  --time N --fam F --d D [--task T]    time N warmed steps
  --run --fam F --task byte|bpe|recall --d D --seed S --steps N   one run -> JSON in --outdir
  --report                             aggregate JSONs -> markdown tables + PASS/KILL gates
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
import bench_r5_m3_ablation as R5  # noqa: E402  (sets torch threads from OMP_NUM_THREADS)

LN2 = math.log(2.0)
FRAC = R5.FRAC
BPE_DIR = os.environ.get("M1_BPE", "/tmp/m1_bpe")
GOLDEN = "/tmp/m1_xrac_golden"
FAMS = ["FPGRU", "FPTF", "M1", "XRAC"]
SPLITS = {"byte": {"train": (0, 20_000_000), "val": (90_000_000, 90_100_000), "test": (95_000_000, 95_100_000)},
          "bpe": {"train": (0, 20_000_000), "val": (90_000_000, 90_200_000), "test": (95_000_000, 95_200_000)}}
BPE_TRAIN = (0, 2_000_000)


# ============================================================================ families
_qweight = R5.TLinear.qweight


def _qweight_fp(self):  # FPGRU: same module, quantization switched off
    return self.weight if self.cfg.get("fpw") else _qweight(self)


R5.TLinear.qweight = _qweight_fp


def set_kmax(kmax):
    """fixR leak table with k up to kmax (kmax=8 is the R5 table). Module-global: one value per process."""
    R5.REC_LV = sorted([(2.0 ** -k, k, 0) for k in range(1, kmax + 1)] +
                       [(0.75 * 2.0 ** -k, k + 1, k + 2) for k in range(kmax)], reverse=True)
    mid = [math.sqrt(R5.REC_LV[i][0] * R5.REC_LV[i + 1][0]) for i in range(len(R5.REC_LV) - 1)]
    R5.REC_THR = [math.log((1 - m) / m) for m in mid]


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


class TBlock(nn.Module):
    def __init__(self, d, hid):
        super().__init__()
        self.nh = max(1, d // 64)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.w1, self.w3, self.w2 = nn.Linear(d, hid, bias=False), nn.Linear(d, hid, bias=False), nn.Linear(hid, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.nh, D // self.nh).transpose(1, 3).unbind(2)

        def rope(z):
            z1, z2 = z[..., ::2], z[..., 1::2]
            return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], -1).flatten(-2)

        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class TF(nn.Module):
    def __init__(self, d, layers=4, vocab=256):
        super().__init__()
        self.cfg = {"rec": "tf"}
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        hid = round((4 * d + 1) / 3)  # MLGRU block = 8d^2 + 3d params; TF block = 4d^2 + 3d*hid + 2d
        self.blocks = nn.ModuleList([TBlock(d, hid) for _ in range(layers)])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.hd = d // self.blocks[0].nh

    def forward(self, x):
        T = x.shape[1]
        inv = 10000.0 ** (-torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd)
        ang = torch.arange(T, dtype=torch.float32)[:, None] * inv[None]
        cos, sin = ang.cos(), ang.sin()
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, cos, sin)
        return self.head(self.nf(h))


def fam_cfg(fam):
    if fam in ("XRAC", "XRAC10"):
        return R5.arm_cfg("XRAC")
    if fam == "M1":
        return R5.arm_cfg("M1")
    if fam == "FPGRU":
        return dict(R5.arm_cfg("M1"), fpw=True)
    raise ValueError(fam)


def build(fam, d, seed, vocab=256):
    set_kmax(10 if fam == "XRAC10" else 8)
    torch.manual_seed(seed)
    return TF(d, vocab=vocab) if fam == "FPTF" else R5.LM(fam_cfg(fam), d=d, vocab=vocab)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def lr_for(fam):
    return 1e-3 if fam == "FPTF" else 2e-3  # R5 recipe for the MLGRUs; standard small-Transformer lr


# ============================================================================ data
def load_split(task, split):
    if task == "byte":
        return R5.text8(*SPLITS["byte"][split])
    return np.load(f"{BPE_DIR}/{split}.npy")


def bpe_bytes_table():
    return np.load(f"{BPE_DIR}/tok_bytes.npy")


def prep_bpe():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    os.makedirs(BPE_DIR, exist_ok=True)

    def chunks(lo, hi, size=1 << 20):  # split right before a space: ByteLevel pre-tokenization is unaffected
        s = R5.text8(lo, hi).tobytes().decode("ascii")
        out, i = [], 0
        while i < len(s):
            j = min(len(s), i + size)
            if j < len(s):
                j = s.rindex(" ", i + 1, j + 1)
            out.append(s[i:j])
            i = j
        return out

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(chunks(*BPE_TRAIN, size=1 << 16),
                            trainers.BpeTrainer(vocab_size=4096, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                show_progress=False))
    assert tok.get_vocab_size() == 4096, tok.get_vocab_size()
    tok.save(f"{BPE_DIR}/tokenizer.json")
    nb = np.array([len(tok.decode([i]).encode("utf-8")) for i in range(4096)], dtype=np.int64)
    np.save(f"{BPE_DIR}/tok_bytes.npy", nb)
    info = {}
    for split, (lo, hi) in SPLITS["bpe"].items():
        ch = chunks(lo, hi)
        ids = np.concatenate([np.array(e.ids, dtype=np.uint16) for e in tok.encode_batch(ch)])
        ok = "".join(ch) == tok.decode(ids.tolist()) and int(nb[ids].sum()) == hi - lo
        assert ok, f"BPE roundtrip failed on {split}"
        np.save(f"{BPE_DIR}/{split}.npy", ids)
        info[split] = {"bytes": hi - lo, "tokens": int(len(ids)), "bytes_per_tok": round((hi - lo) / len(ids), 4),
                       "roundtrip": ok}
    json.dump(info, open(f"{BPE_DIR}/info.json", "w"), indent=1)
    print(json.dumps(info))


# recall: [filler][KEY k v][lag filler][QRY k] -> predict v at the last position (R5 token layout)
def recall_batch(rng, n, lag):
    L = lag + 6
    seq = rng.integers(R5.FILL0, R5.FILL0 + 26, size=(n, L))
    p0 = L - 2 - lag - 3
    keys = rng.integers(0, R5.NKEY, size=n) + R5.KEYS0
    vals = rng.integers(0, R5.NVAL, size=n) + R5.VALS0
    seq[:, p0], seq[:, p0 + 1], seq[:, p0 + 2] = R5.KEY, keys, vals
    seq[:, L - 2], seq[:, L - 1] = R5.QRY, keys
    return seq, vals


RLAGS = (32, 128, 256, 512, 1024)
RCURR = os.environ.get("M1_RCURR", "lin")  # recall lag curriculum: lin | geo


# ============================================================================ train / eval
def train(m, fam, task, steps, seed, B, T, log=200, max_steps=None):
    rng = np.random.default_rng(seed)
    lr = lr_for(fam)
    wu = min(100, steps // 10)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    tr = None if task == "recall" else load_split(task, "train")
    V = m.head.weight.shape[0]
    t0 = time.time()
    for it in range(steps if max_steps is None else max_steps):
        if it == 2 and max_steps is not None:
            t0 = time.time()  # --time: exclude 2 warm-up steps
        p = min(1.0, (it - wu) / max(1, steps - wu))
        cur = 1e-5 + (lr - 1e-5) * (it / wu if it < wu else 0.5 * (1 + math.cos(math.pi * p)))
        for gp in opt.param_groups:
            gp["lr"] = cur
        if task == "recall":
            fr = min(1.0, it / ((0.7 if RCURR == "geo" else 0.6) * steps))
            # lin: max lag 8 -> 1024 linearly by 60% of steps; geo: 8 * 128^fr, dwells on short lags (R6-like ramp)
            hi = int(8 * (max(RLAGS) / 8) ** fr) if RCURR == "geo" else int(8 + (max(RLAGS) - 8) * fr)
            s, t = recall_batch(rng, B, int(rng.integers(8, hi + 1)))
            x, y = torch.from_numpy(s.astype(np.int64)), torch.from_numpy(t.astype(np.int64))
            loss = F.cross_entropy(m(x)[:, -1], y)
        else:
            ix = rng.integers(0, len(tr) - T - 1, size=B)
            xb = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in ix]).astype(np.int64))
            loss = F.cross_entropy(m(xb[:, :-1]).reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % log == 0 or it == steps - 1:
            print(f"  [{fam} {task} d{m.emb.weight.shape[1]}] step {it} loss {loss.item():.4f} {time.time() - t0:.0f}s",
                  flush=True)
    n = (steps if max_steps is None else max_steps) - (2 if max_steps is not None else 0)
    return time.time() - t0, n


def windows(v, T):
    n = (len(v) - 1) // T
    X = v[: n * T].reshape(n, T).astype(np.int64)
    Y = v[1: n * T + 1].reshape(n, T).astype(np.int64)
    return X, Y


@torch.no_grad()
def eval_lm(m, v, T, nbytes=None, bs=32):
    """-> (raw BPB, token PPL). Bytes = sum of target-token byte lengths (= #targets for byte task)."""
    X, Y = windows(v, T)
    V = m.head.weight.shape[0]
    nats = 0.0
    for s in range(0, len(X), bs):
        nats += F.cross_entropy(m(torch.from_numpy(X[s:s + bs])).reshape(-1, V),
                                torch.from_numpy(Y[s:s + bs]).reshape(-1), reduction="sum").item()
    nb = Y.size if nbytes is None else int(nbytes[Y].sum())
    return nats / LN2 / nb, math.exp(nats / Y.size)


@torch.no_grad()
def eval_recall(m, n=512, seed=123, bs=64):
    rng = np.random.default_rng(seed)
    out = {}
    for lag in RLAGS:
        s, t = recall_batch(rng, n, lag)
        pred = np.concatenate([m(torch.from_numpy(s[i:i + bs].astype(np.int64)))[:, -1].argmax(-1).numpy()
                               for i in range(0, n, bs)])
        out[f"lag{lag}"] = round(float((pred == t).mean()), 4)
    return out


class RecOps(R5.IntOps):
    """IntOps that also records every range-checked intermediate (golden vectors for RTL co-sim)."""

    def __init__(self):
        super().__init__()
        self.rec = []

    def chk(self, x):
        self.rec.append(np.asarray(x).copy())
        return super().chk(x)


@torch.no_grad()
def int_eval(m, v, T, nbytes=None, bs=16):
    """Pure-integer forward (+ - >> << compare select only) vs STE sim on the same windows."""
    X, Y = windows(v, T)
    ops, W = R5.IntOps(), R5.export_int(m)
    bits_i = bits_s = 0.0
    agree = 0
    try:
        for s in range(0, len(X), bs):
            lg_int = ops.chk(R5.int_forward(W, m.cfg, X[s:s + bs], ops))
            lg = lg_int.astype(np.float64) / 2 ** FRAC  # float only for scoring
            sim = m(torch.from_numpy(X[s:s + bs])).double().numpy()
            bits_i += R5.nll_bits(lg, Y[s:s + bs])
            bits_s += R5.nll_bits(sim, Y[s:s + bs])
            agree += int((sim.argmax(-1) == lg.argmax(-1)).sum())
    except AssertionError as e:  # IntOps.tern asserts |x| < 2^31
        return {"int32_ok": False, "error": f"int32 overflow: {e}", "int_max_abs": ops.maxabs}
    nb = Y.size if nbytes is None else int(nbytes[Y].sum())
    bi, bsim = bits_i / nb, bits_s / nb
    return {"int_bpb": round(bi, 5), "sim_bpb": round(bsim, 5), "int_minus_sim": round(bi - bsim, 6),
            "int_argmax_agree": round(agree / Y.size, 5), "int_max_abs": int(ops.maxabs),
            "int_pct_2p31": round(100 * ops.maxabs / 2 ** 31, 4), "int32_ok": ops.maxabs < 2 ** 31}


@torch.no_grad()
def save_golden(m, path, d, ntok=1000):
    os.makedirs(GOLDEN, exist_ok=True)
    v = R5.text8(95_000_000, 95_000_000 + ntok)
    X = v.reshape(1, ntok).astype(np.int64)
    ops, W = RecOps(), R5.export_int(m)
    lg = R5.int_forward(W, m.cfg, X, ops)
    arrs = {"tokens": X.astype(np.int32), "logits_q16": lg.astype(np.int64)}
    for i, a in enumerate(ops.rec):
        assert np.abs(a).max() < 2 ** 31
        arrs[f"act{i:03d}"] = a.astype(np.int32)
    np.savez_compressed(f"{GOLDEN}/golden_int32_d{d}.npz", **arrs)
    wt = {"emb_q16": W["emb"].astype(np.int32), "nf_csd": np.stack(W["nf"]).astype(np.int8),
          "head_tern": (W["head"]["P"] - W["head"]["N"]).astype(np.int8), "head_sc": np.array(W["head"]["sc"])}
    for li, Bk in enumerate(W["blocks"]):
        wt[f"b{li}_n1_csd"], wt[f"b{li}_n2_csd"] = np.stack(Bk["n1"]).astype(np.int8), np.stack(Bk["n2"]).astype(np.int8)
        for k in ("wf", "wc", "wg", "wo", "w1", "w2"):
            wt[f"b{li}_{k}_tern"] = (Bk[k]["P"] - Bk[k]["N"]).astype(np.int8)  # (in, out)
            wt[f"b{li}_{k}_sc"] = np.array(Bk[k]["sc"])  # CSD (e1, s, e2): y*(2^e1 + s*2^e2)
            if Bk[k]["b"] is not None:
                wt[f"b{li}_{k}_bias_q16"] = Bk[k]["b"].astype(np.int32)
    np.savez_compressed(f"{GOLDEN}/xrac_int_weights_d{d}.npz", **wt)
    torch.save(m.state_dict(), f"{GOLDEN}/xrac_byte_d{d}.pt")
    json.dump({"d": d, "layers": len(W["blocks"]), "vocab": 256, "frac_bits": FRAC, "ntok": ntok,
               "input": "text8[95,000,000 : 95,001,000] (test split)", "source_ckpt": path,
               "acts": "actNNN = every IntOps.chk() value in int_forward call order (bench_r5_m3_ablation.int_forward): "
                       "emb; per block: n1 norm out, wf/wc/wg ternary sums, scan state h_t (one (1,d) tensor per t), "
                       "wo sum, residual, n2 norm out, w1 sum, w2 sum, residual; then nf norm out, head ternary sum. "
                       "logits_q16 = final head output after CSD scale (Q16)",
               "n_acts": len(ops.rec), "max_abs": int(ops.maxabs)}, open(f"{GOLDEN}/README.json", "w"), indent=1)
    print(f"golden vectors -> {GOLDEN} ({len(ops.rec)} tensors, max|int| {ops.maxabs})", flush=True)


# ============================================================================ run
def run_one(fam, task, d, seed, steps, B, T, outdir):
    os.makedirs(outdir, exist_ok=True)
    out = f"{outdir}/{fam}_{task}_d{d}_s{seed}.json"
    V = 4096 if task == "bpe" else 256
    m = build(fam, d, seed, vocab=V)
    r = {"fam": fam, "task": task, "d": d, "seed": seed, "steps": steps, "B": B, "T": T, "params": nparams(m),
         "lr": lr_for(fam), "threads": torch.get_num_threads()}
    dt, _ = train(m, fam, task, steps, seed, B, T, log=max(100, steps // 8))
    r["train_s"] = round(dt, 1)
    if task == "recall":
        r["recall"], r["curriculum"] = eval_recall(m), RCURR
    else:
        nb = bpe_bytes_table() if task == "bpe" else None
        for split in ("val", "test"):
            b, ppl = eval_lm(m, load_split(task, split), T, nb)
            r[f"{split}_bpb"], r[f"{split}_ppl"] = round(b, 5), round(ppl, 4)
        trs = load_split(task, "train")[: (100_000 if task == "byte" else 25_000) + 1]
        r["train_sample_bpb"] = round(eval_lm(m, trs, T, nb)[0], 5)
        if fam == "XRAC":
            t0 = time.time()
            r["int"] = int_eval(m, load_split(task, "test"), T, nb)
            r["int"]["eval_s"] = round(time.time() - t0, 1)
            if task == "byte" and d == 192 and seed == 0:
                save_golden(m, out.replace(".json", ".pt"), d)
    torch.save(m.state_dict(), out.replace(".json", ".pt"))
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r), flush=True)


# ============================================================================ report
def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan")), len(xs)


def fmt(m, s, n):
    return "—" if m is None else (f"{m:.4f} ± {s:.4f} (n={n})" if n > 1 else f"{m:.4f} (n=1)")


def report(outdir):
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{outdir}/*.json"))]
    get = lambda fam, task, d, key: [r.get(key) for r in R if (r["fam"], r["task"], r["d"]) == (fam, task, d)]
    gates = {}
    for task in ("byte", "bpe"):
        ds = sorted({r["d"] for r in R if r["task"] == task})
        if not ds:
            continue
        print(f"\n### {task} — val / test raw BPB (mean ± seed-σ, ddof=1)\n")
        print("| d | family | params | steps | val BPB | test BPB | train-sample BPB |" + (" test PPL |" if task == "bpe" else ""))
        print("|---|---|---|---|---|---|---|" + ("---|" if task == "bpe" else ""))
        for d in ds:
            for fam in FAMS:
                p = get(fam, task, d, "params")
                if not p:
                    continue
                st = get(fam, task, d, "steps")[0]
                row = f"| {d} | {fam} | {p[0]:,} | {st} | {fmt(*ms(get(fam, task, d, 'val_bpb')))} | " \
                      f"{fmt(*ms(get(fam, task, d, 'test_bpb')))} | {ms(get(fam, task, d, 'train_sample_bpb'))[0]:.4f} |"
                if task == "bpe":
                    row += f" {fmt(*ms(get(fam, task, d, 'test_ppl')))} |"
                print(row)
        print(f"\n### {task} — XRAC deltas (Δ of means; σ_pool = sqrt((σ_XRAC² + σ_ref²)/2))\n")
        print("| d | split | XRAC − M1 (σ_pool) | XRAC − FPGRU (σ_pool) | XRAC − FPTF (σ_pool) |" +
              (" PPL XRAC/FPGRU − 1 |" if task == "bpe" else ""))
        print("|---|---|---|---|---|" + ("---|" if task == "bpe" else ""))
        for d in ds:
            for split in ("val", "test"):
                mx, sx, _ = ms(get("XRAC", task, d, f"{split}_bpb"))
                cells = []
                for ref in ("M1", "FPGRU", "FPTF"):
                    mr, sr, _ = ms(get(ref, task, d, f"{split}_bpb"))
                    if mx is None or mr is None:
                        cells.append("—")
                        continue
                    sp = math.sqrt(((sx if sx == sx else 0) ** 2 + (sr if sr == sr else 0) ** 2) / 2)
                    cells.append(f"{mx - mr:+.4f} ({sp:.4f})")
                    gates[(task, d, split, ref)] = (mx - mr, sp)
                row = f"| {d} | {split} | " + " | ".join(cells) + " |"
                if task == "bpe":
                    px, pf = ms(get("XRAC", task, d, f"{split}_ppl"))[0], ms(get("FPGRU", task, d, f"{split}_ppl"))[0]
                    row += f" {(px / pf - 1) * 100:+.2f}% |" if px and pf else " — |"
                    if px and pf:
                        gates[(task, d, split, "ppl")] = (px / pf - 1, 0)
                print(row)
    ints = [r for r in R if r["fam"] == "XRAC" and "int" in r]
    if ints:
        print("\n### Part C — pure-integer forward on XRAC checkpoints (test split)\n")
        print("| task | d | seed | int BPB | STE-sim BPB | int − sim | argmax agree | max abs int | % of 2^31 | int32 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(ints, key=lambda r: (r["task"], r["d"], r["seed"])):
            i = r["int"]
            if not i.get("int32_ok", False) and "int_bpb" not in i:
                print(f"| {r['task']} | {r['d']} | {r['seed']} | FAIL: {i.get('error')} |||||||")
                continue
            print(f"| {r['task']} | {r['d']} | {r['seed']} | {i['int_bpb']:.5f} | {i['sim_bpb']:.5f} | "
                  f"{i['int_minus_sim']:+.6f} | {100 * i['int_argmax_agree']:.3f}% | {i['int_max_abs']:,} | "
                  f"{i['int_pct_2p31']:.3f}% | {'ok' if i['int32_ok'] else 'OVERFLOW'} |")
    rec = [r for r in R if r["task"] == "recall"]
    if rec:
        print("\n### Part D — associative recall (n = 512 held-out queries per lag)\n")
        print("| family | d | seed | steps | " + " | ".join(f"lag {lg}" for lg in RLAGS) + " |")
        print("|---|---|---|---|" + "---|" * len(RLAGS))
        for r in sorted(rec, key=lambda r: (r["fam"], r["seed"])):
            print(f"| {r['fam']} | {r['d']} | {r['seed']} | {r['steps']} | " +
                  " | ".join(f"{100 * r['recall'][f'lag{lg}']:.1f}%" for lg in RLAGS) + " |")
    # gates
    print("\n### Gates (computed on val BPB unless noted)\n")
    g1 = [(k, v) for k, v in gates.items() if k[3] == "M1" and k[2] == "val"]
    for k, (dm, sp) in g1:
        print(f"- G1 {k[0]} d={k[1]}: XRAC − M1 = {dm:+.4f} vs bound max(0.01, σ_pool={sp:.4f}) -> "
              f"{'PASS' if dm <= max(0.01, sp) else 'FAIL'}")
    gaps = [gates[k][0] for k in sorted(gates) if k[0] == "byte" and k[2] == "val" and k[3] == "FPGRU"]
    if gaps:
        mono = len(gaps) >= 3 and all(b > a for a, b in zip(gaps, gaps[1:]))
        print(f"- G2 byte XRAC − FPGRU by d: {[round(g, 4) for g in gaps]} -> monotone widening: {mono}; "
              f"max {max(gaps):+.4f} ≤ 0.10: {max(gaps) <= 0.10}")
    for k, v in gates.items():
        if k[3] == "ppl" and k[2] == "val":
            print(f"- G2 bpe d={k[1]}: PPL XRAC/FPGRU − 1 = {100 * v[0]:+.2f}% ≤ 10%: {v[0] <= 0.10}")
    for r in ints:
        if r["d"] == 512:
            i = r["int"]
            print(f"- G3 {r['task']} d=512 s{r['seed']}: |int − sim| = {abs(i.get('int_minus_sim', 9)):.6f} < 0.002: "
                  f"{abs(i.get('int_minus_sim', 9)) < 0.002}; max|int| {i.get('int_pct_2p31', 100):.3f}% of 2^31 < 25%: "
                  f"{i.get('int_pct_2p31', 100) < 25}")
    for r in rec:
        if r["fam"].startswith("XRAC"):
            print(f"- G4 {r['fam']} s{r['seed']}: lag-1024 = {100 * r['recall']['lag1024']:.1f}% ≥ 95%: "
                  f"{r['recall']['lag1024'] >= 0.95}")


# ============================================================================ self test
def self_test():
    rng = np.random.default_rng(0)
    # 1. chunked closed-form scan == sequential recurrence
    a = torch.from_numpy(rng.uniform(0.25, 1, (3, 70, 5)).astype(np.float32))
    b = torch.from_numpy(rng.standard_normal((3, 70, 5)).astype(np.float32))
    h, ref = np.zeros((3, 5)), []
    for t in range(70):
        h = a[:, t].numpy() * h + b[:, t].numpy()
        ref.append(h)
    assert np.allclose(R5.scan(a, b).numpy(), np.stack(ref, 1), atol=1e-4), "scan != sequential"
    print("ok  1 chunked scan == sequential recurrence (T=70, 5 chunks)")

    # 2. pure-int32 forward == STE sim at d = 192 / 384 / 512 (+ XRAC10 at 192)
    v = R5.text8(90_000_000, 90_000_000 + 8 * 128 + 1)
    Xn, Y = v[:-1].reshape(8, 128).astype(np.int64), v[1:].reshape(8, 128)
    for fam, d in (("XRAC", 192), ("XRAC", 384), ("XRAC", 512), ("XRAC10", 192)):
        mm = build(fam, d, 1)
        with torch.no_grad():
            sim = mm(torch.from_numpy(Xn)).double().numpy()
        ops = R5.IntOps()
        lg = ops.chk(R5.int_forward(R5.export_int(mm), mm.cfg, Xn, ops)) / 2 ** FRAC
        bi, bs = R5.nll_bits(lg, Y) / Y.size, R5.nll_bits(sim, Y) / Y.size
        ag = float((lg.argmax(-1) == sim.argmax(-1)).mean())
        assert abs(bi - bs) < 0.002 and ops.maxabs < 2 ** 31, (fam, d, bi, bs)
        print(f"ok  2 {fam} d={d} int32 forward == STE sim: |ΔBPB| {abs(bi - bs):.6f} < 0.002, argmax {ag:.4f}, "
              f"max|int| {ops.maxabs} ({100 * ops.maxabs / 2 ** 31:.3f}% of 2^31), levels {len(R5.REC_LV)}")
    set_kmax(8)

    # 3. BPE-4096 roundtrip (prep_bpe asserts decode(encode(x)) == x and byte totals on every split)
    info = json.load(open(f"{BPE_DIR}/info.json"))
    nb = bpe_bytes_table()
    for split, (lo, hi) in SPLITS["bpe"].items():
        ids = load_split("bpe", split)
        assert info[split]["roundtrip"] and int(nb[ids].sum()) == hi - lo and ids.max() < 4096
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{BPE_DIR}/tokenizer.json")
    s = R5.text8(95_000_000, 95_010_000).tobytes().decode()
    assert tk.decode(tk.encode(s).ids) == s
    print(f"ok  3 BPE-4096 roundtrip exact on train/val/test: {info}")

    # 4. parameter matching across the 4 families (each width, both vocabs)
    for V in (256, 4096):
        for d in (192, 384, 512):
            p = {f: nparams(build(f, d, 0, V)) for f in FAMS}
            assert p["M1"] == p["XRAC"] == p["FPGRU"] and abs(p["FPTF"] / p["M1"] - 1) < 0.005, p
            print(f"ok  4 params V={V} d={d}: {p} (FPTF/M1 − 1 = {100 * (p['FPTF'] / p['M1'] - 1):+.3f}%)")

    # 5. zero future leakage: perturb position 40 -> positions < 40 unchanged
    X = torch.from_numpy(rng.integers(97, 123, (2, 64)))
    X2 = X.clone()
    X2[:, 40] = (X2[:, 40] - 97 + 5) % 26 + 97
    for fam in FAMS:
        mm = build(fam, 192, 0)
        with torch.no_grad():
            o1, o2 = mm(X), mm(X2)
        past, fut = (o1[:, :40] - o2[:, :40]).abs().max().item(), (o1[:, 40:] - o2[:, 40:]).abs().max().item()
        assert past < 1e-4 and fut > 1e-3, (fam, past, fut)
        print(f"ok  5 {fam}: no future leakage (max|Δ| past {past:.2e}, future {fut:.2e})")
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--prep-bpe", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--fam", default="XRAC")
    ap.add_argument("--task", default="byte")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--outdir", default=os.path.expanduser("~/m1/out"))
    a = ap.parse_args()
    if a.prep_bpe:
        prep_bpe()
    if a.self_test:
        self_test()
    if a.time:
        m = build(a.fam, a.d, 0, 4096 if a.task == "bpe" else 256)
        dt, n = train(m, a.fam, a.task, a.steps, 0, a.B, a.T, log=10 ** 9, max_steps=a.time + 2)
        print(json.dumps({"fam": a.fam, "d": a.d, "task": a.task, "B": a.B, "params": nparams(m),
                          "threads": torch.get_num_threads(), "s_per_step": round(dt / n, 3)}), flush=True)
    if a.run:
        run_one(a.fam, a.task, a.d, a.seed, a.steps, a.B, a.T, a.outdir)
    if a.report:
        report(a.outdir)


if __name__ == "__main__":
    sys.exit(main())
