#!/usr/bin/env python3
"""Round 5 Bet D: hierarchical subword patching (global backbone once per P subwords + tiny causal local decoder).

Arms (identical BPE-4096 tokenizer, data order, vocab head Linear(384, V)):
  dense   P=1 causal Transformer over every subword
  patch4  global backbone over T/4 patch vectors + 2-layer d192 local decoder
  patch8  same with P=8
  local8  local decoder only (g_m = 0), P=8 window

Metric: BPB = sum CE nats / ln 2 / raw bytes of the split. Every split token is predicted exactly once
(windows of T tokens, each window starts from a BOS input), so all arms are scored on identical bytes.

Usage:
  python3 bench_r5_hierarchical_patch.py --self-test
  python3 bench_r5_hierarchical_patch.py --prep              # text8 -> BPE-4096 -> token caches
  python3 bench_r5_hierarchical_patch.py --calibrate
  python3 bench_r5_hierarchical_patch.py --train ARM --wall SEC [--eq-tokens N] [--tag NAME]
  python3 bench_r5_hierarchical_patch.py --decode            # batch-1 KV-cached decode at L=4096
"""
import argparse, hashlib, heapq, json, math, os, re, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.environ.get("R5D_OUT", "/tmp/r5d")
TEXT8 = os.environ.get("TEXT8", "/tmp/text8")
V_BPE = 4096
CHUNK_RE = re.compile(rb" ?[^ ]+| +")

# ---------------------------------------------------------------- byte-level BPE

def bpe_train(data: bytes, vocab: int):
    """Byte-level BPE over ' ?word' chunks; incremental pair counts + lazy max-heap. Deterministic tie-break."""
    freq = defaultdict(int)
    for c in CHUNK_RE.findall(data):
        freq[c] += 1
    seqs = [list(w) for w in freq]
    cnts = list(freq.values())
    pc = defaultdict(int)
    where = defaultdict(set)
    for i, s in enumerate(seqs):
        for a, b in zip(s, s[1:]):
            pc[(a, b)] += cnts[i]
            where[(a, b)].add(i)
    heap = [(-c, p) for p, c in pc.items()]
    heapq.heapify(heap)
    merges = []
    nxt = 256
    while nxt < vocab and heap:
        c, p = heapq.heappop(heap)
        if -c != pc.get(p, 0) or -c <= 0:
            continue
        merges.append(p)
        touched = set()
        for i in list(where[p]):
            s, n = seqs[i], cnts[i]
            for a, b in zip(s, s[1:]):
                pc[(a, b)] -= n
                touched.add((a, b))
            out, k = [], 0
            while k < len(s):
                if k + 1 < len(s) and s[k] == p[0] and s[k + 1] == p[1]:
                    out.append(nxt); k += 2
                else:
                    out.append(s[k]); k += 1
            seqs[i] = out
            for a, b in zip(out, out[1:]):
                pc[(a, b)] += n
                where[(a, b)].add(i)
                touched.add((a, b))
        del where[p]
        pc.pop(p, None)
        for q in touched:
            if pc.get(q, 0) > 0:
                heapq.heappush(heap, (-pc[q], q))
        nxt += 1
    return merges


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.cache = {}
        self.toklen = np.array([len(v) for v in self.vocab], dtype=np.int64)

    def _chunk(self, c):
        s = list(c)
        while len(s) > 1:
            best = min(((self.rank.get((a, b), 1 << 30), k) for k, (a, b) in enumerate(zip(s, s[1:]))))
            if best[0] == 1 << 30:
                break
            a, b = self.merges[best[0]]
            new = 256 + best[0]
            out, k = [], 0
            while k < len(s):
                if k + 1 < len(s) and s[k] == a and s[k + 1] == b:
                    out.append(new); k += 2
                else:
                    out.append(s[k]); k += 1
            s = out
        return s

    def encode(self, data: bytes):
        out = []
        for c in CHUNK_RE.findall(data):
            t = self.cache.get(c)
            if t is None:
                t = self.cache[c] = self._chunk(c)
            out.extend(t)
        return np.array(out, dtype=np.int16 if len(self.vocab) <= 32767 else np.int32)

    def decode(self, ids):
        return b"".join(self.vocab[int(i)] for i in ids)


# ---------------------------------------------------------------- model

def rope_tables(dh, maxpos):
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh))
    f = torch.outer(torch.arange(maxpos).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


TM = None  # timing dict when decode-profiling, else None


def tick(tag, t0):
    if TM is not None:
        TM[tag] = TM.get(tag, 0.0) + time.perf_counter() - t0


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class Block(nn.Module):
    def __init__(self, d, h, mlp):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w12 = nn.Linear(d, 2 * mlp, bias=False)
        self.w3 = nn.Linear(mlp, d, bias=False)

    def forward(self, x, cos, sin, cache, pos0, tag):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        c, s = cos[pos0:pos0 + T], sin[pos0:pos0 + T]
        q, k = apply_rope(q, c, s), apply_rope(k, c, s)
        t0 = time.perf_counter()
        if cache is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            K, Vc = cache
            K[:, :, pos0:pos0 + T] = k
            Vc[:, :, pos0:pos0 + T] = v
            if T == 1:
                a = F.scaled_dot_product_attention(q, K[:, :, :pos0 + 1], Vc[:, :, :pos0 + 1])
            else:
                assert pos0 == 0, "multi-token cache fill only from position 0"
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        tick(tag + "_attn", t0)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        g1, g2 = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(g1) * g2)


class Stack(nn.Module):
    def __init__(self, n, d, h, mlp, maxpos, tag):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, h, mlp) for _ in range(n))
        self.norm = RMSNorm(d)
        self.h, self.dh, self.tag = h, d // h, tag
        cos, sin = rope_tables(d // h, maxpos)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, caches=None, pos0=0):
        for i, b in enumerate(self.blocks):
            x = b(x, self.cos, self.sin, None if caches is None else caches[i], pos0, self.tag)
        return self.norm(x)

    def new_cache(self, maxlen):
        return [(torch.zeros(1, self.h, maxlen, self.dh), torch.zeros(1, self.h, maxlen, self.dh)) for _ in self.blocks]


def init_weights(m):
    for n, p in m.named_parameters():
        if p.dim() >= 2:
            nn.init.normal_(p, std=0.02)
        if n.endswith(".o.weight") or n.endswith(".w3.weight"):
            nn.init.normal_(p, std=0.02 / math.sqrt(2 * 8))


CFG = dict(V=V_BPE, dg=384, Lg=8, hg=6, mg=1024, dl=192, Ll=2, hl=4, ml=512, maxpos=8192)


class Dense(nn.Module):
    P = 1

    def __init__(self, cfg):
        super().__init__()
        self.V = cfg["V"]
        self.emb = nn.Embedding(cfg["V"] + 1, cfg["dg"])  # +1 = BOS (input only)
        self.stack = Stack(cfg["Lg"], cfg["dg"], cfg["hg"], cfg["mg"], cfg["maxpos"], "g")
        self.head = nn.Linear(cfg["dg"], cfg["V"], bias=False)
        init_weights(self)

    def forward(self, z, y):
        return self.head(self.stack(self.emb(z)))

    # ---- batch-1 decode: start(ctx) -> logits(st) -> push(st, tok) -> logits ...
    def start(self, ctx, maxlen):
        st = {"c": self.stack.new_cache(maxlen)}
        z = torch.tensor([[self.V] + list(ctx)])
        st["h"] = self.stack(self.emb(z), st["c"], 0)[:, -1:]
        st["pos"] = z.shape[1]
        return st

    def logits(self, st):
        t0 = time.perf_counter()
        out = self.head(st["h"])[0, 0]
        tick("head", t0)
        return out

    def push(self, st, tok):
        t0 = time.perf_counter()
        st["h"] = self.stack(self.emb(torch.tensor([[tok]])), st["c"], st["pos"])
        st["pos"] += 1
        tick("global", t0)


class Patch(nn.Module):
    def __init__(self, cfg, P, use_global=True):
        super().__init__()
        self.P, self.V, self.glob_on = P, cfg["V"], use_global
        dg, dl = cfg["dg"], cfg["dl"]
        self.dg, self.dl = dg, dl
        if use_global:
            self.emb_g = nn.Embedding(cfg["V"], dg)
            self.enc = nn.Linear(P * dg, dg, bias=False)  # == sum_j W_j emb(x_j) over the completed patch
            self.start_vec = nn.Parameter(torch.zeros(1, 1, dg))
            self.glob = Stack(cfg["Lg"], dg, cfg["hg"], cfg["mg"], cfg["maxpos"], "g")
            self.proj = nn.Linear(dg, P * dl, bias=False)  # offset-specific proj_j(g_m)
        self.emb_l = nn.Embedding(cfg["V"] + 1, dl)
        self.loc = Stack(cfg["Ll"], dl, cfg["hl"], cfg["ml"], P, "l")
        self.up = nn.Linear(dl, dg, bias=False)
        self.hnorm = RMSNorm(dg)
        self.head = nn.Linear(dg, cfg["V"], bias=False)
        init_weights(self)
        if use_global:
            nn.init.normal_(self.start_vec, std=0.02)

    def forward(self, z, y):
        B, T = z.shape
        P, M = self.P, T // self.P
        x = self.emb_l(z).view(B, M, P, self.dl)
        if self.glob_on:
            e = self.enc(self.emb_g(y).view(B, M, P * self.dg))  # e_m summarises completed patch m
            u = torch.cat([self.start_vec.expand(B, 1, self.dg), e[:, :-1]], 1)  # g_m sees patches < m only
            x = x + self.proj(self.glob(u)).view(B, M, P, self.dl)
        h = self.loc(x.reshape(B * M, P, self.dl)).view(B, T, self.dl)
        return self.head(self.hnorm(self.up(h)))

    def start(self, ctx, maxlen):
        P = self.P
        assert len(ctx) % P == 0
        k = len(ctx) // P
        st = {"lc": self.loc.new_cache(P), "j": 0, "buf": []}
        if self.glob_on:
            st["gc"] = self.glob.new_cache(maxlen // P + 2)
            u = self.start_vec
            if k:
                e = self.enc(self.emb_g(torch.tensor(list(ctx))).view(1, k, P * self.dg))
                u = torch.cat([u, e], 1)
            st["cond"] = self.proj(self.glob(u, st["gc"], 0)[:, -1:]).view(P, self.dl)
            st["gpos"] = k + 1
        else:
            st["cond"] = torch.zeros(P, self.dl)
        self._local(st, ctx[-1] if len(ctx) else self.V)
        return st

    def _local(self, st, tok):
        t0 = time.perf_counter()
        x = self.emb_l(torch.tensor([[tok]])) + st["cond"][st["j"]]
        st["h"] = self.loc(x, st["lc"], st["j"])
        tick("local", t0)

    def logits(self, st):
        t0 = time.perf_counter()
        u = self.up(st["h"])
        tick("local", t0)
        t0 = time.perf_counter()
        out = self.head(self.hnorm(u))[0, 0]
        tick("head", t0)
        return out

    def push(self, st, tok):
        st["buf"].append(tok)
        st["j"] += 1
        if st["j"] == self.P:
            st["j"] = 0
            if self.glob_on:
                t0 = time.perf_counter()
                e = self.enc(self.emb_g(torch.tensor(st["buf"])).view(1, 1, self.P * self.dg))
                g = self.glob(e, st["gc"], st["gpos"])
                st["gpos"] += 1
                st["cond"] = self.proj(g).view(self.P, self.dl)
                tick("global", t0)
            st["buf"] = []
        self._local(st, tok)


def build(arm, cfg=CFG):
    return {"dense": lambda: Dense(cfg), "patch4": lambda: Patch(cfg, 4), "patch8": lambda: Patch(cfg, 8),
            "local8": lambda: Patch(cfg, 8, use_global=False)}[arm]()


def param_report(m):
    tot = sum(p.numel() for p in m.parameters())
    groups = defaultdict(int)
    for n, p in m.named_parameters():
        groups[n.split(".")[0]] += p.numel()
    return {"total": tot, **groups}


# ---------------------------------------------------------------- data / eval

def windows(toks, T, V):
    """Split token array into windows of T; returns Z (BOS-shifted inputs), Y, mask."""
    n = len(toks)
    nw = -(-n // T)
    Y = np.zeros(nw * T, dtype=np.int64)
    Y[:n] = toks
    Y = Y.reshape(nw, T)
    mask = np.zeros(nw * T, dtype=bool)
    mask[:n] = True
    Z = np.concatenate([np.full((nw, 1), V), Y[:, :-1]], 1)
    return torch.from_numpy(Z), torch.from_numpy(Y), torch.from_numpy(mask.reshape(nw, T))


@torch.no_grad()
def eval_bpb(model, toks, nbytes, T=256, bs=32, V=V_BPE):
    model.eval()
    Z, Y, Mk = windows(toks, T, V)
    tot, cnt = 0.0, 0
    for i in range(0, len(Z), bs):
        lg = model(Z[i:i + bs], Y[i:i + bs])
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).double(), Y[i:i + bs].reshape(-1), reduction="none")
        m = Mk[i:i + bs].reshape(-1)
        tot += ce[m].sum().item()
        cnt += int(m.sum())
    model.train()
    assert cnt == len(toks), (cnt, len(toks))
    return tot / math.log(2) / nbytes


def load_split(name):
    d = np.load(f"{OUT}/tok_{name}.npz")
    return d["toks"].astype(np.int64), int(d["nbytes"])


def prep():
    os.makedirs(OUT, exist_ok=True)
    raw = open(TEXT8, "rb").read()
    assert len(raw) == 100_000_000, len(raw)
    sha = hashlib.sha256(raw).hexdigest()
    assert sha.startswith("6e890197"), sha
    t0 = time.time()
    merges = bpe_train(raw[:2_000_000], V_BPE)
    t_train = time.time() - t0
    assert len(merges) == V_BPE - 256, len(merges)
    bpe = BPE(merges)
    json.dump({"merges": merges}, open(f"{OUT}/bpe4096.json", "w"))
    info = {"sha256": sha, "bpe_train_sec": t_train, "splits": {}}
    for name, (a, b) in {"train": (0, 10_000_000), "val": (90_000_000, 90_200_000), "test": (95_000_000, 95_200_000)}.items():
        t0 = time.time()
        s = raw[a:b]
        toks = bpe.encode(s)
        assert bpe.decode(toks) == s, f"roundtrip failed on {name}"
        np.savez(f"{OUT}/tok_{name}.npz", toks=toks, nbytes=len(s))
        info["splits"][name] = {"bytes": len(s), "tokens": int(len(toks)), "bytes_per_tok": len(s) / len(toks),
                                "encode_sec": time.time() - t0, "roundtrip": True}
        print(name, info["splits"][name], flush=True)
    json.dump(info, open(f"{OUT}/prep.json", "w"), indent=1)


def get_bpe():
    return BPE(json.load(open(f"{OUT}/bpe4096.json"))["merges"])


# ---------------------------------------------------------------- training

def train(arm, wall, eq_tokens=0, tag=None, T=256, B=16, lr=2e-3, eval_every=40.0, seed=0, steps=None):
    torch.manual_seed(seed)
    tag = tag or arm
    tr, _ = load_split("train")
    va, va_b = load_split("val")
    te, te_b = load_split("test")
    toklen = get_bpe().toklen
    model = build(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(1234)  # identical data order across arms
    curve, eq_point = [], None
    t_train, step, toks_seen, bytes_seen = 0.0, 0, 0, 0
    next_eval = 0.0

    def do_eval(final=False):
        t0 = time.time()
        v = eval_bpb(model, va, va_b, T)
        t = eval_bpb(model, te, te_b, T)
        rec = dict(wall_sec=t_train, step=step, tokens_seen=toks_seen, raw_bytes_seen=bytes_seen, val_bpb=v, test_bpb=t,
                   eval_sec=time.time() - t0)
        print(f"[{tag}] {json.dumps(rec)}", flush=True)
        return rec

    while True:
        if t_train >= next_eval:
            curve.append(do_eval())
            next_eval += eval_every
        if (steps is not None and step >= steps) or (steps is None and t_train >= wall):
            break
        t0 = time.perf_counter()
        frac = min(1.0, t_train / wall) if steps is None else step / steps
        cur = lr * min(1.0, (frac + 1e-9) / 0.05) * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = cur
        off = rng.integers(0, len(tr) - T, size=B)
        y = torch.from_numpy(np.stack([tr[o:o + T] for o in off]))
        z = torch.cat([torch.full((B, 1), V_BPE), y[:, :-1]], 1)
        loss = F.cross_entropy(model(z, y).reshape(-1, V_BPE), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        t_train += time.perf_counter() - t0
        step += 1
        toks_seen += B * T
        bytes_seen += int(toklen[y.numpy()].sum())
        if eq_tokens and eq_point is None and toks_seen >= eq_tokens:
            eq_point = do_eval()
        if step % 25 == 0:
            print(f"[{tag}] step {step} t={t_train:.0f}s loss={loss.item():.3f} lr={cur:.2e}", flush=True)
    final = curve[-1]
    res = dict(arm=arm, tag=tag, wall_budget=wall, T=T, B=B, lr=lr, threads=torch.get_num_threads(),
               params=param_report(model), final=final, curve=curve, eq_tokens=eq_tokens, eq_point=eq_point,
               step_sec=t_train / max(step, 1), tokens_per_sec=toks_seen / max(t_train, 1e-9))
    json.dump(res, open(f"{OUT}/train_{tag}.json", "w"), indent=1)
    torch.save(model.state_dict(), f"{OUT}/ckpt_{tag}.pt")
    return res


def calibrate(n=20):
    tr, _ = load_split("train")
    out = {}
    for arm in ["dense", "patch4", "patch8", "local8"]:
        torch.manual_seed(0)
        m = build(arm)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        rng = np.random.default_rng(0)
        ts = []
        for i in range(n + 3):
            off = rng.integers(0, len(tr) - 256, size=16)
            y = torch.from_numpy(np.stack([tr[o:o + 256] for o in off]))
            z = torch.cat([torch.full((16, 1), V_BPE), y[:, :-1]], 1)
            t0 = time.perf_counter()
            loss = F.cross_entropy(m(z, y).reshape(-1, V_BPE), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            if i >= 3:
                ts.append(time.perf_counter() - t0)
        out[arm] = dict(step_sec=float(np.median(ts)), params=param_report(m))
        print(arm, out[arm], flush=True)
    json.dump(out, open(f"{OUT}/calibrate.json", "w"), indent=1)


# ---------------------------------------------------------------- decode benchmark

@torch.no_grad()
def decode_run(model, ctx, n_gen):
    global TM
    st = model.start(ctx, len(ctx) + n_gen + 8)
    TM = {}
    t0 = time.perf_counter()
    for _ in range(n_gen):
        lg = model.logits(st)
        model.push(st, int(lg.argmax()))
    total = time.perf_counter() - t0
    tm, TM = TM, None
    return total, tm


def amdahl(br, k):
    """Projected time if every weight mat-vec (global linear, local, head) runs k x faster; KV attention + overhead unchanged."""
    lin = br["global"] - br.get("g_attn", 0.0) + br.get("local", 0.0) - br.get("l_attn", 0.0) + br["head"]
    rest = br["total"] - lin
    return rest + lin / k


def decode_bench(L=4096, n_gen=128, reps=3):
    te, te_b = load_split("test")
    bpt = te_b / len(te)
    res = {"L": L, "n_gen": n_gen, "bytes_per_token_test": bpt, "runs": []}
    for V in [4096, 32768]:
        for arm in ["dense", "patch4", "patch8"]:
            cfg = dict(CFG, V=V)
            torch.manual_seed(0)
            m = build(arm, cfg).eval()
            if V == V_BPE and os.path.exists(f"{OUT}/ckpt_{arm}.pt"):
                m.load_state_dict(torch.load(f"{OUT}/ckpt_{arm}.pt", weights_only=True))
            ctx = [int(t) for t in te[:L]]
            for th in [1, 4]:
                torch.set_num_threads(th)
                runs = []
                for r in range(reps + 1):  # run 0 = cold (first after model build / thread switch)
                    tot, tm = decode_run(m, ctx, n_gen)
                    runs.append((tot, tm))
                cold = runs[0]
                warm = sorted(runs[1:], key=lambda x: x[0])[reps // 2]
                tot, tm = warm
                br = {k: v for k, v in tm.items()}
                br["total"] = tot
                br["other"] = tot - br.get("global", 0) - br.get("local", 0) - br.get("head", 0)
                rec = dict(V=V, arm=arm, threads=th, tok_per_s=n_gen / tot, bytes_per_s=n_gen / tot * bpt,
                           cold_tok_per_s=n_gen / cold[0], ms_per_tok=1e3 * tot / n_gen,
                           pct={k: 100 * v / tot for k, v in br.items() if k != "total"},
                           ms_per_tok_parts={k: 1e3 * v / n_gen for k, v in br.items()},
                           amdahl_T128={str(k): n_gen / amdahl(br, k) for k in (4.0, 9.14, 18.3)})
                res["runs"].append(rec)
                print(json.dumps(rec), flush=True)
    torch.set_num_threads(4)
    json.dump(res, open(f"{OUT}/decode.json", "w"), indent=1)


# ---------------------------------------------------------------- self-test

def self_test():
    torch.manual_seed(0)
    # 1. BPE roundtrip + determinism
    txt = (b" anarchism originated as a term of abuse first used against early working class radicals including the diggers"
           b" of the english revolution and the sans culottes of the french revolution  whilst the term is still used") * 20
    m1, m2 = bpe_train(txt, 400), bpe_train(txt, 400)
    assert m1 == m2 and len(m1) > 50
    bpe = BPE(m1)
    for s in [txt, b"", b" ", b"  double  spaces ", b"unseen zyxwv qq", bytes(range(1, 256))]:
        assert bpe.decode(bpe.encode(s)) == s
    assert len(bpe.encode(txt)) < len(txt) / 3
    print("bpe roundtrip ok")

    cfg = dict(V=97, dg=64, Lg=2, hg=4, mg=96, dl=32, Ll=2, hl=2, ml=64, maxpos=256)
    T = 32
    # 2. strict causality: perturb y_t, logits predicting y_0..y_t must be bit-identical
    for arm in ["dense", "patch4", "patch8", "local8"]:
        m = build(arm, cfg).eval()
        P = m.P
        y = torch.randint(0, 97, (2, T))
        z = torch.cat([torch.full((2, 1), 97), y[:, :-1]], 1)
        with torch.no_grad():
            base = m(z, y)
            for t in sorted({8, 8 + 3, 2 * P, 2 * P + 3, 1 * P}):
                y2 = y.clone(); y2[:, t] = (y2[:, t] + 1) % 97
                z2 = torch.cat([torch.full((2, 1), 97), y2[:, :-1]], 1)
                out = m(z2, y2)
                d_past = (out[:, :t + 1] - base[:, :t + 1]).abs().max().item()
                d_next = (out[:, t + 1] - base[:, t + 1]).abs().max().item()
                assert d_past == 0.0, (arm, t, d_past)
                assert d_next > 0, (arm, t)
        print(f"causality ok {arm} (P={P}): positions 0..t bit-identical for t in boundary/mid-patch")
    # 3. KV-cached decode == full forward
    for arm in ["dense", "patch4", "patch8", "local8"]:
        m = build(arm, cfg).eval()
        n = 48
        y = torch.randint(0, 97, (n,))
        z = torch.cat([torch.tensor([97]), y[:-1]])
        with torch.no_grad():
            full = m(z[None], y[None])[0]
            for nctx in [0, 16]:
                st = m.start(y[:nctx].tolist(), n + 8)
                worst = 0.0
                for i in range(nctx, n):
                    worst = max(worst, (m.logits(st) - full[i]).abs().max().item())
                    m.push(st, int(y[i]))
                assert worst < 1e-4, (arm, nctx, worst)
        print(f"decode parity ok {arm}: max|cached - full| = {worst:.2e}")
    # 4. BPB accounting: uniform model -> exactly log2(V) * ntok / nbytes; every token counted once
    class Uniform(nn.Module):
        def forward(self, z, y):
            return torch.zeros(*y.shape, 97)
    toks = np.random.randint(0, 97, size=1000)  # 1000 not a multiple of T -> exercises tail padding
    nb = 3700
    b = eval_bpb(Uniform(), toks, nb, T=T, bs=7, V=97)
    assert abs(b - 1000 * math.log2(97) / nb) < 1e-9, b
    # padding tokens must not affect real ones (causal): same BPB whatever the pad
    m = build("patch8", cfg)
    b1 = eval_bpb(m, toks, nb, T=T, V=97)
    b2 = eval_bpb(m, toks[:1000], nb, T=T, bs=3, V=97)
    assert abs(b1 - b2) < 1e-9
    print(f"bpb accounting ok: uniform {b:.6f} == log2(97)*1000/3700")
    # 5. amdahl helper sanity
    br = {"global": 6.0, "g_attn": 4.0, "local": 1.0, "head": 2.0, "total": 10.0}
    assert abs(amdahl(br, 1.0) - 10.0) < 1e-12 and abs(amdahl(br, 1e9) - 5.0) < 1e-6
    print("SELF-TEST PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--train")
    ap.add_argument("--wall", type=float, default=600)
    ap.add_argument("--eq-tokens", type=int, default=0)
    ap.add_argument("--tag")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    if a.self_test:
        self_test()
    if a.prep:
        prep()
    if a.calibrate:
        calibrate()
    if a.train:
        train(a.train, a.wall, a.eq_tokens, a.tag, lr=a.lr)
    if a.decode:
        decode_bench()
