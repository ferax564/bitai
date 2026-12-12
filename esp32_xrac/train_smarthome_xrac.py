#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Demo B: offline smart-home NL -> JSON command parser on a zero-multiply XRAC (d=128, 3 layers, ASCII 128).

Deterministic compositional dataset (no downloads), strict held-out split, training with the exact XRAC
model class from tools/bench_r5_m3_ablation.py, export to C, and verification of the RISC-V QEMU run.

  python train_smarthome_xrac.py train OUTDIR [--steps N]   -> smarthome.pt, smarthome_weights.h, smarthome_test.h
  python train_smarthome_xrac.py export OUTDIR [--pack branch|lut16|lut81] -> re-export headers from smarthome.pt
  python train_smarthome_xrac.py check OUTDIR QEMU_LOG      -> bit-exact check + held-out metrics (JSON)
  python train_smarthome_xrac.py selftest                   -> dataset/split invariants
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_xrac_c import PACKS, R, carr, max_l1_sum, weights_name, write_model, write_tables, xhash  # noqa: E402

D, LAYERS, VOCAB = 128, 3, 128
SEP, EOS, PAD = "|", "\n", " "
GEN_MAX = 96
N_TEST, N_HELD_PAIR_TEST = 500, 125

ROOMS = {"kitchen": ["kitchen"], "bedroom": ["bedroom", "bed room", "master bedroom"],
         "living": ["living room", "lounge", "living"], "bath": ["bathroom", "bath"],
         "office": ["office", "study"], "garage": ["garage"], "hall": ["hallway", "hall"],
         "patio": ["patio", "terrace"]}
DEVS = {"lights": ["lights", "light", "lamps"], "ac": ["ac", "a/c", "air conditioner", "aircon"],
        "fan": ["fan", "ceiling fan"], "blinds": ["blinds", "shades"], "lock": ["lock", "door lock", "door"],
        "tv": ["tv", "television"]}
OPS = {"lights": ["on", "off", "dim"], "ac": ["on", "off", "set"], "fan": ["on", "off", "set"],
       "blinds": ["open", "close", "set"], "lock": ["lock", "unlock"], "tv": ["on", "off", "set"]}
# (room, dev) pairs never seen in training at all: compositional generalization test
HELD_PAIRS = {("garage", "tv"), ("patio", "ac"), ("bath", "blinds"), ("office", "lock"), ("kitchen", "fan"),
              ("hall", "lights")}

T = {  # phrasing templates per op class; {r} room, {d} device, {v} value
    "on": ["turn on the {r} {d}", "switch on the {d} in the {r}", "please turn the {r} {d} on", "{r} {d} on",
           "can you switch on {r} {d}", "power on the {r} {d}", "turn on {d} in {r}", "i want the {r} {d} on",
           "start the {r} {d}", "{d} on in the {r}"],
    "off": ["turn off the {r} {d}", "switch off the {d} in the {r}", "please turn the {r} {d} off", "{r} {d} off",
            "kill the {r} {d}", "shut off {r} {d}", "power down the {d} in the {r}", "can you turn off {r} {d}",
            "{d} off in {r}", "stop the {r} {d}"],
    "dim": ["dim the {r} {d} to {v} percent", "please dim the {r} {d} to {v}%", "set {r} {d} brightness to {v}",
            "{r} {d} {v}%", "dim {d} in the {r} to {v}", "make the {r} {d} {v} percent",
            "brightness {v} for {r} {d}", "can you dim the {d} in {r} to {v} pct"],
    "set_ac": ["set the {r} {d} to {v} degrees", "{r} {d} to {v}c", "change {d} in the {r} to {v} degrees",
               "please set {r} {d} temp {v}", "{d} {r} {v} deg", "i want the {r} {d} at {v} degrees"],
    "set_fan": ["set the {r} {d} speed to {v}", "{r} {d} speed {v}%", "run the {d} in the {r} at {v} percent",
                "{r} {d} to {v}", "change {r} {d} speed to {v} pct"],
    "set_blinds": ["set the {r} {d} to {v} percent", "{r} {d} to {v}%", "move the {d} in the {r} to {v}",
                   "open the {r} {d} {v} percent", "{r} {d} position {v}"],
    "set_tv": ["set the {r} {d} volume to {v}", "{r} {d} volume {v}", "turn the {d} in the {r} to volume {v}",
               "volume {v} on the {r} {d}", "{r} {d} vol {v}%"],
    "open": ["open the {r} {d}", "please open {d} in the {r}", "{r} {d} open", "raise the {r} {d}",
             "can you open the {r} {d}"],
    "close": ["close the {r} {d}", "lower the {r} {d}", "{r} {d} close", "shut the {d} in the {r}",
              "please close {r} {d}"],
    "lock": ["lock the {r} {d}", "{r} {d} lock", "please lock {d} in the {r}", "secure the {r} {d}",
             "can you lock the {r} {d}"],
    "unlock": ["unlock the {r} {d}", "{r} {d} unlock", "please unlock {d} in the {r}", "release the {r} {d}",
               "can you unlock the {r} {d}"],
}
PREFIX = ["", "", "", "", "hey ", "pls ", "plz ", "ok "]
SUFFIX = ["", "", "", "", " please", " now", " thanks", " pls"]


def op_class(dev, op):
    return f"set_{dev}" if op == "set" else op


def value_range(dev, op):
    if op == "dim" or (op == "set" and dev != "ac"):
        return list(range(0, 101))
    if op == "set":
        return list(range(16, 29))
    return [None]


TIMES = [(h, m) for h in range(6, 24) for m in (0, 30) if not (h == 23 and m == 30)]  # 06:00 .. 23:00


def typo(rng, s):
    ws = s.split(" ")
    cand = [i for i, w in enumerate(ws) if len(w) >= 4 and w.isalpha()]
    if not cand:
        return s
    i = rng.choice(cand)
    w = list(ws[i])
    j = rng.randrange(1, len(w) - 1)
    if rng.random() < 0.5:
        w[j], w[j + 1] = w[j + 1], w[j]
    else:
        del w[j]
    ws[i] = "".join(w)
    return " ".join(ws)


def sample(rng, pair=None, key=None):
    """-> (prompt, json, key). key = (room, dev, op, val, time, template id) fixes everything but surface noise."""
    if key is None:
        room, dev = pair or (rng.choice(sorted(ROOMS)), rng.choice(sorted(DEVS)))
        op = rng.choice(OPS[dev])
        val = rng.choice(value_range(dev, op))
        tm = rng.choice(TIMES) if val is None and rng.random() < 0.3 else None
        tid = rng.randrange(len(T[op_class(dev, op)]))
        key = (room, dev, op, val, tm, tid)
    room, dev, op, val, tm, tid = key
    p = T[op_class(dev, op)][tid].format(r=rng.choice(ROOMS[room]), d=rng.choice(DEVS[dev]), v=val)
    if tm:
        h, mi = tm
        p += " at " + (f"{h:02d}:{mi:02d}" if rng.random() < 0.6 else f"{h}:{mi:02d}")
    p = rng.choice(PREFIX) + p + rng.choice(SUFFIX)
    if rng.random() < 0.15:
        p = typo(rng, p)
    out = {"room": room, "dev": dev, "op": op}
    if val is not None:
        out["val"] = val
    if tm:
        out["at"] = f"{tm[0]:02d}:{tm[1]:02d}"
    return p, json.dumps(out, separators=(",", ":")), key


def build_split(seed=1234):
    rng = random.Random(seed)
    test, keys = [], set()
    held = sorted(HELD_PAIRS)
    while len(test) < N_TEST:
        pair = rng.choice(held) if len(test) < N_HELD_PAIR_TEST else None
        if pair is None:
            pair = (rng.choice(sorted(ROOMS)), rng.choice(sorted(DEVS)))
            if pair in HELD_PAIRS:
                continue
        p, j, k = sample(rng, pair=pair)
        if k in keys:
            continue
        keys.add(k)
        test.append((p, j, k))
    return test, keys


DEMO_PROMPTS = [  # hand-written, not generated from the templates
    "please dim the bedroom lights to 30 percent",
    "turn off kitchen ac",
    "hey can you lock the garage door",
    "set the living room ac to 21 degrees",
    "open the patio blinds",
    "office tv volume 15",
    "turn on the hallway lamps at 07:30",
    "kill the bathroom fan",
    "unlock the hall door lock now",
    "set lounge blinds to 65%",
]


def train_stream(rng, test_keys):
    while True:
        p, j, k = sample(rng)
        if (k[0], k[1]) in HELD_PAIRS or k in test_keys:
            continue
        yield p, j


def encode(p, j=None):
    s = p + SEP + ("" if j is None else j + EOS)
    b = s.encode("ascii")
    assert max(b) < VOCAB
    return list(b)


def batch(gen, B):
    seqs, plens = [], []
    for _ in range(B):
        p, j = next(gen)
        seqs.append(encode(p, j))
        plens.append(len(p) + 1)
    Tm = max(len(s) for s in seqs)
    X = np.full((B, Tm), ord(PAD), dtype=np.int64)
    M = np.zeros((B, Tm - 1), dtype=np.float32)
    for i, (s, n) in enumerate(zip(seqs, plens)):
        X[i, :len(s)] = s
        M[i, n - 1:len(s) - 1] = 1.0  # predict every JSON char + EOS
    return torch.from_numpy(X), torch.from_numpy(M)


def lr_at(it, steps, lr, wu=100):
    if it < wu:
        return 1e-5 + (lr - 1e-5) * it / wu
    p = min(1.0, (it - wu) / max(1, steps - wu))
    return 1e-5 + (lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def greedy_float(m, prompts, bs=250):
    outs = []
    for s in range(0, len(prompts), bs):
        seqs = [encode(p) for p in prompts[s:s + bs]]
        done = [False] * len(seqs)
        gen = [[] for _ in seqs]
        for _ in range(GEN_MAX):
            Tm = max(len(q) for q in seqs)
            X = torch.full((len(seqs), Tm), ord(PAD), dtype=torch.long)
            for i, q in enumerate(seqs):
                X[i, :len(q)] = torch.tensor(q)
            lg = m(X)
            for i, q in enumerate(seqs):
                if done[i]:
                    continue
                t = int(lg[i, len(q) - 1].argmax())
                gen[i].append(t)
                if t == ord(EOS):
                    done[i] = True
                else:
                    q.append(t)
            if all(done):
                break
        outs += [bytes(g).decode("ascii", "replace").rstrip(EOS) for g in gen]
    return outs


def metrics(preds, golds):
    n = len(golds)
    valid = exact = 0
    field = {k: 0 for k in ("room", "dev", "op", "val", "at")}
    for pr, gd in zip(preds, golds):
        g = json.loads(gd)
        exact += pr == gd
        try:
            q = json.loads(pr)
            ok = isinstance(q, dict)
        except Exception:
            q, ok = {}, False
        valid += ok
        q = q if ok else {}
        for k in field:
            field[k] += q.get(k) == g.get(k)
    return {"n": n, "valid_json": round(valid / n, 4), "exact": round(exact / n, 4),
            **{f"acc_{k}": round(v / n, 4) for k, v in field.items()}}


def cmd_train(outdir, steps, B, lr, seed):
    os.makedirs(outdir, exist_ok=True)
    test, keys = build_split()
    rng = random.Random(seed)
    gen = train_stream(rng, keys)
    torch.manual_seed(seed)
    m = R.LM(R.arm_cfg("XRAC"), d=D, layers=LAYERS, vocab=VOCAB)
    print(f"params {R.nparams(m)}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for it in range(steps):
        X, Mk = batch(gen, B)
        for gp in opt.param_groups:
            gp["lr"] = lr_at(it, steps, lr)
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
    torch.save(m.state_dict(), os.path.join(outdir, "smarthome.pt"))
    preds = greedy_float(m, [p for p, _, _ in test])
    golds = [j for _, j, _ in test]
    res = {"train_s": round(time.time() - t0, 1), "steps": steps, "B": B, "params": R.nparams(m),
           "float_ste_all": metrics(preds, golds),
           "float_ste_held_pairs": metrics(preds[:N_HELD_PAIR_TEST], golds[:N_HELD_PAIR_TEST]),
           "float_ste_seen_pairs": metrics(preds[N_HELD_PAIR_TEST:], golds[N_HELD_PAIR_TEST:])}
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(outdir, "smarthome_train.json"), "w"), indent=1)
    export(m, outdir, test)


def alphabet_and_prompts(test):
    prompts = [p for p, _, _ in test] + DEMO_PROMPTS
    chars = set()
    r = random.Random(7)
    for _ in range(20000):
        p, j, _ = sample(r)
        chars |= set(encode(p, j))
    for p in prompts:
        chars |= set(encode(p))
    return sorted(chars), prompts


def export(m, outdir, test, pack="branch"):
    write_tables(outdir)
    alphabet, prompts = alphabet_and_prompts(test)
    W, st = write_model(m, "smarthome", os.path.join(outdir, weights_name("smarthome", pack)), alphabet,
                        fallback=ord(PAD), pack=pack)
    blob, off = [], []
    for p in prompts:
        off.append(len(blob))
        blob += encode(p) + [0]
    with open(os.path.join(outdir, "smarthome_test.h"), "w") as f:
        f.write("/* generated by train_smarthome_xrac.py: 500 held-out test prompts + 10 demo prompts */\n"
                f"#ifndef SMARTHOME_TEST_H\n#define SMARTHOME_TEST_H\n#include <stdint.h>\n"
                f"#define N_PROMPTS {len(prompts)}\n#define GEN_MAX {GEN_MAX}\n"
                + carr("uint8_t", "PROMPTS", blob, 32) + carr("uint32_t", "PROMPT_OFF", off, 16) + "#endif\n")
    print(f"export: alphabet={len(alphabet)} stats={st} max_l1_sum={max_l1_sum(W, m.cfg, encode(prompts[0], test[0][1]))}",
          flush=True)


def cmd_check(outdir, log):
    test, _ = build_split()
    alphabet, prompts = alphabet_and_prompts(test)
    m = R.LM(R.arm_cfg("XRAC"), d=D, layers=LAYERS, vocab=VOCAB)
    m.load_state_dict(torch.load(os.path.join(outdir, "smarthome.pt"), map_location="cpu", weights_only=True))
    m.eval()
    W = R.export_int(m)
    rows = {}
    for ln in open(log, errors="replace"):
        if ln.startswith("P "):
            _, i, h, *rest = ln.rstrip("\n").split(" ", 3)
            rows[int(i, 16)] = (int(h, 16), rest[0] if rest else "")
    assert len(rows) == len(prompts), (len(rows), len(prompts))
    known = set(alphabet)
    seqs, gens = [], []
    for i, p in enumerate(prompts):
        g = rows[i][1]
        gb = list(g.encode("ascii", "replace"))
        n_gen = len(gb) + (1 if len(gb) < GEN_MAX else 0)  # C emits '\n' (not printed) unless it hit GEN_MAX
        fed = encode(p) + gb[:n_gen - 1]
        seqs.append([t if t in known else ord(PAD) for t in fed])  # C maps unknown tokens to the PAD row
        gens.append(gb + ([ord(EOS)] if len(gb) < GEN_MAX else []))
    Tm = max(len(s) for s in seqs)
    X = np.full((len(seqs), Tm), ord(PAD), dtype=np.int64)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
    ops = R.IntOps()
    lg = R.int_forward(W, m.cfg, X, ops)  # causal: right padding never affects earlier positions
    hash_bad = argmax_bad = n_logits = 0
    for i, (s, g) in enumerate(zip(seqs, gens)):
        L = lg[i, :len(s)]
        n_logits += L.size
        hash_bad += xhash(L) != rows[i][0]
        n0 = len(encode(prompts[i])) - 1
        argmax_bad += int((L[n0:].argmax(-1) != np.array(g[:len(s) - n0])).sum())
    preds = [rows[i][1] for i in range(len(prompts))]
    golds = [j for _, j, _ in test]
    # Python int_forward golden (hash of its own logits) for other runtimes, e.g. wasm/verify_wasm.mjs
    json.dump([{"i": i, "prompt": p, "hash": xhash(lg[i, :len(seqs[i])]), "json": preds[i]}
               for i, p in enumerate(prompts)], open(os.path.join(outdir, "smarthome_golden.json"), "w"))
    res = {"bit_exact": {"prompts": len(prompts), "int32_logits_hashed": n_logits, "hash_mismatches": hash_bad,
                         "greedy_token_mismatches": argmax_bad, "int_maxabs": ops.maxabs},
           "qemu_int_all": metrics(preds[:N_TEST], golds),
           "qemu_int_held_pairs": metrics(preds[:N_HELD_PAIR_TEST], golds[:N_HELD_PAIR_TEST]),
           "qemu_int_seen_pairs": metrics(preds[N_HELD_PAIR_TEST:N_TEST], golds[N_HELD_PAIR_TEST:]),
           "demo": [{"prompt": p, "qemu_json": preds[N_TEST + k]} for k, p in enumerate(DEMO_PROMPTS)],
           "failures": [{"prompt": test[i][0], "gold": golds[i], "pred": preds[i]}
                        for i in range(N_TEST) if preds[i] != golds[i]][:25]}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(outdir, "smarthome_check.json"), "w"), indent=1)
    return hash_bad + argmax_bad


def cmd_selftest():
    test, keys = build_split()
    assert len(test) == N_TEST and len(keys) == N_TEST
    assert all((k[0], k[1]) in HELD_PAIRS for _, _, k in test[:N_HELD_PAIR_TEST])
    assert not any((k[0], k[1]) in HELD_PAIRS for _, _, k in test[N_HELD_PAIR_TEST:])
    g = train_stream(random.Random(0), keys)
    tr = [next(g) for _ in range(20000)]
    test_prompts = {p for p, _, _ in test}
    leak = sum(p in test_prompts for p, _ in tr)
    assert all(len(encode(p, j)) <= 160 for p, j in tr)
    print(f"ok split: {N_TEST} test ({N_HELD_PAIR_TEST} on 6 never-trained room/dev pairs), "
          f"unique keys, 20k train samples: test-prompt string collisions {leak}")
    for p, j in tr[:8]:
        print(f"  {p!r} -> {j}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pack", default="branch", choices=sorted(PACKS))
    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a.args[0], a.steps, a.B, a.lr, a.seed)
    elif a.cmd == "export":  # re-export a trained smarthome.pt
        mm = R.LM(R.arm_cfg("XRAC"), d=D, layers=LAYERS, vocab=VOCAB)
        mm.load_state_dict(torch.load(os.path.join(a.args[0], "smarthome.pt"), map_location="cpu", weights_only=True))
        export(mm.eval(), a.args[0], build_split()[0], a.pack)
    elif a.cmd == "check":
        sys.exit(1 if cmd_check(*a.args) else 0)
    elif a.cmd == "selftest":
        cmd_selftest()
