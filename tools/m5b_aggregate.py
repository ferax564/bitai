#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M5B aggregation (run on the VM): 5B-1 3-seed mean/sd, 5B-2 GRU convergence, 5B-3 BPE gate table -> summary.json."""
import glob
import json
import re
import statistics as stt
import sys

O = sys.argv[1] if len(sys.argv) > 1 else "results/m5b_scale"
S = {}


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(stt.mean(v), 5), "sd": round(stt.stdev(v), 5) if len(v) > 1 else None, "vals": v}


# 5B-1 hygiene: new seeds + reused M4 seeds (same script, same torch)
H = {}
for f in glob.glob(f"{O}/hygiene/*.json") + glob.glob(f"{O}/hygiene/reused_m4/*.json"):
    r = json.load(open(f))
    H.setdefault(r["arm"], {})[r["seed"]] = dict(r, src="reused_m4" if "reused" in f else "m5b")
S["hygiene"] = {}
for a, rs in sorted(H.items()):
    rows = [rs[k] for k in sorted(rs)]
    pm = [stt.mean(r["active_frac_int"]) if r.get("active_frac_int") else None for r in rows]
    S["hygiene"][a] = {"seeds": sorted(rs), "src": {k: rs[k]["src"] for k in sorted(rs)},
                       "val_bpb": ms([r["val_bpb"] for r in rows]), "int_bpb": ms([r["int_bpb"] for r in rows]),
                       "int_vs_sim": ms([r["int_vs_sim_bpb"] for r in rows]),
                       "abs_int_vs_sim_max": max(abs(r["int_vs_sim_bpb"]) for r in rows),
                       "acc_max_abs": ms([r.get("acc_max_abs") for r in rows]), "p_mean_int": ms(pm),
                       "p_layers": {k: rs[k].get("active_frac_int") for k in sorted(rs)}}

# 5B-2 GRU
S["gru"] = {}
for f in sorted(glob.glob(f"{O}/gru/d*/gru_d*_train.json")):
    r = json.load(open(f))
    d = r["d"]
    losses = [(int(a), float(b)) for a, b in re.findall(r"^step (\d+) loss ([\d.]+)", open(f"{O}/logs/gru_d{d}.txt").read(), re.M)]
    tail = [l for s, l in losses if s >= 11000]
    S["gru"][f"d{d}"] = {k: r[k] for k in ("d", "params", "steps", "lr", "train_s", "int_all", "int_held_pairs",
                                            "int_seen_pairs", "qat_fakequant_all", "demo", "bytes")}
    S["gru"][f"d{d}"].update(loss_last_1000_mean=round(stt.mean(tail), 5), loss_last_1000_max=max(tail),
                             loss_curve_every_1000=[(s, l) for s, l in losses if s % 1000 == 0 or s == losses[-1][0]])

# 5B-3 BPE
R = {json.load(open(f))["arm"]: json.load(open(f)) for f in glob.glob(f"{O}/bpe/lm_*_s0.json")}
S["sweeps"] = {a: {str(e["lr"]): e["val"]["bpb"] for e in json.load(open(f))["runs"]} | {"best": json.load(open(f))["best_lr"]}
               for a, f in ((p.split("sweep_")[1][:-5], p) for p in glob.glob(f"{O}/bpe/sweep_*.json"))}
S["bpe"] = {}
ref = R.get("BITNET")
for a, r in R.items():
    e = {k: r[k] for k in ("params", "lr", "steps", "train_tokens", "train_s", "val_T256", "test_T256", "test_long")}
    e["final_train_loss"] = r["curve"][-1][1]
    if ref:
        e["test_ppl_vs_bitnet_pct"] = round(100 * (r["test_T256"]["ppl"] / ref["test_T256"]["ppl"] - 1), 2)
        e["val_ppl_vs_bitnet_pct"] = round(100 * (r["val_T256"]["ppl"] / ref["val_T256"]["ppl"] - 1), 2)
    for k in ("int_test_T256", "int_test_T2048_4win"):
        if k in r:
            e[k] = r[k]
    S["bpe"][a] = e
json.dump(S, open(f"{O}/summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
