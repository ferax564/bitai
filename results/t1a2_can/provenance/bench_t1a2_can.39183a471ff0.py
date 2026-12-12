#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track 1 T1-A2-CAN: real CAN-bus multi-ECU associative-memory screen (ORNL ROAD, ambient captures).

Data   ORNL ROAD CAN IDS dataset, Zenodo record 10462796, road.zip (MD5 pinned).  Only the 12 *ambient* raw candump
       logs are used for the primary task (real captures, no injection).  Per-capture chronological split by frame
       index 60/20/20 (train / val / test); every model input and every query/target comes from the real frames.
Tick   100 us.  A frame occupies tick floor((t - t0)/100us); a logger-timestamp collision (tick <= previous tick) is
       pushed causally to previous tick + 1 (count and max drift reported in Stage 0).  Silent ticks are idle.
Task   Multi-ECU prior-state recall at real frame arrivals (the read-before-write step of a gateway/IDS that checks each
       arriving frame against the stored state of its own arb_id).  Blocks of L_BLK = 1024 consecutive real frames.
       For frame i of arb_id q whose previous frame p (same block) has >= MIN_LAG intervening frames of other IDs,
       a query (q, j) is issued at tick(i) - 1 -- i.e. after frame i-1, before frame i is written -- with j drawn
       (seeded) from q's dynamic bytes; target = high nibble of byte j of frame p (16 classes).
       Dynamic (arb_id, byte) pairs are frozen from the TRAIN split only: high-nibble majority share <= DYN_MAJ.
       The query harness (which frames are asked, which byte) is ours; everything it asks about is real.
Models identical inputs per frame: arb_id + 16 payload nibbles (hi/lo of 8 bytes; 16 = absent byte) + tick gap.
       DN4  integer B16 head 128x128 (32 KiB), write key = top-8 +-1 of K[arb_id], value = 2 tanh(sum nibble emb),
            per-arb_id decay/beta levels, exact n*dlambda idle skip (T1-A extended tile, di=17); query key per arb_id.
       GDN  FP32 128x128 gated delta head (quality), priced as routed GDN-40 (32 KiB).
       GRU-ED{32,64,128,256}  W8A8-simulated event-driven GRU, input = id emb + nibble emb + log2 gap-bucket emb,
            readout sees h + log2-bucket(ticks since last frame)  (identical to T1-A).
       All: identical INT8 readout MLP (feat + query emb(arb_id 16, byte 8) -> 64 -> 16).
Energy M10b-route-v2 anchors (via T1-A tool constants) + leakage-aware GRU repricing (16-/64-lane INT8 tile leakage).

  --stage0  --smoke  --train FAM SEED  --eval FAM SEED  --oracle SEED  --ledger  --summary  --pipeline
  --manifest  --verify-manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib

try:
    import numpy as np
except ImportError:  # --verify-manifest needs only the stdlib
    np = None

OUT = os.environ.get("CAN_OUT", "results/t1a2_can")
TOOL = "tools/bench_t1a2_can.py"
T1A_TOOL = "tools/bench_t1a_continuous_idle_skip.py"
DATA = os.path.expanduser(os.environ.get("CAN_DATA", "~/app_can/data"))
DATA_LABEL = "~/app_can/data"
CACHE = os.path.expanduser(os.environ.get("CAN_CACHE", "~/app_can/cache"))
CKDIR = os.path.expanduser(os.environ.get("CAN_CKDIR", "~/app_can/ckpt"))

ROAD_URL = "https://zenodo.org/records/10462796/files/road.zip?download=1"
ROAD_MD5 = "cab184cfc2fe12c0834bc46188c0f330"
ROAD_DOI = "10.5281/zenodo.10462796"

TICK_US = 100
L_BLK = 1024
MIN_LAG = 16
DYN_MAJ = 0.90
SPLIT = (0.6, 0.2, 0.2)
N_VAL_BLK, N_TEST_BLK, N_TR_EPOCH = 32, 64, 256
NIBV = 17                 # nibble value 0..15, 16 = byte absent (dlc < 8)
NCLS = 16

_T = {}


def t1a():
    """Read-only import of the T1-A tool (integer DN4 engine, energy anchors, M10b qmod)."""
    if not _T:
        sys.path.insert(0, os.path.dirname(os.path.abspath(TOOL)))
        import bench_t1a_continuous_idle_skip as m  # noqa: E402
        _T["m"] = m
    return _T["m"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if isinstance(o, dict):
        sh = sha256_file(TOOL)
        o = {"tool_sha256": sh, **{k: v for k, v in o.items() if k != "tool_sha256"}}
        prov = f"{OUT}/provenance/bench_t1a2_can.{sh[:12]}.py"
        if not os.path.exists(prov):
            import shutil
            os.makedirs(os.path.dirname(prov), exist_ok=True)
            shutil.copyfile(TOOL, prov)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def jload(p):
    with open(p) as f:
        return json.load(f)


# ============================================================================ Stage 0: data + sparsity audit
LINE = re.compile(rb"^\((\d+)\.(\d{6})\) (\S+) ([0-9A-Fa-f]{3,8})#([0-9A-Fa-f]{0,16})$")


def parse_log(path):
    """candump log -> t_us int64 (relative to first frame), arb_id int32, dlc int8, payload uint8[8] (zero padded)."""
    ts, ids, dl, pl, bad = [], [], [], [], 0
    with open(path, "rb") as f:
        for line in f:
            m = LINE.match(line.rstrip(b"\r\n"))
            if not m:
                bad += 1
                continue
            ts.append(int(m.group(1)) * 1_000_000 + int(m.group(2)))
            ids.append(int(m.group(4), 16))
            p = m.group(5)
            dl.append(len(p) // 2)
            pl.append(bytes.fromhex(p.decode()).ljust(8, b"\0"))
    t = np.array(ts, dtype=np.int64)
    P = np.frombuffer(b"".join(pl), dtype=np.uint8).reshape(-1, 8)
    return {"t_us": t - t[0], "t0_us": int(t[0]), "id": np.array(ids, dtype=np.int32), "dlc": np.array(dl, dtype=np.int8),
            "pay": P.copy(), "malformed": bad}


def to_ticks(t_us):
    """tick = floor(t / TICK); collisions (tick <= previous) pushed causally to previous + 1."""
    raw = (t_us // TICK_US).astype(np.int64)
    # pushed[i] = max(raw[i], pushed[i-1] + 1)  <=>  pushed[i] - i = cummax(raw[i] - i)
    k = np.arange(len(raw), dtype=np.int64)
    out = np.maximum.accumulate(raw - k) + k
    return out, int((out != raw).sum()), int((out - raw).max(initial=0))


def captures():
    meta = jload(f"{DATA}/x/road/ambient/capture_metadata.json")
    return sorted(meta), meta


def load_cap(name):
    p = f"{CACHE}/{name}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    d = parse_log(f"{DATA}/x/road/ambient/{name}.log")
    os.makedirs(CACHE, exist_ok=True)
    np.savez(p, t_us=d["t_us"], id=d["id"], dlc=d["dlc"], pay=d["pay"], t0_us=np.int64(d["t0_us"]), malformed=np.int64(d["malformed"]))
    return load_cap(name)


def split_bounds(n):
    a = int(n * SPLIT[0])
    b = int(n * (SPLIT[0] + SPLIT[1]))
    return {"train": (0, a), "val": (a, b), "test": (b, n)}


def nibbles(pay, dlc):
    """(N,8) bytes -> (N,16) nibble codes: [hi0, lo0, hi1, lo1, ...]; absent bytes -> 16."""
    hi, lo = pay >> 4, pay & 15
    nb = np.stack([hi, lo], -1).reshape(len(pay), 16).astype(np.int64)
    absent = np.repeat(np.arange(8)[None, :] >= dlc[:, None], 2, 1)
    nb[absent] = 16
    return nb


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def logger_batches(t, sep_us=50):
    """Timestamp structure: the capture logger stamps frames in batches (frames within a batch are us apart)."""
    br = np.flatnonzero(np.diff(t) >= sep_us)
    ln = np.diff(np.concatenate([[-1], br, [len(t) - 1]]))
    return {"batches": int(len(ln)), "frames_per_batch_p50_p90_p99_max": [q(ln, 50), q(ln, 90), q(ln, 99), int(ln.max())],
            "batch_period_us_median": q(np.diff(t[br + 1]), 50)}


def stage0():
    names, meta = captures()
    raw = {"url": ROAD_URL, "doi": ROAD_DOI, "file": "road.zip", "bytes": os.path.getsize(f"{DATA}/road.zip"),
           "md5": None, "md5_pinned": ROAD_MD5, "sha256": sha256_file(f"{DATA}/road.zip")}
    h = hashlib.md5()
    with open(f"{DATA}/road.zip", "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    raw["md5"] = h.hexdigest()
    raw["md5_ok"] = raw["md5"] == ROAD_MD5
    files = {}
    for fn in sorted(os.listdir(f"{DATA}/x/road/ambient")):
        p = f"{DATA}/x/road/ambient/{fn}"
        files[f"road/ambient/{fn}"] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    caps, tr_ids, allids = {}, {}, set()
    dyn_counts = {}           # (id, j) -> counts of hi nibble (train split only)
    pooled = {"gap_ms": [], "fps": [], "silent_ticks": 0, "ticks": 0}
    regime = {"idle": {"silent": 0, "ticks": 0}, "drive": {"silent": 0, "ticks": 0}}
    for nm in names:
        d = load_cap(nm)
        n = len(d["t_us"])
        t = d["t_us"]
        g = np.diff(t) / 1000.0
        tk, pushed, drift = to_ticks(t)
        mono = bool((np.diff(t) >= 0).all())
        span = int(tk[-1]) + 1
        sb = split_bounds(n)
        ids = np.unique(d["id"])
        allids |= set(ids.tolist())
        a, b = sb["train"]
        for i in np.unique(d["id"][a:b]).tolist():
            tr_ids[i] = tr_ids.get(i, 0) + int((d["id"][a:b] == i).sum())
        # dynamic pairs: hi-nibble histogram per (id, byte) on train frames only
        idt, pt, dt_ = d["id"][a:b], d["pay"][a:b], d["dlc"][a:b]
        for i in np.unique(idt).tolist():
            m = idt == i
            for j in range(8):
                mm = m & (dt_ > j)
                if mm.sum():
                    c = np.bincount(pt[mm, j] >> 4, minlength=16)
                    dyn_counts[(i, j)] = dyn_counts.get((i, j), 0) + c
        fps = np.bincount((t // 1_000_000).astype(np.int64))
        sil = 1.0 - n / span
        pooled["gap_ms"].append(g)
        pooled["fps"].append(fps)
        pooled["silent_ticks"] += span - n
        pooled["ticks"] += span
        rg = "idle" if "idle" in nm else "drive"
        regime[rg]["silent"] += span - n
        regime[rg]["ticks"] += span
        caps[nm] = {"frames": n, "elapsed_s_meta": meta[nm]["elapsed_sec"], "elapsed_s_log": float(t[-1] / 1e6),
                    "on_dyno": meta[nm]["on_dyno"], "regime": rg, "malformed_lines": int(d["malformed"]), "monotonic": mono,
                    "distinct_arb_id": int(len(ids)), "frame_rate_hz_mean": float(n / (t[-1] / 1e6)),
                    "fps_1s_p5_med_p95": [q(fps, 5), q(fps, 50), q(fps, 95)],
                    "gap_ms_median_p95_p99_max": [q(g, 50), q(g, 95), q(g, 99), float(g.max())],
                    "gaps_over_100ms": int((g > 100).sum()), "zero_gap_frac": float((g == 0).mean()),
                    "logger_batching": logger_batches(t),
                    "ticks": span, "silent_tick_frac": sil, "tick_collisions_pushed": pushed, "tick_push_max_drift": drift,
                    "split_frames": {k: list(v) for k, v in sb.items()},
                    "split_t_s": {k: [float(t[v[0]] / 1e6), float(t[v[1] - 1] / 1e6)] for k, v in sb.items()}}
    G = np.concatenate(pooled["gap_ms"])
    F = np.concatenate(pooled["fps"])
    dyn = sorted([k for k, c in dyn_counts.items() if c.max() / c.sum() <= DYN_MAJ and tr_ids.get(k[0], 0) >= 50])
    vocab = sorted(tr_ids)
    tot = sum(c["frames"] for c in caps.values())
    S = {"dataset": {"name": "ORNL ROAD (Real ORNL Automotive Dynamometer) CAN IDS dataset", "license": "CC BY 4.0 (per dataset readme/site)",
                     "citation": "Verma et al., arXiv:2012.14600", "raw_archive": raw, "files_used": files,
                     "data_dir": DATA_LABEL, "subset_used": "road/ambient/*.log (12 real ambient captures; no attack captures in primary task)"},
         "captures": caps,
         "pooled": {"frames": tot, "distinct_arb_id_all": len(allids), "distinct_arb_id_train": len(vocab),
                    "gap_ms_median_p95_max": [q(G, 50), q(G, 95), float(G.max())],
                    "fps_1s_p5_median_p95": [q(F, 5), q(F, 50), q(F, 95)],
                    "tick_us": TICK_US, "silent_tick_frac": pooled["silent_ticks"] / pooled["ticks"],
                    "regime_silent_tick_frac": {k: v["silent"] / max(v["ticks"], 1) for k, v in regime.items()},
                    "tick_collisions_pushed_frac": sum(c["tick_collisions_pushed"] for c in caps.values()) / tot},
         "timestamp_note": ("ROAD logger stamps frames in ~1 ms batches (1-5 frames, us apart). Frames are re-serialized causally at "
                            "one frame per 100 us tick (collision -> previous tick + 1); per-capture max drift is reported. Physical "
                            "8-byte frames at 500 kbit/s last ~230 us, so one frame per tick never exceeds wire rate."),
         "split": {"rule": "per-capture chronological by frame index 60/20/20 (train/val/test); vocab + dynamic pairs from train only",
                   "leakage": "train/val/test are disjoint, time-ordered intervals of each capture; blocks never straddle a split boundary"},
         "task_freeze": {"tick_us": TICK_US, "block_frames": L_BLK, "min_lag_frames": MIN_LAG, "dyn_majority_max": DYN_MAJ,
                         "dynamic_pairs": len(dyn), "dynamic_ids": len({k[0] for k in dyn}),
                         "dynamic_pairs_list": [[hex(i), j] for i, j in dyn], "vocab_ids": [hex(i) for i in vocab]}}
    os.makedirs(CACHE, exist_ok=True)
    with open(f"{CACHE}/vocab.json", "w") as f:
        json.dump({"vocab": vocab, "dyn": dyn}, f)
    # query statistics over all blocks (computed after vocab freeze)
    S["query_stats"] = query_stats()
    gate = {"real_public_dataset": raw["md5_ok"], "ecus_ge_25": len(vocab) >= 25,
            "dynamic_ids_ge_25": S["task_freeze"]["dynamic_ids"] >= 25, "chronological_split": True}
    gate["pass"] = all(gate.values())
    S["gate"] = gate
    jdump(S, f"{OUT}/stage0_pregate.json")
    print(json.dumps({"pooled": S["pooled"], "task_freeze": {k: v for k, v in S["task_freeze"].items() if not k.endswith("list") and k != "vocab_ids"},
                      "query_stats": S["query_stats"], "gate": gate}, indent=1))


# ============================================================================ blocks + queries
def vocab():
    v = jload(f"{CACHE}/vocab.json")
    return v["vocab"], [tuple(x) for x in v["dyn"]]


def make_blocks(split, nblk=None, seed=0):
    """Real-frame blocks of L_BLK frames from `split` of every capture. nblk=None -> all blocks."""
    names, _ = captures()
    voc, dyn = vocab()
    vidx = {a: i + 1 for i, a in enumerate(voc)}          # 0 = OOV
    dynj = {}
    for i, j in dyn:
        dynj.setdefault(i, []).append(j)
    cand = []
    for ci, nm in enumerate(names):
        d = load_cap(nm)
        a, b = split_bounds(len(d["t_us"]))[split]
        for s in range(a, b - L_BLK + 1, L_BLK):
            cand.append((ci, s))
    rng = np.random.default_rng(1000 + seed + {"train": 0, "val": 1, "test": 2}[split])
    if nblk is not None and nblk < len(cand):
        sel = sorted(rng.choice(len(cand), nblk, replace=False).tolist())
        cand = [cand[k] for k in sel]
    out, cache = [], {}
    for ci, s in cand:
        nm = names[ci]
        if nm not in cache:
            cache = {nm: load_cap(nm)}
        d = cache[nm]
        sl = slice(s, s + L_BLK)
        t = d["t_us"][sl] - d["t_us"][s]
        tk, _, _ = to_ticks(t)
        ids = d["id"][sl]
        nb = nibbles(d["pay"][sl], d["dlc"][sl])
        out.append(block_queries({"cap": nm, "start": int(s), "n": int(tk[-1]) + 1, "et": tk, "aid": ids,
                                  "id": np.array([vidx.get(int(x), 0) for x in ids], np.int64), "nib": nb},
                                 dynj, np.random.default_rng(zlib.crc32(f"{nm}:{s}".encode()))))
    return out


def block_queries(b, dynj, rng):
    last = {}
    ev, qid, qj, tgt, lag = [], [], [], [], []
    for i, a in enumerate(b["aid"].tolist()):
        p = last.get(a)
        if p is not None and i - p - 1 >= MIN_LAG and a in dynj:
            j = int(dynj[a][rng.integers(len(dynj[a]))])
            ev.append(i)
            qid.append(b["id"][i])
            qj.append(j)
            tgt.append(int(b["nib"][p, 2 * j]))
            lag.append(i - p - 1)
        last[a] = i
    ev = np.array(ev, np.int64)
    b.update({"dev": ev, "dt": b["et"][ev] - 1 if len(ev) else ev, "dq": np.array(qid, np.int64), "dj": np.array(qj, np.int64),
              "dc": np.array(tgt, np.int64), "dlag": np.array(lag, np.int64)})
    assert (b["dc"] < 16).all()
    return b


def query_stats():
    out = {}
    for sp, nb in (("train", 2000), ("val", N_VAL_BLK), ("test", N_TEST_BLK)):
        B = make_blocks(sp, nb)
        lag = np.concatenate([b["dlag"] for b in B])
        nq = sum(len(b["dc"]) for b in B)
        gap_ticks = np.concatenate([b["et"][b["dev"]] - b["et"][b["dev"] - b["dlag"] - 1] for b in B if len(b["dev"])])
        out[sp] = {"blocks": len(B), "frames": len(B) * L_BLK, "queries": nq, "queries_per_block": nq / max(len(B), 1),
                   "lag_frames_p5_med_p95_max": [q(lag, 5), q(lag, 50), q(lag, 95), int(lag.max())],
                   "recall_age_ms_med_p95_max": [q(gap_ticks * TICK_US / 1000, 50), q(gap_ticks * TICK_US / 1000, 95), float(gap_ticks.max() * TICK_US / 1000)],
                   "distinct_query_ids": int(len(np.unique(np.concatenate([b["dq"] for b in B])))),
                   "oov_frames_frac": float(np.mean(np.concatenate([b["id"] == 0 for b in B]))),
                   "block_silent_tick_frac_mean": float(np.mean([1 - L_BLK / b["n"] for b in B]))}
    return out



# ============================================================================ models (float training twins)
K_TOP, DK = 8, 128
EMB_ID, EMB_NIB, DTB = 16, 32, 24
QID, QJ = 16, 8
READ_GAIN = 16
FAMILIES = ("DN4", "GDN", "GRU_ED32", "GRU_ED64", "GRU_ED128", "GRU_ED256")
SEEDS = (0, 1)
LR = 3e-3
BATCH, CH_EV = 32, 128
EPOCHS = int(os.environ.get("CAN_EPOCHS", "20"))   # identical for every family (same blocks, same optimizer steps)
N_POOL = 2048
TAG = os.environ.get("CAN_TAG", "")      # suffix for sensitivity runs (never read by the pilot ledger)
THREADS = 2
LAG_BUCKETS = ((16, 32), (32, 64), (64, 128), (128, 256), (256, 1 << 30))


def nid():
    return len(vocab()[0]) + 1


def bucket(n):
    return t1a().bucket(n)


_M = {}


def torch_mods():
    if _M:
        return _M
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(THREADS)
    Q = t1a().qmod()
    L2A_LV = torch.tensor(sorted(set((Q.LOG2A[:Q.NODECAY + 1] / 65536.0).tolist())), dtype=torch.float32)
    NID = nid()
    POS = torch.arange(16)

    def ste(soft, hard):
        return soft + (hard - soft).detach()

    def topk_pm(x, K):
        soft = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-3) * math.sqrt(K)
        idx = x.detach().abs().topk(K, -1).indices
        hard = torch.zeros_like(x).scatter(-1, idx, torch.where(x.detach().gather(-1, idx) >= 0, 1.0, -1.0))
        return ste(soft, hard)

    def fq_w(w):
        s = w.detach().abs().max().clamp(min=1e-8) / 127
        return torch.round(w / s).clamp(-127, 127) * s

    def fq_act(x, s):
        return torch.round(x / s).clamp(-127, 127) * s

    class Readout(nn.Module):
        """Identical for every family: [feat, query emb(arb_id), query emb(byte)] -> 64 -> 16 (INT8 at eval)."""

        def __init__(self, d):
            super().__init__()
            self.qid, self.qj = nn.Embedding(NID, QID), nn.Embedding(8, QJ)
            self.l1, self.l2 = nn.Linear(d + QID + QJ, 64), nn.Linear(64, NCLS)
            self.qin = self.qh = None

        def forward(self, x, dq, dj, quant=False):
            z = torch.cat([x, self.qid(dq), self.qj(dj)], -1)
            if quant:
                z = fq_act(z, self.qin)
                h = F.relu(F.linear(z, fq_w(self.l1.weight), self.l1.bias))
                return F.linear(fq_act(h, self.qh), fq_w(self.l2.weight), self.l2.bias)
            return self.l2(F.relu(self.l1(z)))

    class DN4(nn.Module):
        kind = "state"

        def __init__(self):
            super().__init__()
            self.K = nn.Parameter(torch.randn(NID, DK))
            self.Qk = nn.Parameter(torch.randn(NID, DK))
            self.E = nn.Parameter(torch.randn(16, NIBV, DK) * 0.15)
            self.A = nn.Parameter(torch.full((NID,), -3.0))   # log2 decay = -softplus(A)
            self.B = nn.Parameter(torch.zeros(NID))           # bj = 5 sigmoid(B)
            self.ro = Readout(DK)

        def levels(self, c):
            l2s = -F.softplus(self.A[c])
            l2h = L2A_LV[(l2s.detach()[..., None] - L2A_LV).abs().argmin(-1)]
            b = 5 * torch.sigmoid(self.B[c])
            bh = torch.round(b)
            beta = ste(torch.exp2(-b), torch.where(bh >= 5, 0.0, torch.exp2(-bh)))
            return ste(l2s, l2h), beta

        def values(self, nib):
            return 2 * torch.tanh(self.E[POS, nib].sum(-2))

        def idle(self, g):
            return torch.exp2(g * (t1a().DLAM_IDLE / 65536.0))

        def step(self, S, c, v, idle):
            l2a, beta = self.levels(c)
            k = topk_pm(self.K[c], K_TOP)
            S = S * (idle * torch.exp2(l2a))[:, None, None]
            err = v - torch.einsum("bk,bkd->bd", k, S) / K_TOP
            return torch.baddbmm(S, k[:, :, None], beta[:, None, None] * err[:, None, :])

        def read(self, S, cq):
            return torch.einsum("bk,bkd->bd", topk_pm(self.Qk[cq], K_TOP), S) * (READ_GAIN / K_TOP)

    class GDN(nn.Module):
        kind = "state"

        def __init__(self):
            super().__init__()
            self.K = nn.Parameter(torch.randn(NID, DK))
            self.Qk = nn.Parameter(torch.randn(NID, DK))
            self.E = nn.Parameter(torch.randn(16, NIBV, DK) * 0.15)
            self.A = nn.Parameter(torch.full((NID,), 3.0))
            self.B = nn.Parameter(torch.zeros(NID))
            self.a0 = nn.Parameter(torch.tensor(6.25))
            self.ro = Readout(DK)

        def values(self, nib):
            return self.E[POS, nib].sum(-2)

        def idle(self, g):
            return torch.exp(g * F.logsigmoid(self.a0))

        def step(self, S, c, v, idle):
            k = F.normalize(self.K[c], dim=-1)
            S = S * (idle * torch.sigmoid(self.A[c]))[:, None, None]
            err = v - torch.einsum("bk,bkd->bd", k, S)
            return torch.baddbmm(S, k[:, :, None], torch.sigmoid(self.B[c])[:, None, None] * err[:, None, :])

        def read(self, S, cq):
            return torch.einsum("bk,bkd->bd", F.normalize(self.Qk[cq], dim=-1), S) * READ_GAIN

    class GRUED(nn.Module):
        kind = "event"

        def __init__(self, h):
            super().__init__()
            self.h = h
            self.emb = nn.Embedding(NID, EMB_ID)
            self.nemb = nn.Parameter(torch.randn(16, NIBV, EMB_NIB) * 0.15)
            self.demb, self.remb = nn.Embedding(DTB, 8), nn.Embedding(DTB, 8)
            self.gru = nn.GRU(EMB_ID + EMB_NIB + 8, h, batch_first=True)
            self.ro = Readout(h + 8)

        def inputs(self, ids, nib, gb, quant=False):
            e, ne, de = self.emb.weight, self.nemb, self.demb.weight
            if quant:
                e, ne, de = fq_w(e), fq_w(ne), fq_w(de)
            return torch.cat([e[ids], ne[POS, nib].sum(-2), de[gb]], -1)

    _M.update({"torch": torch, "F": F, "DN4": DN4, "GDN": GDN, "GRUED": GRUED, "fq_w": fq_w, "fq_act": fq_act})
    return _M


def build(fam):
    T = torch_mods()
    return T[fam]() if fam in ("DN4", "GDN") else T["GRUED"](int(fam.split("ED")[1]))


def batch_arrays(streams):
    """All blocks have exactly L_BLK frames -> dense (B, L) arrays; decisions as (stream, event-before, ticks-since)."""
    ids = np.stack([s["id"] for s in streams])
    nib = np.stack([s["nib"] for s in streams])
    et = np.stack([s["et"] for s in streams])
    gap = np.diff(np.concatenate([np.full((len(streams), 1), -1), et], 1), axis=1) - 1
    qmap = np.zeros_like(ids)
    for i, s in enumerate(streams):
        qmap[i, s["dev"] - 1] = s["dq"]
    return ids, nib, et, gap, qmap


def forward_feats(m, streams, chunk_cb=None, grad=False):
    """Per-stream decision features (float twins). Decision before frame i reads the state after frame i-1, then the
    idle factor for the dt - et[i-1] silent ticks up to the decision tick. chunk_cb(f, dq, dj, y) -> TBPTT step."""
    T = torch_mods()
    torch = T["torch"]
    B = len(streams)
    ids, nib, et, gap, qmap = batch_arrays(streams)
    E = [s["dev"] - 1 for s in streams]
    Ns = [s["dt"] - s["et"][e] for s, e in zip(streams, E)]
    res = [None] * B
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        if m.kind == "state":
            S = torch.zeros(B, DK, DK)
        else:
            h = torch.zeros(1, B, m.h)
        for a in range(0, L_BLK, CH_EV):
            z = a + CH_EV
            if m.kind == "state":
                V = m.values(torch.from_numpy(nib[:, a:z]))
                I = m.idle(torch.from_numpy(gap[:, a:z].astype(np.float32)))
                reads = []
                for t in range(a, z):
                    S = m.step(S, torch.from_numpy(ids[:, t]), V[:, t - a], I[:, t - a])
                    reads.append(m.read(S, torch.from_numpy(qmap[:, t])))
                Y = torch.stack(reads, 1)
            else:
                x = m.inputs(torch.from_numpy(ids[:, a:z]), torch.from_numpy(nib[:, a:z]), torch.from_numpy(bucket(gap[:, a:z])))
                Y, h = m.gru(x, h)
            ii, tt, nn_, own = [], [], [], []
            for i in range(B):
                sel = np.flatnonzero((E[i] >= a) & (E[i] < z))
                if len(sel):
                    ii.append(np.full(len(sel), i))
                    tt.append(E[i][sel] - a)
                    nn_.append(Ns[i][sel])
                    own.append((i, sel))
            if ii:
                ii, tt, nn_ = (np.concatenate(x_) for x_ in (ii, tt, nn_))
                f = Y[torch.from_numpy(ii), torch.from_numpy(tt)]
                if m.kind == "state":
                    f = f * m.idle(torch.from_numpy(nn_.astype(np.float32)))[:, None]
                else:
                    f = torch.cat([f, m.remb(torch.from_numpy(bucket(nn_)))], -1)
                if chunk_cb:
                    sq = [(streams[i], sel) for i, sel in own]
                    chunk_cb(f, *(torch.from_numpy(np.concatenate([s[k][sel] for s, sel in sq])) for k in ("dq", "dj", "dc")))
                if not grad:
                    o = 0
                    for i, sel in own:
                        res[i] = f[o:o + len(sel)].detach() if res[i] is None else torch.cat([res[i], f[o:o + len(sel)].detach()])
                        o += len(sel)
            if m.kind == "state":
                S = S.detach()
            else:
                h = h.detach()
    fd = m.ro.l1.in_features - QID - QJ
    return [r if r is not None else torch.zeros(0, fd) for r in res]


def predict(m, feats, streams, quant):
    torch = torch_mods()["torch"]
    with torch.no_grad():
        return [m.ro(f, torch.from_numpy(s["dq"]), torch.from_numpy(s["dj"]), quant=quant).argmax(-1).numpy() if len(f) else np.zeros(0, np.int64)
                for f, s in zip(feats, streams)]


def calibrate_readout(m, feats, streams):
    torch = torch_mods()["torch"]
    with torch.no_grad():
        z = torch.cat([torch.cat([f, m.ro.qid(torch.from_numpy(s["dq"])), m.ro.qj(torch.from_numpy(s["dj"]))], -1) for f, s in zip(feats, streams)])
        m.ro.qin = float(torch.quantile(z.abs().flatten()[:2_000_000], 0.999).clamp(min=1e-6) / 127)
        h = torch.relu(m.ro.l1(z))
        m.ro.qh = float(torch.quantile(h.flatten()[:2_000_000], 0.999).clamp(min=1e-6) / 127)


_POOL = {}


def pool(name):
    """Fixed seeded block sets shared by every family and seed (identical inputs)."""
    if name not in _POOL:
        p = f"{CACHE}/blocks_{name}.pkl"
        if os.path.exists(p):  # our own VM-local cache (never shipped)
            import pickle
            with open(p, "rb") as f:
                _POOL[name] = pickle.load(f)
        else:
            import pickle
            _POOL[name] = make_blocks(*{"train": ("train", N_POOL), "val": ("val", N_VAL_BLK), "test": ("test", N_TEST_BLK)}[name])
            with open(p, "wb") as f:
                pickle.dump(_POOL[name], f)
    return _POOL[name]


def acc_of(pred, streams):
    y = np.concatenate([s["dc"] for s in streams])
    p = np.concatenate(pred)
    lag = np.concatenate([s["dlag"] for s in streams])
    out = {"n": int(len(y)), "acc": float((p == y).mean())}
    out["acc_by_lag"] = {f"{a}-{b - 1}" if b < 1 << 29 else f">={a}": (float((p[(lag >= a) & (lag < b)] == y[(lag >= a) & (lag < b)]).mean()) if ((lag >= a) & (lag < b)).any() else None,
                                                                         int(((lag >= a) & (lag < b)).sum())) for a, b in LAG_BUCKETS}
    return out


def train(fam, seed):
    T = torch_mods()
    torch, F = T["torch"], T["F"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = pool("train"), pool("val")
    m = build(fam)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    os.makedirs(CKDIR, exist_ok=True)
    ck = f"{CKDIR}/{fam}_s{seed}{TAG}.pt"
    curve, best, t0 = [], (-1.0, -1), time.time()

    def cb(f, dq, dj, y):
        loss = F.cross_entropy(m.ro(f, dq, dj), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        cb.losses.append(float(loss.detach()))

    n_ep = EPOCHS
    for ep in range(n_ep):
        cb.losses = []
        order = rng.choice(len(tr), N_TR_EPOCH, replace=False)
        for b0 in range(0, N_TR_EPOCH, BATCH):
            forward_feats(m, [tr[i] for i in order[b0:b0 + BATCH]], chunk_cb=cb, grad=True)
        mv = acc_of(predict(m, forward_feats(m, va), va, False), va)
        curve.append({"epoch": ep, "loss": float(np.mean(cb.losses)), "val_acc": mv["acc"], "t_s": round(time.time() - t0, 1)})
        print(fam, seed, curve[-1], flush=True)
        if mv["acc"] > best[0]:
            best = (mv["acc"], ep)
            torch.save(m.state_dict(), ck)
    jdump({"family": fam, "seed": seed, "tag": TAG, "lr": LR, "epochs": n_ep, "blocks_per_epoch": N_TR_EPOCH, "batch": BATCH, "tbptt_chunk": CH_EV,
           "best_epoch": best[1], "best_val_acc": best[0], "curve": curve, "train_s": round(time.time() - t0, 1),
           "params": int(sum(p.numel() for p in m.parameters())), "torch": torch.__version__, "ckpt_sha256": sha256_file(ck)},
          f"{OUT}/runs/train_{fam}_s{seed}{TAG}.json")


def load_model(fam, seed):
    torch = torch_mods()["torch"]
    m = build(fam)
    m.load_state_dict(torch.load(f"{CKDIR}/{fam}_s{seed}{TAG}.pt", weights_only=True))
    m.eval()
    return m


# ============================================================================ integer DN4 engine (skip-on) + dense tile oracle
def dn4_int_tables(m):
    """Freeze the float DN4 twin into integer tables: per arb_id (ki, ks, di, bj), per arb_id query (qi, qs), value encoder."""
    torch = torch_mods()["torch"]
    Q = t1a().qmod()
    with torch.no_grad():
        l2a, _ = m.levels(torch.arange(nid()))
        b = torch.round(5 * torch.sigmoid(m.B)).long().numpy()
        Kc, Qc, E = m.K.numpy(), m.Qk.numpy(), m.E.numpy().astype(np.float64)
    di = np.array([int(np.argmin(np.abs(Q.LOG2A[:Q.NODECAY + 1] - x))) for x in l2a.numpy() * 65536], dtype=np.int64)
    ki, ks = Q.m4.topk_i(Kc, K_TOP)
    qi, qs = Q.m4.topk_i(Qc, K_TOP)
    return {"ki": ki.astype(np.int64), "ks": ks.astype(np.int64), "di": di, "bj": b.astype(np.int64),
            "qi": qi.astype(np.int64), "qs": qs.astype(np.int64), "E": E}


def int_values(LUT, nib):
    """Value encoder: Q.16 int of 2 tanh(sum_j E[j, nib_j]) (16 LUT rows + adder tree + tanh LUT), clipped to +-2."""
    v = 2 * np.tanh(LUT["E"][np.arange(16), nib].sum(-2))
    return np.clip(np.rint(v * 65536), -(2 << 16), 2 << 16).astype(np.int64)


def int_read_q(M, lam, idx, qi, qs):
    """Per-stream query read (qi, qs: (n, K)); same arithmetic as the T1-A int_read."""
    Q = t1a().qmod()
    e, f = Q.CFG.ef(lam[idx])
    rows = np.take_along_axis(M[idx], np.broadcast_to(qi[..., None], qi.shape + (DK,)), 1)
    return Q.scale(np.where(qs[..., None] > 0, rows, -rows).sum(1), f, e - int(round(math.log2(K_TOP))))


def skip_on(streams, LUT, want_digest=False):
    """Event-driven integer DN4: per frame one exact idle jump + one event step; per decision one jump + one read."""
    A = t1a()
    Q = A.qmod()
    B = len(streams)
    ids, nib, et, _, _ = batch_arrays(streams)
    dmap = np.full((B, L_BLK), -1, np.int64)
    for i, s in enumerate(streams):
        dmap[i, s["dev"]] = np.arange(len(s["dev"]))
    M = np.zeros((B, DK, DK), dtype=np.int64)
    lam = np.full(B, Q.CANON, dtype=np.int64)
    Bh = np.zeros(B, dtype=np.int64)
    tau = np.full(B, -1, dtype=np.int64)
    reads = [np.zeros((len(s["dc"]), DK), np.int64) for s in streams]
    dig = [dict() for _ in streams]
    st = {"wakes": 0, "reads": 0, "idle_deaths": 0, "event_deaths": 0, "rescales": 0, "max_idle_gap": 0, "silent_decision_ticks": 0}
    allb = np.arange(B)
    for i in range(L_BLK):
        dd = np.flatnonzero(dmap[:, i] >= 0)
        if len(dd):
            n = np.zeros(B, np.int64)
            dt = et[dd, i] - 1
            n[dd] = dt - tau[dd]
            st["silent_decision_ticks"] += int((n[dd] > 0).sum())
            lam, Bh, nd = A.idle_jump(M, lam, Bh, n)
            st["idle_deaths"] += nd
            cq = ids[dd, i]
            y = int_read_q(M, lam, dd, LUT["qi"][cq], LUT["qs"][cq])
            for r_, b in enumerate(dd):
                reads[b][dmap[b, i]] = y[r_]
                if want_digest:
                    dig[b][int(dt[r_])] = A.digest(M[b], lam[b], Bh[b])
            tau[dd] = dt
            st["reads"] += len(dd)
        n = et[:, i] - tau - 1
        assert (n >= 0).all()
        st["max_idle_gap"] = max(st["max_idle_gap"], int(n.max()))
        lam, Bh, nd = A.idle_jump(M, lam, Bh, n)
        st["idle_deaths"] += nd
        c = ids[:, i]
        d1, r1 = A.ev_step(M, lam, Bh, allb, LUT["ki"][c], LUT["ks"][c], int_values(LUT, nib[:, i]), LUT["di"][c], LUT["bj"][c])
        st["event_deaths"] += d1
        st["rescales"] += r1
        st["wakes"] += B
        if want_digest:
            for b in range(B):
                dig[b][int(et[b, i])] = A.digest(M[b], lam[b], Bh[b])
        tau = et[:, i].copy()
    n_end = np.array([s["n"] - 1 for s in streams]) - tau
    lam, Bh, nd = A.idle_jump(M, lam, Bh, n_end)
    st["idle_deaths"] += nd
    return reads, dig, [A.digest(M[b], lam[b], Bh[b]) for b in range(B)], st


def dense_tile_oracle(s, LUT, want):
    """Repo tile model dn_unbuf_b16 stepped on EVERY 100 us tick (silent tick = di IDLE_DI, bj = 5, no write)."""
    A = t1a()
    Q = A.qmod()
    L, Tn = len(s["et"]), s["n"]
    code = np.full(Tn, L, dtype=np.int64)
    code[s["et"]] = np.arange(L)
    c = s["id"]
    ki = np.vstack([LUT["ki"][c], np.arange(K_TOP)[None]])
    ks = np.vstack([LUT["ks"][c], np.ones((1, K_TOP), np.int64)])
    v = np.vstack([int_values(LUT, s["nib"]), np.zeros((1, DK), np.int64)])
    di = np.append(LUT["di"][c], A.IDLE_DI)
    bj = np.append(LUT["bj"][c], 5)
    nd = len(s["dc"])
    qcode = np.full(Tn, nd, dtype=np.int64)
    qcode[s["dt"]] = np.arange(nd)
    qi = np.vstack([LUT["qi"][s["dq"]], LUT["qi"][0][None]])
    qs = np.vstack([LUT["qs"][s["dq"]], LUT["qs"][0][None]])
    tr = {"ki": A._Lazy(ki, code), "ks": A._Lazy(ks, code), "v": A._Lazy(v, code), "di": A._Lazy(di, code), "bj": A._Lazy(bj, code),
          "qi": A._Lazy(qi, qcode), "qs": A._Lazy(qs, qcode)}
    ys, dg, _, _, _ = Q.dn_unbuf_b16(tr, DK, K_TOP)
    ys = np.asarray(ys)
    return {"y_dec": ys[s["dt"]], "dig": {int(t): dg[t] for t in want}, "end": dg[-1]}


def stretch_block(s, factor_every=97, gap=40000):
    """Directed (synthetic timing, real frames): insert idle gaps of `gap` ticks every `factor_every` frames so the idle
    closed form crosses the dead-state rule; queries recomputed so each decision tick stays one tick before its frame."""
    s = dict(s)
    add = np.zeros(L_BLK, np.int64)
    add[::factor_every] = gap
    add[0] = 0
    s["et"] = s["et"] + np.cumsum(add)
    s["dt"] = s["et"][s["dev"]] - 1
    s["n"] = int(s["et"][-1]) + 1 + gap
    return s


def oracle_check(seed, nblk=None):
    nblk = nblk or int(os.environ.get("CAN_ORACLE_BLK", "8"))
    m = load_model("DN4", seed)
    LUT = dn4_int_tables(m)
    te = pool("test")[:nblk]
    cases = [("real_test_block", s) for s in te] + [("directed_stretched_gaps", stretch_block(te[0]))]
    per, tot = [], {"reads_compared": 0, "read_mismatch": 0, "digests_compared": 0, "digest_mismatch": 0, "end_mismatch": 0, "ticks": 0}
    stats = {}
    for kind, s in cases:
        reads, dig, end, st = skip_on([s], LUT, want_digest=True)
        o = dense_tile_oracle(s, LUT, sorted(dig[0]))
        mr = int((reads[0] != o["y_dec"]).any(1).sum())
        md = int(sum(dig[0][t] != o["dig"][t] for t in dig[0]))
        me = int(end[0] != o["end"])
        per.append({"kind": kind, "cap": s["cap"], "start": s["start"], "ticks": s["n"], "events": L_BLK, "decisions": len(s["dc"]),
                    "read_mismatch": mr, "digests": len(dig[0]), "digest_mismatch": md, "end_mismatch": me, "skip_on_stats": st})
        tot["reads_compared"] += len(s["dc"])
        tot["read_mismatch"] += mr
        tot["digests_compared"] += len(dig[0])
        tot["digest_mismatch"] += md
        tot["end_mismatch"] += me
        tot["ticks"] += s["n"]
        for k, v in st.items():
            stats[k] = max(stats.get(k, 0), v) if k == "max_idle_gap" else stats.get(k, 0) + v
        print(kind, s["cap"], s["start"], "ticks", s["n"], "mismatch", mr, md, me, flush=True)
    tot["pass"] = tot["read_mismatch"] == 0 and tot["digest_mismatch"] == 0 and tot["end_mismatch"] == 0
    tot["death_path_exercised"] = stats.get("idle_deaths", 0) > 0
    tot["rescale_path_exercised"] = stats.get("rescales", 0) > 0
    return {"seed": seed, "totals": tot, "aggregate_skip_on_stats": stats, "cases": per,
            "scope": "extended B16 software tile (di=17 idle transition is NOT in the frozen M10b RTL); dn_unbuf_b16 stepped on every tick",
            "lut_sha256": hashlib.sha256(b"".join(np.ascontiguousarray(LUT[k], dtype="<i8").tobytes() for k in sorted(LUT) if k != "E")
                                         + np.ascontiguousarray(LUT["E"]).tobytes()).hexdigest()}


# ============================================================================ deployed evaluation
def int8_gru_feats(m, streams):
    """W8A8 fake-quant event GRU (int8 weights/embeddings/hidden state; float gate nonlinearities as LUTs), batched."""
    T = torch_mods()
    torch, fq_w = T["torch"], T["fq_w"]
    g = m.gru
    Wi, Wh = fq_w(g.weight_ih_l0.detach()), fq_w(g.weight_hh_l0.detach())
    bi, bh = g.bias_ih_l0.detach(), g.bias_hh_l0.detach()
    H, B = m.h, len(streams)
    ids, nib, et, gap, _ = batch_arrays(streams)
    with torch.no_grad():
        X = m.inputs(torch.from_numpy(ids), torch.from_numpy(nib), torch.from_numpy(bucket(gap)), quant=True)
        GI = X @ Wi.T + bi
        h = torch.zeros(B, H)
        hs = torch.zeros(B, L_BLK, H)
        for t in range(L_BLK):
            gh = h @ Wh.T + bh
            r_ = torch.sigmoid(GI[:, t, :H] + gh[:, :H])
            z = torch.sigmoid(GI[:, t, H:2 * H] + gh[:, H:2 * H])
            n_ = torch.tanh(GI[:, t, 2 * H:] + r_ * gh[:, 2 * H:])
            h = torch.round(((1 - z) * n_ + z * h) * 127).clamp(-127, 127) / 127
            hs[:, t] = h
        remb = fq_w(m.remb.weight.detach())
        out = []
        for i, s in enumerate(streams):
            e = s["dev"] - 1
            out.append(torch.cat([hs[i, torch.from_numpy(e)], remb[torch.from_numpy(bucket(s["dt"] - s["et"][e]))]], -1))
    return out


def prior_baseline():
    """No-memory reference: majority target per (arb_id, byte) over the train pool queries."""
    tr, te = pool("train"), pool("test")
    cnt = {}
    for s in tr:
        for a, j, y in zip(s["dq"].tolist(), s["dj"].tolist(), s["dc"].tolist()):
            cnt.setdefault((a, j), np.zeros(16, np.int64))[y] += 1
    gl = np.bincount(np.concatenate([s["dc"] for s in tr]), minlength=16).argmax()
    pred = [np.array([cnt[(a, j)].argmax() if (a, j) in cnt else gl for a, j in zip(s["dq"].tolist(), s["dj"].tolist())], np.int64) for s in te]
    return acc_of(pred, te)


def evaluate(fam, seed):
    torch = torch_mods()["torch"]
    m = load_model(fam, seed)
    cal, va, te = pool("train")[:16], pool("val"), pool("test")
    if fam == "DN4":
        LUT = dn4_int_tables(m)

        def feats(streams):
            rd, _, _, st = skip_on(streams, LUT)
            feats.st = st
            return [torch.from_numpy(np.left_shift(r, 4).astype(np.float32) / 65536.0) for r in rd]
        label = "integer DN4 (dn_unbuf_b16 arithmetic via T1-A ev_step/idle_jump; skip-on == dense tile by oracle) + INT8 readout"
    elif fam == "GDN":
        feats = lambda streams: forward_feats(m, streams)  # noqa: E731
        label = "FP32 GDN head + INT8 readout"
    else:
        feats = lambda streams: int8_gru_feats(m, streams)  # noqa: E731
        label = "INT8 (W8A8 fake-quant) event-driven GRU + INT8 readout"
    calibrate_readout(m, feats(cal), cal)
    out = {"family": fam, "seed": seed, "deployed_path": label, "readout_int8_scales": [m.ro.qin, m.ro.qh]}
    for nm, streams in (("val", va), ("test", te)):
        P = predict(m, feats(streams), streams, True)
        out[nm] = acc_of(P, streams)
        if nm == "test":
            out["test_per_block_correct"] = [int((p == s["dc"]).sum()) for p, s in zip(P, streams)]
            Pd = P
            if fam == "DN4":
                out["skip_on_stats_test"] = feats.st
    if fam in ("DN4", "GDN"):
        Pf = predict(m, forward_feats(m, te), te, False)
        out["test_float_twin"] = acc_of(Pf, te)
        out["test_int_vs_float_pred_agreement"] = float(np.mean(np.concatenate(Pf) == np.concatenate(Pd)))
    jdump(out, f"{OUT}/runs/eval_{fam}_s{seed}{TAG}.json")
    print(fam, seed, "test acc", out["test"]["acc"], flush=True)
    return out


# ============================================================================ energy ledger
LEAK16_W, LEAK64_W = 1.294e-6, 5.176e-6    # INT8 MAC tile leakage at 16 / 64 lanes (T1-A audit sensitivity anchors)


def fam_costs(fam):
    A = t1a()
    BIT, CELL, MAC = A.BIT_READ_J, A.CELL_CYC_J, A.I8_MAC_J
    e_timer = A.TIMER_CELLS * CELL
    e_wake = A.WAKE_CELLS * CELL + A.E_ICG_CYC
    ro_in = (DK if fam in ("DN4", "GDN") else int(fam.split("ED")[1]) + 8) + QID + QJ
    e_ro = (ro_in * 64 + 64 * NCLS) * (MAC + 8 * BIT) + (QID + QJ) * 8 * BIT
    e_venc = (16 * DK * 16 + DK * 16) * BIT + 15 * DK * 16 * CELL       # 16 value rows + tanh LUT + adder tree (modeled)
    e_key = (K_TOP * 8 + 5 + 3) * BIT
    e_q = K_TOP * 8 * BIT
    if fam == "DN4":
        return {"e_event": A.DN_STEP_J + e_venc + e_key, "e_tick_silent": A.DN_STEP_J, "e_read": A.DN_STEP_J + e_q, "t_step": A.T_STEP,
                "p_ret": A.P_RET, "p_on": A.DN_IDLE_ON_W, "e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake}
    if fam == "GDN":
        return {"e_event": A.GDN40_STEP_J + e_venc + DK * 16 * 2 * BIT, "e_tick_silent": A.GDN40_STEP_J, "e_read": A.GDN40_STEP_J + DK * 16 * BIT,
                "t_step": A.GDN40_STEP_CYC / A.F_HZ, "p_ret": A.SLICE_RET_W + A.GDN40_TILE_LEAK_W, "p_on": A.GDN_IDLE_ON_W,
                "e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake}
    h = int(fam.split("ED")[1])
    din = EMB_ID + EMB_NIB + 8
    macs = 3 * h * (h + din) + 6 * h
    e_in = (EMB_ID * 8 + 16 * EMB_NIB * 8 + 8 * 8) * BIT + 15 * EMB_NIB * 8 * CELL
    e_step = macs * (MAC + 8 * BIT) + e_in + 4 * h * CELL * 200
    return {"e_event": e_step, "e_tick_silent": e_step, "e_read": 0.0, "t_step": macs / 64 / A.F_HZ, "p_ret": h * A.RET_W_PER_BYTE,
            "p_on": None, "e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake, "macs_per_step": macs}


def stream_energy(fam, mode, s, policy="CG_RET", leak_w=0.0, dyn_x=1.0):
    A = t1a()
    c = fam_costs(fam)
    T, nev, ndec = s["n"], L_BLK, len(s["dc"])
    tick = TICK_US * 1e-6
    enc = T * A.ENC_CELLS * A.CELL_CYC_J
    if mode == "always":
        n_steps, e_dyn, extra = T, nev * c["e_event"] + (T - nev) * c["e_tick_silent"], 0.0
    else:
        n_steps, e_dyn = nev, nev * c["e_event"]
        dec_silent = int((~np.isin(s["dt"], s["et"])).sum())
        extra = T * c["e_timer"] + (nev + dec_silent) * c["e_wake"]
    e_dyn *= dyn_x
    e_read = ndec * (c["e_read"] + c["e_ro"])
    busy = n_steps * c["t_step"] + ndec * (c["t_step"] if c["e_read"] else 0)
    idle_s = max(T * tick - busy, 0.0)
    p_idle = c["p_ret"] if policy == "CG_RET" else (c["p_on"] + A.SLICE_RET_W)
    leak = leak_w * T * tick
    return {"J": e_dyn + e_read + extra + enc + idle_s * p_idle + leak, "dyn": e_dyn, "reads": e_read, "timer_wake": extra, "encoder": enc,
            "idle": idle_s * p_idle, "gru_tile_leak": leak, "seconds": T * tick, "busy_s": busy}


def ledger():
    te = pool("test")
    fams = [f for f in FAMILIES if all(os.path.exists(f"{OUT}/runs/eval_{f}_s{s}.json") for s in SEEDS)]
    E = {f: {s: jload(f"{OUT}/runs/eval_{f}_s{s}.json") for s in SEEDS} for f in fams}
    acc = {f: {"test_acc": [E[f][s]["test"]["acc"] for s in SEEDS], "val_acc": [E[f][s]["val"]["acc"] for s in SEEDS],
               "acc_by_lag_seed0": E[f][0]["test"]["acc_by_lag"]} for f in fams}
    for f in fams:
        acc[f]["test_acc_mean"] = float(np.mean(acc[f]["test_acc"]))
        if "test_float_twin" in E[f][0]:
            acc[f]["float_twin_test_acc"] = [E[f][s]["test_float_twin"]["acc"] for s in SEEDS]
            acc[f]["int_vs_float_agreement"] = [E[f][s]["test_int_vs_float_pred_agreement"] for s in SEEDS]
    rows = {"DN4_skip_on": ("DN4", "event", {}), "DN4_skip_off": ("DN4", "always", {}), "GDN40_always": ("GDN", "always", {}),
            "GDN40_event": ("GDN", "event", {})}
    for f in fams:
        if f.startswith("GRU"):
            rows[f + "_int8_event"] = (f, "event", {})
            rows[f + "_int8_event_leak16"] = (f, "event", {"leak_w": LEAK16_W})
            rows[f + "_int8_event_leak64_dyn2x"] = (f, "event", {"leak_w": LEAK64_W, "dyn_x": 2.0})
    ER = {}
    for nm, (f, mode, kw) in rows.items():
        if f not in fams:
            continue
        for pol in ("CG_RET", "ALWAYS_ON"):
            if pol == "ALWAYS_ON" and f.startswith("GRU"):
                continue
            per = [stream_energy(f, mode, s, pol, **kw) for s in te]
            corr = np.mean([E[f][sd]["test_per_block_correct"] for sd in SEEDS], 0)
            J = np.array([p["J"] for p in per])
            secs = sum(p["seconds"] for p in per)
            ER[f"{nm}|{pol}"] = {"family": f, "mode": mode, "policy": pol, "repricing": kw, "J_total": float(J.sum()), "seconds": secs,
                                 "W_avg": float(J.sum() / secs), "correct_mean_over_seeds": float(corr.sum()),
                                 "J_per_correct": float(J.sum() / max(corr.sum(), 1e-9)),
                                 "terms_J": {k: float(sum(p[k] for p in per)) for k in ("dyn", "reads", "timer_wake", "encoder", "idle", "gru_tile_leak")},
                                 "per_block_J": J.tolist(), "per_block_correct": corr.tolist()}

    def ratio(a, b):
        """comparator J/correct over DN4-row J/correct, with test-block bootstrap."""
        Aa, Bb = ER[a], ER[b]
        jc = Bb["J_per_correct"] / Aa["J_per_correct"]
        ix = np.random.default_rng(1).integers(0, len(te), (10000, len(te)))
        bj = np.array(Bb["per_block_J"])[ix].sum(1) / np.maximum(np.array(Bb["per_block_correct"])[ix].sum(1), 1e-9)
        aj = np.array(Aa["per_block_J"])[ix].sum(1) / np.maximum(np.array(Aa["per_block_correct"])[ix].sum(1), 1e-9)
        r_ = bj / aj
        return {"J_per_correct_x": float(jc), "block_95ci": [float(np.percentile(r_, 2.5)), float(np.percentile(r_, 97.5))]}

    on = "DN4_skip_on|CG_RET"
    R = {}
    if on in ER:
        for k in ER:
            if k != on and k.endswith("|CG_RET"):
                R[k.split("|")[0]] = ratio(on, k)
        R["DN4_skip_on_vs_skip_off_ALWAYS_ON"] = ratio("DN4_skip_on|ALWAYS_ON", "DN4_skip_off|ALWAYS_ON")
    cost = {f: fam_costs(f) for f in fams}
    burst = min(int(np.diff(s["et"]).min()) for s in te)
    dl = {f: {"worst_frame_busy_us": cost[f]["t_step"] * (2 if cost[f]["e_read"] else 1) * 1e6,
              "min_frame_spacing_ticks_test": burst, "tick_us": TICK_US,
              "deadline_miss_at_back_to_back_frames": bool(cost[f]["t_step"] * (2 if cost[f]["e_read"] else 1) > TICK_US * 1e-6)} for f in fams}
    out = {"accuracy": acc, "energy_rows": ER, "ratios_comparator_over_DN4_skip_on": R, "deadline": dl,
           "per_op_costs": cost,
           "pricing": {"dn_step": "M10b-route-v2 P64 head-step 1188.138 nJ (extracted + characterized)",
                       "gdn40_step": "M10b-route-v2 GDN-40 step 28029.891 nJ (extracted + characterized)",
                       "retention": "DN4 5.465 uW = characterized latch slices + extracted tile leakage (CG_RET)",
                       "always_on_idle": "extracted *_idle.rpt ungated idle power (ALWAYS_ON disclosure rows)",
                       "int8_mac": "30.68 pJ/MAC-slot, M5A post-placement VCD (pre-route anchor, modeled transfer)",
                       "gru_leakage_aware": "+1.294 uW (16-lane INT8 tile leakage) and +5.176 uW (64-lane) with 2x dynamic, charged over wall time",
                       "bit_read": "0.360 pJ/bit (v2 weight-fetch row; tagged modeled)",
                       "timer/wake/encoder/value-encoder adders": "modeled cell counts x routed DN per-cell-cycle energy",
                       "decision reads": "each DN4/GDN query read priced as one full head step (conservative)",
                       "gru_step_time": "MACs / 64 lanes at 25 MHz (modeled)"}}
    jdump(out, f"{OUT}/energy_ledger.json")
    return out


def summary():
    st0 = jload(f"{OUT}/stage0_pregate.json")
    L = ledger()
    acc = L["accuracy"]
    orc = {s: jload(f"{OUT}/oracle_check_s{s}.json")["totals"] for s in SEEDS if os.path.exists(f"{OUT}/oracle_check_s{s}.json")}
    pilot = {f: {k: v for k, v in a.items()} for f, a in acc.items()}
    prior = jload(f"{OUT}/pilot_prior_baseline.json") if os.path.exists(f"{OUT}/pilot_prior_baseline.json") else None
    sens = {os.path.basename(p)[5:-5]: {"test_acc": jload(p)["test"]["acc"], "val_acc": jload(p)["val"]["acc"],
                                        "train": {k: v for k, v in jload(p.replace("/eval_", "/train_")).items() if k in ("epochs", "best_epoch", "best_val_acc", "train_s", "tag")}}
            for p in sorted(__import__("glob").glob(f"{OUT}/runs/eval_*_s*_*.json"))}
    jdump({"families": pilot, "prior_baseline_no_memory": prior, "seeds": SEEDS, "lr": LR,
           "gru_long_training_sensitivity": sens,
           "train_runs": {f"{f}_s{s}": jload(f"{OUT}/runs/train_{f}_s{s}.json") for f in FAMILIES for s in SEEDS
                          if os.path.exists(f"{OUT}/runs/train_{f}_s{s}.json")}}, f"{OUT}/pilot_results.json")
    jdump({"per_seed": orc, "pass": bool(orc) and all(v["pass"] for v in orc.values())}, f"{OUT}/oracle_check.json")
    dn = acc["DN4"]["test_acc_mean"]
    gap = {f: 100 * (dn - acc[f]["test_acc_mean"]) for f in acc if f != "DN4"}
    R = L["ratios_comparator_over_DN4_skip_on"]
    qual = [f for f in acc if f.startswith("GRU") and acc[f]["test_acc_mean"] >= dn - 0.02]
    smallest = min(qual, key=lambda f: int(f.split("ED")[1])) if qual else None
    wall = all(f in gap and gap[f] >= 10 for f in ("GRU_ED32", "GRU_ED64"))
    e_gru = R[f"{smallest}_int8_event"]["J_per_correct_x"] if smallest else None
    e_gru_leak = R[f"{smallest}_int8_event_leak64_dyn2x"]["J_per_correct_x"] if smallest else None
    e_gdn = R["GDN40_event"]["J_per_correct_x"]
    oracle_ok = bool(orc) and all(v["pass"] for v in orc.values())
    data_ok = st0["gate"]["pass"]
    energy_win = (e_gdn >= 2.0) and (smallest is None or (e_gru >= 2.0 and e_gru_leak >= 2.0))
    kill = any(f in gap and gap[f] <= 5 for f in ("GRU_ED32", "GRU_ED64")) or (smallest is not None and e_gru < 1.0)
    # secondary (not a gate): energy per correct answer ABOVE the no-memory prior, i.e. per memory-attributable answer
    ER = L["energy_rows"]
    nq = st0["query_stats"]["test"]["queries"]
    pa = prior["acc"] if prior else 0.0

    def j_mem(row):
        f = ER[row]["family"]
        ex = (acc[f]["test_acc_mean"] - pa) * nq
        return ER[row]["J_total"] / ex if ex > 0 else float("inf")
    jm_dn4 = j_mem("DN4_skip_on|CG_RET")
    mem_x = {k.split("|")[0]: j_mem(k) / jm_dn4 for k in ER if k.endswith("|CG_RET") and k != "DN4_skip_on|CG_RET"}
    if data_ok and wall and energy_win and oracle_ok:
        verdict = "STRONG_PASS"
    elif wall and e_gdn >= 10:
        verdict = "PARTIAL"
    elif kill:
        verdict = "CLEAN_KILL"
    else:
        verdict = "INCONCLUSIVE"
    S = {"milestone": "T1-A2-CAN real CAN-bus multi-ECU associative-memory screen (ORNL ROAD ambient)",
         "verdict": verdict,
         "criteria": {"real_dataset_ge25_ecus_chrono_split": data_ok,
                      "capacity_wall_dn4_minus_ed32_ed64_pp": {k: gap.get(k) for k in ("GRU_ED32", "GRU_ED64")}, "capacity_wall": wall,
                      "quality_qualified_grus_within_2pp": qual, "smallest_qualified_gru": smallest,
                      "energy_x_vs_smallest_qualified_gru": e_gru, "energy_x_vs_smallest_qualified_gru_leak64_dyn2x": e_gru_leak,
                      "energy_x_vs_gdn40_event": e_gdn, "energy_x_vs_gdn40_always": R["GDN40_always"]["J_per_correct_x"],
                      "energy_win_ge2x_both": energy_win, "oracle_zero_mismatch": oracle_ok,
                      "kill_condition_met": kill},
         "secondary_J_per_memory_attributable_correct_x": {"definition": "comparator J / ((acc - prior_acc) * queries) over the same for DN4 skip-on",
                                                           "ratios": mem_x},
         "raw_J_per_correct_x_vs_unqualified_grus": {f: R[f"{f}_int8_event"]["J_per_correct_x"] for f in acc if f.startswith("GRU")},
         "test_acc_mean": {f: a["test_acc_mean"] for f, a in acc.items()},
         "dn4_minus_family_pp": gap,
         "prior_baseline_test_acc": prior["acc"] if prior else None,
         "gru_long_training_sensitivity_test_acc": {k: v["test_acc"] for k, v in sens.items()},
         "dataset_pooled": st0["pooled"], "query_stats_test": st0["query_stats"]["test"],
         "notes": ["di=17 idle transition is an extended B16 software tile, not frozen M10b RTL",
                   "energy is a trace-driven modeled ledger; no CAN hardware was synthesized",
                   "GRU energies use pre-route INT8 MAC anchors; leakage-aware rows add 16/64-lane tile leakage"]}
    jdump(S, f"{OUT}/summary.json")
    print(json.dumps(S, indent=1))


# ============================================================================ pipeline / manifest
def pipeline():
    t0 = time.time()
    jdump(prior_baseline(), f"{OUT}/pilot_prior_baseline.json")
    for fam in FAMILIES:
        for s in SEEDS:
            if not os.path.exists(f"{OUT}/runs/train_{fam}_s{s}.json"):
                train(fam, s)
            if not os.path.exists(f"{OUT}/runs/eval_{fam}_s{s}.json"):
                evaluate(fam, s)
            print("elapsed_min", round((time.time() - t0) / 60, 1), flush=True)
    for s in SEEDS:
        if not os.path.exists(f"{OUT}/oracle_check_s{s}.json"):
            jdump(oracle_check(s), f"{OUT}/oracle_check_s{s}.json")
    summary()
    print("pipeline_min", round((time.time() - t0) / 60, 1))


LEAK = re.compile(r"/(Users|home|root|content)/")
BANNED = (".pt", ".npy", ".npz", ".pkl", ".zip", ".log", ".csv")


def _files():
    out = []
    for r, _, fs in os.walk(OUT):
        for f in fs:
            p = os.path.join(r, f)
            if os.path.relpath(p, OUT) != "manifest.json":
                out.append(p)
    return sorted(out)


def post_audit_update():
    """Local-only post-audit update (zero VM compute): adds EXPLICIT_TABLE control & 230 us wire-frame deadline
    to energy_ledger.json and summary.json, and relabels CAN as a mechanism/operating-point demo (HOLD as flagship)."""
    A = t1a()
    L = jload(f"{OUT}/energy_ledger.json")
    S = jload(f"{OUT}/summary.json")
    st0 = jload(f"{OUT}/stage0_pregate.json")
    dn_row = L["energy_rows"]["DN4_skip_on|CG_RET"]
    secs = dn_row["seconds"]
    n_frames = st0["query_stats"]["test"]["frames"]
    n_queries = st0["query_stats"]["test"]["queries"]
    n_ids = st0["pooled"]["distinct_arb_id_all"]
    # Explicit 106 x 8 B = 848 B payload register file (100% exact by construction on all scored queries)
    table_bytes = n_ids * 8
    p_ret_table = table_bytes * A.RET_W_PER_BYTE
    e_ret_table = p_ret_table * secs
    e_rw_table = (n_frames * 64 + n_queries * 8) * A.BIT_READ_J
    e_core_table = e_ret_table + e_rw_table
    # Full-overhead sensitivity adding the same shared encoder + timer + wake charged to DN4
    e_shared_oh = dn_row["terms_J"]["encoder"] + dn_row["terms_J"]["timer_wake"]
    e_full_table = e_core_table + e_shared_oh
    j_dn_corr = dn_row["J_per_correct"]
    j_core_corr = e_core_table / n_queries
    j_full_corr = e_full_table / n_queries
    ext = {
        "description": "106 x 8 B = 848 B explicit per-arb_id payload register file (100% exact by construction at every lag)",
        "bytes": table_bytes,
        "test_acc_exact": 1.0,
        "correct_queries": n_queries,
        "core_before_addr_timer_wake_enc": {
            "retention_W": p_ret_table,
            "rw_access_W": e_rw_table / secs,
            "W_avg": e_core_table / secs,
            "J_total": e_core_table,
            "J_per_correct": j_core_corr,
            "table_over_DN4_J_per_correct_x": j_core_corr / j_dn_corr,
            "DN4_over_table_x": j_dn_corr / j_core_corr,
        },
        "with_shared_timer_wake_encoder": {
            "W_avg": e_full_table / secs,
            "J_total": e_full_table,
            "J_per_correct": j_full_corr,
            "table_over_DN4_J_per_correct_x": j_full_corr / j_dn_corr,
            "DN4_over_table_x": j_dn_corr / j_full_corr,
        },
        "note": "Modeled with identical repository retention-per-byte and bit-read constants; omits table addressing/control logic in core row.",
    }
    L["explicit_table_control"] = ext

    # Physical 500 kbit/s wire-frame deadline (~230 us burst) and mean inter-arrival (~418.2 us at 2,391 fps)
    wire_us = 230.0
    mean_interarrival_us = 1e6 / st0["pooled"]["fps_1s_p5_median_p95"][1]
    q_per_frame = n_queries / n_frames
    dl_phys = {}
    for f, d in L["deadline"].items():
        worst_us = d["worst_frame_busy_us"]
        # For DN4/GDN, worst_us = 2 * step_us; average active frame = (1 + q_per_frame) * step_us
        avg_us = (worst_us / 2.0) * (1.0 + q_per_frame) if f in ("DN4", "GDN") else worst_us
        dl_phys[f] = {
            "worst_frame_busy_us": worst_us,
            "avg_frame_busy_us": avg_us,
            "physical_wire_frame_us": wire_us,
            "mean_interarrival_us": mean_interarrival_us,
            "fits_230us_wire_frame": bool(worst_us <= wire_us),
            "fits_mean_interarrival": bool(avg_us <= mean_interarrival_us),
        }
    L["deadline_physical_wire_frame"] = dl_phys
    L["deadline_caveat"] = (
        "Original deadline block tested against the 100 us serializer grid (artifact of pushing 63.7% of logger-batched frames). "
        "Against a physical ~230 us 500 kbit/s wire frame, GRU-ED256 (150.7 us) fits; GDN-40 still misses both 230 us burst (500.7 us) "
        "and 418.2 us mean inter-arrival (433.6 us avg). Analytic service times omit readout/frontend/queuing latency."
    )
    jdump(L, f"{OUT}/energy_ledger.json")

    S["pre_registered_letter_verdict"] = S.get("pre_registered_letter_verdict", S.get("verdict"))
    S["verdict"] = "MECHANISM_DEMO_HOLD_AS_FLAGSHIP"
    S["audit_status"] = "CONDITIONAL PROMOTE for mechanism & operating-point analysis; HOLD as application flagship (Fable + Astra 2026-12-05)"
    S["explicit_table_control"] = {
        "bytes": table_bytes,
        "core_W_avg_uW": ext["core_before_addr_timer_wake_enc"]["W_avg"] * 1e6,
        "DN4_W_avg_uW": dn_row["W_avg"] * 1e6,
        "DN4_over_table_core_x": ext["core_before_addr_timer_wake_enc"]["DN4_over_table_x"],
        "DN4_over_table_with_shared_oh_x": ext["with_shared_timer_wake_encoder"]["DN4_over_table_x"],
    }
    S["deadline_physical_wire_frame"] = dl_phys
    S["audit_notes"] = [
        "Explicit 106 x 8 B = 848 B per-arb_id register file achieves 100% accuracy at every lag for ~0.177 uW core (~24,500x cheaper than DN4 4,337 uW; ~193x cheaper even charging shared timer/wake/encoder).",
        "Against a physical ~230 us wire frame, GRU-ED256 (150.7 us) fits; GDN-40 still misses both 230 us burst (500.7 us) and 418.2 us mean inter-arrival (433.6 us avg).",
        "DN4 recall drops below the 0.482 prior and GRU-ED256 (0.484) at lag 128-255 (0.457; 13% of test queries).",
        "DN4 seeds spread 0.865 vs 0.789, so true uncertainty on the 18.94x ratio vs GDN-40 is ~+-5% beyond the block-only CI [18.82, 19.07].",
        "Within-capture chronological split by frame index (one val/test logger timestamp tie at 38.183191 s); counts 106 distinct arb_ids (not mapped to physical ECUs).",
    ]
    jdump(S, f"{OUT}/summary.json")
    print(json.dumps({"verdict": S["verdict"], "explicit_table_control": S["explicit_table_control"],
                      "deadline_physical_wire_frame": dl_phys}, indent=1))


def manifest():
    files = {os.path.relpath(p, OUT): {"bytes": os.path.getsize(p), "sha256": sha256_file(p)} for p in _files()}
    jdump({"files": files, "total_bytes": sum(v["bytes"] for v in files.values()),
           "tool": TOOL, "tool_sha256_note": "provenance/ holds the exact tool revision that wrote each JSON (tool_sha256 field)"},
          f"{OUT}/manifest.json")
    print("manifest", len(files), "files")


def verify_manifest():
    """Local check: live tool + per-JSON writer provenance, hashes & sizes, no binaries/dotfiles/raw data/leaks, < 15 MB."""
    M = jload(f"{OUT}/manifest.json")
    errs = []
    if sha256_file(TOOL) != M.get("tool_sha256"):
        errs.append("live tool SHA-256 does not match manifest tool_sha256")
    for rel, v in M["files"].items():
        p = os.path.join(OUT, rel)
        if not os.path.exists(p):
            errs.append(f"missing {rel}")
        elif os.path.getsize(p) != v["bytes"] or sha256_file(p) != v["sha256"]:
            errs.append(f"sha/size mismatch {rel}")
    extra = set(os.path.relpath(p, OUT) for p in _files()) - set(M["files"])
    errs += [f"unlisted {e}" for e in sorted(extra)]
    for p in _files() + [f"{OUT}/manifest.json"]:
        bn = os.path.basename(p)
        if bn.startswith("._") or bn == ".DS_Store" or p.endswith(BANNED):
            errs.append(f"banned/hidden file {p}")
        with open(p, "rb") as f:
            if LEAK.search(f.read().decode("utf-8", "replace")):
                errs.append(f"absolute home path leak in {p}")
        if p.endswith(".json") and "/provenance/" not in p:
            j = jload(p)
            sh = j.get("tool_sha256") if isinstance(j, dict) else None
            prov = os.path.join(OUT, "provenance", f"bench_t1a2_can.{sh[:12]}.py") if sh else ""
            if not sh:
                errs.append(f"missing tool_sha256 in {p}")
            elif not os.path.exists(prov) or sha256_file(prov) != sh:
                errs.append(f"provenance SHA-256 mismatch for {sh[:12]} stamped in {p}")
    tot = sum(os.path.getsize(p) for p in _files())
    if tot >= 15 * 1024 * 1024:
        errs.append(f"results size {tot} >= 15 MB")
    for req in ("stage0_pregate.json", "pilot_results.json", "oracle_check.json",
                "oracle_check_s0.json", "oracle_check_s1.json", "energy_ledger.json", "summary.json"):
        if req not in M["files"]:
            errs.append(f"required file missing: {req}")
    orc = jload(f"{OUT}/oracle_check.json") if os.path.exists(f"{OUT}/oracle_check.json") else {}
    if sorted(int(k) for k in orc.get("per_seed", {})) != list(SEEDS) or not orc.get("pass"):
        errs.append("oracle_check.json missing required seeds or did not pass")
    if not any(r.startswith("provenance/") for r in M["files"]):
        errs.append("no provenance copy")
    print("verify-manifest:", "OK" if not errs else "FAIL", f"({len(M['files'])} files, {tot} bytes; full per-JSON provenance verified)")
    for e in errs:
        print("  ", e)
    return not errs


def smoke():
    """Timing smoke on 1 batch: one TBPTT pass + eval-path pieces (no files written outside the VM cache)."""
    T = torch_mods()
    torch, F = T["torch"], T["F"]
    tr = pool("train")[:BATCH]
    for fam in FAMILIES:
        m = build(fam)
        opt = torch.optim.AdamW(m.parameters(), lr=LR)

        def cb(f, dq, dj, y):
            loss = F.cross_entropy(m.ro(f, dq, dj), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        t0 = time.time()
        forward_feats(m, tr, chunk_cb=cb, grad=True)
        print(fam, "train batch s", round(time.time() - t0, 2), flush=True)
    m = build("DN4")
    LUT = dn4_int_tables(m)
    t0 = time.time()
    r, _, _, st = skip_on(tr[:8], LUT)
    print("skip_on 8 blocks s", round(time.time() - t0, 2), st, flush=True)
    t0 = time.time()
    s = tr[0]
    rd, dig, end, _ = skip_on([s], LUT, want_digest=True)
    o = dense_tile_oracle(s, LUT, sorted(dig[0]))
    print("oracle 1 block s", round(time.time() - t0, 2), "ticks", s["n"], "read mm", int((rd[0] != o["y_dec"]).any(1).sum()),
          "dig mm", sum(dig[0][t] != o["dig"][t] for t in dig[0]), "end mm", int(end[0] != o["end"]), flush=True)
    s2 = stretch_block(s)
    rd, dig, end, st = skip_on([s2], LUT, want_digest=True)
    o = dense_tile_oracle(s2, LUT, sorted(dig[0]))
    print("stretched: read mm", int((rd[0] != o["y_dec"]).any(1).sum()), "dig mm", sum(dig[0][t] != o["dig"][t] for t in dig[0]),
          "end mm", int(end[0] != o["end"]), st, flush=True)
    t0 = time.time()
    int8_gru_feats(build("GRU_ED256"), tr[:16])
    print("int8 gru256 16 blocks s", round(time.time() - t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train", nargs=2)
    ap.add_argument("--eval", nargs=2)
    ap.add_argument("--oracle", type=int)
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--post-audit", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    a = ap.parse_args()
    if a.stage0:
        stage0()
    if a.smoke:
        smoke()
    if a.train:
        train(a.train[0], int(a.train[1]))
    if a.eval:
        evaluate(a.eval[0], int(a.eval[1]))
    if a.oracle is not None:
        jdump(oracle_check(a.oracle), f"{OUT}/oracle_check_s{a.oracle}.json")
    if a.pipeline:
        pipeline()
    if a.ledger:
        ledger()
    if a.summary:
        summary()
    if a.post_audit:
        post_audit_update()
    if a.manifest:
        manifest()
    if a.verify_manifest:
        sys.exit(0 if verify_manifest() else 1)


if __name__ == "__main__":
    main()
