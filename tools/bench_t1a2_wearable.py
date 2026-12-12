#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track 1 T1-A2: always-on wearable / smart-glass VAD-gated episodic slot-memory screen.

REAL (measured) part: utterance timing from the AMI Meeting Corpus manual annotations 1.6.2 (segments/*.segments.xml,
  transcriber_start/end per speaker segment). 100 ms ticks. Room VAD = union of all speakers; own-voice VAD = one speaker.
  One memory-head event per utterance, at the utterance END tick (the frontend VAD/KWS/slot extractor is NOT modeled and
  NOT priced; it is identical for every family). Splits by meeting series (hash), so no speaker/series crosses splits.
STRUCTURED (synthetic) part: each utterance event is assigned a type by a seeded generator:
  WRITE(key,val) (overwrites allowed), NOISE(distractor token), QUERY(key) 10..200 events after that key's last write.
  Label = latest value if (query tick - last write tick) < TTL_TICKS (wall clock), else EXPIRED.
  (key,val) pairs are partitioned train/val/test: every test binding is a pair never seen in training.
MODELED part: the all-day wearable duty cycle (test meetings placed in a 16 h day, rest silent) and the long silent gaps
  injected into training windows.

Families (identical inputs, identical readout MLP in->64->NV+1, identical data/epochs/lr):
  DN4   integer B16 head 128x128 (dn_unbuf_b16 arithmetic via T1-A ev_step/idle_jump), exact n*dlambda idle skip,
        float STE twin for training. Keys top-8 +-1 (tied write/query), values 2*tanh, per-token decay/beta levels.
  GDN   FP32 gated delta rule 128x128 (quality), priced as routed integer GDN-40.
  GRU-EDh  W8A8 fake-quant GRU stepped on every utterance event (write/noise/query) + log2 gap-bucket input.
Energy anchors: M10b-route-v2 (imported constants from tools/bench_t1a_continuous_idle_skip.py).

  --stage0 | --train FAM K SEED | --eval FAM K SEED | --oracle | --ledger | --summary | --manifest | --verify-manifest
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np

OUT = os.environ.get("T1A2_OUT", "results/t1a2_wearable")
DATA = os.path.expanduser("~/app_wearable/data")
DATA_LABEL = "~/app_wearable/data"
CK = os.path.expanduser("~/app_wearable/ckpt")
TOOL = "tools/bench_t1a2_wearable.py"
REF_TOOL = "tools/bench_t1a_continuous_idle_skip.py"
AMI_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
TICK_S = 0.1
TTL_TICKS = 3000            # 5 min wall-clock binding lifetime (pre-registered)
NV, NN = 64, 32             # value vocabulary, distractor vocabulary
KS = (32, 64)
QMIN, QMAX = 10, 200        # query distance in events since the key's last write
P_QUERY, P_WRITE = 0.30, 0.35
WIN, DAY_TICKS, DAY_MEET_S = 320, 16 * 36000, 2 * 3600
FAMS = ("DN4", "GDN", "GRU_ED32", "GRU_ED64", "GRU_ED128", "GRU_ED256", "GRU_ED512")
SEEDS = (0, 1)
EPOCHS = int(os.environ.get("T1A2_EPOCHS", "12"))
LR, BATCH = float(os.environ.get("T1A2_LR", "3e-3")), int(os.environ.get("T1A2_BATCH", "8"))
THREADS = 2
DTB = 24
DK, K_TOP = 128, 8
LEAK16_W = 1.294143e-06      # rtl_xrac/rpt_i8/system_i8.json P_leak_W (16-lane INT8 MAC tile)


def t1a():
    sys.path.insert(0, os.path.dirname(os.path.abspath(REF_TOOL)))
    import bench_t1a_continuous_idle_skip as r  # read-only import (engine + anchors)
    return r


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdump(o, p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def jload(p):
    with open(p) as f:
        return json.load(f)


def pct(x, ps=(10, 50, 90, 99)):
    x = np.asarray(x, float)
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"mean": float(x.mean()), "n": int(len(x))}


# ---------------------------------------------------------------- Stage 0: real AMI timing
SEG = re.compile(r'transcriber_start="([0-9.]+)"\s+transcriber_end="([0-9.]+)"')


def ami_meetings():
    root = f"{DATA}/ami/segments"
    M = {}
    for p in sorted(glob.glob(f"{root}/*.segments.xml")):
        mt, spk = os.path.basename(p).split(".")[:2]
        with open(p, encoding="utf-8") as f:
            segs = [(float(a), float(b)) for a, b in SEG.findall(f.read())]
        M.setdefault(mt, {})[spk] = [s for s in segs if s[1] > s[0]]
    return {k: v for k, v in M.items() if sum(len(s) for s in v.values()) >= 50}


def split_of(mt):
    ser = re.match(r"[A-Z]{2}\d{4}", mt).group(0)
    h = int(hashlib.sha256(ser.encode()).hexdigest(), 16) % 10
    return "train" if h < 7 else ("val" if h == 7 else "test")


def meeting_trace(spk):
    allseg = [s for v in spk.values() for s in v]
    n = int(math.ceil(max(e for _, e in allseg) / TICK_S)) + 2
    room = np.zeros(n, bool)
    own = {}
    for k, v in spk.items():
        a = np.zeros(n, bool)
        for s, e in v:
            a[int(s / TICK_S):max(int(s / TICK_S) + 1, int(math.ceil(e / TICK_S)))] = True
        own[k] = a
        room |= a
    ends = np.sort(np.minimum((np.array([e for _, e in allseg]) / TICK_S).astype(np.int64), n - 1))
    for i in range(1, len(ends)):  # dedupe: one memory-head event per tick (bump collisions forward)
        if ends[i] <= ends[i - 1]:
            ends[i] = ends[i - 1] + 1
    n = max(n, int(ends[-1]) + 1)
    room = np.pad(room, (0, n - len(room)))
    return {"n": n, "room": room, "own": {k: np.pad(a, (0, n - len(a))) for k, a in own.items()}, "ev": ends,
            "dur": np.array([e - s for s, e in allseg])}


def stage0():
    r = t1a()
    z = f"{DATA}/ami_manual.zip"
    M = ami_meetings()
    per, durs, gaps, sil_gap = {}, [], [], []
    for mt, spk in sorted(M.items()):
        T = meeting_trace(spk)
        room = T["room"]
        d = np.diff(np.concatenate([[0], room.astype(np.int8), [0]]))
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        sil_gap += ((st[1:] - en[:-1]) * TICK_S).tolist()
        durs += T["dur"].tolist()
        gaps += (np.diff(T["ev"]) * TICK_S).tolist()
        per[mt] = {"split": split_of(mt), "ticks": T["n"], "minutes": T["n"] * TICK_S / 60, "utterances": int(len(T["ev"])),
                   "room_vad_silent_frac": float(1 - room.mean()),
                   "own_voice_silent_frac_by_speaker": {k: float(1 - a.mean()) for k, a in T["own"].items()},
                   "memory_head_silent_frac": float(1 - len(T["ev"]) / T["n"]),
                   "events_per_min": float(len(T["ev"]) / (T["n"] * TICK_S / 60))}
    P = list(per.values())
    own_all = [x for p in P for x in p["own_voice_silent_frac_by_speaker"].values()]
    meet_ticks = sum(p["ticks"] for p in P)
    room_act = sum((1 - p["room_vad_silent_frac"]) * p["ticks"] for p in P) / meet_ticks
    own_act = float(np.mean([1 - x for x in own_all]))
    ev_rate = sum(p["utterances"] for p in P) / meet_ticks  # events per tick inside meetings

    def ceiling(n_ticks, n_act):
        e_on, e_off = r.energy(n_ticks, n_act, TICK_S)
        return float(e_off / e_on)
    duty = {}
    for h in (0.5, 1, 2, 4, 8):
        T = DAY_TICKS
        mt_ = h * 36000
        duty[f"{h}h_meetings_per_16h_day"] = {
            "room_vad_silent_frac": 1 - room_act * mt_ / T, "own_voice_silent_frac": 1 - own_act * mt_ / T,
            "memory_head_silent_frac": 1 - ev_rate * mt_ / T,
            "skip_ceiling_x_memory_head_events": ceiling(T, int(ev_rate * mt_)),
            "skip_ceiling_x_if_waking_on_every_room_vad_tick": ceiling(T, int(room_act * mt_))}
    out = {"source": {"name": "AMI Meeting Corpus, manual annotations v1.6.2 (segments/*.segments.xml)", "url": AMI_URL,
                      "bytes": os.path.getsize(z), "sha256": sha256_file(z), "local_path": f"{DATA_LABEL}/ami_manual.zip",
                      "license": "CC BY 4.0 (AMI corpus)", "fields_used": "transcriber_start / transcriber_end per speaker segment"},
           "provenance_boundary": {
               "REAL_measured": "utterance onset/offset times per speaker (AMI manual segments) -> room-VAD / own-voice ticks, "
                                "utterance durations, inter-utterance gaps, event tick = utterance end",
               "STRUCTURED_synthetic": "event TYPE and CONTENT: WRITE(key,val)/NOISE/QUERY(key) assignment, K=32/64 keys, "
                                       f"NV={NV} values, NN={NN} distractors, TTL={TTL_TICKS} ticks, query distance {QMIN}-{QMAX} events",
               "MODELED": "all-day duty cycle (real meetings embedded in a 16 h silent day); long silent gaps injected into "
                          "training windows; frontend VAD/ASR/slot-extractor energy (excluded from every family)"},
           "tick_s": TICK_S, "n_meetings": len(per),
           "split_counts": {s: sum(p["split"] == s for p in P) for s in ("train", "val", "test")},
           "meeting_hours_total": meet_ticks * TICK_S / 3600,
           "room_vad_silent_frac": pct([p["room_vad_silent_frac"] for p in P]),
           "own_voice_silent_frac": pct(own_all),
           "memory_head_silent_frac": pct([p["memory_head_silent_frac"] for p in P]),
           "events_per_min": pct([p["events_per_min"] for p in P]),
           "utterance_duration_s": pct(durs), "inter_event_gap_s": pct(gaps, (10, 50, 90, 99, 99.9)),
           "room_silent_run_s": pct(sil_gap, (10, 50, 90, 99, 99.9)),
           "meeting_skip_ceiling_x_memory_head": ceiling(meet_ticks, int(ev_rate * meet_ticks)),
           "meeting_skip_ceiling_x_room_vad_ticks": ceiling(meet_ticks, int(room_act * meet_ticks)),
           "all_day_duty_cycle_MODELED": duty,
           "note": "Room VAD in AMI meetings is mostly ACTIVE (overlapping talkers); the high silence fractions belong to the "
                   "memory head (one event per utterance) and to own-voice VAD. All-day figures are a modeled composition.",
           "per_meeting": per}
    jdump(out, f"{OUT}/stage0_pregate.json")
    print(json.dumps({k: out[k] for k in ("n_meetings", "split_counts", "room_vad_silent_frac", "own_voice_silent_frac",
                                          "memory_head_silent_frac", "meeting_skip_ceiling_x_memory_head")}, indent=1))
    print(json.dumps(duty, indent=1))


# ---------------------------------------------------------------- Step 1: structured slot benchmark on real timing
def pair_split():
    rng = np.random.default_rng(777)
    lab = rng.permutation(np.repeat(np.array(["train", "train", "train", "train", "val", "test"]), 64 * NV // 6 + 1)[:64 * NV])
    return lab.reshape(64, NV)


def gen_stream(ticks, K, split, rng, n):
    """ticks: sorted unique event ticks (real). Returns item arrays: typ 0 WRITE / 1 NOISE / 2 QUERY, kt, vt, lab."""
    ok = pair_split() == split
    allowed = [np.flatnonzero(ok[k]) for k in range(K)]
    L = len(ticks)
    typ = np.zeros(L, np.int64)
    kt = np.zeros(L, np.int64)
    vt = np.zeros(L, np.int64)
    lab = np.full(L, -1, np.int64)
    lw_i = np.full(K, -10 ** 9)
    lw_t = np.zeros(K, np.int64)
    cur = np.zeros(K, np.int64)
    warm = rng.permutation(K)
    for i in range(L):
        u = rng.random()
        elig = np.flatnonzero((i - lw_i >= QMIN) & (i - lw_i <= QMAX))
        if i < K or (u >= P_QUERY and u < P_QUERY + P_WRITE) or (u < P_QUERY and not len(elig)):
            k = warm[i] if i < K else rng.integers(K)
            v = rng.choice(allowed[k])
            typ[i], kt[i], vt[i] = 0, k, v
            lw_i[k], lw_t[k], cur[k] = i, ticks[i], v
        elif u < P_QUERY:
            k = rng.choice(elig)
            typ[i], kt[i], vt[i] = 2, k, NV + NN
            lab[i] = cur[k] if ticks[i] - lw_t[k] < TTL_TICKS else NV
        else:
            j = rng.integers(NN)
            typ[i], kt[i], vt[i] = 1, K + j, NV + j
    return {"n": int(n), "t": np.asarray(ticks, np.int64), "typ": typ, "kt": kt, "vt": vt, "lab": lab}


def bench(K):
    """Deterministic benchmark streams (data seed fixed; identical for every family / model seed)."""
    p = f"{CK}/bench_K{K}.npz"
    if os.path.exists(p):  # our own VM-local cache (never shipped)
        z = np.load(p, allow_pickle=False)
        out = {}
        for nm in ("train", "val", "test", "day"):
            cnt = int(z[f"{nm}_count"])
            out[nm] = [{k: (int(z[f"{nm}{i}_{k}"]) if k == "n" else z[f"{nm}{i}_{k}"]) for k in ("n", "t", "typ", "kt", "vt", "lab")}
                       for i in range(cnt)]
        return out
    rng = np.random.default_rng(1000 + K)
    M = ami_meetings()
    tr = {mt: meeting_trace(s) for mt, s in M.items()}
    sp = {s: sorted(m for m in tr if split_of(m) == s) for s in ("train", "val", "test")}
    out = {"train": [], "val": [], "test": [], "day": []}
    for mt in sp["train"]:
        ev = tr[mt]["ev"]
        for a in range(0, len(ev) - WIN // 2, WIN):
            t = ev[a:a + WIN] - ev[a] + 5
            if len(t) < WIN // 2:
                continue
            if rng.random() < 0.5:  # MODELED long silent gap (5 min .. 3 h) so long-gap behaviour is trainable for all
                j = rng.integers(K + 1, len(t))
                t = t.copy()
                t[j:] += int(np.exp(rng.uniform(np.log(3000), np.log(108000))))
            out["train"].append(gen_stream(t, K, "train", rng, t[-1] + 2))
    for s in ("val", "test"):
        for mt in sp[s]:
            out[s].append(gen_stream(tr[mt]["ev"], K, s, rng, tr[mt]["n"]))
    # MODELED all-day streams: test meetings packed into 16 h days (>= 2 h meeting time per day), random placement
    order = list(rng.permutation(sp["test"]))
    while order:
        day, tot = [], 0
        while order and tot < DAY_MEET_S / TICK_S:
            day.append(order.pop())
            tot += tr[day[-1]]["n"]
        slack = DAY_TICKS - tot
        cuts = np.sort(rng.integers(0, max(slack, 1), len(day)))
        t, base = [], 0
        for i, mt in enumerate(day):
            st = cuts[i] + base
            t.append(tr[mt]["ev"] + st)
            base += tr[mt]["n"]
        t = np.concatenate(t)
        out["day"].append(gen_stream(t, K, "test", rng, max(DAY_TICKS, int(t[-1]) + 2)) | {"meetings": day})
    os.makedirs(CK, exist_ok=True)
    flat = {}
    for nm, L in out.items():
        flat[f"{nm}_count"] = np.int64(len(L))
        for i, s in enumerate(L):
            for k in ("n", "t", "typ", "kt", "vt", "lab"):
                flat[f"{nm}{i}_{k}"] = np.asarray(s[k])
    np.savez(p, **flat)
    return bench(K)


def bench_ctrl(K):
    """CONTROL: test-meeting timing with TRAIN (key,val) pairs -> separates binding capacity from pair generalization."""
    rng = np.random.default_rng(5000 + K)
    M = ami_meetings()
    return [gen_stream(meeting_trace(M[mt])["ev"], K, "train", rng, meeting_trace(M[mt])["n"])
            for mt in sorted(m for m in M if split_of(m) == "test")]


def bench_stats(B):
    o = {}
    for nm, L in B.items():
        q = np.concatenate([s["lab"][s["typ"] == 2] for s in L])
        o[nm] = {"streams": len(L), "items": int(sum(len(s["t"]) for s in L)), "ticks": int(sum(s["n"] for s in L)),
                 "writes": int(sum((s["typ"] == 0).sum() for s in L)), "noise": int(sum((s["typ"] == 1).sum() for s in L)),
                 "queries": int(len(q)), "expired_frac": float((q == NV).mean()),
                 "memory_head_silent_frac": float(1 - sum(len(s["t"]) for s in L) / sum(s["n"] for s in L))}
    return o


# ---------------------------------------------------------------- models
_T = {}


def tm():
    if _T:
        return _T
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(THREADS)
    r = t1a()
    Q = r.qmod()
    L2A_LV = torch.tensor(sorted(set((Q.LOG2A[:Q.NODECAY + 1] / 65536.0).tolist())), dtype=torch.float32)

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
        def __init__(self, d):
            super().__init__()
            self.l1, self.l2 = nn.Linear(d, 64), nn.Linear(64, NV + 1)
            self.qin = self.qh = None

        def forward(self, x, quant=False):
            if quant:
                h = F.relu(F.linear(fq_act(x, self.qin), fq_w(self.l1.weight), self.l1.bias))
                return F.linear(fq_act(h, self.qh), fq_w(self.l2.weight), self.l2.bias)
            return self.l2(F.relu(self.l1(x)))

    class State(nn.Module):
        """DN4 (integer twin) or GDN (FP32). Tables: kt in [0, K+NN) keys/distractor keys, vt in [0, NV+NN) values."""
        kind = "state"

        def __init__(self, K, dn4):
            super().__init__()
            self.dn4, nk = dn4, K + NN
            self.Kt = nn.Parameter(torch.randn(nk, DK))
            self.Vt = nn.Parameter(torch.randn(NV + NN + 1, DK) * (0.3 if dn4 else 1.0))
            self.A = nn.Parameter(torch.full((nk,), -6.0 if dn4 else 6.0))
            self.B = nn.Parameter(torch.zeros(nk))
            self.a0 = nn.Parameter(torch.tensor(6.25))
            self.ro = Readout(DK)

        def levels(self, kt):
            l2s = -F.softplus(self.A[kt])
            l2h = L2A_LV[(l2s.detach()[..., None] - L2A_LV).abs().argmin(-1)]
            b = 5 * torch.sigmoid(self.B[kt])
            bh = torch.round(b)
            return ste(l2s, l2h), ste(torch.exp2(-b), torch.where(bh >= 5, 0.0, torch.exp2(-bh)))

        def idle(self, g):
            return torch.exp2(g * (r.DLAM_IDLE / 65536.0)) if self.dn4 else torch.exp(g * F.logsigmoid(self.a0))

        def prep(self, kt, vt):
            """Per-item tensors for all (B, L) at once: write key kw, read key kr, value v, event decay, beta."""
            if self.dn4:
                l2a, beta = self.levels(kt)
                kw = topk_pm(self.Kt[kt], K_TOP)
                return kw, kw / K_TOP, 2 * torch.tanh(self.Vt[vt]), torch.exp2(l2a), beta
            kw = F.normalize(self.Kt[kt], dim=-1)
            return kw, kw, self.Vt[vt], torch.sigmoid(self.A[kt]), torch.sigmoid(self.B[kt])

    class GRUED(nn.Module):
        kind = "event"

        def __init__(self, K, h):
            super().__init__()
            self.h = h
            self.ek, self.ev = nn.Embedding(K + NN, 16), nn.Embedding(NV + NN + 1, 16)
            self.et, self.eg = nn.Embedding(3, 4), nn.Embedding(DTB, 8)
            self.din = 44
            self.gru = nn.GRU(self.din, h, batch_first=True)
            self.ro = Readout(h)

        def x(self, kt, vt, typ, gb, quant=False):
            f = fq_w if quant else (lambda w: w)
            return torch.cat([f(self.ek.weight)[kt], f(self.ev.weight)[vt], f(self.et.weight)[typ], f(self.eg.weight)[gb]], -1)

    _T.update(torch=torch, nn=nn, F=F, State=State, GRUED=GRUED, fq_w=fq_w, fq_act=fq_act, Q=Q, r=r)
    return _T


def build(fam, K):
    T = tm()
    if fam in ("DN4", "GDN"):
        return T["State"](K, fam == "DN4")
    return T["GRUED"](K, int(fam.split("ED")[1]))


def bucket(n):
    n = np.asarray(n, dtype=np.int64)
    return np.minimum(np.where(n > 0, np.floor(np.log2(np.maximum(n, 1))).astype(np.int64) + 1, 0), DTB - 1)


def pad(streams):
    """Padded item arrays + per-item idle gaps: state models count ticks since the last WRITE/NOISE (queries do not
    step the state); GRU counts ticks since the previous item of any type."""
    B, L = len(streams), max(len(s["t"]) for s in streams)
    A = {k: np.zeros((B, L), np.int64) for k in ("typ", "kt", "vt", "lab", "gs", "gg")}
    A["lab"][:] = -1
    A["typ"][:] = 1
    msk = np.zeros((B, L), bool)
    for i, s in enumerate(streams):
        n = len(s["t"])
        for k in ("typ", "kt", "vt", "lab"):
            A[k][i, :n] = s[k]
        msk[i, :n] = True
        st = s["typ"] != 2
        last = np.maximum.accumulate(np.where(st, s["t"], -1))
        prev = np.concatenate([[-1], last[:-1]])
        A["gs"][i, :n] = s["t"] - prev - st
        A["gg"][i, :n] = np.diff(np.concatenate([[-1], s["t"]])) - 1
    A["msk"] = msk
    return A


def forward(m, streams, grad=False, quant_gru=False):
    """Returns (features at queries [Nq, d], labels [Nq], stream index per query)."""
    T = tm()
    torch = T["torch"]
    A = pad(streams)
    B, L = A["typ"].shape
    qb, ql = np.nonzero(A["lab"] >= 0)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        if m.kind == "state":
            S = torch.zeros(B, DK, DK)
            feats = torch.zeros(len(qb), DK)
            pos = {(b, l): i for i, (b, l) in enumerate(zip(qb, ql))}
            out = []
            kw, kr, v, dec, beta = m.prep(torch.from_numpy(A["kt"]), torch.from_numpy(A["vt"]))
            idl = m.idle(torch.from_numpy(A["gs"].astype(np.float32)))
            wn = (A["typ"] != 2) & A["msk"]
            w = torch.from_numpy(wn)
            d = torch.where(w, idl * dec, torch.ones_like(dec))
            bw = beta * w
            for l in range(L):
                qrow = np.flatnonzero(A["lab"][:, l] >= 0)
                if len(qrow):
                    ix = torch.from_numpy(qrow)
                    out.append((qrow, l, torch.einsum("bk,bkd->bd", kr[ix, l], S[ix]) * idl[ix, l, None]))
                if wn[:, l].any():
                    S = S * d[:, l, None, None]
                    err = v[:, l] - torch.einsum("bk,bkd->bd", kr[:, l], S)
                    S = torch.baddbmm(S, kw[:, l, :, None], bw[:, l, None, None] * err[:, None, :])
            idx = torch.tensor([pos[(b, l)] for qrow, l, _ in out for b in qrow])
            feats = torch.zeros(len(qb), DK).index_copy(0, idx, torch.cat([f for _, _, f in out])) if out else feats
        else:
            x = m.x(*(torch.from_numpy(a) for a in (A["kt"], A["vt"], A["typ"], bucket(A["gg"]))), quant=quant_gru)
            if not quant_gru:
                y, _ = m.gru(x)
            else:
                y = gru_w8a8(m, x)
            feats = y[torch.from_numpy(qb), torch.from_numpy(ql)]
    return feats, A["lab"][qb, ql], qb


def gru_w8a8(m, X):
    """W8A8 fake-quant GRU (int8 weights / inputs / hidden state; float gate nonlinearities as LUTs). Batched."""
    T = tm()
    torch, fq_w = T["torch"], T["fq_w"]
    g = m.gru
    Wi, Wh = fq_w(g.weight_ih_l0.detach()), fq_w(g.weight_hh_l0.detach())
    bi, bh, H = g.bias_ih_l0.detach(), g.bias_hh_l0.detach(), m.h
    GI = X @ Wi.T + bi
    h = torch.zeros(X.shape[0], H)
    ys = torch.zeros(X.shape[0], X.shape[1], H)
    for t in range(X.shape[1]):
        gh = h @ Wh.T + bh
        r_ = torch.sigmoid(GI[:, t, :H] + gh[:, :H])
        z = torch.sigmoid(GI[:, t, H:2 * H] + gh[:, H:2 * H])
        n_ = torch.tanh(GI[:, t, 2 * H:] + r_ * gh[:, 2 * H:])
        h = torch.round(((1 - z) * n_ + z * h) * 127).clamp(-127, 127) / 127
        ys[:, t] = h
    return ys


def acc_of(pred, y):
    pred, y = np.asarray(pred), np.asarray(y)
    ex = y == NV
    return {"acc": float((pred == y).mean()), "n": int(len(y)), "acc_live": float((pred[~ex] == y[~ex]).mean()) if (~ex).any() else None,
            "acc_expired": float((pred[ex] == y[ex]).mean()) if ex.any() else None, "expired_frac": float(ex.mean())}


def train(fam, K, seed):
    T = tm()
    torch, F = T["torch"], T["F"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = bench(K)
    m = build(fam, K)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    ck = f"{CK}/{fam}_K{K}_s{seed}.pt"
    best, curve, t0 = (-1.0, -1), [], time.time()
    for ep in range(EPOCHS):
        m.train()
        order = rng.permutation(len(D["train"]))
        ls = []
        for a in range(0, len(order), BATCH):
            f, y, _ = forward(m, [D["train"][i] for i in order[a:a + BATCH]], grad=True)
            loss = F.cross_entropy(m.ro(f), torch.from_numpy(y))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            ls.append(float(loss))
        m.eval()
        f, y, _ = forward(m, D["val"])
        with torch.no_grad():
            va = acc_of(m.ro(f).argmax(-1).numpy(), y)
        curve.append({"epoch": ep, "loss": float(np.mean(ls)), "val_acc": va["acc"], "val_acc_live": va["acc_live"],
                      "t_s": round(time.time() - t0, 1)})
        print(fam, K, seed, curve[-1], flush=True)
        if va["acc"] > best[0]:
            best = (va["acc"], ep)
            torch.save(m.state_dict(), ck)
    jdump({"family": fam, "K": K, "seed": seed, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "best_epoch": best[1],
           "best_val_acc": best[0], "curve": curve, "train_s": round(time.time() - t0, 1),
           "params": int(sum(p.numel() for p in m.parameters())), "torch": torch.__version__, "ckpt_sha256": sha256_file(ck),
           "train_streams": len(D["train"])}, f"{OUT}/runs/train_{fam}_K{K}_s{seed}.json")


def load(fam, K, seed):
    torch = tm()["torch"]
    m = build(fam, K)
    m.load_state_dict(torch.load(f"{CK}/{fam}_K{K}_s{seed}.pt", weights_only=True))
    m.eval()
    return m


# ---------------------------------------------------------------- integer DN4 engine (skip-on) + dense tile oracle
def int_tables(m):
    T = tm()
    torch, Q = T["torch"], T["Q"]
    with torch.no_grad():
        nk = m.Kt.shape[0]
        l2a, _ = m.levels(torch.arange(nk))
        bj = torch.round(5 * torch.sigmoid(m.B)).long().numpy()
        V = np.clip(np.rint(2 * np.tanh(m.Vt.numpy()) * 65536), -(2 << 16), 2 << 16).astype(np.int64)
        Kc = m.Kt.numpy()
    di = np.array([int(np.argmin(np.abs(Q.LOG2A[:Q.NODECAY + 1] - x))) for x in l2a.numpy() * 65536], dtype=np.int64)
    ki, ks = Q.m4.topk_i(Kc, K_TOP)
    return {"ki": ki.astype(np.int64), "ks": ks.astype(np.int64), "v": V, "di": di, "bj": bj.astype(np.int64)}


def int_run(streams, LUT, want_digest=False):
    """Event-driven integer DN4: per item, exact idle_jump over the silent gap, then ev_step (WRITE/NOISE) or a
    key-addressed read (QUERY; queries do not write). Reads in Q.16."""
    T = tm()
    r, Q = T["r"], T["Q"]
    mlog = int(round(math.log2(K_TOP)))
    B = len(streams)
    L = max(len(s["t"]) for s in streams)
    M = np.zeros((B, DK, DK), dtype=np.int64)
    lam = np.full(B, Q.CANON, dtype=np.int64)
    Bh = np.zeros(B, dtype=np.int64)
    tau = np.full(B, -1, dtype=np.int64)
    reads = [np.zeros((int((s["typ"] == 2).sum()), DK), dtype=np.int64) for s in streams]
    qn = np.zeros(B, np.int64)
    dig = [dict() for _ in streams]
    st = {"wakes": 0, "reads": 0, "idle_deaths": 0, "event_deaths": 0, "rescales": 0, "max_idle_gap": 0}
    for j in range(L):
        live = np.array([j < len(s["t"]) for s in streams])
        tk = np.array([s["t"][j] if l else 0 for s, l in zip(streams, live)])
        ty = np.array([s["typ"][j] if l else 1 for s, l in zip(streams, live)])
        kt = np.array([s["kt"][j] if l else 0 for s, l in zip(streams, live)])
        vt = np.array([s["vt"][j] if l else 0 for s, l in zip(streams, live)])
        n = np.where(live, tk - tau - (ty != 2), 0)
        assert (n >= 0).all()
        st["max_idle_gap"] = max(st["max_idle_gap"], int(n.max()))
        lam, Bh, nd = r.idle_jump(M, lam, Bh, n)
        st["idle_deaths"] += nd
        ev = np.flatnonzero(live & (ty != 2))
        if len(ev):
            c, v = kt[ev], vt[ev]
            d1, r1 = r.ev_step(M, lam, Bh, ev, LUT["ki"][c], LUT["ks"][c], LUT["v"][v], LUT["di"][c], LUT["bj"][c])
            st["event_deaths"] += d1
            st["rescales"] += r1
            st["wakes"] += len(ev)
        rd = np.flatnonzero(live & (ty == 2))
        if len(rd):
            e, f = Q.CFG.ef(lam[rd])
            qi, qs = LUT["ki"][kt[rd]], LUT["ks"][kt[rd]]
            rows = np.take_along_axis(M[rd], np.broadcast_to(qi[..., None], qi.shape + (DK,)), 1)
            y = Q.scale(np.where(qs[..., None] > 0, rows, -rows).sum(1), f, e - mlog)
            for r_, i in enumerate(rd):
                reads[i][qn[i]] = y[r_]
                qn[i] += 1
            st["reads"] += len(rd)
        if want_digest:
            for i in np.flatnonzero(live):
                dig[i][int(tk[i])] = r.digest(M[i], lam[i], Bh[i])
        tau = np.where(live, tk, tau)
    lam, Bh, nd = r.idle_jump(M, lam, Bh, np.array([s["n"] - 1 for s in streams]) - tau)
    st["idle_deaths"] += nd
    end = [r.digest(M[i], lam[i], Bh[i]) for i in range(B)]
    return reads, dig, end, st


def dense_oracle(args):
    """Repo tile model dn_unbuf_b16 stepped on EVERY 100 ms tick: silent/query ticks = idle entry (di 17, bj 5),
    per-tick query = queried key (fixed key 0 elsewhere)."""
    s, LUT, want = args
    T = tm()
    r, Q = T["r"], T["Q"]
    nk = len(LUT["ki"])
    kt = np.full(s["n"], nk, np.int64)
    vt = np.zeros(s["n"], np.int64)
    qk = np.zeros(s["n"], np.int64)
    w = s["typ"] != 2
    kt[s["t"][w]], vt[s["t"][w]] = s["kt"][w], s["vt"][w]
    qk[s["t"][~w]] = s["kt"][~w]
    vz = np.vstack([LUT["v"], np.zeros((1, DK), np.int64)])
    vt[kt == nk] = len(vz) - 1
    tr = {"ki": r._Lazy(np.vstack([LUT["ki"], np.arange(K_TOP)[None]]), kt),
          "ks": r._Lazy(np.vstack([LUT["ks"], np.ones((1, K_TOP), np.int64)]), kt),
          "v": r._Lazy(vz, vt), "di": r._Lazy(np.append(LUT["di"], r.IDLE_DI), kt), "bj": r._Lazy(np.append(LUT["bj"], 5), kt),
          "qi": r._Lazy(LUT["ki"], qk), "qs": r._Lazy(LUT["ks"], qk)}
    ys, dg, _, _, _ = Q.dn_unbuf_b16(tr, DK, K_TOP)
    ys = np.asarray(ys)
    return {"y_q": ys[s["t"][~w]], "dig": {int(t): dg[t] for t in want}, "end": dg[-1]}


# ---------------------------------------------------------------- evaluation
def calibrate(m, f):
    torch = tm()["torch"]
    m.ro.qin = float(torch.quantile(f.abs().flatten()[:2_000_000], 0.999).clamp(min=1e-6) / 127)
    with torch.no_grad():
        h = torch.relu(m.ro.l1(f))
    m.ro.qh = float(torch.quantile(h.flatten()[:2_000_000], 0.999).clamp(min=1e-6) / 127)


def evaluate(fam, K, seed, ctrl=False):
    T = tm()
    torch = T["torch"]
    D = bench(K)
    if ctrl:
        D["test_trainpairs"] = bench_ctrl(K)
    m = load(fam, K, seed)
    out = {"family": fam, "K": K, "seed": seed}
    if fam == "DN4":
        LUT = int_tables(m)

        def feats(streams):
            rd, _, _, st = int_run(streams, LUT)
            sid = np.concatenate([np.full(int((s["typ"] == 2).sum()), i) for i, s in enumerate(streams)])
            y = np.concatenate([s["lab"][s["typ"] == 2] for s in streams])  # same order as forward(): stream-major
            return torch.from_numpy(np.concatenate(rd).astype(np.float32) / 65536.0), y, sid, st
        out["deployed_path"] = "integer DN4 (dn_unbuf_b16 arithmetic, exact idle skip) + INT8 readout"
    elif fam == "GDN":
        def feats(streams):
            return (*forward(m, streams), None)
        out["deployed_path"] = "FP32 GDN head + INT8 readout (priced as routed integer GDN-40)"
    else:
        def feats(streams):
            return (*forward(m, streams, quant_gru=True), None)
        out["deployed_path"] = "W8A8 fake-quant GRU (float gate nonlinearities) + INT8 readout"
    calibrate(m, feats(D["val"])[0])
    out["readout_int8_scales"] = [m.ro.qin, m.ro.qh]
    for nm in (("test_trainpairs",) if ctrl else ("val", "test", "day")):
        f, y, sid, st = feats(D[nm])
        with torch.no_grad():
            p = m.ro(f, quant=True).argmax(-1).numpy()
        out[nm] = acc_of(p, y)
        out[nm]["correct_per_stream"] = np.bincount(sid, weights=(p == y), minlength=len(D[nm])).tolist()
        out[nm]["queries_per_stream"] = np.bincount(sid, minlength=len(D[nm])).tolist()
        if st:
            out[nm]["int_engine_stats"] = st
        if fam in ("DN4", "GDN") and not ctrl:
            ff, yf, _ = forward(m, D[nm])
            with torch.no_grad():
                out[nm + "_float_twin_fp32_readout"] = acc_of(m.ro(ff).argmax(-1).numpy(), yf)
                out[nm + "_float_twin_int8_readout"] = acc_of(m.ro(ff, quant=True).argmax(-1).numpy(), yf)
    jdump(out, f"{OUT}/runs/{'ctrl' if ctrl else 'eval'}_{fam}_K{K}_s{seed}.json")
    print(fam, K, seed, {k: v["acc"] for k, v in out.items() if isinstance(v, dict) and "acc" in v}, flush=True)


def oracle():
    from multiprocessing import Pool
    T = tm()
    r = T["r"]
    res = {"directed_t1a_engine": r.oracle_directed()}
    print("directed", res["directed_t1a_engine"]["pass"], flush=True)
    for K in KS:
        D = bench(K)
        LUT = int_tables(load("DN4", K, 0))
        S = D["test"] + D["day"][:1]
        reads, dig, end, st = int_run(S, LUT, want_digest=True)
        t0 = time.time()
        with Pool(THREADS) as pool:
            R = pool.map(dense_oracle, [(s, LUT, sorted(dig[i])) for i, s in enumerate(S)], chunksize=1)
        tot = {"streams": len(S), "ticks": int(sum(s["n"] for s in S)), "reads_compared": 0, "read_mismatch": 0,
               "digests_compared": 0, "digest_mismatch": 0, "end_mismatch": 0, "dense_s": round(time.time() - t0, 1)}
        for i, s in enumerate(S):
            tot["reads_compared"] += len(reads[i])
            tot["read_mismatch"] += int((reads[i] != R[i]["y_q"]).any(1).sum())
            tot["digests_compared"] += len(dig[i])
            tot["digest_mismatch"] += int(sum(dig[i][t] != R[i]["dig"][t] for t in dig[i]))
            tot["end_mismatch"] += int(end[i] != R[i]["end"])
        tot["max_silent_gap_ticks"] = int(st["max_idle_gap"])
        tot["pass"] = tot["read_mismatch"] == 0 and tot["digest_mismatch"] == 0 and tot["end_mismatch"] == 0
        res[f"K{K}_seed0"] = {"totals": tot, "skip_on_stats": st,
                              "lut_sha256": hashlib.sha256(b"".join(np.ascontiguousarray(LUT[k], dtype="<i8").tobytes() for k in sorted(LUT))).hexdigest(),
                              "streams": "all test meetings + all-day stream 0 (MODELED 16 h day, multi-hour silent gaps)"}
        print(K, tot, st, flush=True)
    res["pass"] = res["directed_t1a_engine"]["pass"] and all(res[f"K{K}_seed0"]["totals"]["pass"] for K in KS)
    res["note"] = ("di=17 (idle entry, log2a=-128/tick) is the EXTENDED SOFTWARE tile from T1-A (patched LOG2A copy), not "
                   "the frozen M10b RTL ROM (defines 0..16); no RTL replay of the idle entry.")
    jdump(res, f"{OUT}/oracle_check.json")


# ---------------------------------------------------------------- energy ledger
def costs(fam):
    r = t1a()
    e_lut_key = (K_TOP * 7 + K_TOP + 5 + 3) * r.BIT_READ_J
    e_lut_val = DK * 18 * r.BIT_READ_J
    e_timer, e_wake = r.TIMER_CELLS * r.CELL_CYC_J, r.WAKE_CELLS * r.CELL_CYC_J + r.E_ICG_CYC
    mac = r.I8_MAC_J + 8 * r.BIT_READ_J
    if fam in ("DN4", "GDN"):
        e_ro = (DK * 64 + 64 * (NV + 1)) * mac
        if fam == "DN4":
            return {"e_event": r.DN_STEP_J + e_lut_key + e_lut_val, "e_query": r.DN_STEP_J + e_lut_key + e_ro, "e_silent": r.DN_STEP_J,
                    "t_step": r.T_STEP, "p_ret": r.P_RET, "p_on": r.DN_IDLE_ON_W + r.SLICE_RET_W, "e_timer": e_timer, "e_wake": e_wake,
                    "weight_bytes": ((K_TOP * 7 + K_TOP + 8) * 96 + (NV + NN) * DK * 18) // 8 + DK * 64 + 64 * (NV + 1)}
        return {"e_event": r.GDN40_STEP_J + (DK * 16 * 2 + 32) * r.BIT_READ_J, "e_query": r.GDN40_STEP_J + DK * 16 * r.BIT_READ_J + e_ro,
                "e_silent": r.GDN40_STEP_J, "t_step": r.GDN40_STEP_CYC / r.F_HZ, "p_ret": r.SLICE_RET_W + r.GDN40_TILE_LEAK_W,
                "p_on": r.GDN_IDLE_ON_W + r.SLICE_RET_W, "e_timer": e_timer, "e_wake": e_wake,
                "weight_bytes": 96 * DK * 2 + (NV + NN) * DK * 2 + DK * 64 + 64 * (NV + 1)}
    h, din = int(fam.split("ED")[1]), 44
    macs = 3 * h * (h + din) + 6 * h
    e_step = macs * mac + din * 8 * r.BIT_READ_J + 4 * h * r.CELL_CYC_J * 200
    return {"e_event": e_step, "e_query": e_step + (h * 64 + 64 * (NV + 1)) * mac, "e_silent": e_step, "t_step": macs / 64 / r.F_HZ,
            "p_ret": h * r.RET_W_PER_BYTE, "p_on": None, "e_timer": e_timer, "e_wake": e_wake, "macs_per_step": macs,
            "weight_bytes": 3 * h * (h + din) + 96 * 16 + 97 * 16 + 3 * 4 + DTB * 8 + h * 64 + 64 * (NV + 1)}


def stream_J(fam, mode, s, policy="CG_RET", leak_w=0.0, dyn_x=1.0, w_ret=False):
    r = t1a()
    c = costs(fam)
    n_q = int((s["typ"] == 2).sum())
    n_ev = len(s["t"]) - n_q
    T = s["n"]
    if mode == "always":    # stepped on every tick; a query tick also reads
        dyn = n_ev * c["e_event"] + (T - n_ev) * c["e_silent"] + n_q * c["e_query"]
        extra, busy = 0.0, (T + n_q) * c["t_step"]
    else:                   # event-driven / skip-on: wake per utterance event (state models: queries are reads)
        dyn = n_ev * c["e_event"] + n_q * c["e_query"]
        extra, busy = T * c["e_timer"] + (n_ev + n_q) * c["e_wake"], (n_ev + n_q) * c["t_step"]
    dyn *= dyn_x
    sec = T * TICK_S
    p = c["p_ret"] if policy == "CG_RET" else c["p_on"]
    J = dyn + extra + max(sec - busy, 0.0) * p + leak_w * sec + (c["weight_bytes"] * r.RET_W_PER_BYTE * sec if w_ret else 0.0)
    return J, sec


def ledger():
    rows_def = {"DN4_skip_on": ("DN4", "event", "CG_RET", 0, 1), "DN4_skip_off": ("DN4", "always", "CG_RET", 0, 1),
                "DN4_skip_on_ALWAYS_ON": ("DN4", "event", "ALWAYS_ON", 0, 1),
                "GDN40_always": ("GDN", "always", "CG_RET", 0, 1), "GDN40_event": ("GDN", "event", "CG_RET", 0, 1),
                "GDN40_always_ALWAYS_ON": ("GDN", "always", "ALWAYS_ON", 0, 1)}
    for f in FAMS[2:]:
        rows_def[f"{f}_base"] = (f, "event", "CG_RET", 0, 1)
        rows_def[f"{f}_leak16"] = (f, "event", "CG_RET", LEAK16_W, 1)
        rows_def[f"{f}_leak64_dyn2x"] = (f, "event", "CG_RET", 4 * LEAK16_W, 2)
    out = {"per_op_costs": {f: costs(f) for f in FAMS}, "rows": {}, "gates": {}}
    acc = {}
    for K in KS:
        D = bench(K)
        for duty, nm in (("meeting", "test"), ("all_day_MODELED", "day")):
            for row, (f, mode, pol, lk, dx) in rows_def.items():
                ev = [f"{OUT}/runs/eval_{f}_K{K}_s{sd}.json" for sd in SEEDS]
                if not all(os.path.exists(p) for p in ev):
                    continue
                E = [jload(p)[nm] for p in ev]
                corr = np.mean([e["correct_per_stream"] for e in E], 0)
                # live-binding recalls only (EXPIRED answers excluded): the always-EXPIRED predictor scores 0 here
                corr_live = float(np.mean([e["acc_live"] * e["n"] * (1 - e["expired_frac"]) for e in E]))
                for wr in (False, True):
                    J = [stream_J(f, mode, s, pol, lk, dx, wr) for s in D[nm]]
                    Jt, sec = sum(j for j, _ in J), sum(x for _, x in J)
                    key = f"K{K}|{duty}|{row}" + ("|W_RET" if wr else "")
                    out["rows"][key] = {"family": f, "mode": mode, "policy": pol, "J_total": Jt, "hours": sec / 3600,
                                        "avg_power_uW": Jt / sec * 1e6, "correct": float(corr.sum()), "queries": int(sum(E[0]["queries_per_stream"])),
                                        "acc_mean": float(np.mean([e["acc"] for e in E])), "J_per_correct": Jt / max(corr.sum(), 1e-9),
                                        "correct_live": corr_live, "J_per_correct_live": Jt / corr_live if corr_live > 0 else None,
                                        "per_stream_J": [j for j, _ in J], "per_stream_correct": corr.tolist()}
                acc[(K, nm, f)] = float(np.mean([e["acc"] for e in E]))
    # gates (per K, per duty): DN4 skip-on vs smallest quality-qualified GRU (within 2 pp of DN4) and GDN-40 both modes
    for K in KS:
        for duty, nm in (("meeting", "test"), ("all_day_MODELED", "day")):
            R = out["rows"]
            on = f"K{K}|{duty}|DN4_skip_on"
            if on not in R:
                continue
            g = {"dn4_acc": acc[(K, nm, "DN4")]}
            qual = [f for f in FAMS[2:] if (K, nm, f) in acc and acc[(K, nm, f)] >= acc[(K, nm, "DN4")] - 0.02]
            g["qualified_grus"] = qual
            cmp = []
            if qual:
                small = min(qual, key=lambda f: int(f.split("ED")[1]))
                cmp += [f"{small}_base", f"{small}_leak16", f"{small}_leak64_dyn2x"]
            else:
                g["note"] = "no GRU width (incl. the largest run) reaches DN4 - 2 pp; energy gate vs GRU is vacuous (capacity wins)"
            cmp += ["GDN40_always", "GDN40_event"]
            for c in cmp:
                for sfx in ("", "|W_RET"):
                    a, b = R[on + sfx], R[f"K{K}|{duty}|{c}{sfx}"]
                    ix = np.random.default_rng(1).integers(0, len(a["per_stream_J"]), (5000, len(a["per_stream_J"])))
                    ra = np.array(a["per_stream_J"])[ix].sum(1) / np.maximum(np.array(a["per_stream_correct"])[ix].sum(1), 1e-9)
                    rb = np.array(b["per_stream_J"])[ix].sum(1) / np.maximum(np.array(b["per_stream_correct"])[ix].sum(1), 1e-9)
                    x = b["J_per_correct"] / a["J_per_correct"]
                    g[c + sfx] = {"J_per_correct_x": x, "stream_block_95ci": [float(np.percentile(rb / ra, 2.5)), float(np.percentile(rb / ra, 97.5))],
                                  "pass_2x": bool(x >= 2.0), "competitor_acc": b["acc_mean"]}
            g["energy_pass"] = all(v["pass_2x"] for k, v in g.items() if isinstance(v, dict) and "pass_2x" in v and "|W_RET" not in k)
            out["gates"][f"K{K}|{duty}"] = g
    out["pricing"] = {"dn_step": "1188.138 nJ, M10b-route-v2 P64 head-step (extracted + characterized)",
                      "gdn40_step": "28029.891 nJ, M10b-route-v2 GDN-40 (extracted + characterized)",
                      "retention": "DN4 5.465 uW (32 KiB latch slices characterized + extracted tile leak); GRU = h bytes x same per-byte retention",
                      "always_on": "extracted *_idle.rpt (ungated) + slice retention", "int8_mac": "30.68 pJ/MAC (M5A placed, VCD), modeled transfer",
                      "bit_read": "0.360 pJ/bit characterized per-bit read (v2 ledger weight_fetch)",
                      "leak16 / leak64_dyn2x": "GRU repricing: + 1.294 uW 16-lane INT8 tile leakage; + 5.176 uW (64-lane) and 2x dynamic",
                      "W_RET": "sensitivity: weights / LUTs held in the same latch retention (bytes x 0.154 nW/B) for every family",
                      "query": "DN4/GDN query priced as one full head step + key LUT + INT8 readout (conservative)",
                      "excluded": "frontend VAD / ASR / slot extraction (identical for all families; dominates absolute power)"}
    jdump(out, f"{OUT}/energy_ledger.json")
    print(json.dumps(out["gates"], indent=1)[:6000])


# ---------------------------------------------------------------- aggregation / summary
def pilot():
    st0 = jload(f"{OUT}/stage0_pregate.json")
    res = {"protocol": {"families": FAMS, "K": KS, "seeds": SEEDS, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "window_events": WIN,
                        "ttl_ticks": TTL_TICKS, "NV": NV, "NN": NN, "query_distance_events": [QMIN, QMAX],
                        "p_query_write": [P_QUERY, P_WRITE], "selection": "epoch = argmax val accuracy (float path); no lr search"},
           "bench_stats": {f"K{K}": bench_stats(bench(K)) for K in KS}, "runs": {}, "capacity_curve": {}}
    for K in KS:
        for f in FAMS:
            ev = [f"{OUT}/runs/eval_{f}_K{K}_s{sd}.json" for sd in SEEDS]
            trn = [f"{OUT}/runs/train_{f}_K{K}_s{sd}.json" for sd in SEEDS]
            if not all(os.path.exists(p) for p in ev):
                continue
            E, Tr = [jload(p) for p in ev], [jload(p) for p in trn]
            row = {nm: {"acc_by_seed": [e[nm]["acc"] for e in E], "acc_mean": float(np.mean([e[nm]["acc"] for e in E])),
                        "acc_live_mean": float(np.mean([e[nm]["acc_live"] for e in E])),
                        "acc_expired_mean": float(np.mean([e[nm]["acc_expired"] for e in E]))} for nm in ("val", "test", "day")}
            row["train_s"] = [t["train_s"] for t in Tr]
            row["best_epoch"] = [t["best_epoch"] for t in Tr]
            row["params"] = Tr[0]["params"]
            cp = [p for p in (f"{OUT}/runs/ctrl_{f}_K{K}_s{sd}.json" for sd in SEEDS) if os.path.exists(p)]
            if cp:  # control run on seed 0 only (budget)
                C = [jload(p)["test_trainpairs"] for p in cp]
                row["CONTROL_test_trainpairs"] = {"seeds": len(C), "acc_mean": float(np.mean([c["acc"] for c in C])),
                                                  "acc_live_mean": float(np.mean([c["acc_live"] for c in C]))}
            if f == "DN4":
                row["int_vs_float_twin_test_pp"] = [100 * (e["test"]["acc"] - e["test_float_twin_int8_readout"]["acc"]) for e in E]
                row["int_vs_float_twin_day_pp"] = [100 * (e["day"]["acc"] - e["day_float_twin_int8_readout"]["acc"]) for e in E]
                row["float_twin_fp32_readout_test"] = [e["test_float_twin_fp32_readout"]["acc"] for e in E]
            res["runs"][f"{f}|K{K}"] = row
            res["capacity_curve"].setdefault(f"K{K}", {})[f] = row["test"]["acc_mean"]
    res["train_minutes_total"] = sum(sum(v["train_s"]) for v in res["runs"].values()) / 60
    res["stage0_ref"] = {"sha256": st0["source"]["sha256"]}
    jdump(res, f"{OUT}/pilot_results.json")
    return res


def summary():
    P = pilot()
    st0 = jload(f"{OUT}/stage0_pregate.json")
    orc = jload(f"{OUT}/oracle_check.json") if os.path.exists(f"{OUT}/oracle_check.json") else {}
    L = jload(f"{OUT}/energy_ledger.json") if os.path.exists(f"{OUT}/energy_ledger.json") else {}
    R = P["runs"]
    c = {}
    c["1_real_anchor"] = bool(st0["source"]["sha256"]) and "provenance_boundary" in st0
    cap = {}
    for K in KS:
        dn = R.get(f"DN4|K{K}", {}).get("test", {}).get("acc_mean")
        twin = max(abs(x) for x in R[f"DN4|K{K}"]["int_vs_float_twin_test_pp"]) if f"DN4|K{K}" in R else None
        dl = R.get(f"DN4|K{K}", {}).get("test", {}).get("acc_live_mean")
        # pre-registered: the wall must hold on overall accuracy AND on live-binding recall (expired answers excluded)
        gap = {f: 100 * min(dn - R[f"{f}|K{K}"]["test"]["acc_mean"], dl - R[f"{f}|K{K}"]["test"]["acc_live_mean"])
               for f in ("GRU_ED32", "GRU_ED64") if f"{f}|K{K}" in R and dn is not None}
        cap[f"K{K}"] = {"dn4_test_acc": dn, "dn4_test_acc_live": dl, "dn4_ge_85": dn is not None and min(dn, dl) >= 0.85,
                        "int_vs_twin_max_pp": twin,
                        "twin_ok": twin is not None and twin <= 1.0, "dn4_minus_gru_pp": gap, "gru_trail_ge_15pp": bool(gap) and all(v >= 15 for v in gap.values())}
    c["2_capacity_wall"] = {"by_K": cap, "pass": all(v["dn4_ge_85"] and v["twin_ok"] and v["gru_trail_ge_15pp"] for v in cap.values())}
    eg = L.get("gates", {})
    c["3_energy"] = {"by_K_duty": {k: {"energy_pass": v["energy_pass"], "qualified_grus": v["qualified_grus"],
                                       **{kk: round(vv["J_per_correct_x"], 4) for kk, vv in v.items() if isinstance(vv, dict)}} for k, v in eg.items()},
                     "pass": bool(eg) and all(v["energy_pass"] for v in eg.values())}
    c["3_energy"]["J_per_correct_live_uJ"] = {k: (round(v["J_per_correct_live"] * 1e6, 3) if v["J_per_correct_live"] else None)
                                              for k, v in L.get("rows", {}).items()
                                              if "|W_RET" not in k and k.split("|")[2] in ("DN4_skip_on", "GDN40_event", "GDN40_always",
                                                                                         "GRU_ED32_base", "GRU_ED256_base")}
    c["4_oracle"] = bool(orc.get("pass"))
    kill = []
    for K in KS:
        if not cap[f"K{K}"]["dn4_ge_85"] or not cap[f"K{K}"]["twin_ok"]:
            kill.append(f"K={K}: DN4 fails accuracy/quantization")
        for f, v in cap[f"K{K}"]["dn4_minus_gru_pp"].items():
            if v <= 2.0:
                kill.append(f"K={K}: {f} matches DN4 ({v:+.1f} pp)")
    for k, v in eg.items():
        for kk, vv in v.items():
            if isinstance(vv, dict) and kk.startswith("GRU") and "|W_RET" not in kk and vv["J_per_correct_x"] < 1.0:
                kill.append(f"{k}: DN4 loses J/correct to quality-qualified {kk} ({vv['J_per_correct_x']:.3f}x)")
    strong = c["1_real_anchor"] and c["2_capacity_wall"]["pass"] and c["3_energy"]["pass"] and c["4_oracle"]
    verdict = "STRONG_PASS" if strong else ("CLEAN_KILL" if kill else "PARTIAL (neither strong pass nor pre-registered kill)")
    S = {"task": "T1-A2-WEARABLE", "verdict": verdict, "kill_reasons": kill, "criteria": c,
         "capacity_curve_test_acc": P["capacity_curve"], "train_minutes_total": P["train_minutes_total"],
         "stage0": {k: st0[k] for k in ("n_meetings", "split_counts", "room_vad_silent_frac", "own_voice_silent_frac",
                                         "memory_head_silent_frac", "meeting_skip_ceiling_x_memory_head")},
         "tool_sha256": sha256_file(TOOL)}
    jdump(S, f"{OUT}/summary.json")
    print(json.dumps({k: S[k] for k in ("verdict", "kill_reasons", "capacity_curve_test_acc")}, indent=1))


# ---------------------------------------------------------------- manifest
LEAK = re.compile(r"/(Users|home|root|content)/")
BAD_EXT = (".pt", ".npy", ".npz", ".pkl", ".zip", ".pth", ".bin", ".xml")


def _files():
    out = []
    for root, _, fs in os.walk(OUT):
        for f in fs:
            p = os.path.join(root, f)
            if os.path.relpath(p, OUT) != "manifest.json":
                out.append(p)
    return sorted(out)


def manifest():
    pv = f"{OUT}/provenance"
    os.makedirs(pv, exist_ok=True)
    shutil.copy(TOOL, f"{pv}/bench_t1a2_wearable.py")
    refs = {p: sha256_file(p) for p in (REF_TOOL, "tools/bench_m10b_preroute_qual.py") if os.path.exists(p)}
    jdump({"tool_sha256": sha256_file(TOOL), "imported_read_only": refs}, f"{pv}/tool_provenance.json")
    files = {os.path.relpath(p, OUT): {"bytes": os.path.getsize(p), "sha256": sha256_file(p)} for p in _files()}
    jdump({"tool": TOOL, "tool_sha256": sha256_file(TOOL), "files": files, "total_bytes": sum(v["bytes"] for v in files.values())},
          f"{OUT}/manifest.json")


def verify_manifest():
    M = jload(f"{OUT}/manifest.json")
    bad = []
    actual = {os.path.relpath(p, OUT) for p in _files()}
    if actual != set(M["files"]):
        bad.append(f"file set differs: extra={sorted(actual - set(M['files']))} missing={sorted(set(M['files']) - actual)}")
    for rel, meta in M["files"].items():
        p = f"{OUT}/{rel}"
        if not os.path.exists(p):
            continue
        if sha256_file(p) != meta["sha256"]:
            bad.append(f"sha mismatch {rel}")
        if rel.lower().endswith(BAD_EXT) or os.path.basename(rel).startswith("."):
            bad.append(f"forbidden file {rel}")
        with open(p, "rb") as f:
            if LEAK.search(f.read().decode("utf-8", "replace")):
                bad.append(f"path leak in {rel}")
    if M["tool_sha256"] != sha256_file(TOOL):
        bad.append("tool sha differs from manifest")
    if jload(f"{OUT}/provenance/tool_provenance.json")["tool_sha256"] != M["tool_sha256"]:
        bad.append("provenance tool sha differs")
    tot = sum(os.path.getsize(f"{OUT}/{r}") for r in actual) + os.path.getsize(f"{OUT}/manifest.json")
    if tot >= 15 * 2 ** 20:
        bad.append(f"results too large {tot}")
    for req in ("stage0_pregate.json", "pilot_results.json", "oracle_check.json", "energy_ledger.json", "summary.json"):
        if req not in actual:
            bad.append(f"missing {req}")
    print("VERIFY", "OK" if not bad else "FAIL", f"{len(actual)} files, {tot} bytes", *bad, sep="\n")
    return not bad


def self_test():
    """Generator invariants on a synthetic tick list (no data needed)."""
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.integers(1, 60, 3000))
    s = gen_stream(t, 32, "test", rng, int(t[-1]) + 2)
    ok = pair_split() == "test"
    w = s["typ"] == 0
    assert ok[s["kt"][w], s["vt"][w]].all(), "test writes must use test pairs only"
    cur, lt, li = {}, {}, {}
    for i in range(len(t)):
        if s["typ"][i] == 0:
            cur[s["kt"][i]], lt[s["kt"][i]], li[s["kt"][i]] = s["vt"][i], t[i], i
        elif s["typ"][i] == 2:
            k = s["kt"][i]
            assert QMIN <= i - li[k] <= QMAX
            assert s["lab"][i] == (cur[k] if t[i] - lt[k] < TTL_TICKS else NV)
    assert (pair_split() == "train").mean() > 0.6 and not ((pair_split() == "train") & (pair_split() == "test")).any()
    A = pad([s])
    st = s["typ"] != 2
    assert (A["gs"][0, 1:][st[1:]] >= 0).all() and (A["gg"][0] >= 0).all()
    print("self-test OK", int((s["typ"] == 2).sum()), "queries", float((s["lab"][s["typ"] == 2] == NV).mean()), "expired")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", action="store_true")
    ap.add_argument("--train", nargs=3)
    ap.add_argument("--eval", nargs=3)
    ap.add_argument("--eval-ctrl", nargs=3)
    ap.add_argument("--bench-stats", action="store_true")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.stage0:
        stage0()
    if a.bench_stats:
        print(json.dumps({f"K{K}": bench_stats(bench(K)) for K in KS}, indent=1))
    if a.train:
        train(a.train[0], int(a.train[1]), int(a.train[2]))
    if a.eval:
        evaluate(a.eval[0], int(a.eval[1]), int(a.eval[2]))
    if a.eval_ctrl:
        evaluate(a.eval_ctrl[0], int(a.eval_ctrl[1]), int(a.eval_ctrl[2]), ctrl=True)
    if a.oracle:
        oracle()
    if a.ledger:
        ledger()
    if a.summary:
        summary()
    if a.manifest:
        manifest()
    if a.verify_manifest:
        sys.exit(0 if verify_manifest() else 1)


if __name__ == "__main__":
    main()
