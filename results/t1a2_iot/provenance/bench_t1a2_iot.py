#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track 1 T1-A2-IOT: multi-device IoT gateway per-sensor latest-state recall -- capacity-wall screen.

Dataset   Intel Berkeley Research Lab 54-mote deployment (2004-02-28 .. 2004-04-05), data.txt (~2.3 M readings).
          Primary host db.csail.mit.edu refused TCP 80/443 from both the VM and the workstation on 2026-12-05;
          fetched from the public GitHub mirror linsea423/Intel_Lab_Data (data.zip, commit pinned, SHA-256 pinned).
          No synthetic data anywhere except the directed oracle's synthetic tile check (labelled as such).
Stream    every parseable row with moteid in 1..54, sorted by timestamp (stable), naive timestamps read as UTC.
          100 ms gateway ticks; one packet per tick (FIFO serialization: tick_i = max(floor, tick_{i-1}+1)).
Split     chronological by packet count 60/20/20 (train/val/test); bins + priors fitted on TRAIN only; model state
          and every query's history restricted to its own split (no cross-split state).
Task      after packet p, if the next packet is >= 2 ticks away, with prob 0.5 (fixed RNG) a gateway query is issued
          at a uniformly drawn silent tick strictly inside the gap, for a uniformly drawn sensor whose last update in
          this split lies 16..128 packets back. Target = that sensor's last 16-quantile reading bin (16 classes).
          Channel = argmin over {temperature, humidity, light} of the best non-associative TRAIN baseline (frozen rule).
Families  identical readout MLP ([state | query-sensor emb 16 | log2 bucket(ticks since last packet) emb 8] -> 64 -> 16,
          INT8 fake-quant at eval); identical inputs (sensor id, reading bin, log2 inter-packet gap bucket);
          identical data, chunks (B=32 contiguous train streams x 128-packet TBPTT chunks), optimizer (AdamW 3e-3,
          clip 1.0), step budget, validation schedule; 2 seeds (0, 1).
  DN4       integer B16 head 128x128 (K=8 top-k +-1 keys per sensor, per-code value/decay/beta LUT), exact n*dlambda
            idle skip (dlambda = -16 per 100 ms tick, extended software tile di=17 -- NOT the frozen M10b RTL),
            query read with the queried sensor's own key. Trained as a float twin (lazy-scale, same discrete levels).
  GDN       FP32 128x128 gated delta rule (quality), priced as routed integer GDN-40 (32 KiB).
  GRU-EDh   W8A8-simulated event-driven GRU, h in {32, 64, 128, 256, 512}.
Energy    M10b-route-v2 anchors (see constants); baseline + leakage-aware repriced GRU rows; ALWAYS_ON disclosure.

  --stage0  --self-test  --train/--eval --family F --seed S  --oracle --seed S  --oracle-directed  --ledger
  --report  --pipeline  --manifest  --verify-manifest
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
import zipfile

import numpy as np

OUT = os.environ.get("T1A2_OUT", "results/t1a2_iot")
TOOL = "tools/bench_t1a2_iot.py"
DATA = os.path.expanduser(os.environ.get("T1A2_DATA", "~/app_iot/data"))
CACHE = os.path.expanduser(os.environ.get("T1A2_CACHE", "~/app_iot/cache"))
CKDIR = os.path.expanduser(os.environ.get("T1A2_CKDIR", "~/app_iot/ckpt"))
THREADS = int(os.environ.get("T1A2_THREADS", "2"))

# ---------------------------------------------------------------- dataset provenance (pinned)
PRIMARY_URL = "http://db.csail.mit.edu/labdata/data.txt.gz"
MIRROR_URL = "https://raw.githubusercontent.com/linsea423/Intel_Lab_Data/master/data.zip"
MIRROR_COMMIT = "f46a8102e0ae93c98969e919c0b68897a202e0f3"  # last commit touching data.zip (2017-12-22)
ZIP_BYTES = 33045295
ZIP_SHA256 = "95219595c1f3893b2d695ac8f0e3a4d646036fb2325cb9a37750761c24f8638e"
ZIP_MD5 = "8c525f7c95d4d5f58a8356cc150e810c"
TXT_BYTES = 150910946

# ---------------------------------------------------------------- task protocol (frozen before any model run)
NS, NB = 54, 16
NCODE = NS * NB
TICK_S = 0.1
LAG_MIN, LAG_MAX = 16, 128
Q_PROB = 0.5
Q_SEED = 20041
SPLIT = (0.6, 0.8)
CHANNELS = {"temperature": 3, "humidity": 4, "light": 5}
CTX = 64  # packets in the "recent global level" baseline
HEADROOM_MIN_PP = 25.0  # task-validity: per-sensor memory oracle (100%) minus best non-associative baseline (val)

# ---------------------------------------------------------------- models / training (frozen)
DK, K_TOP = 128, 8
DLAM_IDLE = -16
IDLE_SHIFT = 4
IDLE_DI = 17
READ_GAIN = 16
EMB, GEMB, DTB = 16, 8, 24
B_TR, CH = 32, 128
LR = 3e-3
STEPS = int(os.environ.get("T1A2_STEPS", "650"))  # 2 passes over train; fixed from a timing-only smoke test
VAL_EVERY, VAL_STREAMS, VAL_LEN = 50, 8, 2048
SEEDS = (0, 1)
GRU_H = (32, 64, 128, 256, 512)
FAMILIES = ("DN4", "GDN") + tuple(f"GRU_ED{h}" for h in GRU_H)
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1

# ---------------------------------------------------------------- energy anchors (M10b-route-v2, as T1-A)
F_HZ = 25e6
DN_STEP_J = 1188.138e-9
DN_STEP_CYC = 620.8
T_STEP = DN_STEP_CYC / F_HZ
SLICE_RET_W = 0.12536e-9 / T_STEP        # 32 KiB resident head, characterized latch slices (5.049 uW)
DN_TILE_LEAK_W = 4.166431324e-07         # dn_idle.rpt leakage (extracted)
P_RET = SLICE_RET_W + DN_TILE_LEAK_W     # 5.465 uW
GDN40_STEP_J = 28029.891e-9
GDN40_STEP_CYC = 6259.0
GDN40_TILE_LEAK_W = 8.081480587e-07
E_ICG_CYC = 5.279060954199999e-14
I8_MAC_J = 30.680657296868176e-12        # M5A placed-VCD INT8 tile pJ/MAC-slot (transferred)
BIT_READ_J = 1.8340027793739686e-06 / 5094144  # 0.360 pJ/bit, v2 ledger weight_fetch row (tagged MODELED there)
CELL_CYC_J = 1070.842e-9 / 620.8 / 115704      # routed DN tile dynamic energy per cell per cycle (proxy)
TIMER_CELLS, WAKE_CELLS, ENC_CELLS = 100, 400, 400  # assumed controller cell counts (no netlist)
DN_IDLE_ON_W, GDN_IDLE_ON_W = 3.707057983e-02, 7.268215716e-02  # ungated idle power, *_idle.rpt
RET_W_PER_BYTE = SLICE_RET_W / 32768
I8_LEAK16_W = 1.294e-6                   # rtl_xrac/rpt_i8/system_i8.json P_leak_W (16-lane INT8 tile)
I8_LEAK64_W = 4 * I8_LEAK16_W            # 64-lane scaling (5.176 uW)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tool_sha():
    return sha256_file(TOOL)


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if isinstance(o, dict):
        sh = tool_sha()
        o = {"tool_sha256": sh, **{k: v for k, v in o.items() if k != "tool_sha256"}}
        prov = f"{OUT}/provenance/bench_t1a2_iot.{sh[:12]}.py"
        if not os.path.exists(prov):
            import shutil
            os.makedirs(os.path.dirname(prov), exist_ok=True)
            shutil.copyfile(TOOL, prov)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def jload(p):
    with open(p) as f:
        return json.load(f)


def bucket(n):
    """log2 bucket (bit length) of a non-negative tick count, clipped to DTB-1."""
    n = np.asarray(n, dtype=np.int64)
    return np.minimum(np.where(n > 0, np.floor(np.log2(np.maximum(n, 1))).astype(np.int64) + 1, 0), DTB - 1)


def fifo_ticks(t):
    """One packet per tick: tick_i = max(t_i, tick_{i-1} + 1). Returns ticks and number of shifted packets."""
    out = np.asarray(t, dtype=np.int64) - np.arange(len(t))
    out = np.maximum.accumulate(out) + np.arange(len(t))
    return out, int((out != np.asarray(t)).sum())


# ============================================================================ Stage 0
def parse_raw():
    zp = f"{DATA}/data.zip"
    meta = {"zip_bytes": os.path.getsize(zp), "zip_sha256": sha256_file(zp)}
    meta["zip_md5"] = hashlib.md5(open(zp, "rb").read()).hexdigest()
    with zipfile.ZipFile(zp) as z:
        info = z.getinfo("data.txt")
        meta["txt_bytes"] = info.file_size
        meta["txt_member_date"] = "%04d-%02d-%02d %02d:%02d:%02d" % info.date_time
        raw = z.read("data.txt")
    meta["txt_sha256"] = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("ascii", errors="replace").splitlines()
    meta["lines"] = len(lines)
    ts, vals, n_short, n_bad, n_id = [], [], 0, 0, 0
    for ln in lines:
        p = ln.split()
        if len(p) != 8:
            n_short += 1
            continue
        try:
            mid = int(p[3])
            v = (float(p[4]), float(p[5]), float(p[6]), float(p[7]))
        except ValueError:
            n_bad += 1
            continue
        if not 1 <= mid <= NS:
            n_id += 1
            continue
        ts.append(p[0] + "T" + p[1])
        vals.append((mid, int(p[2])) + v)
    t = np.array(ts, dtype="datetime64[us]").astype(np.int64)
    a = np.array(vals, dtype=np.float64)
    o = np.argsort(t, kind="stable")
    meta.update({"dropped_not_8_fields": n_short, "dropped_unparseable": n_bad, "dropped_moteid_outside_1_54": n_id, "kept": int(len(o))})
    return t[o], a[o], meta


def make_queries(tick, sens, rng):
    """Per packet position p: query sensor (-1 none), idle ticks after packet p, lag in packets."""
    n = len(tick)
    last = np.full(NS, -1, dtype=np.int64)
    qs = np.full(n, -1, dtype=np.int64)
    qn = np.zeros(n, dtype=np.int64)
    lag = np.zeros(n, dtype=np.int64)
    gap_next = np.append(np.diff(tick), 0)
    draw = rng.random(n)
    pick = rng.random(n)
    off = rng.random(n)
    for p in range(n):
        last[sens[p]] = p
        if p == n - 1 or gap_next[p] < 2 or draw[p] >= Q_PROB:
            continue
        lg = p - last
        el = np.flatnonzero((last >= 0) & (lg >= LAG_MIN) & (lg <= LAG_MAX))
        if not len(el):
            continue
        q = el[int(pick[p] * len(el))]
        qs[p] = q
        qn[p] = 1 + int(off[p] * (gap_next[p] - 1))
        lag[p] = lg[q]
    return qs, qn, lag


def labels_for(sens, bins, qs):
    """Target = bin of the queried sensor's last packet at or before p (within split)."""
    last_bin = np.full(NS, -1, dtype=np.int64)
    y = np.full(len(sens), -1, dtype=np.int64)
    for p in range(len(sens)):
        last_bin[sens[p]] = bins[p]
        if qs[p] >= 0:
            y[p] = last_bin[qs[p]]
            assert y[p] >= 0
    return y


def baselines(sp, raw, bins, ytr_prior, edges, gmed, smed):
    """Non-associative baselines (no per-sensor stream memory) on one split's queries."""
    m = sp["qs"] >= 0
    p = np.flatnonzero(m)
    y = sp["y"][m]
    q = sp["qs"][m]
    out = {"n_queries": int(m.sum())}
    out["global_majority"] = float((y == ytr_prior["global"]).mean())
    out["last_global_packet"] = float((bins[p] == y).mean())
    out["sensor_prior_train_majority"] = float((ytr_prior["sensor"][q] == y).mean())
    cs = np.concatenate([[0.0], np.cumsum(raw)])
    lo = np.maximum(p + 1 - CTX, 0)
    win_mean = (cs[p + 1] - cs[lo]) / (p + 1 - lo)
    # recent-global-level + static sensor offset (median-based offsets from TRAIN)
    est = np.array([np.median(raw[a:b + 1]) for a, b in zip(lo, p)]) + (smed[q] - gmed)
    out["global_level_plus_sensor_offset"] = float((np.searchsorted(edges, est, side="right") == y).mean())
    out["recent_global_mean_bin"] = float((np.searchsorted(edges, win_mean, side="right") == y).mean())
    out["per_sensor_memory_oracle"] = 1.0
    nb = {k: v for k, v in out.items() if k not in ("n_queries", "per_sensor_memory_oracle")}
    out["best_non_associative"] = max(nb.values())
    out["best_non_associative_name"] = max(nb, key=nb.get)
    return out


def energy_on_off(n_ticks, n_act, t_tick=TICK_S, e_step=DN_STEP_J, t_step=T_STEP, p_ret=P_RET):
    e_on = n_act * e_step + (n_ticks * t_tick - n_act * t_step) * p_ret
    e_off = n_ticks * e_step + n_ticks * (t_tick - t_step) * p_ret
    return e_on, e_off


def stage0():
    t0 = time.time()
    t_us, a, meta = parse_raw()
    sens = a[:, 0].astype(np.int64) - 1
    tick_raw = (t_us - t_us[0]) // int(TICK_S * 1e6)
    tick, n_shift = fifo_ticks(tick_raw)
    N = len(tick)
    cut = [0, int(N * SPLIT[0]), int(N * SPLIT[1]), N]
    names = ("train", "val", "test")
    rng = np.random.default_rng(Q_SEED)
    splits = {}
    for i, nm in enumerate(names):
        sl = slice(cut[i], cut[i + 1])
        tk = tick[sl] - tick[cut[i]]
        qs, qn, lag = make_queries(tk, sens[sl], rng)
        splits[nm] = {"sl": sl, "tick": tk, "s": sens[sl], "qs": qs, "qn": qn, "lag": lag, "t_us": t_us[sl]}
    # ---- channel selection on TRAIN only
    chsel = {}
    store = {}
    for ch, col in CHANNELS.items():
        raw_tr = a[splits["train"]["sl"], col]
        edges = np.unique(np.quantile(raw_tr, np.arange(1, NB) / NB))
        gmed = float(np.median(raw_tr))
        smed = np.array([np.median(raw_tr[splits["train"]["s"] == s]) if (splits["train"]["s"] == s).any() else gmed for s in range(NS)])
        bins_all = {nm: np.searchsorted(edges, a[splits[nm]["sl"], col], side="right") for nm in names}
        btr = bins_all["train"]
        prior = {"global": int(np.bincount(btr, minlength=NB).argmax()),
                 "sensor": np.array([np.bincount(btr[splits["train"]["s"] == s], minlength=NB).argmax() if (splits["train"]["s"] == s).any()
                                     else 0 for s in range(NS)])}
        ys = {nm: labels_for(splits[nm]["s"], bins_all[nm], splits[nm]["qs"]) for nm in names}
        sp_tr = dict(splits["train"], y=ys["train"])
        chsel[ch] = {"effective_bins": int(len(edges) + 1), "train_baselines": baselines(sp_tr, raw_tr, btr, prior, edges, gmed, smed)}
        store[ch] = (edges, bins_all, ys, prior, gmed, smed)
    chosen = min(chsel, key=lambda c: chsel[c]["train_baselines"]["best_non_associative"])
    edges, bins_all, ys, prior, gmed, smed = store[chosen]
    col = CHANNELS[chosen]
    per_split = {}
    os.makedirs(CACHE, exist_ok=True)
    for nm in names:
        sp = splits[nm]
        b = bins_all[nm]
        y = ys[nm]
        T = int(sp["tick"][-1] + 1)
        nq = int((sp["qs"] >= 0).sum())
        qt = sp["tick"][sp["qs"] >= 0] + sp["qn"][sp["qs"] >= 0]
        act = len(np.unique(np.concatenate([sp["tick"], qt])))
        assert act == len(sp["tick"]) + nq, "query ticks must be silent and unique"
        e_on, e_off = energy_on_off(T, act)
        e_on_pk, e_off_pk = energy_on_off(T, len(sp["tick"]))
        gaps = np.diff(sp["tick"]) - 1
        day = (sp["t_us"] // 86_400_000_000).astype(np.int64)
        per_split[nm] = {"packets": int(len(sp["tick"])), "queries": nq, "ticks": T, "hours": T * TICK_S / 3600,
                         "start": str(np.datetime64(int(sp["t_us"][0]), "us")), "end": str(np.datetime64(int(sp["t_us"][-1]), "us")),
                         "distinct_sensors_packets": int(len(np.unique(sp["s"]))), "distinct_sensors_queried": int(len(np.unique(sp["qs"][sp["qs"] >= 0]))),
                         "packets_per_s": len(sp["tick"]) / (T * TICK_S), "queries_per_s": nq / (T * TICK_S),
                         "silent_tick_frac_packets_only": 1 - len(sp["tick"]) / T, "silent_tick_frac_with_queries": 1 - act / T,
                         "skip_ceiling_retention_adjusted_x": e_off / e_on, "skip_ceiling_packets_only_x": e_off_pk / e_on_pk,
                         "retention_share_of_skip_on_energy": (T * TICK_S - act * T_STEP) * P_RET / e_on,
                         "gap_ticks_pct_50_90_99_max": [float(x) for x in np.percentile(gaps, [50, 90, 99])] + [int(gaps.max())],
                         "query_lag_packets_pct_5_50_95": [float(x) for x in np.percentile(sp["lag"][sp["qs"] >= 0], [5, 50, 95])],
                         "query_idle_ticks_pct_50_95": [float(x) for x in np.percentile(sp["qn"][sp["qs"] >= 0], [50, 95])],
                         "label_hist": np.bincount(y[y >= 0], minlength=NB).tolist(),
                         "days": int(len(np.unique(day)))}
        if nm != "train":
            per_split[nm]["baselines"] = baselines(dict(sp, y=y), a[sp["sl"], col], b, prior, edges, gmed, smed)
        np.savez(f"{CACHE}/{nm}.npz", tick=sp["tick"], s=sp["s"], b=b, qs=sp["qs"], qn=sp["qn"], y=y, lag=sp["lag"], day=day)
    # leakage checks
    assert splits["train"]["t_us"][-1] <= splits["val"]["t_us"][0]
    assert splits["val"]["t_us"][-1] <= splits["test"]["t_us"][0]
    head = per_split["val"]["baselines"]
    headroom = 100 * (1.0 - head["best_non_associative"])
    out = {"dataset": {"name": "Intel Berkeley Research Lab 54-mote sensor data (2004)", "primary_url": PRIMARY_URL,
                       "primary_status_2026_12_05": "TCP connect refused on 80 and 443 from the VM and from the workstation (host resolves to 128.52.128.91)",
                       "mirror_url": MIRROR_URL, "mirror_commit": MIRROR_COMMIT,
                       "pinned": {"zip_bytes": ZIP_BYTES, "zip_sha256": ZIP_SHA256, "zip_md5": ZIP_MD5, "txt_bytes": TXT_BYTES},
                       "measured": meta,
                       "integrity_ok": meta["zip_sha256"] == ZIP_SHA256 and meta["zip_bytes"] == ZIP_BYTES and meta["txt_bytes"] == TXT_BYTES,
                       "cross_check": "no publisher checksum exists; member date 2004-05-26 and ~2.3 M rows match labdata.html description; "
                                      "mirror is a third-party copy (UNVERIFIED against the CSAIL original bytes)",
                       "raw_data_committed": False},
           "cleaning": {"rule": "8 fields, numeric, moteid in 1..54; faulty readings (e.g. 122.153 C stuck-high) KEPT as real gateway input",
                        "distinct_sensor_ids": int(len(np.unique(sens))), "sensor_ids": (np.unique(sens) + 1).tolist(),
                        "fifo_shifted_packets": n_shift, "fifo_shifted_frac": n_shift / N,
                        "fifo_max_shift_ticks": int((tick - tick_raw).max())},
           "protocol": {"tick_s": TICK_S, "split_by_packet_count": SPLIT, "lag_packets": [LAG_MIN, LAG_MAX], "query_prob": Q_PROB, "query_seed": Q_SEED,
                        "bins": NB, "bins_fitted_on": "train", "state_reset_at_split_boundaries": True},
           "channel_selection": {"rule": "argmin over channels of best non-associative TRAIN baseline", "per_channel": chsel, "chosen": chosen,
                                 "bin_edges": edges.tolist()},
           "splits": per_split,
           "gate": {"distinct_sensors_ge_30": bool(len(np.unique(sens)) >= 30 and all(per_split[n]["distinct_sensors_queried"] >= 30 for n in names)),
                    "chronological_zero_leakage": True,
                    "val_headroom_pp_over_best_non_associative": headroom, "headroom_min_pp": HEADROOM_MIN_PP,
                    "task_requires_per_sensor_memory": bool(headroom >= HEADROOM_MIN_PP)},
           "wall_s": round(time.time() - t0, 1)}
    g = out["gate"]
    g["verdict"] = "PASS" if (g["distinct_sensors_ge_30"] and g["task_requires_per_sensor_memory"] and out["dataset"]["integrity_ok"]) else "KILL"
    jdump(out, f"{OUT}/stage0_pregate.json")
    print(json.dumps({"chosen": chosen, "gate": g, "test": {k: per_split["test"][k] for k in ("packets", "queries", "hours", "silent_tick_frac_with_queries",
                      "skip_ceiling_retention_adjusted_x", "retention_share_of_skip_on_energy")},
                      "val_baselines": per_split["val"]["baselines"]}, indent=1))


def load_split(nm):
    z = np.load(f"{CACHE}/{nm}.npz")
    d = {k: z[k] for k in z.files}
    d["gap"] = np.concatenate([[0], np.diff(d["tick"]) - 1]).astype(np.int64)
    return d


# ============================================================================ integer DN4 (copied from T1-A, dlambda=-16)
_Q = {}


def qmod():
    if not _Q:
        sys.path.insert(0, os.path.dirname(os.path.abspath(TOOL)))
        import bench_m10b_preroute_qual as qq  # read-only import
        if len(qq.LOG2A) == qq.NODECAY + 1:  # extended software tile: index IDLE_DI = per-tick idle transition
            qq.LOG2A = np.append(qq.LOG2A, np.int64(DLAM_IDLE))
            qq.m10a.LOG2A = qq.LOG2A
        assert len(qq.LOG2A) == IDLE_DI + 1 and qq.LOG2A[IDLE_DI] == DLAM_IDLE == -(1 << IDLE_SHIFT)
        _Q["q"] = qq
    return _Q["q"]


def idle_jump(M, lam, Bh, n):
    """Exact n-silent-tick transition (shift/sub/compare only)."""
    Q = qmod()
    nz = n > 0
    alive = Bh > 0
    lam = np.where(nz, np.where(alive, np.maximum(lam - np.left_shift(n, IDLE_SHIFT), I32_MIN), Q.CANON), lam)
    e, _ = Q.CFG.ef(lam)
    dead = nz & Q.dead_rule(e, Bh)
    if dead.any():
        M[dead] = 0
        Bh = np.where(dead, 0, Bh)
        lam = np.where(dead, Q.CANON, lam)
    return lam, Bh, int(dead.sum())


def idle_tick_ref(lam, Bh):
    Q = qmod()
    if Bh == 0:
        return int(Q.CANON), 0, False
    lam = int(np.clip(lam + DLAM_IDLE, I32_MIN, I32_MAX))
    e, _ = Q.CFG.ef(np.int64(lam))
    if bool(Q.dead_rule(e, Bh)):
        return int(Q.CANON), 0, True
    return lam, Bh, False


def ev_step(M, lam, Bh, ki, ks, v, di, bj):
    """mix_b16 loop body for one stream (arrays shaped (1, ...)); M modified in place."""
    Q = qmod()
    m = int(round(math.log2(K_TOP)))
    ls = np.clip(np.where(Bh > 0, lam + Q.LOG2A[di], Q.CANON), I32_MIN, I32_MAX)
    e, f = Q.CFG.ef(ls)
    dead = Q.dead_rule(e, Bh)
    if dead.any():
        M[dead] = 0
        Bh = np.where(dead, 0, Bh)
        ls = np.where(dead, Q.CANON, ls)
        e, f = Q.CFG.ef(ls)
    at = bj < 5
    ix = np.broadcast_to(ki[..., None], ki.shape + (DK,))
    rows = np.take_along_axis(M, ix, 1)
    acc = np.where(ks[..., None] > 0, rows, -rows).sum(1)
    err = v - Q.scale(acc, f, e - m)
    dl = np.where(at[:, None], Q.rsg(err, np.where(at, bj, 0)[:, None]), 0)
    dlp = Q.scale(dl, f, -e, inv=True)
    new = rows + np.where(ks[..., None] > 0, dlp[:, None, :], -dlp[:, None, :])
    mx = np.abs(new).max((1, 2))
    np.put_along_axis(M, ix, new, 1)
    ov = at & (mx > Q.LIM)
    nres = int(ov.sum())
    if ov.any():
        s = np.where(ov, Q.m10a.nbits_over(mx, Q.LIM) + Q.CFG.h, 0)
        M[ov] = Q.rsg(M[ov], s[ov][:, None, None])
        ls = np.clip(ls + np.left_shift(s, Q.LF), I32_MIN, I32_MAX)
        Bh = np.where(ov, np.abs(M).max((1, 2)), Bh)
    Bh = np.where(at & ~ov, np.maximum(Bh, mx), Bh)
    assert Bh.max(initial=0) <= Q.LIM
    return ls, Bh, int(dead.sum()), nres


def int_read(M, lam, qi, qs):
    Q = qmod()
    m = int(round(math.log2(K_TOP)))
    e, f = Q.CFG.ef(lam)
    rows = M[:, qi]
    return Q.scale(np.where(qs[None, :, None] > 0, rows, -rows).sum(1), f, e - m)


def skip_on(d, LUT, t_end=None, want_digest=False):
    """Event-driven integer DN4 over one continuous split stream. Events = packets, reads = queries (silent ticks).
    Returns int reads per query (nq, dk), digests at every wake, end digest at tick t_end-1, stats."""
    Q = qmod()
    tick, code = d["tick"], d["s"] * NB + d["b"]
    qp = np.flatnonzero(d["qs"] >= 0)
    if t_end is not None:
        keep = tick < t_end
        tick, code = tick[keep], code[keep]
        qp = qp[(d["tick"][qp] + d["qn"][qp]) < t_end]
    qt = d["tick"][qp] + d["qn"][qp]
    t = np.concatenate([tick, qt])
    k = np.concatenate([np.zeros(len(tick), np.int64), np.ones(len(qt), np.int64)])
    ag = np.concatenate([code, np.arange(len(qt))])
    o = np.lexsort((k, t))
    t, k, ag = t[o], k[o], ag[o]
    M = np.zeros((1, DK, DK), dtype=np.int64)
    lam = np.array([Q.CANON], dtype=np.int64)
    Bh = np.zeros(1, dtype=np.int64)
    tau = -1
    reads = np.zeros((len(qt), DK), dtype=np.int64)
    dig = {}
    st = {"wakes": 0, "reads": 0, "idle_deaths": 0, "event_deaths": 0, "rescales": 0, "max_idle_gap": 0}
    for tk, kd, a in zip(t.tolist(), k.tolist(), ag.tolist()):
        n = tk - tau - (kd == 0)
        st["max_idle_gap"] = max(st["max_idle_gap"], n)
        lam, Bh, nd = idle_jump(M, lam, Bh, np.array([n], np.int64))
        st["idle_deaths"] += nd
        if kd == 0:
            lam, Bh, d1, r1 = ev_step(M, lam, Bh, LUT["ki"][a][None], LUT["ks"][a][None], LUT["v"][a][None], LUT["di"][a:a + 1], LUT["bj"][a:a + 1])
            st["event_deaths"] += d1
            st["rescales"] += r1
            st["wakes"] += 1
        else:
            qsen = int(d["qs"][qp[a]])
            reads[a] = int_read(M, lam, LUT["qi"][qsen], LUT["qs"][qsen])[0]
            st["reads"] += 1
        if want_digest:
            dig[tk] = Q.h8(M[0], [int(lam[0]), int(Bh[0])])
        tau = tk
    end = None
    if t_end is not None:
        lam, Bh, nd = idle_jump(M, lam, Bh, np.array([t_end - 1 - tau], np.int64))
        st["idle_deaths"] += nd
        end = Q.h8(M[0], [int(lam[0]), int(Bh[0])])
    return reads, dig, end, st, qp


class _Lazy:
    def __init__(self, tab, idx):
        self.tab, self.idx = tab, idx

    def __getitem__(self, t):
        return self.tab[self.idx[t]]

    def __len__(self):
        return len(self.idx)


def dense_tile_oracle(d, LUT, t_end, want):
    """Repo tile model dn_unbuf_b16 stepped on EVERY tick (silent tick: di=IDLE_DI, bj=5); query LUT per tick."""
    Q = qmod()
    code = np.full(t_end, NCODE, dtype=np.int64)
    keep = d["tick"] < t_end
    code[d["tick"][keep]] = (d["s"] * NB + d["b"])[keep]
    qsel = np.zeros(t_end, dtype=np.int64)
    qp = np.flatnonzero(d["qs"] >= 0)
    qt = d["tick"][qp] + d["qn"][qp]
    qp, qt = qp[qt < t_end], qt[qt < t_end]
    qsel[qt] = d["qs"][qp]
    ki = np.vstack([LUT["ki"], np.arange(K_TOP)[None]])
    ks = np.vstack([LUT["ks"], np.ones((1, K_TOP), np.int64)])
    v = np.vstack([LUT["v"], np.zeros((1, DK), np.int64)])
    di = np.append(LUT["di"], IDLE_DI)
    bj = np.append(LUT["bj"], 5)
    tr = {"ki": _Lazy(ki, code), "ks": _Lazy(ks, code), "v": _Lazy(v, code), "di": _Lazy(di, code), "bj": _Lazy(bj, code),
          "qi": _Lazy(LUT["qi"], qsel), "qs": _Lazy(LUT["qs"], qsel)}
    ys, dg, led, mem, valid = Q.dn_unbuf_b16(tr, DK, K_TOP)
    return {"y_q": np.asarray(ys)[qt], "dig": {int(t): dg[t] for t in want}, "end": dg[-1], "qp": qp}


# ============================================================================ torch models
_T = {}


def torch_mods():
    if _T:
        return _T
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(THREADS)
    Q = qmod()
    L2A_LV = torch.tensor(sorted(set((Q.LOG2A[:Q.NODECAY + 1] / 65536.0).tolist())), dtype=torch.float32)
    DL = DLAM_IDLE / 65536.0

    def ste(soft, hard):
        return soft + (hard - soft).detach()

    def fq_w(w):
        s = w.detach().abs().max().clamp(min=1e-8) / 127
        return torch.round(w / s).clamp(-127, 127) * s

    def fq_act(x, s):
        return torch.round(x / s).clamp(-127, 127) * s

    class Head(nn.Module):
        """Shared readout: [state | qemb(query sensor) | remb(bucket(idle ticks))] -> 64 -> NB."""

        def __init__(self, d):
            super().__init__()
            self.qemb, self.remb = nn.Embedding(NS, EMB), nn.Embedding(DTB, GEMB)
            self.l1, self.l2 = nn.Linear(d + EMB + GEMB, 64), nn.Linear(64, NB)
            self.qin = self.qh = None

        def forward(self, x, q, qn, quant=False):
            qb = torch.from_numpy(bucket(qn))
            q = torch.from_numpy(q)
            if not quant:
                return self.l2(F.relu(self.l1(torch.cat([x, self.qemb(q), self.remb(qb)], -1))))
            z = torch.cat([fq_act(x, self.qin), fq_w(self.qemb.weight)[q], fq_w(self.remb.weight)[qb]], -1)
            h = F.relu(F.linear(z, fq_w(self.l1.weight), self.l1.bias))
            return F.linear(fq_act(h, self.qh), fq_w(self.l2.weight), self.l2.bias)

    class DN4(nn.Module):
        """Float twin of the integer DN4 head: lazy scale S = 2^lc * Sp, sparse top-K row gather/scatter."""
        kind = "state"

        def __init__(self):
            super().__init__()
            self.K = nn.Parameter(torch.randn(NS, DK))
            self.V = nn.Parameter(torch.randn(NCODE, DK) * 0.3)
            self.A = nn.Parameter(torch.full((NCODE,), -5.0))   # log2 decay = -softplus(A), snapped to LOG2A grid
            self.B = nn.Parameter(torch.full((NCODE,), -3.0))   # bj = round(5 sigmoid(B)), beta = 2^-bj (bj>=5 -> 0)
            self.head = Head(DK)

        def levels(self, c):
            l2s = -F.softplus(self.A[c])
            l2h = L2A_LV[(l2s.detach()[..., None] - L2A_LV).abs().argmin(-1)]
            b = 5 * torch.sigmoid(self.B[c])
            bh = torch.round(b)
            beta = ste(torch.exp2(-b), torch.where(bh >= 5, 0.0, torch.exp2(-bh)))
            return ste(l2s, l2h), beta

        def key(self, s):
            x = self.K[s]
            idx = x.detach().abs().topk(K_TOP, -1).indices
            soft = (x / x.norm(dim=-1, keepdim=True).clamp(min=1e-3) * math.sqrt(K_TOP)).gather(-1, idx)
            hard = torch.where(x.detach().gather(-1, idx) >= 0, 1.0, -1.0)
            return idx, ste(soft, hard)

        def init_state(self, B):
            return torch.zeros(B, DK, DK), torch.zeros(B)

        def step(self, st, s, c, gap, t):
            Sp, lc = st
            l2a, beta = self.levels(c)
            lc = lc + torch.clamp(gap * DL + l2a, min=-12.0)  # float-twin only clamp (integer engine: exact death rule)
            sc = torch.exp2(lc)
            idx, kv = self.key(s)
            ix = idx[:, :, None].expand(-1, -1, DK)
            rows = Sp.gather(1, ix)
            err = 2 * torch.tanh(self.V[c]) - sc[:, None] * (kv[:, :, None] * rows).sum(1) / K_TOP
            Sp = Sp.scatter_add(1, ix, (beta / sc)[:, None, None] * kv[:, :, None] * err[:, None, :])
            if t % 8 == 7:
                Sp, lc = Sp * torch.exp2(lc)[:, None, None], torch.zeros_like(lc)
            return Sp, lc

        def read(self, st, q, qn):
            Sp, lc = st
            idx, kv = self.key(q)
            rows = Sp.gather(1, idx[:, :, None].expand(-1, -1, DK))
            return torch.exp2(lc + qn * DL)[:, None] * (kv[:, :, None] * rows).sum(1) * (READ_GAIN / K_TOP)

        def detach(self, st):
            return tuple(x.detach() for x in st)

    class GDN(nn.Module):
        kind = "state"

        def __init__(self):
            super().__init__()
            self.K = nn.Parameter(torch.randn(NS, DK))
            self.V = nn.Parameter(torch.randn(NCODE, DK) * 0.3)
            self.A = nn.Parameter(torch.full((NCODE,), 6.0))
            self.B = nn.Parameter(torch.full((NCODE,), 2.0))
            self.a0 = nn.Parameter(torch.tensor(9.0))
            self.head = Head(DK)

        def init_state(self, B):
            return torch.zeros(B, DK, DK)

        def step(self, S, s, c, gap, t):
            k = F.normalize(self.K[s], dim=-1)
            S = S * (torch.exp(gap * F.logsigmoid(self.a0)) * torch.sigmoid(self.A[c]))[:, None, None]
            err = self.V[c] - torch.einsum("bk,bkd->bd", k, S)
            return torch.baddbmm(S, k[:, :, None], torch.sigmoid(self.B[c])[:, None, None] * err[:, None, :])

        def read(self, S, q, qn):
            return torch.einsum("bk,bkd->bd", F.normalize(self.K[q], dim=-1), S) * torch.exp(qn * F.logsigmoid(self.a0))[:, None] * READ_GAIN

        def detach(self, S):
            return S.detach()

    class GRUED(nn.Module):
        kind = "gru"

        def __init__(self, h):
            super().__init__()
            self.h = h
            self.semb, self.bemb, self.demb = nn.Embedding(NS, EMB), nn.Embedding(NB, EMB), nn.Embedding(DTB, GEMB)
            self.gru = nn.GRU(2 * EMB + GEMB, h, batch_first=True)
            self.head = Head(h)

    _T.update({"torch": torch, "nn": nn, "F": F, "DN4": DN4, "GDN": GDN, "GRUED": GRUED, "fq_w": fq_w, "fq_act": fq_act})
    return _T


def build(fam):
    T = torch_mods()
    if fam in ("DN4", "GDN"):
        return T[fam]()
    return T["GRUED"](int(fam.split("ED")[1]))


def chunk_feats(m, st, d, a, z):
    """Forward packets [a, z) for streams d (dict of (B, L) arrays). Returns state, feats, (q, qn, y) of the queries."""
    torch = torch_mods()["torch"]
    sl = (slice(None), slice(a, z))
    s, b, gap, qs = d["s"][sl], d["b"][sl], d["gap"][sl], d["qs"][sl]
    bi, ti = np.nonzero(qs >= 0)
    if m.kind == "gru":
        x = torch.cat([m.semb(torch.from_numpy(s)), m.bemb(torch.from_numpy(b)), m.demb(torch.from_numpy(bucket(gap)))], -1)
        y, st = m.gru(x, st)
        f = y[torch.from_numpy(bi), torch.from_numpy(ti)]
    else:
        c = s * NB + b
        gt = torch.from_numpy(gap.astype(np.float32))
        qn = d["qn"][sl].astype(np.float32)
        idx, val = [], []
        for t in range(z - a):
            st = m.step(st, torch.from_numpy(s[:, t]), torch.from_numpy(c[:, t]), gt[:, t], t)
            w = np.flatnonzero(ti == t)
            if len(w):  # read all streams (batch-shaped state), keep the querying ones
                r = m.read(st, torch.from_numpy(np.maximum(qs[:, t], 0)), torch.from_numpy(qn[:, t]))
                idx.append(w)
                val.append(r[torch.from_numpy(bi[w])])
        f = torch.cat(val)[torch.from_numpy(np.argsort(np.concatenate(idx)))] if idx else torch.zeros(0, DK)
    return st, f, (qs[bi, ti], d["qn"][sl][bi, ti], d["y"][sl][bi, ti])


def streams_of(d, B, L=None, starts=None):
    L = L or len(d["s"]) // B
    starts = starts if starts is not None else np.arange(B) * L
    return {k: np.stack([d[k][s0:s0 + L] for s0 in starts]) for k in ("s", "b", "gap", "qs", "qn", "y")}


def init_st(m, B):
    torch = torch_mods()["torch"]
    return torch.zeros(1, B, m.h) if m.kind == "gru" else m.init_state(B)


def detach_st(m, st):
    return st.detach() if m.kind == "gru" else m.detach(st)


def eval_streams(m, d, ch=512):
    torch = torch_mods()["torch"]
    st = init_st(m, d["s"].shape[0])
    P, Y = [], []
    with torch.no_grad():
        for a in range(0, d["s"].shape[1], ch):
            st, f, (q, qn, y) = chunk_feats(m, st, d, a, min(a + ch, d["s"].shape[1]))
            if len(y):
                P.append(m.head(f, q, qn).argmax(-1).numpy())
                Y.append(y)
    return float((np.concatenate(P) == np.concatenate(Y)).mean())


def train(fam, seed, steps=STEPS, tag=""):
    T = torch_mods()
    torch, F = T["torch"], T["F"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = streams_of(load_split("train"), B_TR)
    dv = load_split("val")
    Lv = len(dv["s"])
    va = streams_of(dv, VAL_STREAMS, VAL_LEN, starts=(np.arange(VAL_STREAMS) * ((Lv - VAL_LEN) // (VAL_STREAMS - 1))))
    m = build(fam)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    L = tr["s"].shape[1]
    nch = L // CH
    os.makedirs(CKDIR, exist_ok=True)
    ck = f"{CKDIR}/{fam}{tag}_s{seed}.pt"
    curve, best = [], (-1.0, -1)
    st = init_st(m, B_TR)
    t0 = time.time()
    losses = []
    for step in range(steps):
        ci = step % nch
        if ci == 0:
            st = init_st(m, B_TR)
        st, f, (q, qn, y) = chunk_feats(m, st, tr, ci * CH, (ci + 1) * CH)
        loss = F.cross_entropy(m.head(f, q, qn), torch.from_numpy(y))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st = detach_st(m, st)
        losses.append(float(loss.detach()))
        if (step + 1) % VAL_EVERY == 0 or step == steps - 1:
            acc = eval_streams(m, va)
            curve.append({"step": step + 1, "loss": float(np.mean(losses[-VAL_EVERY:])), "val_acc": acc, "t_s": round(time.time() - t0, 1)})
            print(fam, seed, curve[-1], flush=True)
            if acc > best[0]:
                best = (acc, step + 1)
                torch.save(m.state_dict(), ck)
    r = {"family": fam, "seed": seed, "tag": tag, "steps": steps, "chunk": CH, "streams": B_TR, "lr": LR, "best_step": best[1], "best_val_acc": best[0],
         "curve": curve, "train_s": round(time.time() - t0, 1), "params": int(sum(p.numel() for p in m.parameters())),
         "torch": torch.__version__, "ckpt_sha256": sha256_file(ck), "packets_seen": steps * CH * B_TR, "train_packets": int(L * B_TR)}
    jdump(r, f"{OUT}/runs/train_{fam}{tag}_s{seed}.json")
    return r


def load_model(fam, seed, tag=""):
    torch = torch_mods()["torch"]
    m = build(fam)
    m.load_state_dict(torch.load(f"{CKDIR}/{fam}{tag}_s{seed}.pt", weights_only=True))
    m.eval()
    return m


def dn4_int_tables(m):
    torch = torch_mods()["torch"]
    Q = qmod()
    with torch.no_grad():
        c = torch.arange(NCODE)
        l2a, _ = m.levels(c)
        bj = torch.round(5 * torch.sigmoid(m.B)).long().numpy()
        V = np.clip(np.rint(2 * np.tanh(m.V.numpy().astype(np.float64)) * 65536), -(2 << 16), 2 << 16).astype(np.int64)
        Ks = m.K.numpy()
    di = np.array([int(np.argmin(np.abs(Q.LOG2A[:Q.NODECAY + 1] - x))) for x in l2a.numpy() * 65536], dtype=np.int64)
    qi, qs = Q.m4.topk_i(Ks, K_TOP)
    sc = np.arange(NCODE) // NB
    return {"ki": qi[sc].astype(np.int64), "ks": qs[sc].astype(np.int64), "v": V, "di": di, "bj": bj.astype(np.int64),
            "qi": qi.astype(np.int64), "qs": qs.astype(np.int64)}


def gru_w8a8_feats(m, d):
    """W8A8 fake-quant event-driven GRU over one continuous stream; returns h at query positions."""
    T = torch_mods()
    torch, fq_w = T["torch"], T["fq_w"]
    g = m.gru
    Wi, Wh = fq_w(g.weight_ih_l0.detach()), fq_w(g.weight_hh_l0.detach())
    bi_, bh_ = g.bias_ih_l0.detach(), g.bias_hh_l0.detach()
    H = m.h
    qp = np.flatnonzero(d["qs"] >= 0)
    want = np.zeros(len(d["s"]), dtype=bool)
    want[qp] = True
    out = torch.zeros(len(qp), H)
    k = 0
    with torch.no_grad():
        se, be, de = fq_w(m.semb.weight), fq_w(m.bemb.weight), fq_w(m.demb.weight)
        h = torch.zeros(H)
        for a in range(0, len(d["s"]), 8192):
            z = min(a + 8192, len(d["s"]))
            X = torch.cat([se[torch.from_numpy(d["s"][a:z])], be[torch.from_numpy(d["b"][a:z])], de[torch.from_numpy(bucket(d["gap"][a:z]))]], -1)
            GI = X @ Wi.T + bi_
            for t in range(z - a):
                gh = torch.addmv(bh_, Wh, h)
                gi = GI[t]
                r_ = torch.sigmoid(gi[:H] + gh[:H])
                zz = torch.sigmoid(gi[H:2 * H] + gh[H:2 * H])
                n_ = torch.tanh(gi[2 * H:] + r_ * gh[2 * H:])
                h = torch.round(((1 - zz) * n_ + zz * h) * 127).clamp(-127, 127) / 127
                if want[a + t]:
                    out[k] = h
                    k += 1
    return out, qp


def state_float_feats(m, d):
    """Float model (DN4 twin / FP32 GDN) over one continuous stream (B=1)."""
    torch = torch_mods()["torch"]
    one = {k: d[k][None] for k in ("s", "b", "gap", "qs", "qn", "y")}
    st = init_st(m, 1)
    F_ = []
    with torch.no_grad():
        for a in range(0, len(d["s"]), 4096):
            st, f, _ = chunk_feats(m, st, one, a, min(a + 4096, len(d["s"])))
            F_.append(f)
    return torch.cat(F_), np.flatnonzero(d["qs"] >= 0)


def deployed_feats(fam, m, d, LUT=None):
    torch = torch_mods()["torch"]
    if fam == "DN4":
        reads, _, _, st, qp = skip_on(d, LUT)
        return torch.from_numpy(np.left_shift(reads, 4).astype(np.float32) / 65536.0), qp, st
    if fam == "GDN":
        f, qp = state_float_feats(m, d)
        return f, qp, None
    f, qp = gru_w8a8_feats(m, d)
    return f, qp, None


def calibrate(m, f, q, qn):
    """INT8 readout scales: 99.9th percentile of |state features| and of the hidden layer under quantized inputs."""
    torch = torch_mods()["torch"]
    m.head.qin = float(torch.quantile(f.abs().flatten()[:4_000_000], 0.999).clamp(min=1e-6) / 127)
    m.head.qh = 1e9  # no clamp while measuring the hidden layer
    with torch.no_grad():
        z = torch.cat([torch_mods()["fq_act"](f, m.head.qin), torch_mods()["fq_w"](m.head.qemb.weight)[torch.from_numpy(q)],
                       torch_mods()["fq_w"](m.head.remb.weight)[torch.from_numpy(bucket(qn))]], -1)
        h = torch.relu(torch.nn.functional.linear(z, torch_mods()["fq_w"](m.head.l1.weight), m.head.l1.bias))
    m.head.qh = float(torch.quantile(h.flatten()[:4_000_000], 0.999).clamp(min=1e-6) / 127)


def evaluate(fam, seed, tag=""):
    torch = torch_mods()["torch"]
    m = load_model(fam, seed, tag)
    te = load_split("test")
    trs = load_split("train")
    cal = {k: v[:16384] for k, v in trs.items()}
    LUT = dn4_int_tables(m) if fam == "DN4" else None
    t0 = time.time()
    fc, qc, _ = deployed_feats(fam, m, cal, LUT)
    calibrate(m, fc, cal["qs"][qc], cal["qn"][qc])
    f, qp, sst = deployed_feats(fam, m, te, LUT)
    with torch.no_grad():
        pred = m.head(f, te["qs"][qp], te["qn"][qp], quant=True).argmax(-1).numpy()
    y = te["y"][qp]
    ok = pred == y
    out = {"family": fam, "seed": seed, "deployed_path": {"DN4": "integer DN4 skip-on (dn_unbuf_b16 arithmetic) + INT8 readout",
                                                          "GDN": "FP32 GDN head + INT8 readout"}.get(fam, "W8A8 event-driven GRU + INT8 readout"),
           "readout_int8_scales": [m.head.qin, m.head.qh], "test_queries": int(len(y)), "test_acc": float(ok.mean()),
           "test_within1_acc": float((np.abs(pred - y) <= 1).mean()),
           "per_day": {str(dd): [int((te["day"][qp] == dd).sum()), int(ok[te["day"][qp] == dd].sum())] for dd in np.unique(te["day"][qp])},
           "acc_by_lag_bin": {f"{a}-{b - 1}": float(ok[(te["lag"][qp] >= a) & (te["lag"][qp] < b)].mean())
                              for a, b in ((16, 32), (32, 64), (64, 129)) if ((te["lag"][qp] >= a) & (te["lag"][qp] < b)).any()},
           "pred_hist": np.bincount(pred, minlength=NB).tolist(), "eval_s": None, "skip_on_stats": sst}
    if True:  # float (unquantized) path on the same continuous test stream, all families
        ff, _ = state_float_feats(m, te)
        with torch.no_grad():
            pf = m.head(ff, te["qs"][qp], te["qn"][qp]).argmax(-1).numpy()
        out["float_twin_test_acc"] = float((pf == y).mean())
        out["float_vs_deployed_pred_agreement"] = float((pf == pred).mean())
    out["eval_s"] = round(time.time() - t0, 1)
    if fam == "DN4":
        out["lut_sha256"] = hashlib.sha256(b"".join(np.ascontiguousarray(LUT[k], dtype="<i8").tobytes() for k in sorted(LUT))).hexdigest()
    jdump(out | {"tag": tag}, f"{OUT}/runs/eval_{fam}{tag}_s{seed}.json")
    print(fam, seed, "test acc", out["test_acc"], out.get("float_twin_test_acc"), flush=True)
    return out


# ============================================================================ post-hoc sensitivity (NOT pre-registered)
SENS_MULT = 8
SENS_FAMS = ("GRU_ED64", "GRU_ED128", "GRU_ED256")


def float_test_acc(fam, seed, tag=""):
    torch = torch_mods()["torch"]
    m = load_model(fam, seed, tag)
    te = load_split("test")
    f, qp = state_float_feats(m, te)
    with torch.no_grad():
        pred = m.head(f, te["qs"][qp], te["qn"][qp]).argmax(-1).numpy()
    return float((pred == te["y"][qp]).mean())


def sensitivity():
    """(1) unquantized float accuracy of the main GRU checkpoints on the identical continuous test stream (W8A8 cost);
    (2) GRU-ED64/128/256 retrained with 8x the matched step budget (seed 0, everything else identical)."""
    out = {"label": "POST-HOC robustness checks, added after seeing the matched-budget GRU plateau (~41-43% test). NOT pre-registered; "
                    "they can only weaken the DN4 case, never strengthen it.", "steps_main": STEPS, "steps_long": SENS_MULT * STEPS}
    out["gru_float_vs_w8a8_main"] = {f"{f}_s{s}": {"float_test_acc": float_test_acc(f, s), "w8a8_test_acc": jload(f"{OUT}/runs/eval_{f}_s{s}.json")["test_acc"]}
                                     for f in FAMILIES if f.startswith("GRU") for s in SEEDS}
    tag = f"_long{SENS_MULT}x"
    out["long_budget"] = {}
    for f in SENS_FAMS:
        if not os.path.exists(f"{OUT}/runs/eval_{f}{tag}_s0.json"):
            train(f, 0, steps=SENS_MULT * STEPS, tag=tag)
            evaluate(f, 0, tag=tag)
        tr, ev = jload(f"{OUT}/runs/train_{f}{tag}_s0.json"), jload(f"{OUT}/runs/eval_{f}{tag}_s0.json")
        out["long_budget"][f] = {"steps": tr["steps"], "best_step": tr["best_step"], "best_val_acc": tr["best_val_acc"], "train_s": tr["train_s"],
                                 "final_train_loss": tr["curve"][-1]["loss"], "w8a8_test_acc": ev["test_acc"], "float_test_acc": ev["float_twin_test_acc"],
                                 "matched_budget_w8a8_test_acc_s0": jload(f"{OUT}/runs/eval_{f}_s0.json")["test_acc"]}
    jdump(out, f"{OUT}/sensitivity.json")
    print(json.dumps(out, indent=1))
    return out


# ============================================================================ oracles
ORACLE_H = float(os.environ.get("T1A2_ORACLE_H", "24"))


def oracle_check(seed):
    te = load_split("test")
    m = load_model("DN4", seed)
    LUT = dn4_int_tables(m)
    t_end = int(ORACLE_H * 3600 / TICK_S)
    reads, dig, end, st, qp = skip_on(te, LUT, t_end=t_end, want_digest=True)
    o = dense_tile_oracle(te, LUT, t_end, sorted(dig))
    assert np.array_equal(o["qp"], qp)
    mm_r = int((reads != o["y_q"]).any(1).sum())
    mm_d = int(sum(dig[t] != o["dig"][t] for t in dig))
    return {"seed": seed, "slice": f"first {ORACLE_H:g} h of the test split ({t_end} ticks)", "ticks": t_end,
            "events": int((te["tick"] < t_end).sum()), "reads_compared": int(len(qp)), "read_mismatch": mm_r,
            "digests_compared": len(dig), "digest_mismatch": mm_d, "end_mismatch": int(end != o["end"]), "skip_on_stats": st,
            "pass": mm_r == 0 and mm_d == 0 and end == o["end"],
            "note": "di=17 is the extended software tile (idle dlambda=-16), not the frozen M10b RTL"}


def oracle_directed():
    Q = qmod()
    rng = np.random.default_rng(0)
    bad, n_cases, deaths = 0, 0, 0
    for case in range(1500):
        Bh = int(rng.choice([0, 1, 2, 3, 100, 1 << 13, Q.LIM]))
        lam = int(rng.choice([int(Q.CANON), I32_MIN + 50, -(1 << 20), 1 << 20, int(rng.integers(-(1 << 22), 1 << 22))]))
        n = int(rng.choice([0, 1, 2, 3, 15, 16, 17, 511, 4096, int(rng.integers(0, 5000))])) if case >= 40 else int(rng.integers(100_000, 1_500_000))
        l1, b1 = lam, Bh
        for i in range(n):
            l1, b1, dd = idle_tick_ref(l1, b1)
            if b1 == 0:  # dead/empty is absorbing: remaining ticks keep CANON / 0
                deaths += int(dd)
                break
        M = np.zeros((1, 2, 2), dtype=np.int64)
        l2, b2, _ = idle_jump(M, np.array([lam], np.int64), np.array([Bh], np.int64), np.array([n], np.int64))
        bad += int((int(l2[0]), int(b2[0])) != (l1, b1))
        n_cases += 1
    r = np.random.default_rng(1)
    LUT = {"ki": np.stack([r.permutation(DK)[:K_TOP] for _ in range(NCODE)]), "ks": r.choice([-1, 1], (NCODE, K_TOP)),
           "v": r.integers(-(2 << 16), 2 << 16, (NCODE, DK)), "di": r.integers(0, 17, NCODE), "bj": r.integers(0, 6, NCODE),
           "qi": np.stack([r.permutation(DK)[:K_TOP] for _ in range(NS)]), "qs": r.choice([-1, 1], (NS, K_TOP))}
    LUT["di"][:NB] = 16
    LUT["bj"][:NB] = 0
    LUT["v"][:NB] = 2 << 16  # no-decay full-strength writes of sensor 0 -> rescale path
    tick = np.concatenate([np.arange(10, 400), np.arange(400, 2400, 7), [12000, 12003], np.arange(300000, 300300, 3)])
    s = r.integers(0, NS, len(tick))
    s[:300] = 0
    qs = np.full(len(tick), -1)
    qn = np.zeros(len(tick), np.int64)
    gapn = np.append(np.diff(tick), 0)
    for p in range(len(tick) - 1):
        if gapn[p] >= 2:
            qs[p], qn[p] = r.integers(0, NS), r.integers(1, gapn[p])
    d = {"tick": tick, "s": s, "b": r.integers(0, NB, len(tick)), "qs": qs, "qn": qn}
    t_end = 300400
    reads, dig, end, st, qp = skip_on(d, LUT, t_end=t_end, want_digest=True)
    o = dense_tile_oracle(d, LUT, t_end, sorted(dig))
    mm = int((reads != o["y_q"]).any(1).sum())
    md = int(sum(dig[t] != o["dig"][t] for t in dig))
    return {"idle_closed_form_cases": n_cases, "idle_closed_form_mismatch": bad, "idle_deaths_in_ref": deaths,
            "synthetic_tile": {"label": "SYNTHETIC directed stream (not data)", "ticks": t_end, "reads": int(len(qp)), "read_mismatch": mm,
                               "digests": len(dig), "digest_mismatch": md, "end_mismatch": int(end != o["end"]), "stats": st},
            "pass": bad == 0 and mm == 0 and md == 0 and end == o["end"] and st["idle_deaths"] > 0 and st["rescales"] > 0 and deaths > 0}


def self_test():
    t, n = fifo_ticks(np.array([0, 0, 0, 5, 5, 9]))
    assert t.tolist() == [0, 1, 2, 5, 6, 9] and n == 3
    assert bucket(np.array([0, 1, 2, 3, 4, 1 << 30])).tolist() == [0, 1, 2, 2, 3, DTB - 1]
    sens = np.array([0, 1, 0, 2])
    y = labels_for(sens, np.array([3, 4, 5, 6]), np.array([-1, 0, -1, 1]))
    assert y.tolist() == [-1, 3, -1, 4]
    Q = qmod()
    for lam, Bh, n in ((int(Q.CANON), 100, 37), (1 << 20, 1 << 13, 1000), (-(1 << 20), 3, 70000)):
        l1, b1 = lam, Bh
        for _ in range(n):
            l1, b1, _ = idle_tick_ref(l1, b1)
        l2, b2, _ = idle_jump(np.zeros((1, 2, 2), np.int64), np.array([lam]), np.array([Bh]), np.array([n]))
        assert (int(l2[0]), int(b2[0])) == (l1, b1), (lam, Bh, n)
    print("SELF-TEST OK")
    return {"pass": True}


# ============================================================================ energy ledger
def fam_costs(fam, variant="base"):
    e_lut_dn = (K_TOP * 7 + K_TOP + DK * 16 + 5 + 3) * BIT_READ_J
    e_qlut_dn = (K_TOP * 7 + K_TOP) * BIT_READ_J
    e_lut_gdn = (DK * 16 * 2 + 32) * BIT_READ_J
    e_timer = TIMER_CELLS * CELL_CYC_J
    e_wake = WAKE_CELLS * CELL_CYC_J + E_ICG_CYC
    e_enc = ENC_CELLS * CELL_CYC_J
    d_state = DK if fam in ("DN4", "GDN") else int(fam.split("ED")[1])
    e_ro = ((d_state + EMB + GEMB) * 64 + 64 * NB) * (I8_MAC_J + 8 * BIT_READ_J)
    base = {"e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake, "e_enc": e_enc}
    if fam == "DN4":
        return base | {"e_event": DN_STEP_J + e_lut_dn, "e_tick_silent": DN_STEP_J, "e_read": DN_STEP_J + e_qlut_dn, "t_step": T_STEP,
                       "p_ret": P_RET, "p_on": DN_IDLE_ON_W}
    if fam == "GDN":
        return base | {"e_event": GDN40_STEP_J + e_lut_gdn, "e_tick_silent": GDN40_STEP_J, "e_read": GDN40_STEP_J + DK * 16 * BIT_READ_J,
                       "t_step": GDN40_STEP_CYC / F_HZ, "p_ret": SLICE_RET_W + GDN40_TILE_LEAK_W, "p_on": GDN_IDLE_ON_W}
    h = d_state
    din = 2 * EMB + GEMB
    macs = 3 * h * (h + din) + 6 * h
    e_step = macs * (I8_MAC_J + 8 * BIT_READ_J) + din * 8 * BIT_READ_J + 4 * h * CELL_CYC_J * 200
    lanes = 64
    p_ret = h * RET_W_PER_BYTE
    if variant == "leak16":
        p_ret += I8_LEAK16_W
        lanes = 16
    elif variant == "leak64_dyn2":
        p_ret += I8_LEAK64_W
        e_step *= 2
        e_ro *= 2
    return base | {"e_event": e_step, "e_tick_silent": e_step, "e_read": 0.0, "t_step": macs / lanes / F_HZ, "p_ret": p_ret, "p_on": None,
                   "e_ro": e_ro, "macs_per_step": macs, "lanes": lanes}


def stream_energy(c, mode, T, nev, nq, policy="CG_RET"):
    if mode == "always":
        dyn = nev * c["e_event"] + (T - nev) * c["e_tick_silent"]
        tw = 0.0
        busy = T * c["t_step"]
    else:
        dyn = nev * c["e_event"]
        tw = T * c["e_timer"] + (nev + nq) * c["e_wake"]
        busy = nev * c["t_step"]
    reads = nq * (c["e_read"] + c["e_ro"])
    busy += nq * (c["t_step"] if c["e_read"] else 0.0)
    enc = nev * c["e_enc"]
    idle_s = max(T * TICK_S - busy, 0.0)
    p_idle = c["p_ret"] if policy == "CG_RET" else c["p_on"] + SLICE_RET_W
    idle = idle_s * p_idle
    return {"J": dyn + reads + tw + enc + idle, "dyn": dyn, "reads": reads, "timer_wake": tw, "encoder": enc, "idle_retention": idle}


def day_stats(te):
    """Per test day: ticks owned (tick range up to the next day's first packet), packets, queries."""
    days = np.unique(te["day"])
    first = np.array([np.flatnonzero(te["day"] == dd)[0] for dd in days])
    bounds = np.append(te["tick"][first], te["tick"][-1] + 1)
    bounds[0] = 0
    qd = te["day"][te["qs"] >= 0]
    return {str(dd): {"T": int(bounds[i + 1] - bounds[i]), "nev": int((te["day"] == dd).sum()), "nq": int((qd == dd).sum())}
            for i, dd in enumerate(days)}


def ledger():
    te = load_split("test")
    DS = day_stats(te)
    days = sorted(DS)
    fams = [f for f in FAMILIES if all(os.path.exists(f"{OUT}/runs/eval_{f}_s{s}.json") for s in SEEDS)]
    E = {f: {s: jload(f"{OUT}/runs/eval_{f}_s{s}.json") for s in SEEDS} for f in fams}
    acc = {f: {"test_acc_by_seed": [E[f][s]["test_acc"] for s in SEEDS], "test_acc_mean": float(np.mean([E[f][s]["test_acc"] for s in SEEDS])),
               "within1_mean": float(np.mean([E[f][s]["test_within1_acc"] for s in SEEDS])),
               "float_twin_acc_mean": (float(np.mean([E[f][s]["float_twin_test_acc"] for s in SEEDS])) if "float_twin_test_acc" in E[f][0] else None)}
           for f in fams}
    corr_day = {f: np.array([np.mean([E[f][s]["per_day"].get(dd, [0, 0])[1] for s in SEEDS]) for dd in days]) for f in fams}
    rows = {"DN4_skip_on": ("DN4", "event", "base"), "DN4_skip_off": ("DN4", "always", "base"),
            "GDN40_event": ("GDN", "event", "base"), "GDN40_always": ("GDN", "always", "base")}
    for f in fams:
        if f.startswith("GRU"):
            for v in ("base", "leak16", "leak64_dyn2"):
                rows[f"{f}_int8_event_{v}"] = (f, "event", v)
    ER = {}
    for nm, (f, mode, var) in rows.items():
        if f not in fams:
            continue
        for pol in (("CG_RET", "ALWAYS_ON") if f in ("DN4", "GDN") else ("CG_RET",)):
            c = fam_costs(f, var)
            per = [stream_energy(c, mode, DS[dd]["T"], DS[dd]["nev"], DS[dd]["nq"], pol) for dd in days]
            J = np.array([p["J"] for p in per])
            cr = corr_day[f]
            ER[f"{nm}|{pol}"] = {"family": f, "mode": mode, "variant": var, "policy": pol, "J_total": float(J.sum()),
                                 "hours": sum(DS[dd]["T"] for dd in days) * TICK_S / 3600, "correct_mean_over_seeds": float(cr.sum()),
                                 "J_per_correct": float(J.sum() / cr.sum()), "avg_power_uW": float(J.sum() / (sum(DS[dd]["T"] for dd in days) * TICK_S) * 1e6),
                                 "terms_J": {k: float(sum(p[k] for p in per)) for k in ("dyn", "reads", "timer_wake", "encoder", "idle_retention")},
                                 "per_day_J": J.tolist(), "per_day_correct": cr.tolist()}
            ER[f"{nm}|{pol}"]["retention_share"] = ER[f"{nm}|{pol}"]["terms_J"]["idle_retention"] / ER[f"{nm}|{pol}"]["J_total"]

    # non-learned engineering baseline: explicit last-reading table, one byte per live sensor (exact = per-sensor memory oracle)
    nb_tab = int(len(np.unique(te["s"])))
    per = []
    for dd in days:
        T, nev, nq = DS[dd]["T"], DS[dd]["nev"], DS[dd]["nq"]
        dyn = (nev + nq) * 8 * BIT_READ_J
        tw = T * TIMER_CELLS * CELL_CYC_J + (nev + nq) * (WAKE_CELLS * CELL_CYC_J + E_ICG_CYC)
        idle = T * TICK_S * nb_tab * RET_W_PER_BYTE
        per.append({"J": dyn + tw + nev * ENC_CELLS * CELL_CYC_J + idle, "idle": idle})
    J = np.array([p["J"] for p in per])
    cr = np.array([DS[dd]["nq"] for dd in days], dtype=float)  # exact by construction
    ER["EXPLICIT_TABLE|CG_RET"] = {"family": "EXPLICIT_TABLE", "mode": "event", "variant": f"{nb_tab} B register file, 8-bit write/read per packet/query",
                                   "policy": "CG_RET", "J_total": float(J.sum()), "hours": sum(DS[dd]["T"] for dd in days) * TICK_S / 3600,
                                   "correct_mean_over_seeds": float(cr.sum()), "J_per_correct": float(J.sum() / cr.sum()),
                                   "avg_power_uW": float(J.sum() / (sum(DS[dd]["T"] for dd in days) * TICK_S) * 1e6),
                                   "retention_share": float(sum(p["idle"] for p in per) / J.sum()), "per_day_J": J.tolist(), "per_day_correct": cr.tolist(),
                                   "note": "modeled with the same per-byte retention, bit-read, timer and wake constants; accuracy 100% by construction"}

    def ratio(a, b):
        A, B = ER[a], ER[b]
        x = B["J_per_correct"] / A["J_per_correct"]
        ix = np.random.default_rng(1).integers(0, len(days), (10000, len(days)))
        bj = np.array(B["per_day_J"])[ix].sum(1) / np.array(B["per_day_correct"])[ix].sum(1)
        aj = np.array(A["per_day_J"])[ix].sum(1) / np.array(A["per_day_correct"])[ix].sum(1)
        return {"J_per_correct_x": float(x), "day_block_95ci": [float(np.percentile(bj / aj, 2.5)), float(np.percentile(bj / aj, 97.5))]}

    on = "DN4_skip_on|CG_RET"
    R = {}
    dn_acc = acc["DN4"]["test_acc_mean"] if "DN4" in acc else None
    grus = [f for f in fams if f.startswith("GRU")]
    qual = [f for f in grus if acc[f]["test_acc_mean"] >= dn_acc - 0.02] if dn_acc is not None else []
    if on in ER:
        R["skip_on_vs_skip_off"] = ratio(on, "DN4_skip_off|CG_RET")
        R["vs_EXPLICIT_TABLE"] = ratio(on, "EXPLICIT_TABLE|CG_RET")
        if "GDN40_event|CG_RET" in ER:
            R["vs_GDN40_event"] = ratio(on, "GDN40_event|CG_RET") | {"target_x": 2.0}
            R["vs_GDN40_always"] = ratio(on, "GDN40_always|CG_RET")
        R["vs_each_gru"] = {f"{f}|{v}": ratio(on, f"{f}_int8_event_{v}|CG_RET") | {"acc_mean": acc[f]["test_acc_mean"], "quality_qualified": f in qual}
                            for f in grus for v in ("base", "leak16", "leak64_dyn2")}
        if qual:
            pick = min(qual, key=lambda f: ER[f"{f}_int8_event_base|CG_RET"]["J_per_correct"])
        else:
            pick = max(grus, key=lambda f: acc[f]["test_acc_mean"]) if grus else None
        if pick:
            R["vs_competitive_gru"] = {"competitor": pick, "quality_qualified": pick in qual,
                                       "qualification": "GRU test acc (seed mean) >= DN4 - 2.0 pp; lowest base J/correct among qualified; "
                                                        "if none qualified: most accurate GRU",
                                       **{v: ratio(on, f"{pick}_int8_event_{v}|CG_RET") | {"target_x": 2.0} for v in ("base", "leak16", "leak64_dyn2")}}
        R["ALWAYS_ON_rows"] = {k: {"avg_power_uW": v["avg_power_uW"], "J_per_correct": v["J_per_correct"]} for k, v in ER.items() if k.endswith("ALWAYS_ON")}
        # query-rate sensitivity (energy and correct both scale with queries; fixed terms do not)
        sens = {}
        for mult in (0.1, 1.0, 10.0):
            row = {}
            for k in [on, "GDN40_event|CG_RET"] + ([f"{pick}_int8_event_{v}|CG_RET" for v in ("base", "leak16", "leak64_dyn2")] if pick else []):
                if k not in ER:
                    continue
                c = fam_costs(ER[k]["family"], ER[k]["variant"])
                nq = sum(DS[dd]["nq"] for dd in days)
                per_q = c["e_read"] + c["e_ro"] + c["e_wake"] * (ER[k]["mode"] == "event")
                Jm = ER[k]["J_total"] + (mult - 1) * nq * per_q
                row[k] = Jm / (ER[k]["correct_mean_over_seeds"] * mult)
            sens[f"x{mult:g}"] = {k: v / row[on] for k, v in row.items() if k != on}
        R["query_rate_sensitivity_J_per_correct_x_vs_DN4"] = sens
    # deadline (worst-case: back-to-back packets every tick; GRU step must fit in one 100 ms tick)
    dl = {}
    for f in fams:
        for v in (("base", "leak16") if f.startswith("GRU") else ("base",)):
            c = fam_costs(f, v)
            dl[f"{f}|{v}"] = {"step_ms": c["t_step"] * 1e3, "fits_100ms_tick": bool(c["t_step"] <= TICK_S)}
    out = {"accuracy": acc, "quality_qualified_grus": qual, "energy_rows": ER, "ratios": R, "deadline": dl,
           "per_op_costs": {f"{f}|{v}": fam_costs(f, v) for f in fams for v in (("base", "leak16", "leak64_dyn2") if f.startswith("GRU") else ("base",))},
           "test_days": DS,
           "pricing": {"dn_step": "extracted+characterized (v2 P64 head-step 1,188.1 nJ)", "gdn40_step": "extracted+characterized (v2 P64, 28,029.9 nJ)",
                       "retention": "characterized slices + extracted tile leakage 5.465 uW, CG_RET, charged over ALL test wall time incl. outages",
                       "always_on_idle": "extracted *_idle.rpt", "int8_mac": "30.68 pJ M5A placed VCD (transferred, modeled)",
                       "bit_read": "0.360 pJ/bit (MODELED row in v2 ledger)", "gru_leakage_aware": "+1.294 uW (16-lane, 16-lane step time) / "
                       "+5.176 uW (64-lane) with 2x dynamic", "timer/wake/encoder": "modeled cell counts 100/400/400 x routed per-cell-cycle energy",
                       "queries": "DN4/GDN query read priced as one full head step (conservative) + query-key LUT bits; GRU query = readout only"}}
    jdump(out, f"{OUT}/energy_ledger.json")
    print(json.dumps({"acc": {f: acc[f]["test_acc_mean"] for f in fams}, "qual": qual,
                      "ratios": {k: v for k, v in R.items() if k not in ("vs_each_gru", "ALWAYS_ON_rows")}}, indent=1, default=str))
    return out


# ============================================================================ pilot aggregation + summary
def pilot_results():
    st0 = jload(f"{OUT}/stage0_pregate.json")
    fams = [f for f in FAMILIES if all(os.path.exists(f"{OUT}/runs/eval_{f}_s{s}.json") for s in SEEDS)]
    P = {}
    for f in fams:
        tr = [jload(f"{OUT}/runs/train_{f}_s{s}.json") for s in SEEDS]
        ev = [jload(f"{OUT}/runs/eval_{f}_s{s}.json") for s in SEEDS]
        P[f] = {"params": tr[0]["params"], "best_val_acc": [t["best_val_acc"] for t in tr], "best_step": [t["best_step"] for t in tr],
                "train_s": [t["train_s"] for t in tr], "eval_s": [e["eval_s"] for e in ev],
                "test_acc": [e["test_acc"] for e in ev], "test_acc_mean": float(np.mean([e["test_acc"] for e in ev])),
                "test_within1_mean": float(np.mean([e["test_within1_acc"] for e in ev])),
                "acc_by_lag_bin_mean": {k: float(np.mean([e["acc_by_lag_bin"][k] for e in ev])) for k in ev[0]["acc_by_lag_bin"]}}
        if "float_twin_test_acc" in ev[0]:
            P[f]["float_twin_test_acc"] = [e["float_twin_test_acc"] for e in ev]
            P[f]["float_vs_deployed_pred_agreement"] = [e["float_vs_deployed_pred_agreement"] for e in ev]
    days = sorted(set.intersection(*[set(jload(f"{OUT}/runs/eval_{f}_s0.json")["per_day"]) for f in fams])) if fams else []

    def dayarr(f):
        e = [jload(f"{OUT}/runs/eval_{f}_s{s}.json")["per_day"] for s in SEEDS]
        return np.array([[np.mean([x[d][0] for x in e]), np.mean([x[d][1] for x in e])] for d in days])
    gap = {}
    if "DN4" in P:
        A = dayarr("DN4")
        ix = np.random.default_rng(0).integers(0, len(days), (10000, len(days)))
        for f in fams:
            if f == "DN4":
                continue
            Bv = dayarr(f)
            bd = A[ix, 1].sum(1) / A[ix, 0].sum(1) - Bv[ix, 1].sum(1) / Bv[ix, 0].sum(1)
            gap[f] = {"dn4_minus_pp": 100 * (P["DN4"]["test_acc_mean"] - P[f]["test_acc_mean"]),
                      "day_block_95ci_pp": [100 * float(np.percentile(bd, 2.5)), 100 * float(np.percentile(bd, 97.5))]}
    out = {"families": P, "dn4_gap": gap, "test_baselines": st0["splits"]["test"]["baselines"],
           "protocol": {"steps": STEPS, "chunk": CH, "streams": B_TR, "lr": LR, "seeds": SEEDS, "val_every": VAL_EVERY,
                        "val": f"{VAL_STREAMS} x {VAL_LEN}-packet contiguous val windows, float path, best step kept",
                        "test": "full test split as ONE continuous gateway stream, deployed (integer/W8A8 + INT8 readout) path"}}
    jdump(out, f"{OUT}/pilot_results.json")
    return out


def summary():
    st0 = jload(f"{OUT}/stage0_pregate.json")
    P = pilot_results()
    L = jload(f"{OUT}/energy_ledger.json")
    orc = {s: jload(f"{OUT}/oracle_check_s{s}.json") for s in SEEDS if os.path.exists(f"{OUT}/oracle_check_s{s}.json")}
    od = jload(f"{OUT}/oracle_directed.json") if os.path.exists(f"{OUT}/oracle_directed.json") else None
    oracle_pass = len(orc) == len(SEEDS) and all(o["pass"] for o in orc.values()) and bool(od and od["pass"])
    fam = P["families"]
    g1 = st0["gate"]["verdict"] == "PASS"
    g2 = all(P["dn4_gap"].get(f, {}).get("dn4_minus_pp", -1e9) >= 10.0 for f in ("GRU_ED32", "GRU_ED64"))
    R = L["ratios"]
    cg = R.get("vs_competitive_gru", {})
    no_qual = not L["quality_qualified_grus"]
    # pre-registered: competitor = smallest quality-qualified GRU (within 2 pp of DN4); "note if even GRU-ED256/512 fails".
    # With no qualified GRU the 3a energy test has no admissible competitor: recorded as VACUOUS-PASS and flagged.
    g3_gru = True if no_qual else (bool(cg) and all(cg[v]["J_per_correct_x"] >= 2.0 for v in ("base", "leak16", "leak64_dyn2")))
    g3_gdn = R.get("vs_GDN40_event", {}).get("J_per_correct_x", 0) >= 2.0
    small_match = any(P["dn4_gap"].get(f, {}).get("dn4_minus_pp", 1e9) <= 2.0 for f in ("GRU_ED32", "GRU_ED64"))
    loses = any(v["J_per_correct_x"] < 1.0 for k, v in R.get("vs_each_gru", {}).items() if v["quality_qualified"] and k.endswith("|base"))
    if g1 and g2 and g3_gru and g3_gdn and oracle_pass:
        verdict = "STRONG PASS"
    elif small_match or loses or not g1:
        verdict = "CLEAN KILL"
    else:
        verdict = "NOT PROMOTED (no pre-registered kill trigger, but STRONG PASS criteria unmet)"
    dn = L["energy_rows"].get("DN4_skip_on|CG_RET", {})
    sens = jload(f"{OUT}/sensitivity.json") if os.path.exists(f"{OUT}/sensitivity.json") else None
    sens_qual = [f for f, v in (sens or {}).get("long_budget", {}).items()
                 if max(v["w8a8_test_acc"], v["float_test_acc"]) >= fam["DN4"]["test_acc_mean"] - 0.02]
    # post-hoc energy of the long-budget GRUs: J depends only on the stream (same rows as the ledger), correct = acc x queries
    nq = st0["splits"]["test"]["queries"]
    ph = {f: {v: (L["energy_rows"][f"{f}_int8_event_{v}|CG_RET"]["J_total"] / (s_["w8a8_test_acc"] * nq)) / dn["J_per_correct"]
              for v in ("base", "leak16", "leak64_dyn2")} | {"w8a8_test_acc": s_["w8a8_test_acc"]}
          for f, s_ in (sens or {}).get("long_budget", {}).items() if dn}
    if any(ph[f]["base"] < 1.0 for f in sens_qual):
        verdict_ph = "CLEAN KILL (post-hoc: a longer-trained qualified GRU beats DN4 on J/correct)"
    elif sens_qual and any(min(ph[f][v] for v in ("base", "leak16", "leak64_dyn2")) < 2.0 for f in sens_qual):
        verdict_ph = "NOT PROMOTED (post-hoc: a longer-trained GRU qualifies and DN4's energy margin is < 2x)"
    else:
        verdict_ph = verdict
    out = {"verdict": verdict, "verdict_after_post_hoc_sensitivity": verdict_ph,
           "post_hoc_long_budget_J_per_correct_x_vs_DN4": ph,
           "verdict_caveats": {"criterion_3a_vacuous_no_qualified_gru": no_qual,
                               "post_hoc_long_budget_grus_reaching_dn4_minus_2pp": sens_qual,
                               "explicit_lookup_table_J_per_correct_x_vs_DN4": R.get("vs_EXPLICIT_TABLE", {}).get("J_per_correct_x"),
                               "gru_wall_is_trainability_under_matched_budget_not_proven_capacity":
                                   bool(no_qual and "GRU_ED256" in fam and fam["GRU_ED256"]["test_acc_mean"] < fam["DN4"]["test_acc_mean"] - 0.10)},
           "sensitivity": sens and {k: v for k, v in sens.items() if k != "label"},
           "criteria": {"1_dataset_real_ge30_chrono": g1, "2_capacity_wall_ED32_ED64_trail_ge_10pp": g2,
                        "3a_energy_vs_competitive_gru_ge_2x_all_pricings": g3_gru, "3b_energy_vs_GDN40_ge_2x": g3_gdn, "4_oracle_zero_mismatch": oracle_pass,
                        "kill_small_gru_matches_dn4_within_2pp": small_match, "kill_dn4_loses_J_per_correct_to_qualified_gru": loses},
           "test_acc_mean": {f: fam[f]["test_acc_mean"] for f in fam}, "dn4_gap_pp": P["dn4_gap"],
           "best_non_associative_test_baseline": P["test_baselines"]["best_non_associative"],
           "best_non_associative_name": P["test_baselines"]["best_non_associative_name"],
           "quality_qualified_grus": L["quality_qualified_grus"], "competitive_gru": cg,
           "vs_GDN40_event": R.get("vs_GDN40_event"), "skip_on_vs_skip_off": R.get("skip_on_vs_skip_off"),
           "dn4_skip_on_avg_power_uW": dn.get("avg_power_uW"), "dn4_retention_share": dn.get("retention_share"),
           "oracle": {"per_seed": {s: {k: o[k] for k in ("ticks", "reads_compared", "read_mismatch", "digests_compared", "digest_mismatch", "end_mismatch", "pass")}
                                   for s, o in orc.items()}, "directed_pass": bool(od and od["pass"])},
           "stage0": {"chosen_channel": st0["channel_selection"]["chosen"], "val_headroom_pp": st0["gate"]["val_headroom_pp_over_best_non_associative"],
                      "test_silent_frac": st0["splits"]["test"]["silent_tick_frac_with_queries"],
                      "test_skip_ceiling_x": st0["splits"]["test"]["skip_ceiling_retention_adjusted_x"]}}
    jdump(out, f"{OUT}/summary.json")
    jdump({"seeds": {str(s): o for s, o in orc.items()}, "directed": od, "pass": oracle_pass}, f"{OUT}/oracle_check.json")
    print(json.dumps(out, indent=1, default=str))
    return out


def pipeline():
    log = []
    for f in FAMILIES:
        for s in SEEDS:
            if not os.path.exists(f"{OUT}/runs/train_{f}_s{s}.json"):
                t0 = time.time()
                train(f, s)
                log.append((f"train {f} s{s}", round(time.time() - t0, 1)))
            if not os.path.exists(f"{OUT}/runs/eval_{f}_s{s}.json"):
                t0 = time.time()
                evaluate(f, s)
                log.append((f"eval {f} s{s}", round(time.time() - t0, 1)))
            print(log[-1:] if log else "cached", flush=True)
    for s in SEEDS:
        if not os.path.exists(f"{OUT}/oracle_check_s{s}.json"):
            t0 = time.time()
            jdump(oracle_check(s), f"{OUT}/oracle_check_s{s}.json")
            log.append((f"oracle s{s}", round(time.time() - t0, 1)))
    if not os.path.exists(f"{OUT}/oracle_directed.json"):
        t0 = time.time()
        jdump(oracle_directed(), f"{OUT}/oracle_directed.json")
        log.append(("oracle directed", round(time.time() - t0, 1)))
    print(log)


# ============================================================================ manifest
LEAK = re.compile(r"/(Users|home|root|content)/")
REQUIRED = ("stage0_pregate.json", "pilot_results.json", "oracle_check.json", "energy_ledger.json", "summary.json")


def _forbidden(p):
    bn = os.path.basename(p)
    return bn.startswith("._") or bn == ".DS_Store" or p.endswith((".pt", ".npz", ".npy", ".pkl", ".zip", ".dat", ".gz"))


def _files():
    top = os.path.normpath(os.path.join(OUT, "manifest.json"))
    return sorted(os.path.normpath(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs if os.path.normpath(os.path.join(r, f)) != top)


def manifest():
    import shutil
    os.makedirs(f"{OUT}/provenance", exist_ok=True)
    shutil.copyfile(TOOL, f"{OUT}/provenance/{os.path.basename(TOOL)}")
    sh = tool_sha()
    shutil.copyfile(TOOL, f"{OUT}/provenance/bench_t1a2_iot.{sh[:12]}.py")
    man = {"tool": {"path": TOOL, "sha256": sh}, "files": {p: {"sha256": sha256_file(p), "bytes": os.path.getsize(p)} for p in _files()},
           "checkpoint_bytes_committed": False, "raw_data_committed": False}
    jdump(man, f"{OUT}/manifest.json")
    print(f"MANIFEST WRITTEN: {len(man['files'])} files")


def verify_manifest():
    mp = f"{OUT}/manifest.json"
    man = jload(mp)
    bad = []
    if tool_sha() != man["tool"]["sha256"]:
        bad.append("TOOL MISMATCH")
    if sha256_file(f"{OUT}/provenance/{os.path.basename(TOOL)}") != man["tool"]["sha256"]:
        bad.append("PROVENANCE COPY MISMATCH")
    for r in REQUIRED:
        if not os.path.exists(f"{OUT}/{r}"):
            bad.append(f"missing {r}")
    if LEAK.search(open(mp, errors="ignore").read()):
        bad.append("home-path leak in manifest")
    disk = _files()
    if disk != sorted(man["files"]):
        bad.append(f"FILE SET MISMATCH extra={set(disk) - set(man['files'])} missing={set(man['files']) - set(disk)}")
    total = 0
    for p, m in man["files"].items():
        if not os.path.exists(p) or os.path.getsize(p) != m["bytes"] or sha256_file(p) != m["sha256"]:
            bad.append(f"HASH/SIZE MISMATCH {p}")
        total += m["bytes"]
    if total > 15 * 1024 * 1024:
        bad.append(f"results exceed 15 MB ({total} bytes)")
    for p in disk:
        if _forbidden(p):
            bad.append(f"forbidden artifact {p}")
        if p.endswith((".json", ".md", ".txt", ".log", ".py")) and LEAK.search(open(p, errors="ignore").read()):
            bad.append(f"home-path leak {p}")
        if p.endswith(".json") and "/provenance/" not in p:
            j = jload(p)
            sh = j.get("tool_sha256") if isinstance(j, dict) else None
            prov = f"{OUT}/provenance/bench_t1a2_iot.{sh[:12]}.py" if sh else ""
            if not sh:
                bad.append(f"no tool_sha256 stamp {p}")
            elif not os.path.exists(prov) or sha256_file(prov) != sh:
                bad.append(f"provenance mismatch {sh[:12]} in {p}")
    if bad:
        print("FAIL:", bad)
        raise SystemExit(1)
    print(f"MANIFEST VERIFIED OK: tool + {len(man['files'])} files ({total} bytes) match SHA-256 & size; provenance verified; "
          "0 forbidden; 0 home-path leaks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("stage0", "self-test", "train", "eval", "oracle", "oracle-directed", "ledger", "report", "pipeline", "sensitivity", "manifest",
              "verify-manifest"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.self_test:
        jdump(self_test() | {"ts": time.strftime("%Y-%m-%d")}, f"{OUT}/selftest.json")
    if a.stage0:
        stage0()
    if a.train or a.eval or a.oracle or a.pipeline:
        if jload(f"{OUT}/stage0_pregate.json")["gate"]["verdict"] != "PASS":
            print("REFUSED: Stage-0 verdict is not PASS")
            raise SystemExit(3)
    if a.pipeline:
        pipeline()
    if a.train:
        train(a.family, a.seed)
    if a.eval:
        evaluate(a.family, a.seed)
    if a.oracle:
        jdump(oracle_check(a.seed), f"{OUT}/oracle_check_s{a.seed}.json")
    if a.sensitivity:
        sensitivity()
    if a.oracle_directed:
        r = oracle_directed()
        jdump(r, f"{OUT}/oracle_directed.json")
        print(json.dumps(r, indent=1, default=str))
    if a.ledger:
        ledger()
    if a.report:
        summary()
    if a.manifest:
        manifest()
    if a.verify_manifest:
        verify_manifest()


if __name__ == "__main__":
    sys.exit(main())
