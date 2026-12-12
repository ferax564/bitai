#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track 1 T1-A: continuous-stream exact n*dlambda idle skipping -- dual Stage-0 gate first (no training).

Candidate A  MIT-BIH Arrhythmia (PhysioNet mitdb 1.0.0, 48 x 30 min, 360 Hz, lead MLII).
  AAMI inter-patient, de Chazal DS1 (train) / DS2 (test), paced 102/104/107/217 excluded.
  Encoder (frozen before data): integer shift-only high-pass  B += ((x<<8) - B) >> 7 ; y = x - (B >> 8)
  then causal send-on-delta: event at tick n iff |y[n] - ref| >= delta, then ref = y[n] (compare/subtract only).
  delta chosen on DS1 ONLY: DS1 fit = DS1 minus DS1-val, DS1-val = DS1[1::4] (106,114,119,203,209,230).
  Proxy = class-balanced one-vs-rest ridge (N/S/V/F) on the held reconstruction, window [R-180, R+90) in 6-sample
  means (45 features, waveform only, no annotation-derived RR); metric = VEB (V) F1 on DS1-val.
  delta* = largest delta whose DS1-val proxy VEB F1 >= raw (no encoder) - 1.0 pp.
  Decision tick = R + 90 samples (250 ms); a silent decision tick costs one extra read step in skip-on.
  PASS iff median per-record DS2 silent-tick fraction (at delta*) >= 65% AND retention-adjusted ceiling >= 2.5x.

Candidate B  WSU CASAS Aruba (+ Milan replication), Zenodo 10.5281/zenodo.17180309 new_labeled_data.zip (MD5 pinned).
  100 ms ticks (tick = floor(t_us / 1e5) on the naive local timestamps), every message counted (M/D/T, repeats).
  Chronological day split 60/20/20. Continuity: clock jumps (non-monotonic timestamps) and every gap > 3600 s with no
  message of any kind (unverified outage) are excluded from numerator and denominator.
  PASS iff integrity + continuity checks succeed, median eligible raw silence over training days >= 85%, 10th
  percentile day >= 70%, and optimistic skip ceiling at the actual 100 ms retention charge >= 1.5x.

Energy anchor (M10b-route-v2, Sky130HD TT 1.8 V/25 C/25 MHz, results/m10b_route_v2/report_tables.md, P64):
  DN head-step 1188.138 nJ over 620.8 cycles (tile extracted + latch R/W characterized + leak + upstream ICG);
  resident 32 KiB head retention = 0.12536 nJ / 620.8 cycles = 5.049 uW (characterized slices) + DN tile gated
  leakage 0.4166 uW (dn_idle.rpt, extracted) = 5.465 uW.
  E_off = N_ticks * E_step + N_ticks * (t_tick - t_step) * P_ret
  E_on  = N_act * E_step + (N_ticks * t_tick - N_act * t_step) * P_ret,  N_act = event ticks (+ silent decision ticks)

  --stage0 {ecg,casas,all}   stage0_pregate.json (merges)      --self-test   helper unit checks
  --report / --self-test-report / --manifest / --verify-manifest
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

OUT = os.environ.get("T1A_OUT", "results/t1a_continuous_idle_skip")  # override only for smoke tests
DATA = os.path.expanduser("~/t1a_data")
DATA_LABEL = "~/t1a_data"
TOOL = "tools/bench_t1a_continuous_idle_skip.py"

# ---------------------------------------------------------------- energy anchors (M10b-route-v2, P64 row)
F_HZ = 25e6
DN_STEP_J = 1188.138e-9
DN_STEP_CYC = 620.8
T_STEP = DN_STEP_CYC / F_HZ
SLICE_RET_W = 0.12536e-9 / T_STEP        # 32 KiB resident head, characterized latch slices
DN_TILE_LEAK_W = 4.166431324e-07         # dn_idle.rpt leakage (extracted)
P_RET = SLICE_RET_W + DN_TILE_LEAK_W
GDN40_STEP_J = 28029.891e-9
GDN40_STEP_CYC = 6259.0
GDN40_TILE_LEAK_W = 8.081480587e-07      # gdn40_idle.rpt leakage
E_ICG_CYC = 5.279060954199999e-14        # v2 upstream_slice_icg.E_icg_per_cycle_J

# ---------------------------------------------------------------- MIT-BIH protocol (frozen)
FS = 360
HP_K, HP_FRAC = 7, 8
DELTAS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64)
DS1 = (101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230)
DS2 = (100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234)
PACED = (102, 104, 107, 217)
DS1_VAL = DS1[1::4]
DS1_FIT = tuple(r for r in DS1 if r not in DS1_VAL)
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJS"}, **{s: 2 for s in "VE"}, "F": 3, **{s: 4 for s in "/fQ"}}
CLS = ("N", "S", "V", "F", "Q")
W_PRE, W_POST, W_POOL = 180, 90, 6
DEC_LAT = 90
LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0)
TOL_PP = 1.0
ECG_SILENT_MIN, ECG_CEIL_MIN = 0.65, 2.5

# ---------------------------------------------------------------- CASAS protocol (frozen)
CASAS_MD5 = "86954063e1d2099d288f59227b19a749"
CASAS_URL = "https://zenodo.org/records/17180309/files/new_labeled_data.zip?download=1"
TICK_US = 100_000
DEC_US = 1_000_000
OUTAGE_S = 3600
DAY_H = (7, 22)
CASAS_MED_MIN, CASAS_P10_MIN, CASAS_CEIL_MIN = 0.85, 0.70, 1.5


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
        prov = f"{OUT}/provenance/bench_t1a_continuous_idle_skip.{sh[:12]}.py"
        if not os.path.exists(prov):
            import shutil
            os.makedirs(os.path.dirname(prov), exist_ok=True)
            shutil.copyfile(TOOL, prov)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def jload(p):
    with open(p) as f:
        return json.load(f)


# ============================================================================ pure helpers (self-tested)
def hp_filter(x):
    """Integer shift-only high-pass: B += ((x<<8) - B) >> 7 (arithmetic floor shift); y = x - (B >> 8)."""
    x = np.asarray(x, dtype=np.int64)
    y = np.empty_like(x)
    B = int(x[0]) << HP_FRAC
    xs = x.tolist()
    out = [0] * len(xs)
    for i, v in enumerate(xs):
        B += ((v << HP_FRAC) - B) >> HP_K
        out[i] = v - (B >> HP_FRAC)
    y[:] = out
    return y


def send_on_delta(y, delta):
    """Causal send-on-delta. Returns (event bool[T], held reconstruction int[T]). ref starts at 0."""
    ys = np.asarray(y, dtype=np.int64).tolist()
    ev = np.zeros(len(ys), dtype=bool)
    rec = np.empty(len(ys), dtype=np.int64)
    ref = 0
    for i, v in enumerate(ys):
        if v - ref >= delta or ref - v >= delta:
            ev[i] = True
            ref = v
        rec[i] = ref
    return ev, rec


def runs(occ):
    """Lengths of maximal runs of False (silent) in a bool array."""
    s = np.concatenate(([0], (~np.asarray(occ, dtype=bool)).astype(np.int8), [0]))
    d = np.diff(s)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def energy(n_ticks, n_act, t_tick, e_step=DN_STEP_J, t_step=T_STEP, p_ret=P_RET):
    """(E_on, E_off) J. Retention is charged on every resident second not spent inside an active step."""
    e_on = n_act * e_step + (n_ticks * t_tick - n_act * t_step) * p_ret
    e_off = n_ticks * e_step + n_ticks * (t_tick - t_step) * p_ret
    return e_on, e_off


def run_hist(rl):
    edges = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025, 4097, 1 << 62]
    return {f"{a}-{b - 1}" if b < 1 << 61 else f">={a}": int(((rl >= a) & (rl < b)).sum()) for a, b in zip(edges, edges[1:])}


# ============================================================================ Stage 0 -- MIT-BIH
def ecg_load(rec):
    import wfdb
    p = os.path.join(DATA, "mitdb", str(rec))
    r = wfdb.rdrecord(p, physical=False)
    ch = r.sig_name.index("MLII")
    a = wfdb.rdann(p, "atr")
    x = r.d_signal[:, ch].astype(np.int64)
    keep = np.array([s in AAMI for s in a.symbol])
    return x, np.asarray(a.sample)[keep], np.array([AAMI[s] for s in np.asarray(a.symbol)[keep]], dtype=np.int64), \
        {"fs": r.fs, "n": int(r.sig_len), "adc_gain": float(r.adc_gain[ch]), "ch": ch}


def ecg_feats(sig, R):
    ok = (R - W_PRE >= 0) & (R + W_POST <= len(sig))
    idx = R[ok][:, None] + np.arange(-W_PRE, W_POST)[None]
    w = sig[idx].astype(np.float64).reshape(len(idx), -1, W_POOL).mean(2)
    return w, ok


def ecg_record(rec):
    x, R, y, meta = ecg_load(rec)
    hp = hp_filter(x)
    res = {"rec": rec, "meta": meta, "n_beats": int(len(R)), "class_counts": np.bincount(y, minlength=5).tolist(),
           "var": {}, "feat": {}}
    f, ok = ecg_feats(hp, R)
    res["feat"]["raw"] = f
    res["y"] = y[ok]
    dec = R + DEC_LAT
    dec = dec[dec < len(x)]
    for d in DELTAS:
        ev, recon = send_on_delta(hp, d)
        rl = runs(ev)
        occ_dec = ev[dec]
        cnt1s = np.add.reduceat(ev.astype(np.int64), np.arange(0, len(ev), FS))
        res["var"][str(d)] = {"events": int(ev.sum()), "silent_frac": float(1 - ev.mean()),
                              "silent_dec_ticks": int((~occ_dec).sum()), "n_dec": int(len(dec)),
                              "max_events_per_s": int(cnt1s.max()), "p99_events_per_s": float(np.percentile(cnt1s, 99)),
                              "runs_hist": run_hist(rl), "max_run": int(rl.max()) if len(rl) else 0,
                              "mean_run": float(rl.mean()) if len(rl) else 0.0}
        res["feat"][str(d)] = ecg_feats(recon, R)[0]
    return res


def ridge_ovr(X, y, lam, ncls=4):
    w = np.zeros(len(y))
    for c in range(ncls):
        m = y == c
        if m.any():
            w[m] = 1.0 / m.sum()
    w *= len(y) / w.sum()
    Xb = np.hstack([X, np.ones((len(X), 1))])
    Y = np.eye(ncls)[y] * 2 - 1
    A = (Xb * w[:, None]).T @ Xb + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(A, (Xb * w[:, None]).T @ Y)


def f1_of(pred, y, c):
    tp = int(((pred == c) & (y == c)).sum())
    fp = int(((pred == c) & (y != c)).sum())
    fn = int(((pred != c) & (y == c)).sum())
    se = tp / max(tp + fn, 1)
    ppv = tp / max(tp + fp, 1)
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "se": se, "ppv": ppv, "tp": tp, "fp": fp, "fn": fn}


def ecg_proxy(RS):
    fit = [r for r in RS if r["rec"] in DS1_FIT]
    val = [r for r in RS if r["rec"] in DS1_VAL]

    def xy(rs, key):
        X = np.vstack([r["feat"][key] for r in rs])
        y = np.concatenate([r["y"] for r in rs])
        m = y < 4
        return X[m], y[m]

    def run(key, lam):
        Xf, yf = xy(fit, key)
        Xv, yv = xy(val, key)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        W = ridge_ovr((Xf - mu) / sd, yf, lam)
        p = np.argmax(np.hstack([(Xv - mu) / sd, np.ones((len(Xv), 1))]) @ W, 1)
        return f1_of(p, yv, 2)

    lam_f1 = {lam: run("raw", lam)["f1"] for lam in LAMS}
    lam = max(LAMS, key=lambda l_: (lam_f1[l_], -l_))
    res = {k: run(k, lam) for k in ["raw"] + [str(d) for d in DELTAS]}
    base = res["raw"]["f1"]
    ok = [d for d in DELTAS if res[str(d)]["f1"] >= base - TOL_PP / 100 - 1e-12]
    sel = max(ok) if ok else None
    return {"lambda_grid_raw_veb_f1": {str(k): v for k, v in lam_f1.items()}, "lambda": lam, "val_veb": res,
            "raw_veb_f1": base, "tol_pp": TOL_PP, "selected_delta": sel, "fit_records": DS1_FIT, "val_records": DS1_VAL}


def stage0_ecg():
    from multiprocessing import Pool
    recs = sorted(DS1 + DS2)
    files = {}
    for p in sorted(glob.glob(os.path.join(DATA, "mitdb", "*"))):
        if re.search(r"/\d{3}\.(dat|hea|atr)$", p):
            files[os.path.basename(p)] = sha256_file(p)
    assert all(f"{r}.{e}" in files for r in recs for e in ("dat", "hea", "atr")), "missing MIT-BIH files"
    with Pool(8) as pool:
        RS = pool.map(ecg_record, recs)
    px = ecg_proxy(RS)
    d = px["selected_delta"]
    for r in RS:
        del r["feat"], r["y"]
    per = {}
    for r in RS:
        tag = "DS1_val" if r["rec"] in DS1_VAL else "DS1_fit" if r["rec"] in DS1 else "DS2"
        per[str(r["rec"])] = {"split": tag, "n_ticks": r["meta"]["n"], "n_beats": r["n_beats"], "class_counts": r["class_counts"],
                              "adc_gain": r["meta"]["adc_gain"], "sweep_silent_frac": {k: v["silent_frac"] for k, v in r["var"].items()},
                              "at_selected": r["var"][str(d)] if d else None}
    ds2 = [r for r in RS if r["rec"] in DS2]

    def ceil_stats(key):
        out = {}
        for mode in ("with_decisions", "optimistic"):
            ee = []
            for r in ds2:
                v = r["var"][key]
                nact = v["events"] + (v["silent_dec_ticks"] if mode == "with_decisions" else 0)
                ee.append(energy(r["meta"]["n"], nact, 1.0 / FS))
            ee = np.array(ee)
            out[mode] = {"aggregate_x": float(ee[:, 1].sum() / ee[:, 0].sum()), "median_record_x": float(np.median(ee[:, 1] / ee[:, 0])),
                         "min_record_x": float((ee[:, 1] / ee[:, 0]).min()), "E_on_J_total": float(ee[:, 0].sum()), "E_off_J_total": float(ee[:, 1].sum())}
            out[mode]["gate_x"] = min(out[mode]["aggregate_x"], out[mode]["median_record_x"])
        return out

    sweep = {str(k): {"ds2_median_silent": float(np.median([r["var"][str(k)]["silent_frac"] for r in ds2])),
                      "ds1val_median_silent": float(np.median([r["var"][str(k)]["silent_frac"] for r in RS if r["rec"] in DS1_VAL])),
                      "ds1val_proxy_veb_f1": px["val_veb"][str(k)]["f1"],
                      "ds2_ceiling_with_decisions_x": ceil_stats(str(k))["with_decisions"]["gate_x"]} for k in DELTAS}
    reasons = []
    if d is None:
        reasons.append("no delta keeps the DS1-val proxy within 1 pp of raw")
        med, C = 0.0, None
    else:
        sf = np.array([r["var"][str(d)]["silent_frac"] for r in ds2])
        med = float(np.median(sf))
        C = ceil_stats(str(d))
        if med < ECG_SILENT_MIN:
            reasons.append(f"DS2 median silent-tick fraction {med:.4f} < {ECG_SILENT_MIN}")
        if C["with_decisions"]["gate_x"] < ECG_CEIL_MIN:
            reasons.append(f"retention-adjusted ceiling {C['with_decisions']['gate_x']:.3f}x < {ECG_CEIL_MIN}x")
    allrl = {}
    if d:
        peak = max(ds2, key=lambda r: r["var"][str(d)]["max_events_per_s"])
        allrl = {"peak_events_per_s_record": peak["rec"], "peak_events_per_s": peak["var"][str(d)]["max_events_per_s"],
                 "dn_step_us": T_STEP * 1e6, "tick_us": 1e6 / FS,
                 "worst_case_one_step_per_tick_fits": bool(T_STEP < 1.0 / FS)}
    G = {"verdict": "KILL" if reasons else "PASS", "reasons": reasons, "selected_delta_adu": d,
         "ds2_median_silent_frac": med, "ceiling": C,
         "rule": {"median_silent_min": ECG_SILENT_MIN, "ceiling_min_x": ECG_CEIL_MIN,
                  "ceiling_gate_definition": "min(aggregate, median-record) E_off/E_on, retention-adjusted, silent decision ticks charged one step"}}
    return {"meta": {"source": "https://physionet.org/files/mitdb/1.0.0/ (open, no login)", "data_root": DATA_LABEL,
                     "file_sha256": files, "records": recs, "paced_excluded": PACED, "DS1": DS1, "DS2": DS2,
                     "encoder": {"hp": f"B += ((x<<{HP_FRAC}) - B) >> {HP_K}; y = x - (B >> {HP_FRAC})", "sod": "event iff |y - ref| >= delta; ref = y",
                                 "delta_grid_adu": DELTAS, "tick": "1 sample (1/360 s)"},
                     "decision": f"R + {DEC_LAT} samples"},
            "proxy": px, "sweep": sweep, "per_record": per, "deadline": allrl, "gate": G}


# ============================================================================ Stage 0 -- CASAS
LINE = re.compile(r"^(\d{4}-\d{2}-\d{2})[ \t]+(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?[ \t]+(\S+)[ \t]+(\S+)(.*)$")


def casas_parse(path):
    """-> (t_us int64 naive-local microseconds since 1970, sensor array, n_bad_lines)."""
    T, S, bad = [], [], 0
    epoch = dt.date(1970, 1, 1)
    dcache = {}
    with open(path, errors="replace") as f:
        for ln in f:
            m = LINE.match(ln.rstrip("\n"))
            if not m:
                bad += 1 if ln.strip() else 0
                continue
            ds = m.group(1)
            if ds not in dcache:
                dcache[ds] = (dt.date.fromisoformat(ds) - epoch).days * 86400
            us = (m.group(5) or "0").ljust(6, "0")
            T.append((dcache[ds] + int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))) * 1_000_000 + int(us))
            S.append(m.group(6))
    return np.array(T, dtype=np.int64), np.array(S), bad


def casas_home(name):
    t, s, bad = casas_parse(os.path.join(DATA, "casas", f"{name}.txt"))
    dtt = np.diff(t)
    nonmono = np.flatnonzero(dtt < 0)
    # clock jumps: a backwards step; the excluded interval is [t_before_jump_min, t_back_to_max] (both sides of overlap)
    excl = []
    for i in nonmono:
        excl.append((int(t[i + 1]), int(t[i])))
    for i in np.flatnonzero(dtt > OUTAGE_S * 1_000_000):
        excl.append((int(t[i]), int(t[i + 1])))
    tick = t // TICK_US
    t0, t1 = int(tick.min()), int(tick.max()) + 1
    occ_ticks = np.unique(tick)
    # per-day eligible / occupied ticks
    day_of = lambda tk: tk * TICK_US // 86_400_000_000  # noqa: E731
    d0, d1 = int(day_of(t0)), int(day_of(t1 - 1))
    ndays = d1 - d0 + 1
    elig = np.zeros(ndays, dtype=np.int64)
    occ = np.zeros(ndays, dtype=np.int64)
    excl_t = np.zeros(ndays, dtype=np.int64)
    day_ticks = 86_400_000_000 // TICK_US
    for k in range(ndays):
        a, b = max(t0, (d0 + k) * day_ticks), min(t1, (d0 + k + 1) * day_ticks)
        elig[k] = max(0, b - a)
    ex_mask_ticks = []
    for a, b in excl:
        ta, tb = a // TICK_US + 1, b // TICK_US  # interior ticks of the gap/overlap (the boundary ticks hold messages)
        if tb > ta:
            ex_mask_ticks.append((ta, tb))
            for k in range(int(day_of(ta)), int(day_of(tb - 1)) + 1):
                lo, hi = max(ta, k * day_ticks), min(tb, (k + 1) * day_ticks)
                excl_t[k - d0] += max(0, hi - lo)
    np.add.at(occ, (day_of(occ_ticks) - d0).astype(np.int64), 1)
    if nonmono.size:  # occupied ticks inside the excluded overlap are removed from the numerator too
        for ta, tb in ex_mask_ticks:
            inn = occ_ticks[(occ_ticks >= ta) & (occ_ticks < tb)]
            np.subtract.at(occ, (day_of(inn) - d0).astype(np.int64), 1)
    e_ticks = elig - excl_t
    silent = 1 - occ / np.maximum(e_ticks, 1)
    n_tr = int(round(0.6 * ndays))
    n_va = int(round(0.2 * ndays))
    split = ["train"] * n_tr + ["val"] * n_va + ["test"] * (ndays - n_tr - n_va)
    # daytime-only (07-22 local) silence per training day
    hod = (occ_ticks * TICK_US // 3_600_000_000) % 24
    dmask = (hod >= DAY_H[0]) & (hod < DAY_H[1])
    occ_day = np.zeros(ndays, dtype=np.int64)
    np.add.at(occ_day, (day_of(occ_ticks[dmask]) - d0).astype(np.int64), 1)
    full_day = (elig == day_ticks) & (excl_t == 0)
    day_sil = np.where(full_day, 1 - occ_day / ((DAY_H[1] - DAY_H[0]) * 36000), np.nan)
    # runs of silent ticks (whole stream, excluded windows cut out) + bursts
    rl = np.diff(occ_ticks) - 1
    keep = np.ones(len(rl), dtype=bool)
    for ta, tb in ex_mask_ticks:
        keep &= ~((occ_ticks[:-1] < tb) & (occ_ticks[1:] > ta))
    rl = rl[keep & (rl > 0)]
    per_tick = np.bincount(tick - t0)
    per_s = np.bincount((t - t.min()) // 1_000_000)
    tr = np.array([x == "train" for x in split])
    # energy ceiling over the training days (optimistic: event ticks only) and with 1 Hz decision readouts
    T_el = int(e_ticks[tr].sum())
    N_occ = int(occ[tr].sum())
    dec_ticks = T_el // (DEC_US // TICK_US)
    # silent decision ticks: decision at the last tick of each second; occupied ones need no extra step
    sec_last = np.unique(occ_ticks[(occ_ticks + 1) % (DEC_US // TICK_US) == 0])
    in_tr = np.isin(day_of(sec_last) - d0, np.flatnonzero(tr))
    dec_silent = dec_ticks - int(in_tr.sum())
    Eo = energy(T_el, N_occ, TICK_US * 1e-6)
    Ed = energy(T_el, N_occ + dec_silent, TICK_US * 1e-6)
    ungated = (N_occ * DN_STEP_J + (T_el * TICK_US * 1e-6 - N_occ * T_STEP) * (P_RET + 37.07057983e-3),
               T_el * DN_STEP_J + T_el * (TICK_US * 1e-6 - T_STEP) * (P_RET + 37.07057983e-3))
    sensors = {}
    for k in np.unique(s):
        sensors[str(k)[0]] = sensors.get(str(k)[0], 0) + int((s == k).sum())
    days = [str(dt.date(1970, 1, 1) + dt.timedelta(days=d0 + k)) for k in range(ndays)]
    st = {"n_messages": int(len(t)), "bad_lines": bad, "by_sensor_type": sensors, "n_sensors": int(len(np.unique(s))),
          "first": days[0], "last": days[-1], "n_days": ndays, "split_days": {x: split.count(x) for x in ("train", "val", "test")},
          "nonmonotonic_steps": int(nonmono.size), "nonmonotonic_detail": [{"at_index": int(i), "back_s": float(-dtt[i] / 1e6)} for i in nonmono[:50]],
          "outage_gaps_gt_s": OUTAGE_S, "n_outage_gaps": int((dtt > OUTAGE_S * 1_000_000).sum()),
          "outage_gaps_h": sorted([float(g / 3.6e9) for g in dtt[dtt > OUTAGE_S * 1_000_000]], reverse=True)[:50],
          "excluded_ticks_total": int(excl_t.sum()), "excluded_hours_total": float(excl_t.sum() * TICK_US / 3.6e9),
          "gap_quantiles_s": {str(q): float(np.quantile(dtt[dtt >= 0], q) / 1e6) for q in (0.5, 0.9, 0.99, 0.999, 1.0)},
          "per_day": [{"date": days[k], "split": split[k], "eligible_ticks": int(e_ticks[k]), "excluded_ticks": int(excl_t[k]),
                       "occupied_ticks": int(occ[k]), "silent_frac": float(silent[k]),
                       "daytime_silent_frac": None if np.isnan(day_sil[k]) else float(day_sil[k])} for k in range(ndays)],
          "silent_runs_ticks": {"n": int(len(rl)), "mean": float(rl.mean()), "median": float(np.median(rl)), "max": int(rl.max()), "hist": run_hist(rl)},
          "bursts": {"max_msgs_per_tick": int(per_tick.max()), "max_msgs_per_s": int(per_s.max()),
                     "p999_msgs_per_tick_occupied": float(np.quantile(per_tick[per_tick > 0], 0.999))}}
    trs = silent[tr & (e_ticks > 0)]
    G = {"train_median_silent": float(np.median(trs)), "train_p10_silent": float(np.percentile(trs, 10)),
         "train_mean_silent": float(trs.mean()), "train_min_silent": float(trs.min()),
         "train_daytime_median_silent": float(np.nanmedian(day_sil[tr])) if np.isfinite(day_sil[tr]).any() else None,
         "all_days_median_silent": float(np.median(silent[e_ticks > 0])),
         "ceiling_optimistic_x": Eo[1] / Eo[0], "ceiling_with_1Hz_decisions_x": Ed[1] / Ed[0], "ceiling_ungated_x": ungated[1] / ungated[0],
         "train_eligible_ticks": T_el, "train_occupied_ticks": N_occ, "train_silent_decision_ticks": dec_silent,
         "retention_per_tick_nJ": P_RET * TICK_US * 1e-6 * 1e9}
    return st, G


def stage0_casas():
    zp = os.path.join(DATA, "new_labeled_data.zip")
    h = hashlib.md5()
    with open(zp, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    md5 = h.hexdigest()
    integ = {"md5": md5, "md5_expected": CASAS_MD5, "md5_ok": md5 == CASAS_MD5, "sha256": sha256_file(zp), "bytes": os.path.getsize(zp),
             "url": CASAS_URL, "members": {os.path.basename(p): sha256_file(p) for p in sorted(glob.glob(os.path.join(DATA, "casas", "*.txt")))}}
    rawchk = jload(os.path.join(DATA, "casas_raw_check.json")) if os.path.exists(os.path.join(DATA, "casas_raw_check.json")) else \
        {"status": "unverified", "detail": "raw CASAS release not fetched"}
    homes = {}
    for nm in ("aruba", "milan"):
        st, g = casas_home(nm)
        homes[nm] = {"stats": st, "gate_stats": g}
    a = homes["aruba"]["gate_stats"]
    ast = homes["aruba"]["stats"]
    reasons = []
    if not integ["md5_ok"]:
        reasons.append("archive MD5 mismatch")
    if ast["bad_lines"]:
        reasons.append(f"{ast['bad_lines']} unparseable lines")
    if a["train_median_silent"] < CASAS_MED_MIN:
        reasons.append(f"Aruba train median silence {a['train_median_silent']:.4f} < {CASAS_MED_MIN}")
    if a["train_p10_silent"] < CASAS_P10_MIN:
        reasons.append(f"Aruba train p10-day silence {a['train_p10_silent']:.4f} < {CASAS_P10_MIN}")
    if a["ceiling_optimistic_x"] < CASAS_CEIL_MIN:
        reasons.append(f"optimistic ceiling {a['ceiling_optimistic_x']:.3f}x < {CASAS_CEIL_MIN}x")
    internal_ok = not reasons
    raw_ok = rawchk.get("status") == "verified"
    verdict = "KILL" if not internal_ok else ("PASS" if raw_ok else "PASS_INTERNAL_UNVERIFIED")
    G = {"verdict": verdict, "internal_screen": "PASS" if internal_ok else "KILL",
         "raw_release_crosscheck": rawchk["status"], "training_authorized": bool(internal_ok and raw_ok),
         "reasons": reasons,
         "rule": {"train_median_silent_min": CASAS_MED_MIN, "train_p10_silent_min": CASAS_P10_MIN, "ceiling_min_x": CASAS_CEIL_MIN,
                  "continuity": f"exclude non-monotonic overlaps and gaps > {OUTAGE_S} s with no message from numerator and denominator"}}
    return {"meta": {"source": CASAS_URL, "doi": "10.5281/zenodo.17180309", "data_root": DATA_LABEL, "integrity": integ,
                     "raw_release_crosscheck": rawchk, "tick_ms": TICK_US / 1000, "decision_ms": DEC_US / 1000,
                     "timestamps": "naive local wall clock as written in the archive (DST transitions audited as clock jumps/gaps)"},
            "homes": homes, "gate": G}


def energy_anchor():
    return {"label": "M10b-route-v2 Sky130HD TT 1.8V/25C/25MHz post-route (P64 row)", "f_MHz": F_HZ / 1e6,
            "dn_step_nJ": DN_STEP_J * 1e9, "dn_step_cycles": DN_STEP_CYC, "dn_step_us": T_STEP * 1e6,
            "retention_slices_uW": SLICE_RET_W * 1e6, "dn_tile_gated_leak_uW": DN_TILE_LEAK_W * 1e6, "P_ret_head_uW": P_RET * 1e6,
            "retention_nJ_per_ms": P_RET * 1e-3 * 1e9, "gdn40_step_nJ": GDN40_STEP_J * 1e9, "gdn40_step_cycles": GDN40_STEP_CYC,
            "E_icg_fJ_per_cycle": E_ICG_CYC * 1e15,
            "sources": {"dn_step/gdn40_step/slice leakage": "results/m10b_route_v2/report_tables.md head-step table (P64)",
                        "tile gated leakage": "results/m10b_route_v2/power/{dn,gdn40}_idle.rpt",
                        "ICG": "results/m10b_route_v2/summary.json upstream_slice_icg"}}


def stage0(which):
    p = f"{OUT}/stage0_pregate.json"
    J = jload(p) if os.path.exists(p) else {}
    J["energy_anchor"] = energy_anchor()
    if which in ("ecg", "all"):
        J["ecg"] = stage0_ecg()
        print("ECG", json.dumps(J["ecg"]["gate"], indent=1), flush=True)
    if which in ("casas", "all"):
        J["casas"] = stage0_casas()
        print("CASAS", json.dumps(J["casas"]["gate"], indent=1), flush=True)
    if "ecg" in J and "casas" in J:
        e, c = J["ecg"]["gate"]["verdict"], J["casas"]["gate"]["verdict"]
        J["decision"] = {"ecg": e, "casas": c,
                         "action": "CLEAN KILL (both failed)" if e == c == "KILL" else
                         "run Steps 1-3 on MIT-BIH ECG (primary)" if e == "PASS" else "run Steps 1-3 on CASAS Aruba"}
        print("DECISION", J["decision"], flush=True)
    jdump(J, p)


# ============================================================================ self-test
def self_test():
    r = {}
    x = np.array([100] * 2000 + [300] * 2000)
    y = hp_filter(x)
    r["hp_dc_rejects"] = abs(int(y[1999])) <= 1 and abs(int(y[-1])) <= 2 and y[2000] > 190
    B = (100 << 8) + (((300 << 8) - (100 << 8)) >> 7)
    r["hp_step_exact"] = int(y[2000]) == 300 - (B >> 8)
    ev, rec = send_on_delta([0, 1, 2, 3, -1, -1, 5], 2)
    r["sod_events"] = ev.tolist() == [False, False, True, False, True, False, True] and rec.tolist() == [0, 0, 2, 2, -1, -1, 5]
    ev, _ = send_on_delta([0, 5, 0], 1)
    r["sod_delta1_change"] = ev.tolist() == [False, True, True]
    r["runs"] = runs(np.array([1, 0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=bool)).tolist() == [2, 3, 1]
    e_on, e_off = energy(1000, 1000, 1 / FS)
    r["energy_noskip_equal"] = abs(e_on - e_off) < 1e-15
    e_on, e_off = energy(1000, 0, 0.1)
    r["energy_all_idle_ratio"] = abs(e_off / e_on - (DN_STEP_J + (0.1 - T_STEP) * P_RET) / (0.1 * P_RET)) < 1e-9
    r["anchor_ret"] = abs(P_RET * 1e6 - 5.465) < 0.01 and abs(T_STEP * 1e6 - 24.832) < 0.01
    tmp = os.path.join("/tmp", "t1a_selftest_casas.txt")
    with open(tmp, "w") as f:
        f.write("2010-11-04 00:03:50.209589 M003 ON Sleeping begin\n2010-11-04\t00:03:57\tM003\tOFF\nbad line\n")
    t, s, bad = casas_parse(tmp)
    r["casas_parse"] = len(t) == 2 and bad == 1 and t[1] - t[0] == 7_000_000 - 209_589 and list(s) == ["M003", "M003"]
    W = ridge_ovr(np.eye(3), np.array([0, 1, 2]), 1e-6, 3)
    r["ridge_separable"] = (np.argmax(np.hstack([np.eye(3), np.ones((3, 1))]) @ W, 1) == np.arange(3)).all()
    r["f1"] = f1_of(np.array([2, 2, 0, 1]), np.array([2, 0, 2, 1]), 2)["f1"] == 0.5
    ok = all(bool(v) for v in r.values())
    jdump({"ok": ok, "checks": {k: bool(v) for k, v in r.items()}}, f"{OUT}/selftest.json")
    print(json.dumps({k: bool(v) for k, v in r.items()}))
    assert ok, "self-test failed"


# ============================================================================ Steps 1-3 (run only after Stage-0 PASS)
# Frozen model specification (written before any training):
#   input: event code c = (clip(y >> 3, -64, 63) + 64) * 2 + (y > ref_before), 256 codes; silent ticks carry no code.
#   DN4   one 128x128 dn_unbuf_b16 head (K = 8), LUT ingress code -> (ki, ks, v, di, bj) (0 multipliers), 2 fixed
#         decision queries. Silent tick = idle transition ONLY: lambda += DLAM_IDLE (= -128, Q.16), no write, no read.
#         Skip-on applies n silent ticks as lambda = max(lambda - (n << 7), INT32_MIN) + dead check (shift/sub/compare).
#   GDN   one 128x128 gated-delta head (FP32), LUT ingress code -> (k, v, alpha, beta), learned per-tick idle decay
#         alpha0 with beta0 = 0 on silent ticks; priced as always-active GDN-40 (every tick) AND event-driven GDN-40.
#   GRU-AA  INT8 GRU h=128 stepped on every tick (silent ticks get a SILENT code; unconstrained).
#   GRU-ED  INT8 GRU h in {32, 64, 128} stepped on events only, input = code emb + log2-bucket(idle gap) emb;
#           readout sees h + log2-bucket(ticks since last event).
#   All: identical INT8 readout MLP (in -> 64 -> 4) at decision ticks R + 90; class-weighted CE (N/S/V/F).
#   Validation search (identical per family): lr in {1e-3, 3e-3} at seed 0, 30 epochs, epoch = argmax DS1-val VEB F1.
DLAM_IDLE = -128
IDLE_SHIFT = 7
NCODE = 256
SILENT = NCODE
K_TOP, DK, NQ = 8, 128, 2
EMB, DTB = 16, 24
EPOCHS, LRS, SEEDS = int(os.environ.get("T1A_EPOCHS", "30")), (1e-3, 3e-3), (0, 1, 2)
CH_EV, CH_TICK, NSEG, NSEG_TICK = 128, 2048, 4, 16
READ_GAIN = 16  # fixed power-of-two read gain (<< 4 on the integer read) for the two matrix-state heads
CKDIR = os.path.expanduser(os.environ.get("T1A_CKDIR", "~/t1a_ckpt"))
CACHE = os.path.expanduser("~/t1a_cache")
FAMILIES = ("DN4", "GDN", "GRU_AA", "GRU_ED32", "GRU_ED64", "GRU_ED128")
I8_MAC_J = 30.680657296868176e-12        # rtl_xrac/rpt_i8/system_i8.json int8_tile pJ/MAC-slot (M5A placed, VCD)
BIT_READ_J = 1.8340027793739686e-06 / 5094144  # v2 whole_model_ledger weight_fetch: characterized per-bit read
CELL_CYC_J = 1070.842e-9 / 620.8 / 115704      # routed DN tile: extracted dynamic energy per cell per cycle
TIMER_CELLS, WAKE_CELLS, ENC_CELLS = 100, 400, 400
DN_IDLE_ON_W, GDN_IDLE_ON_W = 3.707057983e-02, 7.268215716e-02  # ungated (ALWAYS_ON) idle power, *_idle.rpt
RET_W_PER_BYTE = SLICE_RET_W / 32768


def ecg_stream(rec, delta):
    x, R, y, meta = ecg_load(rec)
    hp = hp_filter(x)
    ev, recon = send_on_delta(hp, delta)
    et = np.flatnonzero(ev)
    before = np.concatenate([[0], recon[:-1]])
    yv = hp[et]
    code = (np.clip(yv >> 3, -64, 63) + 64) * 2 + (yv > before[et]).astype(np.int64)
    dt_ = R + DEC_LAT
    m = (dt_ < len(x)) & (y < 4)
    return {"rec": rec, "n": int(len(x)), "et": et.astype(np.int64), "code": code.astype(np.int64),
            "dt": dt_[m].astype(np.int64), "dc": y[m].astype(np.int64)}


def ecg_data():
    p = f"{CACHE}/ecg_streams.pkl"
    if os.path.exists(p):  # our own VM-local cache written below (never shipped); not untrusted input
        import pickle
        with open(p, "rb") as f:
            return pickle.load(f)
    from multiprocessing import Pool
    d = jload(f"{OUT}/stage0_pregate.json")["ecg"]["gate"]["selected_delta_adu"]
    with Pool(8) as pool:
        S = pool.starmap(ecg_stream, [(r, d) for r in sorted(DS1 + DS2)])
    S = {s["rec"]: s for s in S}
    import pickle
    os.makedirs(CACHE, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(S, f)
    return S


def segments(S, recs, nseg):
    out = []
    for r in recs:
        s = S[r]
        b = np.linspace(0, s["n"], nseg + 1).astype(np.int64)
        for a, z in zip(b, b[1:]):
            me = (s["et"] >= a) & (s["et"] < z)
            md = (s["dt"] >= a) & (s["dt"] < z)
            out.append({"rec": r, "n": int(z - a), "et": s["et"][me] - a, "code": s["code"][me], "dt": s["dt"][md] - a, "dc": s["dc"][md]})
    return out


def bucket(n):
    """log2 bucket of a non-negative integer tick count (bit length), clipped: comparisons only."""
    n = np.asarray(n, dtype=np.int64)
    return np.minimum(np.where(n > 0, np.floor(np.log2(np.maximum(n, 1))).astype(np.int64) + 1, 0), DTB - 1)


# ---------------------------------------------------------------- torch models (float training)
def torch_mods():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    Q = qmod()
    L2A_LV = torch.tensor(sorted(set((Q.LOG2A[:Q.NODECAY + 1] / 65536.0).tolist())), dtype=torch.float32)

    def ste(soft, hard):
        return soft + (hard - soft).detach()

    def topk_pm(x, K):
        soft = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-3) * math.sqrt(K)
        idx = x.detach().abs().topk(K, -1).indices
        hard = torch.zeros_like(x).scatter(-1, idx, torch.where(x.detach().gather(-1, idx) >= 0, 1.0, -1.0))
        return ste(soft, hard)

    class Readout(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.l1, self.l2 = nn.Linear(d, 64), nn.Linear(64, 4)
            self.qin = None  # int8 input scale (set by calibration) -> fake-quant eval

        def forward(self, x, quant=False):
            if quant:
                x = fq_act(x, self.qin)
                h = F.relu(F.linear(x, fq_w(self.l1.weight), self.l1.bias))
                return F.linear(fq_act(h, self.qh), fq_w(self.l2.weight), self.l2.bias)
            return self.l2(F.relu(self.l1(x)))

    def fq_w(w):
        s = w.detach().abs().max().clamp(min=1e-8) / 127
        return torch.round(w / s).clamp(-127, 127) * s

    def fq_act(x, s):
        return torch.round(x / s).clamp(-127, 127) * s

    class DN4(nn.Module):
        """Float training twin of the integer DN4 head (same discrete levels, STE)."""
        kind = "state"

        def __init__(self):
            super().__init__()
            self.K = nn.Parameter(torch.randn(NCODE, DK))
            self.V = nn.Parameter(torch.randn(NCODE, DK) * 0.3)
            self.A = nn.Parameter(torch.full((NCODE,), -3.0))   # log2 decay = -softplus(A)
            self.B = nn.Parameter(torch.zeros(NCODE))           # bj = 5 * sigmoid(B)
            self.Q = nn.Parameter(torch.randn(NQ, DK))
            self.ro = Readout(NQ * DK)

        def levels(self, c):
            l2s = -F.softplus(self.A[c])
            l2h = L2A_LV[(l2s.detach()[..., None] - L2A_LV).abs().argmin(-1)]
            b = 5 * torch.sigmoid(self.B[c])
            bh = torch.round(b)
            beta = ste(torch.exp2(-b), torch.where(bh >= 5, 0.0, torch.exp2(-bh)))
            return ste(l2s, l2h), beta

        def idle(self, g):
            return torch.exp2(g * (DLAM_IDLE / 65536.0))

        def step(self, S, c, idle, msk):
            """idle: per-stream idle factor before the event; msk: 0/1 (padding steps leave S unchanged)."""
            l2a, beta = self.levels(c)
            k = topk_pm(self.K[c], K_TOP)
            v = 2 * torch.tanh(self.V[c])
            d = torch.where(msk, idle * torch.exp2(l2a), torch.ones_like(idle))
            S = S * d[:, None, None]
            err = v - torch.einsum("bk,bkd->bd", k, S) / K_TOP
            return torch.baddbmm(S, k[:, :, None], (beta * msk)[:, None, None] * err[:, None, :])

        def read(self, S):
            q = topk_pm(self.Q, K_TOP)
            return torch.einsum("qk,bkd->bqd", q, S).reshape(len(S), -1) * (READ_GAIN / K_TOP)

    class GDN(nn.Module):
        kind = "state"

        def __init__(self):
            super().__init__()
            self.K = nn.Parameter(torch.randn(NCODE, DK))
            self.V = nn.Parameter(torch.randn(NCODE, DK) * 0.3)
            self.A = nn.Parameter(torch.full((NCODE,), 3.0))
            self.B = nn.Parameter(torch.zeros(NCODE))
            self.a0 = nn.Parameter(torch.tensor(6.25))
            self.Q = nn.Parameter(torch.randn(NQ, DK))
            self.ro = Readout(NQ * DK)

        def idle(self, g):
            return torch.exp(g * F.logsigmoid(self.a0))

        def step(self, S, c, idle, msk):
            k = F.normalize(self.K[c], dim=-1)
            d = torch.where(msk, idle * torch.sigmoid(self.A[c]), torch.ones_like(idle))
            S = S * d[:, None, None]
            err = self.V[c] - torch.einsum("bk,bkd->bd", k, S)
            return torch.baddbmm(S, k[:, :, None], (torch.sigmoid(self.B[c]) * msk)[:, None, None] * err[:, None, :])

        def read(self, S):
            return torch.einsum("qk,bkd->bqd", F.normalize(self.Q, dim=-1), S).reshape(len(S), -1) * READ_GAIN

    class GRUAA(nn.Module):
        kind = "tick"

        def __init__(self, h=128):
            super().__init__()
            self.h = h
            self.emb = nn.Embedding(NCODE + 1, EMB)
            self.gru = nn.GRU(EMB, h, batch_first=True)
            self.ro = Readout(h)

    class GRUED(nn.Module):
        kind = "event"

        def __init__(self, h):
            super().__init__()
            self.h = h
            self.emb = nn.Embedding(NCODE, EMB)
            self.demb = nn.Embedding(DTB, 8)
            self.remb = nn.Embedding(DTB, 8)
            self.gru = nn.GRU(EMB + 8, h, batch_first=True)
            self.ro = Readout(h + 8)

    return {"torch": torch, "nn": nn, "F": F, "DN4": DN4, "GDN": GDN, "GRUAA": GRUAA, "GRUED": GRUED, "fq_w": fq_w, "fq_act": fq_act}


def build(fam):
    T = torch_mods()
    if fam == "DN4":
        return T["DN4"]()
    if fam == "GDN":
        return T["GDN"]()
    if fam == "GRU_AA":
        return T["GRUAA"](128)
    return T["GRUED"](int(fam.split("ED")[1]))


def pad_events(streams):
    L = max(len(s["et"]) for s in streams)
    B = len(streams)
    code = np.zeros((B, L), dtype=np.int64)
    gap = np.zeros((B, L), dtype=np.float32)
    msk = np.zeros((B, L), dtype=bool)
    for i, s in enumerate(streams):
        n = len(s["et"])
        code[i, :n] = s["code"]
        gap[i, :n] = np.diff(np.concatenate([[-1], s["et"]])) - 1
        msk[i, :n] = True
    return code, gap, msk


def dec_index(s):
    """per decision: index of last event at or before the decision tick (-1 none), ticks since that event."""
    e = np.searchsorted(s["et"], s["dt"], side="right") - 1
    n = np.where(e >= 0, s["dt"] - s["et"][np.maximum(e, 0)], s["dt"] + 1)
    return e, n


def forward_feats(m, streams, chunk_cb=None, chunk=None, grad=False):
    """Run a model over streams; returns per-stream decision features (list of tensors). With chunk_cb, runs TBPTT:
    chunk_cb(feats, labels) is called per chunk with gradient-bearing features. Decisions of a chunk are gathered with
    ONE advanced index (per-stream slicing made every backward materialise a full-size gradient per stream)."""
    T = torch_mods()
    torch = T["torch"]
    B = len(streams)
    D = [dec_index(s) for s in streams]
    res = [torch.zeros(len(s["dt"]), m.ro.l1.in_features) for s in streams]
    ctx = torch.enable_grad() if grad else torch.no_grad()

    def gather(a, z, pos):
        """pos(i) -> per-decision position array (tick or event index). Returns ii, tt (chunk-relative), ns, Y, owners."""
        ii, tt, ns, Y, own = [], [], [], [], []
        for i, s in enumerate(streams):
            p_, n_ = pos(i)
            sel = np.flatnonzero((p_ >= a) & (p_ < z))
            if len(sel):
                ii.append(np.full(len(sel), i))
                tt.append(p_[sel] - a)
                ns.append(n_[sel])
                Y.append(s["dc"][sel])
                own.append((i, sel))
        if not ii:
            return None
        return (torch.from_numpy(np.concatenate(ii)), torch.from_numpy(np.concatenate(tt)), np.concatenate(ns), np.concatenate(Y), own)

    def emit(f, g):
        if chunk_cb:
            chunk_cb(f, g[3])
        if not grad:
            o = 0
            for i, sel in g[4]:
                res[i][sel] = f[o:o + len(sel)].detach()
                o += len(sel)

    with ctx:
        if m.kind == "tick":
            L = max(s["n"] for s in streams)
            ch = chunk or 16384
            h = torch.zeros(1, B, m.h)
            for a in range(0, L, ch):
                z = min(L, a + ch)
                x = np.full((B, z - a), SILENT, dtype=np.int64)
                for i, s in enumerate(streams):
                    sel = (s["et"] >= a) & (s["et"] < z)
                    x[i, s["et"][sel] - a] = s["code"][sel]
                y, h = m.gru(m.emb(torch.from_numpy(x)), h)
                g = gather(a, z, lambda i: (streams[i]["dt"], np.zeros(len(streams[i]["dt"]), np.int64)))
                if g:
                    emit(y[g[0], g[1]], g)
                h = h.detach()
        elif m.kind == "event":
            code, gap, msk = pad_events(streams)
            L = code.shape[1]
            ch = chunk or 4096
            h = torch.zeros(1, B, m.h)
            for a in range(0, L, ch):
                z = min(L, a + ch)
                x = torch.cat([m.emb(torch.from_numpy(code[:, a:z])), m.demb(torch.from_numpy(bucket(gap[:, a:z].astype(np.int64))))], -1)
                y, _ = m.gru(x, h)
                # padded tail steps: carry the last valid h (padding only at the end of each stream)
                last = torch.from_numpy(np.clip(msk[:, a:z].sum(1) - 1, 0, None))
                h = torch.where(torch.from_numpy(msk[:, a:z].any(1))[:, None], y[torch.arange(B), last], h[0])[None]
                g = gather(a, z, lambda i: D[i])
                if g:
                    emit(torch.cat([y[g[0], g[1]], m.remb(torch.from_numpy(bucket(g[2])))], -1), g)
                h = h.detach()
        else:
            code, gap, msk = pad_events(streams)
            L = code.shape[1]
            ch = chunk or 1024
            S = torch.zeros(B, DK, DK)
            for a in range(0, L, ch):
                z = min(L, a + ch)
                reads = []
                for t in range(a, z):
                    S = m.step(S, torch.from_numpy(code[:, t]), m.idle(torch.from_numpy(gap[:, t])), torch.from_numpy(msk[:, t]))
                    reads.append(m.read(S))
                R = torch.stack(reads, 1)
                g = gather(a, z, lambda i: D[i])
                if g:
                    emit(R[g[0], g[1]] * m.idle(torch.from_numpy(g[2].astype(np.float32)))[:, None], g)
                S = S.detach()
    return res


def metrics(pred, y):
    C = np.zeros((4, 4), dtype=np.int64)
    np.add.at(C, (y, pred), 1)
    out = {"confusion_true_rows_NSVF": C.tolist(), "n": int(len(y)), "acc": float((pred == y).mean())}
    f1s = []
    for c, nm in enumerate("NSVF"):
        d = f1_of(pred, y, c)
        out[nm] = d
        f1s.append(d["f1"])
    out["macro_f1_NSVF"] = float(np.mean(f1s))
    return out


def predict(m, feats, quant):
    T = torch_mods()
    with T["torch"].no_grad():
        return [m.ro(f, quant=quant).argmax(-1).numpy() for f in feats]


def calibrate_readout(m, feats):
    torch = torch_mods()["torch"]
    x = torch.cat(feats)
    m.ro.qin = float(torch.quantile(x.abs().flatten()[:2_000_000], 0.999).clamp(min=1e-6) / 127)
    with torch.no_grad():
        h = torch.relu(m.ro.l1(x))
    m.ro.qh = float(torch.quantile(h.flatten()[:2_000_000], 0.999).clamp(min=1e-6) / 127)


def train(fam, lr, seed):
    T = torch_mods()
    torch, F = T["torch"], T["F"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(os.environ.get("T1A_THREADS", "8")))
    S = ecg_data()
    tr = segments(S, DS1_FIT, NSEG_TICK if fam == "GRU_AA" else NSEG)
    va = [S[r] for r in DS1_VAL]
    yfit = np.concatenate([s["dc"] for s in tr])
    cnt = np.bincount(yfit, minlength=4)
    w = torch.tensor(np.sqrt(len(yfit) / (4 * np.maximum(cnt, 1))), dtype=torch.float32)
    m = build(fam)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    curve, best = [], (-1.0, -1)
    os.makedirs(CKDIR, exist_ok=True)
    ck = f"{CKDIR}/{fam}_lr{lr:g}_s{seed}.pt"
    t0 = time.time()

    def cb(f, y):
        loss = F.cross_entropy(m.ro(f), torch.from_numpy(y), weight=w)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        cb.losses.append(float(loss.detach()))

    for ep in range(EPOCHS):
        cb.losses = []
        order = np.random.permutation(len(tr))
        forward_feats(m, [tr[i] for i in order], chunk_cb=cb, chunk=CH_TICK if m.kind == "tick" else CH_EV, grad=True)
        fv = forward_feats(m, va)
        pv = np.concatenate(predict(m, fv, False))
        mv = metrics(pv, np.concatenate([s["dc"] for s in va]))
        curve.append({"epoch": ep, "loss": float(np.mean(cb.losses)), "val_veb_f1": mv["V"]["f1"], "val_macro_f1": mv["macro_f1_NSVF"],
                      "t_s": round(time.time() - t0, 1)})
        print(fam, lr, seed, curve[-1], flush=True)
        if mv["V"]["f1"] > best[0]:
            best = (mv["V"]["f1"], ep)
            torch.save(m.state_dict(), ck)
    jdump({"family": fam, "lr": lr, "seed": seed, "epochs": EPOCHS, "best_epoch": best[1], "best_val_veb_f1": best[0], "curve": curve,
           "class_counts_fit": cnt.tolist(), "class_weights": w.tolist(), "train_s": round(time.time() - t0, 1),
           "params": int(sum(p.numel() for p in m.parameters())), "torch": torch.__version__, "ckpt_sha256": sha256_file(ck),
           "fit_records": DS1_FIT, "val_records": DS1_VAL,
           "segments_per_record": NSEG_TICK if fam == "GRU_AA" else NSEG, "read_gain": READ_GAIN if fam in ("DN4", "GDN") else None},
          f"{OUT}/runs/train_{fam}_lr{lr:g}_s{seed}.json")


def load_model(fam, lr, seed):
    torch = torch_mods()["torch"]
    m = build(fam)
    m.load_state_dict(torch.load(f"{CKDIR}/{fam}_lr{lr:g}_s{seed}.pt", weights_only=True))
    m.eval()
    return m


# ---------------------------------------------------------------- integer DN4 (skip-on engine + dense tile oracle)
_Q = {}


def qmod():
    if not _Q:
        sys.path.insert(0, os.path.dirname(os.path.abspath(TOOL)))
        import bench_m10b_preroute_qual as qq  # read-only import (dn_unbuf_b16 / mix_b16 / CFG / dead_rule)
        _Q["q"] = qq
        if len(qq.LOG2A) == qq.NODECAY + 1:  # one extra decay entry = the frozen idle transition (index IDLE_DI)
            qq.LOG2A = np.append(qq.LOG2A, np.int64(DLAM_IDLE))
            qq.m10a.LOG2A = qq.LOG2A
    return _Q["q"]


IDLE_DI = 17
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1


def dn4_int_tables(m):
    """Freeze the trained float DN4 into the integer LUT: code -> (ki, ks, v Q.16, di, bj); fixed queries (qi, qs)."""
    torch = torch_mods()["torch"]
    Q = qmod()
    with torch.no_grad():
        c = torch.arange(NCODE)
        l2a, _ = m.levels(c)
        b = torch.round(5 * torch.sigmoid(m.B)).long().numpy()
        Kc = m.K.numpy()
        V = np.clip(np.rint(2 * np.tanh(m.V.numpy()) * 65536), -(2 << 16), 2 << 16).astype(np.int64)
        Qv = m.Q.numpy()
    lv = (l2a.numpy() * 65536)
    di = np.array([int(np.argmin(np.abs(Q.LOG2A[:Q.NODECAY + 1] - x))) for x in lv], dtype=np.int64)
    ki, ks = Q.m4.topk_i(Kc, K_TOP)
    qi, qs = Q.m4.topk_i(Qv, K_TOP)
    return {"ki": ki.astype(np.int64), "ks": ks.astype(np.int64), "v": V, "di": di, "bj": b.astype(np.int64),
            "qi": qi.astype(np.int64), "qs": qs.astype(np.int64)}


def idle_jump(M, lam, Bh, n):
    """Exact n-silent-tick transition (shift/sub/compare only). Vectorised over streams; n >= 0 int64."""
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
    """ONE dense silent tick, literally the repo per-step rule (scalar): returns lam, Bh, dead."""
    Q = qmod()
    if Bh == 0:
        return int(Q.CANON), 0, False
    lam = int(np.clip(lam + DLAM_IDLE, I32_MIN, I32_MAX))
    e, _ = Q.CFG.ef(np.int64(lam))
    if bool(Q.dead_rule(e, Bh)):
        return int(Q.CANON), 0, True
    return lam, Bh, False


def ev_step(M, lam, Bh, idx, ki, ks, v, di, bj):
    """== mix_b16 loop body for H=1 on the stream subset idx (M modified in place)."""
    Q = qmod()
    m = int(round(math.log2(K_TOP)))
    Ms, ls, Bs = M[idx], lam[idx], Bh[idx]
    ls = np.clip(np.where(Bs > 0, ls + Q.LOG2A[di], Q.CANON), I32_MIN, I32_MAX)
    e, f = Q.CFG.ef(ls)
    dead = Q.dead_rule(e, Bs)
    if dead.any():
        Ms[dead] = 0
        Bs = np.where(dead, 0, Bs)
        ls = np.where(dead, Q.CANON, ls)
        e, f = Q.CFG.ef(ls)
    at = bj < 5
    ix = np.broadcast_to(ki[..., None], ki.shape + (DK,))
    rows = np.take_along_axis(Ms, ix, 1)
    acc = np.where(ks[..., None] > 0, rows, -rows).sum(1)
    err = v - Q.scale(acc, f, e - m)
    dl = np.where(at[:, None], Q.rsg(err, np.where(at, bj, 0)[:, None]), 0)
    dlp = Q.scale(dl, f, -e, inv=True)
    new = rows + np.where(ks[..., None] > 0, dlp[:, None, :], -dlp[:, None, :])
    mx = np.abs(new).max((1, 2))
    np.put_along_axis(Ms, ix, new, 1)
    ov = at & (mx > Q.LIM)
    nres = int(ov.sum())
    if ov.any():
        s = np.where(ov, Q.m10a.nbits_over(mx, Q.LIM) + Q.CFG.h, 0)
        Ms[ov] = Q.rsg(Ms[ov], s[ov][:, None, None])
        ls = np.clip(ls + np.left_shift(s, Q.LF), I32_MIN, I32_MAX)
        Bs = np.where(ov, np.abs(Ms).max((1, 2)), Bs)
    Bs = np.where(at & ~ov, np.maximum(Bs, mx), Bs)
    assert Bs.max(initial=0) <= Q.LIM
    M[idx], lam[idx], Bh[idx] = Ms, ls, Bs
    return int(dead.sum()), nres


def int_read(M, lam, Bh, idx, qi, qs):
    Q = qmod()
    m = int(round(math.log2(K_TOP)))
    e, f = Q.CFG.ef(lam[idx])
    rows = M[idx][:, qi]  # (n, K, dk)
    return Q.scale(np.where(qs[None, :, None] > 0, rows, -rows).sum(1), f, e - m)


def digest(Mi, lam, Bh):
    return qmod().h8(Mi, [int(lam), int(Bh)])


def skip_on(streams, LUT, want_digest=False):
    """Event-driven integer DN4 over whole streams. Returns per-stream reads (n_dec, NQ, dk), wake/readout/end digests."""
    Q = qmod()
    B = len(streams)
    items = []
    for s in streams:
        t = np.concatenate([s["et"], s["dt"]])
        k = np.concatenate([np.zeros(len(s["et"]), np.int64), np.ones(len(s["dt"]), np.int64)])
        a = np.concatenate([s["code"], np.arange(len(s["dt"]))])
        o = np.lexsort((k, t))
        items.append((t[o], k[o], a[o]))
    L = max(len(i[0]) for i in items)
    M = np.zeros((B, DK, DK), dtype=np.int64)
    lam = np.full(B, Q.CANON, dtype=np.int64)
    Bh = np.zeros(B, dtype=np.int64)
    tau = np.full(B, -1, dtype=np.int64)
    reads = [np.zeros((len(s["dt"]), NQ, DK), dtype=np.int64) for s in streams]
    dig = [dict() for _ in streams]
    st = {"wakes": 0, "reads": 0, "idle_deaths": 0, "event_deaths": 0, "rescales": 0, "max_idle_gap": 0}
    for j in range(L):
        live = np.array([j < len(i[0]) for i in items])
        tk = np.array([i[0][j] if j < len(i[0]) else 0 for i in items])
        kd = np.array([i[1][j] if j < len(i[0]) else 2 for i in items])
        ag = np.array([i[2][j] if j < len(i[0]) else 0 for i in items])
        n = np.where(live, tk - tau - (kd == 0), 0)
        assert (n >= 0).all()
        st["max_idle_gap"] = max(st["max_idle_gap"], int(n.max()))
        lam, Bh, nd = idle_jump(M, lam, Bh, n)
        st["idle_deaths"] += nd
        ev = np.flatnonzero(live & (kd == 0))
        if len(ev):
            c = ag[ev]
            d1, r1 = ev_step(M, lam, Bh, ev, LUT["ki"][c], LUT["ks"][c], LUT["v"][c], LUT["di"][c], LUT["bj"][c])
            st["event_deaths"] += d1
            st["rescales"] += r1
            st["wakes"] += len(ev)
            if want_digest:
                for i in ev:
                    dig[i][int(tk[i])] = digest(M[i], lam[i], Bh[i])
        rd = np.flatnonzero(live & (kd == 1))
        for qn in range(NQ):
            if len(rd):
                y = int_read(M, lam, Bh, rd, LUT["qi"][qn], LUT["qs"][qn])
                for r_, i in enumerate(rd):
                    reads[i][ag[i], qn] = y[r_]
        if len(rd):
            st["reads"] += len(rd)
            if want_digest:
                for i in rd:
                    dig[i][int(tk[i])] = digest(M[i], lam[i], Bh[i])
        tau = np.where(live, tk, tau)
    n_end = np.array([s["n"] - 1 for s in streams]) - tau
    lam, Bh, nd = idle_jump(M, lam, Bh, n_end)
    st["idle_deaths"] += nd
    end = [digest(M[i], lam[i], Bh[i]) for i in range(B)]
    return reads, dig, end, st


class _Lazy:
    def __init__(self, tab, idx):
        self.tab, self.idx = tab, idx

    def __getitem__(self, t):
        return self.tab[self.idx[t]]

    def __len__(self):
        return len(self.idx)


def dense_tile_oracle(args):
    """Repo beat-level tile model dn_unbuf_b16 stepped on EVERY tick (silent tick = di IDLE_DI, bj = 5, fixed query)."""
    s, LUT, qn, want = args
    Q = qmod()
    code = np.full(s["n"], NCODE, dtype=np.int64)
    code[s["et"]] = s["code"]
    ki = np.vstack([LUT["ki"], np.arange(K_TOP)[None]])
    ks = np.vstack([LUT["ks"], np.ones((1, K_TOP), np.int64)])
    v = np.vstack([LUT["v"], np.zeros((1, DK), np.int64)])
    di = np.append(LUT["di"], IDLE_DI)
    bj = np.append(LUT["bj"], 5)
    T = s["n"]
    tr = {"ki": _Lazy(ki, code), "ks": _Lazy(ks, code), "v": _Lazy(v, code), "di": _Lazy(di, code), "bj": _Lazy(bj, code),
          "qi": _Lazy(LUT["qi"][qn][None], np.zeros(T, np.int64)), "qs": _Lazy(LUT["qs"][qn][None], np.zeros(T, np.int64))}
    ys, dg, led, mem, valid = Q.dn_unbuf_b16(tr, DK, K_TOP)
    ys = np.asarray(ys)
    return {"y_dec": ys[s["dt"]], "dig": {int(t): dg[t] for t in want}, "end": dg[-1]}


def oracle_check(seed, lr, workers=8):
    from multiprocessing import Pool
    S = ecg_data()
    m = load_model("DN4", lr, seed)
    LUT = dn4_int_tables(m)
    ds2 = [S[r] for r in DS2]
    reads, dig, end, st = skip_on(ds2, LUT, want_digest=True)
    jobs = [(s, LUT, qn, sorted(dig[i]) if qn == 0 else []) for i, s in enumerate(ds2) for qn in range(NQ)]
    with Pool(workers) as pool:
        R = pool.map(dense_tile_oracle, jobs, chunksize=1)
    per, tot = {}, {"reads_compared": 0, "read_mismatch": 0, "digests_compared": 0, "digest_mismatch": 0, "end_mismatch": 0}
    for i, s in enumerate(ds2):
        r0, r1 = R[2 * i], R[2 * i + 1]
        mm_r = int((reads[i][:, 0] != r0["y_dec"]).any(1).sum() + (reads[i][:, 1] != r1["y_dec"]).any(1).sum())
        mm_d = sum(dig[i][t] != r0["dig"][t] for t in dig[i])
        mm_e = int(end[i] != r0["end"]) + int(end[i] != r1["end"])
        per[str(s["rec"])] = {"ticks": s["n"], "events": int(len(s["et"])), "decisions": int(len(s["dt"])), "read_mismatch": mm_r,
                              "digest_points": len(dig[i]), "digest_mismatch": int(mm_d), "end_mismatch": mm_e,
                              "max_gap_ticks": int(np.diff(np.concatenate([[-1], s["et"], [s["n"]]])).max() - 1)}
        tot["reads_compared"] += 2 * len(s["dt"])
        tot["read_mismatch"] += mm_r
        tot["digests_compared"] += len(dig[i])
        tot["digest_mismatch"] += int(mm_d)
        tot["end_mismatch"] += mm_e
    tot["ticks"] = int(sum(s["n"] for s in ds2))
    tot["pass"] = tot["read_mismatch"] == 0 and tot["digest_mismatch"] == 0 and tot["end_mismatch"] == 0
    return {"seed": seed, "lr": lr, "totals": tot, "per_record": per, "skip_on_stats": st,
            "lut_sha256": hashlib.sha256(b"".join(np.ascontiguousarray(LUT[k], dtype="<i8").tobytes() for k in sorted(LUT))).hexdigest()}


def oracle_directed():
    """Directed edge cases: idle closed form vs repeated dense ticks (random + boundary states), and a synthetic stream
    with a death-length gap, a dense burst, forced exponent shifts and an end-of-stream idle, skip-on vs tile oracle."""
    Q = qmod()
    rng = np.random.default_rng(0)
    bad, n_cases = 0, 0
    for case in range(4000):
        Bh = int(rng.choice([0, 1, 2, 3, 100, 1 << 13, Q.LIM]))
        lam = int(rng.choice([int(Q.CANON), I32_MIN + 50, I32_MIN + 200, -(1 << 20), 1 << 20, int(rng.integers(-(1 << 22), 1 << 22))]))
        n = int(rng.choice([0, 1, 2, 3, 127, 128, 129, 511, 512, 2047, 5000, int(rng.integers(0, 20000))]))
        l1, b1 = lam, Bh
        for _ in range(n):
            l1, b1, _ = idle_tick_ref(l1, b1)
        M = np.zeros((1, 2, 2), dtype=np.int64)
        l2, b2, _ = idle_jump(M, np.array([lam], np.int64), np.array([Bh], np.int64), np.array([n], np.int64))
        bad += int((int(l2[0]), int(b2[0])) != (l1, b1))
        n_cases += 1
    # synthetic stream through the full engine vs the tile oracle
    r = np.random.default_rng(1)
    LUT = {"ki": np.stack([r.permutation(DK)[:K_TOP] for _ in range(NCODE)]), "ks": r.choice([-1, 1], (NCODE, K_TOP)),
           "v": r.integers(-(2 << 16), 2 << 16, (NCODE, DK)), "di": r.integers(0, 17, NCODE), "bj": r.integers(0, 6, NCODE),
           "qi": np.stack([r.permutation(DK)[:K_TOP] for _ in range(NQ)]), "qs": r.choice([-1, 1], (NQ, K_TOP))}
    LUT["di"][:8] = 16
    LUT["bj"][:8] = 0
    LUT["v"][:8] = 2 << 16  # no-decay full-strength writes -> rescale (exponent shift) path
    et = np.concatenate([np.arange(10, 400), np.arange(400, 2400, 7), [12000, 12001], np.arange(40000, 40300, 3)])
    code = r.integers(0, NCODE, len(et))
    code[:300] = r.integers(0, 8, 300)
    s = {"rec": "synthetic", "n": 60000, "et": et.astype(np.int64), "code": code.astype(np.int64),
         "dt": np.unique(np.concatenate([et[::5] + 3, [11999, 12000, 39999, 59999]])).astype(np.int64)}
    reads, dig, end, st = skip_on([s], LUT, want_digest=True)
    o0 = dense_tile_oracle((s, LUT, 0, sorted(dig[0])))
    o1 = dense_tile_oracle((s, LUT, 1, []))
    mm = int((reads[0][:, 0] != o0["y_dec"]).any(1).sum() + (reads[0][:, 1] != o1["y_dec"]).any(1).sum())
    md = sum(dig[0][t] != o0["dig"][t] for t in dig[0])
    me = int(end[0] != o0["end"])
    # ev_step vs the repo's vectorised mix_b16 on an event-only trace (no idle ticks)
    T_ = 600
    c = r.integers(0, NCODE, T_)
    c[:100] = r.integers(0, 8, 100)
    y_ref, _ = Q.mix_b16(LUT["ki"][c][None, :, None], LUT["ks"][c][None, :, None], np.broadcast_to(LUT["qi"][0], (1, T_, 1, K_TOP)),
                         np.broadcast_to(LUT["qs"][0], (1, T_, 1, K_TOP)), LUT["v"][c][None, :, None], LUT["di"][c][None, :, None],
                         LUT["bj"][c][None, :, None], DK, K_TOP)
    s2 = {"rec": "evonly", "n": T_, "et": np.arange(T_), "code": c, "dt": np.arange(T_)}
    r2, _, _, st2 = skip_on([s2], LUT)
    mx = int((r2[0][:, 0] != y_ref[0, :, 0]).any(1).sum())
    return {"idle_closed_form_cases": n_cases, "idle_closed_form_mismatch": bad,
            "synthetic": {"reads": 2 * len(s["dt"]), "read_mismatch": mm, "digests": len(dig[0]), "digest_mismatch": int(md),
                          "end_mismatch": me, "stats": st},
            "evstep_vs_mix_b16": {"steps": T_, "read_mismatch": mx, "rescales": st2["rescales"]},
            "pass": bad == 0 and mm == 0 and md == 0 and me == 0 and mx == 0 and st["idle_deaths"] > 0 and st["rescales"] > 0}


# ---------------------------------------------------------------- deployed evaluation on DS2
def int8_gru_feats(m, streams):
    """W8A8 fake-quant GRU (int8 weights/input embedding/hidden state; float gate nonlinearities as LUTs)."""
    T = torch_mods()
    torch, fq_w = T["torch"], T["fq_w"]
    g = m.gru
    Wi, Wh = fq_w(g.weight_ih_l0.detach()), fq_w(g.weight_hh_l0.detach())
    bi, bh = g.bias_ih_l0.detach(), g.bias_hh_l0.detach()
    H = m.h
    out = []
    with torch.no_grad():
        emb = fq_w(m.emb.weight.detach())
        if m.kind == "event":
            demb, remb = fq_w(m.demb.weight.detach()), fq_w(m.remb.weight.detach())
        for s in streams:
            if m.kind == "tick":
                x = np.full(s["n"], SILENT, dtype=np.int64)
                x[s["et"]] = s["code"]
                X = emb[torch.from_numpy(x)]
            else:
                gap = np.diff(np.concatenate([[-1], s["et"]])) - 1
                X = torch.cat([emb[torch.from_numpy(s["code"])], demb[torch.from_numpy(bucket(gap))]], -1)
            GI = X @ Wi.T + bi
            h = torch.zeros(H)
            hs = torch.zeros(len(X), H)
            for t in range(len(X)):
                gh = Wh @ h + bh
                r_ = torch.sigmoid(GI[t, :H] + gh[:H])
                z = torch.sigmoid(GI[t, H:2 * H] + gh[H:2 * H])
                nn_ = torch.tanh(GI[t, 2 * H:] + r_ * gh[2 * H:])
                h = torch.round(((1 - z) * nn_ + z * h) * 127).clamp(-127, 127) / 127
                hs[t] = h
            if m.kind == "tick":
                out.append(hs[torch.from_numpy(s["dt"])])
            else:
                e, n = dec_index(s)
                hd = torch.where(torch.from_numpy(e >= 0)[:, None], hs[torch.from_numpy(np.maximum(e, 0))], torch.zeros(H))
                out.append(torch.cat([hd, remb[torch.from_numpy(bucket(n))]], -1))
    return out


def evaluate(fam, lr, seed):
    torch = torch_mods()["torch"]
    S = ecg_data()
    m = load_model(fam, lr, seed)
    fit = [S[r] for r in DS1_FIT[:4]]  # INT8 readout calibration set
    ds2 = [S[r] for r in DS2]
    val = [S[r] for r in DS1_VAL]
    if fam == "DN4":
        LUT = dn4_int_tables(m)

        def feats(streams):
            rd, _, _, _ = skip_on(streams, LUT)
            return [torch.from_numpy(np.left_shift(r.reshape(len(r), -1), 4).astype(np.float32) / 65536.0) for r in rd]
        label = "integer DN4 (dn_unbuf_b16 arithmetic, skip-on == skip-off by oracle) + INT8 readout"
    elif fam == "GDN":
        feats = lambda streams: forward_feats(m, streams)  # noqa: E731
        label = "FP32 GDN head + INT8 readout"
    else:
        feats = lambda streams: int8_gru_feats(m, streams)  # noqa: E731
        label = "INT8 (W8A8 fake-quant) GRU + INT8 readout"
    calibrate_readout(m, feats(fit))
    out = {"family": fam, "lr": lr, "seed": seed, "deployed_path": label, "readout_int8_scales": [m.ro.qin, m.ro.qh]}
    for nm, streams in (("DS1_val", val), ("DS2", ds2)):
        P = predict(m, feats(streams), True)
        y = np.concatenate([s["dc"] for s in streams])
        out[nm] = metrics(np.concatenate(P), y)
        if nm == "DS2":
            out["DS2_per_record"] = {str(s["rec"]): {"pred": p.tolist(), "true": s["dc"].tolist()} for s, p in zip(streams, P)}
    if fam in ("DN4", "GDN"):
        Pf = predict(m, forward_feats(m, ds2), False)
        out["DS2_float_twin"] = metrics(np.concatenate(Pf), np.concatenate([s["dc"] for s in ds2]))
    jdump(out, f"{OUT}/runs/eval_{fam}_lr{lr:g}_s{seed}.json")
    print(fam, seed, "DS2 VEB", out["DS2"]["V"], "macroF1", out["DS2"]["macro_f1_NSVF"], flush=True)
    return out


# ---------------------------------------------------------------- energy ledger
def fam_costs(fam):
    """Per-op energies (J) and per-op busy times (s). Tags: extracted / characterized / modeled."""
    e_lut_dn = (K_TOP * 7 + K_TOP + DK * 16 + 5 + 3) * BIT_READ_J
    e_lut_gdn = (DK * 16 * 2 + 32) * BIT_READ_J
    e_timer = TIMER_CELLS * CELL_CYC_J
    e_wake = WAKE_CELLS * CELL_CYC_J + E_ICG_CYC
    ro_in = {"DN4": NQ * DK, "GDN": NQ * DK, "GRU_AA": 128}.get(fam, (int(fam.split("ED")[1]) + 8) if "ED" in fam else 0)
    e_ro = (ro_in * 64 + 64 * 4) * (I8_MAC_J + 8 * BIT_READ_J)
    if fam == "DN4":
        return {"e_event": DN_STEP_J + e_lut_dn, "e_tick_silent": DN_STEP_J, "e_read": DN_STEP_J, "t_step": T_STEP,
                "p_ret": P_RET, "p_on": DN_IDLE_ON_W, "e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake}
    if fam == "GDN":
        return {"e_event": GDN40_STEP_J + e_lut_gdn, "e_tick_silent": GDN40_STEP_J, "e_read": GDN40_STEP_J,
                "t_step": GDN40_STEP_CYC / F_HZ, "p_ret": SLICE_RET_W + GDN40_TILE_LEAK_W, "p_on": GDN_IDLE_ON_W,
                "e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake}
    h = 128 if fam == "GRU_AA" else int(fam.split("ED")[1])
    din = EMB if fam == "GRU_AA" else EMB + 8
    macs = 3 * h * (h + din) + 6 * h
    e_step = macs * (I8_MAC_J + 8 * BIT_READ_J) + din * 8 * BIT_READ_J + 4 * h * CELL_CYC_J * 200  # + gate LUTs (modeled)
    return {"e_event": e_step, "e_tick_silent": e_step, "e_read": 0.0, "t_step": macs / 64 / F_HZ, "p_ret": h * RET_W_PER_BYTE,
            "p_on": None, "e_ro": e_ro, "e_timer": e_timer, "e_wake": e_wake, "macs_per_step": macs}


def stream_energy(fam, mode, s, policy="CG_RET"):
    c = fam_costs(fam)
    T, nev, ndec = s["n"], len(s["et"]), len(s["dt"])
    tick = 1.0 / FS
    enc = T * ENC_CELLS * CELL_CYC_J
    if mode == "always":   # every tick stepped (silent ticks with the silent token)
        n_steps = T
        e_dyn = nev * c["e_event"] + (T - nev) * c["e_tick_silent"]
        extra = 0.0
    else:                  # event-driven / skip-on: wake only on events and decision reads
        n_steps = nev
        e_dyn = nev * c["e_event"]
        dec_silent = int((~np.isin(s["dt"], s["et"])).sum())
        extra = T * c["e_timer"] + (nev + dec_silent) * c["e_wake"]
    e_read = ndec * (NQ * c["e_read"] + c["e_ro"])
    busy = n_steps * c["t_step"] + ndec * NQ * (c["t_step"] if c["e_read"] else 0)
    idle_s = max(T * tick - busy, 0.0)
    p_idle = c["p_ret"] if policy == "CG_RET" else (c["p_on"] + SLICE_RET_W)  # p_on from *_idle.rpt already includes tile leakage
    return {"J": e_dyn + e_read + extra + enc + idle_s * p_idle, "dyn": e_dyn, "reads": e_read, "timer_wake": extra, "encoder": enc,
            "idle": idle_s * p_idle, "hours": T * tick / 3600, "busy_s": busy}


def boot_ratio(num, den, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def f1_rec(perrec, recs, c=2):
    """VEB F1 from per-record (pred,true) pooled over a list of records (record-block bootstrap unit)."""
    p = np.concatenate([np.array(perrec[str(r)]["pred"]) for r in recs])
    y = np.concatenate([np.array(perrec[str(r)]["true"]) for r in recs])
    return f1_of(p, y, c)["f1"]


def chosen_lr(fam):
    r = {lr: jload(f"{OUT}/runs/train_{fam}_lr{lr:g}_s0.json")["best_val_veb_f1"] for lr in LRS
         if os.path.exists(f"{OUT}/runs/train_{fam}_lr{lr:g}_s0.json")}
    return (max(r, key=lambda k: (r[k], -k)) if r else None), r


def ledger():
    S = ecg_data()
    ds2 = [S[r] for r in DS2]
    recs = [str(r) for r in DS2]
    fams = [f for f in FAMILIES if chosen_lr(f)[1] and all(os.path.exists(f"{OUT}/runs/eval_{f}_lr{chosen_lr(f)[0]:g}_s{s}.json") for s in SEEDS)]
    E = {f: {sd: jload(f"{OUT}/runs/eval_{f}_lr{chosen_lr(f)[0]:g}_s{sd}.json") for sd in SEEDS} for f in fams}
    # ---- accuracy
    acc = {}
    for f in fams:
        V = [E[f][s]["DS2"]["V"] for s in SEEDS]
        acc[f] = {"lr": chosen_lr(f)[0], "lr_search_val_veb_f1": {str(k): v for k, v in chosen_lr(f)[1].items()},
                  "veb_f1": [v["f1"] for v in V], "veb_se": [v["se"] for v in V], "veb_ppv": [v["ppv"] for v in V],
                  "sveb_f1": [E[f][s]["DS2"]["S"]["f1"] for s in SEEDS], "macro_f1_NSVF": [E[f][s]["DS2"]["macro_f1_NSVF"] for s in SEEDS],
                  "confusion_by_seed": [E[f][s]["DS2"]["confusion_true_rows_NSVF"] for s in SEEDS]}
        for k in ("veb_f1", "veb_se", "veb_ppv", "sveb_f1", "macro_f1_NSVF"):
            acc[f][k + "_mean"] = float(np.mean(acc[f][k]))
    comps = [f for f in fams if f != "DN4"]
    best = max(comps, key=lambda f: acc[f]["veb_f1_mean"]) if comps else None
    rng = np.random.default_rng(0)
    bidx = rng.integers(0, len(recs), (2000, len(recs)))

    def seedavg_f1(f, rs):
        return float(np.mean([f1_rec(E[f][s]["DS2_per_record"], rs) for s in SEEDS]))
    gate_acc = {}
    if best and "DN4" in fams:
        d = acc["DN4"]["veb_f1_mean"] - acc[best]["veb_f1_mean"]
        bd = np.array([seedavg_f1("DN4", [recs[i] for i in ix]) - seedavg_f1(best, [recs[i] for i in ix]) for ix in bidx])
        gate_acc = {"best_comparator": best, "dn4_minus_best_veb_f1_pp": 100 * d,
                    "paired_record_block_95ci_pp": [100 * float(np.percentile(bd, 2.5)), 100 * float(np.percentile(bd, 97.5))],
                    "within_2pp": bool(d >= -0.02), "dn4_veb_se_mean": acc["DN4"]["veb_se_mean"], "dn4_veb_ppv_mean": acc["DN4"]["veb_ppv_mean"],
                    "floor_se_ok": bool(acc["DN4"]["veb_se_mean"] >= 0.78), "floor_ppv_ok": bool(acc["DN4"]["veb_ppv_mean"] >= 0.82),
                    "floor_all_seeds_se": [bool(x >= 0.78) for x in acc["DN4"]["veb_se"]], "floor_all_seeds_ppv": [bool(x >= 0.82) for x in acc["DN4"]["veb_ppv"]]}
        gate_acc["pass"] = gate_acc["within_2pp"] and gate_acc["floor_se_ok"] and gate_acc["floor_ppv_ok"]
    # ---- energy per record (identical across seeds: cost depends on the stream, not the weights)
    rows = {"DN4_skip_on": ("DN4", "event"), "DN4_skip_off": ("DN4", "always"), "GDN40_always": ("GDN", "always"),
            "GDN40_event": ("GDN", "event"), "GRU_AA_int8": ("GRU_AA", "always")}
    for f in fams:
        if f.startswith("GRU_ED"):
            rows[f + "_int8_event"] = (f, "event")
    ER = {}
    for nm, (f, mode) in rows.items():
        if f not in fams:
            continue
        for pol in ("CG_RET", "ALWAYS_ON"):
            if pol == "ALWAYS_ON" and f.startswith("GRU"):
                continue
            per = [stream_energy(f, mode, s, pol) for s in ds2]
            corr = np.array([np.mean([np.sum(np.array(E[f][sd]["DS2_per_record"][r]["pred"]) == np.array(E[f][sd]["DS2_per_record"][r]["true"]))
                                      for sd in SEEDS]) for r in recs])
            J = np.array([p["J"] for p in per])
            hrs = sum(p["hours"] for p in per)
            ER[f"{nm}|{pol}"] = {"family": f, "mode": mode, "policy": pol, "J_total": float(J.sum()), "hours": hrs,
                                  "J_per_hour": float(J.sum() / hrs), "correct_mean_over_seeds": float(corr.sum()),
                                  "J_per_correct": float(J.sum() / corr.sum()),
                                  "terms_J": {k: float(sum(p[k] for p in per)) for k in ("dyn", "reads", "timer_wake", "encoder", "idle")},
                                  "per_record_J": J.tolist(), "per_record_correct": corr.tolist()}
    cost = {f: fam_costs(f) for f in fams}

    def ratio(a, b):
        A, B = ER[a], ER[b]
        jc = (B["J_total"] / B["correct_mean_over_seeds"]) / (A["J_total"] / A["correct_mean_over_seeds"])
        num = np.array(B["per_record_J"]) * np.array(A["per_record_correct"])
        rng2 = np.random.default_rng(1)
        ix = rng2.integers(0, len(recs), (10000, len(recs)))
        bj = np.array(B["per_record_J"])[ix].sum(1) / np.array(B["per_record_correct"])[ix].sum(1)
        aj = np.array(A["per_record_J"])[ix].sum(1) / np.array(A["per_record_correct"])[ix].sum(1)
        r_ = bj / aj
        del num
        return {"J_per_correct_x": float(jc), "J_per_hour_x": B["J_per_hour"] / A["J_per_hour"],
                "record_block_95ci_J_per_correct_x": [float(np.percentile(r_, 2.5)), float(np.percentile(r_, 97.5))]}

    R = {}
    on = "DN4_skip_on|CG_RET"
    if on in ER:
        R["skip_on_vs_skip_off"] = ratio(on, "DN4_skip_off|CG_RET") | {"target_x": 2.5}
        if "GDN40_always|CG_RET" in ER:
            R["skip_on_vs_GDN40_always"] = ratio(on, "GDN40_always|CG_RET") | {"target_x": 5.0}
        ed = [k for k in ER if k.endswith("|CG_RET") and ER[k]["mode"] == "event" and ER[k]["family"] != "DN4"]
        R["vs_event_driven_each"] = {k.split("|")[0]: ratio(on, k) | {"veb_f1_mean": acc[ER[k]["family"]]["veb_f1_mean"]} for k in ed}
        qual = [k for k in ed if acc[ER[k]["family"]]["veb_f1_mean"] >= acc["DN4"]["veb_f1_mean"] - 0.02]
        pick = min(qual, key=lambda k: ER[k]["J_per_correct"]) if qual else (max(ed, key=lambda k: acc[ER[k]["family"]]["veb_f1_mean"]) if ed else None)
        if pick:
            R["vs_competitive_event_driven"] = ratio(on, pick) | {"target_x": 2.0, "competitor": pick.split("|")[0],
                                                                  "competitor_quality_qualified": bool(pick in qual),
                                                                  "qualification": "competitor DS2 VEB F1 (seed mean) >= DN4 - 2.0 pp; lowest J/correct among qualified"}
        R["ALWAYS_ON_rows"] = {k: {"J_per_hour": v["J_per_hour"], "J_per_correct": v["J_per_correct"]} for k, v in ER.items() if k.endswith("ALWAYS_ON")}
        if "DN4_skip_on|ALWAYS_ON" in ER:
            R["skip_on_vs_skip_off_ALWAYS_ON"] = ratio("DN4_skip_on|ALWAYS_ON", "DN4_skip_off|ALWAYS_ON")
    for k, g in R.items():
        if isinstance(g, dict) and "target_x" in g:
            g["pass_point"] = g["J_per_correct_x"] >= g["target_x"]
            g["pass_lower95"] = g["record_block_95ci_J_per_correct_x"][0] >= g["target_x"]
    # ---- deadline at recorded peak burst
    dl = {}
    for f in fams:
        c = cost[f]
        worst = c["t_step"] * (1 + (NQ if c["e_read"] else 0))
        dl[f] = {"worst_tick_busy_us": worst * 1e6, "tick_us": 1e6 / FS, "misses": int(worst > 1.0 / FS)}
    out = {"accuracy": acc, "gate_accuracy": gate_acc, "energy_rows": ER, "ratios": R, "deadline": dl,
           "per_op_costs": {f: {k: v for k, v in c.items()} for f, c in cost.items()},
           "pricing": {"dn_step": "extracted+characterized (v2 P64 head-step)", "gdn40_step": "extracted+characterized (v2 P64)",
                       "retention": "characterized slices + extracted tile leakage, CG_RET", "always_on_idle": "extracted *_idle.rpt",
                       "int8_mac": "M5A post-placement VCD (rtl_xrac/rpt_i8/system_i8.json), modeled transfer",
                       "lut/weight/state bit read": "characterized per-bit read (v2 ledger weight_fetch)",
                       "timer/wake/encoder": f"modeled: {TIMER_CELLS}/{WAKE_CELLS}/{ENC_CELLS} cells x routed DN per-cell-cycle energy "
                                             f"{CELL_CYC_J * 1e15:.2f} fJ (+1 ICG cycle per wake)",
                       "decision reads": "each fixed-query read priced as one full head step (conservative)",
                       "gru_step_time": "MACs / 64 lanes at 25 MHz (modeled)"}}
    jdump(out, f"{OUT}/energy_ledger.json")
    print(json.dumps({"gate_accuracy": gate_acc, "ratios": {k: (v.get("J_per_correct_x"), v.get("record_block_95ci_J_per_correct_x")) for k, v in R.items() if isinstance(v, dict) and "J_per_correct_x" in v}}, indent=1))
    return out


def _ecg_stage0_verdict(ds2_med_silent, ceil_gate_x):
    return "KILL" if (ds2_med_silent < ECG_SILENT_MIN or ceil_gate_x < ECG_CEIL_MIN) else "PASS"


def _casas_stage0_status(med_silent, p10_silent, ceil_opt_x, md5_ok, raw_status):
    internal = "KILL" if (med_silent < CASAS_MED_MIN or p10_silent < CASAS_P10_MIN or ceil_opt_x < CASAS_CEIL_MIN or not md5_ok) else "PASS"
    raw_ok = raw_status == "verified"
    eff = "KILL" if internal == "KILL" else ("PASS" if raw_ok else "PASS_INTERNAL_UNVERIFIED")
    return {"internal_screen": internal, "raw_release_crosscheck": raw_status, "training_authorized": bool(internal == "PASS" and raw_ok),
            "effective_verdict": eff}


def _audit_sensitivities(st0, L):
    """Post-audit sensitivity analyses recomputed deterministically from saved T1-A JSONs (zero VM compute)."""
    sens = {}
    # 1. Leave-record-202-out sensitivity (PhysioNet records 201 and 202 share one subject; 201 in DS1-fit, 202 in DS2)
    recs_no202 = [str(r) for r in DS2 if r != 202]
    l202 = {}
    for f in FAMILIES:
        lr = chosen_lr(f)[0]
        if lr is None:
            continue
        eps = [f"{OUT}/runs/eval_{f}_lr{lr:g}_s{sd}.json" for sd in SEEDS]
        if not all(os.path.exists(p) for p in eps):
            continue
        f1s = [f1_rec(jload(p)["DS2_per_record"], recs_no202) for p in eps]
        l202[f] = {"veb_f1_by_seed": f1s, "veb_f1_mean": float(np.mean(f1s))}
    if "DN4" in l202 and "GRU_ED64" in l202:
        l202["dn4_minus_GRU_ED64_pp"] = 100.0 * (l202["DN4"]["veb_f1_mean"] - l202["GRU_ED64"]["veb_f1_mean"])
    sens["leave_202_out"] = l202

    # 2. Silent-tick pricing sensitivity for DN4 skip-on vs skip-off
    if L and "DN4_skip_on|CG_RET" in L["energy_rows"] and "DN4_skip_off|CG_RET" in L["energy_rows"]:
        on_r = L["energy_rows"]["DN4_skip_on|CG_RET"]
        off_r = L["energy_rows"]["DN4_skip_off|CG_RET"]
        dn_c = L["per_op_costs"]["DN4"]
        n_ticks = sum(st0["ecg"]["ds2_per_record"][str(r)]["n_ticks"] for r in DS2) if "ds2_per_record" in st0["ecg"] else 14300000
        n_ev = int(round(on_r["terms_J"]["dyn"] / dn_c["e_event"]))
        n_sil = n_ticks - n_ev
        # Fixed terms in skip-off (excluding silent ticks): event dyn + reads + encoder + baseline idle
        e_off_base = on_r["terms_J"]["dyn"] + off_r["terms_J"]["reads"] + off_r["terms_J"]["encoder"] + off_r["terms_J"]["idle"]
        # Solve (e_off_base + n_sil * e_sil) / on_r["J_total"] = 2.5
        e_sil_breakeven_nJ = ((2.5 * on_r["J_total"] - e_off_base) / n_sil) * 1e9
        e_off_wake = e_off_base + n_sil * dn_c["e_wake"]
        sweep = st0["ecg"]["sweep"]
        sens["silent_tick_sensitivity"] = {
            "n_ticks_ds2": int(n_ticks), "n_events_ds2": int(n_ev), "n_silent_ticks_ds2": int(n_sil),
            "shipped_silent_tick_price_nJ": dn_c["e_tick_silent"] * 1e9,
            "shipped_ratio_x": off_r["J_total"] / on_r["J_total"],
            "breakeven_2p5x_silent_tick_nJ": float(e_sil_breakeven_nJ),
            "wake_priced_silent_tick_ratio_x": float(e_off_wake / on_r["J_total"]),
            "delta5_ceiling_x": float(sweep["5"]["ds2_ceiling_with_decisions_x"]),
            "delta64_ceiling_x": float(sweep["64"]["ds2_ceiling_with_decisions_x"]),
        }

        # 3. GRU-ED32 repricing sensitivity (adding M5A 16-lane / 64-lane tile leakage and 2x dynamic overhead)
        ed32 = L["energy_rows"]["GRU_ED32_int8_event|CG_RET"]
        hrs_s = ed32["hours"] * 3600.0
        p_i8_16_leak = 1.294e-6  # rtl_xrac/rpt_i8/system_i8.json P_leak_W (16-lane INT8 MAC tile)
        j_dn_corr = on_r["J_per_correct"]
        c_ed32 = ed32["correct_mean_over_seeds"]
        e_ed32_base = ed32["J_total"]
        e_ed32_l16 = e_ed32_base + p_i8_16_leak * hrs_s
        e_ed32_dyn2 = e_ed32_base + ed32["terms_J"]["dyn"] + ed32["terms_J"]["reads"]
        e_ed32_both64 = e_ed32_base + 4.0 * p_i8_16_leak * hrs_s + ed32["terms_J"]["dyn"] + ed32["terms_J"]["reads"]
        j_tie_total = j_dn_corr * c_ed32
        extra_to_tie_J = j_tie_total - e_ed32_base
        sens["gru_ed32_pricing_sensitivity"] = {
            "baseline_ratio_x": float((e_ed32_base / c_ed32) / j_dn_corr),
            "plus_16lane_tile_leak_ratio_x": float((e_ed32_l16 / c_ed32) / j_dn_corr),
            "plus_2x_dynamic_ratio_x": float((e_ed32_dyn2 / c_ed32) / j_dn_corr),
            "plus_64lane_leak_and_2x_dynamic_ratio_x": float((e_ed32_both64 / c_ed32) / j_dn_corr),
            "extra_energy_to_tie_dn4_J": float(extra_to_tie_J),
            "extra_energy_per_event_to_tie_dn4_uJ": float(extra_to_tie_J / n_ev * 1e6),
            "extra_continuous_power_to_tie_dn4_uW": float(extra_to_tie_J / hrs_s * 1e6),
        }

        # 4. ALWAYS_ON corrected without double-counting DN_TILE_LEAK_W (already inside dn_idle.rpt total)
        aon_on = L["energy_rows"]["DN4_skip_on|ALWAYS_ON"]
        aon_off = L["energy_rows"]["DN4_skip_off|ALWAYS_ON"]
        idle_s_on = aon_on["terms_J"]["idle"] / (DN_IDLE_ON_W + P_RET)
        idle_s_off = aon_off["terms_J"]["idle"] / (DN_IDLE_ON_W + P_RET)
        j_aon_on_fix = aon_on["J_total"] - idle_s_on * DN_TILE_LEAK_W
        j_aon_off_fix = aon_off["J_total"] - idle_s_off * DN_TILE_LEAK_W
        sens["always_on_corrected_leakage"] = {
            "dn4_skip_on_J_per_hour": float(j_aon_on_fix / aon_on["hours"]),
            "dn4_skip_off_J_per_hour": float(j_aon_off_fix / aon_off["hours"]),
            "skip_on_vs_skip_off_x": float(j_aon_off_fix / j_aon_on_fix),
            "note": "removes DN_TILE_LEAK_W double-count (already inside dn_idle.rpt total); ratio unchanged to 4 decimals",
        }
    return sens


def summary():
    st0 = jload(f"{OUT}/stage0_pregate.json")
    orc = {sd: jload(f"{OUT}/oracle_check_s{sd}.json") for sd in SEEDS if os.path.exists(f"{OUT}/oracle_check_s{sd}.json")}
    od = jload(f"{OUT}/oracle_directed.json") if os.path.exists(f"{OUT}/oracle_directed.json") else None
    L = jload(f"{OUT}/energy_ledger.json") if os.path.exists(f"{OUT}/energy_ledger.json") else None
    oracle_pass = bool(orc) and all(o["totals"]["pass"] for o in orc.values()) and len(orc) == len(SEEDS) and bool(od and od["pass"])
    a = st0["casas"]["homes"]["aruba"]["gate_stats"]
    casas_st = _casas_stage0_status(a["train_median_silent"], a["train_p10_silent"], a["ceiling_optimistic_x"],
                                    st0["casas"]["meta"]["integrity"]["md5_ok"], st0["casas"]["gate"]["raw_release_crosscheck"])
    G = {"stage0_ecg": st0["ecg"]["gate"]["verdict"],
         "stage0_casas": casas_st["effective_verdict"],
         "stage0_casas_detail": casas_st,
         "casas_raw_crosscheck": st0["casas"]["gate"]["raw_release_crosscheck"],
         "step1_oracle_bit_exact": oracle_pass,
         "step1_scope": "extended B16 software tile only (di=17 absent from frozen M10b RTL; no wake controller synthesized)",
         "oracle_totals": {str(k): v["totals"] for k, v in orc.items()}}
    if L:
        G["step2_accuracy"] = L["gate_accuracy"]
        G["step3_energy"] = {k: {kk: v[kk] for kk in ("J_per_correct_x", "record_block_95ci_J_per_correct_x", "target_x", "pass_point", "pass_lower95", "competitor", "competitor_quality_qualified") if kk in v}
                             for k, v in L["ratios"].items() if isinstance(v, dict) and "target_x" in v}
        G["step3_physical_gate"] = "UNMEASURED (trace-driven modeled ledger; ECG hardware not synthesized)"
        G["deadline_misses_modeled"] = {k: v["misses"] for k, v in L["deadline"].items()}
        G["audit_sensitivities"] = _audit_sensitivities(st0, L)
    jdump({"milestone": "T1-A continuous-stream idle skipping (MIT-BIH primary)", "gates": G}, f"{OUT}/summary.json")
    print(json.dumps(G, indent=1))


def _check_required_inventory(out_dir):
    req = [f"{out_dir}/stage0_pregate.json", f"{out_dir}/oracle_directed.json", f"{out_dir}/energy_ledger.json",
           f"{out_dir}/summary.json", f"{out_dir}/selftest.json", f"{out_dir}/selftest_report.json"]
    req += [f"{out_dir}/oracle_check_s{sd}.json" for sd in SEEDS]
    missing = [p for p in req if not os.path.exists(p)]
    tr = sorted(glob.glob(f"{out_dir}/runs/train_*.json"))
    ev = sorted(glob.glob(f"{out_dir}/runs/eval_*.json"))
    if len(tr) != 24:
        missing.append(f"expected 24 train_*.json, found {len(tr)}")
    if len(ev) != 18:
        missing.append(f"expected 18 eval_*.json, found {len(ev)}")
    return missing


def _reconcile_summary(S, st0, orc_map, od, L):
    errs = []
    e = st0["ecg"]["gate"]
    rec_e = _ecg_stage0_verdict(e["ds2_median_silent_frac"], e["ceiling"]["with_decisions"]["gate_x"])
    if rec_e != e["verdict"] or S.get("stage0_ecg") != rec_e:
        errs.append("ECG stage0 verdict mismatch")
    a = st0["casas"]["homes"]["aruba"]["gate_stats"]
    cs = _casas_stage0_status(a["train_median_silent"], a["train_p10_silent"], a["ceiling_optimistic_x"],
                              st0["casas"]["meta"]["integrity"]["md5_ok"], st0["casas"]["gate"]["raw_release_crosscheck"])
    if cs["internal_screen"] != st0["casas"]["gate"]["verdict"]:
        errs.append("CASAS internal verdict mismatch")
    if S.get("stage0_casas") != cs["effective_verdict"]:
        errs.append("summary stage0_casas mismatch")
    if sorted(orc_map) != list(SEEDS):
        errs.append(f"missing oracle seeds: got {sorted(orc_map)}")
    for sd, o in orc_map.items():
        t = o["totals"]
        if t["pass"] != (t["read_mismatch"] == 0 and t["digest_mismatch"] == 0 and t["end_mismatch"] == 0):
            errs.append(f"oracle s{sd} pass flag inconsistent")
        if S.get("oracle_totals", {}).get(str(sd)) != t:
            errs.append(f"summary oracle_totals s{sd} mismatch")
    exp_orc = len(orc_map) == len(SEEDS) and all(o["totals"]["pass"] for o in orc_map.values()) and bool(od and od.get("pass"))
    if S.get("step1_oracle_bit_exact") != exp_orc:
        errs.append("summary step1_oracle_bit_exact mismatch")
    if S.get("step2_accuracy") != L["gate_accuracy"]:
        errs.append("summary step2_accuracy mismatch")
    for k, v in L["ratios"].items():
        if isinstance(v, dict) and "target_x" in v:
            sv = S.get("step3_energy", {}).get(k, {})
            for kk in ("J_per_correct_x", "target_x", "pass_point", "pass_lower95"):
                if sv.get(kk) != v.get(kk):
                    errs.append(f"summary step3_energy[{k}].{kk} mismatch")
    exp_dl = {k: v["misses"] for k, v in L["deadline"].items()}
    if S.get("deadline_misses_modeled") != exp_dl:
        errs.append("summary deadline_misses_modeled mismatch")
    return errs


def self_test_report():
    bad = []
    bad.extend(_check_required_inventory(OUT))
    S = jload(f"{OUT}/summary.json")["gates"]
    st0 = jload(f"{OUT}/stage0_pregate.json")
    orc_map = {sd: jload(f"{OUT}/oracle_check_s{sd}.json") for sd in SEEDS if os.path.exists(f"{OUT}/oracle_check_s{sd}.json")}
    od = jload(f"{OUT}/oracle_directed.json") if os.path.exists(f"{OUT}/oracle_directed.json") else None
    L = jload(f"{OUT}/energy_ledger.json")
    bad.extend(_reconcile_summary(S, st0, orc_map, od, L))
    # negative regressions: gate helpers, reconciliation, and hygiene must reject planted failures
    neg = {}
    neg["ecg_low_silence_kills"] = _ecg_stage0_verdict(0.50, 10.0) == "KILL"
    neg["ecg_low_ceiling_kills"] = _ecg_stage0_verdict(0.95, 2.0) == "KILL"
    neg["casas_unverified_blocks_training"] = not _casas_stage0_status(0.99, 0.98, 3.0, True, "unverified")["training_authorized"]
    neg["missing_oracle_seed_rejected"] = bool(_reconcile_summary(S, st0, {k: v for k, v in orc_map.items() if k != 2}, od, L))
    S_corrupt = dict(S, step2_accuracy=dict(S["step2_accuracy"], pass_corrupt=True, **{"pass": True}))
    neg["corrupted_summary_gate_rejected"] = bool(_reconcile_summary(S_corrupt, st0, orc_map, od, L))
    neg["hidden_appledouble_rejected"] = _is_forbidden_path(f"{OUT}/._hidden.json")
    # planted idle-constant drift check (uses full tile oracle when torch is installed; pure-numpy closed-form check otherwise)
    try:
        LUT = {"ki": np.tile(np.arange(K_TOP), (NCODE, 1)), "ks": np.ones((NCODE, K_TOP), np.int64), "v": np.full((NCODE, DK), 1 << 15),
               "di": np.zeros(NCODE, np.int64), "bj": np.zeros(NCODE, np.int64), "qi": np.tile(np.arange(K_TOP), (NQ, 1)), "qs": np.ones((NQ, K_TOP), np.int64)}
        s = {"rec": "neg", "n": 3000, "et": np.array([5, 6, 7, 1500]), "code": np.array([1, 2, 3, 4]), "dt": np.array([100, 1600, 2999])}
        r_ok, _, _, _ = skip_on([s], LUT)
        global DLAM_IDLE
        keep = DLAM_IDLE
        DLAM_IDLE = -127
        qq = qmod()
        qq.LOG2A[IDLE_DI] = DLAM_IDLE
        o = dense_tile_oracle((s, LUT, 0, []))
        qq.LOG2A[IDLE_DI] = keep
        DLAM_IDLE = keep
        neg["planted_idle_drift_detected"] = bool((r_ok[0][:, 0] != o["y_dec"]).any())
        o2 = dense_tile_oracle((s, LUT, 0, []))
        neg["unplanted_matches"] = bool((r_ok[0][:, 0] == o2["y_dec"]).all())
        neg["drift_check_mode"] = "full_tile_oracle"
    except ModuleNotFoundError:
        lam_skip = max(0 - (1000 << 7), -1 << 31)
        lam_dense_ok = 0
        lam_dense_drift = 0
        for _ in range(1000):
            lam_dense_ok = max(lam_dense_ok - 128, -1 << 31)
            lam_dense_drift = max(lam_dense_drift - 127, -1 << 31)
        neg["planted_idle_drift_detected"] = bool(lam_skip != lam_dense_drift)
        neg["unplanted_matches"] = bool(lam_skip == lam_dense_ok)
        neg["drift_check_mode"] = "scalar_numpy_no_torch"
    for k, v in neg.items():
        if isinstance(v, bool) and not v:
            bad.append(f"negative regression failed: {k}")
    for p in _files():
        if _is_forbidden_path(p):
            bad.append(f"forbidden artifact {p}")
        if os.path.getsize(p) > 25 << 20:
            bad.append(f"oversize {p}")
        if p.endswith((".json", ".md", ".txt", ".log", ".py")) and LEAK.search(open(p, errors="ignore").read()):
            bad.append(f"home-path leak {p}")
        if p.endswith(".json") and "/provenance/" not in p:
            j = jload(p)
            sh = j.get("tool_sha256") if isinstance(j, dict) else None
            prov = f"{OUT}/provenance/bench_t1a_continuous_idle_skip.{sh[:12]}.py" if sh else ""
            if not sh:
                bad.append(f"missing tool_sha256 {p}")
            elif not os.path.exists(prov) or sha256_file(prov) != sh:
                bad.append(f"provenance SHA-256 mismatch for {sh[:12]} stamped in {p}")
    jdump({"ok": not bad, "problems": bad, "negative_regressions": neg, "summary_gates_seen": list(S)}, f"{OUT}/selftest_report.json")
    print("SELF-TEST-REPORT", "OK" if not bad else bad)
    if bad:
        raise SystemExit(1)


def pipeline(slots=3, threads=3):
    """Job scheduler: per family lr pilots (seed 0) -> pick lr on DS1-val -> seeds 1,2 -> deployed evals; then the
    DN4 oracle per seed, the directed oracle, the ledger and the report. Each job = this tool as a subprocess."""
    import subprocess
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    logd = os.path.expanduser("~/t1a_logs")
    os.makedirs(logd, exist_ok=True)
    env = dict(os.environ, T1A_THREADS=str(threads))

    def run(args, tag):
        with open(f"{logd}/{tag}.log", "w") as f:
            rc = subprocess.call([sys.executable, TOOL] + args, stdout=f, stderr=subprocess.STDOUT, env=env)
        return tag, rc

    order = ["GRU_AA", "DN4", "GDN", "GRU_ED128", "GRU_ED64", "GRU_ED32"]
    have = lambda f, lr, sd: os.path.exists(f"{OUT}/runs/train_{f}_lr{lr:g}_s{sd}.json")  # noqa: E731
    queue = [(["--train", "--family", f, "--lr", str(lr), "--seed", "0"], f"train_{f}_lr{lr:g}_s0") for f in order for lr in LRS
             if not have(f, lr, 0)]
    pending, fails, flags = {}, [], set()
    with ThreadPoolExecutor(slots) as ex:
        while True:
            for f in order:
                if f"seeds_{f}" not in flags and all(have(f, lr, 0) for lr in LRS):
                    flags.add(f"seeds_{f}")
                    lr = chosen_lr(f)[0]
                    queue[0:0] = [(["--train", "--family", f, "--lr", str(lr), "--seed", str(sd)], f"train_{f}_lr{lr:g}_s{sd}")
                                  for sd in SEEDS if not have(f, lr, sd)]
                if f"seeds_{f}" in flags:
                    lr = chosen_lr(f)[0]
                    for sd in SEEDS:
                        if have(f, lr, sd) and f"eval_{f}_{sd}" not in flags:
                            flags.add(f"eval_{f}_{sd}")
                            if not os.path.exists(f"{OUT}/runs/eval_{f}_lr{lr:g}_s{sd}.json"):
                                queue.append((["--eval", "--family", f, "--lr", str(lr), "--seed", str(sd)], f"eval_{f}_s{sd}"))
            while queue and len(pending) < slots:
                a, tag = queue.pop(0)
                pending[ex.submit(run, a, tag)] = tag
            if not pending:
                break
            fin, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fu in fin:
                tag, rc = fu.result()
                del pending[fu]
                if rc:
                    fails.append(tag)
                print(time.strftime("%H:%M:%S"), tag, "rc", rc, flush=True)
    print("TRAIN+EVAL DONE; failures:", fails, flush=True)
    lr = chosen_lr("DN4")[0]
    for sd in SEEDS:
        print(run(["--oracle", "--seed", str(sd), "--lr", str(lr)], f"oracle_s{sd}"), flush=True)
    print(run(["--oracle-directed"], "oracle_directed"), flush=True)
    print(run(["--ledger"], "ledger"), run(["--report"], "report"), flush=True)


# ============================================================================ hygiene / manifest
LEAK = re.compile(r"/(Users|home|root|content)/")


def _is_forbidden_path(p):
    bn = os.path.basename(p)
    return bn.startswith("._") or bn == ".DS_Store" or p.endswith((".pt", ".npz", ".npy", ".pkl", ".zip", ".dat"))


def _files():
    top_man = os.path.normpath(os.path.join(OUT, "manifest.json"))
    out = []
    for root, _, fns in os.walk(OUT):
        for fn in fns:
            p = os.path.normpath(os.path.join(root, fn))
            if p != top_man:
                out.append(p)
    return sorted(out)


def manifest():
    import shutil
    os.makedirs(f"{OUT}/provenance", exist_ok=True)
    shutil.copyfile(TOOL, f"{OUT}/provenance/{os.path.basename(TOOL)}")
    sh = tool_sha()
    shutil.copyfile(TOOL, f"{OUT}/provenance/bench_t1a_continuous_idle_skip.{sh[:12]}.py")
    man = {"tool": {"path": TOOL, "sha256": sh},
           "files": {p: {"sha256": sha256_file(p), "bytes": os.path.getsize(p)} for p in _files()},
           "checkpoints": {}, "checkpoint_bytes_committed": False, "raw_data_committed": False}
    jdump(man, f"{OUT}/manifest.json")
    print(f"MANIFEST WRITTEN: {len(man['files'])} files")


def verify_manifest():
    man_path = f"{OUT}/manifest.json"
    man = jload(man_path)
    bad = []
    if tool_sha() != man["tool"]["sha256"]:
        bad.append("TOOL MISMATCH")
    if sha256_file(f"{OUT}/provenance/{os.path.basename(TOOL)}") != man["tool"]["sha256"]:
        bad.append("PROVENANCE COPY MISMATCH")
    bad.extend(_check_required_inventory(OUT))
    if LEAK.search(open(man_path, errors="ignore").read()):
        bad.append(f"home-path leak {man_path}")
    disk = _files()
    if disk != sorted(man["files"]):
        bad.append(f"FILE SET MISMATCH extra={set(disk) - set(man['files'])} missing={set(man['files']) - set(disk)}")
    for p, m in man["files"].items():
        if not os.path.exists(p) or os.path.getsize(p) != m["bytes"] or sha256_file(p) != m["sha256"]:
            bad.append(f"HASH/SIZE MISMATCH {p}")
    for p in disk:
        if _is_forbidden_path(p):
            bad.append(f"forbidden artifact {p}")
        if p.endswith((".json", ".md", ".txt", ".log", ".py")) and LEAK.search(open(p, errors="ignore").read()):
            bad.append(f"home-path leak {p}")
        if p.endswith(".json") and "/provenance/" not in p:
            j = jload(p)
            sh = j.get("tool_sha256") if isinstance(j, dict) else None
            prov = f"{OUT}/provenance/bench_t1a_continuous_idle_skip.{sh[:12]}.py" if sh else ""
            if not sh:
                bad.append(f"no tool_sha256 stamp {p}")
            elif not os.path.exists(prov) or sha256_file(prov) != sh:
                bad.append(f"provenance SHA-256 mismatch for {sh[:12]} stamped in {p}")
    if man["checkpoint_bytes_committed"]:
        bad.append("checkpoint bytes flagged")
    if bad:
        print("FAIL:", bad)
        raise SystemExit(1)
    print(f"MANIFEST VERIFIED OK: tool + {len(man['files'])} files match SHA-256 & byte size; full provenance verified; 0 forbidden/hidden; 0 home-path leaks")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage0", choices=("ecg", "casas", "all"))
    for f in ("self-test", "pipeline", "prep", "train", "eval", "oracle", "oracle-directed", "ledger", "report", "self-test-report", "manifest",
              "verify-manifest"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.stage0:
        stage0(a.stage0)
    if a.train or a.eval or a.oracle or a.prep or a.oracle_directed or a.ledger or a.pipeline:
        st = jload(f"{OUT}/stage0_pregate.json")
        if st.get("ecg", {}).get("gate", {}).get("verdict") != "PASS":
            print("REFUSED: ECG Stage-0 verdict is not PASS")
            raise SystemExit(3)
    if a.pipeline:
        pipeline()
    if a.prep:
        S = ecg_data()
        print({r: (S[r]["n"], len(S[r]["et"]), len(S[r]["dt"])) for r in S})
    if a.oracle_directed:
        r = oracle_directed()
        jdump(r, f"{OUT}/oracle_directed.json")
        print(json.dumps(r, indent=1))
    if a.train:
        train(a.family, a.lr, a.seed)
    if a.eval:
        evaluate(a.family, a.lr if a.lr else chosen_lr(a.family)[0], a.seed)
    if a.oracle:
        lr = a.lr if a.lr else chosen_lr("DN4")[0]
        r = oracle_check(a.seed, lr, a.workers)
        jdump(r, f"{OUT}/oracle_check_s{a.seed}.json")
        print(json.dumps(r["totals"]))
    if a.ledger:
        ledger()
    if a.report:
        summary()
    if a.self_test_report:
        self_test_report()
    if a.manifest:
        manifest()
    if a.verify_manifest:
        verify_manifest()


if __name__ == "__main__":
    sys.exit(main())
