#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track 1 A0: DVS128 Gesture with bit-exact n*dlambda idle skipping -- Stage-0 automatic kill gate first.

Data: IBM DVS128 Gesture via the tonic-pinned figshare archives (ibmGestureTrain/Test.tar.gz, MD5-checked), fetched
through figshare's public v2 API. Each npy = one labelled gesture segment of one recording: columns (x, y, p, t_ms)
with microsecond resolution; label = file stem (tonic convention, 11 classes). 122 recordings, 29 subjects.
Splits (subject-disjoint, frozen): fit = user01..user19, val = user20..user23, test = user24..user29 (official).
Test subjects are used ONLY to measure silence / event statistics; every threshold and proxy choice is val-only.

Stage 0 (no training):
  causal 1 ms bins (bin = floor(t_us / 1000)), spatial downsample x>>3, y>>3 -> 16x16 signed ON/OFF counts.
  silent bins under (a) raw (0 events) and (b) validation-tuned noise gates: sensor-level (< tau events in the bin
  -> bin dropped) and cell-level (16x16 cells with < c events zeroed). Gate thresholds are chosen as the largest
  value whose val accuracy of a frozen ridge proxy (log1p 8x8x2 x 8-chunk count features) stays within 1.0 pp of raw.
  Energy ceiling from the post-route Sky130HD DN anchor (user-supplied M10b-route numbers, 2026-12-03):
    E_on  = N_skip_active * E_step + (T - N_active * t_step) * P_leak_gated   (skippable bins after L_f flush)
    E_off = N_bins * E_step + N_bins * (1 ms - t_step) * P_leak_gated         (same checkpoint, every bin stepped)
  plus the un-gated (free-running clock) sensitivity.
  KILL if median test silent-bin fraction < 50% under raw AND every validated filter, OR the skip ceiling < 1.5x.

  --stage0              compute stage0_pregate.json (+ dataset_digests.json)
  --self-test           directed unit checks (binning, runs, flush, energy, gate)  -> selftest.json
  --train / --eval      refused unless stage0 verdict == PASS (A0 model only built after a PASS)
  --report              summary.json + report_tables.md from the frozen JSONs
  --self-test-report    consistency + hygiene checks on the written artifacts
  --manifest / --verify-manifest
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

OUT = "results/dvs_a0_idle_skip"
DATA = os.path.expanduser("~/dvs_data")
DATA_LABEL = "~/dvs_data"  # never write the expanded path into artifacts
TOOL = "tools/bench_dvs_a0_idle_skip.py"
BIN_US = 1000
DS = 3  # 128 >> 3 = 16
NCLS = 11
FIT = range(1, 20)
VAL = range(20, 24)
TEST = range(24, 30)
TAUS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)  # sensor gate: bin empty if n < tau  (tau=1 == raw)
CELLS = (1, 2, 3, 4, 6, 8)                          # cell gate: 16x16 cell zeroed if count < c (c=1 == raw)
LFS = (0, 1, 2, 4, 8, 16)                           # temporal-filter flush lengths (bins)
LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0)
NCHUNK = 8
TOL_PP = 1.0
KILL_SILENT = 0.50
KILL_CEIL = 1.5
ARCHIVE_MD5 = {"ibmGestureTest.tar.gz": "56070e45dadaa85fff82e0fbfbc06de5",
               "ibmGestureTrain.tar.gz": "3a8f0d4120a166bac7591f77409cb105"}  # tonic 1.7.0 pins

# Post-route Sky130HD DN anchor (M10b-route, TT 1.8 V / 25 C / 25 MHz, OpenSTA, read from the route VM 2026-12-03)
F_HZ = 25e6
DN_ACTIVE_W = 43.25e-3
DN_STEP_CYC = 621
DN_LEAK_GATED_W = 0.441e-6
DN_IDLE_UNGATED_W = 37.01e-3
SLICE_ACTIVE_W = 1.00e-3
SLICE_LEAK_W = 0.0403e-6
SLICES_PER_HEAD = 128          # 32 KiB resident head = 128 x (32b x 64w) slices (whole_model_mqar_ledger.py)
BEATS_PER_STEP = 512           # modeled: P1 8x16 R + P2 8x16 R + 8x16 W + 8x16 q-row R (K=8, d_v=128, no fused pass)
T_STEP = DN_STEP_CYC / F_HZ
E_TILE_STEP = DN_ACTIVE_W * T_STEP
E_MEM_STEP = BEATS_PER_STEP * 4 * SLICE_ACTIVE_W / F_HZ  # 4 slices enabled per beat, one cycle each
E_STEP = E_TILE_STEP + E_MEM_STEP
P_LEAK_GATED = DN_LEAK_GATED_W + SLICES_PER_HEAD * SLICE_LEAK_W
P_IDLE_UNGATED = DN_IDLE_UNGATED_W + SLICES_PER_HEAD * SLICE_LEAK_W
INGRESS_EV_PER_MS = F_HZ * 1e-3  # modeled AER ingress: 1 event / cycle


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# ============================================================================ pure helpers (self-tested)
def to_bins(t_ms):
    """Causal fixed 1 ms binning of microsecond timestamps given in ms (float, us resolution)."""
    t_us = np.rint(np.asarray(t_ms, dtype=np.float64) * 1000.0).astype(np.int64)
    return t_us // BIN_US, t_us


def cell_counts(x, y, p, b, T):
    """(T, 16, 16, 2) int32 ON/OFF counts per 1 ms bin after bit-shift downsample."""
    idx = ((b * (128 >> DS) + (y.astype(np.int64) >> DS)) * (128 >> DS) + (x.astype(np.int64) >> DS)) * 2 + p.astype(np.int64)
    return np.bincount(idx, minlength=T * (128 >> DS) ** 2 * 2).astype(np.int32).reshape(T, 128 >> DS, 128 >> DS, 2)


def runs(occ):
    """Lengths of maximal runs of False (silent) in a bool array."""
    s = np.concatenate(([0], (~occ).astype(np.int8), [0]))
    d = np.diff(s)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def skippable(occ, lf):
    """Silent bins that are >= lf bins after the last occupied bin (temporal filter flushed). Leading silence before
    the first event is skippable from the start (filter holds zero state)."""
    occ = np.asarray(occ, dtype=bool)
    idx = np.arange(len(occ))
    last = np.maximum.accumulate(np.where(occ, idx, -1))
    since = np.where(last < 0, 1 << 30, idx - last)
    return (~occ) & (since > lf)


def energy(T, n_skip, p_idle):
    """(E_on, E_off) for a stream of T 1 ms bins of which n_skip are skipped (O(1) idle jump) and the rest stepped."""
    n_act = T - n_skip
    e_on = n_act * E_STEP + (T * BIN_US * 1e-6 - n_act * T_STEP) * p_idle
    e_off = T * E_STEP + T * (BIN_US * 1e-6 - T_STEP) * p_idle
    return e_on, e_off


def subj(path):
    return int(re.search(r"user(\d+)", path).group(1))


def feats(C):
    """Frozen proxy features: 8x8x2 spatial pooling of the (T,16,16,2) counts, 8 equal time chunks, log1p."""
    T = C.shape[0]
    c8 = C.reshape(T, 8, 2, 8, 2, 2).sum((2, 4))
    return np.log1p(np.stack([c.sum(0) for c in np.array_split(c8, NCHUNK)]).reshape(-1).astype(np.float32))


# ============================================================================ Stage 0
def one_file(path):
    a = np.load(path)
    x, y, p = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2].astype(np.int64)
    b, t_us = to_bins(a[:, 3])
    assert x.min() >= 0 and x.max() < 128 and y.min() >= 0 and y.max() < 128 and set(np.unique(p)) <= {0, 1}
    nonmono = int((np.diff(t_us) < 0).sum())
    b = b - min(0, int(b.min()))
    T = int(b.max()) + 1
    C = cell_counts(x, y, p, b, T)
    n = C.reshape(T, -1).sum(1)
    cell = C.sum(3)
    r = {"path": os.path.relpath(path, DATA), "subject": subj(path), "label": int(os.path.basename(path)[:-4]),
         "sha256": sha256_file(path), "events": int(len(a)), "T_bins": T, "t0_us": int(t_us.min()),
         "nonmonotonic_ts": nonmono, "max_ev_per_bin": int(n.max()), "mean_ev_per_ms": float(n.mean()),
         "hist": np.bincount(n).tolist(), "var": {}, "feat": {}}
    for kind, vals in (("tau", TAUS), ("cell", CELLS)):
        for v in vals:
            if kind == "tau":
                occ = n >= v
                G = C * occ[:, None, None, None]
            else:
                keep = cell >= v
                G = C * keep[..., None]
                occ = keep.reshape(T, -1).any(1)
            rl = runs(occ)
            r["var"][f"{kind}{v}"] = {"silent": int((~occ).sum()), "kept_events": int(G.sum()),
                                      "skip": {str(lf): int(skippable(occ, lf).sum()) for lf in LFS},
                                      "runs": np.bincount(np.minimum(rl, 4096)).tolist() if len(rl) else [0]}
            r["feat"][f"{kind}{v}"] = feats(G)
    return r


def ridge_fit(X, y, lam):
    Y = np.eye(NCLS, dtype=np.float64)[y]
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(A, Xb.T @ Y)


def ridge_acc(W, X, y):
    return float((np.argmax(np.hstack([X, np.ones((len(X), 1))]) @ W, 1) == y).mean())


def proxy_eval(R):
    """Val-only threshold selection with a frozen ridge proxy (fit on user01..19). Test never touched."""
    fit = [r for r in R if r["subject"] in FIT]
    val = [r for r in R if r["subject"] in VAL]
    yf, yv = np.array([r["label"] for r in fit]), np.array([r["label"] for r in val])

    def prep(key):
        Xf = np.stack([r["feat"][key] for r in fit]).astype(np.float64)
        Xv = np.stack([r["feat"][key] for r in val]).astype(np.float64)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        return (Xf - mu) / sd, (Xv - mu) / sd

    Xf, Xv = prep("tau1")
    lam_acc = {lam: ridge_acc(ridge_fit(Xf, yf, lam), Xv, yv) for lam in LAMS}
    lam = max(LAMS, key=lambda l: (lam_acc[l], -l))
    acc = {}
    for key in [f"tau{t}" for t in TAUS] + [f"cell{c}" for c in CELLS]:
        Xf, Xv = prep(key)
        acc[key] = ridge_acc(ridge_fit(Xf, yf, lam), Xv, yv)
    base = acc["tau1"]
    ok = lambda k: acc[k] >= base - TOL_PP / 100 - 1e-12  # noqa: E731
    sel = {"tau": max(t for t in TAUS if ok(f"tau{t}")), "cell": max(c for c in CELLS if ok(f"cell{c}"))}
    return {"lambda_grid_val_acc": {str(k): v for k, v in lam_acc.items()}, "lambda": lam, "val_acc": acc,
            "raw_val_acc": base, "tol_pp": TOL_PP, "selected": sel, "n_fit": len(fit), "n_val": len(val)}


def split_stats(R, key):
    sf = np.array([r["var"][key]["silent"] / r["T_bins"] for r in R])
    T = sum(r["T_bins"] for r in R)
    out = {"n_streams": len(R), "median_silent_frac": float(np.median(sf)), "mean_silent_frac": float(sf.mean()),
           "min_silent_frac": float(sf.min()), "max_silent_frac": float(sf.max()),
           "pooled_silent_frac": sum(r["var"][key]["silent"] for r in R) / T,
           "event_retention": sum(r["var"][key]["kept_events"] for r in R) / sum(r["events"] for r in R),
           "skippable_frac": {}, "ceiling": {}}
    rl = np.zeros(4097, dtype=np.int64)
    for r in R:
        h = np.array(r["var"][key]["runs"])
        rl[:len(h)] += h
    lens = np.arange(len(rl))
    edges = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025, 4097]
    out["silent_runs"] = {"n_runs": int(rl[1:].sum()), "mean_len": float((lens * rl).sum() / max(rl[1:].sum(), 1)),
                          "max_len_capped4096": int(lens[rl > 0].max()) if rl[1:].any() else 0,
                          "hist_len_buckets": {f"{a}-{b - 1}": int(rl[a:b].sum()) for a, b in zip(edges, edges[1:])},
                          "silent_bins_in_runs_ge": {str(L): int((lens * rl)[L:].sum()) for L in (1, 2, 4, 8, 16, 32, 64)}}
    for lf in LFS:
        sk = np.array([r["var"][key]["skip"][str(lf)] for r in R])
        Ts = np.array([r["T_bins"] for r in R])
        out["skippable_frac"][str(lf)] = {"median": float(np.median(sk / Ts)), "pooled": float(sk.sum() / Ts.sum())}
        for pol, pw in (("gated", P_LEAK_GATED), ("ungated", P_IDLE_UNGATED)):
            ee = np.array([energy(t, s, pw) for t, s in zip(Ts, sk)])
            out["ceiling"][f"Lf{lf}_{pol}"] = {"aggregate_x": float(ee[:, 1].sum() / ee[:, 0].sum()),
                                              "median_stream_x": float(np.median(ee[:, 1] / ee[:, 0])),
                                              "E_on_J_per_stream_mean": float(ee[:, 0].mean()),
                                              "E_off_J_per_stream_mean": float(ee[:, 1].mean())}
    return out


def stage0(workers):
    files = sorted(glob.glob(os.path.join(DATA, "ibmGesture*", "user*", "*.npy")))
    recs = sorted({os.path.dirname(f) for f in files})
    assert len(recs) == 122, f"expected 122 recordings, found {len(recs)}"
    arch = {}
    for n, md5 in ARCHIVE_MD5.items():
        p = os.path.join(DATA, "raw", n)
        h = hashlib.md5()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
        assert h.hexdigest() == md5, f"MD5 mismatch {n}"
        arch[n] = {"md5": md5, "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    with Pool(workers) as pool:
        R = pool.map(one_file, files, chunksize=4)
    subs = sorted({r["subject"] for r in R})
    assert subs == list(range(1, 30)), subs
    assert {r["label"] for r in R} == set(range(NCLS))
    test_dirs = {os.path.dirname(r["path"]) for r in R if r["subject"] in TEST}
    assert all(d.startswith("ibmGestureTest") for d in test_dirs) and len(test_dirs) == 24, "official test = user24..29"
    px = proxy_eval(R)
    for r in R:
        del r["feat"]
    test = [r for r in R if r["subject"] in TEST]
    val = [r for r in R if r["subject"] in VAL]
    keys = {"raw": "tau1", "sensor_gate": f"tau{px['selected']['tau']}", "cell_gate": f"cell{px['selected']['cell']}"}
    S = {"test": {nm: split_stats(test, k) | {"variant": k} for nm, k in keys.items()},
         "val": {nm: split_stats(val, k) | {"variant": k} for nm, k in keys.items()}}
    S["test_sweep_median_silent"] = {k: float(np.median([r["var"][k]["silent"] / r["T_bins"] for r in test]))
                                     for k in [f"tau{t}" for t in TAUS] + [f"cell{c}" for c in CELLS]}
    S["val_sweep_median_silent"] = {k: float(np.median([r["var"][k]["silent"] / r["T_bins"] for r in val]))
                                    for k in [f"tau{t}" for t in TAUS] + [f"cell{c}" for c in CELLS]}
    hist = np.zeros(max(len(r["hist"]) for r in test), dtype=np.int64)
    for r in test:
        hist[:len(r["hist"])] += r["hist"]
    busiest = max(test, key=lambda r: r["mean_ev_per_ms"])
    peak = max(test, key=lambda r: r["max_ev_per_bin"])
    q = np.cumsum(hist) / hist.sum()
    S["test_event_count_hist"] = {"exact_nonzero": {str(i): int(c) for i, c in enumerate(hist) if c},
                                  "total_bins": int(hist.sum()), "mean_ev_per_bin": float((np.arange(len(hist)) * hist).sum() / hist.sum()),
                                  "quantiles": {str(p_): int(np.searchsorted(q, p_)) for p_ in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}}
    S["deadline"] = {"busiest_stream": busiest["path"], "busiest_mean_ev_per_ms": busiest["mean_ev_per_ms"],
                     "peak_bin_stream": peak["path"], "peak_ev_per_bin": peak["max_ev_per_bin"],
                     "ingress_capacity_ev_per_ms_modeled": INGRESS_EV_PER_MS,
                     "dn_step_us": T_STEP * 1e6, "bin_us": BIN_US,
                     "peak_bin_service_us": peak["max_ev_per_bin"] / F_HZ * 1e6 + T_STEP * 1e6,
                     "peak_bin_meets_1ms": bool(peak["max_ev_per_bin"] / F_HZ + T_STEP <= BIN_US * 1e-6)}
    # ------------------------------------------------ automatic kill rule (pre-registered in the module docstring)
    cands = {nm: S["test"][nm] for nm in keys}
    best = max(cands, key=lambda nm: cands[nm]["median_silent_frac"])
    best_med = cands[best]["median_silent_frac"]
    ceil = cands[best]["ceiling"]["Lf0_gated"]
    ceil_x = min(ceil["aggregate_x"], ceil["median_stream_x"])
    reasons = []
    if best_med < KILL_SILENT:
        reasons.append(f"median test silent-bin fraction {best_med:.4f} < {KILL_SILENT} under raw and every validated "
                       f"filter (best = {best}: {keys[best]})")
    if ceil_x < KILL_CEIL:
        reasons.append(f"projected skip-on/off ceiling {ceil_x:.3f}x < {KILL_CEIL}x (L_f=0, clock-gated retention, best filter)")
    verdict = "KILL" if reasons else "PASS"
    G = {"verdict": verdict, "reasons": reasons, "best_filter": best, "best_filter_variant": keys[best],
         "best_median_silent_frac": best_med, "ceiling_Lf0_gated_x": ceil_x,
         "raw_median_silent_frac": S["test"]["raw"]["median_silent_frac"],
         "rule": {"median_silent_frac_min": KILL_SILENT, "skip_ceiling_min_x": KILL_CEIL,
                  "ceiling_definition": "min(aggregate, median-stream) E_off/E_on at L_f=0, clock-gated retention leakage",
                  "filter_selection": f"largest threshold with val proxy acc >= raw - {TOL_PP} pp (fit user01-19, val user20-23)"}}
    E = {"label": "post-route Sky130HD DN anchor; system-level ingress/projections modeled",
         "f_MHz": F_HZ / 1e6, "dn_active_W": DN_ACTIVE_W, "dn_step_cycles": DN_STEP_CYC, "dn_step_us": T_STEP * 1e6,
         "E_tile_step_J": E_TILE_STEP, "E_mem_step_J_modeled": E_MEM_STEP, "E_step_J": E_STEP,
         "dn_leak_gated_W": DN_LEAK_GATED_W, "dn_idle_ungated_W": DN_IDLE_UNGATED_W,
         "slice_active_W": SLICE_ACTIVE_W, "slice_leak_W": SLICE_LEAK_W, "slices_per_head": SLICES_PER_HEAD,
         "P_leak_gated_head_W": P_LEAK_GATED, "P_idle_ungated_head_W": P_IDLE_UNGATED,
         "tags": {"dn_active/leak/ungated": "post-route Sky130HD extracted (M10b-route OpenSTA, 99.74% pin coverage)",
                  "slice active/leak": "routed latch_bank_slice characterized", "beats_per_step, ingress": "modeled"}}
    meta = {"data_root": DATA_LABEL, "source": "figshare public API v2 file ids 38022171 (train) / 38020584 (test), "
            "tonic 1.7.0 DVSGesture pins", "archives": arch, "n_recordings": len(recs), "n_samples": len(R),
            "n_samples_by_split": {"fit": sum(r["subject"] in FIT for r in R), "val": len(val), "test": len(test)},
            "nonmonotonic_ts_total": sum(r["nonmonotonic_ts"] for r in R),
            "binning": {"dt_us": BIN_US, "rule": "bin = floor(rint(t_ms*1000) / 1000)", "downsample": "x>>3, y>>3 (16x16), ON/OFF"},
            "stream_unit": "one labelled gesture segment (tonic mirror is pre-segmented; inter-gesture gaps of the full "
                           "recordings are not present in this mirror)"}
    out = {"meta": meta, "proxy": px, "stats": S, "energy_anchor": E, "gate": G}
    jdump(out, f"{OUT}/stage0_pregate.json")
    jdump({"archives": arch, "files": {r["path"]: r["sha256"] for r in R}}, f"{OUT}/dataset_digests.json")
    jdump([{k: r[k] for k in ("path", "subject", "label", "events", "T_bins", "max_ev_per_bin", "mean_ev_per_ms")}
           | {"silent_frac": {k: v["silent"] / r["T_bins"] for k, v in r["var"].items() if k in keys.values()}}
           for r in test], f"{OUT}/test_streams.json")
    print(json.dumps(G, indent=1))
    return G


# ============================================================================ self-test
def self_test():
    res = {}
    b, t_us = to_bins([0.0, 0.999, 1.0, 1.0005, 2.9994, 2.9996])
    res["binning_edges"] = b.tolist() == [0, 0, 1, 1, 2, 3] and t_us.tolist() == [0, 999, 1000, 1000, 2999, 3000]
    occ = np.array([1, 0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=bool)
    res["runs"] = runs(occ).tolist() == [2, 3, 1]
    res["skip_lf0"] = skippable(occ, 0).tolist() == (~occ).tolist()
    res["skip_lf2"] = skippable(occ, 2).tolist() == [False] * 6 + [True] + [False] * 3
    lead = np.array([0, 0, 1, 0], dtype=bool)
    res["skip_leading"] = skippable(lead, 4).tolist() == [True, True, False, False]
    x, y, p = np.array([0, 127, 8]), np.array([0, 127, 7]), np.array([1, 0, 1])
    C = cell_counts(x, y, p, np.array([0, 1, 1]), 2)
    res["downsample"] = (C[0, 0, 0, 1] == 1 and C[1, 15, 15, 0] == 1 and C[1, 0, 1, 1] == 1 and C.sum() == 3)
    e_on, e_off = energy(1000, 0, P_LEAK_GATED)
    res["energy_noskip_equal"] = abs(e_on - e_off) < 1e-18
    e_on, e_off = energy(1000, 900, P_LEAK_GATED)
    res["energy_ceiling_near_10x"] = 9.0 < e_off / e_on < 10.0
    e_on, e_off = energy(1000, 900, P_IDLE_UNGATED)
    res["ungated_ratio_near_1"] = 0.95 < e_off / e_on < 1.1
    res["e_step_anchor"] = abs(E_TILE_STEP - 1.074e-6) / 1.074e-6 < 0.001
    ok = all(bool(v) for v in res.values())
    jdump({"ok": ok, "checks": {k: bool(v) for k, v in res.items()}}, f"{OUT}/selftest.json")
    print(json.dumps(res, default=bool))
    assert ok, "self-test failed"


def gated_stage(kind):
    G = json.load(open(f"{OUT}/stage0_pregate.json"))["gate"]
    if G["verdict"] != "PASS":
        print(f"REFUSED --{kind}: Stage-0 verdict is {G['verdict']}: {G['reasons']}")
        raise SystemExit(3)
    raise SystemExit(f"--{kind}: Stage 0 passed; A0 model stage not implemented in this revision")


# ============================================================================ report / manifest
def pct(x):
    return f"{100 * x:.2f}%"


def report():
    J = json.load(open(f"{OUT}/stage0_pregate.json"))
    st = json.load(open(f"{OUT}/selftest.json"))
    S, G, E, px, M = J["stats"], J["gate"], J["energy_anchor"], J["proxy"], J["meta"]
    L = ["# DVS128 Gesture A0 -- Stage-0 pre-gate tables", "",
         f"Verdict: **{G['verdict']}**" + ("" if not G["reasons"] else " -- " + "; ".join(G["reasons"])), "",
         f"Samples: {M['n_samples']} gesture segments from {M['n_recordings']} recordings "
         f"(fit {M['n_samples_by_split']['fit']}, val {M['n_samples_by_split']['val']}, test {M['n_samples_by_split']['test']}). "
         f"Non-monotonic timestamps: {M['nonmonotonic_ts_total']}.", "",
         "## A. Silent 1 ms bins, held-out test subjects user24..29", "",
         "| variant | median | mean | min | max | pooled | event retention | runs | mean run (bins) |", "|---|---|---|---|---|---|---|---|---|"]
    for nm in ("raw", "sensor_gate", "cell_gate"):
        s = S["test"][nm]
        L.append(f"| {nm} ({s['variant']}) | {pct(s['median_silent_frac'])} | {pct(s['mean_silent_frac'])} | {pct(s['min_silent_frac'])} "
                 f"| {pct(s['max_silent_frac'])} | {pct(s['pooled_silent_frac'])} | {pct(s['event_retention'])} "
                 f"| {s['silent_runs']['n_runs']} | {s['silent_runs']['mean_len']:.2f} |")
    L += ["", "## B. Threshold sweep (median silent fraction; val proxy accuracy decides, test only measured)", "",
          "| threshold | val proxy acc | val median silent | test median silent |", "|---|---|---|---|"]
    for k, a in px["val_acc"].items():
        L.append(f"| {k} | {pct(a)} | {pct(S['val_sweep_median_silent'][k])} | {pct(S['test_sweep_median_silent'][k])} |")
    L += ["", f"Proxy: ridge (lambda={px['lambda']}, val-selected) on log1p 8x8x2x8-chunk counts; raw val acc {pct(px['raw_val_acc'])}; "
          f"selected sensor tau={px['selected']['tau']}, cell c={px['selected']['cell']} (within {px['tol_pp']} pp).", "",
          "## C. Silent-run length histogram (test, bins)", "", "| variant | " + " | ".join(S["test"]["raw"]["silent_runs"]["hist_len_buckets"]) + " |",
          "|---|" + "---|" * len(S["test"]["raw"]["silent_runs"]["hist_len_buckets"])]
    for nm in ("raw", "sensor_gate", "cell_gate"):
        L.append(f"| {nm} | " + " | ".join(str(v) for v in S["test"][nm]["silent_runs"]["hist_len_buckets"].values()) + " |")
    L += ["", "## D. Skippable fraction after temporal-filter flush L_f and energy ceiling (test)", "",
          "| variant | L_f | skippable (median) | ceiling gated agg | gated median-stream | ungated agg |", "|---|---|---|---|---|---|"]
    for nm in ("raw", "sensor_gate", "cell_gate"):
        s = S["test"][nm]
        for lf in s["skippable_frac"]:
            c, u = s["ceiling"][f"Lf{lf}_gated"], s["ceiling"][f"Lf{lf}_ungated"]
            L.append(f"| {nm} | {lf} | {pct(s['skippable_frac'][lf]['median'])} | {c['aggregate_x']:.4f}x | {c['median_stream_x']:.4f}x | {u['aggregate_x']:.4f}x |")
    h = S["test_event_count_hist"]
    L += ["", "## E. Events per 1 ms bin (test, whole sensor)", "",
          f"Total bins {h['total_bins']}, mean {h['mean_ev_per_bin']:.2f} events/bin; bins with 0 events: {h['exact_nonzero'].get('0', 0)}.",
          "Quantiles (events/bin): " + ", ".join(f"q{k}={v}" for k, v in h["quantiles"].items()) + ".",
          "Full exact histogram: `stage0_pregate.json` -> stats.test_event_count_hist.exact_nonzero.", "",
          "## F. Energy anchor (" + E["label"] + ")", "",
          f"E_step = {E['E_tile_step_J'] * 1e9:.1f} nJ tile (extracted, {E['dn_active_W'] * 1e3} mW x {E['dn_step_us']:.2f} us) + "
          f"{E['E_mem_step_J_modeled'] * 1e9:.1f} nJ latch-slice R/W (modeled from characterized 1.00 mW slice active) = {E['E_step_J'] * 1e9:.1f} nJ.",
          f"Idle per resident head: clock-gated retention {E['P_leak_gated_head_W'] * 1e6:.3f} uW (DN {E['dn_leak_gated_W'] * 1e6} uW + "
          f"{E['slices_per_head']} x {E['slice_leak_W'] * 1e6} uW slices); un-gated {E['P_idle_ungated_head_W'] * 1e3:.3f} mW.", "",
          "## G. Deadline (busiest held-out stream)", "", "```json", json.dumps(S["deadline"], indent=1), "```", "",
          "## H. Gate (machine)", "", "```json", json.dumps(G, indent=1), "```", "",
          f"Self-test: {'OK' if st['ok'] else 'FAIL'} ({sum(st['checks'].values())}/{len(st['checks'])})."]
    summ = {"milestone": "Track 1 A0 DVS128 Gesture idle skip", "stage": "stage0", "verdict": G["verdict"], "reasons": G["reasons"],
            "trained": False, "raw_median_silent_frac": G["raw_median_silent_frac"],
            "best_filter": G["best_filter_variant"], "best_median_silent_frac": G["best_median_silent_frac"],
            "ceiling_Lf0_gated_x": G["ceiling_Lf0_gated_x"],
            "ceiling_Lf0_ungated_x": S["test"][G["best_filter"]]["ceiling"]["Lf0_ungated"]["aggregate_x"],
            "proxy_raw_val_acc": px["raw_val_acc"], "selected": px["selected"], "deadline": S["deadline"],
            "selftest_ok": st["ok"], "energy_label": E["label"]}
    jdump(summ, f"{OUT}/summary.json")
    with open(f"{OUT}/report_tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


LEAK = re.compile(r"/(Users|home|root|content)/")


def _files():
    return sorted(p for p in glob.glob(f"{OUT}/**/*", recursive=True)
                  if os.path.isfile(p) and not p.endswith("manifest.json"))


def self_test_report():
    J = json.load(open(f"{OUT}/stage0_pregate.json"))
    S = json.load(open(f"{OUT}/summary.json"))
    bad = []
    if S["verdict"] != J["gate"]["verdict"] or abs(S["best_median_silent_frac"] - J["gate"]["best_median_silent_frac"]) > 1e-12:
        bad.append("summary/stage0 mismatch")
    for p in _files() + [TOOL]:
        if p.endswith((".pt", ".npy", ".npz", ".tar.gz", ".aedat")):
            bad.append(f"forbidden artifact {p}")
        if os.path.getsize(p) > 20 << 20:
            bad.append(f"oversize {p}")
        if LEAK.search(open(p, errors="ignore").read()):
            bad.append(f"home-path leak {p}")
    G = J["gate"]
    recomputed = "KILL" if (G["best_median_silent_frac"] < KILL_SILENT or G["ceiling_Lf0_gated_x"] < KILL_CEIL) else "PASS"
    if recomputed != G["verdict"]:
        bad.append("gate verdict not reproducible from its own fields")
    jdump({"ok": not bad, "problems": bad}, f"{OUT}/selftest_report.json")
    print("SELF-TEST-REPORT", "OK" if not bad else bad)
    if bad:
        raise SystemExit(1)


def manifest():
    man = {"tool": {"path": TOOL, "sha256": sha256_file(TOOL)},
           "files": {p: {"sha256": sha256_file(p), "bytes": os.path.getsize(p)} for p in _files()},
           "dataset_archives": json.load(open(f"{OUT}/stage0_pregate.json"))["meta"]["archives"],
           "checkpoints": {}, "checkpoint_bytes_committed": False, "raw_data_committed": False}
    jdump(man, f"{OUT}/manifest.json")
    print(f"MANIFEST WRITTEN: {len(man['files'])} files")


def verify_manifest():
    man = json.load(open(f"{OUT}/manifest.json"))
    bad = []
    if sha256_file(man["tool"]["path"]) != man["tool"]["sha256"]:
        bad.append("TOOL MISMATCH")
    disk = _files()
    if disk != sorted(man["files"]):
        bad.append(f"FILE SET MISMATCH extra={set(disk) - set(man['files'])} missing={set(man['files']) - set(disk)}")
    for p, m in man["files"].items():
        if not os.path.exists(p) or os.path.getsize(p) != m["bytes"] or sha256_file(p) != m["sha256"]:
            bad.append(f"HASH/SIZE MISMATCH {p}")
    if man["checkpoint_bytes_committed"] or glob.glob(f"{OUT}/**/*.pt", recursive=True):
        bad.append("checkpoint bytes present")
    if LEAK.search(open(f"{OUT}/manifest.json").read()):
        bad.append("home-path leak in manifest")
    if bad:
        print("FAIL:", bad)
        raise SystemExit(1)
    print(f"MANIFEST VERIFIED OK: tool + {len(man['files'])} files match SHA-256 & byte size")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("stage0", "self-test", "train", "eval", "report", "self-test-report", "manifest", "verify-manifest"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.stage0:
        stage0(a.workers)
    if a.train:
        gated_stage("train")
    if a.eval:
        gated_stage("eval")
    if a.report:
        report()
    if a.self_test_report:
        self_test_report()
    if a.manifest:
        manifest()
    if a.verify_manifest:
        verify_manifest()


if __name__ == "__main__":
    sys.exit(main())
