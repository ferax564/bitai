#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Google Speech Commands v0.02 -> int16 caches, standard 12-class (Warden / MLPerf Tiny) protocol.

  labels   0 = _silence_, 1 = _unknown_, 2..11 = yes no up down left right on off stop go
  train    every clip NOT in validation_list.txt / testing_list.txt (keywords + all 25 other words = unknown pool)
  val      validation_list keywords + 10 % unknown (sampled) + 10 % silence (background slices), seed 0
  test     the OFFICIAL speech_commands_test_set_v0.02 (4,890 clips, own _silence_ / _unknown_ folders)
  stream   every non-keyword utterance of testing_list + validation_list (never trained on) -> negative stream
Writes $KWS_CACHE/sc12.npz (default ~/data/cache).
"""
from __future__ import annotations

import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.io import wavfile

KW = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
LABELS = ["_silence_", "_unknown_"] + KW
ROOT = os.path.expanduser(os.environ.get("KWS_SC", "~/data/sc"))
TROOT = os.path.expanduser(os.environ.get("KWS_SCT", "~/data/sct"))
CACHE = os.path.expanduser(os.environ.get("KWS_CACHE", "~/data/cache"))


def load(p):
    sr, x = wavfile.read(p)
    assert sr == 16000 and x.dtype == np.int16, (p, sr, x.dtype)
    out = np.zeros(16000, np.int16)
    out[:min(16000, len(x))] = x[:16000]
    return out


def loadmany(paths):
    with Pool(8) as p:
        return np.stack(p.map(load, paths, chunksize=256)) if paths else np.zeros((0, 16000), np.int16)


def bg_noise():
    return [wavfile.read(p)[1].astype(np.float32) / 32768.0 for p in sorted(glob.glob(f"{ROOT}/_background_noise_/*.wav"))]


def silence_clips(bg, n, rng):
    out = np.zeros((n, 16000), np.int16)
    for i in range(n):
        b = bg[rng.integers(len(bg))]
        s = rng.integers(len(b) - 16000)
        out[i] = np.clip(np.round(b[s:s + 16000] * rng.uniform(0, 1) * 32768), -32768, 32767)
    return out


def build():
    rng = np.random.default_rng(0)
    rd = lambda f: set(open(f"{ROOT}/{f}").read().split())
    val_l, test_l = rd("validation_list.txt"), rd("testing_list.txt")
    words = sorted(d for d in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{d}") and not d.startswith("_"))
    assert len(words) == 35, words
    files = sorted(f"{w}/{f}" for w in words for f in os.listdir(f"{ROOT}/{w}") if f.endswith(".wav"))
    tr = [f for f in files if f not in val_l and f not in test_l]
    va = [f for f in files if f in val_l]
    te = [f for f in files if f in test_l]
    lab = lambda f: LABELS.index(f.split("/")[0]) if f.split("/")[0] in KW else 1
    tr_kw = [f for f in tr if lab(f) > 1]
    tr_unk = [f for f in tr if lab(f) == 1]
    va_kw = [f for f in va if lab(f) > 1]
    va_unk_all = [f for f in va if lab(f) == 1]
    n10 = int(round(len(va_kw) / 0.8 * 0.1))
    va_unk = [va_unk_all[i] for i in rng.choice(len(va_unk_all), n10, replace=False)]
    neg = sorted(f for f in te + va if lab(f) == 1)
    print(f"files {len(files)}: train {len(tr)} (kw {len(tr_kw)}, unk {len(tr_unk)}), val kw {len(va_kw)} + unk {n10} + sil {n10}, "
          f"testing_list {len(te)}, stream negatives {len(neg)}", flush=True)
    P = lambda L: [f"{ROOT}/{f}" for f in L]
    bg = bg_noise()
    d = {"tr_kw_x": loadmany(P(tr_kw)), "tr_kw_y": np.array([lab(f) for f in tr_kw]),
         "tr_unk_x": loadmany(P(tr_unk)),
         "va_x": np.concatenate([loadmany(P(va_kw + va_unk)), silence_clips(bg, n10, rng)]),
         "va_y": np.array([lab(f) for f in va_kw] + [1] * n10 + [0] * n10),
         "neg_x": loadmany(P(neg)), "neg_names": np.array(neg)}
    tf, ty = [], []
    for li, L in enumerate(LABELS):
        fs = sorted(glob.glob(f"{TROOT}/{L}/*.wav"))
        tf += fs
        ty += [li] * len(fs)
    d["te_x"], d["te_y"], d["te_names"] = loadmany(tf), np.array(ty), np.array([os.path.relpath(f, TROOT) for f in tf])
    print("official test set:", len(ty), np.bincount(ty).tolist(), flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(f"{CACHE}/sc12.npz", **d)
    for k, v in d.items():
        print(k, v.shape, v.dtype)


def get():
    """memory-mapped .npy per array (shared page cache across parallel training processes)."""
    d = f"{CACHE}/sc12"
    if not os.path.isdir(d):
        os.makedirs(d)
        for k, v in np.load(f"{CACHE}/sc12.npz").items():
            np.save(f"{d}/{k}.npy", v)
    return {f[:-4]: np.load(f"{d}/{f}", mmap_mode="r") for f in os.listdir(d) if f.endswith(".npy")}


if __name__ == "__main__":
    build() if "--build" in sys.argv else print({k: v.shape for k, v in get().items()})
