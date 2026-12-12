#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M11a: real bitnet.cpp BitNet-b1.58-2B-4T output-head diet (Q8_0 / Q4_0 head, two-stage low-rank INT8 shortlist).

Runs ONLY on the boat.dev VM (work dir ~/m11a; bitnet.cpp in ~/BitNet). Subcommands:
  run STAGE...   orchestration, resumable (a stage is skipped when its log ends with the DONE marker):
                 env select dump ppl kld downstream bench sweep perf
  recall         shortlist / head recall audit from an M11A_DUMP file (numpy re-implementation of the patch's
                 stage-1, cross-checked against the shortlist the C++ op actually selected)
  report         parse every raw log -> results/*.json, report_tables.md, H1/H2 verdicts
  --manifest DIR / --verify-manifest DIR   sha256 manifest of the results dir; verify exits non-zero on any
                 mismatch or on any missing required cell.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

W = os.path.expanduser("~/m11a")
BN = os.path.expanduser("~/BitNet")
M0 = BN + "/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"
BIN_STOCK, BIN_PATCH = W + "/bin_stock", BN + "/build/bin"
DATA = os.path.expanduser("~/data")
WIKI_TEST = DATA + "/wikitext-2-raw/wiki.test.raw"
WIKI_TRAIN = DATA + "/wikitext-2-raw/wiki.train.raw"
N_EMBD, N_VOCAB = 2560, 128256
ROW_Q8 = N_EMBD // 32 * 34  # bytes per Q8_0 head row
KV_BYTES_PER_CTX_TOK = 30 * 2 * 640 * 2  # n_layer x (K,V) x n_embd_gqa x f16
THREADS, DEPTHS, REPS = (1, 4, 8), (128, 1024, 4096), 5
PPL_CHUNKS, KLD_CHUNKS, DUMP_CHUNKS, HS_TASKS = 200, 40, 16, 1000
RANKS, MS, CALS = (128, 256, 512), (1024, 2048, 4096), ("", "cal_")
ARMS = ("fp16", "q8_0", "q4_0", "sl")
EXTRA = ("sl_cal_r256_M2048",)  # exploratory, NOT gated: chosen after seeing test recall (primary missed 99.0 %)
DONE = "M11A_STAGE_DONE"
# The official GGUF has no tokenizer.ggml.pre, so llama.cpp falls back to 'default' pre-tokenization; BitNet-2B4T uses
# the LLaMA-3 tokenizer, so every quality run forces llama-bpe (speed runs are tokenizer-independent).
OVR = ["--override-kv", "tokenizer.ggml.pre=str:llama-bpe"]


def sh256(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- arms
def primary():
    p = json.load(open(W + "/primary.json"))
    return p["sidecar"], p["M"]


def arm(name):
    """(model, bin dir, env) for an arm. fp16/q8_0/q4_0 use the STOCK bitnet.cpp build."""
    if name == "fp16":
        return M0, BIN_STOCK, {}
    if name in ("q8_0", "q4_0"):
        return "%s/models/head_%s.gguf" % (W, name), BIN_STOCK, {}
    if name == "sl":
        sc, m = primary()
        return W + "/models/head_q8_0.gguf", BIN_PATCH, {"M11A_SHORTLIST": W + "/models/" + sc, "M11A_M": str(m)}
    m = re.fullmatch(r"sl_((?:cal_)?r\d+)_M(\d+)", name)  # sweep arm, e.g. sl_cal_r256_M2048
    assert m, name
    return W + "/models/head_q8_0.gguf", BIN_PATCH, {"M11A_SHORTLIST": "%s/models/shortlist_%s.gguf" % (W, m[1]),
                                                     "M11A_M": m[2]}


def sh(cmd, log, env=None, cpus=None):
    e = dict(os.environ)
    e.update(env or {})
    if cpus:
        cmd = ["taskset", "-c", cpus] + cmd
    bins = [x for x in cmd if x.startswith((BIN_STOCK + "/", BIN_PATCH + "/"))]
    if bins:  # never mix builds: stock binaries must load the stock libllama/libggml
        e["LD_LIBRARY_PATH"] = os.path.dirname(bins[0])
    with open(log, "a") as f:
        f.write("### %s %s\n" % (" ".join("%s=%s" % kv for kv in (env or {}).items()), " ".join(cmd)))
        f.flush()
        t0 = time.time()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=W)
        f.write("### rc=%d wall_s=%.1f\n" % (r.returncode, time.time() - t0))
    if r.returncode:
        raise SystemExit("FAILED (%d): %s -> %s" % (r.returncode, " ".join(cmd), log))


def cpus(t):
    return "0-%d" % (t - 1)


def stage_done(log):
    return os.path.exists(log) and open(log).read().rstrip().endswith(DONE)


def mark(log):
    open(log, "a").write(DONE + "\n")


# ----------------------------------------------------------------------------------------------- stages
def st_env(L):
    out = {}
    for k, c in {"lscpu": "lscpu", "nproc": "nproc", "free": "free -b", "uname": "uname -a", "clang": "clang --version",
                 "perf": "perf --version", "os": "cat /etc/os-release",
                 "bitnet_commit": "git -C %s rev-parse HEAD" % BN,
                 "llama_commit": "git -C %s/3rdparty/llama.cpp rev-parse HEAD" % BN,
                 "llama_diffstat": "git -C %s/3rdparty/llama.cpp diff --stat" % BN}.items():
        out[k] = subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    out["models"] = {os.path.basename(p): {"bytes": os.path.getsize(p), "sha256": sh256(p)}
                     for p in [M0] + sorted(glob.glob(W + "/models/*.gguf"))}
    out["data"] = {os.path.basename(p): {"bytes": os.path.getsize(p), "sha256": sh256(p)}
                   for p in (WIKI_TEST, WIKI_TRAIN, DATA + "/hellaswag_val_full.txt",
                             DATA + "/winogrande-debiased-eval.csv")}
    patch_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitnet_head_diet.patch")
    if not os.path.exists(patch_p):
        patch_p = W + "/bitnet_head_diet.patch"
    out["patch_sha256"] = sh256(patch_p)
    json.dump(out, open(W + "/versions.json", "w"), indent=1)
    mark(L)


def st_calib(L):
    """Calibration hidden states from the first 32 x 256 scored positions of WikiText-2 TRAIN (q8_0-head model),
    then the calibrated sketches (gguf_repack_head.py sketch --calib)."""
    m, b, env = arm("sl_r256_M2048")  # any sidecar enables M11A_DUMP; h is the pre-head state, head-independent
    dump = W + "/calib_train_h.bin"
    if os.path.exists(dump):
        os.remove(dump)
    sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", WIKI_TRAIN, "-c", "512", "-b", "512", "--chunks", "32",
        "-t", "8", "--no-warmup"], L, dict(env, M11A_DUMP=dump), cpus(8))
    sh([sys.executable, W + "/tools/gguf_repack_head.py", "sketch", M0, W + "/models", "--ranks",
        ",".join(map(str, RANKS)), "--calib", dump, "--calib-m", "2048"], L)
    mark(L)


def st_select(L):
    """Shortlist config chosen on a WikiText-2 TRAIN-tail selection set (disjoint from the calibration chunks and
    from test): cheapest head bytes/token with selection top-40 recall >= 99.0 %; if none, highest top-40 recall."""
    sel = W + "/sel_text.raw"
    if not os.path.exists(sel):
        b = open(WIKI_TRAIN, "rb").read()
        open(sel, "wb").write(b[-400_000:])
    m, b, env = arm("sl_r256_M2048")
    dump = W + "/sel_h.bin"
    if os.path.exists(dump):
        os.remove(dump)
    sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", sel, "-c", "512", "-b", "512", "--chunks", "16", "-t", "8",
        "--no-warmup"], L, dict(env, M11A_DUMP=dump), cpus(8))
    sh([sys.executable, __file__, "recall", "--dump", dump, "--dump-m", "2048", "--out", W + "/recall_select.json"], L)
    rec = json.load(open(W + "/recall_select.json"))["shortlist"]
    ok = [c for c in rec if c["recall"]["40"] >= 0.99]
    pick = min(ok, key=lambda c: (c["head_bytes_per_tok"], -c["recall"]["40"])) if ok else \
        max(rec, key=lambda c: c["recall"]["40"])
    json.dump({"sidecar": "shortlist_%sr%d.gguf" % (pick["cal"], pick["r"]), "M": pick["M"], "rule":
               "min head bytes/tok s.t. train-tail top-40 recall >= 0.99 (else max recall)", "pick": pick,
               "n_meeting_99": len(ok)}, open(W + "/primary.json", "w"), indent=1)
    mark(L)


def st_dump(L):
    """KLD base (FP16, also stores the token ids) + test-split hidden-state dump of the primary config."""
    m, b, _ = arm("fp16")
    if not os.path.exists(W + "/kld_base_fp16.bin"):
        sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", WIKI_TEST, "-c", "512", "--chunks", str(KLD_CHUNKS), "-t", "8",
            "--kl-divergence-base", W + "/kld_base_fp16.bin"], W + "/logs/kld_fp16.log", None, cpus(8))
    m, b, env = arm("sl")
    dump = W + "/test_h.bin"
    if os.path.exists(dump):
        os.remove(dump)
    sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", WIKI_TEST, "-c", "512", "-b", "512", "--chunks", str(DUMP_CHUNKS),
        "-t", "8", "--no-warmup"], W + "/logs/dump_test.log", dict(env, M11A_DUMP=dump), cpus(8))
    sh([sys.executable, __file__, "recall", "--dump", dump, "--dump-m", env["M11A_M"], "--tokens",
        W + "/kld_base_fp16.bin", "--cpp-sidecar", os.path.basename(env["M11A_SHORTLIST"]),
        "--out", W + "/shortlist_recall.json"], L)
    mark(L)


def st_ppl(L):
    for a in ARMS + tuple("sl_%sr256_M%d" % (c, m) for c in CALS for m in MS):
        log = "%s/logs/ppl_%s.log" % (W, a)
        if stage_done(log):
            continue
        m, b, env = arm(a)
        sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", WIKI_TEST, "-c", "512", "--chunks", str(PPL_CHUNKS), "-t", "8"],
           log, env, cpus(8))
        mark(log)
    mark(L)


def st_kld(L):
    for a in ARMS[1:]:
        log = "%s/logs/kld_%s.log" % (W, a)
        if stage_done(log):
            continue
        m, b, env = arm(a)
        sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", WIKI_TEST, "-c", "512", "--chunks", str(KLD_CHUNKS), "-t", "8",
            "--kl-divergence-base", W + "/kld_base_fp16.bin", "--kl-divergence"], log, env, cpus(8))
        mark(log)
    mark(L)


def st_downstream(L):
    for a in ARMS:
        for task, args in (("hellaswag", ["--hellaswag", "--hellaswag-tasks", str(HS_TASKS), "-f",
                                          DATA + "/hellaswag_val_full.txt"]),
                           ("winogrande", ["--winogrande", "-f", DATA + "/winogrande-debiased-eval.csv"])):
            log = "%s/logs/ds_%s_%s.log" % (W, task, a)
            if stage_done(log):
                continue
            m, b, env = arm(a)
            sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-t", "8", "-c", "2048"] + args, log, env, cpus(8))
            mark(log)
    mark(L)


def st_extra(L):
    for a in EXTRA:
        m, b, env = arm(a)
        for task, args in (("hellaswag", ["--hellaswag", "--hellaswag-tasks", str(HS_TASKS), "-f",
                                          DATA + "/hellaswag_val_full.txt"]),
                           ("winogrande", ["--winogrande", "-f", DATA + "/winogrande-debiased-eval.csv"])):
            log = "%s/logs/ds_%s_%s.log" % (W, task, a)
            if not stage_done(log):
                sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-t", "8", "-c", "2048"] + args, log, env, cpus(8))
                mark(log)
        log = "%s/logs/kld_%s.log" % (W, a)
        if not stage_done(log):
            sh([b + "/llama-perplexity"] + OVR + ["-m", m, "-f", WIKI_TEST, "-c", "512", "--chunks", str(KLD_CHUNKS),
                "-t", "8", "--kl-divergence-base", W + "/kld_base_fp16.bin", "--kl-divergence"], log, env, cpus(8))
            mark(log)
    mark(L)


def st_bench(L):
    for a in ARMS:
        m, b, env = arm(a)
        for t in THREADS:
            out = "%s/bench/bench_%s_t%d.jsonl" % (W, a, t)
            log = out.replace(".jsonl", ".log")
            if stage_done(log):
                continue
            os.makedirs(W + "/bench", exist_ok=True)
            open(out, "w").close()
            # stderr -> log, jsonl -> out
            e = dict(os.environ, LD_LIBRARY_PATH=b, **env)
            cmd = ["taskset", "-c", cpus(t), b + "/llama-bench", "-m", m, "-t", str(t), "-p", "128", "-n", "64",
                   "-d", ",".join(map(str, DEPTHS)), "-r", str(REPS), "-o", "jsonl"]
            with open(out, "w") as fo, open(log, "a") as fl:
                fl.write("### %s %s\n" % (env, " ".join(cmd)))
                fl.flush()
                r = subprocess.run(cmd, stdout=fo, stderr=fl, env=e, cwd=W)
            if r.returncode:
                raise SystemExit("bench failed: " + log)
            mark(log)
    mark(L)


def st_sweep(L):
    for r in RANKS:
        for mm in MS:
            a = "sl_r%d_M%d" % (r, mm)  # speed does not depend on calibration (same shapes, same bytes)
            m, b, env = arm(a)
            for t in (4, 8):
                out = "%s/bench/sweep_%s_t%d.jsonl" % (W, a, t)
                log = out.replace(".jsonl", ".log")
                if stage_done(log):
                    continue
                e = dict(os.environ, LD_LIBRARY_PATH=b, **env)
                cmd = ["taskset", "-c", cpus(t), b + "/llama-bench", "-m", m, "-t", str(t), "-p", "0", "-n", "64",
                       "-d", "128", "-r", str(REPS), "-o", "jsonl"]
                with open(out, "w") as fo, open(log, "a") as fl:
                    r_ = subprocess.run(cmd, stdout=fo, stderr=fl, env=e, cwd=W)
                if r_.returncode:
                    raise SystemExit("sweep failed: " + log)
                mark(log)
    mark(L)


GATE_ROUNDS = 8


def st_gate(L):
    """Interleaved A/B/C/D at the gate cell: the shared VM's speed drifts by >10 % over minutes, so sequential
    per-arm runs give unpaired ratios. Each round runs every arm back to back (rotated order); speedups are paired
    per round and summarised by the median."""
    arms = list(ARMS + EXTRA)
    os.makedirs(W + "/bench", exist_ok=True)
    out = W + "/bench/gate_interleaved.jsonl"
    open(out, "w").close()
    for rnd in range(GATE_ROUNDS):
        order = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
        for t in (4, 8):
            for a in order:
                m, b, env = arm(a)
                e = dict(os.environ, LD_LIBRARY_PATH=b, **env)
                r = subprocess.run(["taskset", "-c", cpus(t), b + "/llama-bench", "-m", m, "-t", str(t), "-p", "0",
                                    "-n", "64", "-d", "128", "-r", str(REPS), "-o", "jsonl"],
                                   capture_output=True, text=True, env=e, cwd=W)
                if r.returncode:
                    raise SystemExit("gate bench failed: %s\n%s" % (a, r.stderr[-2000:]))
                j = json.loads(r.stdout.strip().splitlines()[-1])
                with open(out, "a") as f:
                    f.write(json.dumps({"round": rnd, "arm": a, "threads": t, "avg_ts": j["avg_ts"],
                                        "stddev_ts": j["stddev_ts"], "samples_ts": j["samples_ts"],
                                        "test_time": j["test_time"]}) + "\n")
        open(L, "a").write("round %d done %s\n" % (rnd, time.strftime("%H:%M:%S")))
    mark(L)


def st_perf(L):
    ev = "cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,task-clock"
    for a in ARMS:
        log = "%s/logs/perf_%s.log" % (W, a)
        if stage_done(log):
            continue
        m, b, env = arm(a)
        try:  # counters may be unavailable in the KVM guest; that is recorded, not fatal
            sh(["perf", "stat", "-e", ev, "--", "taskset", "-c", "0-3", b + "/llama-bench", "-m", m, "-t", "4", "-p",
                "0", "-n", "64", "-d", "128", "-r", "3", "-o", "jsonl"], log, env)
        except SystemExit as x:
            open(log, "a").write("PERF_FAILED %s\n" % x)
        mark(log)
    mark(L)


STAGES = {"env": st_env, "calib": st_calib, "select": st_select, "dump": st_dump, "ppl": st_ppl, "kld": st_kld,
          "downstream": st_downstream, "extra": st_extra, "gate": st_gate, "bench": st_bench, "sweep": st_sweep, "perf": st_perf}


def cmd_run(stages):
    os.makedirs(W + "/logs", exist_ok=True)
    for s in stages:
        L = "%s/logs/stage_%s.log" % (W, s)
        if stage_done(L):
            print("skip", s, flush=True)
            continue
        print("stage", s, time.strftime("%H:%M:%S"), flush=True)
        STAGES[s](L)
    print("RUN_OK", flush=True)


# ----------------------------------------------------------------------------------------------- recall audit
def cmd_recall(a):
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gguf import GGMLQuantizationType as QT, GGUFReader
    from gguf.quants import dequantize, quantize
    from gguf_repack_head import HEAD, Raw

    def head(path):
        src = Raw(path)
        t = src.tensor(HEAD)
        raw = np.frombuffer(src.data(t), dtype=np.uint8)
        if t["type"] == 1:
            return raw[:N_VOCAB * N_EMBD * 2].view(np.float16).reshape(N_VOCAB, N_EMBD).astype(np.float32)
        qt = QT(t["type"])
        nb = N_VOCAB * N_EMBD // 32 * {QT.Q8_0: 34, QT.Q4_0: 18}[qt]
        return dequantize(raw[:nb].reshape(N_VOCAB, -1), qt).reshape(N_VOCAB, N_EMBD).astype(np.float32)

    E = head(M0)
    Eq = {"q8_0": head(W + "/models/head_q8_0.gguf"), "q4_0": head(W + "/models/head_q4_0.gguf")}
    sides = {}
    for cal in CALS:
        for r in RANKS:
            rd = GGUFReader("%s/models/shortlist_%sr%d.gguf" % (W, cal, r))
            t = {x.name: x for x in rd.tensors}
            v = np.array(t["m11a.v"].data, dtype=np.float32).reshape(r, N_EMBD)
            sk = dequantize(np.array(t["m11a.sketch"].data), QT.Q8_0).reshape(N_VOCAB, r).astype(np.float32)
            sides[(cal, r)] = (v, sk)
    rec_b = 4 * (N_EMBD + a.dump_m)
    raw = np.fromfile(a.dump, dtype=np.uint8)
    assert raw.size % rec_b == 0, "dump size not a multiple of the record size"
    raw = raw.reshape(-1, rec_b)
    H = raw[:, :4 * N_EMBD].copy().view(np.float32)
    CI = raw[:, 4 * N_EMBD:].copy().view(np.int32)
    N = len(H)
    tgt = None
    if a.tokens:  # KLD base file: "_logits_", n_ctx, n_vocab, n_chunk (int32 each), tokens int32[n_chunk*n_ctx]
        with open(a.tokens, "rb") as f:
            assert f.read(8) == b"_logits_"
            n_ctx, n_vocab, n_chunk = np.frombuffer(f.read(12), dtype=np.int32)
            assert n_ctx == 512 and n_vocab == N_VOCAB
            toks = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype=np.int32)
        assert N == DUMP_CHUNKS * 256, "test dump must be %d chunks x 256 outputs, got %d" % (DUMP_CHUNKS, N)
        ci, o = np.arange(N) // 256, np.arange(N) % 256
        tgt = np.where(o < 255, toks[np.minimum(ci * 512 + 256 + o + 1, len(toks) - 1)], -1)

    def topk(L, k):
        p = np.argpartition(-L, k, axis=1)[:, :k]
        return np.take_along_axis(p, np.argsort(-np.take_along_axis(L, p, 1), 1), 1)

    def lse(L):
        mx = L.max(1, keepdims=True)
        return (mx + np.log(np.exp(L - mx).sum(1, keepdims=True)))[:, 0]

    K = (1, 10, 40)
    acc = {}

    def add(key, name, val):
        acc.setdefault(key, {}).setdefault(name, []).append(val)

    BS = 256
    for i0 in range(0, N, BS):
        h = H[i0:i0 + BS]
        Lx = h @ E.T
        tx = topk(Lx, 40)
        tg = tgt[i0:i0 + BS] if tgt is not None else None
        sc = tg >= 0 if tg is not None else None
        if tg is not None:
            add(("exact_fp16",), "nll", (lse(Lx) - Lx[np.arange(len(h)), np.maximum(tg, 0)])[sc])
        for nm, Eh in Eq.items():
            Lq = h @ Eh.T
            tq = topk(Lq, 40)
            for k in K:
                add((nm,), "agree%d" % k, np.array([len(set(tq[j, :k]) & set(tx[j, :k])) / k for j in range(len(h))]))
            if tg is not None:
                add((nm,), "nll", (lse(Lq) - Lq[np.arange(len(h)), np.maximum(tg, 0)])[sc])
            if nm == "q8_0":
                Lq8 = Lq
        h16 = h.astype(np.float16).astype(np.float32)  # ggml_mul_mat(F16 v, F32 h) converts h to F16
        for (cal, r), (v, sk) in sides.items():
            z = h16 @ v.T
            zq = dequantize(quantize(z, QT.Q8_0), QT.Q8_0).reshape(z.shape)  # activation q8_0, as ggml does
            s = zq @ sk.T
            for M in MS:
                S = np.argpartition(-s, M - 1, axis=1)[:, :M]
                inS = np.zeros_like(s, dtype=bool)
                np.put_along_axis(inS, S, True, 1)
                key = (cal, r, M)
                for k in K:
                    add(key, "recall%d" % k, np.take_along_axis(inS, tx[:, :k], 1).mean(1))
                F = np.where(inS, Lq8, s)  # deployed fallback logits: exact Q8_0 on the shortlist, stage-1 elsewhere
                tf = topk(F, 40)
                for k in K:
                    add(key, "final_agree%d" % k,
                        np.array([len(set(tf[j, :k]) & set(tx[j, :k])) / k for j in range(len(h))]))
                if tg is not None:
                    hit = inS[np.arange(len(h)), np.maximum(tg, 0)]
                    add(key, "nll_fallback", (lse(F) - F[np.arange(len(h)), np.maximum(tg, 0)])[sc])
                    R = np.where(inS, Lq8, -np.inf)
                    add(key, "nll_restricted_hits", (lse(R) - R[np.arange(len(h)), np.maximum(tg, 0)])[sc & hit])
                    add(key, "target_in_shortlist", hit[sc].astype(np.float64))
                if a.cpp_sidecar == "shortlist_%sr%d.gguf" % (cal, r) and M == a.dump_m:
                    ci_ = CI[i0:i0 + BS]
                    add(key, "cpp_set_overlap", np.array([len(set(ci_[j]) & set(S[j])) / M for j in range(len(h))]))
        print("recall", i0 + len(h), "/", N, flush=True)

    def red(d):
        o = {}
        for n, xs in d.items():
            x = np.concatenate(xs)
            if n.startswith("nll"):
                o[n] = {"mean": float(x.mean()), "ppl": float(np.exp(x.mean())), "n": int(x.size)}
            else:
                o[n] = float(x.mean())
        return o

    out = {"n_tokens": N, "n_scored_targets": int((tgt >= 0).sum()) if tgt is not None else 0,
           "dump": os.path.basename(a.dump), "dump_m": a.dump_m, "cpp_sidecar": a.cpp_sidecar,
           "heads": {k[0]: red(v) for k, v in acc.items() if len(k) == 1}, "shortlist": []}
    for (cal, r) in sides:
        for M in MS:
            d = red(acc[(cal, r, M)])
            out["shortlist"].append({
                "cal": cal, "r": r, "M": M, "recall": {str(k): d["recall%d" % k] for k in K},
                "final_agree": {str(k): d["final_agree%d" % k] for k in K},
                "head_bytes_per_tok": N_VOCAB * r // 32 * 34 + 2 * N_EMBD * r + M * ROW_Q8,
                **{k: d[k] for k in d if not k.startswith(("recall", "final_agree"))}})
    json.dump(out, open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------------------------- report
def pct(x, q):
    import numpy as np
    return float(np.percentile(np.asarray(x, dtype=np.float64), q))


def bench_cells(path):
    import numpy as np
    cells = []
    for ln in open(path):
        if not ln.strip().startswith("{"):
            continue
        j = json.loads(ln)
        ts = np.array(j["samples_ts"], dtype=np.float64)
        ns = np.array(j["samples_ns"], dtype=np.float64)
        n_tok = j["n_prompt"] or j["n_gen"]
        lat_ms = ns / 1e6 / (n_tok if j["n_gen"] else 1)  # tg: ms/token ; pp: ms per pp128 batch
        cells.append({"test": "pp128" if j["n_prompt"] else "tg64", "threads": j["n_threads"], "depth": j["n_depth"],
                      "reps": int(ts.size), "ts_mean": float(ts.mean()), "ts_sd": float(ts.std(ddof=1)),
                      "ts_p50": pct(ts, 50), "lat_ms_p50": pct(lat_ms, 50), "lat_ms_p95": pct(lat_ms, 95),
                      "lat_unit": "ms/token" if j["n_gen"] else "ms/pp128", "model_size": j["model_size"],
                      "samples_ts": ts.tolist()})
    return cells


def parse_ppl(log):
    t = open(log).read()
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", t)
    return {"ppl": float(m[1]), "ppl_se": float(m[2])} if m else None


def parse_kld(log):
    t = open(log).read()
    o = {}
    for k, pat in (("kld_mean", r"Mean\s+KLD:\s+([-\d.]+)"), ("same_top1_pct", r"Same top p:\s+([\d.]+)"),
                   ("ppl_ratio", r"Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s+([\d.]+)"),
                   ("kld_p99", r"99\.0%\s+KLD:\s+([-\d.]+)")):
        m = re.search(pat, t)
        o[k] = float(m[1]) if m else None
    return o


def parse_ds(log, task):
    t = open(log).read()
    res = []
    if task == "hellaswag":
        prev = 0
        for m in re.finditer(r"^(\d+)\t([\d.]+)%\t\[", t, re.M):
            i, accv = int(m[1]), float(m[2])
            c = round(accv * i / 100.0)
            res.append(c - prev)
            prev = c
    else:
        for m in re.finditer(r"^(\d+)\t[\d.]+\t\s*[-\d.]+\s+[-\d.]+\s+(\d)\s+(\d)\s*$", t, re.M):
            res.append(int(m[2] == m[3]))
    return res


def cmd_report(out_dir):
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    ver = json.load(open(W + "/versions.json"))
    stream = [json.loads(l) for l in open(W + "/stream.jsonl") if l.startswith("{")]
    bench = {a: {t: bench_cells("%s/bench/bench_%s_t%d.jsonl" % (W, a, t)) for t in THREADS} for a in ARMS}
    sweep = {}
    for p in sorted(glob.glob(W + "/bench/sweep_*.jsonl")):
        nm = os.path.basename(p)[6:-6]
        sweep[nm] = bench_cells(p)
    ppl = {os.path.basename(p)[4:-4]: parse_ppl(p) for p in sorted(glob.glob(W + "/logs/ppl_*.log"))}
    kld = {a: parse_kld("%s/logs/kld_%s.log" % (W, a)) for a in ARMS[1:] + EXTRA}
    ds = {a: {task: parse_ds("%s/logs/ds_%s_%s.log" % (W, task, a), task) for task in ("hellaswag", "winogrande")}
          for a in ARMS + EXTRA}
    rec = json.load(open(W + "/shortlist_recall.json"))
    sel = json.load(open(W + "/recall_select.json"))
    prim = json.load(open(W + "/primary.json"))
    sk_info = {k: json.load(open(W + "/models/sketch_%sinfo.json" % k)) for k in ("", "cal_")}
    perf = {a: open("%s/logs/perf_%s.log" % (W, a)).read().split("Performance counter stats")[-1][:1500]
            for a in ARMS}

    def cell(a, t, d, test):
        return next(c for c in bench[a][t] if c["depth"] == d and c["test"] == test)

    # bytes per decoded token (weights + KV at depth); body = file - head
    models = ver["models"]
    head_b = {"fp16": N_VOCAB * N_EMBD * 2, "q8_0": N_VOCAB * N_EMBD // 32 * 34, "q4_0": N_VOCAB * N_EMBD // 32 * 18}
    body_b = models["ggml-model-i2_s.gguf"]["bytes"] - head_b["fp16"] - 8351360  # minus header (abs_offset)
    sl_pick = prim["pick"]
    head_b["sl"] = sl_pick["head_bytes_per_tok"]
    bpt = {a: {"head": head_b[a], "body": body_b, **{"kv_d%d" % d: KV_BYTES_PER_CTX_TOK * d for d in DEPTHS}}
           for a in ARMS}
    base_ppl, base_ds = ppl["fp16"]["ppl"], {k: np.array(v) for k, v in ds["fp16"].items()}

    def ds_delta(a):
        o = {}
        for task in ("hellaswag", "winogrande"):
            x, y = np.array(ds[a][task]), base_ds[task]
            n = min(len(x), len(y))
            dlt = x[:n].astype(float) - y[:n]
            o[task] = {"n": n, "acc": float(x[:n].mean() * 100), "acc_fp16": float(y[:n].mean() * 100),
                       "delta_pp": float(dlt.mean() * 100), "paired_se_pp": float(dlt.std(ddof=1) / n ** .5 * 100),
                       "discordant": int((dlt != 0).sum())}
        return o

    summ = {"arms": {}, "gates": {}}
    for a in ARMS:
        sp = {"%dT_d%d" % (t, d): cell(a, t, d, "tg64")["ts_mean"] / cell("fp16", t, d, "tg64")["ts_mean"]
              for t in THREADS for d in DEPTHS}
        spp = {"%dT_d%d" % (t, d): cell(a, t, d, "pp128")["ts_mean"] / cell("fp16", t, d, "pp128")["ts_mean"]
               for t in THREADS for d in DEPTHS}
        summ["arms"][a] = {"tg64_speedup": sp, "pp128_speedup": spp, "ppl": ppl[a],
                           "ppl_rel_pct": (ppl[a]["ppl"] / base_ppl - 1) * 100,
                           "downstream": ds_delta(a), "kld": kld.get(a), "bytes_per_tok": bpt[a]}
    summ["exploratory"] = {a: {"downstream": ds_delta(a), "kld": kld[a], "ppl": ppl.get(a),
                               "ppl_rel_pct": (ppl[a]["ppl"] / base_ppl - 1) * 100 if ppl.get(a) else None}
                           for a in EXTRA}
    import statistics
    gate = [json.loads(l) for l in open(W + "/bench/gate_interleaved.jsonl")]
    gsum = {}
    for t in (4, 8):
        base = {g["round"]: g["avg_ts"] for g in gate if g["arm"] == "fp16" and g["threads"] == t}
        for a in ARMS + EXTRA:
            rs = [g["avg_ts"] / base[g["round"]] for g in gate if g["arm"] == a and g["threads"] == t]
            ts = [g["avg_ts"] for g in gate if g["arm"] == a and g["threads"] == t]
            gsum["%s_%dT" % (a, t)] = {"rounds": len(rs), "speedup_median": statistics.median(rs),
                                       "speedup_min": min(rs), "speedup_max": max(rs),
                                       "tok_s_median": statistics.median(ts), "tok_s_min": min(ts), "tok_s_max": max(ts),
                                       "per_round_speedup": rs}
    summ["gate_interleaved_d128_tg64"] = gsum
    G = summ["gates"]
    for a in ("q8_0", "q4_0"):
        s = summ["arms"][a]
        sp, pr, dd = gsum[a + "_4T"]["speedup_median"], s["ppl_rel_pct"], max(-x["delta_pp"] for x in s["downstream"].values())
        G["H1_" + a] = {"speedup_4T_d128": sp, "speedup_4T_d128_sequential_matrix": s["tg64_speedup"]["4T_d128"],
                        "ppl_rel_pct": pr, "max_downstream_drop_pp": dd,
                        "pass": sp >= 1.25 and pr <= 1.0 and dd <= 1.0, "astra_min_1p15": sp >= 1.15,
                        "kill_cond": sp < 1.10 or pr > 2.0}
    h1p = any(G["H1_" + a]["pass"] for a in ("q8_0", "q4_0"))
    h1k = all(G["H1_" + a]["kill_cond"] for a in ("q8_0", "q4_0"))
    G["H1"] = "PASS" if h1p else ("KILL" if h1k else "NEITHER (no PASS, no KILL)")
    s = summ["arms"]["sl"]
    ptest = next(c for c in rec["shortlist"] if "shortlist_%sr%d.gguf" % (c["cal"], c["r"]) == prim["sidecar"]
                 and c["M"] == prim["M"])
    sp, r40 = gsum["sl_4T"]["speedup_median"], ptest["recall"]["40"]
    dd = max(-x["delta_pp"] for x in s["downstream"].values())
    G["H2"] = {"config": prim["sidecar"] + " M=%d" % prim["M"], "speedup_4T_d128": sp,
               "speedup_4T_d128_sequential_matrix": s["tg64_speedup"]["4T_d128"], "top40_recall_test": r40,
               "max_downstream_drop_pp": dd, "ppl_rel_pct": s["ppl_rel_pct"],
               "verdict": "PASS" if (sp >= 1.70 and r40 >= 0.99 and dd <= 1.0) else
               ("KILL" if (sp < 1.30 or r40 < 0.97) else "NEITHER (no PASS, no KILL)")}
    summ["primary"] = prim
    summ["stream"] = stream
    summ["sketch_info"] = sk_info
    summ["sweep_speed_4T_d128"] = {k[:-3]: v[0]["ts_mean"] / cell("fp16", 4, 128, "tg64")["ts_mean"]
                                   for k, v in sweep.items() if k.endswith("_t4")}
    summ["sweep_speed_8T_d128"] = {k[:-3]: v[0]["ts_mean"] / cell("fp16", 8, 128, "tg64")["ts_mean"]
                                   for k, v in sweep.items() if k.endswith("_t8")}

    json.dump(ver, open(out_dir + "/versions.json", "w"), indent=1)
    json.dump({"bench": bench, "sweep": sweep}, open(out_dir + "/bench_raw.json", "w"), indent=1)
    json.dump(ppl, open(out_dir + "/ppl_raw.json", "w"), indent=1)
    json.dump({"per_task_correct": ds, "kld": kld, "perf_stat_tail": perf}, open(out_dir + "/downstream_raw.json", "w"),
              indent=1)
    json.dump({"test": rec, "selection_train_tail": sel, "primary": prim}, open(out_dir + "/shortlist_recall.json", "w"),
              indent=1)
    json.dump(summ, open(out_dir + "/summary.json", "w"), indent=1)

    # ---- markdown tables
    L = ["# M11a report tables (generated by bench_m11a_head_diet.py report; do not edit)\n"]
    L.append("## STREAM-style read bandwidth (roof512 bw, pinned)\n\n| threads | GB/s (each rep) |\n|---|---|")
    for t in THREADS:
        L.append("| %d | %s |" % (t, ", ".join("%.1f" % x["read_GBps"] for x in stream if x["threads"] == t)))
    for test in ("tg64", "pp128"):
        L.append("\n## %s: tok/s mean ± sd (p50 / p95 latency, %s), %d reps\n" %
                 (test, "ms/token" if test == "tg64" else "ms per pp128", REPS))
        L.append("| arm | " + " | ".join("%dT d=%d" % (t, d) for t in THREADS for d in DEPTHS) + " |")
        L.append("|---" * (1 + len(THREADS) * len(DEPTHS)) + "|")
        for a in ARMS:
            row = []
            for t in THREADS:
                for d in DEPTHS:
                    c = cell(a, t, d, test)
                    row.append("%.2f ± %.2f (%.1f / %.1f)" % (c["ts_mean"], c["ts_sd"], c["lat_ms_p50"], c["lat_ms_p95"]))
            L.append("| %s | %s |" % (a, " | ".join(row)))
        L.append("\n| speedup vs fp16 | " + " | ".join("%dT d=%d" % (t, d) for t in THREADS for d in DEPTHS) + " |")
        L.append("|---" * (1 + len(THREADS) * len(DEPTHS)) + "|")
        for a in ARMS[1:]:
            k = "tg64_speedup" if test == "tg64" else "pp128_speedup"
            L.append("| %s | %s |" % (a, " | ".join("%.3f×" % summ["arms"][a][k]["%dT_d%d" % (t, d)]
                                                    for t in THREADS for d in DEPTHS)))
    L.append("\n## GATE CELL, interleaved A/B (tg64, d=128, %d rounds x %d reps, arm order rotated each round)\n\n"
             "| arm | 4T tok/s median [min, max] | 4T speedup median [min, max] | 8T tok/s median [min, max] | "
             "8T speedup median [min, max] |\n|---|---|---|---|---|" % (GATE_ROUNDS, REPS))
    for a in ARMS + EXTRA:
        g4, g8 = gsum[a + "_4T"], gsum[a + "_8T"]
        L.append("| %s | %.2f [%.2f, %.2f] | %.3f× [%.3f, %.3f] | %.2f [%.2f, %.2f] | %.3f× [%.3f, %.3f] |" % (
            a, g4["tok_s_median"], g4["tok_s_min"], g4["tok_s_max"], g4["speedup_median"], g4["speedup_min"],
            g4["speedup_max"], g8["tok_s_median"], g8["tok_s_min"], g8["tok_s_max"], g8["speedup_median"],
            g8["speedup_min"], g8["speedup_max"]))
    L.append("\n## Bytes streamed per decoded token (MB)\n\n| arm | head | body (I2_S + norms) | total d=128 | "
             "total d=1024 | total d=4096 | bandwidth ceiling vs fp16 (d=128) |\n|---|---|---|---|---|---|---|")
    for a in ARMS:
        b = bpt[a]
        tot = lambda d, b=b: (b["head"] + b["body"] + b["kv_d%d" % d]) / 1e6
        L.append("| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f× |" % (
            a, b["head"] / 1e6, b["body"] / 1e6, tot(128), tot(1024), tot(4096),
            (bpt["fp16"]["head"] + body_b + KV_BYTES_PER_CTX_TOK * 128) / (b["head"] + body_b + KV_BYTES_PER_CTX_TOK * 128)))
    L.append("\n## WikiText-2 test PPL (ctx 512, first %d chunks, identical for all arms)\n\n| arm | PPL ± se | Δ vs fp16 |"
             "\n|---|---|---|" % PPL_CHUNKS)
    for a, v in ppl.items():
        if v:
            L.append("| %s | %.4f ± %.4f | %+.3f%% |" % (a, v["ppl"], v["ppl_se"], (v["ppl"] / base_ppl - 1) * 100))
    L.append("\n## End-to-end logit agreement vs FP16 model (llama-perplexity --kl-divergence, %d chunks)\n\n"
             "| arm | mean KLD | 99%% KLD | same top-1 %% | PPL(Q)/PPL(base) |\n|---|---|---|---|---|" % KLD_CHUNKS)
    for a, v in kld.items():
        L.append("| %s | %s | %s | %s | %s |" % (a, v["kld_mean"], v["kld_p99"], v["same_top1_pct"], v["ppl_ratio"]))
    L.append("\n## Head-only top-k agreement vs exact FP16 head on identical hidden states (%d WikiText-2 test tokens)\n\n"
             "| head | top-1 | top-10 | top-40 | head-only PPL |\n|---|---|---|---|---|" % rec["n_tokens"])
    for nm, v in rec["heads"].items():
        L.append("| %s | %s | %s | %s | %.4f |" % (nm, *["%.4f" % v["agree%d" % k] if "agree%d" % k in v else "1"
                                                     for k in (1, 10, 40)], v["nll"]["ppl"]))
    L.append("\n## Shortlist sweep on WikiText-2 TEST hidden states (%d tokens; recall = share of exact FP16 top-k inside "
             "the shortlist; final = top-k agreement after exact Q8_0 rerank)\n" % rec["n_tokens"])
    L.append("| sketch | r | M | head MB/tok | recall@1 | recall@10 | recall@40 | final top-1 | final top-10 | final top-40 |"
             " target∈S | PPL fallback | PPL restricted (hits only) | C++/numpy set overlap |\n" + "|---" * 14 + "|")
    for c in rec["shortlist"]:
        L.append("| %s | %d | %d | %.1f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %s |" % (
            "calibrated" if c["cal"] else "plain SVD", c["r"], c["M"], c["head_bytes_per_tok"] / 1e6,
            c["recall"]["1"], c["recall"]["10"], c["recall"]["40"], c["final_agree"]["1"], c["final_agree"]["10"],
            c["final_agree"]["40"], c["target_in_shortlist"], c["nll_fallback"]["ppl"], c["nll_restricted_hits"]["ppl"],
            "%.5f" % c["cpp_set_overlap"] if "cpp_set_overlap" in c else "–"))
    L.append("\n## Shortlist speed sweep (tg64, d=128, %d reps), speedup vs fp16\n\n| config | 4T | 8T |\n|---|---|---|" % REPS)
    for k in sorted(summ["sweep_speed_4T_d128"]):
        L.append("| %s | %.3f× | %.3f× |" % (k, summ["sweep_speed_4T_d128"][k], summ["sweep_speed_8T_d128"].get(k, float("nan"))))
    L.append("\n## Downstream (paired, identical tasks; Δ = arm − fp16)\n\n| arm | HellaSwag acc | Δ pp (paired se) | "
             "WinoGrande acc | Δ pp (paired se) |\n|---|---|---|---|---|")
    for a in ARMS + EXTRA:
        d = (summ["arms"].get(a) or summ["exploratory"][a])["downstream"]
        L.append("| %s | %.2f (n=%d) | %+.2f (%.2f) | %.2f (n=%d) | %+.2f (%.2f) |" % (
            a, d["hellaswag"]["acc"], d["hellaswag"]["n"], d["hellaswag"]["delta_pp"], d["hellaswag"]["paired_se_pp"],
            d["winogrande"]["acc"], d["winogrande"]["n"], d["winogrande"]["delta_pp"], d["winogrande"]["paired_se_pp"]))
    L.append("\n## Gates\n\n```json\n%s\n```" % json.dumps(G, indent=1))
    L.append("\n## perf stat (4T, tg64 d=128, 3 reps + warmup; whole llama-bench process)\n")
    for a in ARMS:
        L.append("### %s\n```\n%s\n```" % (a, perf[a].strip()))
    open(out_dir + "/report_tables.md", "w").write("\n".join(L) + "\n")
    print(json.dumps(G, indent=1))


# ----------------------------------------------------------------------------------------------- manifest
REQUIRED = ["versions.json", "bench_raw.json", "ppl_raw.json", "downstream_raw.json", "shortlist_recall.json",
            "summary.json", "report_tables.md", "logs/bench/gate_interleaved.jsonl"]
WG_TASKS = 1267


def required_cells(d):
    import math
    import statistics
    miss = [f for f in REQUIRED if not os.path.exists(os.path.join(d, f))]
    if miss:
        return ["file:" + f for f in miss]
    b = json.load(open(d + "/bench_raw.json"))["bench"]
    for a in ARMS:
        for t in THREADS:
            cs = b.get(a, {}).get(str(t), [])
            for dd in DEPTHS:
                for test in ("pp128", "tg64"):
                    c = [x for x in cs if x["depth"] == dd and x["test"] == test]
                    if not c or c[0]["reps"] < REPS or len(c[0].get("samples_ts", [])) < REPS \
                            or not all(math.isfinite(v) for v in c[0]["samples_ts"]):
                        miss.append("bench:%s/%dT/d%d/%s" % (a, t, dd, test))
    # Interleaved gate log: exact 8 rounds x {4, 8}T x (ARMS + EXTRA) = 80 distinct records, >= 5 finite samples each
    gpath = os.path.join(d, "logs/bench/gate_interleaved.jsonl")
    gate_rows = [json.loads(ln) for ln in open(gpath) if ln.strip().startswith("{")]
    seen_gate = {}
    for g in gate_rows:
        key = (g.get("round"), g.get("threads"), g.get("arm"))
        samps = g.get("samples_ts", [])
        if len(samps) >= REPS and all(math.isfinite(v) for v in samps) and math.isfinite(g.get("avg_ts", float("nan"))):
            seen_gate[key] = g
    for rnd in range(GATE_ROUNDS):
        for t in (4, 8):
            for a in ARMS + EXTRA:
                if (rnd, t, a) not in seen_gate:
                    miss.append("gate_interleaved:r%d/%dT/%s" % (rnd, t, a))
    p = json.load(open(d + "/ppl_raw.json"))
    miss += ["ppl:" + a for a in ARMS if not p.get(a) or not math.isfinite(p[a].get("ppl", float("nan")))]
    ds = json.load(open(d + "/downstream_raw.json"))["per_task_correct"]
    for a in ARMS + EXTRA:
        if len(ds.get(a, {}).get("hellaswag", [])) != HS_TASKS:
            miss.append("hellaswag:" + a)
        if len(ds.get(a, {}).get("winogrande", [])) != WG_TASKS:
            miss.append("winogrande:" + a)
    rec_all = json.load(open(d + "/shortlist_recall.json"))
    r = rec_all["test"]
    if r["n_tokens"] < 2000 or len(r["shortlist"]) != len(RANKS) * len(MS) * len(CALS):
        miss.append("recall")
    s = json.load(open(d + "/summary.json"))
    G = s.get("gates", {})
    if "H1" not in G or "H2" not in G:
        miss.append("gates")
        return miss
    # Independently recompute H1 & H2 verdicts from archived raw files and assert agreement with summary.json
    if not any(x.startswith(("gate_interleaved:", "ppl:", "hellaswag:", "winogrande:", "recall")) for x in miss):
        base_4 = {rnd: seen_gate[(rnd, 4, "fp16")]["avg_ts"] for rnd in range(GATE_ROUNDS)}
        base_ppl = p["fp16"]["ppl"]
        base_hs, base_wg = ds["fp16"]["hellaswag"], ds["fp16"]["winogrande"]
        def max_drop(arm_name):
            dh = (sum(ds[arm_name]["hellaswag"]) - sum(base_hs)) / HS_TASKS * 100.0
            dw = (sum(ds[arm_name]["winogrande"]) - sum(base_wg)) / WG_TASKS * 100.0
            return max(-dh, -dw)
        h1_p, h1_k = [], []
        for a in ("q8_0", "q4_0"):
            sp = statistics.median(seen_gate[(rnd, 4, a)]["avg_ts"] / base_4[rnd] for rnd in range(GATE_ROUNDS))
            pr = (p[a]["ppl"] / base_ppl - 1.0) * 100.0
            dd = max_drop(a)
            h1_p.append(sp >= 1.25 and pr <= 1.0 and dd <= 1.0)
            h1_k.append(sp < 1.10 or pr > 2.0)
            if abs(sp - G.get("H1_" + a, {}).get("speedup_4T_d128", -1)) > 1e-6:
                miss.append("gate_mismatch:H1_" + a)
        exp_h1 = "PASS" if any(h1_p) else ("KILL" if all(h1_k) else "NEITHER (no PASS, no KILL)")
        if G.get("H1") != exp_h1:
            miss.append("gate_mismatch:H1")
        prim = rec_all["primary"]
        ptest = next(c for c in r["shortlist"] if "shortlist_%sr%d.gguf" % (c["cal"], c["r"]) == prim["sidecar"]
                     and c["M"] == prim["M"])
        sp_sl = statistics.median(seen_gate[(rnd, 4, "sl")]["avg_ts"] / base_4[rnd] for rnd in range(GATE_ROUNDS))
        r40 = ptest["recall"]["40"]
        dd_sl = max_drop("sl")
        exp_h2 = "PASS" if (sp_sl >= 1.70 and r40 >= 0.99 and dd_sl <= 1.0) else (
            "KILL" if (sp_sl < 1.30 or r40 < 0.97) else "NEITHER (no PASS, no KILL)")
        if G.get("H2", {}).get("verdict") != exp_h2 or abs(sp_sl - G.get("H2", {}).get("speedup_4T_d128", -1)) > 1e-6:
            miss.append("gate_mismatch:H2")
    return miss


def manifest(d, models_json=None):
    files = {}
    for root, _, fs in os.walk(d):
        for f in sorted(fs):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, d)
            if rel == "manifest.json":
                continue
            files[rel] = {"bytes": os.path.getsize(p), "sha256": sh256(p)}
    ver = json.load(open(os.path.join(d, "versions.json")))
    m = {"files": files, "models_not_committed": ver.get("models", {}),
         "note": "GGUF files are not committed; regenerate with tools/m11a_head_diet/gguf_repack_head.py and compare sha256"}
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"), indent=1, sort_keys=True)
    print("manifest: %d files" % len(files))


def verify(d):
    m = json.load(open(os.path.join(d, "manifest.json")))
    bad = []
    for rel, v in m["files"].items():
        p = os.path.join(d, rel)
        if not os.path.exists(p) or os.path.getsize(p) != v["bytes"] or sh256(p) != v["sha256"]:
            bad.append(rel)
    extra = [os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs
             if os.path.relpath(os.path.join(r, f), d) not in m["files"] and f != "manifest.json"]
    home = "/" + "Users" + "/"  # macOS home prefix; built so this file itself never contains it
    scan_list = list(m["files"]) + ["manifest.json"]
    leaks = [rel for rel in scan_list if home in open(os.path.join(d, rel), errors="ignore").read()]
    miss = required_cells(d)
    print(json.dumps({"mismatches": bad, "unlisted": extra, "home_path_leaks": leaks, "missing_cells": miss,
                      "n_files": len(m["files"]), "gates_recomputed_match": not any(x.startswith("gate_mismatch:") for x in miss)}, indent=1))
    return 1 if (bad or extra or leaks or miss) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--verify-manifest")
    sp = ap.add_subparsers(dest="cmd")
    r = sp.add_parser("run")
    r.add_argument("stages", nargs="+", choices=list(STAGES))
    c = sp.add_parser("recall")
    c.add_argument("--dump", required=True)
    c.add_argument("--dump-m", type=int, required=True)
    c.add_argument("--tokens")
    c.add_argument("--cpp-sidecar", default="")
    c.add_argument("--out", required=True)
    p = sp.add_parser("report")
    p.add_argument("out_dir")
    a = ap.parse_args()
    if a.manifest:
        return manifest(a.manifest)
    if a.verify_manifest:
        return verify(a.verify_manifest)
    if a.cmd == "run":
        return cmd_run(a.stages)
    if a.cmd == "recall":
        return cmd_recall(a)
    if a.cmd == "report":
        return cmd_report(a.out_dir)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
