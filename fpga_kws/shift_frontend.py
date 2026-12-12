#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M7 zero-multiply audio front-end (integer reference, the spec the RTL / RV32 / wasm targets must match).

  mic      : 1-bit PDM @ 1.024 MHz (simulated here by a float 2nd-order sigma-delta, c/pdm_sdm.c: that is the
             microphone, not part of the deployed algorithm)
  pdm_cic  : 3rd-order CIC, R=64, integrators per bit, combs per output, pcm = sat16(c3 >> 2)   (add/sub/shift)
  preemph  : p[n] = x[n] - x[n-1] + (x[n-1] >> 4)                                              (add/sub/shift)
  frame    : N=512 samples, hop 256 (16 ms), 1 s clip padded to CLIP=16640 samples -> T=64 frames
  fft      : MODE=fft (hero): 512-pt radix-2 DIT FFT, bit-reversed load, twiddle products = 3-term CSD
             constants (sum of 3 signed rounding right shifts): 0 multipliers                    (add/sub/shift)
             A_k = (|re_k| + |im_k|) >> 4 (L1 magnitude), E_b = sum of A_k over NB mel-spaced bin bands
  fwht     : MODE=fwht (the original spec, falsified by the front-end sanity check: -4..-7 pp vs log-Mel):
             natural-order Walsh-Hadamard butterflies, sequency had(s) = bitrev9(gray(s)), E_b = sum |W| >> 3
  log2     : L = 8*floor_log2(E) + 3 mantissa bits below the MSB; f = clip(L - OFF, -127, 127)  (compare/select)
  delta    : d = (f[t] - f[t-1]) >> 1, f[-1] = 0                                                (sub/shift)
  output   : int8 frame vector, interleaved (f_0, d_0, f_1, d_1, ...)  -> F = 2*NB

Every op in the deployed path is add / sub / shift / compare / select: 0 multiplies, 0 floats.
float is used only for (a) the mic simulator and (b) the float log-Mel / MFCC baselines (arm 2 / arm 3).
"""
from __future__ import annotations

import ctypes
import math
import os

import numpy as np

FS, N, HOP, CLIP = 16000, 512, 256, 16640
T = (CLIP - N) // HOP + 1  # 64
NB = int(os.environ.get("KWS_NB", "24"))
OFF = int(os.environ.get("KWS_OFF", "96"))
PRE = int(os.environ.get("KWS_PRE", "1"))
MODE = os.environ.get("KWS_MODE", "fft")  # "fft" (hero, shift-add FFT) | "fwht" (spec arm, falsified in sanity)
WIN = int(os.environ.get("KWS_WIN", "0"))  # 0-mul window: 2-term CSD Hann, x*w = (x>>a) +- (x>>b)
ESH = 3          # |W| >> 3 before band accumulation (keeps every band sum < 2^31, see self_test)
R_CIC = 64
HERE = os.path.dirname(os.path.abspath(__file__))


def band_edges(nb=NB, f_lo=60.0):
    mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    m = np.linspace(mel(f_lo), mel(FS / 2), nb + 1)
    s = np.round((700.0 * (10 ** (m / 2595.0) - 1.0)) / (FS / (2 * N))).astype(int)
    for i in range(1, nb + 1):
        s[i] = max(s[i], s[i - 1] + 1)
    s[-1] = N
    return s  # band b = sequency [s[b], s[b+1])


def had_of_seq(s):
    g = s ^ (s >> 1)
    return int(f"{g:09b}"[::-1], 2)


HAD = np.array([had_of_seq(s) for s in range(N)])
EDGES = band_edges()


# ----------------------------------------------------------------------------------------- integer path
def _win_codes():
    """2-term CSD of a periodic Hann window: w[n] ~ 2^-a + s 2^-b (a,b in 0..12, s in -1,0,1); offline table."""
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
    best = np.zeros((N, 3), dtype=np.int64)
    for n in range(N):
        cands = [(abs(w[n]), 64, 0, 64)] + [(abs(w[n] - 2.0 ** -a - s * 2.0 ** -b), a, s, b)
                                            for a in range(13) for b in range(a + 1, 14) for s in (-1, 0, 1)]
        _, a, s, b = min(cands)
        best[n] = (a, s, b)
    return best


WCODE = _win_codes()


def rsh(x, k):  # round-half-up arithmetic right shift (k >= 0); k >= 63 -> 0 for the |x| < 2^31 used here
    k = np.minimum(np.asarray(k, dtype=np.int64), 62)
    half = np.where(k > 0, np.left_shift(np.int64(1), np.maximum(k - 1, 0)), 0)
    return np.right_shift(x + half, k)


def win_csd(fr):
    a, s, b = WCODE[:, 0], WCODE[:, 1], WCODE[:, 2]
    return rsh(fr, a) + np.where(s > 0, rsh(fr, b), np.where(s < 0, -rsh(fr, b), 0))


def preemph(x):
    """x int64 (B, n) -> (B, n), x[-1] = 0."""
    if not PRE:
        return x
    xp = np.concatenate([np.zeros_like(x[:, :1]), x[:, :-1]], 1)
    return x - xp + (xp >> 4)


def fwht(fr):
    """(..., 512) int64 natural (Sylvester) order, unnormalised: in-place butterflies, h = 1, 2, ..., 256."""
    sh = fr.shape
    h = 1
    while h < N:
        v = fr.reshape(*sh[:-1], N // (2 * h), 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        fr = np.stack([a + b, a - b], -2).reshape(sh)
        h *= 2
    return fr


def floor_log2(e):  # comparisons + adds only
    return sum((e >= (np.int64(1) << i)).astype(np.int64) for i in range(1, 40))


def log2q(e):
    """L = 8*floor_log2(e) + 3 bits below the MSB (0 for e == 0)."""
    fl = floor_log2(e)
    ep = e << 3
    mant = (ep >> fl) & 7
    return (fl << 3) + mant


# ---- shift-add FFT (hero front-end): radix-2 DIT, 512 points, twiddles = 3-term CSD constants (shifts + adds)
def bin_edges(nb=NB, f_lo=60.0):
    """NB mel-spaced bands over FFT bins 0..256 (31.25 Hz/bin); band b = bins [e[b], e[b+1])."""
    mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    m = np.linspace(mel(f_lo), mel(FS / 2), nb + 1)
    e = np.round((700.0 * (10 ** (m / 2595.0) - 1.0)) / (FS / N)).astype(int)
    for i in range(1, nb + 1):
        e[i] = max(e[i], e[i - 1] + 1)
    e[-1] = N // 2 + 1
    return e


def csd3(v, terms=3, emax=14):
    """greedy signed-power-of-two expansion of a constant |v| <= 1: [(sign, e)], value = sum sign * 2^-e."""
    out, r = [], float(v)
    for _ in range(terms):
        if abs(r) < 2.0 ** -(emax + 1):
            break
        e = int(min(emax, max(0, round(-math.log2(abs(r))))))
        s = 1 if r > 0 else -1
        out.append((s, e))
        r -= s * 2.0 ** -e
    return out + [(0, 0)] * (terms - len(out))


def _csd3_best(vals, emax=14):
    """exhaustive nearest sum of <= 3 signed powers of two 2^-e (e = 0..emax) to each value (offline table build)."""
    opts = [(0, 0)] + [(s, e) for e in range(emax + 1) for s in (1, -1)]
    ov = np.array([s * 2.0 ** -e for s, e in opts])
    tot = ov[:, None, None] + ov[None, :, None] + ov[None, None, :]
    flat = tot.reshape(-1)
    out = []
    for v in vals:
        i = int(np.argmin(np.abs(flat - v)))
        a, b, c = np.unravel_index(i, tot.shape)
        out.append([opts[a], opts[b], opts[c]])
    return np.array(out)


def _tw_tables():
    th = 2 * np.pi * np.arange(N // 2) / N
    c = _csd3_best(np.cos(th))   # (256, 3, 2) (sign, e)
    s = _csd3_best(np.sin(th))
    return c[..., 0], c[..., 1], s[..., 0], s[..., 1]


TW_CS, TW_CE, TW_SS, TW_SE = _tw_tables()
BITREV = np.array([int(f"{n:09b}"[::-1], 2) for n in range(N)])
FEDGES = bin_edges()
FSH = 4  # (|re| + |im|) >> 4 before band accumulation


def _t_rsh(x, e):
    import torch
    half = torch.where(e > 0, torch.ones_like(e) << (e - 1).clamp(min=0), torch.zeros_like(e))
    return (x + half) >> e


def fft_csd_int(fr):
    """exact integer shift-add FFT. fr int64 (M, 512) (numpy or torch) -> (re, im) torch int64 (M, 257).
    butterfly: t = b * W^k (W^k = c - i s; products = sum of 3 signed rounding shifts), a' = a + t, b' = a - t."""
    import torch
    x = torch.as_tensor(np.asarray(fr))[:, torch.as_tensor(BITREV)]
    M = x.shape[0]
    re, im = x.clone(), torch.zeros_like(x)
    tcs, tce, tss, tse = (torch.as_tensor(a) for a in (TW_CS, TW_CE, TW_SS, TW_SE))

    for s in range(9):
        half = 1 << s
        k = torch.arange(half) << (8 - s)
        r4, i4 = re.view(M, N // (2 * half), 2, half), im.view(M, N // (2 * half), 2, half)
        ar, br, ai, bi = r4[:, :, 0], r4[:, :, 1], i4[:, :, 0], i4[:, :, 1]
        cs, ce, ss, se = tcs[k].T[None, None], tce[k].T[None, None], tss[k].T[None, None], tse[k].T[None, None]
        def term(v, sg, ex):
            acc = torch.zeros_like(v)
            for i in range(3):
                r = _t_rsh(v, ex[0, 0, i].expand_as(v))
                g = sg[0, 0, i].expand_as(v)
                acc = acc + torch.where(g > 0, r, torch.where(g < 0, -r, torch.zeros_like(r)))
            return acc
        tr = term(br, cs, ce) + term(bi, ss, se)
        ti = term(bi, cs, ce) - term(br, ss, se)
        re = torch.stack([ar + tr, ar - tr], 2).reshape(M, N)
        im = torch.stack([ai + ti, ai - ti], 2).reshape(M, N)
    return re[:, :N // 2 + 1], im[:, :N // 2 + 1]


def band_energy(x16, exact=True, stats=None):
    """PCM (B, CLIP) -> int64 band energies (B, T, NB) for the active MODE."""
    x = preemph(np.asarray(x16, dtype=np.int64))
    idx = np.arange(T)[:, None] * HOP + np.arange(N)[None]
    fr = x[:, idx]
    B = fr.shape[0]
    if MODE == "fwht":
        if WIN:
            fr = win_csd(fr)
        W = fwht(fr)
        A = np.abs(W[..., HAD[EDGES[0]:]]) >> ESH
        E = np.add.reduceat(A, EDGES[:-1] - EDGES[0], axis=-1)
        if stats is not None:
            stats["Wmax"] = max(stats.get("Wmax", 0), int(np.abs(W).max()))
    else:
        import torch
        fr2 = fr.reshape(B * T, N)
        if exact:
            re, im = fft_csd_int(fr2)
            A = ((re.abs() + im.abs()) >> FSH).numpy()
            if stats is not None:
                stats["Wmax"] = max(stats.get("Wmax", 0), int(max(re.abs().max(), im.abs().max())))
        else:  # float proxy for fast training-time feature extraction (eval / hardware use exact=True)
            X = torch.fft.rfft(torch.as_tensor(fr2, dtype=torch.float64))
            A = (torch.floor(X.real.abs() + X.imag.abs()).long() >> FSH).numpy()
        A = A.reshape(B, T, N // 2 + 1)
        E = np.add.reduceat(A[..., FEDGES[0]:], FEDGES[:-1] - FEDGES[0], axis=-1)
    if stats is not None:
        stats["Emax"] = max(stats.get("Emax", 0), int(E.max()))
    return E


def features_int(x16, stats=None, chunk=512, exact=True):
    """x16: int (B, CLIP) PCM -> int64 (B, T, 2*NB) interleaved (f_b, d_b). Chunked (memory only)."""
    if len(x16) > chunk:
        return np.concatenate([features_int(x16[i:i + chunk], stats, chunk, exact) for i in range(0, len(x16), chunk)])
    E = band_energy(x16, exact, stats)
    f = np.clip(log2q(E) - OFF, -127, 127)
    fp = np.concatenate([np.zeros_like(f[:, :1]), f[:, :-1]], 1)
    d = (f - fp) >> 1
    return np.stack([f, d], -1).reshape(f.shape[0], T, 2 * E.shape[-1])


def pad_clip(x16, n=CLIP):
    x = np.zeros((x16.shape[0], n), dtype=np.int16)
    x[:, :min(n, x16.shape[1])] = x16[:, :n]
    return x


# ----------------------------------------------------------------------------------------- C twin (fast exact path)
def write_c_tables(path):
    assert MODE == "fft"
    L = ["// generated by fpga_kws/shift_frontend.py write_c_tables -- do not edit", "#pragma once", "#include <stdint.h>",
         f"#define FE_NB {len(FEDGES) - 1}", f"#define FE_OFF {OFF}", f"#define FE_PRE {PRE}", f"#define FE_FSH {FSH}",
         "static const int16_t fe_edges[%d] = {%s};" % (len(FEDGES), ", ".join(map(str, FEDGES)))]
    for nm, a in (("tw_cs", TW_CS), ("tw_ce", TW_CE), ("tw_ss", TW_SS), ("tw_se", TW_SE)):
        L.append("static const int8_t %s[256][4] = {%s};" % (nm, ", ".join("{%d,%d,%d,0}" % tuple(r) for r in a)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")


def write_rtl_tables(outdir):
    """rtl/fft_frontend.sv tables: fe_params.svh (constants + band edge function) and fe_tw.hex (256 x 36 bit:
    term t at bits [6t+5:6t] = {sign code (01 +, 10 -, 00 none), exponent[3:0]}; t 0..2 cos, 3..5 sin)."""
    assert MODE == "fft"
    nb = len(FEDGES) - 1
    S = ["// generated by fpga_kws/shift_frontend.py write_rtl_tables -- do not edit",
         f"localparam int FE_NB = {nb};", f"localparam int FE_OFF = {OFF};", f"localparam int FE_PRE = {PRE};",
         f"localparam int FE_FSH = {FSH};", "function automatic logic [8:0] fe_edge(input logic [4:0] i);", "  case (i)"]
    S += [f"    5'd{i}: fe_edge = 9'd{int(e)};" for i, e in enumerate(FEDGES)]
    S += ["    default: fe_edge = 9'd511;", "  endcase", "endfunction"]
    open(os.path.join(outdir, "fe_params.svh"), "w").write("\n".join(S) + "\n")
    L = []
    for k in range(N // 2):
        w = 0
        terms = [(TW_CS[k][t], TW_CE[k][t]) for t in range(3)] + [(TW_SS[k][t], TW_SE[k][t]) for t in range(3)]
        for t, (s, e) in enumerate(terms):
            code = 1 if s > 0 else (2 if s < 0 else 0)
            assert 0 <= e < 16
            w |= ((code << 4) | int(e)) << (6 * t)
        L.append(f"{w:09x}")
    open(os.path.join(outdir, "fe_tw.hex"), "w").write("\n".join(L) + "\n")


_fe = None


def _fe_lib():
    global _fe
    if _fe is None:
        import subprocess
        b = os.path.join(HERE, "build")
        write_c_tables(os.path.join(b, "kws_fe_tables.h"))
        so = os.path.join(b, f"kws_fe_lib_{os.getpid()}.so")
        subprocess.run(["gcc", "-O2", "-fopenmp", "-shared", "-fPIC", "-I", b, "-I", os.path.join(HERE, "c"), "-o", so,
                        os.path.join(HERE, "c", "kws_fe_lib.c")], check=True)
        _fe = ctypes.CDLL(so)
        os.unlink(so)
    return _fe


def features_c(x16):
    """exact integer features through the C twin (c/kws_fe.h); == features_int(exact=True) (verified in fe_check)."""
    x = np.ascontiguousarray(pad_clip(np.asarray(x16)) if np.asarray(x16).shape[1] < CLIP else np.asarray(x16), dtype=np.int16)
    out = np.zeros((x.shape[0], T, 2 * (len(FEDGES) - 1)), dtype=np.int8)
    _fe_lib().fe_pcm_clips(x.ctypes.data_as(ctypes.c_void_p), x.shape[0], x.shape[1], out.ctypes.data_as(ctypes.c_void_p), T)
    return out.astype(np.int64)


def pdm_features_c(bits):
    """uint8 PDM (B, 64*CLIP) -> (pcm int16 (B, CLIP), features int64 (B, T, F)) through the C twin."""
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    B, nb = bits.shape
    pcm = np.zeros((B, nb >> 6), dtype=np.int16)
    out = np.zeros((B, T, 2 * (len(FEDGES) - 1)), dtype=np.int8)
    _fe_lib().fe_pdm_clips(bits.ctypes.data_as(ctypes.c_void_p), B, ctypes.c_long(nb), pcm.ctypes.data_as(ctypes.c_void_p),
                           out.ctypes.data_as(ctypes.c_void_p), T)
    return pcm, out.astype(np.int64)


# ----------------------------------------------------------------------------------------- PDM mic + CIC
_lib = None


def _sdm_lib():
    global _lib
    if _lib is None:
        so = os.path.join(HERE, "build", "pdm_sdm.so")
        if not os.path.exists(so):
            os.makedirs(os.path.dirname(so), exist_ok=True)
            import subprocess
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "c", "pdm_sdm.c")], check=True)
        _lib = ctypes.CDLL(so)
    return _lib


def pcm_to_pdm(x16, gain=0.5):
    """Mic simulator (float allowed): int16 (B, n) -> uint8 bits (B, 64 n). 64x polyphase upsample + 2nd-order SDM."""
    from scipy.signal import resample_poly
    up = resample_poly(np.asarray(x16, dtype=np.float64) * (gain / 32768.0), R_CIC, 1, axis=-1)
    up = np.ascontiguousarray(up)
    out = np.empty(up.shape, dtype=np.uint8)
    lib = _sdm_lib()
    for i in range(up.shape[0]):
        lib.sdm2(up[i].ctypes.data_as(ctypes.c_void_p), ctypes.c_long(up.shape[1]), out[i].ctypes.data_as(ctypes.c_void_p))
    return out


def cic_int(bits):
    """uint8 PDM bits (B, 64 n) -> int64 PCM (B, n). Exact; wrap-free in int64 (the RTL uses 20-bit wrapping regs)."""
    v = 2 * bits.astype(np.int64) - 1
    i3 = np.cumsum(np.cumsum(np.cumsum(v, 1), 1), 1)[:, R_CIC - 1::R_CIC]
    c = i3
    for _ in range(3):
        c = c - np.concatenate([np.zeros_like(c[:, :1]), c[:, :-1]], 1)
    return np.clip(c >> 2, -32768, 32767)


# ----------------------------------------------------------------------------------------- float front-ends (baselines)
def _mel_fb(n_fft, n_mels, fmin=20.0, fmax=FS / 2):
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    imel = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    fr = np.linspace(0, FS / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(fr)))
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((fr - l) / (c - l), (r - fr) / (r - c)), 0, None)
    return fb


def logmel_torch(xf, n_fft=N, hop=HOP, n_mels=NB, delta=True):
    """float log-Mel with the SAME framing as the integer path (512/256, T=64). xf float (B, CLIP) in [-1,1]."""
    import torch
    x = torch.as_tensor(xf, dtype=torch.float32)
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], 1)
    fr = x.unfold(1, n_fft, hop) * torch.hann_window(n_fft)
    p = torch.fft.rfft(fr).abs() ** 2
    fb = torch.as_tensor(_mel_fb(n_fft, n_mels), dtype=torch.float32)
    lm = torch.log(p @ fb.T + 1e-6)
    if not delta:
        return lm
    d = lm - torch.cat([torch.zeros_like(lm[:, :1]), lm[:, :-1]], 1)
    return torch.stack([lm, d], -1).reshape(lm.shape[0], lm.shape[1], 2 * n_mels)


def mfcc_torch(xf, n_mfcc=10, n_mels=40, win=640, hop=320):
    """MLPerf-Tiny / Hello-Edge KWS front-end: 40 ms / 20 ms, 40 mel, 10 MFCC -> (B, 49, 10) for 1 s @ 16 kHz."""
    import torch
    x = torch.as_tensor(xf, dtype=torch.float32)[:, :FS]
    fr = x.unfold(1, win, hop) * torch.hann_window(win)
    p = torch.fft.rfft(fr, n=1024).abs() ** 2
    fb = torch.as_tensor(_mel_fb(1024, n_mels), dtype=torch.float32)
    lm = torch.log(p @ fb.T + 1e-6)
    k = torch.arange(n_mels, dtype=torch.float32)
    dct = torch.cos(math.pi / n_mels * (k[None] + 0.5) * torch.arange(n_mfcc, dtype=torch.float32)[:, None])
    return lm @ dct.T


# ----------------------------------------------------------------------------------------- self test
def self_test():
    from scipy.linalg import hadamard
    rng = np.random.default_rng(0)
    H = hadamard(N).astype(np.int64)
    x = rng.integers(-1000, 1000, (3, N))
    assert (fwht(x) == x @ H.T).all(), "fwht != Sylvester Hadamard"
    sc = (np.diff(np.sign(H), axis=1) != 0).sum(1)
    assert all(sc[HAD[s]] == s for s in range(N)), "had_of_seq != sign-change sequency"
    sizes = np.diff(EDGES)
    # worst-case band sum: |W| <= 512 * max|preemph| = 512 * 67583 < 2^26 -> >>3 < 2^23 ; * max band size
    assert (2 ** 23) * sizes.max() < 2 ** 31, sizes.max()
    e = np.array([0, 1, 2, 3, 7, 8, 9, 15, 16, 1000, 2 ** 30 + 12345])
    ref = np.array([0 if v == 0 else 8 * (v.bit_length() - 1) + ((v << 3) >> (v.bit_length() - 1) & 7) for v in e.tolist()])
    assert (log2q(e) == ref).all()
    print(f"ok  fwht==Hadamard, sequency map, log2q; NB={NB} edges={EDGES.tolist()} max band={sizes.max()} OFF={OFF} PRE={PRE}")
    # shift-add FFT vs float FFT (worst-case-ish full-scale pre-emphasised input)
    xs = rng.integers(-67583, 67584, (64, N))
    re, im = fft_csd_int(xs)
    Xf = np.fft.fft(xs)[:, :N // 2 + 1]
    err = np.abs(re.numpy() + 1j * im.numpy() - Xf).max() / np.abs(Xf).max()
    tw = max(abs(sum(s * 2.0 ** -e for s, e in zip(TW_CS[k], TW_CE[k])) - np.cos(2 * np.pi * k / N)) for k in range(N // 2))
    bound = int(max(re.abs().max(), im.abs().max()))
    fsz = np.diff(FEDGES)
    assert bound < 2 ** 27 and ((2 * 2 ** 27) >> FSH) * fsz.max() < 2 ** 31, (bound, fsz.max())
    print(f"ok  shift-add FFT: max rel err vs float FFT {err:.2e}, max twiddle err {tw:.2e}, max |re|,|im| {bound} "
          f"(< 2^27), bin edges {FEDGES.tolist()}")



def fe_check(n=400, npdm=8):
    """C twin == Python exact on real test clips; PDM -> CIC (C) == cic_int (Python); CIC SNR vs clean PCM."""
    import json
    import sys
    sys.path.insert(0, HERE)
    import data_sc
    D = data_sc.get()
    x = pad_clip(np.asarray(D["te_x"][:n]))
    fp, fc = features_int(x, exact=True), features_c(x)
    res = {"clips": n, "c_eq_python_frac": float(np.mean(fp == fc)), "c_eq_python_all": bool((fp == fc).all())}
    bits = pcm_to_pdm(x[:npdm])
    pc, ff = pdm_features_c(bits)
    pp = cic_int(bits)
    res["cic_c_eq_python"] = bool((pc == pp).all())
    res["pdm_feat_c_eq_python"] = bool((ff == features_int(pp, exact=True)).all())
    ref = x[:npdm].astype(np.float64)
    lag = max(range(0, 4), key=lambda L: np.sum(ref[:, :CLIP - 4] * pp[:, L:CLIP - 4 + L]))
    err = pp[:, lag:CLIP - 4 + lag] - ref[:, :CLIP - 4]
    res["cic_lag_samples"] = int(lag)
    res["cic_snr_db_vs_clean_pcm"] = float(10 * np.log10(np.sum(ref[:, :CLIP - 4] ** 2) / np.sum(err ** 2)))
    res["feat_eq_clean_vs_pdm_frac"] = float(np.mean(features_int(pp, exact=True) == fp[:npdm]))
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    import sys as _s
    fe_check() if "--check" in _s.argv else self_test()
