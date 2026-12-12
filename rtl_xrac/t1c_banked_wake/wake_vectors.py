#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden vectors for dn_wake_ctrl. The reference is the software silent tick of tools/bench_t1a_continuous_idle_skip.py
(idle_tick_ref) built on the frozen CFG.ef / dead_rule / CANON, iterated tick by tick up to 25,000 ticks and in closed form above.
usage: wake_vectors.py <repo_root> <out.hex> <out.json>
hex line per event: gap_ld(4) gap_in(28) ticks_before(32) ticks_during(32) | per head (0 first): expected ctx(176) returned ctx(176)"""
import json
import os
import sys

import numpy as np

root, ohex, ojs = sys.argv[1:4]
sys.path.insert(0, os.path.join(root, "tools"))
import bench_m10b_preroute_qual as q  # noqa: E402

NH, MIN, MAX, CANON = 8, -(1 << 31), (1 << 31) - 1, int(q.CANON)
rng = np.random.default_rng(17)


def dead(lam, bh):
    e, _ = q.CFG.ef(np.int64(lam))
    return bool(q.dead_rule(e, bh))


def wake(lam, bh, valid, n):
    """n silent ticks; returns lam, bh, valid, died_at (tick index or 0)"""
    if n == 0:
        return lam, bh, valid, 0
    if bh == 0:
        return CANON, 0, 0, 0
    cf = max(lam - (n << 7), MIN)
    if n <= 25000:
        for t in range(1, n + 1):
            lam = max(lam - 128, MIN)
            if dead(lam, bh):
                return CANON, 0, 0, t
        assert lam == cf and not dead(cf, bh)   # tick loop == closed form
        return lam, bh, valid, 0
    return (CANON, 0, 0, n) if dead(cf, bh) else (cf, bh, valid, 0)


def rctx(kind):
    v = int.from_bytes(rng.bytes(16), "little")
    if kind == "live":
        return int(rng.integers(-2 << 16, 12 << 16)), int(rng.integers(1, 16385)), v
    if kind == "pow2":   # 4 * B_h is a power of two: hits the equality of the dead rule
        return int(rng.integers(-12 << 16, 4 << 16)), 1 << int(rng.integers(0, 15)), v
    if kind == "zero":
        return int(rng.integers(-2 << 16, 12 << 16)), 0, v
    if kind == "rescaled":   # exponent rescale: sh in 7..40 bits added to lambda, small bound
        return min(int(rng.integers(0, 4 << 16)) + (int(rng.integers(7, 41)) << 16), MAX), int(rng.integers(1, 513)), v
    if kind == "max":
        return MAX - int(rng.integers(0, 200)), int(rng.integers(1, 16385)), v
    return int(rng.integers(MIN, MAX)), int(rng.integers(0, 16385)), v


def death_tick(lam, bh):
    lo, hi = 1, 1 << 25
    if not dead(max(lam - (hi << 7), MIN), bh):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if dead(max(lam - (mid << 7), MIN), bh):
            hi = mid
        else:
            lo = mid + 1
    return lo


ctx = [(CANON, 0, 0)] * NH
gap, rows, st = 0, [], {"events": 0, "head_wakes": 0, "bursts_n0": 0, "gaps_ge_1000": 0, "deaths": 0, "death_edge_cases": 0, "rescaled": 0,
                        "saturated_gap_events": 0, "lambda_clamped": 0, "max_ticked_gap": 0, "ticks_during_event": 0}
plan = [("burst", 0)] * 12 + [("gap", n) for n in (1, 2, 3, 127, 128, 129, 511, 512, 2047, 5000, 12345)] + [("burst", 0)] * 6
plan += [("edge", d) for d in (-1, 0, 1)] * 10 + [("sat", d) for d in (-3, -2, -1, 0, 1, 2, 5)] * 2 + [("pre", n) for n in (30000, 65535, 1 << 20, 1 << 24)]
plan += [("gap", int(x)) for x in rng.integers(0, 3000, 40)] + [("gap", 20000)] + [("burst", 0)] * 8
kinds = ["live", "pow2", "pow2", "rescaled", "zero", "max", "any"]
for i, (kind, arg) in enumerate(plan):
    ld = gi = 0
    if kind == "burst":
        nt = 0 if gap == 0 else 0
    elif kind == "gap":
        nt = arg
    elif kind == "edge":    # head (i % NH) dies exactly at / one tick before / after its death tick
        l, b, _ = ctx[i % NH]
        d = death_tick(l, b) if b else None
        tgt = max((d or 100) + arg, 0)
        st["death_edge_cases"] += d is not None
        if tgt > 4000:
            ld, gi, nt = 1, tgt - 3, 3
        else:
            nt = max(tgt - gap, 0)
    elif kind == "sat":     # tick through the saturation point
        ld, gi, nt = 1, (1 << 25) - 4, 4 + arg
    else:
        ld, gi, nt = 1, arg - 2, 2
    n = min((gi if ld else gap) + nt, 1 << 25)
    st["saturated_gap_events"] += n == 1 << 25
    during = int(rng.integers(0, 4)) if i % 5 == 4 else 0
    st["ticks_during_event"] += during
    words = []
    for h in range(NH):
        l, b, v = ctx[h]
        nl, nb, nv, d = wake(l, b, v, n)
        st["deaths"] += d > 0
        st["lambda_clamped"] += bool(b) and n > 0 and l - (n << 7) < MIN
        k = kinds[int(rng.integers(len(kinds)))] if i > 11 else "live"
        ret = rctx(k)
        st["rescaled"] += k == "rescaled"
        words.append((((nl & 0xffffffff) << 144) | (nb << 128) | nv, ((ret[0] & 0xffffffff) << 144) | (ret[1] << 128) | ret[2]))
        ctx[h] = ret
    st["events"] += 1; st["head_wakes"] += NH; st["bursts_n0"] += n == 0; st["gaps_ge_1000"] += n >= 1000
    st["max_ticked_gap"] = max(st["max_ticked_gap"], nt)
    head = (ld << 92) | (gi << 64) | (nt << 32) | during
    rows.append(f"{head:024x}" + "".join(f"{e:044x}{r:044x}" for e, r in words))
    gap = during
open(ohex, "w").write("\n".join(rows) + "\n")
json.dump(st, open(ojs, "w"), indent=1)
print(st)
