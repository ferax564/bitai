#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Full-window post-route gate-level replay split into independent head-trace shards (each starts from its own
# reset / SEQ_START / CLEAR exactly as the unsharded run), one SAIF per shard, merged into one window SAIF; the
# per-shard JSON counters are summed into one window record. usage: gl_shards.sh <design> <archive> <nshards> [j0 j1]
# env: M10B_TMAX (sampled prefix per trace), TAG (output suffix, e.g. _prefix8, so a prefix run never overwrites the
# full-window SAIF/record). Every shard's .out and the merge transcript are kept under $W/gl/shards/.
set -euo pipefail
D=$1; A=$2; NS=$3
W=${W:-$HOME/t1c/p2}
X=$W/gl/obj_${D}_saif/Vtb
N=$(awk '$1=="order_lhs"{print $3}' $W/vec/$A/meta.txt)
J0=${4:-0}; J1=${5:-$N}
mkdir -p $W/gl/shards
TAG=${TAG:-}
B=${D}_${A}${TAG}
rm -f $W/gl/shards/${B}_[0-9]*   # no stale shards from earlier attempts
pids=()
for ((s=0; s<NS; s++)); do
  a=$(( J0 + (J1-J0)*s/NS )); b=$(( J0 + (J1-J0)*(s+1)/NS ))
  [ $a -ge $b ] && continue
  M10B_J0=$a M10B_J1=$b $X $W/vec $W/gold $A $W/gl/shards/${B}_$s $W/gl/shards/${B}_$s.saif \
    +verilator+rand+reset+2 > $W/gl/shards/${B}_$s.out 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
if [ $rc -ne 0 ]; then
  echo "ERROR: at least one shard exited non-zero (rc=$rc); aborting merge" >&2
  exit $rc
fi
python3 $(dirname "$0")/merge_saif.py $W/gl/${B}.saif $W/gl/shards/${B}_[0-9]*.saif
python3 - "$W/gl/${B}.out" "$J0" "$J1" $W/gl/shards/${B}_[0-9]*.out <<'PY'
import json, sys
out_path, j0, j1, shard_paths = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
recs = []
for p in shard_paths:
    line = next((l for l in open(p) if l.startswith("{")), None)
    if line is None:
        raise RuntimeError(f"Missing JSON summary line in shard {p}")
    recs.append(json.loads(line))
# Verify contiguous, disjoint coverage of [j0, j1)
ranges = sorted((r["shard"][0], r["shard"][1]) for r in recs)
cur = j0
for a, b in ranges:
    if a != cur or b <= a:
        raise RuntimeError(f"Non-contiguous or overlapping shard ranges {ranges} for [{j0}, {j1})")
    cur = b
if cur != j1:
    raise RuntimeError(f"Incomplete shard coverage {ranges} for [{j0}, {j1})")
NON_ADDITIVE = {"tmax", "head_traces", "min_step_cycles", "max_step_cycles", "shards"}
out = dict(recs[0])
for k, v in recs[0].items():
    if isinstance(v, int) and k not in NON_ADDITIVE:
        out[k] = sum(r[k] for r in recs)
if "tmax" in recs[0]:
    tmax_vals = {r.get("tmax") for r in recs}
    if len(tmax_vals) != 1:
        raise RuntimeError(f"Inconsistent tmax across shards: {tmax_vals}")
    out["tmax"] = recs[0]["tmax"]
out["head_traces"] = recs[0]["head_traces"]
out["min_step_cycles"] = min(r["min_step_cycles"] for r in recs)
out["max_step_cycles"] = max(r["max_step_cycles"] for r in recs)
out["shard"] = [j0, j1]
out["shard_ranges"] = [[a, b] for a, b in ranges]
out["shards"] = len(recs)
open(out_path, "w").write(json.dumps(out) + "\n")
print(json.dumps(out)[:400])
PY
