#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""results/t1b_body_and_icg/manifest.json: SHA-256 of every T1-B deliverable (results/t1b_body_and_icg/**,
rtl_xrac/t1b_body_icg/**, docs/plans/t1b-body-closure-and-head-icg-report.md) plus the hashes of the giant
intermediates kept on the VM (excluded_intermediates.json). Generate only after every log writer has exited.
  make_manifest.py            write manifest.json
  make_manifest.py --verify   recompute; report sha mismatches, unlisted files, absolute home paths, giant intermediates
                              that were pulled (.spef/.def/.routed.v/.saif/.vcd/.odb/...) and >5 MB .rpt dumps; exit 1 on any"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTREL = "results/t1b_body_and_icg"
R = os.path.join(ROOT, OUTREL)
MAN = os.path.join(R, "manifest.json")
DIRS = (OUTREL, "rtl_xrac/t1b_body_icg")
EXTRA = ("docs/plans/t1b-body-closure-and-head-icg-report.md",)
FROZEN_INPUTS = (
    "results/m10b_route_v2/manifest.json",
    "results/m10b_route_v2/power/measured.json",
    "results/m10b_route_v2/power/anchors_phase_power.json",
    "results/m10b_route_v2/power/clock_gating_bound.json",
    "results/m10b_route_v2/power/upstream_slice_icg.json",
    "results/m10b_route_v2/power/head_step_ledger.json",
    "results/m10b_route_v2/power/whole_model_ledger.json",
    "rtl_xrac/dn_v2/dn_head_tile_v2.sv",
    "rtl_xrac/dn_v2/gdn_head_tile_v2.sv",
    "rtl_xrac/rpt_i8/system_i8.json",
    "rtl_xrac/xrac_tile_i8.sv",
    "rtl_xrac/int8_tile.sv",
)
FROZEN_COPY_PAIRS = (
    ("rtl_xrac/xrac_tile_i8.sv", "rtl_xrac/t1b_body_icg/xrac_tile_i8.sv"),
    ("rtl_xrac/int8_tile.sv", "rtl_xrac/t1b_body_icg/int8_tile.sv"),
    ("rtl_xrac/tern_lane_i8.sv", "rtl_xrac/t1b_body_icg/tern_lane_i8.sv"),
    ("rtl_xrac/int8_lane.sv", "rtl_xrac/t1b_body_icg/int8_lane.sv"),
    ("rtl_xrac/m1_post.sv", "rtl_xrac/t1b_body_icg/m1_post.sv"),
    ("rtl_xrac/tile_common.svh", "rtl_xrac/t1b_body_icg/tile_common.svh"),
    ("rtl_xrac/xrac_funcs.svh", "rtl_xrac/t1b_body_icg/xrac_funcs.svh"),
    ("rtl_xrac/gen/xrac_consts.svh", "rtl_xrac/t1b_body_icg/gen/xrac_consts.svh"),
    ("rtl_xrac/gen/m1_luts.svh", "rtl_xrac/t1b_body_icg/gen/m1_luts.svh"),
)
SKIP = re.compile(r"(^|/)__pycache__(/|$)|^results/t1b_body_and_icg/manifest\.json$")
HOME_PAT = re.compile(r"/(Users|home|root)(/|$)")
GIANT = re.compile(r"\.(spef|def|saif|vcd|odb|vvp|stim|pt|gds|npz|gz|bin|gold)$|\.routed\.v$|\.flat\.v$|_netlist\.v$|\.inst\.rpt$|\.route\.guide$|(^|/)\._|(^|/)\.DS_Store$")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files():
    out = []
    for d in DIRS:
        for dp, _, fs in os.walk(os.path.join(ROOT, d)):
            for f in fs:
                rel = os.path.relpath(os.path.join(dp, f), ROOT)
                if not SKIP.search(rel):
                    out.append(rel)
    out += [e for e in EXTRA if os.path.exists(os.path.join(ROOT, e))]
    return sorted(out)


def audit(fl):
    leaks, giant, big_files = [], [], []
    for f in fl:
        p = os.path.join(ROOT, f)
        if os.path.islink(p) or GIANT.search(f):
            giant.append(f)
        if os.path.getsize(p) > 5_000_000:
            big_files.append(f)
        if HOME_PAT.search(open(p, errors="ignore").read()):
            leaks.append(f)
    return leaks, giant, big_files


def main():
    fl = files()
    leaks, giant, big_rpt = audit(fl)
    ex_path = os.path.join(R, "excluded_intermediates.json")
    if "--verify" in sys.argv:
        m = json.load(open(MAN))
        if HOME_PAT.search(open(MAN, errors="ignore").read()):
            leaks.append(os.path.relpath(MAN, ROOT))
        bad = [k for k, v in m["files"].items()
               if not os.path.exists(os.path.join(ROOT, k))
               or os.path.getsize(os.path.join(ROOT, k)) != v["bytes"]
               or sha(os.path.join(ROOT, k)) != v["sha256"]]
        missing = [f for f in fl if f not in m["files"]]
        req_missing = [e for e in EXTRA if e not in m["files"]]
        inp_bad = [k for k, v in m.get("frozen_inputs", {}).items()
                   if not os.path.exists(os.path.join(ROOT, k))
                   or os.path.getsize(os.path.join(ROOT, k)) != v["bytes"]
                   or sha(os.path.join(ROOT, k)) != v["sha256"]]
        copy_bad = [f"{a}!={b}" for a, b in FROZEN_COPY_PAIRS
                    if not os.path.exists(os.path.join(ROOT, a))
                    or not os.path.exists(os.path.join(ROOT, b))
                    or sha(os.path.join(ROOT, a)) != sha(os.path.join(ROOT, b))]
        ex_disk = json.load(open(ex_path)) if os.path.exists(ex_path) else None
        ex_mismatch = (ex_disk is None) or (ex_disk != m.get("excluded_giant_intermediates_on_vm"))
        print(json.dumps({"files_checked": len(m["files"]), "sha_or_size_mismatches": bad, "unlisted_files": missing,
                          "required_missing": req_missing, "frozen_input_mismatches": inp_bad,
                          "frozen_copy_mismatches": copy_bad, "excluded_intermediates_mismatch": ex_mismatch,
                          "absolute_home_paths": leaks, "giant_or_forbidden_files": giant, "files_over_5MB": big_rpt,
                          "excluded_intermediates_hashed": len(m["excluded_giant_intermediates_on_vm"])}, indent=1))
        sys.exit(1 if bad or missing or req_missing or inp_bad or copy_bad or ex_mismatch or leaks or giant or big_rpt else 0)
    if leaks or giant or big_rpt:
        sys.exit(f"refusing to write manifest: leaks {leaks} / giant {giant} / >5 MB {big_rpt}")
    if not os.path.exists(ex_path):
        sys.exit(f"refusing to write manifest: missing {ex_path}")
    ex = json.load(open(ex_path))
    inp = {f: {"sha256": sha(os.path.join(ROOT, f)), "bytes": os.path.getsize(os.path.join(ROOT, f))} for f in FROZEN_INPUTS}
    man = {"milestone": "T1-B", "note": "generated after every log writer exited; verify with rtl_xrac/t1b_body_icg/make_manifest.py --verify",
           "files": {f: {"sha256": sha(os.path.join(ROOT, f)), "bytes": os.path.getsize(os.path.join(ROOT, f))} for f in fl},
           "frozen_inputs": inp,
           "excluded_giant_intermediates_on_vm": ex}
    json.dump(man, open(MAN, "w"), indent=1)
    print("manifest:", len(fl), "files,", len(inp), "frozen inputs,", len(ex), "excluded intermediates")


if __name__ == "__main__":
    main()
