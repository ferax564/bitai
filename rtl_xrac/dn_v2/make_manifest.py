#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""results/m10b_route[_v2]/manifest.json (--out DIR for v2): SHA-256 of every deliverable (results/m10b_route/**, rtl_xrac/dn_v2/**, the report),
plus the hashes of excluded giant intermediates. Generate only after every log writer has exited.
  make_manifest.py            write manifest.json
  make_manifest.py --verify   recompute and report mismatches (exit 1 on any) + absolute-home-path scan"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTREL = "results/m10b_route"
if "--out" in sys.argv:  # M10b-route-v2: make_manifest.py --out results/m10b_route_v2 [--verify]
    OUTREL = sys.argv[sys.argv.index("--out") + 1].rstrip("/")
R = os.path.join(ROOT, OUTREL)
MAN = os.path.join(R, "manifest.json")
DIRS = (OUTREL, "rtl_xrac/dn_v2")
V2 = OUTREL != "results/m10b_route"
EXTRA = ("docs/plans/m10b-route-v2-sky130-report.md",) if V2 else ("docs/plans/m10b-route-sky130-report.md",)
SKIP = re.compile(r"(^|/)(obj_[^/]*|__pycache__)(/|$)|manifest\.json$|\.DS_Store$")
HOME_PAT = re.compile(r"/(Users|home)/[A-Za-z0-9._-]+/")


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


def main():
    if "--verify" in sys.argv:
        m = json.load(open(MAN))
        bad = [k for k, v in m["files"].items() if not os.path.exists(os.path.join(ROOT, k)) or sha(os.path.join(ROOT, k)) != v["sha256"]]
        missing = [f for f in files() if f not in m["files"]]
        leaks = []
        for f in files():
            try:
                if HOME_PAT.search(open(os.path.join(ROOT, f), errors="ignore").read()):
                    leaks.append(f)
            except OSError:
                pass
        print(json.dumps({"files_checked": len(m["files"]), "sha_mismatches": bad, "unlisted_files": missing,
                          "absolute_home_paths": leaks}, indent=1))
        sys.exit(1 if bad or missing or leaks else 0)
    fl = files()
    ex = json.load(open(os.path.join(R, "excluded_intermediates.json"))) if os.path.exists(os.path.join(R, "excluded_intermediates.json")) else {}
    man = {"milestone": "M10b-route-v2" if V2 else "M10b-route",
           "note": f"generated after every log writer exited; verify with rtl_xrac/dn_v2/make_manifest.py{' --out ' + OUTREL if V2 else ''} --verify",
           "files": {f: {"sha256": sha(os.path.join(ROOT, f)), "bytes": os.path.getsize(os.path.join(ROOT, f))} for f in fl},
           "excluded_giant_intermediates_on_vm": ex}
    json.dump(man, open(MAN, "w"), indent=1)
    print("manifest:", len(fl), "files,", len(ex), "excluded intermediates")


if __name__ == "__main__":
    main()
