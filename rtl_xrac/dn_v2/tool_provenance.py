#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M10b-route-v2 pinned tool provenance (boat VM): image digest, tool versions, PDK view SHA-256s and the exact per-block
PnR environment. usage: tool_provenance.py <out.json>"""
import hashlib
import json
import os
import re
import subprocess
import sys

H = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
ENVP = {"PATH": f"{H}/oss-cad-suite/bin:" + os.environ.get("PATH", "")}


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env={**os.environ, **ENVP})
    return (r.stdout + r.stderr).strip().replace(H + "/", "~/")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


img = re.search(r"IMG=\$\{ORFS_IMAGE:-([^}]+)\}", open(os.path.join(HERE, "or_docker.sh")).read()).group(1)
pdk = os.path.join(H, "pdk")
out = {
    "orfs_image": {"ref": img, "repo_digests": sh(f"sudo docker inspect --format '{{{{json .RepoDigests}}}}' {img}"),
                   "openroad_version": sh(f"cd {HERE} && ./or_docker.sh -version 2>&1 | tail -1")},
    "opensta": {"version": sh(f"{H}/OpenSTA/build/sta -version"), "git_commit": sh(f"git -C {H}/OpenSTA rev-parse HEAD")},
    "yosys": sh("yosys -V"), "yosys_slang": "oss-cad-suite bundled (yosys -m slang)",
    "verilator": sh("verilator --version"), "iverilog": sh("iverilog -V 2>&1 | head -1"),
    "oss_cad_suite_version": sh(f"cat {H}/oss-cad-suite/VERSION"),
    "python_numpy": sh(f"{H}/venv/bin/python -c 'import numpy, sys; print(sys.version.split()[0], numpy.__version__)'"),
    "pdk_views_sha256": {f: sha(os.path.join(pdk, f)) for f in sorted(os.listdir(pdk)) if os.path.isfile(os.path.join(pdk, f))},
    "sram_macros_commit": sh(f"git -C {H}/sram rev-parse HEAD"),
    "pnr_env": {"dn": {"UTIL": 25, "DENS": 0.4, "PIN_MIN_DIST": 4.0, "PERIOD_NS": 40},
                "gdn40": {"UTIL": 25, "DENS": 0.4, "PIN_MIN_DIST": 4.0, "PERIOD_NS": 40},
                "gdn8": {"UTIL": 25, "DENS": 0.4, "PIN_MIN_DIST": 4.0, "PERIOD_NS": 40},
                "slice": {"UTIL": 40, "DENS": 0.55, "PIN_MIN_DIST": 4.0, "PERIOD_NS": 40}},
    "pnr_env_source": "set per block by run_m10b_route.sh (tiles 25/0.4/4.0, slice 40/0.55/4.0) and passed into the ORFS "
                      "container by or_docker.sh -e; container env captured live with docker inspect where available "
                      "(pnr_env_captured, from logs/pnr_env_<d>.txt); slice finished before capture",
    "pnr_env_captured": {os.path.basename(p)[8:-4]: open(p).read().split() for p in
                         sorted(__import__("glob").glob(f"{H}/m10b2/logs/pnr_env_*.txt"))},
    "post_route_resume": "pinned OpenROAD segfaults in report_clock_skew after read_spef; the post-route tail runs from "
                         "<d>.droute.odb via post_route.tcl (same commands minus report_clock_skew)",
    "pnr_threads": {"dn": 6, "slice": 6, "gdn40": 6, "gdn8": 6},
    "sta_constraints": "constraints.sdc / sta_power.tcl: 40 ns, 0.25 ns uncertainty, I/O delay 0.2 T, buf_2 driver, 0.01 pF load, TT 1.8 V 25 C",
}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
