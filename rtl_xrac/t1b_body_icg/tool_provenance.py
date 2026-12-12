#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-B pinned tool provenance (copied from rtl_xrac/dn_v2/tool_provenance.py) (boat VM): image digest, tool versions, PDK view SHA-256s and the exact per-block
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
    "pnr_env": {d: {"UTIL": 25, "DENS": 0.4, "PIN_MIN_DIST": "4.0 (spec; see pnr_env_captured for the value actually used)", "PERIOD_NS": 40}
                for d in ("dn_cg", "gdn40_cg", "xrac", "int8")},
    "pnr_env_source": "set per block by t1b.sh route (UTIL/DENS/PIN_MIN_DIST/THREADS env) and passed into the ORFS container by "
                      "or_docker.sh -e; container env captured live with docker inspect (pnr_env_captured, logs/pnr_env_<d>.txt). "
                      "t1b_phase.sh retries PIN_MIN_DIST 2.0 then 1.2 um ONLY if I/O pin placement (PPL) fails",
    "pnr_env_captured": {os.path.basename(p)[8:-4]: open(p).read().split() for p in
                         sorted(__import__("glob").glob(f"{H}/t1b/logs/pnr_env_*.txt"))},
    "post_route_resume": "if the route log lacks ROUTE_DONE, the post-route tail runs from <d>.droute.odb via post_route.tcl",
    "python_torch": sh(f"{H}/venv/bin/python -c 'import torch; print(torch.__version__)'"),
    "pnr_threads": {"dn_cg": 6, "gdn40_cg": 4, "xrac": 6, "int8": 4},
    "sta_constraints": "constraints.sdc / sta_power.tcl: 40 ns, 0.25 ns uncertainty, I/O delay 0.2 T, buf_2 driver, 0.01 pF load, TT 1.8 V 25 C",
}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
