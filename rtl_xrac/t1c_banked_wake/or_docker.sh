#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Run OpenROAD from the pinned ORFS image (v1 used the moving openroad/orfs:latest tag; its bundled sky130hd Liberty and tech LEF are
# byte-identical to the ORFS-master files used here). The litex-hub conda build f12e2f47 used in M2/M6 was OOM-killed
# in TritonRoute on these tiles (>12.6 GB RSS on the 16 GB VM), so every M10b-route block is placed and routed here.
IMG=${ORFS_IMAGE:-openroad/orfs@sha256:1293f4c35c3035974dbd9cc4ef9e78796e78ccc28eb513ab1e351f24573c7490}  # M10b-route-v2: pinned digest
ENVS=()
for v in PDK NET TOP OUT PERIOD_NS UTIL DENS THREADS PIN_MIN_DIST POST_CTS_REPAIR LIB SPEF MODE ACT ACTKIND SCOPE INST_RPT EXTRA_LEF EXTRA_LIB FP_TCL PDN_TCL STOP_BEFORE_DRT LH; do
  [ -n "${!v:-}" ] && ENVS+=(-e "$v=${!v}")
done
exec sudo docker run --rm --user "$(id -u):$(id -g)" -v "$HOME:$HOME" -w "$PWD" "${ENVS[@]}" "$IMG" \
  /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad "$@"
