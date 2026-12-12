#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C step 6: ORFS ASAP7 flow in the pinned image (boat VM only). usage: run.sh <dn|gdn> [stage ...]
set -euo pipefail
IMG=openroad/orfs@sha256:1293f4c35c3035974dbd9cc4ef9e78796e78ccc28eb513ab1e351f24573c7490
S=$(cd "$(dirname "$0")/.." && pwd); D=$1; shift; V=${FLOW_VARIANT:-base}
W=$HOME/t1c/a7w; A=$HOME/t1c/a7; mkdir -p $W/pnr $W/synth $W/logs $A; ln -sfn $HOME/t1c/p2/vec $W/vec; ln -sfn $HOME/t1c/p2/gold $W/gold
for st in ${@:-synth floorplan place cts route finish}; do
  echo "$(date -u +%FT%T) $D $st"
  sudo docker run --rm --user $(id -u):$(id -g) -v $HOME:$HOME -e HOME=/tmp -e T1C_SRC=$S -e T1C_D=$D -e FLOW_VARIANT=$V -w /OpenROAD-flow-scripts/flow $IMG \
    make DESIGN_CONFIG=$S/asap7/config.mk WORK_HOME=$A $st > $A/${D}_$st.out 2>&1 || { tail -n 15 $A/${D}_$st.out; [ -f $A/results/asap7/${D}_cg_asap7/$V/6_final.spef ] || exit 1; }
done
R=$A/results/asap7/${D}_cg_asap7/$V; N=$([ $D = dn ] && echo dn_cg || echo gdn40_cg)
[ -f $R/6_final.v ] || exit 1
# filler / tap cells have no pins and no Liberty model
grep -vE '^ *(TAPCELL|FILLER|DECAP)\w*_ASAP7_75t_\w+ ' $R/6_final.v > $W/pnr/$N.routed.v; cp $R/6_final.spef $W/pnr/$N.spef; cp $R/1_2_yosys.v $W/synth/${N}_netlist.v
echo "route DRC lines: $(grep -c . $A/reports/asap7/${D}_cg_asap7/$V/5_route_drc.rpt || true)"
