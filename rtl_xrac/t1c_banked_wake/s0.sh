#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C Stage 0 jobs (boat VM only): s0.sh synth | place | cts <tag> "<cts args>" <dont_touch 0|1> <post_cts_repair 0|1>
set -euo pipefail
cd "$(dirname "$0")"
W=${W:-$HOME/t1c/w}; PDK=$HOME/pdk; LIB=$PDK/sky130_fd_sc_hd__tt_025C_1v80.lib
export PATH=$HOME/oss-cad-suite/bin:$PATH
mkdir -p $W
IMG=openroad/orfs@sha256:1293f4c35c3035974dbd9cc4ef9e78796e78ccc28eb513ab1e351f24573c7490
ord() { sudo docker run --rm --user "$(id -u):$(id -g)" -v "$HOME:$HOME" -w "$PWD" "$@"; }
OR="/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit"
case $1 in
synth)
  O=$W/dn_cg
  sed -e "s#@READ@#read_slang -DSYNTHESIS -I. dn_head_tile_cg.sv --top dn_head_tile_cg#" -e "s#@TOP@#dn_head_tile_cg#g" \
      -e "s#@NAME@#dn_head_tile_cg#" -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$O#g" -e "s#@DPS@#40000#" synth.ys > $O.ys
  yosys -m slang -q -l $O.yosys.log -s $O.ys > /dev/null 2>&1
  grep -E "Chip area|dlclkp" ${O}_mapped_stat.txt; echo SYNTH_DONE ;;
place)
  ord -e PDK=$PDK -e NET=$W/dn_cg_netlist.v -e TOP=dn_head_tile_cg -e OUT=$W/dn_cg -e PERIOD_NS=40 -e UTIL=${UTIL:-25} -e DENS=${DENS:-0.4} \
      -e THREADS=4 -e PIN_MIN_DIST=4.0 $IMG $OR s0_place.tcl > $W/place.log 2>&1; grep PLACE_DONE $W/place.log ;;
cts)
  ord -e PDK=$PDK -e ODB=$W/dn_cg.placed.odb -e OUT=$W/cts_$2 -e PERIOD_NS=40 -e THREADS=4 -e "CTS_ARGS=$3" -e DT_ICG=$4 -e POST_CTS_REPAIR=$5 -e MARGIN=${MARGIN:-0} -e GRT=${GRT:-0} \
      $IMG $OR s0_cts.tcl > $W/cts_$2.log 2>&1 || true
  grep -E "ICG_|CTS-0233|CTS-0232|ELEC|^wns|^tns|worst slack|CTS_DONE|ERROR|setup skew|GRT_REPAIR_ROUND|overflow|Inserted" $W/cts_$2.log ;;
esac
