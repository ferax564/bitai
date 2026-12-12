#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M10b-route-v2 unattended phase runner (boat.dev VM ONLY). Phases are strictly serial around TritonRoute so that at
# most ONE route runs and no gate-level work overlaps a GDN detailed route (16 GB VM, v1 peaks: gdn40 13.5 GB).
#   after_route <d>   wait for the route of <d> to exit; resume the post-route tail from <d>.droute.odb if the flow
#                     did not reach ROUTE_DONE (post_route.tcl); DRC count; OpenSTA timing (+ slice)
#   dn_work           DN gate-level builds (flat SAIF/VCD, hierarchical SAIF/VCD) -> full GL replays -> xchk -> X-prop
#                     -> power (+ slice power)
#   route <d>         launch the matched route of <d> alone (THREADS=6) and record the live container env
#   gdn_work <d>      GDN gate-level job (directed full + 32 x 8 P64/P128 + idle) -> [gdn40: hier builds, xchk,
#                     4 phase-SAIF anchors] -> X-prop -> power
#   track_route / track_gl  the two parallel tracks used after the DN route finished (see below)
#   all               after_route dn -> dn_work -> route gdn40 -> ... -> gdn_work gdn8
set -uo pipefail
cd "$(dirname "$0")"
export W=${W:-$HOME/m10b2}
PDK=${PDK:-$HOME/pdk}
L=$W/logs/phase.log
log() { echo "$(date -u +%FT%T) $*" | tee -a $L; }
J=./v2_jobs.sh

after_route() {
  local D=$1
  while pgrep -f "run_m10b_route.sh pnr" > /dev/null; do sleep 60; done
  log "$D route exited"
  if ! grep -q ROUTE_DONE $W/logs/pnr_$D.log; then
    [ -f $W/pnr/$D.droute.odb ] || { log "$D: no droute.odb - route failed"; return 1; }
    PDK=$PDK OUT=$W/pnr/$D PERIOD_NS=40 THREADS=6 ./or_docker.sh -no_init -exit post_route.tcl > $W/logs/pnr_${D}_post.log 2>&1
    grep -q ROUTE_DONE $W/logs/pnr_${D}_post.log || { log "$D post_route FAILED"; return 1; }
    log "$D post-route resumed from droute.odb OK"
  fi
  log "$D DRC report lines: $(grep -c . $W/pnr/$D.drc.rpt || true); last violations: $(grep 'Number of violations' $W/logs/pnr_$D.log | tail -1)"
  W=$W DESIGNS="$D" ./run_m10b_route.sh sta >> $L 2>&1
  touch $W/pnr/$D.ready
}

dn_work() {
  for K in saif vcd hsaif hvcd; do GLJ=4 $J glbuild dn $K >> $L 2>&1 || return 1; done
  $J dn_gl >> $L 2>&1; log "dn_gl rc=$?"
  dn_rest
}
dn_rest() {
  $J xchk dn >> $L 2>&1; log "xchk dn rc=$?"
  $J xprop dn 4 >> $L 2>&1; log "xprop dn rc=$?"
  $J power slice >> $L 2>&1; log "power slice rc=$?"
  $J power dn >> $L 2>&1; log "power dn rc=$?"
  $J xchkpw dn >> $L 2>&1; log "xchkpw dn rc=$?"
}

route() {
  local D=$1
  until [ -s $W/synth/${D}_netlist.v ]; do sleep 60; done
  W=$W DESIGNS=$D THREADS=6 ./run_m10b_route.sh pnr > $W/logs/pnr_$D.driver.log 2>&1 &
  sleep 90
  for c in $(sudo docker ps -q); do
    sudo docker inspect --format '{{json .Config.Env}}' $c | tr ',' '\n' | grep -E 'OUT=|UTIL|DENS|PIN_MIN|PERIOD|THREADS|NET=|TOP=' | sed "s#$HOME/#~/#"
  done > $W/logs/pnr_env_$D.txt
  log "$D route launched; env: $(tr '\n' ' ' < $W/logs/pnr_env_$D.txt)"
  wait
}

gdn_work() {
  local D=$1
  GLJ=2 ./gdn_gl_job.sh $D 8 > $W/logs/gdn_gl_job_$D.log 2>&1; r=$?; log "gdn_gl_job $D rc=$r"; [ $r = 0 ] || return 1; touch $W/gl/$D.gljob.done
  if [ $D = gdn40 ]; then
    for K in vcd hsaif hvcd; do GLJ=2 $J glbuild $D $K >> $L 2>&1; done
    $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
    for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchor $D ${a%%:*} ${a#*:} & done; wait
    log "anchors $D done"
  fi
  $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  if [ $D = gdn40 ]; then
    for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchorpw $D ${a%%:*} ${a#*:} >> $L 2>&1; done
    log "anchorpw $D done"
    $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
  fi
}

# two tracks (restart after the DN route): routes strictly one at a time; gdn8's route waits for the 11-process
# gdn40 gl job so that only the 4 single-trace anchors (~0.5 GB each) can overlap a GDN detailed route
track_route() {
  route gdn40 && after_route gdn40 && { until [ -f $W/gl/gdn40.gljob.done ]; do sleep 60; done; } && route gdn8 && \
    after_route gdn8
  log "TRACK_ROUTE rc=$?"
}
track_gl() {
  while pgrep -f "v2_jobs.sh dn_gl" > /dev/null; do sleep 60; done
  log "dn_gl finished (GL shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_dn_*.log | tr '\n' ' '))"
  dn_rest
  until [ -f $W/pnr/gdn40.ready ]; do sleep 60; done; gdn_work gdn40
  until [ -f $W/pnr/gdn8.ready ]; do sleep 60; done; gdn_work gdn8
  log "TRACK_GL done"
}

track_gl2() {  # restart of the GL track after the gdn40 GL build was OOM-killed (verilator 4.8 GB + 4 cc1plus):
  # GDN GL only once no route is running, -j2
  until [ -f $W/pnr/gdn8.ready ]; do sleep 60; done
  while pgrep -f "run_m10b_route.sh pnr" > /dev/null; do sleep 60; done
  gdn_work gdn40; gdn_work gdn8
  log "TRACK_GL2 done"
}

track_gl3() {  # replaces track_gl2 after the gdn40 GL build was OOM-killed (verilator 4.8 GB + 4 cc1plus): no route
  # running; builds one at a time (-j2) with only the 4 single-trace anchors alongside; then the 11-process gdn40 batch,
  # then the gdn8 batch (each GDN Vtb ~0.5-0.8 GB)
  until [ -f $W/pnr/gdn8.ready ]; do sleep 60; done
  while pgrep -f "run_m10b_route.sh pnr" > /dev/null; do sleep 60; done
  GLJ=2 $J glbuild gdn40 saif >> $L 2>&1 || { log "glbuild gdn40 saif FAILED"; return 1; }
  apids=()
  for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchor gdn40 ${a%%:*} ${a#*:} & apids+=($!); done
  for x in "gdn8 saif" "gdn40 vcd" "gdn40 hsaif" "gdn40 hvcd"; do GLJ=2 $J glbuild $x >> $L 2>&1 || log "glbuild $x FAILED"; done
  $J xchk gdn40 >> $L 2>&1; log "xchk gdn40 rc=$?"
  SKIPBUILD=1 ./gdn_gl_job.sh gdn40 8 > $W/logs/gdn_gl_job_gdn40.log 2>&1; log "gdn_gl_job gdn40 rc=$?"
  SKIPBUILD=1 ./gdn_gl_job.sh gdn8 8 > $W/logs/gdn_gl_job_gdn8.log 2>&1; log "gdn_gl_job gdn8 rc=$?"
  $J xprop gdn40 2 >> $L 2>&1; log "xprop gdn40 rc=$?"
  $J xprop gdn8 2 >> $L 2>&1; log "xprop gdn8 rc=$?"
  $J xchkpw gdn40 >> $L 2>&1; log "xchkpw gdn40 rc=$?"
  $J power gdn40 >> $L 2>&1; log "power gdn40 rc=$?"
  $J power gdn8 >> $L 2>&1; log "power gdn8 rc=$?"
  rc=0; for p in "${apids[@]}"; do wait $p || rc=1; done; log "anchors gdn40 rc=$rc"
  for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchorpw gdn40 ${a%%:*} ${a#*:} >> $L 2>&1; done
  log "TRACK_GL3 done"
}

rtl_gate_gdn() {  # rebuild the GDN RTL models and rerun the GDN part of the 9-run RTL gate (DN RTL unchanged)
  export PATH=$HOME/oss-cad-suite/bin:$PATH
  VF="--cc --exe --build -O3 -j 4 -Wno-fatal -Wno-WIDTH -Wno-UNUSEDSIGNAL -Wno-DECLFILENAME --x-assign unique --x-initial unique"
  CF="-CFLAGS -O2 -CFLAGS -I$PWD -LDFLAGS -lcrypto"
  for m in 5:gdn40 1:gdn8; do
    rm -rf obj_rtl_${m#*:}
    verilator $VF $CF --top-module gdn_head_tile_v2 -GNMUL_PER_LANE=${m%%:*} gdn_head_tile_v2.sv tb_gdn_v2.cpp \
      -Mdir obj_rtl_${m#*:} -o Vtb > $W/logs/build_rtl_${m#*:}.log 2>&1 || { log "RTL build ${m#*:} FAILED"; return 1; }
  done
  mkdir -p $W/rtl3
  for d in gdn40 gdn8; do for a in H128_s0_P64 H128_s0_P128 directed_gdn_edge; do
    obj_rtl_$d/Vtb $W/vec $W/gold $a $W/rtl3/${d}_$a > $W/rtl3/${d}_$a.out 2>&1 &
  done; done; wait
  bad=$(grep -h -o '"[a-z_]*\(mismatch\|violations\)": [1-9][0-9]*' $W/rtl3/*.out | wc -l)
  ovf=$(grep -c M10B_OVF $W/rtl3/*.out | awk -F: '{s+=$2} END {print s}')
  n=$(grep -l '"total_cycles"' $W/rtl3/*.out | wc -l)
  log "RTL gate (gdn40+gdn8, final RTL): runs=$n nonzero_mismatch_fields=$bad M10B_OVF=$ovf"
  [ "$n" = 6 ] && [ "$bad" = 0 ] && [ "$ovf" = 0 ]
}
track_fix8() {  # gdn8 post-route setup fix (registered KU/WR shift amounts, NMUL=1 only) -> re-synth -> re-route alone
  rtl_gate_gdn || return 1
  W=$W DESIGNS="gdn40 gdn8" ./run_m10b_route.sh synth >> $L 2>&1
  log "gdn40 re-synth netlist identical to the routed one: $(cmp -s $W/synth/gdn40_netlist.v $W/synth/gdn40_netlist.prev.v && echo YES || echo NO)"
  PDK=$PDK NET=$W/synth/gdn8_netlist.v TOP=gdn_head_tile_v2_m8 UTIL=25 DENS=0.4 THREADS=4 PERIOD_NS=40 \
    ./or_docker.sh -no_init -exit place_sta.tcl > $W/logs/place_sta_gdn8_v2c.log 2>&1
  log "gdn8 v2c placement STA: $(grep -E 'slack \((MET|VIOLATED)\)' $W/logs/place_sta_gdn8_v2c.log | sed -n 4p)"
  until [ -f $W/gl/gdn40.builds.done ]; do sleep 60; done
  mkdir -p $W/pnr/gdn8_v2a
  for f in $W/pnr/gdn8.*; do mv $f $W/pnr/gdn8_v2a/; done
  mv $W/logs/pnr_gdn8.log $W/logs/pnr_gdn8_v2a.log; mv $W/sta/gdn8_timing.rpt $W/sta/gdn8_timing_v2a.rpt
  mv $W/logs/pnr_env_gdn8.txt $W/logs/pnr_env_gdn8_v2a.txt
  route gdn8 && after_route gdn8 && touch $W/pnr/gdn8.ready2
  log "TRACK_FIX8 rc=$?"
}
track_fix8b() {  # track_fix8 resumed after its RTL gate passed (synth already running in the background)
  while pgrep -f "run_m10b_route.sh synth" > /dev/null; do sleep 30; done
  log "gdn40 re-synth netlist identical to the routed one: $(cmp -s $W/synth/gdn40_netlist.v $W/synth/gdn40_netlist.prev.v && echo YES || echo NO)"
  PDK=$PDK NET=$W/synth/gdn8_netlist.v TOP=gdn_head_tile_v2_m8 UTIL=25 DENS=0.4 THREADS=4 PERIOD_NS=40 \
    ./or_docker.sh -no_init -exit place_sta.tcl > $W/logs/place_sta_gdn8_v2c.log 2>&1
  log "gdn8 v2c placement STA: $(grep -E 'slack \((MET|VIOLATED)\)' $W/logs/place_sta_gdn8_v2c.log | sed -n 4p)"
  until [ -f $W/gl/gdn40.builds.done ]; do sleep 60; done
  mkdir -p $W/pnr/gdn8_v2a
  for f in $W/pnr/gdn8.*; do mv $f $W/pnr/gdn8_v2a/; done
  mv $W/logs/pnr_gdn8.log $W/logs/pnr_gdn8_v2a.log; mv $W/sta/gdn8_timing.rpt $W/sta/gdn8_timing_v2a.rpt
  mv $W/logs/pnr_env_gdn8.txt $W/logs/pnr_env_gdn8_v2a.txt
  route gdn8 && after_route gdn8 && touch $W/pnr/gdn8.ready2
  log "TRACK_FIX8 rc=$?"
}
track_fix8c() {  # v2c (KU/WR exact rs52 split): RTL gate -> gdn8 synth -> gdn40 RTL equivalence -> placement STA ->
  # wait for $W/go8 (manual check of the placement margin) -> archive v2a -> route gdn8 alone
  while pgrep -f "glbuild gdn40 saif" > /dev/null; do sleep 30; done
  rtl_gate_gdn || return 1
  W=$W DESIGNS=gdn8 ./run_m10b_route.sh synth >> $L 2>&1
  sed -e "s#@OLD@#$W/rtl_gdn40_routed.sv#" -e "s#@NEW@#$PWD/gdn_head_tile_v2.sv#" equiv_gdn40.ys > $W/synth/equiv_gdn40.ys
  yosys -m slang -q -l $W/logs/equiv_gdn40.log -s $W/synth/equiv_gdn40.ys > /dev/null 2>&1
  log "gdn40 RTL equivalence (routed-netlist RTL vs final RTL, NMUL=5): rc=$? $(grep -E 'Found [0-9]+ unproven|Equivalence successfully proven' $W/logs/equiv_gdn40.log | tail -1)"
  PDK=$PDK NET=$W/synth/gdn8_netlist.v TOP=gdn_head_tile_v2_m8 UTIL=25 DENS=0.4 THREADS=4 PERIOD_NS=40 \
    ./or_docker.sh -no_init -exit place_sta.tcl > $W/logs/place_sta_gdn8_v2c.log 2>&1
  log "gdn8 v2c placement STA: $(grep -E 'slack \((MET|VIOLATED)\)' $W/logs/place_sta_gdn8_v2c.log | sed -n 4p)"
  until [ -f $W/go8 ] && [ -f $W/gl/gdn40.builds.done ]; do sleep 60; done
  mkdir -p $W/pnr/gdn8_v2a
  for f in $W/pnr/gdn8.*; do mv $f $W/pnr/gdn8_v2a/; done
  mv $W/logs/pnr_gdn8.log $W/logs/pnr_gdn8_v2a.log; mv $W/sta/gdn8_timing.rpt $W/sta/gdn8_timing_v2a.rpt
  mv $W/logs/pnr_env_gdn8.txt $W/logs/pnr_env_gdn8_v2a.txt
  route gdn8 && after_route gdn8 && touch $W/pnr/gdn8.ready2
  log "TRACK_FIX8 rc=$?"
}
track_fix8d() {  # v2d/v2e (+ registered y and CK shifts, merged WR rounding carry): RTL gate -> gdn8 synth -> placement STA ->
  # wait for $W/go8 -> archive v2a -> route gdn8 alone
  while pgrep -f "glbuild gdn40" > /dev/null; do sleep 30; done   # gdn40 GL cc1plus peaks ~10 GB (cgroup 16.2 GB, no swap)
  rtl_gate_gdn || return 1
  W=$W DESIGNS=gdn8 ./run_m10b_route.sh synth >> $L 2>&1
  PDK=$PDK NET=$W/synth/gdn8_netlist.v TOP=gdn_head_tile_v2_m8 UTIL=25 DENS=0.4 THREADS=4 PERIOD_NS=40 \
    ./or_docker.sh -no_init -exit place_sta.tcl > $W/logs/place_sta_gdn8_v2e.log 2>&1
  log "gdn8 v2e placement STA: $(grep -E 'slack \((MET|VIOLATED)\)' $W/logs/place_sta_gdn8_v2e.log | sed -n 4p)"
  until [ -f $W/go8 ] && [ -f $W/gl/gdn40.builds.done ]; do sleep 60; done
  mkdir -p $W/pnr/gdn8_v2a
  for f in $W/pnr/gdn8.*; do mv $f $W/pnr/gdn8_v2a/; done
  mv $W/logs/pnr_gdn8.log $W/logs/pnr_gdn8_v2a.log; mv $W/sta/gdn8_timing.rpt $W/sta/gdn8_timing_v2a.rpt
  mv $W/logs/pnr_env_gdn8.txt $W/logs/pnr_env_gdn8_v2a.txt
  route gdn8 && after_route gdn8 && touch $W/pnr/gdn8.ready2
  log "TRACK_FIX8 rc=$?"
}
track_fix8f() {  # v2f (+ 32 kept copies of the y-readout beat select): wait for the running gdn40 GL build -> RTL gate ->
  # gdn8 synth (check the copies survived) -> placement STA -> archive v2e -> route gdn8 alone
  while pgrep -f "glbuild gdn40" > /dev/null; do sleep 30; done
  rtl_gate_gdn || return 1
  W=$W DESIGNS=gdn8 ./run_m10b_route.sh synth >> $L 2>&1
  log "gdn8 v2f: lbc flops in synthesized netlist: $(grep -cE '\.Q\(\\lbc' $W/synth/gdn8_netlist.v)"
  PDK=$PDK NET=$W/synth/gdn8_netlist.v TOP=gdn_head_tile_v2_m8 UTIL=25 DENS=0.4 THREADS=4 PERIOD_NS=40 \
    ./or_docker.sh -no_init -exit place_sta.tcl > $W/logs/place_sta_gdn8_v2f.log 2>&1
  log "gdn8 v2f placement STA: $(grep -E 'slack \((MET|VIOLATED)\)' $W/logs/place_sta_gdn8_v2f.log | sed -n 4p)"
  touch $W/gdn8_v2f.placed
  mkdir -p $W/pnr/gdn8_v2e
  for f in $W/pnr/gdn8.*; do mv $f $W/pnr/gdn8_v2e/; done
  mv $W/logs/pnr_gdn8.log $W/logs/pnr_gdn8_v2e.log; mv $W/sta/gdn8_timing.rpt $W/sta/gdn8_timing_v2e.rpt
  mv $W/logs/pnr_env_gdn8.txt $W/logs/pnr_env_gdn8_v2e.txt
  [ -f $W/logs/pnr_gdn8_post.log ] && mv $W/logs/pnr_gdn8_post.log $W/logs/pnr_gdn8_post_v2e.log
  route gdn8 && after_route gdn8 && touch $W/pnr/gdn8.ready2
  log "TRACK_FIX8F rc=$?"
}
track_gl5() {  # replaces track_gl4 (anchors keep running as orphans; waited for by pgrep)
  while pgrep -f "glbuild gdn40 vcd" > /dev/null; do sleep 30; done
  until [ -f $W/gdn8_v2f.placed ]; do sleep 60; done
  for K in hsaif hvcd; do GLJ=1 $J glbuild gdn40 $K >> $L 2>&1 || log "glbuild gdn40 $K FAILED"; done
  $J xchk gdn40 >> $L 2>&1; log "xchk gdn40 rc=$?"
  $J xprop gdn40 2 >> $L 2>&1; log "xprop gdn40 rc=$?"
  $J xchkpw gdn40 >> $L 2>&1; log "xchkpw gdn40 rc=$?"
  SKIPBUILD=1 ./gdn_gl_job.sh gdn40 8 > $W/logs/gdn_gl_job_gdn40.log 2>&1; log "gdn_gl_job gdn40 rc=$?"
  $J power gdn40 >> $L 2>&1; log "power gdn40 rc=$?"
  until [ -f $W/pnr/gdn8.ready2 ] || grep -q "TRACK_FIX8F" $L; do sleep 60; done
  if [ -f $W/pnr/gdn8.ready2 ]; then
    GLJ=1 $J glbuild gdn8 saif >> $L 2>&1 && SKIPBUILD=1 ./gdn_gl_job.sh gdn8 8 > $W/logs/gdn_gl_job_gdn8.log 2>&1
    log "gdn_gl_job gdn8 rc=$?"
    $J xprop gdn8 2 >> $L 2>&1; log "xprop gdn8 rc=$?"
    $J power gdn8 >> $L 2>&1; log "power gdn8 rc=$?"
  fi
  while pgrep -f "v2_jobs.sh anchor " > /dev/null; do sleep 60; done
  log "anchors gdn40 finished: $(grep -L total_cycles $W/gl/anchors/*.out | wc -l) without a result record"
  for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchorpw gdn40 ${a%%:*} ${a#*:} >> $L 2>&1; done
  log "TRACK_GL5 done"
}
track_fix8g() {  # v2f route retry: the first v2f route was OOM-killed next to a gdn40 GL build -> route alone (anchors only)
  rm -f $W/pnr/gdn8.*; mv $W/logs/pnr_gdn8.log $W/logs/pnr_gdn8_v2f_oomkilled.log
  route gdn8 && after_route gdn8 && touch $W/pnr/gdn8.ready2
  log "TRACK_FIX8G rc=$?"
}
track_gl6() {  # replaces track_gl5: every remaining GDN build after the gdn8 route, split C++ functions, -j2
  until grep -q "TRACK_FIX8G" $L; do sleep 60; done
  for x in "gdn40 hsaif" "gdn40 hvcd"; do GLJ=2 $J glbuild $x >> $L 2>&1 || log "glbuild $x FAILED"; done
  [ -f $W/pnr/gdn8.ready2 ] && { GLJ=2 $J glbuild gdn8 saif >> $L 2>&1 || log "glbuild gdn8 saif FAILED"; }
  $J xchk gdn40 >> $L 2>&1; log "xchk gdn40 rc=$?"
  $J xprop gdn40 2 >> $L 2>&1; log "xprop gdn40 rc=$?"
  $J xchkpw gdn40 >> $L 2>&1; log "xchkpw gdn40 rc=$?"
  SKIPBUILD=1 ./gdn_gl_job.sh gdn40 8 > $W/logs/gdn_gl_job_gdn40.log 2>&1; log "gdn_gl_job gdn40 rc=$?"
  $J power gdn40 >> $L 2>&1; log "power gdn40 rc=$?"
  if [ -f $W/pnr/gdn8.ready2 ] && [ -x $W/gl/obj_gdn8_saif/Vtb ] && [ $W/gl/obj_gdn8_saif/Vtb -nt $W/pnr/gdn8.routed.v ]; then
    SKIPBUILD=1 ./gdn_gl_job.sh gdn8 8 > $W/logs/gdn_gl_job_gdn8.log 2>&1; log "gdn_gl_job gdn8 rc=$?"
    $J xprop gdn8 2 >> $L 2>&1; log "xprop gdn8 rc=$?"
    $J power gdn8 >> $L 2>&1; log "power gdn8 rc=$?"
  fi
  while pgrep -f "v2_jobs.sh anchor " > /dev/null; do sleep 60; done
  log "anchors gdn40 finished: $(grep -L total_cycles $W/gl/anchors/*.out | wc -l) without a result record"
  for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchorpw gdn40 ${a%%:*} ${a#*:} >> $L 2>&1; done
  log "TRACK_GL6 done"
}
track_gl4() {  # gdn40 GL (routed gdn40 unaffected by the NMUL=1-only fix). GDN flat-model builds peak ~8 GB
  # (verilator) + ~5.7 GB (cc1plus): one build at a time, -j1, never next to synth / placement / a detailed route
  sleep 120  # let track_fix8c start its RTL gate first
  while pgrep -f "run_m10b_route.sh synth|place_sta.tcl|equiv_gdn40|Mdir obj_rtl_|obj_rtl_gdn" > /dev/null; do sleep 30; done
  GLJ=1 $J glbuild gdn40 saif >> $L 2>&1 || { log "glbuild gdn40 saif FAILED"; return 1; }
  apids=()
  for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchor gdn40 ${a%%:*} ${a#*:} & apids+=($!); done
  touch $W/gl/gdn40.builds.done   # releases the gdn8 re-route (route + 4 anchors only)
  until [ -f $W/pnr/gdn8.ready2 ] || grep -q "TRACK_FIX8" $L; do sleep 60; done
  for K in vcd hsaif hvcd; do GLJ=1 $J glbuild gdn40 $K >> $L 2>&1 || log "glbuild gdn40 $K FAILED"; done
  [ -f $W/pnr/gdn8.ready2 ] && { GLJ=1 $J glbuild gdn8 saif >> $L 2>&1 || log "glbuild gdn8 saif FAILED"; }
  $J xchk gdn40 >> $L 2>&1; log "xchk gdn40 rc=$?"
  $J xprop gdn40 2 >> $L 2>&1; log "xprop gdn40 rc=$?"
  $J xchkpw gdn40 >> $L 2>&1; log "xchkpw gdn40 rc=$?"
  SKIPBUILD=1 ./gdn_gl_job.sh gdn40 8 > $W/logs/gdn_gl_job_gdn40.log 2>&1; log "gdn_gl_job gdn40 rc=$?"
  $J power gdn40 >> $L 2>&1; log "power gdn40 rc=$?"
  if [ -x $W/gl/obj_gdn8_saif/Vtb ] && [ $W/gl/obj_gdn8_saif/Vtb -nt $W/pnr/gdn8.routed.v ]; then
    SKIPBUILD=1 ./gdn_gl_job.sh gdn8 8 > $W/logs/gdn_gl_job_gdn8.log 2>&1; log "gdn_gl_job gdn8 rc=$?"
    $J xprop gdn8 2 >> $L 2>&1; log "xprop gdn8 rc=$?"
    $J power gdn8 >> $L 2>&1; log "power gdn8 rc=$?"
  fi
  rc=0; for p in "${apids[@]}"; do wait $p || rc=1; done; log "anchors gdn40 rc=$rc"
  for a in H128_s0_P64:0 H128_s0_P64:19 H128_s0_P128:9 H128_s0_P128:28; do $J anchorpw gdn40 ${a%%:*} ${a#*:} >> $L 2>&1; done
  log "TRACK_GL4 done"
}

all() {  # the whole remaining v2 sequence, serial
  after_route dn && dn_work && route gdn40 && after_route gdn40 && gdn_work gdn40 && route gdn8 && after_route gdn8 && \
    gdn_work gdn8
  log "ALL rc=$?"
}

"$@"; exit $?  # same line: a running bash never reads past this even if the file is edited
