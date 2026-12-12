#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-B unattended phase runner (boat VM only; 16 GB, ~1 GB swap). Same OOM discipline as M10b-route-v2 (v2_phase.sh):
#  * at most ONE OpenROAD route alive; Verilator gate-level BUILDS never overlap a route (gdn40 GL verilator ~4.8 GB)
#  * only light gate-level replays (dn_cg shards, <~0.5 GB each) overlap a route
# main: dn_cg route -> dn_cg GL builds -> [bg: dn_cg GL replays/xchk/xprop/power]
#       -> xrac route -> xrac GL builds + replays + power -> int8 route -> int8 ditto
#       -> gdn40_cg route (last, so its long GL work runs with no route alive) -> gdn40_cg GL work
# PIN_MIN_DIST: 4.0 (spec) first; falls back to 2.0 then 1.2 um ONLY if I/O pin placement fails (~3.6k-pin body tiles).
set -uo pipefail
cd "$(dirname "$0")"
export W=${W:-$HOME/t1b}
L=$W/logs/phase.log
log() { echo "$(date -u +%FT%T) $*" | tee -a $L; }
J=./t1b.sh

route_one() {
  local D=$1 rc=1
  until [ -s $W/synth/${D}_netlist.v ] && [ -s $W/synth/${D}_mapped_stat.txt ]; do sleep 60; done
  # adopt a route of $D already in flight (phase-script restart) instead of launching a second one
  while pgrep -f "t1b.sh route $D\$" > /dev/null; do sleep 60; done
  if [ -f $W/pnr/$D.ready ]; then
    [ -s $W/sta/${D}_timing.rpt ] || { $J sta $D >> $L 2>&1; log "sta $D rc=$?"; }
    return 0
  fi
  for PMD in ${PMDS:-4.0 2.0 1.2}; do
    PIN_MIN_DIST=$PMD THREADS=${RTHREADS:-6} $J route $D >> $L 2>&1; rc=$?
    log "route $D PIN_MIN_DIST=$PMD rc=$rc"
    [ $rc = 0 ] && break
    # retry with denser pins ONLY when I/O pin placement itself failed; anything else is fatal
    grep -qE "\[ERROR PPL-" $W/logs/pnr_$D.log || break
    cp $W/logs/pnr_$D.log $W/logs/pnr_${D}_pmd${PMD}_failed.log
  done
  [ $rc = 0 ] && { $J sta $D >> $L 2>&1; log "sta $D rc=$?"; }
  return $rc
}
builds() {  # $1 design, rest kinds
  local D=$1; shift
  for K in "$@"; do GLJ=2 $J glbuild $D $K >> $L 2>&1; log "glbuild $D $K rc=$?"; done
}
dn_track() {
  $J dn_gl >> $L 2>&1; log "dn_gl rc=$? (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_dn_cg_*.log | tr '\n' ' '))"
  $J xchk dn_cg >> $L 2>&1; log "xchk dn_cg rc=$?"
  $J xprop dn_cg 4 >> $L 2>&1; log "xprop dn_cg rc=$?"
  $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
  $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?"
  log "DN_TRACK done"
}
body_work() {
  local D=$1
  until [ -f $W/bodyvec/body_vectors_meta.json ]; do sleep 60; done
  [ -f $W/rtl/$D.rtl.done ] || { $J body_rtl $D > $W/logs/body_rtl_$D.log 2>&1; log "body_rtl $D rc=$?"; touch $W/rtl/$D.rtl.done; }
  builds $D saif vcd hsaif hvcd
  $J body_gl $D > $W/logs/body_gl_$D.log 2>&1; log "body_gl $D rc=$?"
  $J body_power $D >> $L 2>&1; log "body_power $D rc=$?"
  $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
  $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
  $J body_xprop $D >> $L 2>&1; log "body_xprop $D rc=$?"
}
gdn_work() {
  local D=gdn40_cg apids=()
  builds $D saif
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchor $D ${a%%:*} ${a#*:} & apids+=($!); done
  builds $D vcd hsaif hvcd
  $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
  $J gdn_gl >> $L 2>&1; log "gdn_gl rc=$? (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_${D}_*.log | tr '\n' ' '))"
  $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?"
  $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
  rc=0; for p in "${apids[@]}"; do wait $p || rc=1; done; log "anchors $D rc=$rc"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchorpw $D ${a%%:*} ${a#*:} >> $L 2>&1; log "anchorpw $D $a rc=$?"; done
  log "GDN_WORK done"
}
regate_main() {  # after the per-beat-bank wire-view fix: re-run the 6-run RTL gate, re-synth both heads, then main
  [ "${SKIP_SIMS:-0}" = 1 ] || $J rtlgate > $W/logs/rtlgate2.out 2>&1
  $J rtlgate_summary >> $W/logs/rtlgate2.out 2>&1 || { log "RTL GATE (rerun) FAILED - stop"; return 1; }
  $J synth dn_cg gdn40_cg > $W/logs/synth_heads2.out 2>&1; log "re-synth heads: $(tr '\n' ' ' < $W/logs/synth_heads2.out)"
  for D in dn_cg gdn40_cg; do
    [ -s $W/synth/${D}_netlist.v ] && ! grep -q '\$mem' $W/synth/${D}_mapped_stat.txt || { log "synth $D bad - stop"; return 1; }
  done
  main
}
resume_solo() {  # after the int8 / gdn40_cg OOM kills (13.3 GB openroad + 6 dn_cg GL replays): routes strictly ALONE
  until grep -q "DN_TRACK done" $L; do sleep 60; done
  while pgrep -f "[o]bj_dn_cg_saif/Vtb" > /dev/null; do sleep 60; done
  # int8 pins already placed at 2.0 um in the OOM-killed attempt (4.0: PPL-0024), so start there
  PMDS="2.0 1.2" RTHREADS=4 route_one int8 && body_work int8
  RTHREADS=4 route_one gdn40_cg && gdn_work
  log "RESUME_SOLO done"
}
resume2() {  # after the ICG sim-model fix (negedge-capture enable; see sky130_icg_models.v) and the OOM kills.
  # Memory plan (16 GB): a route (THREADS=4) overlaps ONLY the 4 dn_cg GL shards (~0.37 GB each); every Verilator
  # build and every other replay starts after the last route; gdn40_cg's 11-process GL job starts after the dn shards.
  local X=$W/gl/obj_dn_cg_saif/Vtb dpids=() apids=()
  for A in C128_s0_P64 C128_s0_P128; do ./gl_shards.sh dn_cg $A 2 > $W/logs/gl_dn_cg_${A#C128_s0_}.log 2>&1 & dpids+=($!); done
  M10B_IDLE=20000 $X $W/vec $W/gold directed_dn_edge $W/gl/dn_cg_idle $W/gl/dn_cg_idle.saif +verilator+rand+reset+2 > $W/gl/dn_cg_idle.out 2>&1 & dpids+=($!)
  PMDS="2.0 1.2" RTHREADS=4 route_one int8
  RTHREADS=4 route_one gdn40_cg || { log "gdn40_cg route failed - stop"; return 1; }
  local D=gdn40_cg
  builds $D saif
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchor $D ${a%%:*} ${a#*:} & apids+=($!); done
  [ -f $W/pnr/int8.ready ] && body_work int8
  builds $D vcd hsaif hvcd
  $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
  rc=0; for p in "${dpids[@]}"; do wait $p || rc=1; done
  log "dn_cg GL shards + idle rc=$rc (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_dn_cg_*.log | tr '\n' ' '))"
  builds dn_cg vcd hsaif hvcd
  $J xchk dn_cg >> $L 2>&1; log "xchk dn_cg rc=$?"
  $J xprop dn_cg 4 >> $L 2>&1; log "xprop dn_cg rc=$?"
  $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
  $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?"
  $J gdn_gl >> $L 2>&1; log "gdn_gl rc=$? (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_${D}_*.log | tr '\n' ' '))"
  $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?"
  $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
  rc=0; for p in "${apids[@]}"; do wait $p || rc=1; done; log "anchors $D rc=$rc"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchorpw $D ${a%%:*} ${a#*:} >> $L 2>&1; log "anchorpw $D $a rc=$?"; done
  log "RESUME2 done"
}
resume3() {  # gdn40_cg re-route with the post-CTS repair_design (see route_sky130.tcl) + the P128 dn_cg shards relaunched
  # (4 shards) + int8 after the dn shards; builds never overlap a route; gdn40_cg anchors start right after its build
  local D=gdn40_cg apids=()
  TAG= ./gl_shards.sh dn_cg C128_s0_P128 4 > $W/logs/gl_dn_cg_P128.log 2>&1 &
  local dpid=$!
  POST_CTS_REPAIR=1 PMDS="4.0" RTHREADS=4 route_one $D || { log "$D route failed - stop"; return 1; }
  builds $D saif
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchor $D ${a%%:*} ${a#*:} & apids+=($!); done
  wait $dpid; log "dn_cg P128 GL shards rc=$? ($(tail -1 $W/logs/gl_dn_cg_P128.log))"
  rm -f $W/pnr/int8.ready
  PMDS="2.0 1.2" RTHREADS=4 route_one int8
  builds $D vcd hsaif hvcd
  $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
  builds dn_cg vcd hsaif hvcd
  $J xchk dn_cg >> $L 2>&1; log "xchk dn_cg rc=$?"
  $J xprop dn_cg 4 >> $L 2>&1; log "xprop dn_cg rc=$?"
  $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
  $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?"
  [ -f $W/pnr/int8.ready ] && body_work int8
  $J gdn_gl >> $L 2>&1; log "gdn_gl rc=$? (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_${D}_*.log | tr '\n' ' '))"
  $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?"
  $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
  rc=0; for p in "${apids[@]}"; do wait $p || rc=1; done; log "anchors $D rc=$rc"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchorpw $D ${a%%:*} ${a#*:} >> $L 2>&1; log "anchorpw $D $a rc=$?"; done
  log "RESUME3 done"
}
resume4() {  # replaces the serial tail of resume3 (time budget): adopt the running int8 route, then three parallel
  # lanes (no route alive any more; gdn40_cg anchors keep running from resume3)
  local D=gdn40_cg
  PMDS="2.0 1.2" RTHREADS=4 route_one int8
  ( $J gdn_gl >> $L 2>&1; log "gdn_gl rc=$? (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_${D}_*.log | tr '\n' ' '))"
    $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?"
    builds $D vcd hsaif hvcd
    $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
    $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?" ) &
  ( builds dn_cg vcd hsaif hvcd
    $J xchk dn_cg >> $L 2>&1; log "xchk dn_cg rc=$?"
    $J xprop dn_cg 4 >> $L 2>&1; log "xprop dn_cg rc=$?"
    $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
    $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?" ) &
  ( [ -f $W/pnr/int8.ready ] && body_work int8 ) &
  wait
  log "RESUME4 lanes done"
  until [ -s $W/gl/anchors/${D}_H128_s0_P64_j0.out ] && [ -s $W/gl/anchors/${D}_H128_s0_P128_j9.out ] && \
        ! pgrep -f "[o]bj_${D}_saif/Vtb .*anchors" > /dev/null; do sleep 60; done
  log "anchors $D done"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchorpw $D ${a%%:*} ${a#*:} >> $L 2>&1; log "anchorpw $D $a rc=$?"; done
  log "RESUME4 done"
}
tail5() {  # resume4's dn and int8 lanes were OOM-killed at 08:54 / 09:05 (Verilator builds of 5-9 GB next to 11 gdn40_cg
  # sims; the user cgroup has memory.swap.max=0, so the swap file does not help user jobs). Everything left runs
  # serially here once the gdn lane ends; resume4's own tail (anchor wait -> power -> anchorpw) is taken over.
  until grep -q "RESUME4 lanes done" $L; do sleep 60; done
  pkill -f "[t]1b_phase.sh resume4"; log "tail5: resume4 tail taken over"
  body_work int8
  builds dn_cg vcd hsaif hvcd
  $J xchk dn_cg >> $L 2>&1; log "xchk dn_cg rc=$?"
  $J xprop dn_cg 4 >> $L 2>&1; log "xprop dn_cg rc=$?"
  $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
  $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?"
  local D=gdn40_cg
  until [ -s $W/gl/anchors/${D}_H128_s0_P64_j0.out ] && [ -s $W/gl/anchors/${D}_H128_s0_P128_j9.out ] && \
        ! pgrep -f "[o]bj_${D}_saif/Vtb .*anchors" > /dev/null; do sleep 60; done
  log "anchors $D done"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchorpw $D ${a%%:*} ${a#*:} >> $L 2>&1; log "anchorpw $D $a rc=$?"; done
  log "TAIL5 done"
}
tail6() {  # replaces resume4's tail and tail5 (time budget, 13:xx): the gdn40_cg full-trace anchors run at ~32 cycles/s
  # (1.6M / 2.4M cycles -> 14 h / 21 h), so each is stopped once its s1 window is closed (v2 anchors: s1/s2/s3 within
  # 0.2 %) and its clear/t0/s1 phases are measured (anchorpw_partial). Order keeps every >5 GB job away from the
  # 10 gdn40_cg shards (user cgroup swap 0): A anchors, B dn_cg (5 GB builds fit next to the shards), C int8 (9 GB
  # builds) only after gdn_gl, D gdn40_cg tail.
  local D=gdn40_cg A=$W/gl/anchors/gdn40_cg_H128_s0
  until [ -s ${A}_P64_j0_s1.saif ] && [ -s ${A}_P128_j9_s1.saif ]; do sleep 60; done
  kill $(pgrep -f "[o]bj_${D}_saif/Vtb .*anchors"); log "anchors $D stopped after s1 (partial-trace anchors)"
  for a in H128_s0_P64:0 H128_s0_P128:9; do $J anchorpw_partial $D ${a%%:*} ${a#*:} >> $L 2>&1; log "anchorpw_partial $D $a rc=$?"; done
  builds dn_cg vcd hsaif hvcd
  $J xchk dn_cg >> $L 2>&1; log "xchk dn_cg rc=$?"
  $J xprop dn_cg 4 >> $L 2>&1; log "xprop dn_cg rc=$?"
  $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
  $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?"
  while pgrep -f "[t]1b.sh gdn_gl" > /dev/null; do sleep 60; done
  log "gdn_gl done (shards: $(grep -h 'rc=\|ERROR' $W/logs/gl_${D}_*.log | tr '\n' ' '))"
  body_work int8
  $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?"
  builds $D vcd hsaif hvcd
  $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
  $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
  $J power $D >> $L 2>&1; log "power $D rc=$?"
  log "TAIL6 done"
}
tail7() {  # replaces tail6 at 16:3x: the gdn40_cg shards are done and xprop dn_cg (iverilog, 1 core) leaves 7 cores
  # idle, so the rest runs as three lanes; every heavy step (Verilator build <= 9 GB, OpenSTA power) holds one flock,
  # so at most one heavy job is alive at a time (user cgroup swap 0)
  local LK=$W/heavy.lock D=gdn40_cg
  hv() { flock $LK "$@"; }
  hb() { local d=$1; shift; for K in "$@"; do GLJ=2 hv $J glbuild $d $K >> $L 2>&1; log "glbuild $d $K rc=$?"; done; }
  ( while pgrep -f "[t]1b.sh xprop dn_cg" > /dev/null; do sleep 60; done
    log "xprop dn_cg finished (started by tail6; rc in xprop/dn_cg_xprop.json)"
    hv $J power dn_cg >> $L 2>&1; log "power dn_cg rc=$?"
    hv $J xchkpw dn_cg >> $L 2>&1; log "xchkpw dn_cg rc=$?" ) &
  ( hb int8 saif vcd hsaif hvcd
    $J body_gl int8 > $W/logs/body_gl_int8.log 2>&1; log "body_gl int8 rc=$?"
    hv $J body_power int8 >> $L 2>&1; log "body_power int8 rc=$?"
    $J xchk int8 >> $L 2>&1; log "xchk int8 rc=$?"
    hv $J xchkpw int8 >> $L 2>&1; log "xchkpw int8 rc=$?"
    $J body_xprop int8 >> $L 2>&1; log "body_xprop int8 rc=$?" ) &
  ( $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?" ) &
  ( hb $D vcd hsaif hvcd
    $J xchk $D >> $L 2>&1; log "xchk $D rc=$?"
    hv $J xchkpw $D >> $L 2>&1; log "xchkpw $D rc=$?"
    hv $J power $D >> $L 2>&1; log "power $D rc=$?" ) &
  wait
  log "TAIL7 done"
}
tail8() {  # 16:4x: tail7's int8 lane lost its saif build to the cgroup OOM killer, because tail7's gdn40_cg xprop
  # iverilog compile (6.7 GB) ran outside the lock; both lanes were killed and re-run here with every iverilog compile
  # under the same heavy-job lock as tail7's remaining gdn40_cg / dn_cg lanes
  local LK=$W/heavy.lock D=gdn40_cg
  hv() { flock $LK "$@"; }
  hb() { local d=$1; shift; for K in "$@"; do GLJ=2 hv $J glbuild $d $K >> $L 2>&1; log "glbuild $d $K rc=$?"; done; }
  ( hb int8 saif vcd hsaif hvcd
    $J body_gl int8 > $W/logs/body_gl_int8.log 2>&1; log "body_gl int8 rc=$?"
    hv $J body_power int8 >> $L 2>&1; log "body_power int8 rc=$?"
    $J xchk int8 >> $L 2>&1; log "xchk int8 rc=$?"
    hv $J xchkpw int8 >> $L 2>&1; log "xchkpw int8 rc=$?"
    XP_ONLY=compile hv $J body_xprop int8 >> $L 2>&1; XP_ONLY=run $J body_xprop int8 >> $L 2>&1; log "body_xprop int8 rc=$?" ) &
  ( XP_ONLY=compile hv $J xprop $D 2 >> $L 2>&1; log "xprop $D compile rc=$?"
    XP_ONLY=run $J xprop $D 2 >> $L 2>&1; log "xprop $D rc=$?" ) &
  wait
  until grep -q "TAIL7 done" $L; do sleep 60; done
  log "TAIL8 done"
}
tail9() {  # 18:3x, time budget (VM TTL ~00:10; results must be collected from ~21:30): tail7/tail8 lanes killed - the
  # gdn40_cg xprop iverilog compile held the heavy lock for 80 min on one core and blocked everything. Strictly serial in
  # priority order (ledger power first, then int8 B1-body, then the SAIF-vs-VCD cross-checks); the flat-VCD builds are
  # skipped for int8 (the gate metric is hier SAIF vs hier VCD); gdn40_cg xprop is dropped (open item). Each step after
  # the deadline is logged as skipped. xprop dn_cg (vvp, started by tail6) keeps running.
  local D=gdn40_cg
  ok() { if [ "$(date -u +%H%M)" -lt 2130 ]; then return 0; fi; log "SKIPPED (time budget): $*"; return 1; }
  st() { ok "$*" && { $J "$@" >> $L 2>&1; log "$* rc=$?"; }; }
  st power dn_cg
  st power $D
  ok "glbuild int8 saif" && { GLJ=2 $J glbuild int8 saif >> $L 2>&1; log "glbuild int8 saif rc=$?"; }
  ok "body_gl int8" && { $J body_gl int8 > $W/logs/body_gl_int8.log 2>&1; log "body_gl int8 rc=$?"; }
  st body_power int8
  for K in hsaif hvcd; do ok "glbuild int8 $K" && { GLJ=2 $J glbuild int8 $K >> $L 2>&1; log "glbuild int8 $K rc=$?"; }; done
  st xchk int8
  st xchkpw int8
  for K in hsaif hvcd; do ok "glbuild $D $K" && { GLJ=2 $J glbuild $D $K >> $L 2>&1; log "glbuild $D $K rc=$?"; }; done
  st xchk $D
  st xchkpw $D
  st xchkpw dn_cg
  st body_xprop int8
  log "TAIL9 done"
}
tail10() {  # 20:3x: replaces tail9 after its "glbuild int8 hvcd" (adopted, still running). gdn40_cg hsaif+hvcd builds,
  # xchk and xchkpw (~100 min) no longer fit before collection (VM TTL ~00:10): gdn40_cg SAIF-vs-VCD is an open item.
  while pgrep -f "[t]1b.sh glbuild int8 hvcd" > /dev/null; do sleep 30; done
  log "glbuild int8 hvcd finished (started by tail9; status in logs/glbuild_int8_hvcd.log)"
  for s in "xchk int8" "xchkpw int8" "xchkpw dn_cg" "body_xprop int8"; do $J $s >> $L 2>&1; log "$s rc=$?"; done
  log "TAIL10 done"
}
int8_last() {  # int8_tile needs ~14.3 GB in detailed routing (OOM-killed at 6 and 4 threads); +12 GB swap file added
  # on the VM; route it strictly alone after everything else, then its body work
  until grep -q "RESUME2 done" $L; do sleep 120; done
  rm -f $W/pnr/int8.ready
  PMDS="2.0 1.2" RTHREADS=4 route_one int8 && body_work int8
  log "INT8_LAST done"
}
main() {
  route_one dn_cg && builds dn_cg saif vcd hsaif hvcd
  ( dn_track ) &
  route_one xrac && body_work xrac
  route_one int8 && body_work int8
  route_one gdn40_cg && gdn_work
  wait
  log "MAIN done"
}
"$@"; exit $?
