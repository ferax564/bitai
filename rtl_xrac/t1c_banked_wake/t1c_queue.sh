#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C Phase 2 unattended queue (boat VM only): strictly one heavy job at a time. usage: t1c_queue.sh <job> ...
set -uo pipefail
cd "$(dirname "$0")"
export W=${W:-$HOME/t1c/p2} THREADS=4
Q=$W/logs/queue.log
run() { local t=$SECONDS; echo "$(date -u +%FT%T) START $*" >> $Q; "$@" >> $W/logs/queue_detail.log 2>&1; echo "$(date -u +%FT%T) rc=$? $((SECONDS - t))s $*" >> $Q; }
gl() {  # head verification, $1 design
  run ./t1c.sh xprop $1 4 pre
  run ./t1c.sh xprop $1 2 routed
  run ./t1c.sh glbuild $1 saif
  run ./t1c.sh glbuild $1 lsaif
  run ./t1c.sh latchchk $1
  for k in vcd hsaif hvcd; do run ./t1c.sh glbuild $1 $k; done
  run ./t1c.sh xchk $1
  run ./t1c.sh xchkpw $1
}
for j in "$@"; do case $j in
  wait_dn) until grep -q CHAIN_DONE ~/t1c/p2route_dn.log; do sleep 30; done ;;
  wake) run ./t1c_wake.sh route; run ./t1c_wake.sh gl; run ./t1c_wake.sh power ;;
  rtlgate) run ./t1c.sh rtlgate ;;
  dn_gl) gl dn_cg; run ./t1c.sh dn_gl; run ./t1c.sh power dn_cg ;;
  dn_route) run ./t1c.sh route dn_cg; run ./t1c.sh sta dn_cg ;;
  gdn_route) run ./t1c.sh route gdn40_cg; run ./t1c.sh sta gdn40_cg ;;
  gdn_gl) gl gdn40_cg; run ./t1c.sh gdn_gl; run ./t1c.sh power gdn40_cg ;;
  h32_route) run ./t1c_head32k.sh route; run ./t1c_head32k.sh sta ;;
  h32_gl) run ./t1c_head32k.sh gl; run ./t1c_head32k.sh sim; run ./t1c_head32k.sh power ;;
  h32_fp8) run ./t1c_head32k.sh synth 8; run ./t1c_head32k.sh fp8 ;;
  *) run ./$j ;;
esac; done
echo "$(date -u +%FT%T) QUEUE_DONE $*" >> $Q
