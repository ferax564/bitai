#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# VM helper: launch each block's PnR + post-route STA as soon as its (re)synthesized netlist is newer than $1 (a stamp
# file touched before synthesis). Tiles at the matched UTIL=25 / DENS=0.4; the latch slice at UTIL=40 / DENS=0.5.
cd "$(dirname "$0")"
STAMP=$1
declare -A done
LIST=${LIST:-"slice dn gdn8 gdn40"}
NL=$(echo $LIST | wc -w)
while [ ${#done[@]} -lt $NL ]; do
  for D in $LIST; do
    [ -n "${done[$D]:-}" ] && continue
    f=$HOME/m10b/synth/${D}_mapped_stat.txt
    if [ -f "$f" ] && [ "$f" -nt "$STAMP" ] && [ -f $HOME/m10b/synth/${D}_netlist.v ] && [ $HOME/m10b/synth/${D}_netlist.v -nt "$STAMP" ]; then
      done[$D]=1
      if [ $D = slice ]; then U=40; DN=0.5; T=2; else U=25; DN=0.4; T=4; fi
      ( DESIGNS=$D UTIL=$U DENS=$DN THREADS=$T ./run_m10b_route.sh pnr sta > $HOME/m10b/logs/pnr_$D.driver.log 2>&1 ) &
      echo "$(date +%T) launched pnr+sta $D"
    fi
  done
  sleep 30
done
wait
echo "$(date +%T) all pnr+sta done"
