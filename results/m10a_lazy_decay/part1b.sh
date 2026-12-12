#!/bin/bash
# M10a Part 1b (boat VM only): rescale-headroom sweep on the simplest grid that passed (accuracy vs rescale rate).
cd "$(dirname "$0")/../.."
O=results/m10a_lazy_decay
PY="env OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py"
G=${GRID:-"--bins 4 --terms 2"}
for h in 2 4 6 8; do $PY --part1 grid $G --headroom $h > $O/logs/p1b_grid_h$h.log 2>&1 & done
wait
echo P1B_DONE >> $O/logs/p1_status
