#!/bin/bash
# M10a Part 1 (boat VM only): falsify lazy-decay int16 on the M6 DN4S checkpoint + synthetic decay traces.
cd "$(dirname "$0")/../.."
O=results/m10a_lazy_decay
mkdir -p $O/logs $O/part1
PY="env OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py"
( $PY --part1 base > $O/logs/p1_base.log 2>&1; $PY --part1 grid --bins 16 --terms 3 > $O/logs/p1_grid_16_3.log 2>&1 ) &
( $PY --part1 grid --bins 4 --terms 2 > $O/logs/p1_grid_4_2.log 2>&1; $PY --part1 grid --bins 8 --terms 3 > $O/logs/p1_grid_8_3.log 2>&1 ) &
( $PY --part1 grid --bins 4 --terms 3 > $O/logs/p1_grid_4_3.log 2>&1; $PY --part1 grid --bins 16 --terms 2 > $O/logs/p1_grid_16_2.log 2>&1 ) &
( $PY --part1 grid --bins 8 --terms 2 > $O/logs/p1_grid_8_2.log 2>&1; $PY --self-test > $O/logs/selftest.log 2>&1 ) &
wait
echo P1_DONE >> $O/logs/p1_status
