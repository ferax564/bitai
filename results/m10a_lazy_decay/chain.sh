#!/bin/bash
# M10a run chain (boat VM only): pilot -> Part 1 synth + G2 (locked cfg) -> 4-lane training queue.
cd "$(dirname "$0")/../.."
O=results/m10a_lazy_decay
export CFG="--bins 4 --terms 2 --headroom 6 --e0 4"
bash $O/pilot.sh
PY="env OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py"
$PY --part1 synth $CFG > $O/logs/p1_synth.log 2>&1 &
$PY --part1 g2 $CFG > $O/logs/p1_g2.log 2>&1 &
wait
cp $O/jobs_planned.txt $O/jobs.txt
bash $O/queue.sh
