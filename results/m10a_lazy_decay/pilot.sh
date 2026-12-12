#!/bin/bash
# M10a 4-lane timing pilot: 5 train steps at P=32 + one 32-seq P=64 eval per arm (contended, like the real queue).
cd "$(dirname "$0")/../.."
O=results/m10a_lazy_decay
mkdir -p $O/logs
lane() { for a in "$@"; do OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py --time --arm $a $CFG 2>&1 | tail -1 >> $O/logs/pilot.jsonl; done; }
lane C128 S32 Q64 F32 & lane G128 C64 S64 Q32 & lane Q128 G64 C32 & lane S128 F128 F64 G32 &
wait
echo PILOT_DONE >> $O/logs/pilot.jsonl
