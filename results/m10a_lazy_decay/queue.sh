#!/bin/bash
# M10a job queue (boat VM only): 4 workers x OMP_NUM_THREADS=2 pull "ARM SEED" lines from jobs.txt (editable live).
# Lazy-decay grid is locked by Part 1 and passed via $CFG (e.g. "--bins 16 --terms 3 --headroom 1 --e0 4").
cd "$(dirname "$0")/../.."
O=results/m10a_lazy_decay
mkdir -p $O/logs $O/runs
Q=$O/jobs.txt
worker() {
  while true; do
    job=$(flock $Q.lock sh -c "head -1 $Q; sed -i 1d $Q")
    [ -z "$job" ] && break
    set -- $job
    echo "$(date -u +%H:%M:%S) START w$1 $job" >> $O/logs/queue.log
    OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py --run --arm $1 --seed $2 $CFG \
      --outdir $O/runs > $O/logs/$1_s$2.log 2>&1
    echo "$(date -u +%H:%M:%S) END rc=$? $job" >> $O/logs/queue.log
  done
}
for w in 1 2 3 4; do worker & done
wait
echo "$(date -u +%H:%M:%S) QUEUE_DONE" >> $O/logs/queue.log
