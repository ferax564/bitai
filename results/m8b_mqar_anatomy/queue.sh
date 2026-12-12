#!/bin/bash
# M8B job queue (boat VM only): 4 workers x OMP_NUM_THREADS=2 pull lines from jobs.txt (editable while running).
cd "$(dirname "$0")/../.."
O=results/m8b_mqar_anatomy
mkdir -p $O/logs $O/runs
Q=$O/jobs.txt
worker() {
  while true; do
    job=$(flock $Q.lock sh -c "head -1 $Q; sed -i 1d $Q")
    [ -z "$job" ] && break
    set -- $job
    echo "$(date -u +%H:%M:%S) START w$1 $job" >> $O/logs/queue.log
    OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m8b_mqar_anatomy_hybrid.py --run --arm $1 --seed $2 \
      --outdir $O/runs > $O/logs/$1_s$2.log 2>&1
    echo "$(date -u +%H:%M:%S) END rc=$? $job" >> $O/logs/queue.log
  done
}
for w in 1 2 3 4; do worker & done
wait
echo "$(date -u +%H:%M:%S) QUEUE_DONE" >> $O/logs/queue.log
