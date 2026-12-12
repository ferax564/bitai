#!/bin/bash
# M8B job queue v2 (boat VM only): jobs2.txt lines "ARM SEED [LR]"; 4 workers x OMP_NUM_THREADS=2.
# A worker only starts a job when fewer than 4 bench processes are running (v1 stragglers finish first).
cd "$(dirname "$0")/../.."
O=results/m8b_mqar_anatomy
Q=$O/jobs2.txt
worker() {
  while true; do
    while [ "$(pgrep -fc 'bench_m8b_mqar_anatomy_hybrid.py --run')" -ge 4 ]; do sleep 10; done
    job=$(flock $Q.lock sh -c "head -1 $Q; sed -i 1d $Q")
    [ -z "$job" ] && break
    set -- $job
    lr=${3:-2e-3}
    echo "$(date -u +%H:%M:%S) START $job" >> $O/logs/queue.log
    OMP_NUM_THREADS=2 $HOME/venv/bin/python tools/bench_m8b_mqar_anatomy_hybrid.py --run --arm $1 --seed $2 --lr $lr \
      --outdir $O/runs > $O/logs/$1_s$2_lr$lr.log 2>&1
    echo "$(date -u +%H:%M:%S) END rc=$? $job" >> $O/logs/queue.log
    sleep $((RANDOM % 5))
  done
}
for w in 1 2 3 4; do worker & sleep 3; done
wait
echo "$(date -u +%H:%M:%S) QUEUE2_DONE" >> $O/logs/queue.log
