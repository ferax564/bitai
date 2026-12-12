#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M6 Part 1 job queue (boat VM only): 4 parallel slots x OMP_NUM_THREADS=2, priority order
# (seed 0 matrix -> 1B gap test -> FPTF-long LR pair -> seed 1 -> seed 2). Each job logs to its own file.
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/venv/bin/python}
O=results/m6_mqar_dn_rtl/mqar
mkdir -p $O/logs
J=()
add() { J+=("OMP_NUM_THREADS=2 $PY tools/bench_m6_fair_mqar.py --run --arm $1 --seed $2 --steps $3 --lr $4 --task $5 --outdir $O > $O/logs/$5_$1_s$2_n$3_lr$4.log 2>&1"); }
for a in DN4S FDN4S FPGDNS FPTFS DN4N FPGDNN; do add $a 0 1500 2e-3 fair; done
for a in DN4S FDN4S FPGDNS FPTFS; do add $a 0 1500 2e-3 gap; done
add FPTFN 0 4500 1e-3 fair; add FPTFN 0 4500 2e-3 fair
for s in 1 2; do for a in DN4S FDN4S FPGDNS FPTFS DN4N FPGDNN; do add $a $s 1500 2e-3 fair; done; done
printf '%s\n' "${J[@]}" > $O/logs/jobs.txt
xargs -P 4 -d '\n' -I{} sh -c '{}' < $O/logs/jobs.txt
echo QUEUE_DONE
