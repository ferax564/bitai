#!/bin/bash
# M8A main run: 4 lanes x OMP_NUM_THREADS=2, same seed 0 / same window stream, N steps each; then report.
cd ~/bitai
N=${1:?steps}
O=results/m8a_token_survival; L=$O/logs
P="$HOME/venv/bin/python tools/bench_m8a_token_survival.py --data $HOME/m8a_data --out $O"
echo "main start $(date -u +%FT%TZ) N=$N" >> $L/timeline.txt
for a in FPTF BITNET FPGDN DN4; do
  ( OMP_NUM_THREADS=2 $P --run --arm $a --lr auto --steps $N --seed 0 > $L/run_$a.log 2>&1; echo "$a done $(date -u +%FT%TZ) rc=$?" >> $L/timeline.txt ) &
done
wait
$P --report > $L/report.txt 2>&1
echo "ALL DONE $(date -u +%FT%TZ)" >> $L/timeline.txt
