#!/bin/bash
# M9: 4 lanes x OMP_NUM_THREADS=2. A3 (lr 3e-3 == M8A DN4) trains at once; the other lanes run their 300-step
# LR check first (A1 lane also reproduces the M8A DN4 lr 3e-3 300-step check), then train with the picked LR.
cd ~/bitai
N=${1:?steps}
O=results/m9_lm_ablation; L=$O/logs
P="$HOME/venv/bin/python tools/bench_m9_lm_ablation.py --data $HOME/m9_data --out $O"
t() { echo "$1 $(date -u +%FT%TZ)" >> $L/timeline.txt; }
t "main start N=$N"
export OMP_NUM_THREADS=2
( $P --run --arm A3_dn4_conv4_ternhead --lr 3e-3 --steps $N > $L/run_A3_dn4_conv4_ternhead.log 2>&1; t "A3 done rc=$?" ) &
( $P --sweep --arm A2_dn4_conv4_fphead --lrs 2e-3,3e-3,4e-3 > $L/sweep_A2.log 2>&1; t "A2 sweep done"
  $P --run --arm A2_dn4_conv4_fphead --lr auto --steps $N > $L/run_A2_dn4_conv4_fphead.log 2>&1; t "A2 done rc=$?" ) &
( $P --sweep --arm A4_bitnet_gdn --lrs 2e-3,3e-3,4e-3 > $L/sweep_A4.log 2>&1; t "A4 sweep done"
  $P --run --arm A4_bitnet_gdn --lr auto --steps $N > $L/run_A4_bitnet_gdn.log 2>&1; t "A4 done rc=$?" ) &
( $P --sweep --arm A1_fdn4_conv4 --lrs 3e-3,4e-3 > $L/sweep_A1.log 2>&1
  $P --sweep --arm DN4 --lrs 3e-3 > $L/sweep_DN4_repro.log 2>&1; t "A1 sweep + DN4 repro done"
  $P --run --arm A1_fdn4_conv4 --lr auto --steps $N > $L/run_A1_fdn4_conv4.log 2>&1; t "A1 done rc=$?" ) &
wait
$P --report > $L/report.txt 2>&1
t "ALL DONE"
