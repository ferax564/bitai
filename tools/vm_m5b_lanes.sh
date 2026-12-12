#!/bin/bash
# M5B on the boat VM: 4 lanes x OMP_NUM_THREADS=2 (8 vCPU), each lane sequential; master waits on lane PIDs.
# usage (from ~/BitAi): nohup tools/vm_m5b_lanes.sh STEPS > results/m5b_scale/logs/master.txt 2>&1 &
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
PY=${PY:-$HOME/venv/bin/python}; S=${1:-1500}
O=results/m5b_scale; LG=$O/logs; mkdir -p $LG $O/bpe $O/hygiene $O/gru
M5="$PY tools/bench_m5b_converged_scale.py --out $O/bpe --B 16"
HY() { $PY tools/bench_m4_int8_shift_deltanet.py --run --arm $1 --task lm --seed $2 --steps 1200 --outdir $O/hygiene > $LG/hyg_$1_s$2.txt 2>&1; }
GRU() { $PY esp32_xrac/baseline_int8_gru.py train $O/gru/d$1 --d $1 --steps 12000 --lr 3e-3 > $LG/gru_d$1.txt 2>&1; }
T() { echo "$(date -u +%H:%M:%S) $*" >> $LG/timeline.txt; }

( T L1 start; $M5 --run --arm XRAC --lr 2e-3 --steps $S > $LG/bpe_XRAC.txt 2>&1; T L1 xrac_done; GRU 128; T L1 gru128_done ) & p1=$!
( T L2 start; $M5 --run --arm DN4 --lr 2e-3 --steps $S > $LG/bpe_DN4.txt 2>&1; T L2 dn4_done; GRU 76; T L2 gru76_done ) & p2=$!
( T L3 start; $M5 --sweep --arm FP --steps 300 --lrs 1e-3,2e-3,3e-3 > $LG/sweep_FP.txt 2>&1; T L3 sweep_done
  $M5 --run --arm FP --lr auto --steps $S > $LG/bpe_FP.txt 2>&1; T L3 fp_done
  HY Q16 2; T L3 q16s2_done; HY I8R2 2; T L3 i8r2s2_done ) & p3=$!
( T L4 start; $M5 --sweep --arm BITNET --steps 300 --lrs 2e-3,3e-3,5e-3 > $LG/sweep_BITNET.txt 2>&1; T L4 sweep_done
  $M5 --run --arm BITNET --lr auto --steps $S > $LG/bpe_BITNET.txt 2>&1; T L4 bitnet_done
  HY I8 2; T L4 i8s2_done; HY I8R2 1; T L4 i8r2s1_done ) & p4=$!
echo "lanes $p1 $p2 $p3 $p4"
for p in $p1 $p2 $p3 $p4; do wait $p; echo "lane pid $p rc=$?"; done
T ALL_DONE
echo ALL_DONE
