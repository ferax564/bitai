#!/bin/bash
# M10b-pre training chain (boat VM only). 4 lanes x OMP_NUM_THREADS=2.
#   lanes 1-2: C128 / H128 seeds 0,1,2 (M10a protocol), interleaved so each lane mixes both families
#   lanes 3-4: FineWeb-Edu DN4 and A4 (8 contended pilot steps first; 8000 steps if max s/step <= 1.05 else 4000)
cd "$(dirname "$0")/../.."
O=results/m10b_preroute; L=$O/logs; mkdir -p $L
export OMP_NUM_THREADS=2
PY="$HOME/venv/bin/python tools/bench_m10b_preroute_qual.py"
t() { echo "$1 $(date -u +%FT%TZ)" >> $L/timeline.txt; }
t "train chain start"
$HOME/venv/bin/python tools/bench_m8a_token_survival.py --prep --data $HOME/m10b_data > $L/prep.log 2>&1; t "prep rc=$?"
( for j in "C128 0" "H128 1" "C128 2"; do set -- $j; $PY --mq-train --arm $1 --seed $2 > $L/train_$1_s$2.log 2>&1; t "train $1 s$2 rc=$?"; done ) &
( for j in "H128 0" "C128 1" "H128 2"; do set -- $j; $PY --mq-train --arm $1 --seed $2 > $L/train_$1_s$2.log 2>&1; t "train $1 s$2 rc=$?"; done ) &
$PY --lm-pilot --arm DN4 > $L/pilot_DN4.log 2>&1 & P1=$!
$PY --lm-pilot --arm A4_bitnet_gdn > $L/pilot_A4.log 2>&1 & P2=$!
wait $P1 $P2
N=$($HOME/venv/bin/python -c "
import json; s=max(json.load(open('$O/lm/pilot_'+a+'.json'))['s_per_step'] for a in ('DN4','A4_bitnet_gdn'))
print(8000 if s <= 1.05 else 4000)")
t "pilot done -> LM steps N=$N"
( $PY --lm-train --arm DN4 --steps $N > $L/train_lm_DN4.log 2>&1; t "train lm DN4 rc=$?" ) &
( $PY --lm-train --arm A4_bitnet_gdn --steps $N > $L/train_lm_A4.log 2>&1; t "train lm A4 rc=$?" ) &
wait
t "train chain done"
