#!/bin/bash
# M10b-pre evaluation chain (boat VM only). Propagates worker failures; runs --self-test before --report,
# and generates + verifies manifest.json AFTER all log writers have exited.
set -uo pipefail
cd "$(dirname "$0")/../.."
O=results/m10b_preroute; L=$O/logs
export OMP_NUM_THREADS=2
PY="$HOME/venv/bin/python tools/bench_m10b_preroute_qual.py"
t() { echo "$1 $(date -u +%FT%TZ)" >> $L/timeline.txt; }
w() { until [ -f "$1" ]; do sleep 30; done; }
t "eval chain start"
OMP_NUM_THREADS=1 $PY --self-test > $L/selftest.log 2>&1; rc_st=$?; t "selftest rc=$rc_st"; [ $rc_st -eq 0 ] || exit $rc_st
( set -e; for j in "C128 0" "H128 1" "C128 2"; do set -- $j; w $O/mq/train_$1_s$2.json; $PY --mq-eval --arm $1 --seed $2 > $L/eval_$1_s$2.log 2>&1; t "eval $1 s$2 rc=0"; done ) & p1=$!
( set -e; for j in "H128 0" "C128 1" "H128 2"; do set -- $j; w $O/mq/train_$1_s$2.json; $PY --mq-eval --arm $1 --seed $2 > $L/eval_$1_s$2.log 2>&1; t "eval $1 s$2 rc=0"; done ) & p2=$!
( set -e; w $O/lm/train_DN4.json; $PY --lm-eval --arm DN4 > $L/eval_lm_DN4.log 2>&1; t "eval lm DN4 rc=0" ) & p3=$!
( set -e; w $O/lm/train_A4_bitnet_gdn.json; $PY --lm-eval --arm A4_bitnet_gdn > $L/eval_lm_A4.log 2>&1; t "eval lm A4 rc=0" ) & p4=$!
fail=0
for p in $p1 $p2 $p3 $p4; do wait $p || fail=1; done
[ $fail -eq 0 ] || { t "eval worker failed"; exit 1; }
OMP_NUM_THREADS=1 $PY --augment-rtl > $L/augment_rtl.log 2>&1; rc_aug=$?; t "augment-rtl rc=$rc_aug"; [ $rc_aug -eq 0 ] || exit $rc_aug
OMP_NUM_THREADS=1 $PY --report > $L/report.log 2>&1; rc_rep=$?; t "report rc=$rc_rep"; [ $rc_rep -eq 0 ] || exit $rc_rep
t "eval chain done"
# Finalize and verify manifest AFTER every log writer (including timeline.txt) has exited:
$PY --manifest && $PY --verify-manifest
