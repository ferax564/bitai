#!/bin/bash
# M3.5 Part 2 on the VM: INT8 GRU rv32imc build + QEMU + bit-exact check + audit. usage: vm_m35_gru.sh GENDIR D [D...]
cd "$(dirname "$0")"
PY=${PY:-$HOME/venv/bin/python}; G=$1; shift
R=results_m35; mkdir -p $R
cp $G/int8_gru_tables.h .
for D in "$@"; do
  T=G_d$D
  cp $G/gru_d${D}_weights.h .
  /usr/bin/time -f "wall %e s" ./vm_build.sh G $D > $R/run_$T.txt 2>&1; echo "rc=$?" >> $R/run_$T.txt
  $PY baseline_int8_gru.py check $G build/qemu_$T.log --d $D > $R/check_$T.txt 2>&1; echo "CHECK_RC $?" >> $R/check_$T.txt
  ./audit.sh $T > $R/audit_$T.txt 2>&1
  grep -E '^(INSTRET|STACK|STATE)' build/qemu_$T.log > $R/qemu_${T}_summary.txt
  cp build/demo_${T}_fp.size $G/gru_d${D}_train.json $R/
done
echo GRU_DONE
