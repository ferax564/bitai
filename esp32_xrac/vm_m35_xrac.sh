#!/bin/bash
# M3.5 Part 1 on the VM: build + QEMU + bit-exact check + audit for every kernel on Demo A and Demo B.
# Needs gen/ from: train_smarthome_xrac.py export gen --pack P ; export_xrac_c.py demo-a CKPT gen --pack P
cd "$(dirname "$0")"
export BENCH_DIR=${BENCH_DIR:-$HOME/BitAi/tools} TEXT8=${TEXT8:-/tmp/t8/text8} OMP_NUM_THREADS=1
PY=${PY:-$HOME/venv/bin/python}; CKPT=${CKPT:-$HOME/ckpt/XRAC_lm_s1.pt}
R=results_m35; mkdir -p $R
cp gen/*.h .
for K in ${KERNELS:-0 1 2}; do
  for D in A B; do
    T=${D}_k$K
    /usr/bin/time -f "wall %e s" ./vm_build.sh $D $K > $R/run_$T.txt 2>&1; echo "rc=$?" >> $R/run_$T.txt
    if [ $D = A ]; then $PY export_xrac_c.py check-a gen build/qemu_$T.log $CKPT > $R/check_$T.txt 2>&1
    else $PY train_smarthome_xrac.py check gen build/qemu_$T.log > $R/check_$T.txt 2>&1; cp gen/smarthome_check.json $R/smarthome_check_$T.json; fi
    echo "CHECK_RC $?" >> $R/check_$T.txt
    ./audit.sh $T > $R/audit_$T.txt 2>&1
    grep -E '^(INSTRET|STACK|STATE|MICRO)' build/qemu_$T.log > $R/qemu_${T}_summary.txt
    cp build/demo_${T}_fp.size $R/
  done
done
cp gen/smarthome_golden.json $R/ 2>/dev/null
echo ALL_DONE
