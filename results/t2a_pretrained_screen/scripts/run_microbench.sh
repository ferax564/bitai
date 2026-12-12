#!/bin/bash
# T2-A FMA-on/off x 3 working-set sizes x 2 real shapes; 12 paired rounds, 1T & 4T (inside each binary run).
cd ~/t2a; mkdir -p mb; SRC=~/t2a/bench_m12_cpu_microbench.c
for shape in "qwen:16:128:4 30 128 18" "gdn:8:256:2 24 64 24"; do
  IFS=: read name nh d sizes <<< "$shape"
  for fc in fast off; do
    gcc -O3 -march=native -fopenmp -ffp-contract=$fc -DNH=$nh -DDK=$d -DDV=$d $SRC -o mb/mb_${name}_$fc -lm || exit 1
  done
  for nl in $sizes; do for fc in fast off; do
    OMP_PROC_BIND=close OMP_PLACES=cores ./mb/mb_${name}_$fc $nl 60 12 4 > mb/${name}_NL${nl}_${fc}.json; echo "$name NL=$nl $fc exit=$?"
  done; done
done
echo MB_DONE
