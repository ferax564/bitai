#!/bin/bash
# M7 Part 2: 5 arms in parallel on 8 vCPU (thread split 2/2/1/1/2)
cd ~/BitAi/fpga_kws
O=~/BitAi/results/m7_ice40_kws
PY=~/venv/bin/python
OMP_NUM_THREADS=2 $PY train_kws.py --arm xrac_fft > $O/log_xrac_fft.txt 2>&1 &
KWS_MODE=fwht KWS_NB=32 OMP_NUM_THREADS=2 $PY train_kws.py --arm xrac_fwht > $O/log_xrac_fwht.txt 2>&1 &
OMP_NUM_THREADS=1 $PY train_kws.py --arm xrac_mel > $O/log_xrac_mel.txt 2>&1 &
OMP_NUM_THREADS=1 $PY train_kws.py --arm dscnn64 --epochs 30 > $O/log_dscnn64.txt 2>&1 &
OMP_NUM_THREADS=2 $PY train_kws.py --arm dscnn144 --epochs 30 > $O/log_dscnn144.txt 2>&1 &
wait
echo ALL_DONE > $O/train_all.done
