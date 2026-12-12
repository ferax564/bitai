#!/bin/bash
# M7: restart of the two XRAC ablation arms with a 12-epoch budget (hero keeps 30; val-at-epoch logged for parity)
cd ~/BitAi/fpga_kws; O=~/BitAi/results/m7_ice40_kws
KWS_MODE=fwht KWS_NB=32 OMP_NUM_THREADS=2 ~/venv/bin/python train_kws.py --arm xrac_fwht --epochs 12 > $O/log_xrac_fwht.txt 2>&1 &
OMP_NUM_THREADS=1 ~/venv/bin/python train_kws.py --arm xrac_mel --epochs 12 > $O/log_xrac_mel.txt 2>&1 &
wait
