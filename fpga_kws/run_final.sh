#!/bin/bash
# M7 final pipeline on the trained hero checkpoint (boat VM only):
#   export + 4-target hash (+ Verilator RTL) -> iCE40 flow -> INT8 control -> exact-int eval / FAR / PDM e2e -> power
set -euo pipefail
cd "$(dirname "$0")"
O=../results/m7_ice40_kws
./run_hw.sh verify
./run_hw.sh fpga
./run_hw.sh int8
cp build/kws_top_up5k.bin build/kws_flash.bin $O/hw/ 2>/dev/null || true
OMP_NUM_THREADS=8 ~/venv/bin/python xrac_kws_int.py --eval 2>&1 | grep -v Warn | tail -8
~/venv/bin/python power_m7.py $O/hw/verilator.log $O/power_estimate.json
echo FINAL_DONE
