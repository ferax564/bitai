#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C Stage 0: 4-state X-prop smoke on the PRE-CTS synthesized dn_cg netlist (70 ICGs), true transparent-low ICG latch.
# Hierarchical: the netlist keeps its cell instances and each sky130 cell is its Liberty-function Verilog module. (The
# T1-B recipe flattened everything into one module; that iverilog elaboration is what does not finish.)
# usage: s0_xprop.sh <archive.npz> <nstep>      (boat VM only)
set -euo pipefail
cd "$(dirname "$0")"
W=$HOME/t1c/w; LIB=$HOME/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib; PY=$HOME/venv/bin/python
export PATH=$HOME/oss-cad-suite/bin:$PATH
yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr $W/cells.v"
$PY xprop_vectors.py gen $1 dn $2 $W/xv
time iverilog -g2012 -DXP_DN -DXP_TOP=dn_head_tile_cg -o $W/dn_cg.vvp -s tb_xprop_4state tb_xprop_4state.sv sky130_icg_latch_models.v $W/cells.v $W/dn_cg_netlist.v > $W/iverilog.log 2>&1
time timeout ${XT:-5400} vvp -n $W/dn_cg.vvp +ctrl=$W/xv_ctrl.hex +data=$W/xv_data.hex +nstep=$2 > $W/vvp.log 2>&1 || true
$PY xprop_vectors.py check $1 dn $2 $W/vvp.log $W/dn_cg_xprop.json
