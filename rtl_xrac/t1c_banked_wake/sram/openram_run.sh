#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

# OpenRAM run: or_run.sh <words> <analytical True|False>
cd ~/sram_work; export PDK_ROOT=$HOME/sram_work/pdk OPENRAM_HOME=$HOME/sram_work/OpenRAM/compiler OPENRAM_TECH=$HOME/sram_work/OpenRAM/technology
export PYTHONPATH=$OPENRAM_HOME PATH=$HOME/sram_work/venv/bin:$PATH OMP_NUM_THREADS=1
N=sram_1rw_32x$1_a$2
cat > cfg_$N.py <<P
word_size = 32
num_words = $1
num_rw_ports = 1
num_r_ports = 0
num_w_ports = 0
num_spare_rows = 1
num_spare_cols = 1
tech_name = "sky130"
nominal_corner_only = True
process_corners = ["TT"]
supply_voltages = [1.8]
temperatures = [25]
route_supplies = False
perimeter_pins = False
check_lvsdrc = False
uniquify = True
analytical_delay = $2
spice_name = "ngspice"
trim_netlist = True
use_pex = False
num_threads = 1
num_sim_threads = 4
use_conda = False
use_nix = False
output_name = "$N"
output_path = "$HOME/sram_work/out_$N"
openram_temp = "$HOME/sram_work/tmp_$N"
verbose_level = 1
keep_temp = True
P
date -u; time python3 $HOME/sram_work/OpenRAM/sram_compiler.py cfg_$N.py; date -u; ls -la out_$N tmp_$N
