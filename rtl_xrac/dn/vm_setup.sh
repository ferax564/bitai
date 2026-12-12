#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M6 one-shot toolchain setup for the boat.dev VM (Ubuntu 24.04 x86_64). Never run on the laptop.
# torch CPU + numpy (Part 1/2 Python), riscv gcc + qemu (Part 2), verilator/yosys/iverilog + OpenROAD
# (litex-hub conda build, embeds OpenSTA) + ORFS sky130hd lib/LEF/setRC (Part 3).
set -ex
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q gcc g++ make gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf \
  qemu-system-misc python3-venv python3-pip verilator yosys iverilog curl bzip2
python3 -m venv ~/venv
~/venv/bin/pip install -q --no-cache-dir numpy
~/venv/bin/pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
cd ~ && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
~/bin/micromamba create -y -q -p ~/or -c litex-hub -c conda-forge openroad
O=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd
mkdir -p ~/pdk/lef
curl -fsSL -o ~/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib $O/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
curl -fsSL -o ~/pdk/lef/sky130_fd_sc_hd.tlef $O/lef/sky130_fd_sc_hd.tlef
curl -fsSL -o ~/pdk/lef/sky130_fd_sc_hd_merged.lef $O/lef/sky130_fd_sc_hd_merged.lef
curl -fsSL -o ~/pdk/lef/setRC.tcl $O/setRC.tcl
ls -la ~/pdk ~/pdk/lef ~/or/bin/openroad
verilator --version; yosys -V; riscv64-unknown-elf-gcc --version | head -1; qemu-system-riscv32 --version | head -1
echo SETUP_DONE
