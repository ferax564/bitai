#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Verilator RTL builds of the three tiles (boat VM only). Output: obj_rtl_{dn,gdn40,gdn8}/Vtb
set -e
cd "$(dirname "$0")"
export PATH=$HOME/oss-cad-suite/bin:$PATH
VF="--cc --exe --build -O3 -j 8 -Wno-fatal -Wno-WIDTH -Wno-UNUSEDSIGNAL -Wno-DECLFILENAME --x-assign unique --x-initial unique"
CF="-CFLAGS -O2 -CFLAGS -I$PWD -LDFLAGS -lcrypto"
verilator $VF $CF --top-module dn_head_tile_v2 dn_head_tile_v2.sv tb_dn_v2.cpp -Mdir obj_rtl_dn -o Vtb > obj_rtl_dn.log 2>&1 &
verilator $VF $CF --top-module gdn_head_tile_v2 -GNMUL_PER_LANE=5 gdn_head_tile_v2.sv tb_gdn_v2.cpp -Mdir obj_rtl_gdn40 -o Vtb > obj_rtl_gdn40.log 2>&1 &
verilator $VF $CF --top-module gdn_head_tile_v2 -GNMUL_PER_LANE=1 gdn_head_tile_v2.sv tb_gdn_v2.cpp -Mdir obj_rtl_gdn8 -o Vtb > obj_rtl_gdn8.log 2>&1 &
wait
ls -la obj_rtl_*/Vtb
