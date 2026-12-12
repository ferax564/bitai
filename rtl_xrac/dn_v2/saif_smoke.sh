#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Step-0 smoke test: ~10-gate Sky130HD toy netlist -> Verilator gate-level sim with Liberty-derived cell models ->
# native SAIF and VCD -> OpenSTA read_saif / read_vcd + report_power (exact SAIF scope / instance syntax), plus
# OpenROAD's embedded STA command availability (read_spef, read_saif, report_power).
set -euo pipefail
export PATH=$HOME/oss-cad-suite/bin:$PATH
LIB=$HOME/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
STA=$HOME/OpenSTA/build/sta
OR=$HOME/or/bin/openroad
D=${1:-$HOME/m10b/smoke}
mkdir -p $D && cd $D
yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr cells.v"
cat > toy.v <<'V'
module toy(input clk, input rst_n, input en, output [3:0] q);
  reg [3:0] c;
  always @(posedge clk or negedge rst_n) if (!rst_n) c <= 0; else if (en) c <= c + 1;
  assign q = c ^ {c[2:0], en};
endmodule
V
yosys -q -p "read_verilog toy.v; synth -top toy; dfflibmap -liberty $LIB; abc -liberty $LIB; opt_clean; stat; write_verilog -noattr -noexpr toy_net.v" | tail -3
cat > tb.cpp <<'C'
#include "Vtoy.h"
#include <verilated.h>
#if defined(TRACE_SAIF)
#include <verilated_saif_c.h>
typedef VerilatedSaifC TT;
#else
#include <verilated_vcd_c.h>
typedef VerilatedVcdC TT;
#endif
int main(int c, char** v) {
  Verilated::commandArgs(c, v); Verilated::traceEverOn(true);
  Vtoy* t = new Vtoy; TT* f = new TT; t->trace(f, 99); f->open(v[1]);
  uint64_t ts = 0; t->rst_n = 0; t->en = 0;
  for (int i = 0; i < 1000; i++) {
    t->clk = 0; t->en = (i % 3) != 0; if (i == 2) t->rst_n = 1; t->eval(); f->dump(ts); ts += 20000;
    t->clk = 1; t->eval(); f->dump(ts); ts += 20000;
  }
  f->close(); delete t; return 0;
}
C
for M in SAIF VCD; do
  verilator --cc --exe --build -O2 -Wno-fatal -Wno-lint -Wno-style --trace-$(echo $M | tr A-Z a-z) --trace-underscore -DTRACE_$M -CFLAGS -DTRACE_$M \
    --top-module toy toy_net.v cells.v tb.cpp -Mdir obj_$M -o Vtb > build_$M.log 2>&1
done
./obj_SAIF/Vtb toy.saif; ./obj_VCD/Vtb toy.vcd
head -30 toy.saif
for SRC in saif vcd; do
cat > p_$SRC.tcl <<T
read_liberty $LIB
read_verilog toy_net.v
link_design toy
create_clock -name clk -period 40 [get_ports clk]
set_input_delay 0 -clock clk [delete_from_list [all_inputs] [get_ports clk]]
read_$SRC -scope TOP/toy toy.$SRC
report_activity_annotation
report_power -digits 6
T
$STA -no_init -exit p_$SRC.tcl > sta_$SRC.log 2>&1 || true
echo "== OpenSTA read_$SRC"; grep -E "^Total|annotated|unannotated|Error|Warning" sta_$SRC.log | head -8
done
echo "== OpenROAD embedded STA commands"
$OR -no_init -exit <<'T' 2>&1 | grep -E "^(read_spef|read_saif|read_vcd|report_power)" || true
foreach c {read_spef read_saif read_vcd report_power} { puts "$c [expr {[llength [info commands $c]] ? "available" : "MISSING"}]" }
T
