# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# OpenSTA: post-synthesis timing + VCD-annotated power (env: LIB NET TOP PERIOD_NS VCD SCOPE).
read_liberty $env(LIB)
read_verilog $env(NET)
link_design $env(TOP)
create_clock -name clk -period $env(PERIOD_NS) [get_ports clk]
set ins [delete_from_list [all_inputs] [get_ports clk]]
set_input_delay 0 -clock clk $ins
set_output_delay 0 -clock clk [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 $ins
set_load 0.01 [all_outputs]
puts "=== TIMING (post-synthesis, no wires/parasitics, tt corner) ==="
report_checks -path_delay max -fields {slew cap} -digits 3
report_wns
report_tns
if {[info exists env(VCD)] && $env(VCD) ne ""} {
  read_vcd -scope $env(SCOPE) $env(VCD)
  puts "=== POWER (VCD-annotated real-text8 activity) ==="
  report_power -digits 6
} else {
  set_power_activity -input -activity 0.1
  puts "=== POWER (default 10% input activity, vectorless) ==="
  report_power -digits 6
}
