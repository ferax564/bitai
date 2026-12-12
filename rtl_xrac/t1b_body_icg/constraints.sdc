# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-B copy (unchanged) of dn_v2/constraints.sdc. Matched constraints for all M10b-route / T1-B tiles (period from env PERIOD_NS; 40 ns = 25 MHz primary).
set P $env(PERIOD_NS)
create_clock -name clk -period $P [get_ports clk]
set_clock_uncertainty 0.25 [get_clocks clk]
set ins [delete_from_list [all_inputs] [get_ports clk]]
set_input_delay [expr {0.2 * $P}] -clock clk $ins
set_output_delay [expr {0.2 * $P}] -clock clk [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 $ins
set_load 0.01 [all_outputs]
# GDN debug read port (dbg_row / dbg_beat): quasi-static, only read while the engine is idle (testbench readout of
# the pending registers); it shares the KU operand mux, whose functional paths remain fully timed.
set dbg [get_ports -quiet {dbg_row* dbg_beat*}]
if {[llength $dbg]} { set_false_path -from $dbg }
