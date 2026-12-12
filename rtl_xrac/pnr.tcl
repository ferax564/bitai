# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# OpenROAD: floorplan + global/detailed placement + repair_design (fanout/slew/cap buffering) +
# repair_timing on the Yosys sky130hd netlist. Timing is POST-PLACEMENT with estimated wire RC
# (ORFS sky130hd setRC.tcl), ideal clock (no CTS), no routing.
# env: TLEF LEF LIB NET TOP PERIOD_NS SETRC OUTNET UTIL
read_lef $env(TLEF)
read_lef $env(LEF)
read_liberty $env(LIB)
read_verilog $env(NET)
link_design $env(TOP)
create_clock -name clk -period $env(PERIOD_NS) [get_ports clk]
set ins [delete_from_list [all_inputs] [get_ports clk]]
set_input_delay 0 -clock clk $ins
set_output_delay 0 -clock clk [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 $ins
set_load 0.01 [all_outputs]
source $env(SETRC)
# ORFS sky130hd dont-use list (+ delay gates, which repair_timing would otherwise chain as buffers)
set_dont_use [get_lib_cells {*/sky130_fd_sc_hd__probe_* */sky130_fd_sc_hd__lpflow_* */sky130_fd_sc_hd__dlygate* */sky130_fd_sc_hd__dlymetal* */sky130_fd_sc_hd__clkdlybuf* */sky130_fd_sc_hd__dly*}]
initialize_floorplan -utilization $env(UTIL) -aspect_ratio 1 -core_space 10 -site unithd
make_tracks
place_pins -hor_layers met3 -ver_layers met2 -random
global_placement -density $env(DENS)
estimate_parasitics -placement
puts "=== PRE-REPAIR (placed, unbuffered) ==="
report_wns
buffer_ports -inputs -outputs
repair_design
detailed_placement -max_displacement {500 100}
estimate_parasitics -placement
repair_timing -setup
detailed_placement -max_displacement {500 100}
check_placement
estimate_parasitics -placement
puts "=== POST-PLACEMENT TIMING (estimated parasitics, ideal clock, tt 25C 1.8V) ==="
report_checks -path_delay max -fields {slew cap} -digits 3
report_wns
report_tns
report_design_area
write_verilog $env(OUTNET)
