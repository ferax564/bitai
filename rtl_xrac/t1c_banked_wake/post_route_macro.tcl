# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Post-route OpenRCX extraction + reports + Verilog/DEF from $OUT.droute.odb (with optional EXTRA_LIB).
set pdk $env(PDK)
set out $env(OUT)
set P $env(PERIOD_NS)
set_thread_count $env(THREADS)
read_liberty $pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
if {[info exists env(EXTRA_LIB)]} { read_liberty $env(EXTRA_LIB) }
read_db $out.droute.odb
source [file dirname [info script]]/constraints.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
puts "=== RESUMED FROM [file tail $out].droute.odb ==="
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $pdk/rcx_patterns.rules
write_spef $out.spef
read_spef $out.spef
puts "=== POST-ROUTE (OpenRCX SPEF, propagated clock) ==="
report_wns
report_tns
report_worst_slack -max
report_worst_slack -min
report_checks -path_delay max -fields {slew cap} -digits 3
report_checks -path_delay min -digits 3
report_design_area
report_cell_usage
report_power
write_verilog -remove_cells {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1 sky130_fd_sc_hd__tapvpwrvgnd_1 sky130_fd_sc_hd__decap_4 sky130_fd_sc_hd__decap_3 sky130_fd_sc_hd__decap_6 sky130_fd_sc_hd__decap_8 sky130_fd_sc_hd__decap_12} $out.routed.v
write_def $out.routed.def
set dbu [ord::get_db_block]
puts "DIE_AREA_UM2 [expr {[[$dbu getDieArea] dx] * [[$dbu getDieArea] dy] / 1e6}]"
puts "CORE_AREA_UM2 [expr {[[$dbu getCoreArea] dx] * [[$dbu getCoreArea] dy] / 1e6}]"
puts "ROUTE_DONE"
