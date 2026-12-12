# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Diagnostic only: floorplan + global placement + repair_design + placement-parasitics STA, worst endpoints/paths.
set pdk $env(PDK)
set_thread_count $env(THREADS)
read_lef $pdk/sky130_fd_sc_hd.tlef
read_lef $pdk/sky130_fd_sc_hd_merged.lef
read_liberty $pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog $env(NET)
link_design $env(TOP)
source [file dirname [info script]]/constraints.sdc
source $pdk/setRC.tcl
initialize_floorplan -utilization $env(UTIL) -aspect_ratio 1 -core_space 10 -site unithd
source $pdk/make_tracks.tcl
place_pins -hor_layers met3 -ver_layers met2 -min_distance [expr {[info exists env(PIN_MIN_DIST)] ? $env(PIN_MIN_DIST) : 4.0}]
global_placement -density $env(DENS)
estimate_parasitics -placement
repair_design
estimate_parasitics -placement
report_checks -path_delay max -group_path_count 25 -endpoint_path_count 1 -format end
report_checks -path_delay max -group_path_count 3 -fields {fanout} -digits 2 -format full_clock_expanded
