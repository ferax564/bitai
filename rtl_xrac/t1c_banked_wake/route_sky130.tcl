# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M10b-route matched Sky130HD physical flow (OpenROAD), identical for all three tiles:
# floorplan -> tracks -> pins -> tapcells -> PDN -> global placement -> repair_design -> detailed placement ->
# CTS (propagated clock) -> repair_timing setup+hold -> detailed placement -> global route -> detailed route
# (TritonRoute) -> OpenRCX extraction -> SPEF + post-route Verilog + DEF.  TT 1.8 V / 25 C, met1-met5.
# Tool: pinned OpenROAD from the ORFS image (or_docker.sh). env: PDK NET TOP OUT PERIOD_NS UTIL DENS THREADS [PIN_MIN_DIST]
set pdk $env(PDK)
set out $env(OUT)
set P $env(PERIOD_NS)
set_thread_count $env(THREADS)
read_lef $pdk/sky130_fd_sc_hd.tlef
read_lef $pdk/sky130_fd_sc_hd_merged.lef
read_liberty $pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
# macro blocks (dn_head32k): EXTRA_LEF / EXTRA_LIB + FP_TCL (floorplan + fixed macro placement) + PDN_TCL
if {[info exists env(EXTRA_LEF)]} { read_lef $env(EXTRA_LEF); read_liberty $env(EXTRA_LIB) }
read_verilog $env(NET)
link_design $env(TOP)
source [file dirname [info script]]/constraints.sdc
source $pdk/setRC.tcl
# T1-C: implement to 1.0 ns slew (sign-off limit stays the Liberty 1.5 ns). With the 1.5 ns target the global-route estimate was clean
# but extracted RC left 43 slew and 10 capacitance violators (up to 1.74 ns) on dn_cg.
set_max_transition 1.0 [current_design]
set_dont_use [get_lib_cells {*/sky130_fd_sc_hd__probe_* */sky130_fd_sc_hd__lpflow_* */sky130_fd_sc_hd__dlygate* */sky130_fd_sc_hd__dlymetal* */sky130_fd_sc_hd__clkdlybuf* */sky130_fd_sc_hd__dly* */sky130_fd_sc_hd__a2111oi_0 */sky130_fd_sc_hd__a21boi_0 */sky130_fd_sc_hd__a21oi_0 */sky130_fd_sc_hd__o2111ai_0 */sky130_fd_sc_hd__o21ai_0 */sky130_fd_sc_hd__a311oi_0 */sky130_fd_sc_hd__o311ai_0 */sky130_fd_sc_hd__a31oi_0 */sky130_fd_sc_hd__o31ai_0 */sky130_fd_sc_hd__a221oi_0 */sky130_fd_sc_hd__o221ai_0 */sky130_fd_sc_hd__a22oi_0 */sky130_fd_sc_hd__o22ai_0 */sky130_fd_sc_hd__o211ai_0 */sky130_fd_sc_hd__a211oi_0 */sky130_fd_sc_hd__a32oi_0 */sky130_fd_sc_hd__o32ai_0 */sky130_fd_sc_hd__a2bb2oi_0 */sky130_fd_sc_hd__o2bb2ai_0 */sky130_fd_sc_hd__a41oi_0 */sky130_fd_sc_hd__o41ai_0 */sky130_fd_sc_hd__a222oi_1 */sky130_fd_sc_hd__a2111o_0 */sky130_fd_sc_hd__mux4_1}]
if {[info exists env(FP_TCL)]} { source $env(FP_TCL) } else {
    initialize_floorplan -utilization $env(UTIL) -aspect_ratio 1 -core_space 10 -site unithd
}
source $pdk/make_tracks.tcl
# PIN_MIN_DIST (um): default 4.0 for every block (M10b-route-v2; v1 used 0.5 on the tiles, which left 2/4 met3
# clk-to-IO-pin spacing DRCs on GDN-40/GDN-8 and on the first slice route)
place_pins -hor_layers met3 -ver_layers met2 -min_distance [expr {[info exists env(PIN_MIN_DIST)] ? $env(PIN_MIN_DIST) : 4.0}]
tapcell -halo_width_x 4 -halo_width_y 4 -distance 14 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1 -endcap_master sky130_fd_sc_hd__decap_4
source [file dirname [info script]]/pdn_sky130hd.tcl
if {[info exists env(PDN_TCL)]} { source $env(PDN_TCL) }
pdngen
global_placement -density $env(DENS)
estimate_parasitics -placement
puts "=== PRE-REPAIR (placed) ==="
report_wns
repair_design
detailed_placement -max_displacement {500 100}
estimate_parasitics -placement
# T1-C: no -sink_clustering_enable. Clustering makes CTS clone every RTL ICG per sink cluster (CTS-0233: dn_cg 70 -> 10,358,
# GATE slew 31.9 ns). Stage 0 sweep: plain CTS keeps 70. Post-CTS repair is unconditional, so every arm is routed alike.
clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 -buf_list {sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8}
set_propagated_clock [all_clocks]
repair_clock_nets
estimate_parasitics -placement
repair_design -slew_margin 20 -cap_margin 40
detailed_placement -max_displacement {500 100}
estimate_parasitics -placement
repair_timing -setup
repair_timing -hold -hold_margin 0.10
detailed_placement -max_displacement {500 100}
check_placement -verbose
estimate_parasitics -placement
puts "=== POST-CTS (placement parasitics, propagated clock) ==="
report_clock_skew
report_wns
report_tns
report_worst_slack -min
# ORFS sky130hd fastroute.tcl settings
set_global_routing_layer_adjustment met1-met5 0.2
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5
global_route -guide_file $out.route.guide -congestion_iterations 100 -verbose
estimate_parasitics -global_routing
# T1-C: legalization and re-route push a few long nets back over the slew limit after one repair pass, hence the loop.
for {set i 0} {$i < 8} {incr i} {
    repair_design -slew_margin 20 -cap_margin 40
    repair_timing -setup
    repair_timing -hold -hold_margin 0.10
    detailed_placement -max_displacement {500 100}
    check_placement -verbose
    global_route -guide_file $out.route.guide -congestion_iterations 100
    estimate_parasitics -global_routing
    set nv [expr {[sta::max_slew_violation_count] + [sta::max_capacitance_violation_count] + [sta::max_fanout_violation_count]}]
    puts "GRT_REPAIR_ROUND $i violators=$nv"
    if {$nv == 0} break
}
if {$nv > 50 && ![info exists env(STOP_BEFORE_DRT)]} { error "T1-C: $nv electrical violators left before detailed route" }
write_db $out.pre_droute.odb
if {[info exists env(STOP_BEFORE_DRT)]} { report_design_area; report_wns; report_worst_slack -min; puts "PLACED_AND_GLOBAL_ROUTED"; exit }
filler_placement {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1}
detailed_route -output_drc $out.drc.rpt -output_maze $out.maze.log -verbose 1
puts "=== DETAILED ROUTE DONE ==="
write_db $out.droute.odb
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $pdk/rcx_patterns.rules
write_spef $out.spef
read_spef $out.spef
puts "=== POST-ROUTE (OpenRCX SPEF, propagated clock) ==="
# v2: no report_clock_skew here - it segfaults (Signal 11) after read_spef in the pinned image; post_route.tcl resumes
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
