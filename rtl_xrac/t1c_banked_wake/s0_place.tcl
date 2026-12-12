# T1-C Stage 0: route_sky130.tcl truncated before CTS; saves the placed pre-CTS database for the CTS option sweep.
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
read_verilog $env(NET)
link_design $env(TOP)
source [file dirname [info script]]/constraints.sdc
source $pdk/setRC.tcl
set_dont_use [get_lib_cells {*/sky130_fd_sc_hd__probe_* */sky130_fd_sc_hd__lpflow_* */sky130_fd_sc_hd__dlygate* */sky130_fd_sc_hd__dlymetal* */sky130_fd_sc_hd__clkdlybuf* */sky130_fd_sc_hd__dly* */sky130_fd_sc_hd__a2111oi_0 */sky130_fd_sc_hd__a21boi_0 */sky130_fd_sc_hd__a21oi_0 */sky130_fd_sc_hd__o2111ai_0 */sky130_fd_sc_hd__o21ai_0 */sky130_fd_sc_hd__a311oi_0 */sky130_fd_sc_hd__o311ai_0 */sky130_fd_sc_hd__a31oi_0 */sky130_fd_sc_hd__o31ai_0 */sky130_fd_sc_hd__a221oi_0 */sky130_fd_sc_hd__o221ai_0 */sky130_fd_sc_hd__a22oi_0 */sky130_fd_sc_hd__o22ai_0 */sky130_fd_sc_hd__o211ai_0 */sky130_fd_sc_hd__a211oi_0 */sky130_fd_sc_hd__a32oi_0 */sky130_fd_sc_hd__o32ai_0 */sky130_fd_sc_hd__a2bb2oi_0 */sky130_fd_sc_hd__o2bb2ai_0 */sky130_fd_sc_hd__a41oi_0 */sky130_fd_sc_hd__o41ai_0 */sky130_fd_sc_hd__a222oi_1 */sky130_fd_sc_hd__a2111o_0 */sky130_fd_sc_hd__mux4_1}]
initialize_floorplan -utilization $env(UTIL) -aspect_ratio 1 -core_space 10 -site unithd
source $pdk/make_tracks.tcl
# PIN_MIN_DIST (um): default 4.0 for every block (M10b-route-v2; v1 used 0.5 on the tiles, which left 2/4 met3
# clk-to-IO-pin spacing DRCs on GDN-40/GDN-8 and on the first slice route)
place_pins -hor_layers met3 -ver_layers met2 -min_distance [expr {[info exists env(PIN_MIN_DIST)] ? $env(PIN_MIN_DIST) : 4.0}]
tapcell -distance 14 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1 -endcap_master sky130_fd_sc_hd__decap_4
source [file dirname [info script]]/pdn_sky130hd.tcl
pdngen
global_placement -density $env(DENS)
estimate_parasitics -placement
puts "=== PRE-REPAIR (placed) ==="
report_wns
repair_design
detailed_placement -max_displacement {500 100}
estimate_parasitics -placement
write_db $out.placed.odb
puts "PLACE_DONE"
