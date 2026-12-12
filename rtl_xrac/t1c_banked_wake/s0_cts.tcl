# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C Stage 0 CTS option sweep on the placed pre-CTS dn_cg database (s0_place.tcl).
# env: PDK ODB OUT PERIOD_NS THREADS CTS_ARGS DT_ICG(0|1) POST_CTS_REPAIR(0|1)
# MARGIN (repair_design slew/cap margin, %) GRT(0|1). Stage 0 stops at global route: no detailed route, no SPEF claim.
set pdk $env(PDK)
set out $env(OUT)
set_thread_count $env(THREADS)
read_liberty $pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
read_db $env(ODB)
source [file dirname [info script]]/constraints.sdc
source $pdk/setRC.tcl
set f [open [file dirname [info script]]/route_sky130.tcl]; set rt [read $f]; close $f
regexp -line {^set_dont_use .*$} $rt du; eval $du
proc icgs {} { return [get_cells -quiet -hierarchical -filter "ref_name =~ sky130_fd_sc_hd__dlclkp*"] }
proc elec {tag} {
    foreach k {max_slew max_capacitance max_fanout} {
        catch {puts "ELEC $tag $k violators=[sta::${k}_violation_count]"}
    }
    foreach k {-max_slew -max_capacitance -max_fanout} { report_check_types $k -violators }
    foreach k {-max_slew -max_capacitance -max_fanout} { report_check_types $k }
}
puts "ICG_PRE [llength [icgs]]"
estimate_parasitics -placement
elec PRECTS
if {$env(DT_ICG)} { foreach c [icgs] { set_dont_touch $c } }
eval clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 -buf_list {{sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8}} $env(CTS_ARGS)
puts "ICG_POST_CTS [llength [icgs]]"
set_propagated_clock [all_clocks]
repair_clock_nets
if {$env(DT_ICG)} { foreach c [icgs] { unset_dont_touch $c } }
estimate_parasitics -placement
if {$env(POST_CTS_REPAIR)} { repair_design -slew_margin $env(MARGIN) -cap_margin $env(MARGIN) }
detailed_placement -max_displacement {500 100}
estimate_parasitics -placement
puts "PRE_TIMING_REPAIR"; report_wns; report_worst_slack -min
repair_timing -setup
repair_timing -hold -hold_margin 0.05
detailed_placement -max_displacement {500 100}
check_placement -verbose
estimate_parasitics -placement
if {$env(GRT)} {
    # same global-route settings as route_sky130.tcl; final numbers then use global-routing parasitics (no DRT/SPEF here)
    set_global_routing_layer_adjustment met1-met5 0.2
    set_routing_layers -clock met3-met5
    set_routing_layers -signal met1-met5
    global_route -guide_file $out.route.guide -congestion_iterations 100 -verbose
    estimate_parasitics -global_routing
    # repair -> legalize -> re-route until no slew / cap violator is left (max 4 rounds): the legalization and the new
    # route move a few long nets back over the limit after a single repair pass
    for {set i 0} {$i < 4} {incr i} {
        repair_design -slew_margin 20 -cap_margin 20
        repair_timing -setup
        repair_timing -hold -hold_margin 0.05
        detailed_placement -max_displacement {500 100}
        check_placement -verbose
        global_route -guide_file $out.route.guide -congestion_iterations 100
        estimate_parasitics -global_routing
        set nv [expr {[sta::max_slew_violation_count] + [sta::max_capacitance_violation_count] + [sta::max_fanout_violation_count]}]
        puts "GRT_REPAIR_ROUND $i violators=$nv"
        if {$nv == 0} break
    }
}
puts "=== FINAL ==="
puts "ICG_FINAL [llength [icgs]]"
report_clock_skew
report_wns; report_tns; report_worst_slack -max; report_worst_slack -min
set ws 1e9; set wh 1e9; set gp {}
foreach c [icgs] { lappend gp [get_pins [get_full_name $c]/GATE] }
foreach p [find_timing_paths -path_delay max -to $gp -group_path_count 1] { set s [get_property $p slack]; if {$s<$ws} {set ws $s} }
foreach p [find_timing_paths -path_delay min -to $gp -group_path_count 1] { set s [get_property $p slack]; if {$s<$wh} {set wh $s} }
puts "ICG_GATING setup=$ws hold=$wh"
elec FINAL
report_cell_usage -verbose
report_design_area
write_db $out.cts.odb
puts "CTS_DONE"
