# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# ASAP7 copy of sta_power.tcl (T1-C): RVT TT 0.70 V 25 C, units ps / fF, 250 MHz primary; GCLK gating pins are ICGx*/ENA.
# Standalone OpenSTA (3.2.0) on the routed netlists with OpenRCX SPEF and propagated clocks.
# MODE=timing : setup/hold at 10/20/25 MHz + binary-searched post-route f_max (I/O delays track 0.2 x period)
# MODE=power  : report_power at PERIOD_NS with SAIF (or VCD) activity; annotation coverage report
# env: LIB NET TOP SPEF MODE [PERIOD_NS ACT ACTKIND SCOPE]
foreach l $env(LIB) { read_liberty $l }
read_verilog $env(NET)
link_design $env(TOP)
read_spef $env(SPEF)
# M10b-route-v2: SPEF load evidence (annotated vs unannotated parasitic nets)
report_parasitic_annotation
proc constrain {P} {
    foreach c [all_clocks] { delete_clock $c }
    create_clock -name clk -period $P [get_ports clk]
    set_clock_uncertainty 25 [get_clocks clk]
    set ins [delete_from_list [all_inputs] [get_ports clk]]
    set_input_delay [expr {0.2 * $P}] -clock clk $ins
    set_output_delay [expr {0.2 * $P}] -clock clk [all_outputs]
    set dbg [get_ports -quiet {dbg_row* dbg_beat*}]
    if {[llength $dbg]} { set_false_path -from $dbg }
    set_propagated_clock [get_clocks clk]
}
proc wslack {kind} {
    # worst slack over ALL path groups (clk, asynchronous recovery/removal, I/O)
    set w 1e9
    foreach p [find_timing_paths -path_delay $kind -group_path_count 1 -sort_by_slack] {
        set s [get_property $p slack]
        if {$s < $w} { set w $s }
    }
    return $w
}
if {$env(MODE) == "timing"} {
    foreach mhz {100 200 250} {
        set P [expr {1000000.0 / $mhz}]
        constrain $P
        puts [format "TIMING f=%d MHz period=%.3f ps setup_wns=%.4f hold_wns=%.4f" $mhz $P [wslack max] [wslack min]]
    }
    constrain 4000.0
    report_checks -path_delay max -fields {slew cap fanout} -digits 3 -sort_by_slack
    report_checks -path_delay min -digits 3 -sort_by_slack
    # M10b-route-v2: top-5 distinct setup / hold endpoints at 25 MHz (launch -> capture flop; Q-net RTL names are
    # resolved by v2_analysis.py from the routed netlist)
    puts "=== TOP5_SETUP_ENDPOINTS ==="
    report_checks -path_delay max -group_path_count 5 -endpoint_path_count 1 -format end
    report_checks -path_delay max -group_path_count 5 -endpoint_path_count 1 -format summary
    puts "=== TOP5_HOLD_ENDPOINTS ==="
    report_checks -path_delay min -group_path_count 5 -endpoint_path_count 1 -format summary
    report_clock_skew
    # T1-C: electrical gate. "VIOLATED" must not appear between the two markers (T1-B hid a 31.3 ns slew by skipping this).
    puts "=== ELECTRICAL_VIOLATORS ==="
    report_check_types -max_slew -max_capacitance -max_fanout -violators
    puts "=== ELECTRICAL_VIOLATORS_END ==="
    report_check_types -max_slew -max_capacitance -max_fanout
    # T1-B: integrated clock-gating checks. The sky130 dlclkp GATE pin carries the Liberty setup/hold arcs (clock
    # gating integrated cell), so these endpoints are already inside wslack; report them separately at 25 MHz.
    set icg [get_cells -quiet -hierarchical -filter "ref_name =~ ICGx*"]
    puts [format "ICG_COUNT %d" [llength $icg]]
    if {[llength $icg]} {
        set gp {}
        foreach c $icg { lappend gp [get_pins [get_full_name $c]/ENA] }
        set ws 1e9; set wh 1e9
        foreach p [find_timing_paths -path_delay max -to $gp -group_path_count 1 -sort_by_slack] { set s [get_property $p slack]; if {$s < $ws} { set ws $s } }
        foreach p [find_timing_paths -path_delay min -to $gp -group_path_count 1 -sort_by_slack] { set s [get_property $p slack]; if {$s < $wh} { set wh $s } }
        puts [format "ICG_GATING_CHECK f=250 MHz setup_wns=%.4f hold_wns=%.4f (ENA pins of %d ICGs)" $ws $wh [llength $icg]]
        report_checks -path_delay max -to $gp -digits 3
        report_checks -path_delay min -to $gp -digits 3
    }
    # binary search for the smallest period with setup slack >= 0 (and report hold there)
    set lo 500.0; set hi 20000.0
    for {set i 0} {$i < 16} {incr i} {
        set mid [expr {($lo + $hi) / 2.0}]
        constrain $mid
        if {[wslack max] >= 0} { set hi $mid } else { set lo $mid }
    }
    constrain $hi
    puts [format "FMAX period=%.4f ps f_max=%.3f MHz setup_wns=%.4f hold_wns=%.4f" $hi [expr {1000000.0 / $hi}] [wslack max] [wslack min]]
} else {
    constrain $env(PERIOD_NS)
    if {$env(ACTKIND) == "saif"} { read_saif -scope $env(SCOPE) $env(ACT) } else { read_vcd -scope $env(SCOPE) $env(ACT) }
    report_activity_annotation
    report_activity_annotation -report_unannotated
    report_power -digits 9
    if {[info exists env(INST_RPT)] && $env(INST_RPT) != ""} {
        report_power -digits 9 -instances [get_cells -hierarchical *] > $env(INST_RPT)
    }
}
