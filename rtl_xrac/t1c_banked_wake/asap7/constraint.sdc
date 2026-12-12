# ASAP7 (ps). 4000 ps (250 MHz), both heads; I/O delays 0.2 T as in the sky130 flow.
set P 4000
create_clock -name clk -period $P [get_ports clk]
set_clock_uncertainty 25 [get_clocks clk]
set ins [all_inputs -no_clocks]
set_input_delay [expr {0.2 * $P}] -clock clk $ins
set_output_delay [expr {0.2 * $P}] -clock clk [all_outputs]
# GDN debug read port: quasi-static (same false path as sky130 constraints.sdc)
set dbg [get_ports -quiet {dbg_row* dbg_beat*}]
if {[llength $dbg]} { set_false_path -from $dbg }
