# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Splits the VCD-annotated power of a tile into: always-active flops (MAC accumulators, op/valid
# pipeline) vs rarely-loaded flops (lane pipeline / norm / rsqrt registers, loaded on <1% of cycles),
# so run_all/system_model can project an IDEAL clock-gating variant from MEASURED per-instance power.
# env: LIB NET TOP PERIOD_NS VCD SCOPE OUT
read_liberty $env(LIB)
read_verilog $env(NET)
link_design $env(TOP)
create_clock -name clk -period $env(PERIOD_NS) [get_ports clk]
read_vcd -scope $env(SCOPE) $env(VCD)
set act {}
set gat {}
foreach c [get_cells -filter "ref_name =~ *__*df*" *] {
  set n ""
  foreach p [get_pins -of_objects $c -filter "direction == output"] {
    set nn [get_nets -quiet -of_objects $p]
    if {$nn ne ""} { set n [get_full_name $nn]; break }
  }
  if {[string match "*acc*" $n] || [string match "*s?_op*" $n] || [string match "*y_valid*" $n]} {
    lappend act $c
  } else {
    lappend gat $c
  }
}
set f [open $env(OUT) w]
puts $f "always_active_flops [llength $act]"
puts $f "gateable_flops [llength $gat]"
close $f
puts "=== ALWAYS-ACTIVE FLOPS ([llength $act]) ==="
report_power -instances $act -digits 9
puts "=== GATEABLE FLOPS ([llength $gat]) ==="
report_power -instances $gat -digits 9
