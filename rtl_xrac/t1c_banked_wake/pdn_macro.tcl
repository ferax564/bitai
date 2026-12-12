# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# SRAM22 macro power: the core met4/met5 straps run over the macros (the LEF blocks met1/met2 only) and drop onto the met2 rails.
add_global_connection -net {VDD} -inst_pattern {.*u_sram.*} -pin_pattern {^vdd$} -power
add_global_connection -net {VSS} -inst_pattern {.*u_sram.*} -pin_pattern {^vss$} -ground
global_connect
define_pdn_grid -name {sram} -voltage_domains {CORE} -macro -default -grid_over_boundary -halo {2 2 2 2}
add_pdn_connect -grid {sram} -layers {met2 met4}
add_pdn_connect -grid {sram} -layers {met4 met5}
