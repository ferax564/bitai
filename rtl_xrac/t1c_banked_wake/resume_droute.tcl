# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Resume Sky130HD detailed route from $OUT.pre_droute.odb in a fresh OpenROAD process.
set pdk $env(PDK)
set out $env(OUT)
set P $env(PERIOD_NS)
set_thread_count $env(THREADS)
read_liberty $pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
if {[info exists env(EXTRA_LIB)]} { read_liberty $env(EXTRA_LIB) }
read_db $out.pre_droute.odb
filler_placement {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1}
detailed_route -output_drc $out.drc.rpt -output_maze $out.maze.log -verbose 1
puts "=== DETAILED ROUTE DONE ==="
write_db $out.droute.odb
puts "DROUTE_DONE"
