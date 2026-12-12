# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Quick pre-placement STA (no wires) on a synthesized netlist: lists the worst distinct endpoints.
read_liberty $env(LIB)
read_verilog $env(NET)
link_design $env(TOP)
source [file dirname [info script]]/constraints.sdc
report_checks -path_delay max -group_path_count 12 -endpoint_path_count 1 -format end
report_checks -path_delay max -fields {fanout} -digits 2
