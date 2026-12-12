// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Gate-level simulation models for the sky130_fd_sc_hd integrated clock-gating cells, which Yosys' read_liberty
// skips (statetable-defined): enable latch transparent while CLK is low, GCLK = CLK & latched GATE (Liberty function).
`define M10B_ICG(N) \
module N (input CLK, input GATE, output GCLK); \
    reg en; \
    always @(CLK or GATE) if (!CLK) en = GATE; \
    assign GCLK = CLK & en; \
endmodule
`M10B_ICG(sky130_fd_sc_hd__dlclkp_1)
`M10B_ICG(sky130_fd_sc_hd__dlclkp_2)
`M10B_ICG(sky130_fd_sc_hd__dlclkp_4)
