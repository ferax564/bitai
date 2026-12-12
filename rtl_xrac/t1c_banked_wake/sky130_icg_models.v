// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Gate-level simulation models for the sky130_fd_sc_hd integrated clock-gating cells, which Yosys' read_liberty
// skips (statetable-defined). Liberty function: enable latch transparent while CLK is low, GCLK = CLK & latched GATE.
// T1-B: the enable is captured at the falling CLK edge instead of by a level-sensitive latch. In these zero-delay
// cycle simulations GATE only changes after a rising edge (it is launched by posedge flops / testbench inputs applied
// before the falling-edge evaluation) and is settled for the whole low phase, so the value the transparent-low latch
// holds at the rising edge is exactly GATE at the falling edge: bit-identical GCLK and identical net activity.
// Why: OpenROAD CTS splits the RTL ICGs into ~10k copies (CTS-0233); 10k level-sensitive latches in Verilator's
// combinational settle loop made the gate-level replay ~20x slower (UNOPTFLAT), which the 36 h budget cannot absorb.
// The bit-exact gate-level replays (0 mismatches vs the golden model) are the check that the model is faithful.
`define M10B_ICG(N) \
module N (input CLK, input GATE, output GCLK); \
    reg en; \
    always @(negedge CLK) en <= GATE; \
    assign GCLK = CLK & en; \
endmodule
`M10B_ICG(sky130_fd_sc_hd__dlclkp_1)
`M10B_ICG(sky130_fd_sc_hd__dlclkp_2)
`M10B_ICG(sky130_fd_sc_hd__dlclkp_4)
