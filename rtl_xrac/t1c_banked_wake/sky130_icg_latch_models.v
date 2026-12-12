// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// T1-C: sky130 ICG with a true level-sensitive transparent-low enable latch (4-state X-prop), replacing T1-B's
// negedge-captured approximation (sky130_icg_models.v).
`define T1C_ICG(N) \
module N (input CLK, input GATE, output GCLK); \
    reg en; \
    always @* if (!CLK) en = GATE; \
    assign GCLK = CLK & en; \
endmodule
`T1C_ICG(sky130_fd_sc_hd__dlclkp_1)
`T1C_ICG(sky130_fd_sc_hd__dlclkp_2)
`T1C_ICG(sky130_fd_sc_hd__dlclkp_4)
