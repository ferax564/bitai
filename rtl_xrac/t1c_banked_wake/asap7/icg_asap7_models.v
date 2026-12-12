// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// ASAP7 ICG simulation models (Liberty: latch_posedge_precontrol), enable captured at the falling CLK edge, as in sky130_icg_models.v.
`define T1C_ICG7(N) \
module N (input CLK, input ENA, input SE, output GCLK); \
    reg en; \
    always @(negedge CLK) en <= ENA | SE; \
    assign GCLK = CLK & en; \
endmodule
`T1C_ICG7(ICGx1_ASAP7_75t_R)
`T1C_ICG7(ICGx2_ASAP7_75t_R)
`T1C_ICG7(ICGx2p67DC_ASAP7_75t_R)
`T1C_ICG7(ICGx3_ASAP7_75t_R)
`T1C_ICG7(ICGx4_ASAP7_75t_R)
`T1C_ICG7(ICGx4DC_ASAP7_75t_R)
`T1C_ICG7(ICGx5_ASAP7_75t_R)
`T1C_ICG7(ICGx5p33DC_ASAP7_75t_R)
`T1C_ICG7(ICGx6p67DC_ASAP7_75t_R)
`T1C_ICG7(ICGx8DC_ASAP7_75t_R)
