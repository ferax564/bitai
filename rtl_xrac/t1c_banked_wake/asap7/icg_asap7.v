// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// ASAP7 mapping of the two sky130 ICG cells instantiated in dn_head_tile_cg.sv (RTL unchanged).
module sky130_fd_sc_hd__dlclkp_2 (input CLK, input GATE, output GCLK);
  ICGx2_ASAP7_75t_R u (.CLK(CLK), .ENA(GATE), .SE(1'b0), .GCLK(GCLK));
endmodule
module sky130_fd_sc_hd__dlclkp_4 (input CLK, input GATE, output GCLK);
  ICGx5_ASAP7_75t_R u (.CLK(CLK), .ENA(GATE), .SE(1'b0), .GCLK(GCLK));
endmodule
(* blackbox *) module ICGx2_ASAP7_75t_R (input CLK, input ENA, input SE, output GCLK); endmodule
(* blackbox *) module ICGx5_ASAP7_75t_R (input CLK, input ENA, input SE, output GCLK); endmodule
