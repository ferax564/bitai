// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// One ternary add/sub MAC lane (shared verbatim by xrac_tile and m1_tile).
// Weight code: 01 = +1, 10 = -1, 00/11 = 0. acc += {+x, -x, 0}: a mux + one 32-bit adder, no multiplier.
// 32-bit accumulator: two's-complement wrap is modular, so the result is exact whenever the final
// sum fits int32 (the golden generator certifies |acc| < 2^31).
`include "tile_common.svh"
module tern_lane (
  input  logic               clk,
  input  logic [3:0]         op,
  input  logic signed [31:0] x,
  input  logic [1:0]         w,
  output logic signed [31:0] acc
);
  logic signed [31:0] term;
  always_comb term = (w == 2'b01) ? x : (w == 2'b10) ? -x : 32'sd0;
  always_ff @(posedge clk)
    if (op == `OP_MV_CLR)      acc <= term;
    else if (op == `OP_MV_ACC) acc <= acc + term;
endmodule
