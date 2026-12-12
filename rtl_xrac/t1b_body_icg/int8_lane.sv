// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Standard dense INT8 MAC lane: acc += int8(x) * int8(w) (8x8 hardware multiplier + 32-bit adder).
`include "tile_common.svh"
module int8_lane (
  input  logic               clk,
  input  logic [3:0]         op,
  input  logic signed [7:0]  x,
  input  logic signed [7:0]  w,
  output logic signed [31:0] acc
);
  logic signed [15:0] p;
  always_comb p = x * w;
  always_ff @(posedge clk)
    if (op == `OP_MV_CLR)      acc <= 32'(p);
    else if (op == `OP_MV_ACC) acc <= acc + 32'(p);
endmodule
