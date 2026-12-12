// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// One ternary add/sub MAC lane for xrac_tile_i8 (Milestone 5A): int8 pow2 input, 24-bit accumulator.
// Weight code: 01 = +1, 10 = -1, 00/11 = 0. acc += {+x, -x, 0}: a mux + one 24-bit adder, no multiplier.
// Width certificate (gen_vectors_i8.py asserts it on every val token): |x| <= 127, fan-in <= 384, so
// |acc| <= 127 * 384 = 48,768 < 2^23 (measured max on the trained I8 model is ~7.2k).
`include "tile_common.svh"
module tern_lane_i8 (
  input  logic               clk,
  input  logic [3:0]         op,
  input  logic signed [7:0]  x,
  input  logic [1:0]         w,
  output logic signed [23:0] acc
);
  logic signed [23:0] term;
  always_comb term = (w == 2'b01) ? 24'(x) : (w == 2'b10) ? -(24'(x)) : 24'sd0;
  always_ff @(posedge clk)
    if (op == `OP_MV_CLR)      acc <= term;
    else if (op == `OP_MV_ACC) acc <= acc + term;
endmodule
