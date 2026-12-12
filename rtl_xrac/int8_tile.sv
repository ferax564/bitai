// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// INT8 control tile: dense INT8 x INT8 -> INT32 MAC lanes (int8_lane) + the same multiplier /
// RMSNorm / sigmoid / SiLU hardware as m1_tile, plus per-lane int8 requantizers (OP_QUANT).
// pl lane = {.., gain Q14 [15:0]}; LAT = 4 (y_valid 4 edges after issue).
`include "tile_common.svh"
module int8_tile #(parameter int L = 16) (
  input  logic              clk, rst_n,
  input  logic [3:0]        op,
  input  logic [31:0]       x_in,
  input  logic [8*L-1:0]    w_in,
  input  logic [32*L-1:0]   va, vb, vc, vd,
  input  logic [24*L-1:0]   pl,
  input  logic [31:0]       ps,
  output logic [32*L-1:0]   y0, y1,
  output logic              y_valid
);
  logic [3:0] s1_op, s2_op, s3_op;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin s1_op <= '0; s2_op <= '0; s3_op <= '0; y_valid <= 1'b0; end
    else begin
      s1_op <= op; s2_op <= s1_op; s3_op <= s2_op;
      y_valid <= s3_op == `OP_MV_OUT || s3_op == `OP_NORM_OUT || s3_op == `OP_REC || s3_op == `OP_ACT || s3_op == `OP_ADD || s3_op == `OP_QUANT;
    end
  logic [16:0] inv_y1; logic signed [7:0] inv_sh;
  m1_norm u_norm (.clk(clk), .rst_n(rst_n), .op(op), .x_in(x_in), .inv_y1(inv_y1), .inv_sh(inv_sh));
  genvar l;
  generate for (l = 0; l < L; l++) begin : lane
    logic signed [31:0] acc;
    int8_lane u_mac (.clk(clk), .op(op), .x(x_in[7:0]), .w(w_in[8*l +: 8]), .acc(acc));
    m1_lane #(.QUANT(1)) u_post (.clk(clk), .op(op), .s1_op(s1_op), .s2_op(s2_op), .s3_op(s3_op), .acc(acc),
      .a(va[32*l +: 32]), .b(vb[32*l +: 32]), .c(vc[32*l +: 32]), .d(vd[32*l +: 32]), .gain(pl[24*l +: 16]),
      .ps(ps), .inv_y1(inv_y1), .inv_sh(inv_sh), .y0(y0[32*l +: 32]), .y1(y1[32*l +: 32]));
  end endgenerate
endmodule
