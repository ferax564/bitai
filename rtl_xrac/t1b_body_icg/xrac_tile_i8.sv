// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Milestone 5A: XRAC zero-multiply MLGRU compute tile with int8 pow2 matmul inputs (arm "I8" of
// tools/bench_m4_int8_shift_deltanet.py = R5 XRAC fixR + fixA + fixC + per-token pow2 int8 quantizer
// before every ternary projection). L parallel lanes. Derived from xrac_tile.sv (the M2 Q16 baseline,
// kept untouched); the differences are:
//   * matvec broadcast is int8: lanes read x_in[7:0] only; tern_lane_i8 has a 24-bit accumulator
//   * new q8 pow2 quantizer (0 multipliers):
//       Q8_CLR / Q8_ACC  qmax (=)= max(qmax, |x_in|)   scalar Q16 element; shares the fixA |x| negator
//       Q8_FIN           qsh = #{i : qmax > 127 << i}                        25 constant compares
//       Q8_OUT           y0[l] = clip(rsh(va[l], qsh), -127, 127)            reuses the shared CSD shifter
//   * MV_OUT folds the pow2 scale into fixC: exponents (e1 + qsh, e2 + qsh)   one 9-bit add each
// Everything else (fixA L1 norm, fixR 16-level shift leak on the Q16 state h, pow2 output gate, ReLU,
// residual add, 4-stage pipeline, LAT = 4) is bit-for-bit the M2 datapath.
// Port list is identical to xrac_tile / m1_tile / int8_tile (same tb_gl.v / tb_stim.cpp / scripts):
// x_in[7:0] = int8 matvec element (MV_CLR/MV_ACC), x_in[31:0] = Q16 element (NS_CLR/NS_ACC, Q8_CLR/Q8_ACC).
// (A first version reduced max|va| over the 16 lanes per cycle; its negate + 4-level comparator tree became the
//  critical path, 50.5 MHz post-placement. The scalar pass costs d instead of d/L cycles per quantized vector.)
// No '*' anywhere in this hierarchy (Yosys gate: 0 $mul cells).
`include "tile_common.svh"
`define OP_Q8_CLR 4'd12
`define OP_Q8_ACC 4'd13
`define OP_Q8_FIN 4'd14
`define OP_Q8_OUT 4'd15
module xrac_tile_i8 #(
  parameter int L   = 16,
  parameter int DSH = 8          // ceil(log2 d), d = 192
) (
  input  logic              clk,
  input  logic              rst_n,
  input  logic [3:0]        op,
  input  logic [31:0]       x_in,
  input  logic [2*L-1:0]    w_in,
  input  logic [32*L-1:0]   va, vb, vc, vd,
  input  logic [24*L-1:0]   pl,
  input  logic [31:0]       ps,
  output logic [32*L-1:0]   y0, y1,
  output logic              y_valid
);
`include "xrac_funcs.svh"
`include "gen/xrac_consts.svh"

  // ---------------- op pipeline
  logic [3:0] s1_op, s2_op, s3_op;
  logic       s1_big, s2_big, s3_big;
  function automatic logic has_out(input logic [3:0] o);
    has_out = o == `OP_MV_OUT || o == `OP_NORM_OUT || o == `OP_REC || o == `OP_ACT || o == `OP_ADD || o == `OP_Q8_OUT;
  endfunction

  // scalar MV_OUT scale exponents (fixC): ps = {s[17:16], e2[15:8], e1[7:0]}
  logic signed [7:0]  se1, se2;
  assign se1 = ps[7:0]; assign se2 = ps[15:8];

  // ---------------- fixA L1 shift-norm statistic (scalar, Q16 x_in)
  logic [39:0]        nsum;
  logic signed [7:0]  ne;      // e = floor_log2(s) - 16
  logic               nbig;
  logic [31:0]        xabs;
  always_comb xabs = x_in[31] ? 32'(-$signed(x_in)) : x_in;

  logic [39:0] s_raw;
  logic [31:0] s_cl;
  logic [5:0]  fl;
  always_comb begin
    s_raw = nsum >> DSH;
    s_cl  = (s_raw == 40'd0) ? 32'd1 : s_raw[31:0];
    fl = 6'd0;
    for (int i = 1; i < 32; i++) if (s_cl >= (32'd1 << i)) fl = 6'(i);
  end

  // ---------------- q8 pow2 quantizer statistic: qmax = max |x| over the vector (one Q16 element / cycle)
  logic [31:0] qmax;           // named so power_split.tcl classes it with the gateable registers
  logic [4:0]  qsh;            // |Q16 value| < 2^31 (certified) -> qsh <= 25
  logic [4:0] qsh_n;
  always_comb begin                               // priority encoder over a monotone thermometer
    qsh_n = 5'd0;
    for (int i = 0; i < 25; i++) if (qmax > (32'd127 << i)) qsh_n = 5'(i + 1);
  end

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      s1_op <= `OP_NOP; s2_op <= `OP_NOP; s3_op <= `OP_NOP; y_valid <= 1'b0;
      nsum <= '0; ne <= '0; nbig <= 1'b0; s1_big <= 1'b0; s2_big <= 1'b0; s3_big <= 1'b0;
      qmax <= '0; qsh <= '0;
    end else begin
      s1_op <= op; s2_op <= s1_op; s3_op <= s2_op; y_valid <= has_out(s3_op);
      s1_big <= nbig; s2_big <= s1_big; s3_big <= s2_big;
      if (op == `OP_NS_CLR) nsum <= 40'(xabs);
      if (op == `OP_NS_ACC) nsum <= nsum + 40'(xabs);
      if (op == `OP_NS_FIN) begin
        ne   <= 8'(fl) - 8'sd16;
        nbig <= (34'(s_cl) + (34'(s_cl) << 1)) >= (34'd1 << (fl + 6'd2));
      end
      if (op == `OP_Q8_CLR) qmax <= xabs;
      if (op == `OP_Q8_ACC) qmax <= (xabs > qmax) ? xabs : qmax;
      if (op == `OP_Q8_FIN) qsh <= qsh_n;
    end

  // ---------------- lanes
  genvar l;
  generate for (l = 0; l < L; l++) begin : lane
    logic signed [31:0] a, b, c, d;
    logic signed [23:0] acc;
    assign a = va[32*l +: 32]; assign b = vb[32*l +: 32];
    assign c = vc[32*l +: 32]; assign d = vd[32*l +: 32];
    tern_lane_i8 u_tern (.clk(clk), .op(op), .x(x_in[7:0]), .w(w_in[2*l +: 2]), .acc(acc));

    logic signed [7:0] ge1, ge2; logic [1:0] gs;
    assign ge1 = pl[24*l +: 8]; assign ge2 = pl[24*l + 8 +: 8]; assign gs = pl[24*l + 16 +: 2];

    // ---- stage 1: shifts only (q-form CSD terms, see xrac_tile.sv / xrac_funcs.svh bshq)
    logic signed [33:0] r1a, r1b;
    logic signed [31:0] r1c;
    logic [1:0]         r1s;
    logic [3:0]         r1k1, r1k2;
    logic [2:0]         r1j;
    logic signed [31:0] u;
    logic [3:0]         kidx;
    logic [2:0]         jidx;
    always_comb begin
      u = (b > TWO_Q16) ? TWO_Q16 : (b < -TWO_Q16) ? -TWO_Q16 : b;
      kidx = 4'd0;
      for (int t = 0; t < 15; t++) kidx = kidx + 4'(a >= $signed(REC_THR[32*t +: 32]));
      jidx = 3'd0;
      for (int t = 0; t < 4; t++)  jidx = jidx + 3'(c <= $signed(GATE_THR[32*t +: 32]));
    end
    // one shared 2-term CSD unit: fixC (+qsh) for MV_OUT, fixA gain for NORM_OUT, rsh(va, qsh) for Q8_OUT
    logic is_mv, is_q8;
    logic signed [32:0] cx;
    logic signed [33:0] qa, qb;
    logic signed [8:0]  cs1, cs2;
    always_comb begin
      is_mv = (op == `OP_MV_OUT);
      is_q8 = (op == `OP_Q8_OUT);
      cx  = is_mv ? 33'(acc) : 33'(a);
      cs1 = is_mv ? 9'(se1) + 9'(qsh) : is_q8 ? -(9'(qsh)) : 9'(ge1) - 9'(ne);
      cs2 = is_mv ? 9'(se2) + 9'(qsh) : 9'(ge2) - 9'(ne);
      qa  = bshq(cx, cs1);
      qb  = bshq(cx, cs2);
    end
    always_ff @(posedge clk) begin
      case (op)
        `OP_MV_OUT, `OP_NORM_OUT, `OP_Q8_OUT: begin
          r1a <= qa; r1b <= qb; r1s <= is_mv ? ps[17:16] : is_q8 ? 2'b00 : gs; r1c <= is_mv ? a : 32'sd0;
        end
        `OP_REC: begin
          r1a <= 34'(u) - 34'(d);
          r1c <= d;
          r1k1 <= REC_K1[4*kidx +: 4]; r1k2 <= REC_K2[4*kidx +: 4];
          r1j <= jidx;
        end
        `OP_ACT: begin r1a <= (a < 0) ? 34'sd0 : 34'(a) <<< 1; r1b <= 34'sd0; r1s <= 2'b00; r1c <= 32'sd0; end
        `OP_ADD: begin r1a <= 34'(a) <<< 1; r1b <= 34'(b) <<< 1; r1s <= 2'b01; r1c <= 32'sd0; end
        default: ;
      endcase
    end

    // ---- stage 2: CSD rounding + sign + bias as ONE adder with carry-in; REC leak shifts
    logic signed [33:0] r2a, r2b;
    logic signed [31:0] r2h;
    logic               r2e;
    logic [2:0]         r2j;
    logic signed [32:0] hb, tb, cb, ca;
    always_comb begin
      hb = 33'(r1b >>> 1);
      tb = (r1s == 2'b01) ? hb : (r1s == 2'b10) ? ~hb : 33'sd0;
      cb = $signed({32'd0, (r1s == 2'b01) ? r1b[0] : (r1s == 2'b10) ? ~r1b[0] : 1'b0});
      ca = $signed({32'd0, r1a[0]});
    end
    always_ff @(posedge clk) begin
      if (s1_op == `OP_REC) begin
        r2a <= r1a >>> (r1k1 - 4'd1);
        r2b <= (r1k2 != 4'd0) ? (r1a >>> (r1k2 - 4'd1)) : 34'sd0;
        r2e <= (r1k2 != 4'd0);
        r2h <= r1c;
        r2j <= r1j;
      end else if (has_out(s1_op)) begin
        r2a <= 34'(33'(r1a >>> 1) + ca);
        r2b <= 34'(33'(r1c) + tb + cb);
      end
    end

    // ---- stage 3: final add
    logic signed [32:0] r3y;
    logic [2:0]         r3j;
    always_ff @(posedge clk) begin
      if (s2_op == `OP_REC) begin
        r3y <= 33'(r2h) + 33'(r2a >>> 1) + (r2e ? 33'(r2b >>> 1) : 33'sd0)
               + $signed({32'd0, r2a[0]}) + $signed({32'd0, r2e & r2b[0]});
        r3j <= r2j;
      end else if (has_out(s2_op)) r3y <= 33'(r2a + r2b);
    end

    // ---- stage 4: pow2 output gate (REC) / fixA x0.75 half step (NORM_OUT) / int8 clip (Q8_OUT)
    logic signed [31:0] ly0, ly1;
    assign y0[32*l +: 32] = ly0; assign y1[32*l +: 32] = ly1;
    always_ff @(posedge clk) begin
      if (s3_op == `OP_REC) begin
        ly0 <= r3y[31:0];
        ly1 <= (r3j <= 3'd3) ? 32'(rsh(41'(r3y), 7'(r3j))) : 32'sd0;
      end else if (s3_op == `OP_NORM_OUT) begin
        ly0 <= s3_big ? 32'(41'(r3y) - rsh(41'(r3y), 7'd2)) : r3y[31:0];
      end else if (s3_op == `OP_Q8_OUT) begin
        ly0 <= (r3y > 33'sd127) ? 32'sd127 : (r3y < -33'sd127) ? -32'sd127 : r3y[31:0];
      end else if (has_out(s3_op)) ly0 <= r3y[31:0];
    end
  end endgenerate
endmodule
