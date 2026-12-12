// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Post-MAC datapath of the M1 control (and INT8 control) tiles: the hardware the M1 arm of
// tools/bench_r5_m3_ablation.py needs once the matvec is done:
//   * fp absmean projection scale      -> per-lane 32x17 multiplier  y = (acc*sm) >>> (15-se) + bias
//   * RMSNorm                          -> scalar 16x16 squarer + 40b accumulator, 1/d multiplier,
//                                         rsqrt = 64-entry seed LUT + 1 Newton-Raphson step (3 multipliers),
//                                         per lane y = ((x*inv) >>> sh) * gain >>> 14  (2 multiplies)
//   * sigmoid recurrence + SiLU + gate -> per-lane 3 sigmoid LUTs, h' = a*h + (1-a)*silu(c), o = sig(g)*h'
//   * SiLU MLP activation              -> x * sigmoid(x)
//   * (INT8 only) activation requant   -> y = sat8((x*qm) >>> qsh)
// Per lane 5 shared multipliers (one per pipeline stage operand pair), 4-stage pipeline (LAT = 4).
// NS_FIN is a 5-cycle scalar micro-sequence: the host leaves 4 NOPs before NORM_OUT.
// Functional reference: tb_stim.cpp (m1_ref), bit-exact.
`include "tile_common.svh"
module m1_norm (
  input  logic        clk, rst_n,
  input  logic [3:0]  op,
  input  logic [31:0] x_in,
  output logic [16:0] inv_y1,      // rsqrt mantissa, Q15
  output logic signed [7:0] inv_sh // rsqrt(ms) = inv_y1 * 2^(inv_sh-15)
);
`include "gen/m1_luts.svh"
  logic signed [31:0] xs;
  logic signed [15:0] x16;
  logic [31:0] sq;
  logic [39:0] nsq;
  always_comb begin
    xs  = $signed(x_in) >>> 4;                                    // Q16 -> Q12
    x16 = (xs > 32767) ? 16'sd32767 : (xs < -32768) ? -16'sd32768 : xs[15:0];
    sq  = 32'($signed(x16) * $signed(x16));                       // squarer
  end
  logic [4:0]  fp;          // NS_FIN micro-sequence valid bits
  logic [31:0] ms;
  logic [16:0] vr;
  logic [15:0] y0;
  logic [16:0] t1, t2;
  logic signed [7:0] shr;
  logic [5:0]  pl2;
  logic [5:0]  pe;
  logic [16:0] vn;
  logic [55:0] pm;
  always_comb begin
    pm  = 56'(nsq) * 56'd21845;                                  // 1/192 = 21845 / 2^22
    pl2 = 6'd0;
    for (int i = 1; i < 32; i++) if (ms >= (32'd1 << i)) pl2 = 6'(i);
    pe = {pl2[5:1], 1'b0};
    vn = (pe >= 6'd15) ? 17'(ms >> (pe - 6'd15)) : 17'(ms << (6'd15 - pe));
  end
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      nsq <= '0; fp <= '0; ms <= 32'd1; inv_y1 <= 17'd32768; inv_sh <= '0;
      vr <= '0; y0 <= '0; t1 <= '0; t2 <= '0; shr <= '0;
    end else begin
      if (op == `OP_NS_CLR) nsq <= 40'(sq);
      if (op == `OP_NS_ACC) nsq <= nsq + 40'(sq);
      fp <= {fp[3:0], op == `OP_NS_FIN};
      if (op == `OP_NS_FIN) ms <= (pm[53:22] == 32'd0) ? 32'd1 : pm[53:22];   // ms = sumsq / 192
      if (fp[0]) begin vr <= vn; y0 <= rsq_lut(vn[16:11]); shr <= 8'sd12 - 8'(pe >> 1); end
      if (fp[1]) t1 <= 17'((34'(y0) * 34'(y0)) >> 15);
      if (fp[2]) t2 <= 17'((34'(t1) * 34'(vr)) >> 15);
      if (fp[3]) begin inv_y1 <= 17'((35'(y0) * 35'(18'd98304 - 18'(t2))) >> 16); inv_sh <= shr; end
    end
endmodule

module m1_lane #(parameter bit QUANT = 0) (
  input  logic               clk,
  input  logic [3:0]         op, s1_op, s2_op, s3_op,
  input  logic signed [31:0] acc, a, b, c, d,
  input  logic signed [15:0] gain,              // RMSNorm gain, Q14
  input  logic [31:0]        ps,                // MV_OUT {se[23:16], sm[15:0]} | QUANT {qsh[21:16], qm[15:0]}
  input  logic [16:0]        inv_y1,
  input  logic signed [7:0]  inv_sh,
  output logic signed [31:0] y0, y1
);
`include "xrac_funcs.svh"
`include "gen/m1_luts.svh"
  function automatic logic [7:0] q8(input logic signed [31:0] v);   // sigmoid LUT index: sat8(v >>> 13)
    logic signed [31:0] t; t = v >>> 13;
    q8 = (t > 127) ? 8'd127 : (t < -128) ? 8'h80 : t[7:0];
  endfunction
  function automatic logic signed [48:0] rs49(input logic signed [48:0] x, input logic [6:0] k);
    logic signed [48:0] half;
    half = (k == 7'd0) ? 49'sd0 : (49'sd1 <<< (k - 7'd1));
    rs49 = (x + half) >>> k;
  endfunction

  // ---- stage 1: multiplier MA = {acc | a} x {sm | inv_y1 | qm}; sigmoid LUTs
  logic signed [32:0] ma_x; logic [16:0] ma_y; logic signed [48:0] ma;
  always_comb begin
    ma_x = (op == `OP_MV_OUT) ? 33'(acc) : 33'(a);
    ma_y = (op == `OP_MV_OUT) ? 17'(ps[15:0]) : (op == `OP_NORM_OUT) ? inv_y1 : 17'(ps[15:0]);
    ma   = 49'(ma_x * $signed({1'b0, ma_y}));
  end
  logic [15:0] sf;
  always_comb sf = sig_lut(q8(a));
  logic signed [48:0] r1p;
  logic signed [31:0] r1b, r1c, r1h;
  logic [6:0]  r1k;
  logic [15:0] r1sf, r1sc, r1sg;
  logic signed [15:0] r1g;
  always_ff @(posedge clk) begin
    case (op)
      `OP_MV_OUT:   begin r1p <= ma; r1b <= a; r1k <= 7'(8'sd15 - $signed(ps[23:16])); end
      `OP_NORM_OUT: begin r1p <= ma; r1g <= gain; end
      `OP_QUANT:    if (QUANT) begin r1p <= ma; r1k <= 7'(ps[21:16]); end
      `OP_REC: begin
        r1sf <= (sf < 16'd256) ? 16'd256 : sf;                       // clamp(sigmoid(f), 2^-7)
        r1sc <= sig_lut(q8(b)); r1sg <= sig_lut(q8(c)); r1c <= b; r1h <= d;
      end
      `OP_ACT:      begin r1sc <= sig_lut(q8(a)); r1c <= a; end
      `OP_ADD:      r1p <= 49'(a) + 49'(b);
      default: ;
    endcase
  end

  // ---- stage 2: MB = c x sig(c) (SiLU, REC + ACT), MC = h x a
  logic signed [48:0] mb, mc;
  always_comb begin
    mb = 49'(r1c * $signed({1'b0, r1sc}));
    mc = 49'(r1h * $signed({1'b0, r1sf}));
  end
  logic signed [48:0] qt;
  always_comb qt = rs49(r1p, r1k);
  logic signed [48:0] r2ah;
  logic signed [32:0] r2v;
  logic [15:0] r2a, r2sg;
  logic signed [15:0] r2g;
  always_ff @(posedge clk) begin
    case (s1_op)
      `OP_MV_OUT:   r2v <= 33'(rs49(r1p, r1k) + 49'(r1b));
      `OP_NORM_OUT: begin r2v <= 33'(rs49(r1p, 7'(8'sd15 - inv_sh))); r2g <= r1g; end
      `OP_QUANT:    if (QUANT) r2v <= (qt > 127) ? 33'sd127 : (qt < -128) ? -33'sd128 : 33'(qt);
      `OP_REC:      begin r2v <= 33'(rs49(mb, 7'd15)); r2ah <= mc; r2a <= r1sf; r2sg <= r1sg; end
      `OP_ACT:      r2v <= 33'(rs49(mb, 7'd15));
      `OP_ADD:      r2v <= 33'(r1p);
      default: ;
    endcase
  end

  // ---- stage 3: MD = (1-a) x silu (REC) | gain x xnorm (NORM_OUT)
  logic signed [48:0] md;
  logic signed [32:0] md_x; logic signed [16:0] md_y;
  always_comb begin
    md_x = r2v;
    md_y = (s2_op == `OP_REC) ? 17'(18'd32768 - 18'(r2a)) : 17'(r2g);
    md   = 49'(md_x * md_y);
  end
  logic signed [31:0] r3v; logic [15:0] r3sg;
  always_ff @(posedge clk) begin
    case (s2_op)
      `OP_REC:      begin r3v <= 32'(rs49(r2ah + md, 7'd15)); r3sg <= r2sg; end
      `OP_NORM_OUT: r3v <= 32'(rs49(md, 7'd14));
      default:      r3v <= r2v[31:0];
    endcase
  end

  // ---- stage 4: MF = sig(g) x h' (output gate)
  logic signed [48:0] mf;
  always_comb mf = 49'(r3v * $signed({1'b0, r3sg}));
  always_ff @(posedge clk) begin
    y0 <= r3v;
    if (s3_op == `OP_REC) y1 <= 32'(rs49(mf, 7'd15));
  end
endmodule
