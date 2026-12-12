// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// XRAC zero-multiply MLGRU compute tile (arm XRAC = F111 + fixR + fixA + fixC of
// tools/bench_r5_m3_ablation.py), L parallel lanes, Q16 int32 activations.
//
// Every operator is +, -, shifts, compares, selects. No '*' anywhere in this hierarchy
// (Yosys gate: 0 $mul cells).
//
// Ports: operands are assumed to come from registered SRAM / register-file outputs.
// Pipeline (LAT=4, same depth as m1_tile): an op issued at edge N has its result in y0/y1 (y_valid=1)
// after edge N+4. Stage 1 shifts, stage 2 rounds/signs/biases (one adder), stage 3 adds, stage 4 gates.
//   MV_CLR/MV_ACC  ternary lanes       acc[l] (+)= sel(w[l], x_in)
//   MV_OUT         fixC 2-term CSD     y0 = (acc>>>e1) +- (acc>>>e2) + va (bias)   ps = {s,e2,e1}
//   NS_CLR/NS_ACC  fixA L1 stat        nsum (+)= |x_in|
//   NS_FIN         fixA                s = max(nsum >> DSH, 1); e = floor_log2(s) - 16; big = 3s >= 4*2^floor_log2(s)
//   NORM_OUT       fixA CSD gain       y = csd(va, ge1-e, gs, ge2-e); big ? y - (y>>>2) : y   pl = {gs,ge2,ge1}
//   REC            fixR + pow2 gate    u = clip(vb,+-2); k = #(va >= REC_THR); h' = vd + (u-vd)>>>k1 [+ (u-vd)>>>k2]
//                                      j = #(vc <= GATE_THR); y0 = h', y1 = j<=3 ? h'>>>j : 0
//   ACT            ReLU                y0 = max(va, 0)
//   ADD            residual            y0 = va + vb
`include "tile_common.svh"
module xrac_tile #(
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
    has_out = o == `OP_MV_OUT || o == `OP_NORM_OUT || o == `OP_REC || o == `OP_ACT || o == `OP_ADD;
  endfunction

  // ---------------- fixA L1 shift-norm statistic (scalar)
  // scalar MV_OUT scale exponents (fixC): ps = {s[17:16], e2[15:8], e1[7:0]}
  logic signed [7:0]  se1, se2;
  assign se1 = ps[7:0]; assign se2 = ps[15:8];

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
    s_cl  = (s_raw == 40'd0) ? 32'd1 : s_raw[31:0];   // |x| sums stay < 2^40, s < 2^32
    fl = 6'd0;                                          // priority encoder: floor(log2 s)
    for (int i = 1; i < 32; i++) if (s_cl >= (32'd1 << i)) fl = 6'(i);
  end

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      s1_op <= `OP_NOP; s2_op <= `OP_NOP; s3_op <= `OP_NOP; y_valid <= 1'b0;
      nsum <= '0; ne <= '0; nbig <= 1'b0; s1_big <= 1'b0; s2_big <= 1'b0; s3_big <= 1'b0;
    end else begin
      s1_op <= op; s2_op <= s1_op; s3_op <= s2_op; y_valid <= has_out(s3_op);
      s1_big <= nbig; s2_big <= s1_big; s3_big <= s2_big;
      if (op == `OP_NS_CLR) nsum <= 40'(xabs);
      if (op == `OP_NS_ACC) nsum <= nsum + 40'(xabs);
      if (op == `OP_NS_FIN) begin
        ne   <= 8'(fl) - 8'sd16;
        nbig <= (34'(s_cl) + (34'(s_cl) << 1)) >= (34'd1 << (fl + 6'd2));   // 3s >= 4*2^fl, an add + compare
      end
    end

  // ---------------- lanes
  genvar l;
  generate for (l = 0; l < L; l++) begin : lane
    logic signed [31:0] acc, a, b, c, d;
    assign a = va[32*l +: 32]; assign b = vb[32*l +: 32];
    assign c = vc[32*l +: 32]; assign d = vd[32*l +: 32];
    tern_lane u_tern (.clk(clk), .op(op), .x(x_in), .w(w_in[2*l +: 2]), .acc(acc));

    // per-lane gain (norm) params
    logic signed [7:0] ge1, ge2; logic [1:0] gs;
    assign ge1 = pl[24*l +: 8]; assign ge2 = pl[24*l + 8 +: 8]; assign gs = pl[24*l + 16 +: 2];

    // ---- stage 1: shifts only. CSD terms are kept in "q-form" q = floor(x * 2^(s+1)), so the
    //      IntOps round-half-up shift is (q >>> 1) + q[0]: the rounding add becomes a carry-in later.
    logic signed [33:0] r1a, r1b;   // q-form CSD terms | dd = u - h (REC) | 2x operands (ACT/ADD)
    logic signed [31:0] r1c;        // bias (MV_OUT) | h (REC) | 0
    logic [1:0]         r1s;        // sign select applied to r1b
    logic [3:0]         r1k1, r1k2;
    logic [2:0]         r1j;
    logic signed [31:0] u;
    logic [3:0]         kidx;
    logic [2:0]         jidx;
    always_comb begin
      u = (b > TWO_Q16) ? TWO_Q16 : (b < -TWO_Q16) ? -TWO_Q16 : b;       // clip(c, -2, 2)
      kidx = 4'd0;
      for (int t = 0; t < 15; t++) kidx = kidx + 4'(a >= $signed(REC_THR[32*t +: 32]));   // 15 threshold comparators
      jidx = 3'd0;
      for (int t = 0; t < 4; t++)  jidx = jidx + 3'(c <= $signed(GATE_THR[32*t +: 32]));
    end
    // one shared 2-term CSD unit (2 barrel shifters + sign select): fixC scale for MV_OUT, fixA gain for NORM_OUT
    logic is_mv;
    logic signed [32:0] cx;
    logic signed [33:0] qa, qb;
    logic signed [8:0]  cs1, cs2;
    always_comb begin
      is_mv = (op == `OP_MV_OUT);
      cx  = is_mv ? 33'(acc) : 33'(a);
      cs1 = is_mv ? 9'(se1) : 9'(ge1) - 9'(ne);
      cs2 = is_mv ? 9'(se2) : 9'(ge2) - 9'(ne);
      qa  = bshq(cx, cs1);
      qb  = bshq(cx, cs2);
    end
    always_ff @(posedge clk) begin
      case (op)
        `OP_MV_OUT, `OP_NORM_OUT: begin
          r1a <= qa; r1b <= qb; r1s <= is_mv ? ps[17:16] : gs; r1c <= is_mv ? a : 32'sd0;
        end
        `OP_REC: begin
          r1a <= 34'(u) - 34'(d);         // dd = u - h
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
    //      -(h + c) = ~h + ~c  (c a bit), so  bias +- round(qb) = bias + (qb>>>1 or ~(qb>>>1)) + (c or ~c)
    logic signed [33:0] r2a, r2b;
    logic signed [31:0] r2h;
    logic               r2e;
    logic [2:0]         r2j;
    logic signed [32:0] hb, tb, cb, ca;   // all-signed operands (a 1-bit select would make the sum unsigned)
    always_comb begin
      hb = 33'(r1b >>> 1);
      tb = (r1s == 2'b01) ? hb : (r1s == 2'b10) ? ~hb : 33'sd0;
      cb = $signed({32'd0, (r1s == 2'b01) ? r1b[0] : (r1s == 2'b10) ? ~r1b[0] : 1'b0});
      ca = $signed({32'd0, r1a[0]});
    end
    always_ff @(posedge clk) begin
      if (s1_op == `OP_REC) begin
        r2a <= r1a >>> (r1k1 - 4'd1);                                       // q-form of dd >>> k1
        r2b <= (r1k2 != 4'd0) ? (r1a >>> (r1k2 - 4'd1)) : 34'sd0;          // 2nd leak term (half-octave levels)
        r2e <= (r1k2 != 4'd0);
        r2h <= r1c;
        r2j <= r1j;
      end else if (has_out(s1_op)) begin
        r2a <= 34'(33'(r1a >>> 1) + ca);
        r2b <= 34'(33'(r1c) + tb + cb);
      end
    end

    // ---- stage 3: final add (REC: h + round(dd>>>k1) + round(dd>>>k2))
    logic signed [32:0] r3y;
    logic [2:0]         r3j;
    always_ff @(posedge clk) begin
      if (s2_op == `OP_REC) begin
        r3y <= 33'(r2h) + 33'(r2a >>> 1) + (r2e ? 33'(r2b >>> 1) : 33'sd0)
               + $signed({32'd0, r2a[0]}) + $signed({32'd0, r2e & r2b[0]});
        r3j <= r2j;
      end else if (has_out(s2_op)) r3y <= 33'(r2a + r2b);
    end

    // ---- stage 4: pow2 output gate (REC) / fixA x0.75 half step (NORM_OUT)
    logic signed [31:0] ly0, ly1;
    assign y0[32*l +: 32] = ly0; assign y1[32*l +: 32] = ly1;
    always_ff @(posedge clk) begin
      if (s3_op == `OP_REC) begin
        ly0 <= r3y[31:0];
        ly1 <= (r3j <= 3'd3) ? 32'(rsh(41'(r3y), 7'(r3j))) : 32'sd0;
      end else if (s3_op == `OP_NORM_OUT) begin
        ly0 <= s3_big ? 32'(41'(r3y) - rsh(41'(r3y), 7'd2)) : r3y[31:0];   // x0.75 = y - y>>>2
      end else if (has_out(s3_op)) ly0 <= r3y[31:0];
    end
  end endgenerate
endmodule
