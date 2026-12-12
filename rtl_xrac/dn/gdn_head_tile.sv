// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// M6 Part 3 control: 1-head fixed-point (multiplier) Gated DeltaNet tile, d_k = d_v = 32, DENSE q/k.
// Same 32 x 32 int32 state in the same external row-wide 1R1W SRAM as dn_head_tile.sv, same lane count (32),
// same best-case fused 2-pass schedule, but every state op is a fixed-point multiply:
//   q, k   : dense L2-normalised int16 Q1.14 ; v int32 Q16 ; alpha, beta : Q0.15 (0..32767)
//   PASSA  : 32 rows: S_dec = rs(alpha x S, 15) (write back) ; acc += k_i x S_dec      (decay + dense v_old)
//   DELTA  : v_old = rs(acc, 14) ; delta = rs(beta x (v - v_old), 15)
//   PASSB  : 32 rows: S_new = S_dec + rs(k_i x delta, 14) (write back) ; acc += q_i x S_new   (update + dense y)
//   Y      : y = rs(acc, 14)
// Per lane: multiplier A (16 x 32: alpha x S | beta x err | k_i x delta) and multiplier B (16 x 32: k_i x S_dec |
// q_i x S_new), one pipeline register between them; 64-bit lane accumulators. rs(x, k) = (x + 2^(k-1)) >>> k.
module gdn_head_tile #(
    parameter int DK = 32
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              start,
    input  logic [16*DK-1:0]  q_in,
    input  logic [16*DK-1:0]  k_in,
    input  logic [32*DK-1:0]  v_in,
    input  logic [15:0]       alpha,
    input  logic [15:0]       beta,
    output logic              done,
    output logic [32*DK-1:0]  y_out,
    output logic [32*DK-1:0]  vold_out,
    output logic              sram_re,
    output logic [4:0]        sram_raddr,
    input  logic [32*DK-1:0]  sram_rdata,
    output logic              sram_we,
    output logic [4:0]        sram_waddr,
    output logic [32*DK-1:0]  sram_wdata
);
  localparam logic [2:0] IDLE = 3'd0, PASSA = 3'd1, DELTA = 3'd2, PASSB = 3'd3, YOUT = 3'd4;
  logic [2:0] st;

  function automatic logic signed [31:0] rsw(input logic signed [63:0] x, input logic [3:0] k);
    logic signed [63:0] t;
    t = (x + (64'sd1 <<< (k - 1))) >>> k;
    rsw = t[31:0];
  endfunction

  logic [5:0] ic;                       // rows issued in the current pass (0..32)
  logic p1, p2;                         // pipeline valids: stage 1 (row data back), stage 2 (multiplier B)
  logic [4:0] p1_row;
  logic signed [15:0] sb_r;             // stage-2 scalar (k_i or q_i)
  logic [32*DK-1:0] pv_r;               // stage-2 vector (S_dec or S_new)
  logic [64*DK-1:0] acc;
  logic [32*DK-1:0] dlt;

  // scalar of multiplier A
  logic signed [15:0] sa;
  always_comb begin
    case (st)
      PASSA: sa = $signed(alpha);
      DELTA: sa = $signed(beta);
      default: sa = $signed(k_in[{p1_row, 4'd0} +: 16]);
    endcase
  end

  logic [32*DK-1:0] mav, sdec, snew, vold, wvec;
  logic [64*DK-1:0] accn;
  always_comb begin
    for (int c = 0; c < DK; c++) begin
      // vector operand of multiplier A
      vold[32*c +: 32] = rsw($signed(acc[64*c +: 64]), 4'd14);
      case (st)
        PASSA: mav[32*c +: 32] = sram_rdata[32*c +: 32];
        DELTA: mav[32*c +: 32] = $signed(v_in[32*c +: 32]) - $signed(vold[32*c +: 32]);
        default: mav[32*c +: 32] = dlt[32*c +: 32];
      endcase
      sdec[32*c +: 32] = rsw(sa * $signed(mav[32*c +: 32]), 4'd15);
      snew[32*c +: 32] = $signed(sram_rdata[32*c +: 32]) + rsw(sa * $signed(mav[32*c +: 32]), 4'd14);
      accn[64*c +: 64] = $signed(acc[64*c +: 64]) + sb_r * $signed(pv_r[32*c +: 32]);
    end
    wvec = (st == PASSA) ? sdec : snew;
  end

  always_comb begin
    sram_re = (st == PASSA || st == PASSB) && (ic < 6'd32);
    sram_raddr = ic[4:0];
    sram_we = p1 && (st == PASSA || st == PASSB);
    sram_waddr = p1_row;
    sram_wdata = wvec;
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= IDLE; done <= 0; ic <= 0; p1 <= 0; p2 <= 0; p1_row <= 0; sb_r <= 0; pv_r <= 0;
      acc <= 0; dlt <= 0; y_out <= 0; vold_out <= 0;
    end else begin
      done <= 0;
      case (st)
        IDLE: if (start) begin st <= PASSA; ic <= 0; p1 <= 0; p2 <= 0; acc <= 0; end
        PASSA, PASSB: begin
          if (ic < 6'd32) ic <= ic + 6'd1;
          p1 <= (ic < 6'd32);
          p1_row <= ic[4:0];
          p2 <= p1;
          if (p1) begin
            pv_r <= wvec;
            sb_r <= (st == PASSA) ? $signed(k_in[{p1_row, 4'd0} +: 16]) : $signed(q_in[{p1_row, 4'd0} +: 16]);
          end
          if (p2) acc <= accn;
          if (ic == 6'd32 && !p1) st <= (st == PASSA) ? DELTA : YOUT;  // last stage-2 accumulate lands this cycle
        end
        DELTA: begin
          vold_out <= vold;
          dlt <= sdec;          // multiplier A in DELTA computes rs(beta x err, 15)
          acc <= 0; ic <= 0; p1 <= 0; p2 <= 0;
          st <= PASSB;
        end
        YOUT: begin
          y_out <= vold;        // rs(acc, 14)
          done <= 1;
          st <= IDLE;
        end
        default: st <= IDLE;
      endcase
    end
  end
endmodule
