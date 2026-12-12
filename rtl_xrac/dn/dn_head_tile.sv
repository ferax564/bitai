// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// M6 Part 3: 1-head Shift-DeltaNet tile (d_k = d_v = 32, top-8 signed trits), ZERO multipliers.
// Exact trained-DN4 head math (tools/bench_m4_int8_shift_deltanet.int_forward_v2, one head, one token):
//   k, q   = top-8 |k_raw|, |q_raw| (lowest index wins ties == numpy stable argsort of -|x|), sign(x >= 0) = +1
//   S_dec  = S - rs(S, k1) [- rs(S, k2)]                (fixR level dec_idx 0..15; dec_idx 16 = no decay)
//   v_old  = rs(sum_{i in k} s_i S_dec[i,:], 3) ; err = v - v_old ; delta = beta_j >= 5 ? 0 : rs(err, beta_j)
//   S[i,:] = S_dec[i,:] + s_i delta   (8 rows)  ;  y = rs(sum_{i in q} s_i S[i,:], 3)
//   rs(x, k) = (x + 2^(k-1)) >>> k (round half up).
// The 32 x 32 int32 state lives in an EXTERNAL row-wide 1R1W SRAM (one 1024-bit row per access, synchronous
// read: data the cycle after sram_re), so every state access is a counted SRAM port event.
// Schedule per token (inputs q_raw / k_raw / v_in / dec_idx / beta_j held stable from start until done):
//   TOPK  8 cycles : two parallel 32-way max-|x| tournament trees pick one k row and one q row per cycle
//   PASSA decay    : 32 row read-modify-writes S -> S_dec; rows in k accumulate +-S_dec (phase 1 + phase 2 fused)
//         no decay : read ONLY the 8 k rows, accumulate (no writes)
//   DELTA 1 cycle  : v_old, err, delta
//   PASSB          : visit ONLY rows in (k OR q) (8..16): k rows S += +-delta and write back; q rows accumulate +-S_new
//   Y     1 cycle  : y = rs(acc, 3), done pulse
module dn_head_tile #(
    parameter int DK = 32
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              start,
    input  logic [32*DK-1:0]  q_raw,
    input  logic [32*DK-1:0]  k_raw,
    input  logic [32*DK-1:0]  v_in,
    input  logic [4:0]        dec_idx,
    input  logic [2:0]        beta_j,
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
  localparam int KT = 8;
  localparam logic [2:0] IDLE = 3'd0, TOPK = 3'd1, PASSA = 3'd2, DELTA = 3'd3, PASSB = 3'd4, YOUT = 3'd5;
  logic [2:0] st;

  function automatic logic signed [31:0] rs(input logic signed [31:0] x, input logic [3:0] k);
    logic signed [31:0] h;
    h = (k == 0) ? 32'sd0 : (32'sd1 <<< (k - 1));
    rs = (x + h) >>> k;
  endfunction

  function automatic logic [31:0] uabs(input logic signed [31:0] x);
    uabs = x[31] ? -x : x;
  endfunction

  // ---------------------------------------------------------------- top-8 selection (no multipliers)
  logic [DK-1:0] kmask, qmask, kneg, qneg;
  logic [4:0] kpick, qpick;

  // 32-way tournament: leaf i = {valid, |x_i|}; left child (lower indices) wins ties
  function automatic logic [4:0] argmax(input logic [32*DK-1:0] x, input logic [DK-1:0] used);
    logic [33*63-1:0] c;
    logic [5*63-1:0] ix;
    logic [32:0] l, r;
    for (int i = 0; i < DK; i++) begin
      c[(31 + i)*33 +: 33] = {~used[i], uabs(x[32*i +: 32])};
      ix[(31 + i)*5 +: 5] = i;
    end
    for (int n = 30; n >= 0; n--) begin
      l = c[(2*n + 1)*33 +: 33];
      r = c[(2*n + 2)*33 +: 33];
      if (l[32] && (!r[32] || l[31:0] >= r[31:0])) begin
        c[n*33 +: 33] = l;
        ix[n*5 +: 5] = ix[(2*n + 1)*5 +: 5];
      end else begin
        c[n*33 +: 33] = r;
        ix[n*5 +: 5] = ix[(2*n + 2)*5 +: 5];
      end
    end
    argmax = ix[4:0];
  endfunction

  always_comb kpick = argmax(k_raw, kmask);
  always_comb qpick = argmax(q_raw, qmask);

  // ---------------------------------------------------------------- control
  logic [2:0] cnt;
  logic [DK-1:0] rem;          // rows still to issue in the current pass
  logic nodec;
  logic [3:0] k1, k2;
  logic [2:0] bj;
  logic p_valid;
  logic [4:0] p_row;
  logic [4:0] ff;              // lowest set bit of rem
  always_comb begin
    ff = 0;
    for (int i = DK - 1; i >= 0; i--) if (rem[i]) ff = i;
  end

  logic [32*DK-1:0] acc, dlt;   // per-lane accumulator, per-lane delta (packed lanes)

  // ---------------------------------------------------------------- per-lane datapath (combinational)
  logic [32*DK-1:0] sdec, snew, vold, dnext;
  logic rowk, rowq, rowkn, rowqn;
  assign rowk = kmask[p_row];
  assign rowq = qmask[p_row];
  assign rowkn = kneg[p_row];
  assign rowqn = qneg[p_row];
  always_comb begin
    for (int c = 0; c < DK; c++) begin
      sdec[32*c +: 32] = nodec ? sram_rdata[32*c +: 32]
                       : $signed(sram_rdata[32*c +: 32]) - rs(sram_rdata[32*c +: 32], k1)
                         - ((k2 != 0) ? rs(sram_rdata[32*c +: 32], k2) : 32'sd0);
      snew[32*c +: 32] = rowk ? (rowkn ? $signed(sram_rdata[32*c +: 32]) - $signed(dlt[32*c +: 32])
                                       : $signed(sram_rdata[32*c +: 32]) + $signed(dlt[32*c +: 32]))
                              : sram_rdata[32*c +: 32];
      vold[32*c +: 32] = rs(acc[32*c +: 32], 4'd3);
      dnext[32*c +: 32] = (bj >= 3'd5) ? 32'sd0
                        : rs($signed(v_in[32*c +: 32]) - $signed(vold[32*c +: 32]), {1'b0, bj});
    end
  end

  always_comb begin
    sram_re = (st == PASSA || st == PASSB) && (rem != 0);
    sram_raddr = ff;
    sram_we = p_valid && ((st == PASSA && !nodec) || (st == PASSB && rowk));
    sram_waddr = p_row;
    sram_wdata = (st == PASSA) ? sdec : snew;
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= IDLE; done <= 0; cnt <= 0; rem <= 0; p_valid <= 0; p_row <= 0;
      kmask <= 0; qmask <= 0; kneg <= 0; qneg <= 0; nodec <= 0; k1 <= 0; k2 <= 0; bj <= 0;
      y_out <= 0; vold_out <= 0;
      acc <= 0; dlt <= 0;
    end else begin
      done <= 0;
      case (st)
        IDLE: if (start) begin
          st <= TOPK; cnt <= 0; kmask <= 0; qmask <= 0; kneg <= 0; qneg <= 0;
          nodec <= (dec_idx >= 5'd16);
          k1 <= {1'b0, dec_idx[3:1]} + 4'd1;
          k2 <= dec_idx[0] ? 4'd0 : {1'b0, dec_idx[3:1]} + 4'd2;
          bj <= beta_j;
          acc <= 0;
        end
        TOPK: begin
          kmask[kpick] <= 1'b1; kneg[kpick] <= k_raw[{kpick, 5'd31}];
          qmask[qpick] <= 1'b1; qneg[qpick] <= q_raw[{qpick, 5'd31}];
          cnt <= cnt + 3'd1;
          if (cnt == 3'd7) begin
            st <= PASSA;
            rem <= nodec ? (kmask | (32'd1 << kpick)) : {DK{1'b1}};
          end
        end
        PASSA, PASSB: begin
          if (rem != 0) rem[ff] <= 1'b0;
          p_valid <= (rem != 0);
          p_row <= ff;
          if (p_valid) begin
            for (int c = 0; c < DK; c++) begin
              if (st == PASSA && rowk)
                acc[32*c +: 32] <= rowkn ? acc[32*c +: 32] - sdec[32*c +: 32] : acc[32*c +: 32] + sdec[32*c +: 32];
              if (st == PASSB && rowq)
                acc[32*c +: 32] <= rowqn ? acc[32*c +: 32] - snew[32*c +: 32] : acc[32*c +: 32] + snew[32*c +: 32];
            end
          end
          if (rem == 0) begin
            if (st == PASSA) st <= DELTA;
            else st <= YOUT;
          end
        end
        DELTA: begin
          vold_out <= vold;
          dlt <= dnext;
          acc <= 0;
          rem <= kmask | qmask;
          p_valid <= 0;
          st <= PASSB;
        end
        YOUT: begin
          y_out <= vold;  // vold == rs(acc, 3) per lane
          done <= 1;
          st <= IDLE;
        end
        default: st <= IDLE;
      endcase
    end
  end
endmodule
