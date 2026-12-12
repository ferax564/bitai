// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 zero-multiply audio front-end: PCM (16 kHz) -> int8 frame features, bit-exact with c/kws_fe.h and
// fpga_kws/shift_frontend.py (MODE=fft). 0 multipliers:
//   pre-emphasis p = x - x1 + (x1 >>> 4); 1024 x 18 ring (EBR)
//   every 256 samples once 512 are in: bit-reversed load into re/im (2 x 512 x 28 EBR), 9-stage radix-2 DIT FFT,
//   butterfly t = b * W^k with W^k = c - i s, c and s 3-term CSD constants from a ROM: per term one rounding
//   right shift + add/sub (2 shifters, 6 term cycles), then a' = a + t, b' = a - t
//   A_k = (|re_k| + |im_k|) >>> FSH, E_b = sum over mel band bins, L = 8 floor_log2(E) + 3 mantissa bits,
//   f = clip(L - OFF, +-127), d = (f - f_prev) >>> 1 -> feature RAM (double buffer) + trace (f_0, d_0, f_1, ...)
// (The original spec's FWHT front-end was falsified by the front-end sanity check; see the M7 report.)
module fft_frontend (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               clr,
  input  logic               pcm_valid,
  input  logic signed [15:0] pcm,
  output logic               fe_we,
  output logic [6:0]         fe_waddr,
  output logic [7:0]         fe_wdata,
  output logic               frame_ready,   // 1-cycle pulse, features of frame in buffer frame_buf
  output logic               frame_buf,
  output logic               busy,
  output logic               overrun,       // sticky: a frame trigger arrived while still busy
  output logic               tr_valid,
  output logic signed [31:0] tr_data
);
`include "fe_params.svh"   // generated: FE_NB, FE_OFF, FE_PRE, FE_FSH, function fe_edge(i)

  // ------------------------------------------------------------------ pre-emphasis + ring
  logic signed [15:0] x1;
  logic signed [17:0] pe;
  logic [9:0]  cnt;          // samples written mod 1024
  logic        primed;       // >= 512 samples since clr
  logic [9:0]  base;
  logic        trig;
  always_comb pe = FE_PRE ? (18'(pcm) - 18'(x1) + 18'(x1 >>> 4)) : 18'(pcm);

  logic [9:0]  ring_ra;
  logic [17:0] ring_rd;
  ebr_ram #(.W(18), .D(1024)) u_ring (.clk(clk), .we(pcm_valid), .waddr(cnt), .wdata(pe), .raddr(ring_ra), .rdata(ring_rd));

  // ------------------------------------------------------------------ work RAMs and twiddle ROM
  logic        w_we;
  logic [8:0]  w_wa, w_ra;
  logic signed [27:0] re_wd, im_wd, re_rd, im_rd;
  ebr_ram #(.W(28), .D(512)) u_re (.clk(clk), .we(w_we), .waddr(w_wa), .wdata(re_wd), .raddr(w_ra), .rdata(re_rd));
  ebr_ram #(.W(28), .D(512)) u_im (.clk(clk), .we(w_we), .waddr(w_wa), .wdata(im_wd), .raddr(w_ra), .rdata(im_rd));
  logic [7:0]  tw_ra;
  logic [35:0] tw_rd;
  ebr_rom #(.W(36), .D(256), .FILE("fe_tw.hex")) u_tw (.clk(clk), .raddr(tw_ra), .rdata(tw_rd));

  function automatic logic signed [27:0] rsh28(input logic signed [27:0] x, input logic [3:0] e);
    logic signed [28:0] t;
    t = 29'(x) + ((e == 4'd0) ? 29'sd0 : (29'sd1 <<< (e - 4'd1)));
    rsh28 = 28'(t >>> e);
  endfunction
  function automatic logic signed [27:0] sel28(input logic signed [27:0] v, input logic [1:0] s);
    sel28 = (s == 2'b01) ? v : (s == 2'b10) ? -v : 28'sd0;
  endfunction
  function automatic logic [8:0] bitrev9(input logic [8:0] i);
    for (int b = 0; b < 9; b++) bitrev9[b] = i[8 - b];
  endfunction

  // ------------------------------------------------------------------ FSM
  typedef enum logic [3:0] {IDLE, LOAD, RA, RB, RC, RD, TERM, WA, WB, BRD, BWT, BACC, FINF, FIND, DONE} st_t;
  st_t st;
  logic [9:0]  li;                 // load index (0..512, pipelined)
  logic        ld_v, ld_v2;
  logic [8:0]  ld_i, ld_i2;
  logic [3:0]  stg;                // FFT stage 0..8
  logic [7:0]  m;                  // butterfly index 0..255
  logic [8:0]  ia, ib;
  logic [7:0]  kk;
  logic [3:0]  tt;                 // term cycle 0..11: term q = tt[3:1], path p = tt[0] (0: tr, 1: ti)
  logic signed [27:0] ar, ai, br, bi, tr_, ti_;
  logic [35:0] tw;
  logic [8:0]  k;                  // band bin
  logic [4:0]  b;                  // band index
  logic [31:0] acc;
  logic signed [8:0] fclip;
  logic [FE_NB-1:0] fpv;            // fprev valid (cleared by clr; invalid reads as 0)
  logic [7:0]  fp_rd;
  logic        fp_we;
  ebr_ram #(.W(8), .D(32)) u_fprev (.clk(clk), .we(fp_we), .waddr(b), .wdata(fclip[7:0]), .raddr(b), .rdata(fp_rd));
  logic signed [8:0] fpv_val;
  always_comb fpv_val = fpv[b] ? 9'($signed(fp_rd)) : 9'sd0;
  logic signed [7:0] dcur;
  logic        buf_;

  always_comb begin
    ia = 9'(((9'(m) >> stg) << (stg + 4'd1)) | (9'(m) & ((9'd1 << stg) - 9'd1)));
    ib = ia | (9'd1 << stg);
    kk = 8'((9'(m) & ((9'd1 << stg) - 9'd1)) << (4'd8 - stg));
  end

  // term datapath: ONE shifter, one adder. cos terms (q 0..2): tr += c*br, ti += c*bi ; sin terms (q 3..5):
  // tr += s*bi, ti -= s*br
  logic [5:0]  tcode;
  logic [2:0]  tq;
  logic signed [27:0] sX, tX, accin, accout;
  logic        tneg, trb, tcin, tz;
  logic [28:0] tsum;
  always_comb begin
    tq = tt[3:1];
    case (tq)
      3'd0: tcode = tw[5:0];   3'd1: tcode = tw[11:6];  3'd2: tcode = tw[17:12];
      3'd3: tcode = tw[23:18]; 3'd4: tcode = tw[29:24]; default: tcode = tw[35:30];
    endcase
    sX = ((tq < 3'd3) ^ tt[0]) ? br : bi;
    // rsh(x, e) = (x >>> e) + x[e-1]; the rounding bit rides on the adder carry-in (negated term: ~x>>>e + ~bit)
    tz   = (tcode[5:4] == 2'b00);
    tX   = sX >>> tcode[3:0];
    trb  = (tcode[3:0] == 4'd0) ? 1'b0 : sX[tcode[3:0] - 4'd1];
    tneg = (tcode[5:4] == 2'b10) ^ (tq >= 3'd3 && tt[0]);
    tcin = tz ? 1'b0 : (trb ^ tneg);
    accin = tt[0] ? ti_ : tr_;
    tsum = {accin, 1'b1} + {(tz ? 28'sd0 : (tX ^ {28{tneg}})), tcin};
    accout = tsum[28:1];
  end

  // log2q of the band sum
  logic [4:0]  fl;
  logic [34:0] ep;
  logic [2:0]  mant;
  logic signed [9:0] lq;
  always_comb begin
    fl = 5'd0;
    for (int i = 1; i < 32; i++) if (acc[i]) fl = 5'(i);      // MSB index == floor_log2 (bit scan, no comparators)
    ep = {acc, 3'b000};
    mant = ep[fl +: 3];
    lq = 10'({fl, 3'b000}) + 10'(mant) - 10'(FE_OFF);
  end

  logic signed [27:0] bf_re, bf_im;   // WA: a + t, WB: a - t (add/sub on the carry chain)
  always_comb begin
    bf_re = ar + (tr_ ^ {28{st == WB}}) + 28'(st == WB);
    bf_im = ai + (ti_ ^ {28{st == WB}}) + 28'(st == WB);
  end
  logic [28:0] mag;
  always_comb mag = (29'($unsigned((re_rd < 0) ? -re_rd : re_rd)) + 29'($unsigned((im_rd < 0) ? -im_rd : im_rd))) >> FE_FSH;
  assign fp_we = (st == FINF);
  always_comb fclip = (lq > 10'sd127) ? 9'sd127 : (lq < -10'sd127) ? -9'sd127 : 9'(lq);

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      st <= IDLE; x1 <= '0; cnt <= '0; primed <= 1'b0; base <= '0; trig <= 1'b0; overrun <= 1'b0;
      fe_we <= 1'b0; frame_ready <= 1'b0; frame_buf <= 1'b0; buf_ <= 1'b0; tr_valid <= 1'b0; w_we <= 1'b0;
      ld_v <= 1'b0; acc <= '0;
      fpv <= '0;
    end else if (clr) begin
      st <= IDLE; x1 <= '0; cnt <= '0; primed <= 1'b0; trig <= 1'b0; overrun <= 1'b0;
      fe_we <= 1'b0; frame_ready <= 1'b0; buf_ <= 1'b0; tr_valid <= 1'b0; w_we <= 1'b0; ld_v <= 1'b0; acc <= '0;
      fpv <= '0;
    end else begin
      fe_we <= 1'b0; frame_ready <= 1'b0; tr_valid <= 1'b0; w_we <= 1'b0;
      // ---- sample input (always accepted; the ring holds 1024 samples, a frame is copied in 513 cycles)
      if (pcm_valid) begin
        x1 <= pcm;
        cnt <= cnt + 10'd1;
        if (cnt == 10'd511) primed <= 1'b1;
        if ((primed || cnt == 10'd511) && cnt[7:0] == 8'hFF) begin
          if (trig || st != IDLE) overrun <= 1'b1;
          trig <= 1'b1;
          base <= cnt + 10'd1 + 10'd512;   // (cnt_new - 512) mod 1024
        end
      end
      case (st)
        IDLE: if (trig) begin trig <= 1'b0; st <= LOAD; li <= '0; ld_v <= 1'b0; ld_v2 <= 1'b0; end
        LOAD: begin
          // issue ring read li, write the previous one at bitrev(ld_i)
          // registered read address: data for index li arrives two cycles later (ld_*2)
          ring_ra <= base + li;
          ld_v <= (li < 10'd512); ld_i <= li[8:0];
          ld_v2 <= ld_v; ld_i2 <= ld_i;
          if (ld_v2) begin
            w_we <= 1'b1; w_wa <= bitrev9(ld_i2); re_wd <= 28'($signed(ring_rd)); im_wd <= '0;
          end
          li <= li + 10'd1;
          if (li == 10'd514) begin st <= RA; stg <= '0; m <= '0; end
        end
        RA: begin w_ra <= ia; tw_ra <= kk; st <= RB; end
        RB: begin w_ra <= ib; st <= RC; end
        RC: begin ar <= re_rd; ai <= im_rd; tw <= tw_rd; st <= RD; end   // a (and twiddle) arrive 2 cycles after RA
        RD: begin br <= re_rd; bi <= im_rd; st <= TERM; tt <= '0; tr_ <= '0; ti_ <= '0; end
        TERM: begin
          if (tt[0]) ti_ <= accout; else tr_ <= accout;
          tt <= tt + 4'd1;
          if (tt == 4'd11) st <= WA;
        end
        WA: begin w_we <= 1'b1; w_wa <= ia; re_wd <= bf_re; im_wd <= bf_im; st <= WB; end
        WB: begin
          w_we <= 1'b1; w_wa <= ib; re_wd <= bf_re; im_wd <= bf_im;
          if (m == 8'd255) begin
            m <= '0;
            if (stg == 4'd8) begin st <= BRD; k <= fe_edge(5'd0); b <= '0; acc <= '0; end
            else begin stg <= stg + 4'd1; st <= RA; end
          end else begin m <= m + 8'd1; st <= RA; end
        end
        BRD: begin w_ra <= k; st <= BWT; end
        BWT: st <= BACC;
        BACC: begin
          acc <= acc + 32'(mag);
          if (k + 9'd1 == fe_edge(b + 5'd1)) st <= FINF;
          else st <= BRD;
          k <= k + 9'd1;
        end
        FINF: begin
          dcur <= 8'((fclip - fpv_val) >>> 1);
          fpv[b] <= 1'b1;
          fe_we <= 1'b1; fe_waddr <= {buf_, 6'(b) << 1}; fe_wdata <= fclip[7:0];
          tr_valid <= 1'b1; tr_data <= 32'(fclip);
          st <= FIND;
        end
        FIND: begin
          fe_we <= 1'b1; fe_waddr <= {buf_, (6'(b) << 1) | 6'd1}; fe_wdata <= dcur;
          tr_valid <= 1'b1; tr_data <= 32'(dcur);
          acc <= '0;
          if (b == 5'(FE_NB - 1)) st <= DONE;
          else begin b <= b + 5'd1; st <= BRD; end
        end
        DONE: begin frame_ready <= 1'b1; frame_buf <= buf_; buf_ <= ~buf_; st <= IDLE; end
        default: st <= IDLE;
      endcase
    end

  assign busy = (st != IDLE) || trig;
endmodule
