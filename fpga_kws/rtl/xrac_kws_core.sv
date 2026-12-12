// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 XRAC-I8-KWS inference core for iCE40UP5K (area version). Executes the exported microprogram once per
// feature frame; the program (16 words / instruction), the packed ternary weights, the int32 biases and the CSD
// norm gains all live in SPRAM (build/kws_flash.bin). Same semantics as c/kws_core.h and
// fpga_kws/xrac_kws_int.int_forward. 0 multipliers, 0 DSP. One shifter + one adder ALU, one CSD term per cycle:
//      ar <= (init ? base : ar) + sel(sg, shf(x, k))      shf(x,k) = x << k (k >= 0) | round-half-up x >> -k
//   MV    LANES ternary lanes; one 16-bit SPRAM word = 8 packed trits, consumed in 8/LANES passes (LANES = 4:
//         low byte then high byte); per output: ar = {dst | 0} + shf(acc, e1+sh) + sel(s, shf(acc, e2+sh)) + bias
//   NORM  ar = sum |x| (sign select), s = max(ar >> DSH, 1), floor_log2, 3s >= 2^(fl+2), per-channel CSD gain
//   Q8    ar = max |x|, shift search ((amax - 1) >> q > 126), xq = clip(rsh(x, q))
//   REC   kk / jj threshold counts (one comparator), dd = clip(c) - hs, hs += rsh(dd,k1) [+ rsh(dd,k2)],
//         o = rsh(hs, j) or 0 (overwrites g); traces hs
//   POOL  pooled += logit; traces (logit, pooled); running argmax
// RAM read addresses are combinational from state registers: data valid exactly one cycle after issue.
module xrac_kws_core #(parameter int LANES = 4) (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               clr,          // zero the data RAM (hs, pooled): 1024 cycles
  input  logic               start,        // features of a new frame are in feature buffer fbuf
  input  logic               fbuf,
  output logic [6:0]         feat_ra,
  input  logic [7:0]         feat_rd,
  output logic [15:0]        sp_addr,
  input  logic [15:0]        sp_rd,
  output logic               busy,
  output logic               done,         // 1-cycle pulse at END
  output logic               missed,       // sticky: start while busy
  output logic               tr_valid,
  output logic signed [31:0] tr_data,
  output logic [3:0]         best_k        // argmax of pooled logits (updated at POOL)
);
`include "kws_prog.svh"   // generated: DSH, PROG_BASE, kthr(t), gthr(t), rk1(k), rk2(k)
  localparam int PASSES = 8 / LANES;

  // ------------------------------------------------------------------ memories
  logic        d_we;
  logic [9:0]  d_wa, d_ra;
  logic signed [31:0] d_wd, d_rd;
  ebr_ram #(.W(32), .D(1024)) u_d (.clk(clk), .we(d_we), .waddr(d_wa), .wdata(d_wd), .raddr(d_ra), .rdata(d_rd));
  logic        x_we;
  logic [7:0]  x_wa, x_ra;
  logic [7:0]  x_wd, x_rd;
  ebr_ram #(.W(8), .D(256)) u_xq (.clk(clk), .we(x_we), .waddr(x_wa), .wdata(x_wd), .raddr(x_ra), .rdata(x_rd));

  // ------------------------------------------------------------------ fetched instruction
  logic [2:0]  op;
  logic [1:0]  mode, sc;
  logic        xsrc, shfix;
  logic [15:0] wg16, bbase;           // wbase | gbase ; bias base (FFFF = none)
  logic [7:0]  e1, e2;
  logic [9:0]  dst, src, ca, ga;      // dst | hs ; src | f ; REC c ; REC g
  logic [8:0]  n, nout;               // nin | n ; MV outputs
  logic [5:0]  nob;

  // ------------------------------------------------------------------ ALU
  logic signed [31:0] ar, ax, abase, anext, sh_out, smx;
  logic signed [9:0]  ak;
  logic [1:0]         asg;
  logic               ainit, rb, neg, cin;
  logic [32:0]        sum33;
  // round-half-up rsh(x, k) = (x >>> k) + x[k-1]: the rounding bit rides on the carry-in of the single adder
  // (base - rsh = base + ~(x >>> k) + ~x[k-1]). |x| < 2^30 certified, so k >= 31 -> 0 exactly.
  always_comb begin
    rb = 1'b0;
    if (ak >= 0) sh_out = (ak >= 10'sd32) ? 32'sd0 : (ax <<< ak[4:0]);
    else if (ak <= -10'sd31) sh_out = 32'sd0;
    else begin sh_out = ax >>> 5'(-ak); rb = ax[5'(-ak) - 5'd1]; end
    neg = (asg == 2'd2);
    smx = (asg == 2'd0) ? 32'sd0 : (sh_out ^ {32{neg}});
    cin = (asg == 2'd0) ? 1'b0 : (rb ^ neg);
    sum33 = {(ainit ? abase : ar), 1'b1} + {smx, cin};
    anext = sum33[32:1];
  end

  // ------------------------------------------------------------------ state
  typedef enum logic [5:0] {
    S_IDLE, S_CLR, S_FETCH, S_DISPATCH, S_NEXT, S_END,
    S_MV_ACC, S_MV_P0, S_MV_P1, S_MV_P2, S_MV_P3, S_MV_P4,
    S_NM_A, S_NM_F0, S_NM_F1, S_NM_F2, S_NM_B0, S_NM_B1, S_NM_B2, S_NM_B3, S_NM_B4, S_NM_B5,
    S_Q_A, S_Q_M0, S_Q_M1, S_Q_SH, S_Q_B0, S_Q_B1, S_Q_B2,
    S_R_F0, S_R_F1, S_R_KK, S_R_G0, S_R_G1, S_R_JJ, S_R_C0, S_R_C1, S_R_DD, S_R_H1, S_R_H2, S_R_W, S_R_O,
    S_P_0, S_P_1, S_P_2, S_P_3
  } st_t;
  st_t st;
  logic        fb;
  logic [5:0]  pc;
  logic [9:0]  i;               // element counter
  logic [4:0]  fc;              // fetch word counter
  logic        hp;              // MV half pass (LANES = 4)
  logic [15:0] wp, wrow;        // weight pointer, first word of the current output block
  logic [2:0]  ln;
  logic [8:0]  o;
  logic        v;
  logic signed [17:0] acc [0:LANES-1];
  logic signed [31:0] xr;       // scratch register (f, g, dd, logit)
  logic [15:0] blo;
  logic signed [9:0]  ne;
  logic [4:0]  flq, qsh;
  logic signed [9:0] ka1, ka2;   // registered shift amounts (keep arithmetic off the shifter select path)
  logic [1:0]  gsc;
  logic        v2;
  logic        nbig;
  logic [3:0]  kk, t;
  logic [2:0]  jj;
  logic signed [31:0] best_v;

  logic [4:0] fl;
  always_comb begin
    fl = 5'd0;
    for (int b = 1; b < 31; b++) if (ar[b]) fl = 5'(b);       // MSB index == floor_log2 for ar >= 1 (bit scan, no comparators)
  end
  logic signed [7:0] mvx;
  always_comb mvx = xsrc ? $signed(feat_rd) : $signed(x_rd);
  logic [15:0] wsel;
  always_comb wsel = (PASSES == 2 && hp) ? {8'd0, sp_rd[15:8]} : sp_rd;
  logic [4:0] shm;
  always_comb shm = shfix ? 5'd12 : qsh;

  // ------------------------------------------------------------------ combinational addresses + ALU control
  logic [9:0]  dbase, doff;
  always_comb begin
    dbase = src; doff = i;
    case (st)
      S_MV_P0, S_MV_P1, S_MV_P2, S_MV_P3: begin dbase = dst; doff = 10'(o); end
      S_R_G0, S_R_G1: dbase = ga;
      S_R_C0:         dbase = ca;
      S_R_C1, S_R_DD, S_R_H1, S_R_H2: dbase = dst;          // hs
      S_P_1, S_P_2:   dbase = dst;                          // pooled
      default: ;
    endcase
    d_ra = dbase + doff;
    x_ra = i[7:0];
    feat_ra = {fb, i[5:0]};
    case (st)
      S_FETCH: sp_addr = PROG_BASE + {6'd0, pc, fc[3:0]};
      S_MV_P0: sp_addr = bbase + {6'd0, o, 1'b0};
      S_MV_P1, S_MV_P2, S_MV_P3: sp_addr = bbase + {6'd0, o, 1'b0} + 16'd1;
      S_NM_B0, S_NM_B1: sp_addr = wg16 + 16'(i);
      default: sp_addr = wp;
    endcase
    ax = d_rd; ak = 10'sd0; asg = 2'd0; ainit = 1'b0; abase = 32'sd0;   // default: hold
    case (st)
      S_MV_P1: begin ax = 32'(acc[0]); ak = ka1; asg = 2'd1; ainit = 1'b1;
                     abase = (mode == 2'd1) ? d_rd : 32'sd0; end
      S_MV_P2: begin ax = 32'(acc[0]); ak = ka2; asg = sc; end
      S_MV_P3: begin ax = $signed({sp_rd, blo}); asg = (bbase == 16'hFFFF) ? 2'd0 : 2'd1; end
      S_NM_A:  if (v) asg = (d_rd < 0) ? 2'd2 : 2'd1;                       // ar += |x|
      S_Q_A:   begin asg = (d_rd < 0) ? 2'd2 : 2'd1; ainit = 1'b1; end  // anext = |x| (-> xr)
      S_NM_F1: begin ax = ar; ak = 10'sd1; asg = 2'd1; end                  // 3s
      S_NM_B2: begin ak = ka1; asg = 2'd1; ainit = 1'b1; end
      S_NM_B3: begin ak = ka2; asg = gsc; end
      S_NM_B4: begin ax = ar; ak = -10'sd2; asg = nbig ? 2'd2 : 2'd0; end   // y - rsh(y, 2)
      S_Q_M1:  begin ax = 32'sd1; asg = 2'd2; end                           // amax - 1
      S_Q_B1:  begin ak = -10'(qsh); asg = 2'd1; ainit = 1'b1; end
      S_R_C1:  begin ax = (d_rd > 32'sd131072) ? 32'sd131072 : (d_rd < -32'sd131072) ? -32'sd131072 : d_rd;
                     asg = 2'd1; ainit = 1'b1; end                          // u = clip(c)
      S_R_DD:  asg = 2'd2;                                                  // dd = u - hs
      S_R_H1:  begin ax = ar; ak = -10'(rk1(kk)); asg = 2'd1; ainit = 1'b1; abase = d_rd; end
      S_R_H2:  begin ax = xr; ak = -10'(rk2(kk)); asg = (rk2(kk) != 4'd0) ? 2'd1 : 2'd0; end
      S_R_W:   begin ax = ar; ak = -10'(jj); asg = (jj <= 3'd3) ? 2'd1 : 2'd0; ainit = 1'b1; end
      S_P_2:   begin ax = xr; asg = 2'd1; ainit = 1'b1; abase = d_rd; end   // pooled + logit
      default: ;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      st <= S_IDLE; busy <= 1'b0; done <= 1'b0; missed <= 1'b0; tr_valid <= 1'b0; d_we <= 1'b0; x_we <= 1'b0;
      pc <= '0; qsh <= '0; best_k <= '0; best_v <= '0; fb <= 1'b0; v <= 1'b0; i <= '0; wp <= '0; ar <= '0;
    end else begin
      done <= 1'b0; tr_valid <= 1'b0; d_we <= 1'b0; x_we <= 1'b0;
      if (start && st != S_IDLE) missed <= 1'b1;
      if (st != S_IDLE && st != S_CLR) ar <= anext;
      case (st)
        S_IDLE: begin
          busy <= 1'b0;
          if (clr) begin st <= S_CLR; i <= '0; busy <= 1'b1; missed <= 1'b0; end
          else if (start) begin st <= S_FETCH; pc <= '0; fc <= '0; fb <= fbuf; busy <= 1'b1; end
        end
        S_CLR: begin
          d_we <= 1'b1; d_wa <= i; d_wd <= '0; best_v <= '0; best_k <= '0;
          i <= i + 10'd1;
          if (i == 10'd1023) st <= S_IDLE;
        end
        // ---------------------------------------------------------- fetch 10 words (word w arrives at fc = w + 1)
        S_FETCH: begin
          fc <= fc + 5'd1;
          case (fc)
            5'd1: begin op <= sp_rd[15:13]; mode <= sp_rd[12:11]; sc <= sp_rd[10:9]; xsrc <= sp_rd[8]; shfix <= sp_rd[7]; end
            5'd2: wg16 <= sp_rd;
            5'd3: bbase <= sp_rd;
            5'd4: begin e1 <= sp_rd[15:8]; e2 <= sp_rd[7:0]; end
            5'd5: dst <= sp_rd[9:0];
            5'd6: src <= sp_rd[9:0];
            5'd7: n <= sp_rd[8:0];
            5'd8: nout <= sp_rd[8:0];
            5'd9: ca <= sp_rd[9:0];
            5'd10: begin ga <= sp_rd[9:0]; st <= S_DISPATCH; end
            default: ;
          endcase
        end
        S_DISPATCH: begin
          i <= '0; o <= '0; hp <= 1'b0; wp <= wg16; wrow <= wg16; v <= 1'b0; v2 <= 1'b0; ar <= '0;
          ka1 <= 10'($signed(e1)) + 10'(shm); ka2 <= 10'($signed(e2)) + 10'(shm);
          for (int l = 0; l < LANES; l++) acc[l] <= '0;
          case (op)
            3'd1: st <= S_MV_ACC;
            3'd2: st <= S_NM_A;
            3'd3: st <= S_Q_A;
            3'd4: st <= S_R_F0;
            3'd5: st <= S_P_0;
            default: st <= S_END;
          endcase
        end
        S_NEXT: begin pc <= pc + 6'd1; fc <= '0; st <= S_FETCH; end
        S_END: begin done <= 1'b1; st <= S_IDLE; end
        // ---------------------------------------------------------- MV
        S_MV_ACC: begin
          if (i < 10'(n)) begin wp <= wp + 16'd1; i <= i + 10'd1; end
          v <= (i < 10'(n));
          if (v)
            for (int l = 0; l < LANES; l++)
              acc[l] <= acc[l] + ((wsel[(l << 1) +: 2] == 2'b01) ? 18'(mvx) :
                                  (wsel[(l << 1) +: 2] == 2'b10) ? -18'(mvx) : 18'sd0);
          if (v && i == 10'(n)) begin st <= S_MV_P0; ln <= '0; v <= 1'b0; end
        end
        S_MV_P0: st <= S_MV_P1;                                     // issue bias lo / dst
        S_MV_P1: begin blo <= sp_rd; st <= S_MV_P2; end             // ar = base + shf(acc, e1+sh); issue bias hi
        S_MV_P2: st <= S_MV_P3;                                     // ar += sel(s, shf(acc, e2+sh))
        S_MV_P3: st <= S_MV_P4;                                     // ar += bias
        S_MV_P4: begin
          d_we <= 1'b1; d_wa <= dst + 10'(o); d_wd <= (mode == 2'd2 && ar < 0) ? 32'sd0 : ar;
          for (int l = 0; l < LANES - 1; l++) acc[l] <= acc[l + 1];
          acc[LANES - 1] <= '0;
          o <= o + 9'd1; ln <= ln + 3'd1;
          if (o + 9'd1 == nout) st <= S_NEXT;
          else if (ln == 3'(LANES - 1)) begin
            i <= '0; v <= 1'b0;
            for (int l = 0; l < LANES; l++) acc[l] <= '0;
            if (PASSES == 2 && !hp) begin hp <= 1'b1; wp <= wrow; end
            else begin hp <= 1'b0; wrow <= wp; end
            st <= S_MV_ACC;
          end else st <= S_MV_P0;
        end
        // ---------------------------------------------------------- NORM
        S_NM_A: begin                                               // ar += |x|
          if (i < 10'(n)) i <= i + 10'd1;
          v <= (i < 10'(n));
          if (v && i == 10'(n)) begin st <= S_NM_F0; v <= 1'b0; end
        end
        S_NM_F0: begin ar <= ((ar >>> DSH) == 32'sd0) ? 32'sd1 : (ar >>> DSH); st <= S_NM_F1; end
        S_NM_F1: begin flq <= fl; ne <= 10'(fl) - 10'sd16; st <= S_NM_F2; end   // ar <= 3s
        S_NM_F2: begin nbig <= ar >= (32'sd1 <<< (flq + 5'd2)); i <= '0; st <= S_NM_B0; end
        S_NM_B0: st <= S_NM_B1;                                     // issue x, gain
        S_NM_B1: begin                                              // latch gain shift amounts
          ka1 <= 10'($signed(sp_rd[15:10])) - ne; ka2 <= 10'($signed(sp_rd[5:0])) - ne; gsc <= sp_rd[9:8];
          st <= S_NM_B2;
        end
        S_NM_B2: st <= S_NM_B3;                                     // ar = shf(x, g_e1 - e)
        S_NM_B3: st <= S_NM_B4;                                     // ar += sel(g_s, shf(x, g_e2 - e))
        S_NM_B4: st <= S_NM_B5;                                     // big: ar -= rsh(ar, 2)
        S_NM_B5: begin
          d_we <= 1'b1; d_wa <= dst + i; d_wd <= ar;
          i <= i + 10'd1;
          st <= (i + 10'd1 == 10'(n)) ? S_NEXT : S_NM_B0;
        end
        // ---------------------------------------------------------- Q8
        S_Q_A: begin                                                // xr = |x| (1 cycle), ar = max(ar, xr) (next cycle)
          if (i < 10'(n)) i <= i + 10'd1;
          v <= (i < 10'(n));
          v2 <= v;
          xr <= anext;
          ar <= (v2 && xr > ar) ? xr : ar;
          if (v && i == 10'(n)) begin st <= S_Q_M0; v <= 1'b0; end
        end
        S_Q_M0: begin ar <= (v2 && xr > ar) ? xr : ar; v2 <= 1'b0; st <= S_Q_M1; end
        S_Q_M1: begin qsh <= '0; st <= S_Q_SH; end                  // ar <= amax - 1
        S_Q_SH: begin
          if (ar > 32'sd126) begin qsh <= qsh + 5'd1; ar <= ar >>> 1; end
          else begin i <= '0; st <= S_Q_B0; end
        end
        S_Q_B0: st <= S_Q_B1;
        S_Q_B1: st <= S_Q_B2;                                       // ar = rsh(x, qsh)
        S_Q_B2: begin
          x_we <= 1'b1; x_wa <= i[7:0];
          x_wd <= (ar > 32'sd127) ? 8'd127 : (ar < -32'sd127) ? 8'h81 : ar[7:0];
          i <= i + 10'd1;
          st <= (i + 10'd1 == 10'(n)) ? S_NEXT : S_Q_B0;
        end
        // ---------------------------------------------------------- REC (src = f, ca = c, ga = g, dst = hs)
        S_R_F0: st <= S_R_F1;
        S_R_F1: begin xr <= d_rd; t <= '0; kk <= '0; jj <= '0; st <= S_R_KK; end
        S_R_KK: begin
          if (xr >= kthr(t)) kk <= kk + 4'd1;
          t <= t + 4'd1;
          if (t == 4'd14) st <= S_R_G0;
        end
        S_R_G0: st <= S_R_G1;
        S_R_G1: begin xr <= d_rd; t <= '0; st <= S_R_JJ; end
        S_R_JJ: begin
          if (xr <= gthr(t[1:0])) jj <= jj + 3'd1;
          t <= t + 4'd1;
          if (t == 4'd3) st <= S_R_C0;
        end
        S_R_C0: st <= S_R_C1;                                       // issue c
        S_R_C1: st <= S_R_DD;                                       // ar = clip(c); issue hs
        S_R_DD: st <= S_R_H1;                                       // ar = u - hs = dd
        S_R_H1: begin xr <= ar; st <= S_R_H2; end                   // xr = dd ; ar = hs + rsh(dd, k1)
        S_R_H2: st <= S_R_W;                                        // ar += rsh(dd, k2)
        S_R_W: begin                                                // write hs' ; ar = gate(hs')
          d_we <= 1'b1; d_wa <= dst + i; d_wd <= ar;
          tr_valid <= 1'b1; tr_data <= ar;
          st <= S_R_O;
        end
        S_R_O: begin
          d_we <= 1'b1; d_wa <= ga + i; d_wd <= ar;
          i <= i + 10'd1;
          st <= (i + 10'd1 == 10'(n)) ? S_NEXT : S_R_F0;
        end
        // ---------------------------------------------------------- POOL (src = logits, dst = pooled)
        S_P_0: st <= S_P_1;
        S_P_1: begin xr <= d_rd; st <= S_P_2; end
        S_P_2: begin tr_valid <= 1'b1; tr_data <= xr; st <= S_P_3; end  // ar = pooled + logit
        S_P_3: begin
          d_we <= 1'b1; d_wa <= dst + i; d_wd <= ar;
          tr_valid <= 1'b1; tr_data <= ar;
          if (i == 10'd0 || ar > best_v) begin best_v <= ar; best_k <= i[3:0]; end
          i <= i + 10'd1;
          st <= (i + 10'd1 == 10'(n)) ? S_NEXT : S_P_0;
        end
        default: st <= S_IDLE;
      endcase
    end
endmodule
