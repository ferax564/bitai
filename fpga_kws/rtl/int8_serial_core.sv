// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 hardware CONTROL (Grok's falsification test): a time-shared single-multiplier INT8 inference engine for
// DS-CNN-style networks on the SAME iCE40UP5K, through the SAME yosys / nextpnr-ice40 flow.
//   * one generic HWC conv loop-nest per layer descriptor (standard / depthwise / pointwise / FC / avg-pool as a
//     depthwise conv with unit weights):
//       for oy, ox, oc: acc = bias[oc]; for ky, kx, ic (ic = oc if depthwise): acc += w * x (zero padding)
//       y = clip((sat16(acc >>> PRE) * M[oc]) >>> SHR, relu ? 0 : -128, 127)
//   * incremental addressing (adds only; strides precomputed in the descriptor); int8 weights + int32 bias +
//     16-bit requant multiplier in one 2-bank SPRAM, ping-pong activations in a second 2-bank SPRAM
//   * MULT = 0: one 16x16 '*' (synth_ice40 -dsp -> 1 x SB_MAC16; without -dsp -> soft LUT multiplier),
//               pipelined 1 MAC / cycle
//     MULT = 1: bit-serial shift-add multiplier (one adder): <= 8 cycles per 8x8 MAC, <= 16 per requant
// Descriptor ROM (EBR): 24 x 16-bit words per layer (layout: int8_ref.py DESC).
module int8_serial_core #(parameter int MULT = 0, parameter DESC = "int8_desc.hex") (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  output logic        busy,
  output logic        done,
  output logic [31:0] cycles,
  output logic [15:0] w_addr,      // weight / parameter SPRAM word address
  input  logic [15:0] w_rd,
  output logic [15:0] a_addr,      // activation SPRAM word address
  input  logic [15:0] a_rd,
  output logic        a_we,
  output logic [3:0]  a_mask,
  output logic [15:0] a_wd
);
  logic [8:0]  dra;
  logic [15:0] drd;
  ebr_rom #(.W(16), .D(512), .FILE(DESC)) u_desc (.clk(clk), .raddr(dra), .rdata(drd));

  // ------------------------------------------------------------------ descriptor registers (trimmed widths)
  logic        f_dw, f_relu, f_last;
  logic [7:0]  IH, IW, IC, OH, OW, OC, KH, KW, SY, SX, PY, PX, ICE;
  logic [15:0] DY, WB, QB, IB, OB, WSZ, DXS, DYS, RPI;
  logic [4:0]  PRE, SHR;
  logic [4:0]  layer, dw_i;

  // ------------------------------------------------------------------ multiplier
  logic signed [15:0] ma, mb;
  logic signed [31:0] mp;
  logic               mstart, mdone;
  generate if (MULT == 0) begin : g_par
    always_ff @(posedge clk or negedge rst_n)
      if (!rst_n) begin mdone <= 1'b0; mp <= '0; end
      else begin mp <= ma * mb; mdone <= mstart; end
  end else begin : g_ser
    logic [31:0] macc, mshf;
    logic [15:0] mbits;
    logic        mrun, mneg;
    always_ff @(posedge clk or negedge rst_n)
      if (!rst_n) begin mrun <= 1'b0; mdone <= 1'b0; mp <= '0; end
      else begin
        mdone <= 1'b0;
        if (mstart) begin            // |a| * |b| by shift-add, sign applied at the end
          mrun <= 1'b1; macc <= '0; mneg <= ma[15] ^ mb[15];
          mshf <= ma[15] ? -32'(ma) : 32'(ma);
          mbits <= mb[15] ? 16'(-32'(mb)) : mb;
        end else if (mrun) begin
          if (mbits[15:1] == 15'd0) begin
            mrun <= 1'b0; mdone <= 1'b1;
            mp <= mneg ? -$signed(macc + (mbits[0] ? mshf : 32'd0)) : $signed(macc + (mbits[0] ? mshf : 32'd0));
          end else begin
            if (mbits[0]) macc <= macc + mshf;
            mshf <= mshf << 1; mbits <= mbits >> 1;
          end
        end
      end
  end endgenerate

  // ------------------------------------------------------------------ loop nest
  typedef enum logic [4:0] {I_IDLE, I_DLOAD, I_LAYER, I_PIX, I_OC, I_B0, I_B1, I_B2, I_B3, I_B4, I_MAC, I_MW, I_DRAIN,
                            I_RQ0, I_RQ1, I_RQ2, I_WR, I_DONE} st_t;
  st_t st;
  logic [7:0]  oy, ox, oc, ky, kx, ic;
  logic signed [9:0]  iy0, ix0, iy, ix;
  logic signed [17:0] rp0, rpy, rpx;      // activation byte pointers (negative under padding: masked)
  logic [15:0] wpo, wp, op_;
  logic signed [31:0] acc;
  logic signed [15:0] qm;
  logic [15:0] blo;
  logic        pv1, pin1, wsel1, asel1, last;
  wire inrange = (iy >= 0) && (iy < $signed({2'b0, IH})) && (ix >= 0) && (ix < $signed({2'b0, IW}));
  logic [17:0] ab;
  logic signed [7:0] wbyte, abyte;
  always_comb begin
    ab = 18'(rpx + $signed({10'd0, f_dw ? oc : ic}));
    dra = {layer, 4'b0} + {1'b0, layer, 3'b0} + 9'(dw_i);    // layer * 24 + i (shift-add)
    case (st)
      I_B0: w_addr = QB + {6'd0, oc, 2'b00};                  // bias lo
      I_B1, I_B2: w_addr = QB + {6'd0, oc, 2'b00} + 16'd1;    // bias hi
      I_B3: w_addr = QB + {6'd0, oc, 2'b00} + 16'd2;          // M
      default: w_addr = wp >> 1;
    endcase
    a_addr = (st == I_WR) ? (op_ >> 1) : ab[16:1];
    a_we = (st == I_WR);
    wbyte = wsel1 ? w_rd[15:8] : w_rd[7:0];
    abyte = asel1 ? a_rd[15:8] : a_rd[7:0];
  end

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      st <= I_IDLE; busy <= 1'b0; done <= 1'b0; cycles <= '0; mstart <= 1'b0; layer <= '0; dw_i <= '0; pv1 <= 1'b0;
    end else begin
      done <= 1'b0; mstart <= 1'b0;
      if (busy) cycles <= cycles + 32'd1;
      case (st)
        I_IDLE: if (start) begin busy <= 1'b1; cycles <= '0; layer <= '0; dw_i <= '0; st <= I_DLOAD; end
        I_DLOAD: begin                                    // word dw_i - 1 arrives
          case (dw_i)
            5'd1:  begin f_dw <= drd[0]; f_relu <= drd[1]; f_last <= drd[15]; end
            5'd2:  IH <= drd[7:0];   5'd3:  IW <= drd[7:0];   5'd4:  IC <= drd[7:0];   5'd5:  OH <= drd[7:0];
            5'd6:  OW <= drd[7:0];   5'd7:  OC <= drd[7:0];   5'd8:  KH <= drd[7:0];   5'd9:  KW <= drd[7:0];
            5'd10: SY <= drd[7:0];   5'd11: SX <= drd[7:0];   5'd12: PY <= drd[7:0];   5'd13: PX <= drd[7:0];
            5'd14: DY <= drd;        5'd15: WB <= drd;        5'd16: QB <= drd;        5'd17: IB <= drd;
            5'd18: OB <= drd;        5'd19: WSZ <= drd;       5'd20: DXS <= drd;       5'd21: DYS <= drd;
            5'd22: RPI <= drd;       5'd23: ICE <= drd[7:0];
            5'd24: begin PRE <= drd[4:0]; SHR <= drd[12:8]; end
            default: ;
          endcase
          dw_i <= dw_i + 5'd1;
          if (dw_i == 5'd24) st <= I_LAYER;
        end
        I_LAYER: begin
          oy <= '0; ox <= '0; iy0 <= -$signed({2'b0, PY}); ix0 <= -$signed({2'b0, PX});
          rp0 <= $signed({2'b0, IB}) + $signed({{2{RPI[15]}}, RPI}); op_ <= OB; st <= I_PIX;
        end
        I_PIX: begin oc <= '0; wpo <= WB; st <= I_OC; end
        I_OC:  begin wp <= wpo; st <= I_B0; end
        I_B0:  st <= I_B1;
        I_B1:  begin blo <= w_rd; st <= I_B2; end
        I_B2:  begin acc <= $signed({w_rd, blo}); st <= I_B3; end
        I_B3:  st <= I_B4;                                // M issued
        default: ;
      endcase
      // ---- states with more logic
      case (st)
        I_B4: begin                                       // M arrives
          qm <= w_rd;
          ky <= '0; kx <= '0; ic <= '0; iy <= iy0; ix <= ix0; rpy <= rp0; rpx <= rp0; pv1 <= 1'b0; last <= 1'b0;
          st <= I_MAC;
        end
        I_MAC, I_MW, I_DRAIN: begin
          // 4-stage pipeline: issue (I_MAC) -> bytes into ma/mb (pv1) -> product (mdone) -> accumulate
          pv1 <= 1'b0;
          if (st == I_MAC) begin
            pv1 <= 1'b1; pin1 <= inrange; wsel1 <= wp[0]; asel1 <= ab[0];
            wp <= wp + 16'd1;
            if (ic + 8'd1 < ICE) ic <= ic + 8'd1;
            else begin
              ic <= '0;
              if (kx + 8'd1 < KW) begin kx <= kx + 8'd1; ix <= ix + 10'sd1; rpx <= rpx + $signed({10'd0, IC}); end
              else begin
                kx <= '0; ix <= ix0;
                if (ky + 8'd1 < KH) begin
                  ky <= ky + 8'd1; iy <= iy + 10'sd1;
                  rpy <= rpy + $signed({2'b0, DY}); rpx <= rpy + $signed({2'b0, DY});
                end else last <= 1'b1;
              end
            end
            if (MULT == 1) st <= I_MW;
            else if (ic + 8'd1 >= ICE && kx + 8'd1 >= KW && ky + 8'd1 >= KH) st <= I_DRAIN;
          end
          if (pv1) begin
            ma <= pin1 ? 16'(wbyte) : 16'sd0;
            mb <= pin1 ? 16'(abyte) : 16'sd0;
            mstart <= 1'b1;
          end
          if (mdone) acc <= acc + mp;
          if (st == I_MW && mdone) st <= last ? I_RQ0 : I_MAC;
          if (st == I_DRAIN && !pv1 && !mstart && !mdone) st <= I_RQ0;
        end
        I_RQ0: begin                                      // y16 = sat16(acc >>> PRE) ; * M
          ma <= ((acc >>> PRE) > 32'sd32767) ? 16'sd32767 : ((acc >>> PRE) < -32'sd32768) ? -16'sd32768 : 16'(acc >>> PRE);
          mb <= qm; mstart <= 1'b1; st <= I_RQ1;
        end
        I_RQ1: if (mdone) begin acc <= mp >>> SHR; st <= I_RQ2; end
        I_RQ2: begin
          a_wd <= {2{(acc > 32'sd127) ? 8'd127 : (f_relu && acc < 0) ? 8'd0 : (acc < -32'sd128) ? 8'h80 : acc[7:0]}};
          a_mask <= op_[0] ? 4'b1100 : 4'b0011; st <= I_WR;
        end
        I_WR: begin                                       // a_we (comb) writes byte op_
          op_ <= op_ + 16'd1;
          wpo <= wpo + WSZ;
          if (oc + 8'd1 < OC) begin oc <= oc + 8'd1; st <= I_OC; end
          else if (ox + 8'd1 < OW) begin
            ox <= ox + 8'd1; ix0 <= ix0 + $signed({2'b0, SX}); rp0 <= rp0 + $signed({2'b0, DXS}); st <= I_PIX;
          end else if (oy + 8'd1 < OH) begin
            ox <= '0; oy <= oy + 8'd1; ix0 <= -$signed({2'b0, PX}); iy0 <= iy0 + $signed({2'b0, SY});
            rp0 <= rp0 + $signed({{2{DYS[15]}}, DYS}); st <= I_PIX;
          end else if (f_last) st <= I_DONE;
          else begin layer <= layer + 5'd1; dw_i <= '0; st <= I_DLOAD; end
        end
        I_DONE: begin done <= 1'b1; busy <= 1'b0; st <= I_IDLE; end
        default: ;
      endcase
    end
endmodule

`ifdef SYNTHESIS
// board wrapper: SPRAM pair for weights / params, SPRAM pair for activations (4 / 4 SPRAM)
module int8_top_up5k (output logic led_done, output logic led_busy, output logic led_data);
  logic clk;
  SB_HFOSC #(.CLKHF_DIV("0b10")) u_osc (.CLKHFPU(1'b1), .CLKHFEN(1'b1), .CLKHF(clk));
  logic [7:0] por = 8'd0;
  always_ff @(posedge clk) if (!por[7]) por <= por + 8'd1;
  logic [15:0] wa, wr, aa, ar_, awd; logic awe; logic [3:0] am; logic [31:0] cyc; logic dn, bs;
  int8_serial_core #(.MULT(`INT8_MULT)) u (.clk(clk), .rst_n(por[7]), .start(por[7] && !bs), .busy(bs),
    .done(dn), .cycles(cyc), .w_addr(wa), .w_rd(wr), .a_addr(aa), .a_rd(ar_), .a_we(awe), .a_mask(am), .a_wd(awd));
  logic [15:0] wo [0:1], ao [0:1]; logic wq, aq;
  always_ff @(posedge clk) begin wq <= wa[14]; aq <= aa[14]; end
  genvar b;
  generate for (b = 0; b < 2; b++) begin : sp
    SB_SPRAM256KA uw (.ADDRESS(wa[13:0]), .DATAIN(16'd0), .MASKWREN(4'b1111), .WREN(1'b0), .CHIPSELECT(wa[14] == b),
                      .CLOCK(clk), .STANDBY(1'b0), .SLEEP(1'b0), .POWEROFF(1'b1), .DATAOUT(wo[b]));
    SB_SPRAM256KA ua (.ADDRESS(aa[13:0]), .DATAIN(awd), .MASKWREN(am), .WREN(awe && aa[14] == b), .CHIPSELECT(aa[14] == b),
                      .CLOCK(clk), .STANDBY(1'b0), .SLEEP(1'b0), .POWEROFF(1'b1), .DATAOUT(ao[b]));
  end endgenerate
  assign wr = wo[wq]; assign ar_ = ao[aq];
  // every written activation is folded into a pin, so no part of the datapath can be optimised away
  always_ff @(posedge clk) if (awe) led_data <= led_data ^ (^(awd & {{4{am[3]}}, {4{am[2]}}, {4{am[1]}}, {4{am[0]}}}));
  assign led_done = dn ^ cyc[20]; assign led_busy = bs;
endmodule
`endif
