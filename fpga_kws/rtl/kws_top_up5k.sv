// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 always-on KWS for iCE40UP5K-SG48 (UPduino v3.1): PDM mic -> CIC -> shift-add FFT front-end ->
// XRAC-I8-KWS core, ternary weights in SPRAM (loaded from SPI flash at boot). 0 SB_MAC16.
//   kws_system  : everything with a plain clock / reset / PDM strobe (the Verilator 4-target hash runs this)
//   kws_top_up5k: board wrapper: SB_HFOSC 48 MHz / 4 = 12 MHz, power-on reset, PDM clock = 12 MHz / 12 = 1 MHz
//                 (a 1.024 MHz PDM clock is not an integer divisor of 12 MHz; 1.0 MHz gives 15.625 kHz PCM, a
//                 2.3 % frequency scale, accepted for the board demo), 1 s tumbling windows (clear every 64 frames)
module kws_system (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               clr,
  input  logic               pdm_ce,
  input  logic               pdm_bit,
  output logic               spi_sck,
  output logic               spi_ss_n,
  output logic               spi_mosi,
  input  logic               spi_miso,
  output logic               ready,       // weights loaded
  output logic               core_busy,
  output logic               fe_busy,
  output logic               frame_done,
  output logic               err,         // front-end overrun or core missed a frame (sticky)
  output logic [3:0]         best_k,
  output logic               fe_tv,
  output logic signed [31:0] fe_td,
  output logic               co_tv,
  output logic signed [31:0] co_td
);
`include "kws_prog.svh"
  logic               pcm_v;
  logic signed [15:0] pcm;
  pdm_cic u_cic (.clk(clk), .rst_n(rst_n), .clr(clr), .ce(pdm_ce && ready), .pdm(pdm_bit), .pcm_valid(pcm_v), .pcm(pcm));

  logic       fe_we, fr_rdy, fr_buf, ovr, miss;
  logic [6:0] fe_wa, feat_ra;
  logic [7:0] fe_wd, feat_rd;
  fft_frontend u_fe (.clk(clk), .rst_n(rst_n), .clr(clr), .pcm_valid(pcm_v), .pcm(pcm), .fe_we(fe_we), .fe_waddr(fe_wa),
                     .fe_wdata(fe_wd), .frame_ready(fr_rdy), .frame_buf(fr_buf), .busy(fe_busy), .overrun(ovr),
                     .tr_valid(fe_tv), .tr_data(fe_td));
  ebr_ram #(.W(8), .D(128)) u_feat (.clk(clk), .we(fe_we), .waddr(fe_wa), .wdata(fe_wd), .raddr(feat_ra), .rdata(feat_rd));

  logic        ld_we, ld_done;
  logic [15:0] ld_wa, ld_wd, core_sa, sp_rd;
  spi_loader #(.NWORDS(IMG_WORDS)) u_ld (.clk(clk), .rst_n(rst_n), .sck(spi_sck), .ss_n(spi_ss_n), .mosi(spi_mosi),
                                         .miso(spi_miso), .we(ld_we), .waddr(ld_wa), .wdata(ld_wd), .done(ld_done));
  spram64k u_sp (.clk(clk), .en(1'b1), .we(ld_we), .addr(ld_done ? core_sa : ld_wa), .wdata(ld_wd), .rdata(sp_rd));
  assign ready = ld_done;

  xrac_kws_core u_core (.clk(clk), .rst_n(rst_n), .clr(clr), .start(fr_rdy), .fbuf(fr_buf), .feat_ra(feat_ra),
                        .feat_rd(feat_rd), .sp_addr(core_sa), .sp_rd(sp_rd), .busy(core_busy), .done(frame_done),
                        .missed(miss), .tr_valid(co_tv), .tr_data(co_td), .best_k(best_k));
  assign err = ovr | miss;
endmodule

`ifdef SYNTHESIS
module kws_top_up5k (
  output logic       spi_sck,
  output logic       spi_ss_n,
  output logic       spi_mosi,
  input  logic       spi_miso,
  output logic       mic_clk,
  input  logic       mic_data,
  output logic [3:0] kw_class,
  output logic       kw_valid,
  output logic       led_err
);
  logic clk;
  SB_HFOSC #(.CLKHF_DIV("0b10")) u_osc (.CLKHFPU(1'b1), .CLKHFEN(1'b1), .CLKHF(clk));   // 48 MHz / 4 = 12 MHz
  logic [7:0] por = 8'd0;
  logic rst_n;
  always_ff @(posedge clk) if (!por[7]) por <= por + 8'd1;
  assign rst_n = por[7];
  // PDM clock: 12 MHz / 12 = 1 MHz; sample the mic on the rising edge (strobe one cycle later)
  logic [3:0] div;
  logic pdm_ce, md_q;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin div <= '0; mic_clk <= 1'b0; pdm_ce <= 1'b0; md_q <= 1'b0; end
    else begin
      div <= (div == 4'd11) ? 4'd0 : div + 4'd1;
      mic_clk <= (div < 4'd6);
      pdm_ce <= (div == 4'd3);
      md_q <= mic_data;
    end
  // 1 s tumbling windows: clear after 64 frames, report the window's argmax
  logic [5:0] nfr;
  logic clr, fdone, busy_c, busy_f, rdy, err;
  logic [3:0] bk;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin nfr <= '0; clr <= 1'b0; kw_valid <= 1'b0; kw_class <= '0; end
    else begin
      clr <= 1'b0; kw_valid <= 1'b0;
      if (fdone) begin
        nfr <= nfr + 6'd1;
        if (nfr == 6'd63) begin kw_class <= bk; kw_valid <= 1'b1; clr <= 1'b1; end
      end
    end
  logic fe_tv, co_tv;
  logic signed [31:0] fe_td, co_td;
  kws_system u_sys (.clk(clk), .rst_n(rst_n), .clr(clr), .pdm_ce(pdm_ce), .pdm_bit(md_q), .spi_sck(spi_sck),
                    .spi_ss_n(spi_ss_n), .spi_mosi(spi_mosi), .spi_miso(spi_miso), .ready(rdy), .core_busy(busy_c),
                    .fe_busy(busy_f), .frame_done(fdone), .err(err), .best_k(bk), .fe_tv(fe_tv), .fe_td(fe_td),
                    .co_tv(co_tv), .co_td(co_td));
  assign led_err = err;
endmodule
`endif

`ifdef SYNTHESIS
// apples-to-apples area control: the XRAC-I8 core ALONE (same SPRAM, no CIC / FFT front-end / loader), features
// from an LFSR, argmax on pins -- compared with int8_top_up5k (the single-multiplier INT8 core alone)
module xrac_core_only_up5k (output logic [3:0] kw_class, output logic kw_err);
  logic clk;
  SB_HFOSC #(.CLKHF_DIV("0b10")) u_osc (.CLKHFPU(1'b1), .CLKHFEN(1'b1), .CLKHF(clk));
  logic [7:0] por = 8'd0;
  always_ff @(posedge clk) if (!por[7]) por <= por + 8'd1;
  logic [15:0] lfsr, sa, sr;
  logic [6:0]  fra;
  logic        busy, dn, miss, tv;
  logic signed [31:0] td;
  always_ff @(posedge clk) lfsr <= por[7] ? {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]} : 16'hACE1;
  spram64k u_sp (.clk(clk), .en(1'b1), .we(1'b0), .addr(sa), .wdata(16'd0), .rdata(sr));
  xrac_kws_core u_core (.clk(clk), .rst_n(por[7]), .clr(1'b0), .start(!busy), .fbuf(1'b0), .feat_ra(fra),
                        .feat_rd(lfsr[7:0] ^ {1'b0, fra}), .sp_addr(sa), .sp_rd(sr), .busy(busy), .done(dn),
                        .missed(miss), .tr_valid(tv), .tr_data(td), .best_k(kw_class));
  assign kw_err = miss;
endmodule
`endif
