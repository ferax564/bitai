// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// T1-C full-capacity banked DN4 state memory: NH x 32 KiB heads, each 4 x sram22_512x128m4w8, around ONE shared
// dn_head_tile_wk engine + dn_wake_ctrl. Bank = address bits [10:9].
// Per-bank operand isolation: address, write data, write mask and controls are ANDed with the bank select and the macro clock has
// its own ICG, so a deselected macro sees no toggling pin (an SRAM22 macro clocks its 155 input flops even with ce = 0).
// head_sel = 0 deselects the local banks while the engine keeps working out of the external port (x_*): this is a deselected head
// next to a running engine. iso_dis = 1 is a measurement strap that removes the isolation.
`default_nettype none
module dn_head32k #(
    parameter int NH = 1,
    parameter int HW = (NH > 1) ? $clog2(NH) : 1
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          tick,
    input  wire          ev_req,
    output wire          ev_done,
    input  wire          gap_ld,
    input  wire [25:0]   gap_in,
    output wire [HW-1:0] head_o,      // head being served: the operands below must follow it
    input  wire          op_seq,
    input  wire [55:0]   ki,
    input  wire [7:0]    ks_neg,
    input  wire [55:0]   qi,
    input  wire [7:0]    qs_neg,
    input  wire [4:0]    di,
    input  wire [3:0]    bj,
    output wire          in_ready,
    input  wire [159:0]  in_data,
    output wire          out_valid,
    output wire [383:0]  out_data,
    input  wire          head_sel,
    input  wire          iso_dis,
    output wire          x_cen,
    output wire          x_we,
    output wire [10:0]   x_addr,
    output wire [127:0]  x_wdata,
    input  wire [127:0]  x_rdata
);
    wire gclk_eng, ctx_ld, eng_start, eng_done, eng_busy, wk_busy;
    wire [31:0] lam_w, lam_e;
    wire [14:0] bh_w, bh_e;
    wire [127:0] val_w, val_e;
    wire [25:0] gap_o;
    wire [3:0] mem_cen;
    wire mem_we;
    wire [10:0] mem_addr;
    wire [127:0] mem_wdata;
    wire [127:0] mem_rdata;
    dn_wake_ctrl #(.NH(NH)) u_wake (.clk, .rst_n, .tick, .ev_req, .ev_done, .gap_ld, .gap_in, .gap_o, .busy(wk_busy), .gclk_eng,
        .eng_head(head_o), .eng_ctx_ld(ctx_ld), .eng_start, .eng_lam(lam_w), .eng_bh(bh_w), .eng_valid(val_w), .eng_done,
        .eng_lam_i(lam_e), .eng_bh_i(bh_e), .eng_valid_i(val_e));
    dn_head_tile_wk u_eng (.clk(gclk_eng), .rst_n, .start(eng_start), .op_seq, .ki, .ks_neg, .qi, .qs_neg, .di, .bj, .in_ready, .in_data,
        .out_valid, .out_data, .busy(eng_busy), .done(eng_done), .mem_cen, .mem_we, .mem_addr, .mem_wdata, .mem_rdata,
        .ctx_ld, .ctx_lam(lam_w), .ctx_bh(bh_w), .ctx_valid(val_w), .valid_o(val_e), .lam_o(lam_e), .bh_o(bh_e));
    assign x_cen = mem_cen[0] & ~head_sel;
    assign x_we = mem_we;
    assign x_addr = mem_addr;
    assign x_wdata = mem_wdata;

    // ---------------------------------------------------------------- bank select (held for the read-data mux)
    reg  [NH*4-1:0] rsel;
    wire [NH*4-1:0] bsel;
    always_ff @(posedge gclk_eng or negedge rst_n)
        if (!rst_n) rsel <= '0;
        else if (mem_cen[0] && !mem_we) rsel <= bsel;
    wire [127:0] dout [0:NH*4-1];
    genvar b;
    generate for (b = 0; b < NH * 4; b++) begin : g_bank
        assign bsel[b] = mem_cen[0] && head_sel && (mem_addr[10:9] == 2'(b % 4)) && (NH == 1 || head_o == HW'(b / 4));
        wire en = bsel[b] | iso_dis;
        wire wen = (bsel[b] & mem_we) | iso_dis;
        wire gk;
        sky130_fd_sc_hd__dlclkp_4 icg_bank (.CLK(clk), .GATE(en), .GCLK(gk));
        sram22_512x128m4w8 u_sram (.clk(gk), .rstb(rst_n), .ce(bsel[b]), .we(mem_we & en), .wmask({16{wen}}),
                                   .addr(mem_addr[8:0] & {9{en}}), .din(mem_wdata & {128{wen}}), .dout(dout[b]));
    end endgenerate
    logic [127:0] rmux;
    always_comb begin
        rmux = (rsel == '0) ? x_rdata : '0;
        for (int i = 0; i < NH * 4; i++) rmux = rmux | (dout[i] & {128{rsel[i]}});
    end
    assign mem_rdata = rmux;
endmodule
`default_nettype wire
