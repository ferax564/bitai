// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M10b-route shared state memory primitive (used IDENTICALLY by DN and GDN): one 32-bit x 64-word sub-array of a
// single-port latch-array bank. A 2048 x 32 bank = 32 sub-arrays (operand-isolated, one selected per access); a beat
// enables 4 banks (128 bits); one resident head = 128 sub-arrays = 32 KiB; 8 heads = 1024 sub-arrays = 256 KiB.
// (64 words: a generically placed 256-word latch array did not converge in global routing.)
// Request in cycle n (cs, we, addr, wdata); synchronous read data valid in cycle n+1 (same contract as the TB model).
// Write: slice-level ICG (gate = cs & we) clocks the write-data register and the 64 per-word ICGs only on write
// cycles; the selected word's D-latches are transparent during the high phase of cycle n+1. Read: read-gated output
// register (gate = cs & ~we). Idle slices see no clock edges beyond the two slice-level ICG clock pins.
`default_nettype none
module latch_bank_slice (
    input  wire        clk,
    input  wire        cs,
    input  wire        we,
    input  wire [5:0]  addr,
    input  wire [31:0] wdata,
    output reg  [31:0] rdata
);
    wire clk_w, clk_r;
    sky130_fd_sc_hd__dlclkp_1 icg_w (.CLK(clk), .GATE(cs & we), .GCLK(clk_w));
    sky130_fd_sc_hd__dlclkp_1 icg_r (.CLK(clk), .GATE(cs & ~we), .GCLK(clk_r));
    reg [31:0] wd_r;
    always @(posedge clk_w) wd_r <= wdata;
    wire [31:0] q [0:63];
    genvar w, b;
    generate for (w = 0; w < 64; w++) begin : g_w
        wire gw;
        sky130_fd_sc_hd__dlclkp_1 icg (.CLK(clk_w), .GATE(addr == w[5:0]), .GCLK(gw));
        for (b = 0; b < 32; b++) begin : g_b
            sky130_fd_sc_hd__dlxtp_1 lat (.D(wd_r[b]), .GATE(gw), .Q(q[w][b]));
        end
    end endgenerate
    always @(posedge clk_r) rdata <= q[addr];
endmodule
`default_nettype wire
