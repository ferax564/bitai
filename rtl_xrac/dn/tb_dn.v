// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// M6 Part 3 testbench for dn_head_tile (default) or gdn_head_tile (-DGDN), RTL (Verilator --binary --timing) or
// gate-level netlist (Icarus + Liberty cell models). The 32 x 1024-bit 1R1W state SRAM is a behavioural model
// HERE (not in the tile), with synchronous read and per-port access counters. Each stim line is one head-step:
//   rst a b q k v v_old_gold y_gold fnv64(S)_gold      (gen_dn_vectors.py; rst=1 clears the SRAM first)
// Checks y, v_old and FNV-1a-64 of the whole SRAM after every step against the trained-DN4 golden.
//   defines: STIM, OUT (per-step log), optional VCD (dumps the dut scope only, for OpenSTA read_vcd)
`timescale 1ns/1ps
module tb;
  localparam DK = 32;
  reg clk = 1'b0, rst_n = 1'b0, start = 1'b0;
`ifdef GDN
  reg [16*DK-1:0] q_in, k_in;
`else
  reg [32*DK-1:0] q_in, k_in;
`endif
  reg [15:0] pa, pb, rstf;
  reg [32*DK-1:0] v_in, gvold, gy, sram_rdata;
  reg [63:0] gsh, hs;
  wire done, sram_re, sram_we;
  wire [4:0] sram_raddr, sram_waddr;
  wire [32*DK-1:0] y_out, vold_out, sram_wdata;
`ifdef GDN
  gdn_head_tile dut (.clk(clk), .rst_n(rst_n), .start(start), .q_in(q_in), .k_in(k_in), .v_in(v_in),
                     .alpha(pa), .beta(pb), .done(done), .y_out(y_out), .vold_out(vold_out),
                     .sram_re(sram_re), .sram_raddr(sram_raddr), .sram_rdata(sram_rdata),
                     .sram_we(sram_we), .sram_waddr(sram_waddr), .sram_wdata(sram_wdata));
`else
  dn_head_tile dut (.clk(clk), .rst_n(rst_n), .start(start), .q_raw(q_in), .k_raw(k_in), .v_in(v_in),
                    .dec_idx(pa[4:0]), .beta_j(pb[2:0]), .done(done), .y_out(y_out), .vold_out(vold_out),
                    .sram_re(sram_re), .sram_raddr(sram_raddr), .sram_rdata(sram_rdata),
                    .sram_we(sram_we), .sram_waddr(sram_waddr), .sram_wdata(sram_wdata));
`endif
  reg [32*DK-1:0] mem [0:DK-1];
  integer nrd = 0, nwr = 0;
  always #10 clk = ~clk;  // 20 ns (50 MHz) simulation clock; activity per cycle is clock-independent
  always @(posedge clk) begin
    if (sram_we) begin mem[sram_waddr] <= sram_wdata; nwr = nwr + 1; end
    if (sram_re) begin sram_rdata <= mem[sram_raddr]; nrd = nrd + 1; end
  end

  function [63:0] fnvmem;
    input integer dummy;
    integer a, b;
    reg [63:0] x;
    begin
      x = 64'hcbf29ce484222325;
      for (a = 0; a < DK; a = a + 1)
        for (b = 0; b < DK; b = b + 1)
          x = (x ^ {32'd0, mem[a][32*b +: 32]}) * 64'h00000100000001b3;
      fnvmem = x;
    end
  endfunction

  integer fd, fo, r, i, cyc, rd0, wr0, nstep = 0, bad_y = 0, bad_v = 0, bad_s = 0, totcyc = 0, ok;
  initial begin
    fd = $fopen(`STIM, "r");
    fo = $fopen(`OUT, "w");
    sram_rdata = 0; q_in = 0; k_in = 0; v_in = 0; pa = 0; pb = 0;
    for (i = 0; i < DK; i = i + 1) mem[i] = 0;
`ifdef VCD
    $dumpfile(`VCD);
    $dumpvars(1, tb.dut);
`endif
    #25 rst_n = 1'b1;
    while (!$feof(fd)) begin
      r = $fscanf(fd, "%h %h %h %h %h %h %h %h %h\n", rstf, pa, pb, q_in, k_in, v_in, gvold, gy, gsh);
      if (r == 9) begin
        if (rstf != 0) for (i = 0; i < DK; i = i + 1) mem[i] = 0;
        @(negedge clk);
        start = 1'b1; rd0 = nrd; wr0 = nwr;
        @(negedge clk);
        start = 1'b0; cyc = 1;
        while (done !== 1'b1) begin @(negedge clk); cyc = cyc + 1; end
        hs = fnvmem(0);
        ok = (y_out === gy ? 1 : 0) + (vold_out === gvold ? 2 : 0) + (hs === gsh ? 4 : 0);
        bad_y = bad_y + (ok & 1 ? 0 : 1);
        bad_v = bad_v + (ok & 2 ? 0 : 1);
        bad_s = bad_s + (ok & 4 ? 0 : 1);
        $fwrite(fo, "%0d %0d %0d %0d %0d %0d %h\n", nstep, pa, cyc, nrd - rd0, nwr - wr0, ok, hs);
        totcyc = totcyc + cyc;
        nstep = nstep + 1;
      end
    end
    $display("{\"steps\":%0d,\"bad_y\":%0d,\"bad_vold\":%0d,\"bad_S\":%0d,\"cycles\":%0d,\"sram_row_reads\":%0d,\"sram_row_writes\":%0d,\"sim_ns\":%0t}",
             nstep, bad_y, bad_v, bad_s, totcyc, nrd, nwr, $time);
    $fclose(fo);
`ifdef VCD
    $dumpflush;
`endif
    $finish;
  end
endmodule
