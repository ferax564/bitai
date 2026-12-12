// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Icarus gate-level testbench (used where Verilator cannot flatten the 300K-cell M1/INT8 netlists
// in 8 GB). Same stim lines and output format as tb_stim.cpp (lane 0 first), 20 ns clock,
// VCD of the netlist scope only (level 1: every net of the flat netlist, no cell internals).
//   iverilog -g2005 -DTOP=m1_tile -DWB=2 -DSTIM='"..."' -DOUT='"..."' -DVCD='"..."' tb_gl.v netlist.v cells.v
`timescale 1ps/1ps
module tb;
  localparam L = 16;
  reg clk = 0, rst_n = 0;
  reg [3:0] op = 0;
  reg [31:0] x_in = 0, ps = 0;
  reg [`WB*L-1:0] w_in = 0;
  reg [32*L-1:0] va = 0, vb = 0, vc = 0, vd = 0;
  reg [24*L-1:0] pl = 0;
  wire [32*L-1:0] y0, y1;
  wire y_valid;
  `TOP dut (.clk(clk), .rst_n(rst_n), .op(op), .x_in(x_in), .w_in(w_in), .va(va), .vb(vb), .vc(vc), .vd(vd),
            .pl(pl), .ps(ps), .y0(y0), .y1(y1), .y_valid(y_valid));
  integer fd, fo, r, l, cyc = 0, nout = 0, flush = 0;
  task step;
    begin
      #10000 clk = 1;
      #1 if (y_valid) begin
        for (l = 0; l < L; l = l + 1) $fwrite(fo, "%h", y0[32*l +: 32]);
        $fwrite(fo, " ");
        for (l = 0; l < L; l = l + 1) $fwrite(fo, "%h", y1[32*l +: 32]);
        $fwrite(fo, "\n");
        nout = nout + 1;
      end
      #9999 clk = 0;
      cyc = cyc + 1;
    end
  endtask
  initial begin
    fd = $fopen(`STIM, "r"); fo = $fopen(`OUT, "w");
    $dumpfile(`VCD); $dumpvars(1, dut);
    #5000 rst_n = 1;
    while (!$feof(fd)) begin
      r = $fscanf(fd, "%h %h %h %h %h %h %h %h %h\n", op, x_in, w_in, va, vb, vc, vd, pl, ps);
      if (r == 9) step;
    end
    op = 0;
    for (flush = 0; flush < 8; flush = flush + 1) step;
    $display("{\"cycles\":%0d,\"outputs\":%0d}", cyc, nout);
    $fclose(fo); $dumpflush; $finish;
  end
endmodule
