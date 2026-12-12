// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// T1-B 4-state (Icarus) X-propagation replay of a routed body tile (flattened Liberty-function netlist, every flop
// starts at X; reset applied; the real MQAR stream of body_vectors.py, first +n records). Counts X/Z cycles
// (y_valid X/Z, or y_valid = 1 with any X/Z bit on y0) and compares every y0 with the golden. -DXP_TOP -DWB.
`timescale 1ns/1ps
module tb_body_xprop;
    localparam int L = 16, W = `WB * L, RW = 4 + 32 + 32 + W;
    reg clk = 0, rst_n = 0;
    reg [3:0] op = 0;
    reg [31:0] x_in = 0, ps = 0;
    reg [W-1:0] w_in = 0;
    reg [32*L-1:0] va = 0, vb = 0, vc = 0, vd = 0;
    reg [24*L-1:0] pl = 0;
    wire [32*L-1:0] y0, y1;
    wire y_valid;
    `XP_TOP dut (.clk(clk), .rst_n(rst_n), .op(op), .x_in(x_in), .w_in(w_in), .va(va), .vb(vb), .vc(vc), .vd(vd),
                 .pl(pl), .ps(ps), .y0(y0), .y1(y1), .y_valid(y_valid));
    reg [RW-1:0] stim [0:199999];
    reg [32*L-1:0] gold [0:19999];
    integer n, i, k, gi = 0, xz = 0, mism = 0, unwritten = 0, cyc = 0;
    string sf, gf;
    always #20 clk = ~clk;
    task automatic chk;
        if ((^y_valid) === 1'bx) xz = xz + 1;
        else if (y_valid) begin
            if ((^y0) === 1'bx) xz = xz + 1;
            else if (y0 !== gold[gi]) mism = mism + 1;
            gi = gi + 1;
        end else if ((^y0) === 1'bx) unwritten = unwritten + 1;
    endtask
    initial begin
        if (!$value$plusargs("n=%d", n)) n = 1000;
        if (!$value$plusargs("stim=%s", sf)) $fatal(1, "+stim");
        if (!$value$plusargs("gold=%s", gf)) $fatal(1, "+gold");
        $readmemh(sf, stim);
        $readmemh(gf, gold);
        repeat (3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);
        for (i = 0; i < n; i = i + 1) begin
            {op, x_in, ps, w_in} = stim[i];
            @(negedge clk);
            cyc = cyc + 1;
            chk();
        end
        {op, x_in, ps, w_in} = 0;
        for (k = 0; k < 8; k = k + 1) begin @(negedge clk); cyc = cyc + 1; chk(); end
        $display("{\"cycles_checked\": %0d, \"xz_cycles\": %0d, \"outputs_checked\": %0d, \"y0_mismatches\": %0d, \"y0_x_before_first_write_cycles\": %0d}",
                 cyc, xz, gi, mism, unwritten);
        $finish;
    end
endmodule
