// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Self-checking 4-state testbench for dn_wake_ctrl (RTL, synthesized or routed netlist; transparent-low ICG latch models).
// +vec=<hex> +n=<events>                replay: context seen by the engine vs golden, X/Z audit every cycle
// +mode=idle|tick|event +vcd=<file>     power windows (2,000 cycles; tick: one tick every 4 cycles; event: back-to-back events)
`timescale 1ns/1ps
module tb_wake;
    localparam NH = 8;
    reg clk = 0, rst_n = 1, tick = 0, ev_req = 0, gap_ld = 0, eng_done = 0;
    reg [25:0] gap_in = 0;
    reg [31:0] li = 0; reg [14:0] bi = 0; reg [127:0] vi = 0;
    wire ev_done, busy, gclk_eng, ctx_ld, eng_start;
    wire [2:0] head;
    wire [25:0] gap_o;
    wire [31:0] lo; wire [14:0] bo; wire [127:0] vo;
    dn_wake_ctrl dut (.clk(clk), .rst_n(rst_n), .tick(tick), .ev_req(ev_req), .ev_done(ev_done), .gap_ld(gap_ld), .gap_in(gap_in), .gap_o(gap_o),
        .busy(busy), .gclk_eng(gclk_eng), .eng_head(head), .eng_ctx_ld(ctx_ld), .eng_start(eng_start), .eng_lam(lo), .eng_bh(bo), .eng_valid(vo),
        .eng_done(eng_done), .eng_lam_i(li), .eng_bh_i(bi), .eng_valid_i(vi));
    always #20 clk = ~clk;
    reg [12*8+NH*352-1:0] vec [0:125];
    reg [12*8+NH*352-1:0] row;
    reg [2047:0] f;
    reg [63:0] mode;
    integer ne, i, k, h, t, cyc = 0, xbad = 0, mism = 0, checks = 0, geng = 0, idle_geng = 0, lat, latmax = 0, latmin = 999999, order_bad = 0, gap_bad = 0, gexp = 0;
    reg [175:0] exp, ret;
    // X/Z audit just before every rising edge once reset is released
    always @(negedge clk) #15 if (rst_n) begin
        cyc = cyc + 1;
        if (^{ev_done, busy, ctx_ld, eng_start, head, gap_o} === 1'bx) begin xbad = xbad + 1; if (xbad < 5) $display("X at cyc %0d", cyc); end
        if (ctx_ld && ^{lo, bo, vo} === 1'bx) begin xbad = xbad + 1; if (xbad < 5) $display("X ctx at cyc %0d", cyc); end
    end
    always @(posedge clk) if (rst_n) begin #1; if (gclk_eng === 1'b1) geng = geng + 1; end
    task cyc1; begin @(negedge clk); end endtask
    task one_tick; begin tick = 1; cyc1; tick = 0; end endtask
    task event_(input integer during);
        integer d, t0, ti;
        begin
            ev_req = 1; t0 = cyc; d = during;
            if (d > 0) begin tick = 1; d = d - 1; end   // a tick in the accept cycle belongs to the next gap
            cyc1; tick = 0;
            for (h = 0; h < NH; h = h + 1) begin
                exp = row[NH*352-1-h*352 -: 176]; ret = row[NH*352-1-176-h*352 -: 176];
                while (ctx_ld !== 1'b1) cyc1;
                if (h == 0) begin lat = cyc - t0; if (lat > latmax) latmax = lat; if (lat < latmin) latmin = lat; end
                checks = checks + 1;
                if (head !== h[2:0]) order_bad = order_bad + 1;
                if ({lo, 1'b0, bo, vo} !== exp) begin
                    mism = mism + 1;
                    if (mism < 8) $display("MISMATCH ev %0d head %0d got %h exp %h", i, h, {lo, 1'b0, bo, vo}, exp);
                end
                while (eng_start !== 1'b1) cyc1;
                for (ti = 0; ti < 2 + (h * 5) % 7; ti = ti + 1) begin
                    if (d > 0) begin tick = 1; d = d - 1; end
                    cyc1; tick = 0;
                end
                li = ret[175:144]; bi = ret[142:128]; vi = ret[127:0];
                eng_done = 1; cyc1; eng_done = 0;
                cyc1;
            end
            while (ev_done !== 1'b1) cyc1;
            ev_req = 0; cyc1; cyc1;
        end
    endtask
    initial begin
        if (!$value$plusargs("n=%d", ne)) ne = 0;
        if ($value$plusargs("vec=%s", f)) $readmemh(f, vec);
        #1 rst_n = 0; repeat (4) cyc1;
        rst_n = 1; cyc1;
        if ($value$plusargs("mode=%s", mode)) begin
            if (mode == "event") begin row = vec[20]; i = 20; event_(0); end
            if ($value$plusargs("vcd=%s", f)) begin $dumpfile(f); $dumpvars(0, dut); end
            geng = 0; k = cyc;
            if (mode == "idle") repeat (2000) cyc1;
            else if (mode == "tick") repeat (500) begin one_tick; repeat (3) cyc1; end
            else begin t = mism; for (i = 21; i < 61; i = i + 1) begin row = vec[i]; event_(0); one_tick; end mism = t; end
            $display("{\"mode\": \"%0s\", \"cycles\": %0d, \"engine_clock_pulses\": %0d, \"xz_cycles\": %0d}", mode, cyc - k, geng, xbad);
            $fflush; $finish;
        end
        for (i = 0; i < ne; i = i + 1) begin
            row = vec[i];
            t = geng;
            if (row[NH*352+95 -: 4]) begin gap_ld = 1; gap_in = row[NH*352+89 -: 26]; cyc1; gap_ld = 0; gexp = row[NH*352+89 -: 26]; end
            for (k = 0; k < row[NH*352+63 -: 32]; k = k + 1) one_tick;
            gexp = gexp + row[NH*352+63 -: 32]; if (gexp > 33554432) gexp = 33554432;
            if (gap_o !== gexp[25:0]) gap_bad = gap_bad + 1;
            idle_geng = idle_geng + geng - t;
            event_(row[NH*352+31 -: 32]);
            gexp = row[NH*352+31 -: 32];
        end
        t = geng; repeat (200) cyc1;
        idle_geng = idle_geng + geng - t;
        $display("{\"events\": %0d, \"context_checks\": %0d, \"mismatches\": %0d, \"head_order_errors\": %0d, \"gap_counter_errors\": %0d, \"xz_cycles\": %0d, \"cycles\": %0d, \"engine_clock_pulses\": %0d, \"engine_clock_pulses_while_idle\": %0d, \"wake_latency_cycles_first_head\": [%0d, %0d]}",
                 ne, checks, mism, order_bad, gap_bad, xbad, cyc, geng, idle_geng, latmin, latmax);
        $fflush; $finish;
    end
endmodule
