// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M10b-route-v2 directed 4-state X-propagation check (Icarus iverilog/vvp) on the POST-ROUTE netlists, simulated with
// the Liberty-function cell models (the flattened gate-level model of flatten_gl.ys + sky130_icg_models.v).
// Every flop/latch starts at 1'bx (Icarus 4-state default, no random 2-state init) and the SRAM model starts all-X
// (so DN's lazy-valid rows and GDN's CLEAR pass must prevent any stale read from reaching an output).
// Reset is pulsed, then DN: seq_start + the first NSTEP steps of the archive; GDN: CLEAR + NSTEP steps + DRAIN.
// After reset release, EVERY cycle checks that no output bit is X or Z (busy, in_ready, done, out_valid, out_data,
// mem_cen, mem_we, mem_addr, mem_wdata, state scalars; GDN dbg_pk/dbg_pu while idle with a pending update).
// y beats are printed ("Y <step> v0..v7") so xprop_check.py can also compare them with the archive y_hash.
// Stimulus ($readmemh, made by xprop_vectors.py): +ctrl=<file> +data=<file> +nstep=<n>.  Compile with -DXP_DN or
// -DXP_GDN and -DXP_TOP=<netlist top module>.
`timescale 1ns/1ps
module tb_xprop_4state;
    reg clk = 1'b0, rst_n = 1'b0, start = 1'b0;
    always #20 clk = ~clk;    // 25 MHz
    integer nstep, cyc = 0, xbad = 0, xfirst = -1, ybeats = 0, rbeats = 0, wbeats = 0, step = -1;
    reg [1023:0] fctrl, fdata;
    reg [127:0] sram [0:2047];
    reg [127:0] rdata;
    integer i;
`ifdef XP_DN
    reg [55:0] ki = 0, qi = 0; reg [7:0] ks_neg = 0, qs_neg = 0; reg [4:0] di = 0; reg [3:0] bj = 0; reg op_seq = 0;
    reg [159:0] in_data = 0;
    wire in_ready, out_valid, busy, done, mem_we;
    wire [383:0] out_data; wire [3:0] mem_cen; wire [10:0] mem_addr; wire [127:0] mem_wdata;
    wire [127:0] valid_o; wire [31:0] lam_o; wire [14:0] bh_o;
    reg [159:0] ctrl [0:4095];       // per step: {bj[3:0], di[4:0], qs_neg, qi, ks_neg, ki} (LSB = ki)
    reg [159:0] vmem [0:65535];      // per step: 16 v beats (8 x 20 b)
    `XP_TOP dut(.clk(clk), .rst_n(rst_n), .start(start), .op_seq(op_seq), .ki(ki), .ks_neg(ks_neg), .qi(qi), .qs_neg(qs_neg),
        .di(di), .bj(bj), .in_ready(in_ready), .in_data(in_data), .out_valid(out_valid), .out_data(out_data), .busy(busy),
        .done(done), .mem_cen(mem_cen), .mem_we(mem_we), .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_rdata(rdata),
        .valid_o(valid_o), .lam_o(lam_o), .bh_o(bh_o));
    wire [1023:0] outs = {busy, in_ready, done, out_valid, out_data, mem_cen, mem_we, mem_addr, mem_wdata, valid_o, lam_o, bh_o};
    wire dbg_ok = 1'b1;
`else
    reg [1:0] op = 0; reg [16:0] a_in = 0, b_in = 0; reg [127:0] in_data = 0; reg [6:0] dbg_row = 0; reg [3:0] dbg_beat = 0;
    wire in_ready, out_valid, busy, done, mem_we, pend_o, pbnz_o;
    wire [383:0] out_data; wire [3:0] mem_cen; wire [10:0] mem_addr; wire [127:0] mem_wdata;
    wire [6:0] e_o, ps_o, pe_o; wire [16:0] pa_o; wire [15:0] dbg_pk; wire [271:0] dbg_pu;
    reg [33:0] ctrl [0:4095];        // per step: {b_in, a_in}
    reg [127:0] vmem [0:262143];     // per step: 48 beats (q 16, k 16, v 16)
    `XP_TOP dut(.clk(clk), .rst_n(rst_n), .start(start), .op(op), .a_in(a_in), .b_in(b_in), .in_ready(in_ready),
        .in_data(in_data), .out_valid(out_valid), .out_data(out_data), .busy(busy), .done(done), .mem_cen(mem_cen),
        .mem_we(mem_we), .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_rdata(rdata), .e_o(e_o), .pend_o(pend_o),
        .pa_o(pa_o), .ps_o(ps_o), .pe_o(pe_o), .pbnz_o(pbnz_o), .dbg_row(dbg_row), .dbg_beat(dbg_beat), .dbg_pk(dbg_pk),
        .dbg_pu(dbg_pu));
    wire [1023:0] outs = {busy, in_ready, done, out_valid, out_data, mem_cen, mem_we, mem_addr, mem_wdata, e_o, pend_o,
                          pa_o, ps_o, pe_o, pbnz_o};
    // the quasi-static debug port is meaningful only while idle with a pending update (testbench readout)
    wire dbg_chk = !busy && (pend_o === 1'b1);
    wire dbg_ok = !dbg_chk || (^{dbg_pk, dbg_pu} !== 1'bx);
`endif
    integer ip = 0;   // input beat pointer within the current step
    // drive inputs on the falling edge (same as the C++ testbenches: in_data presented while in_ready)
    always @(negedge clk) begin
        if (in_ready === 1'b1) begin
`ifdef XP_DN
            in_data <= vmem[step * 16 + (ip % 16)];
`else
            in_data <= vmem[step * 48 + (ip % 48)];
`endif
            ip <= ip + 1;
        end
    end
    // SRAM: synchronous single-port, all 4 banks together; starts all-X; read data held between reads
    always @(posedge clk) begin
        if (mem_cen === 4'hF) begin
            if (mem_we === 1'b1) begin sram[mem_addr] <= mem_wdata; wbeats = wbeats + 1; end
            else if (mem_we === 1'b0) begin rdata <= sram[mem_addr]; rbeats = rbeats + 1; end
        end
    end
    // X/Z audit: sampled mid-cycle (after the posedge has settled), every cycle after reset release
    always @(negedge clk) if (rst_n) begin
        cyc = cyc + 1;
        if ((^outs === 1'bx) || !dbg_ok || (mem_cen !== 4'h0 && mem_cen !== 4'hF)) begin
            if (xbad < 20) $display("XBAD cyc=%0d step=%0d busy=%b in_ready=%b cen=%b we=%b addr=%h", cyc, step, busy, in_ready,
                                    mem_cen, mem_we, mem_addr);
            if (xfirst < 0) xfirst = cyc;
            xbad = xbad + 1;
        end
        if (out_valid === 1'b1) begin
            $display("Y %0d %0d %0d %0d %0d %0d %0d %0d %0d", step, $signed(out_data[47:0]), $signed(out_data[95:48]),
                     $signed(out_data[143:96]), $signed(out_data[191:144]), $signed(out_data[239:192]), $signed(out_data[287:240]),
                     $signed(out_data[335:288]), $signed(out_data[383:336]));
            $fflush;
            ybeats = ybeats + 1;
        end
    end
    task automatic cmd;
        integer guard;
        begin
            @(negedge clk) start = 1'b1;
            @(negedge clk) start = 1'b0;
            guard = 0;
            while (done !== 1'b1) begin @(negedge clk); guard = guard + 1; if (guard > 2000000) begin $display("TIMEOUT"); $finish; end end
        end
    endtask
    initial begin
        for (i = 0; i < 2048; i = i + 1) sram[i] = 128'bx;
        rdata = 128'bx;
        if (!$value$plusargs("nstep=%d", nstep)) nstep = 4;
        if (!$value$plusargs("ctrl=%s", fctrl) || !$value$plusargs("data=%s", fdata)) begin $display("need +ctrl +data"); $finish; end
        $readmemh(fctrl, ctrl);
        $readmemh(fdata, vmem);
        repeat (3) @(negedge clk);
        rst_n = 1'b1;
`ifdef XP_DN
        op_seq = 1'b1; cmd(); op_seq = 1'b0;
        for (step = 0; step < nstep; step = step + 1) begin
            {bj, di, qs_neg, qi, ks_neg, ki} = ctrl[step][136:0];
            ip = 0;
            cmd();
            $display("STEP_DONE %0d cyc=%0d xbad=%0d", step, cyc, xbad); $fflush;
        end
`else
        op = 2'd1; cmd();                 // CLEAR (explicit zero-init of the all-X SRAM)
        op = 2'd0;
        for (step = 0; step < nstep; step = step + 1) begin
            {b_in, a_in} = ctrl[step];
            ip = 0;
            cmd();
        end
        op = 2'd2; cmd();                 // DRAIN
        op = 2'd0;
`endif
        repeat (4) @(negedge clk);
        $display("XPROP_SUMMARY {\"cycles_checked\": %0d, \"x_or_z_cycles\": %0d, \"first_bad_cycle\": %0d, \"steps\": %0d, \"y_beats\": %0d, \"R_beats\": %0d, \"W_beats\": %0d}",
                 cyc, xbad, xfirst, nstep, ybeats, rbeats, wbeats);
        $finish;
    end
endmodule
