// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M10b-route dn_head_tile_v2: unbuffered extrema lazy-decay DN4 head engine, B=16 bins / 3-term CSD, headroom 6,
// e0=4, LIM=16384, d_k=d_v=128, K=8, 8 x 16-bit lanes (128-bit beat = 4 x 32-bit single-port banks, 16 beats/row).
// Bit-exact to tools/bench_m10b_preroute_qual.py::dn_unbuf_b16 (frozen operation order, Astra P1):
//   PRE1  B_h==0 -> lambda=CANON, valid=0 ; else lambda = sat32(lambda + LOG2A[di])
//   PRE2  (e,f)=ef(lambda); dead_rule(e,B_h) (18-bit unsigned 4*B_h vs 1<<-e, DEAD_NE=17) -> B_h=0, CANON, valid=0
//   P1    valid K rows read once: acc += s*row, per-column extrema cmin/cmax of s*row (512 B); invalid rows = 0
//   ERR   err = v - scale(acc, f, e-3); dl = rs(err, bj); dlp = scale_inv(dl, f, -e)   (52-bit internal, 40-bit dlp)
//         cand = max_col max(|cmin+dlp|, |cmax+dlp|)   (48-bit; exact candidate max before any write)
//   P2    cand <= LIM: re-read + commit K rows (y += q (x) new rows), then read valid q\k rows; B_h = max(B_h, cand)
//   FUS   cand >  LIM: ONE fused whole-head pass over valid U K rows (ascending), K updates folded in,
//         rs(., sh), sh = nbits_over(cand) + 6; lambda = sat32(lambda + sh<<16); B_h = max |new|
//   YOUT  y = scale(yacc, f, e-3), 16 output beats
// Zero multipliers / dividers: CSD scaling is shift-add, every sign is a conditional negation.
// SRAM: one single-port 4 x 32-bit bank group (all 4 banks enabled every beat). The request is combinational from
// state; synchronous read data is valid the cycle after the request and captured into r_cap one cycle later.
// Valid RMW rows: R(b) at 2b, new value computed at 2b+3 into a write-data register, W(b) at 2b+5 (36 cycles/row);
// invalid rows are write-only (compute b, write b+1: 17 cycles; never read, so stale SRAM is never observed).
// Read-only streams issue one beat per cycle. ERR is a 5-stage pipeline (fwd scale | err,rs | inv scale | extrema
// candidate | balanced max tree), YOUT a 2-stage pipeline, so every register-to-register path fits the 25 MHz primary clock.
// T1-B dn_head_tile_cg = dn_head_tile_v2 (rtl_xrac/dn_v2, unchanged) + real RTL integrated clock gating with genuine
// sky130_fd_sc_hd__dlclkp cells (latch_posedge ICG, the cell used by latch_bank_slice.sv). Arithmetic, schedule and
// latency are identical; every gated register keeps its original enable condition, and each ICG GATE is exactly that
// condition (so the clock pulse reaches a bank only in cycles where the bank is written):
//   root (dlclkp_4)  control/FSM/context/out_data/r_cap: GATE = start|busy|done|out_valid|t1_rd|t1_k|t2_k|wd_fus
//                    (in S_IDLE with an empty read pipe every control register is stationary or a don't-care tag)
//   per beat b (16 x 4 dlclkp_2): vreg (LOADV beat b), acc (clear | acc write to beat b), cmin+cmax (P1 extrema of
//                    beat b), dlp (ERR stage 3 beat b)
//   pipeline (5 dlclkp_2): s_r (E1|Y1), dl_r (E2), dlp_r (E3), cand_r (E4), wd_r (row compute)
// 70 ICGs. Simulation model: sky130_icg_models.v; synthesis: icg_blackbox.v (Liberty cell, never flattened).
`default_nettype none
module dn_head_tile_cg (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire          op_seq,      // 1: sequence start (reset head context), 0: one head-step
    input  wire [55:0]   ki,          // 8 x 7-bit distinct key row indices
    input  wire [7:0]    ks_neg,      // key signs (1 = -1)
    input  wire [55:0]   qi,          // 8 x 7-bit distinct query row indices
    input  wire [7:0]    qs_neg,
    input  wire [4:0]    di,          // decay level (16 = no decay)
    input  wire [3:0]    bj,          // beta exponent (bj >= 5 -> read-only step)
    output wire          in_ready,
    input  wire [159:0]  in_data,     // v beat: 8 x 20-bit signed Q16
    output reg           out_valid,
    output reg  [383:0]  out_data,    // y beat: 8 x 48-bit signed Q16
    output wire          busy,
    output reg           done,
    output wire [3:0]    mem_cen,
    output wire          mem_we,
    output wire [10:0]   mem_addr,
    output wire [127:0]  mem_wdata,
    input  wire [127:0]  mem_rdata,
    output wire [127:0]  valid_o,
    output wire [31:0]   lam_o,
    output wire [14:0]   bh_o
);
`include "dn_v2_consts.svh"

    localparam logic signed [31:0] CANON = 32'sd262144;  // e0 << 16
    localparam logic signed [32:0] I32MAX = 33'sh07fffffff;
    localparam logic signed [32:0] I32MIN = -33'sh080000000;

    typedef enum logic [4:0] {S_IDLE, S_PRE1, S_PRE2, S_QR0, S_LOADV, S_P1, S_P1W, S_ERR, S_DEC, S_P2K, S_P2Q,
                              S_P2QW, S_FUS, S_FUSL, S_QR, S_QRW, S_YOUT} st_t;
    st_t st;

    // ------------------------------------------------------------------ helpers
    function automatic logic signed [51:0] rsh52(input logic signed [51:0] x, input logic [6:0] k);
        logic signed [51:0] t;
        if (k == 7'd0) return x;
        t = x >>> (k - 7'd1);
        return (t >>> 1) + $signed({51'd0, t[0]});          // round-half-up: floor(x / 2^k) + bit_{k-1}(x)
    endfunction

    // Cfg.scale: z = sum_j s_j (x << (20 - p_j)); k = sh - 20; k >= 0: z << min(k,40) else rs(z, min(-k,62))
    function automatic logic signed [51:0] csd_scale(input logic signed [27:0] x, input logic [3:0] fb,
                                                    input logic signed [17:0] k, input logic inv);
        logic signed [51:0] z, t, xe;
        logic [1:0] sg;
        logic [4:0] sh;
        z = '0;
        xe = {{24{x[27]}}, x};
        for (int j = 0; j < 3; j++) begin
            sg = csd_sgn(inv, fb, 2'(j));
            sh = csd_sh(inv, fb, 2'(j));
            t = xe <<< sh;
            if (sg == 2'b01) z = z + t;
            else if (sg == 2'b11) z = z - t;
        end
        if (!k[17]) return z <<< ((k > 18'sd40) ? 6'd40 : k[5:0]);
        return rsh52(z, (k < -18'sd62) ? 7'd62 : 7'(-k));
    endfunction

    function automatic logic [5:0] nbits_over(input logic [47:0] m);  // #{i < 48 : m > LIM << i}
        logic [5:0] n;
        n = '0;
        for (int i = 0; i < 48; i++) if ({16'd0, m} > (64'd16384 << i)) n = n + 6'd1;
        return n;
    endfunction

    function automatic logic signed [31:0] sat32(input logic signed [32:0] x);
        if (x > I32MAX) return 32'sh7fffffff;
        if (x < I32MIN) return -32'sh7fffffff - 32'sd1;
        return x[31:0];
    endfunction

    function automatic logic [6:0] slot7(input logic [55:0] v, input int j);
        logic [6:0] r;
        r = '0;
        for (int t = 0; t < 8; t++) if (j == t) r = v[t*7 +: 7];
        return r;
    endfunction
    function automatic logic [2:0] lowest8(input logic [7:0] m);
        logic [2:0] r;
        r = '0;
        for (int j = 7; j >= 0; j--) if (m[j]) r = 3'(j);
        return r;
    endfunction
    function automatic logic [6:0] lowest128(input logic [127:0] m);
        logic [6:0] r;
        r = '0;
        for (int j = 127; j >= 0; j--) if (m[j]) r = 7'(j);
        return r;
    endfunction

    // ------------------------------------------------------------------ head context
    reg  signed [31:0] lam;      // saturating signed Q.16 log2 scale
    reg         [14:0] bh;       // tracked bound B_h <= 2^14
    reg        [127:0] valid;    // per-row valid bits (lazy zero)
    wire signed [51:0] lq52 = rsh52({{20{lam[31]}}, lam}, 7'd12);   // ef: lq = rs(lambda, LF - lb)
    wire signed [16:0] e = lq52[20:4];
    wire        [3:0]  f = lq52[3:0];
    wire signed [17:0] e18 = {e[16], e};
    wire signed [17:0] k_fwd = e18 - 18'sd23;    // (e - m) - PP, m = log2 K = 3
    wire signed [17:0] k_inv = -e18 - 18'sd20;   // (-e) - PP
    wire signed [17:0] ne = -e18;
    wire dead = (bh != 15'd0) && ((ne >= 18'sd17) ||
                ((ne >= 18'sd0) && ({1'b0, bh, 2'b00} <= (18'd1 << ne[4:0]))));

    // ------------------------------------------------------------------ arithmetic scratch (priced in the ledger)
    // T1-B: per-beat banks are flops inside g_beat (one gated clock per beat); these are wire views, so Yosys
    // infers no multi-clock $mem (a $mem with 16 write clocks is left unmapped by memory_map)
    wire signed [19:0] vreg [0:127];   // v (Q16)
    wire signed [19:0] acc  [0:127];   // pass-1 v_old accumulator, reused as yacc after ERR
    wire signed [15:0] cmin [0:127];   // per-column extrema of s_i * old_i (2 x 128 x 16 b = 512 B)
    wire signed [15:0] cmax [0:127];
    wire signed [39:0] dlp  [0:127];   // delta'
    reg signed [27:0] dl_r [0:7];
    reg signed [47:0] s_r  [0:7];    // forward-scaled value (ERR stage 1 / YOUT stage 1)
    reg signed [39:0] dlp_r [0:7];
    reg        [47:0] cand_r [0:7];
    reg        [127:0] wd_r;         // registered RMW write data
    reg        [4:0]  pc;            // ERR / YOUT pipeline counter

    reg [3:0]   beat;
    reg [7:0]   smask;               // slot work mask (P1 / P2K / P2Q / QR)
    reg [127:0] rmask;               // row work mask (FUS)
    reg         first_row, have_valid, any_inv, act_r;
    reg [47:0]  candmax;
    reg [5:0]   sh_r;
    reg [14:0]  bmax;
    reg [5:0]   cc;                  // row-engine cycle counter
    reg         row_rmw;             // current row is valid (read-modify-write) vs write-only
    reg [6:0]   cur_row;
    reg         cur_kin, cur_kneg, cur_qin, cur_qneg;

    // read-tag pipeline: request (comb) -> t1 (rdata valid) -> t2 (r_cap valid, processed)
    localparam logic [1:0] K_NONE = 2'd0, K_P1 = 2'd1, K_Y = 2'd2;
    reg [1:0]   t1_k, t2_k;
    reg [3:0]   t1_b, t2_b;
    reg         t1_neg, t2_neg, t1_first, t2_first;
    reg [127:0] r_cap;
    reg         t1_rd;

    // ------------------------------------------------------------------ key / query membership
    wire [127:0] kmask_w;
    wire [7:0]   kval_slots, qval_nk, qval_all;
    genvar g;
    generate
        for (g = 0; g < 128; g++) begin : g_km
            assign kmask_w[g] = (slot7(ki, 0) == g) | (slot7(ki, 1) == g) | (slot7(ki, 2) == g) | (slot7(ki, 3) == g) |
                                (slot7(ki, 4) == g) | (slot7(ki, 5) == g) | (slot7(ki, 6) == g) | (slot7(ki, 7) == g);
        end
        for (g = 0; g < 8; g++) begin : g_sl
            assign kval_slots[g] = valid[slot7(ki, g)];
            assign qval_all[g]   = valid[slot7(qi, g)];
            assign qval_nk[g]    = valid[slot7(qi, g)] & ~kmask_w[slot7(qi, g)];
        end
    endgenerate

    wire [2:0]   js  = lowest8(smask);
    wire [7:0]   sm2 = smask & ~(8'd1 << js);
    wire [127:0] rm2 = rmask & ~(128'd1 << cur_row);
    wire [127:0] fus_set = valid | kmask_w;
    logic [6:0] look_row;
    logic       lk_kin, lk_kneg, lk_qin, lk_qneg;
    always_comb begin
        case (st)
            S_DEC:   look_row = (candmax <= 48'd16384) ? slot7(ki, 0) : lowest128(fus_set);
            S_P2K:   look_row = slot7(ki, 32'(lowest8(sm2)));
            default: look_row = lowest128(rm2);
        endcase
        lk_kin = 1'b0; lk_kneg = 1'b0; lk_qin = 1'b0; lk_qneg = 1'b0;
        for (int j = 0; j < 8; j++) begin
            if (slot7(ki, j) == look_row) begin lk_kin = 1'b1; lk_kneg = ks_neg[j]; end
            if (slot7(qi, j) == look_row) begin lk_qin = 1'b1; lk_qneg = qs_neg[j]; end
        end
    end

    // ------------------------------------------------------------------ row-engine write datapath (P2K / FUS)
    wire        rowst    = (st == S_P2K || st == S_FUS);
    wire        row_last = row_rmw ? (cc == 6'd35) : (cc == 6'd16);
    wire        rw_rd = rowst && row_rmw && !cc[0] && (cc < 6'd32);
    wire        rw_cp = rowst && (row_rmw ? (cc[0] && cc >= 6'd3 && cc <= 6'd33) : (cc < 6'd16));   // compute
    wire        rw_wr = rowst && (row_rmw ? (cc[0] && cc >= 6'd5) : (cc >= 6'd1));                  // write
    wire [3:0]  cbeat = row_rmw ? 4'((cc - 6'd3) >> 1) : cc[3:0];
    wire [3:0]  wbeat = row_rmw ? 4'((cc - 6'd5) >> 1) : 4'(cc - 6'd1);
    logic signed [15:0] new_l [0:7];
    logic [127:0] cp_data;
    always_comb begin
        for (int l = 0; l < 8; l++) begin
            logic signed [40:0] r;
            logic signed [51:0] rr;
            logic signed [15:0] old;
            old = row_rmw ? $signed(r_cap[l*16 +: 16]) : 16'sd0;
            r = 41'(old);
            if (cur_kin) r = cur_kneg ? r - 41'(dlp[{cbeat, 3'(l)}]) : r + 41'(dlp[{cbeat, 3'(l)}]);
            rr = rsh52(52'(r), (st == S_FUS) ? {1'b0, sh_r} : 7'd0);
            new_l[l] = rr[15:0];
            cp_data[l*16 +: 16] = new_l[l];
        end
    end
    wire gclk_wd;
    sky130_fd_sc_hd__dlclkp_2 icg_wd (.CLK(clk), .GATE(rw_cp), .GCLK(gclk_wd));
    always_ff @(posedge gclk_wd) if (rw_cp) wd_r <= cp_data;
    // FUS bound: max |new| over the 8 lanes, computed one cycle later from the registered write data (pairwise tree)
    reg wd_fus;
    logic [14:0] wabs_max;
    always_comb begin
        logic [14:0] a [0:7];
        logic [14:0] m4 [0:3];
        logic [14:0] m2 [0:1];
        for (int l = 0; l < 8; l++) a[l] = wd_r[l*16 + 15] ? 15'(-$signed(wd_r[l*16 +: 16])) : wd_r[l*16 +: 15];
        for (int i = 0; i < 4; i++) m4[i] = (a[2*i] > a[2*i+1]) ? a[2*i] : a[2*i+1];
        for (int i = 0; i < 2; i++) m2[i] = (m4[2*i] > m4[2*i+1]) ? m4[2*i] : m4[2*i+1];
        wabs_max = (m2[0] > m2[1]) ? m2[0] : m2[1];
    end

    // ------------------------------------------------------------------ SRAM request (combinational)
    logic        rd_en;
    logic [10:0] rd_addr;
    logic [1:0]  rq_k;
    logic        rq_neg;
    always_comb begin
        rd_en = 1'b0; rd_addr = '0; rq_k = K_NONE; rq_neg = 1'b0;
        case (st)
            S_P1: if (smask != 8'd0) begin
                rd_en = 1'b1; rd_addr = {slot7(ki, 32'(js)), beat}; rq_k = K_P1; rq_neg = ks_neg[js];
            end
            S_P2Q, S_QR: if (smask != 8'd0) begin
                rd_en = 1'b1; rd_addr = {slot7(qi, 32'(js)), beat}; rq_k = K_Y; rq_neg = qs_neg[js];
            end
            S_P2K, S_FUS: if (rw_rd) begin rd_en = 1'b1; rd_addr = {cur_row, cc[4:1]}; end
            default: ;
        endcase
    end
    assign mem_cen   = (rd_en | rw_wr) ? 4'hF : 4'h0;
    assign mem_we    = rw_wr;
    assign mem_addr  = rw_wr ? {cur_row, wbeat} : rd_addr;
    assign mem_wdata = rw_wr ? wd_r : 128'd0;

    // ------------------------------------------------------------------ ERR / YOUT pipelines
    // E1 (pc 0..15): s = scale(acc[b]); acc[b] <- 0     Y1 (pc 0..15): s = scale(yacc[b])
    // E2 (pc 1..16): dl = rs(v - s, bj)                  Y2 (pc 1..16): out_data <= s
    // E3 (pc 2..17): dlp = scale_inv(dl) -> dlp[b]
    // E4 (pc 3..18): cand_l = max(|cmin'+dlp|, |cmax'+dlp|)
    // E5 (pc 4..19): candmax = max(candmax, max_l cand_l)
    wire [3:0] b1 = pc[3:0], b2 = 4'(pc - 5'd1), b3 = 4'(pc - 5'd2), b4 = 4'(pc - 5'd3);
    wire e1 = (st == S_ERR) && pc <= 5'd15, e2 = (st == S_ERR) && pc >= 5'd1 && pc <= 5'd16;
    wire e3 = (st == S_ERR) && pc >= 5'd2 && pc <= 5'd17, e4 = (st == S_ERR) && pc >= 5'd3 && pc <= 5'd18;
    wire e5 = (st == S_ERR) && pc >= 5'd4 && pc <= 5'd19;
    wire y1 = (st == S_YOUT) && pc <= 5'd15, y2 = (st == S_YOUT) && pc >= 5'd1;
    logic signed [47:0] fsc [0:7];
    logic signed [27:0] dl_n [0:7];
    always_comb for (int l = 0; l < 8; l++) begin
        logic signed [51:0] s52, err, d;
        s52 = csd_scale(28'(acc[{b1, 3'(l)}]), f, k_fwd, 1'b0);
        fsc[l] = s52[47:0];
        err = 52'(vreg[{b2, 3'(l)}]) - 52'(s_r[l]);
        d = rsh52(err, {3'd0, bj});
        dl_n[l] = d[27:0];
    end
    logic signed [39:0] dlp_n [0:7];
    logic [47:0] cand_l [0:7];
    logic [47:0] cand_n;
    always_comb begin
        cand_n = '0;
        for (int l = 0; l < 8; l++) begin
            logic signed [51:0] d52;
            logic signed [47:0] lo, hi, cmn, cmx;
            logic [47:0] alo, ahi;
            d52 = csd_scale(dl_r[l], f, k_inv, 1'b1);
            dlp_n[l] = d52[39:0];
            // invalid K rows contribute logical 0 to the extrema; no valid K row at all -> extrema = 0
            cmn = 48'(cmin[{b4, 3'(l)}]);
            cmx = 48'(cmax[{b4, 3'(l)}]);
            if (!have_valid) begin cmn = '0; cmx = '0; end
            else if (any_inv) begin
                if (cmn > 48'sd0) cmn = '0;
                if (cmx < 48'sd0) cmx = '0;
            end
            lo = cmn + 48'(dlp_r[l]);
            hi = cmx + 48'(dlp_r[l]);
            alo = lo[47] ? 48'(-lo) : 48'(lo);
            ahi = hi[47] ? 48'(-hi) : 48'(hi);
            cand_l[l] = (alo > ahi) ? alo : ahi;
        end
        // M10b-route-v2: balanced 3-level max tree over the 8 registered lane candidates (was a serial 8-deep chain);
        // same value as the serial max (ties are value-identical), no latency change
        begin
            logic [47:0] m01, m23, m45, m67, m03, m47;
            m01 = (cand_r[0] > cand_r[1]) ? cand_r[0] : cand_r[1];
            m23 = (cand_r[2] > cand_r[3]) ? cand_r[2] : cand_r[3];
            m45 = (cand_r[4] > cand_r[5]) ? cand_r[4] : cand_r[5];
            m67 = (cand_r[6] > cand_r[7]) ? cand_r[6] : cand_r[7];
            m03 = (m01 > m23) ? m01 : m23;
            m47 = (m45 > m67) ? m45 : m67;
            cand_n = (m03 > m47) ? m03 : m47;
        end
    end
    wire gclk_s, gclk_dl, gclk_dlp, gclk_cand;
    sky130_fd_sc_hd__dlclkp_2 icg_s    (.CLK(clk), .GATE(e1 || y1), .GCLK(gclk_s));
    sky130_fd_sc_hd__dlclkp_2 icg_dl   (.CLK(clk), .GATE(e2),       .GCLK(gclk_dl));
    sky130_fd_sc_hd__dlclkp_2 icg_dlp  (.CLK(clk), .GATE(e3),       .GCLK(gclk_dlp));
    sky130_fd_sc_hd__dlclkp_2 icg_cand (.CLK(clk), .GATE(e4),       .GCLK(gclk_cand));
    always_ff @(posedge gclk_s)    for (int l = 0; l < 8; l++) if (e1 || y1) s_r[l] <= fsc[l];
    always_ff @(posedge gclk_dl)   for (int l = 0; l < 8; l++) if (e2) dl_r[l] <= dl_n[l];
    always_ff @(posedge gclk_dlp)  for (int l = 0; l < 8; l++) if (e3) dlp_r[l] <= dlp_n[l];
    always_ff @(posedge gclk_cand) for (int l = 0; l < 8; l++) if (e4) cand_r[l] <= cand_l[l];

    // ------------------------------------------------------------------ per-column register writes
    // acc port: one beat (8 columns) per cycle
    logic        acc_we, acc_clr;
    logic [3:0]  acc_wb;
    logic signed [19:0] acc_wv [0:7];
    logic        cm_we, ld_we, dlp_we;
    logic signed [15:0] x_l [0:7];
    always_comb begin
        acc_we = 1'b0; acc_clr = (st == S_PRE1); acc_wb = t2_b;
        cm_we = (t2_k == K_P1);
        ld_we = (st == S_LOADV);
        dlp_we = e3;
        for (int l = 0; l < 8; l++) begin
            logic signed [15:0] row;
            row = $signed(r_cap[l*16 +: 16]);
            x_l[l] = t2_neg ? -row : row;
            acc_wv[l] = acc[{t2_b, 3'(l)}] + 20'(x_l[l]);
        end
        if (t2_k != K_NONE) acc_we = 1'b1;
        else if (e1) begin
            acc_we = 1'b1; acc_wb = b1;
            for (int l = 0; l < 8; l++) acc_wv[l] = '0;
        end else if (rw_cp && cur_qin) begin
            acc_we = 1'b1; acc_wb = cbeat;
            for (int l = 0; l < 8; l++)
                acc_wv[l] = acc[{cbeat, 3'(l)}] + (cur_qneg ? -20'(new_l[l]) : 20'(new_l[l]));
        end
    end
    // T1-B: one ICG per (bank, beat); the 8 columns of beat B share it. GATE == the column write condition.
    genvar gb, gl;
    generate for (gb = 0; gb < 16; gb++) begin : g_beat
        localparam logic [3:0] B = 4'(gb);
        wire en_v   = ld_we && beat == B;
        wire en_acc = acc_clr || (acc_we && acc_wb == B);
        wire en_cm  = cm_we && t2_b == B;
        wire en_dlp = dlp_we && b3 == B;
        wire gk_v, gk_acc, gk_cm, gk_dlp;
        sky130_fd_sc_hd__dlclkp_2 icg_v   (.CLK(clk), .GATE(en_v),   .GCLK(gk_v));
        sky130_fd_sc_hd__dlclkp_2 icg_acc (.CLK(clk), .GATE(en_acc), .GCLK(gk_acc));
        sky130_fd_sc_hd__dlclkp_2 icg_cm  (.CLK(clk), .GATE(en_cm),  .GCLK(gk_cm));
        sky130_fd_sc_hd__dlclkp_2 icg_dlp (.CLK(clk), .GATE(en_dlp), .GCLK(gk_dlp));
        for (gl = 0; gl < 8; gl++) begin : g_col
            localparam int L = gl;
            localparam int G = gb * 8 + gl;
            reg signed [19:0] v_q, a_q;
            reg signed [15:0] mn_q, mx_q;
            reg signed [39:0] d_q;
            assign vreg[G] = v_q; assign acc[G] = a_q; assign cmin[G] = mn_q; assign cmax[G] = mx_q; assign dlp[G] = d_q;
            always_ff @(posedge gk_v) if (ld_we && beat == B) v_q <= $signed(in_data[L*20 +: 20]);
            always_ff @(posedge gk_acc) begin
                if (acc_clr) a_q <= '0;
                else if (acc_we && acc_wb == B) a_q <= acc_wv[L];
            end
            always_ff @(posedge gk_cm) if (cm_we && t2_b == B) begin
                mn_q <= (t2_first || x_l[L] < mn_q) ? x_l[L] : mn_q;
                mx_q <= (t2_first || x_l[L] > mx_q) ? x_l[L] : mx_q;
            end
            always_ff @(posedge gk_dlp) if (dlp_we && b3 == B) d_q <= dlp_n[L];
        end
    end endgenerate

    // ------------------------------------------------------------------ outputs
    assign in_ready = (st == S_LOADV);
    assign busy     = (st != S_IDLE);
    assign valid_o  = valid;
    assign lam_o    = lam;
    assign bh_o     = bh;
    wire pipe_empty = (t1_k == K_NONE) && (t2_k == K_NONE);

    // T1-B root idle gate: in S_IDLE with no start, done/out_valid low and the read pipe empty, every control register
    // below is stationary (t1_b/t2_b/t1_first/t2_first only follow beat/first_row, and are read solely when t2_k != NONE).
    wire root_en = start | busy | done | out_valid | t1_rd | !pipe_empty | wd_fus;
    wire gclk_root;
    sky130_fd_sc_hd__dlclkp_4 icg_root (.CLK(clk), .GATE(root_en), .GCLK(gclk_root));

    // ------------------------------------------------------------------ control
    always_ff @(posedge gclk_root or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; done <= 1'b0; out_valid <= 1'b0; out_data <= '0;
            lam <= CANON; bh <= '0; valid <= '0;
            t1_k <= K_NONE; t2_k <= K_NONE; t1_b <= '0; t2_b <= '0; t1_neg <= 1'b0; t2_neg <= 1'b0;
            t1_first <= 1'b0; t2_first <= 1'b0; r_cap <= '0; t1_rd <= 1'b0; pc <= '0; wd_fus <= 1'b0;
            beat <= '0; smask <= '0; rmask <= '0; cc <= '0; row_rmw <= 1'b0; cur_row <= '0;
            cur_kin <= 1'b0; cur_kneg <= 1'b0; cur_qin <= 1'b0; cur_qneg <= 1'b0;
            first_row <= 1'b0; have_valid <= 1'b0; any_inv <= 1'b0; act_r <= 1'b0;
            candmax <= '0; sh_r <= '0; bmax <= '0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            t1_k <= rd_en ? rq_k : K_NONE; t1_b <= beat; t1_neg <= rq_neg; t1_first <= first_row;
            t2_k <= t1_k; t2_b <= t1_b; t2_neg <= t1_neg; t2_first <= t1_first;
            t1_rd <= rd_en;
            wd_fus <= (st == S_FUS) && rw_cp;
            if (wd_fus && wabs_max > bmax) bmax <= wabs_max;
            if (t1_rd) r_cap <= mem_rdata;
            case (st)
                S_IDLE: if (start) begin
                    if (op_seq) begin valid <= '0; bh <= '0; lam <= CANON; done <= 1'b1; end
                    else st <= S_PRE1;
                end
                S_PRE1: begin
                    if (bh == 15'd0) begin lam <= CANON; valid <= '0; end
                    else lam <= sat32(33'(lam) + 33'(log2a(di)));
                    act_r <= (bj < 4'd5);
                    st <= S_PRE2;
                end
                S_PRE2: begin
                    if (dead) begin bh <= '0; lam <= CANON; valid <= '0; end
                    beat <= '0;
                    st <= act_r ? S_LOADV : S_QR0;
                end
                S_QR0: begin smask <= qval_all; st <= S_QR; end
                S_LOADV: begin
                    beat <= beat + 4'd1;
                    if (beat == 4'd15) begin
                        st <= S_P1; smask <= kval_slots; first_row <= 1'b1;
                        have_valid <= |kval_slots; any_inv <= ~&kval_slots;
                    end
                end
                S_P1: if (smask != 8'd0) begin
                    beat <= beat + 4'd1;
                    if (beat == 4'd15) begin smask[js] <= 1'b0; first_row <= 1'b0; end
                end else st <= S_P1W;
                S_P1W: if (pipe_empty) begin st <= S_ERR; pc <= '0; candmax <= '0; end
                S_ERR: begin
                    pc <= pc + 5'd1;
                    if (e5 && cand_n > candmax) candmax <= cand_n;
                    if (pc == 5'd19) st <= S_DEC;
                end
                S_DEC: begin
                    sh_r <= nbits_over(candmax) + 6'd6;
                    bmax <= '0; cc <= '0;
                    cur_row <= look_row; row_rmw <= valid[look_row];
                    cur_kin <= lk_kin; cur_kneg <= lk_kneg; cur_qin <= lk_qin; cur_qneg <= lk_qneg;
                    if (candmax <= 48'd16384) begin st <= S_P2K; smask <= 8'hFF; end
                    else begin st <= S_FUS; rmask <= fus_set; end
                end
                S_P2K, S_FUS: begin
                    cc <= cc + 6'd1;
        
                    if (row_last) begin
                        valid[cur_row] <= 1'b1;
                        cc <= '0;
                        cur_row <= look_row; row_rmw <= valid[look_row];
                        cur_kin <= lk_kin; cur_kneg <= lk_kneg; cur_qin <= lk_qin; cur_qneg <= lk_qneg;
                        if (st == S_P2K) begin
                            smask <= sm2;
                            if (sm2 == 8'd0) begin st <= S_P2Q; smask <= qval_nk; beat <= '0; end
                        end else begin
                            rmask <= rm2;
                            if (rm2 == '0) st <= S_FUSL;
                        end
                    end
                end
                S_P2Q, S_QR: if (smask != 8'd0) begin
                    beat <= beat + 4'd1;
                    if (beat == 4'd15) smask[js] <= 1'b0;
                end else st <= (st == S_P2Q) ? S_P2QW : S_QRW;
                S_P2QW, S_QRW: if (pipe_empty) begin
                    if (st == S_P2QW && candmax[14:0] > bh) bh <= candmax[14:0];
                    st <= S_YOUT; pc <= '0;
                end
                S_FUSL: begin
                    lam <= sat32(33'(lam) + {11'd0, sh_r, 16'd0});
                    bh <= bmax;
                    st <= S_YOUT; pc <= '0;
                end
                S_YOUT: begin
                    if (y2) begin
                        for (int l = 0; l < 8; l++) out_data[l*48 +: 48] <= s_r[l];
                        out_valid <= 1'b1;
                    end
                    pc <= pc + 5'd1;
                    if (pc == 5'd16) begin st <= S_IDLE; done <= 1'b1; end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    // simulation-only finite-width audit: any truncation of a wide intermediate prints M10B_OVF (must be 0)
    always_ff @(posedge clk) begin
        for (int l = 0; l < 8; l++) begin
            logic signed [51:0] s52, err, d, d52;
            logic signed [40:0] r;
            logic signed [51:0] rr;
            logic signed [31:0] sacc;
            if (e1 || y1) begin
                s52 = csd_scale(28'(acc[{b1, 3'(l)}]), f, k_fwd, 1'b0);
                if (s52 != 52'(fsc[l])) $display("M10B_OVF dn fwd-scale lane %0d", l);
                if (k_fwd > 18'sd0) $display("M10B_OVF dn fwd left-shift k=%0d", k_fwd);
            end
            if (e2) begin
                err = 52'(vreg[{b2, 3'(l)}]) - 52'(s_r[l]);
                d = rsh52(err, {3'd0, bj});
                if (d != 52'(dl_n[l])) $display("M10B_OVF dn dl lane %0d", l);
            end
            if (e3) begin
                d52 = csd_scale(dl_r[l], f, k_inv, 1'b1);
                if (d52 != 52'(dlp_n[l])) $display("M10B_OVF dn dlp lane %0d", l);
            end
            if (rw_cp) begin
                r = 41'(row_rmw ? $signed(r_cap[l*16 +: 16]) : 16'sd0);
                if (cur_kin) r = cur_kneg ? r - 41'(dlp[{cbeat, 3'(l)}]) : r + 41'(dlp[{cbeat, 3'(l)}]);
                rr = rsh52(52'(r), (st == S_FUS) ? {1'b0, sh_r} : 7'd0);
                if (rr > 52'sd16384 || rr < -52'sd16384) $display("M10B_OVF dn store lane %0d %0d", l, rr);
            end
            if (t2_k != K_NONE) begin
                sacc = 32'(acc[{t2_b, 3'(l)}]) + 32'(x_l[l]);
                if (sacc != 32'(acc_wv[l])) $display("M10B_OVF dn acc lane %0d", l);
                if ($signed(r_cap[l*16 +: 16]) == -16'sd32768) $display("M10B_OVF dn read -32768");
            end
        end
    end
`endif
endmodule
`default_nettype wire
