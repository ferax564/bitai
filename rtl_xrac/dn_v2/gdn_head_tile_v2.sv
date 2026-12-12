// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M10b-route gdn_head_tile_v2: executable deployed lookahead 16-bit block-exponent GDN head engine (gdn_la_i16),
// d_k=d_v=128, 8 x 16-bit lanes (128-bit beat = 4 x 32-bit single-port banks, 16 beats/row, 2048 beats/head).
// Bit-exact to tools/bench_m10b_preroute_qual.py::gdn_la_i16. q,k Q1.14 int16; v Q8.7 int16; alpha,beta Q0.15 with
// exact unity 32768 and exact zero; state M * 2^(E-14), |M| <= 16383, E in [-4, 40]; round-half-up everywhere.
// One SRAM pass per step: row read -> apply step t-1 pending (alpha,k,u,s,E) -> write back -> alpha_t*row for k^T, q^T;
// u = rs(beta * err, 15); y_t = shi(q^T alpha M + q^T round(k u^T), E-14); identity steps (alpha==1 && beta==0)
// leave no pending; DRAIN flushes pending; CLEAR = explicit zero-init pass (2048 write beats) + context reset.
// FROZEN FINITE WIDTHS (signed): r 16 | alpha,beta 18 | M1/M3/M4 products 35 | M2/M5 products 52 | p1 20 |
//   ku>>(14+pE) 44 | W 44 | md 17 | acck, accq, corr 44 | err 34 | beta*err 52 | u 34 | x=rs(k u,14+E) 34 |
//   bound 41 | y 48.  Any truncation prints M10B_OVF in simulation (audited: must be 0 on every trace).
// FROZEN MULTIPLIER COUNT: NMUL_PER_LANE=5 -> 40 multipliers (M1 pa*r, M2 k*u / beta*err / bound, M3 alpha*r,
//   M4 k*md, M5 q*md / q*x); NMUL_PER_LANE=1 -> 8 shared 18x34 multipliers (sensitivity tile gdn_head_tile_v2_m8).
// Schedules (beat engine, op fires at cycle n*P + offset for beat n):
//   NMUL=5  pend pass P=2: RD 0, P1 3, KU 4, WR 5, MD 6, MK/MQ 7 | no-pend P=1: RD 0, MD 2, MK/MQ 3
//           drain P=2: RD 0, P1 3, KU 4, WR 5 | u P=1: UE 0, UB 1 | corr P=1: CK 0, CQ 1, CA 2
//   Every op fires one cycle AFTER its counter value (exec counters ph_d/nb_d); the wide row/column operand muxes
//   (pending/current k row, q row, u columns, accumulator read values) are registered from the live counters one
//   cycle early (operand prefetch), so multiplier inputs come straight from flops. One bubble cycle per engine pass.
//   NMUL=1  pend pass P=5: RD 0, P1 2, KU 3, WR 4, MD 5, MK 6, MQ 9 | no-pend P=3: RD 0, MD 2, MK 3, MQ 4
//           drain P=5: RD 0, P1 2, KU 3, WR 4 | u P=1: UE 0, UB 1 | corr P=2: CK 0, CQ 1, CA 2
// M10b-route-v2 timing (NMUL=1 only; schedule, latency and arithmetic unchanged): the shared-multiplier operand
//   selects are registered one cycle early from the live counters, and the KU product is registered raw with its
//   rs(., 14+pE) evaluated in the WR cycle that always follows KU (v1 path nb_d->decode->mux->mul->rs52->ku_r: -1.56 ns).
`default_nettype none
module gdn_head_tile_v2 #(parameter int NMUL_PER_LANE = 5) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [1:0]    op,          // 0: head-step, 1: CLEAR (zero-init + reset context), 2: DRAIN
    input  wire [16:0]   a_in,        // alpha Q0.15, 0..32768
    input  wire [16:0]   b_in,        // beta  Q0.15, 0..32768
    output wire          in_ready,
    input  wire [127:0]  in_data,     // q (16 beats), k (16 beats), v (16 beats): 8 x int16
    output reg           out_valid,
    output reg  [383:0]  out_data,    // y beat: 8 x 48-bit signed Q.14
    output wire          busy,
    output reg           done,
    output wire [3:0]    mem_cen,
    output wire          mem_we,
    output wire [10:0]   mem_addr,
    output wire [127:0]  mem_wdata,
    input  wire [127:0]  mem_rdata,
    output wire [6:0]    e_o,
    output wire          pend_o,
    output wire [16:0]   pa_o,
    output wire [6:0]    ps_o,
    output wire [6:0]    pe_o,
    output wire          pbnz_o,
    input  wire [6:0]    dbg_row,
    input  wire [3:0]    dbg_beat,
    output wire [15:0]   dbg_pk,
    output wire [271:0]  dbg_pu       // 8 x 34
);
    localparam bit M5 = (NMUL_PER_LANE == 5);
    localparam logic signed [43:0] LIMM1 = 44'sd16383;

    // ------------------------------------------------------------------ helpers
    function automatic logic signed [51:0] rs52(input logic signed [51:0] x, input logic [6:0] k);
        logic signed [51:0] t;
        if (k == 7'd0) return x;
        t = x >>> (k - 7'd1);
        return (t >>> 1) + $signed({51'd0, t[0]});
    endfunction
    function automatic logic signed [19:0] rs15(input logic signed [34:0] x);  // rs(x, 15), x 35-bit
        logic signed [34:0] t;
        t = x >>> 14;
        return 20'((t >>> 1) + $signed({34'd0, t[0]}));
    endfunction
    // shi(x, n) = x * 2^n (n >= 0) or rs(x, -n)
    function automatic logic signed [51:0] shi52(input logic signed [51:0] x, input logic signed [7:0] n);
        if (!n[7]) return x <<< n[5:0];
        return rs52(x, 7'(-n));
    endfunction

    typedef enum logic [4:0] {S_IDLE, S_LOAD, S_PASS, S_UC, S_BND0, S_BND0B, S_BND1, S_BND2, S_BND3, S_CORR, S_YOUT, S_FIN,
                              S_CLEAR, S_DRAIN} st_t;
    st_t st;
    localparam logic [2:0] MD_PEND = 3'd0, MD_NOP = 3'd1, MD_DRN = 3'd2, MD_UC = 3'd3, MD_CORR = 3'd4;

    // ------------------------------------------------------------------ context
    reg signed [6:0]  E;
    reg               pend, P;          // P: bank index holding the pending k/u
    reg        [16:0] pa;
    reg signed [6:0]  ps, pE;
    reg               pbnz;
    reg        [16:0] a_r, b_r;
    reg signed [6:0]  s_r;
    reg        [14:0] mxd;               // max |alpha * row| over the pass
    reg        [14:0] mk;                // max |k|
    reg        [33:0] mu;                // max |u|
    reg        [33:0] ubm_r;
    reg        [14:0] mdm_r;
    reg               ubm_v, mdm_v;
    reg signed [51:0] bprod_r;
    reg signed [40:0] bound_r;
    wire ident = (a_r == 17'd32768) && (b_r == 17'd0);
    wire [6:0] sh_kE = 7'(8'sd14 + 8'(E));     // 14 + E  in [10, 54]
    wire [6:0] sh_kpE = 7'(8'sd14 + 8'(pE));   // 14 + pE
    wire signed [7:0] n_Em14 = 8'(E) - 8'sd14; // E - 14

    // ------------------------------------------------------------------ arithmetic scratch (priced in the ledger)
    reg signed [15:0] qreg [0:127];
    reg signed [15:0] vreg [0:127];
    reg signed [15:0] kb0  [0:127];
    reg signed [15:0] kb1  [0:127];
    reg signed [33:0] ub0  [0:127];
    reg signed [33:0] ub1  [0:127];
    reg signed [43:0] acck [0:127];   // k^T alpha M accumulator, reused as corr accumulator
    reg signed [43:0] accq [0:127];

    // ------------------------------------------------------------------ beat engine
    reg [2:0]  mode;
    reg [2:0]  ph;
    reg [11:0] nb;
    reg [5:0]  lb;          // LOAD / YOUT beat
    reg [10:0] clr_a;
    wire [11:0] NBEATS = (mode == MD_UC) ? 12'd16 : 12'd2048;
    logic [2:0] Pp;
    logic [1:0] qmax;
    // op offsets as (q, r): fires at ph == r for beat nb - q
    typedef logic [5:0] off_t;  // {en, q[1:0], r[2:0]}
    off_t oRD, oP1, oKU, oWR, oMD, oMK, oMQ, oUE, oUB, oCK, oCQ, oCA;
    always_comb begin
        oRD = '0; oP1 = '0; oKU = '0; oWR = '0; oMD = '0; oMK = '0; oMQ = '0; oUE = '0; oUB = '0;
        oCK = '0; oCQ = '0; oCA = '0;
        Pp = 3'd1; qmax = 2'd0;
        if (M5) case (mode)
            MD_PEND: begin Pp = 3'd2; qmax = 2'd3; oRD = {1'b1, 2'd0, 3'd0}; oP1 = {1'b1, 2'd1, 3'd1}; oKU = {1'b1, 2'd2, 3'd0};
                           oWR = {1'b1, 2'd2, 3'd1}; oMD = {1'b1, 2'd3, 3'd0}; oMK = {1'b1, 2'd3, 3'd1}; oMQ = {1'b1, 2'd3, 3'd1}; end
            MD_NOP:  begin Pp = 3'd1; qmax = 2'd3; oRD = {1'b1, 2'd0, 3'd0}; oMD = {1'b1, 2'd2, 3'd0}; oMK = {1'b1, 2'd3, 3'd0};
                           oMQ = {1'b1, 2'd3, 3'd0}; end
            MD_DRN:  begin Pp = 3'd2; qmax = 2'd2; oRD = {1'b1, 2'd0, 3'd0}; oP1 = {1'b1, 2'd1, 3'd1}; oKU = {1'b1, 2'd2, 3'd0};
                           oWR = {1'b1, 2'd2, 3'd1}; end
            MD_UC:   begin Pp = 3'd1; qmax = 2'd1; oUE = {1'b1, 2'd0, 3'd0}; oUB = {1'b1, 2'd1, 3'd0}; end
            default: begin Pp = 3'd1; qmax = 2'd2; oCK = {1'b1, 2'd0, 3'd0}; oCQ = {1'b1, 2'd1, 3'd0}; oCA = {1'b1, 2'd2, 3'd0}; end
        endcase
        else case (mode)
            MD_PEND: begin Pp = 3'd5; qmax = 2'd1; oRD = {1'b1, 2'd0, 3'd0}; oP1 = {1'b1, 2'd0, 3'd2}; oKU = {1'b1, 2'd0, 3'd3};
                           oWR = {1'b1, 2'd0, 3'd4}; oMD = {1'b1, 2'd1, 3'd0}; oMK = {1'b1, 2'd1, 3'd1}; oMQ = {1'b1, 2'd1, 3'd4}; end
            MD_NOP:  begin Pp = 3'd3; qmax = 2'd1; oRD = {1'b1, 2'd0, 3'd0}; oMD = {1'b1, 2'd0, 3'd2}; oMK = {1'b1, 2'd1, 3'd0};
                           oMQ = {1'b1, 2'd1, 3'd1}; end
            MD_DRN:  begin Pp = 3'd5; qmax = 2'd0; oRD = {1'b1, 2'd0, 3'd0}; oP1 = {1'b1, 2'd0, 3'd2}; oKU = {1'b1, 2'd0, 3'd3};
                           oWR = {1'b1, 2'd0, 3'd4}; end
            MD_UC:   begin Pp = 3'd1; qmax = 2'd1; oUE = {1'b1, 2'd0, 3'd0}; oUB = {1'b1, 2'd1, 3'd0}; end
            default: begin Pp = 3'd2; qmax = 2'd1; oCK = {1'b1, 2'd0, 3'd0}; oCQ = {1'b1, 2'd0, 3'd1}; oCA = {1'b1, 2'd1, 3'd0}; end
        endcase
    end
    wire eng = (st == S_PASS) || (st == S_UC) || (st == S_CORR) || (st == S_DRAIN);
    reg  [2:0]  ph_d;
    reg  [11:0] nb_d;
    reg         eng_d, elast_d;
    function automatic logic fire(input off_t o, input logic [2:0] phv, input logic [11:0] nbv, input logic [11:0] nn);
        return o[5] && (phv == o[2:0]) && (nbv >= {10'd0, o[4:3]}) && ((nbv - {10'd0, o[4:3]}) < nn);
    endfunction
    // exec (delayed counters)
    wire fRD = eng_d && fire(oRD, ph_d, nb_d, NBEATS), fP1 = eng_d && fire(oP1, ph_d, nb_d, NBEATS);
    wire fKU = eng_d && fire(oKU, ph_d, nb_d, NBEATS), fWR = eng_d && fire(oWR, ph_d, nb_d, NBEATS);
    wire fMD = eng_d && fire(oMD, ph_d, nb_d, NBEATS), fMK = eng_d && fire(oMK, ph_d, nb_d, NBEATS);
    wire fMQ = eng_d && fire(oMQ, ph_d, nb_d, NBEATS), fUE = eng_d && fire(oUE, ph_d, nb_d, NBEATS);
    wire fUB = eng_d && fire(oUB, ph_d, nb_d, NBEATS), fCK = eng_d && fire(oCK, ph_d, nb_d, NBEATS);
    wire fCQ = eng_d && fire(oCQ, ph_d, nb_d, NBEATS), fCA = eng_d && fire(oCA, ph_d, nb_d, NBEATS);
    wire [11:0] bRD = nb_d - {10'd0, oRD[4:3]}, bWR = nb_d - {10'd0, oWR[4:3]};
    wire [11:0] bMK = nb_d - {10'd0, oMK[4:3]}, bMQ = nb_d - {10'd0, oMQ[4:3]}, bUE = nb_d - {10'd0, oUE[4:3]}, bUB = nb_d - {10'd0, oUB[4:3]};
    wire [11:0] bCA = nb_d - {10'd0, oCA[4:3]};
    // prefetch (live counters): operand indices of the op that executes next cycle
    wire fMKp = eng && fire(oMK, ph, nb, NBEATS);
    wire [11:0] bKUp = nb - {10'd0, oKU[4:3]}, bMKp = nb - {10'd0, oMK[4:3]}, bMQp = nb - {10'd0, oMQ[4:3]};
    wire [11:0] bCKp = nb - {10'd0, oCK[4:3]}, bCQp = nb - {10'd0, oCQ[4:3]}, bCAp = nb - {10'd0, oCA[4:3]};
    wire eng_last = (nb == NBEATS - 12'd1 + 12'(qmax)) && (ph == Pp - 3'd1);

    // ------------------------------------------------------------------ row / column muxes
    // pending k (row of the KU op, or debug row), current k (MK / CK row), q (MQ / CQ row)
    wire [6:0] pk_idx = (st == S_IDLE) ? dbg_row : bKUp[10:4];
    wire [6:0] kc_idx = (st == S_CORR) ? bCKp[10:4] : bMKp[10:4];
    wire [6:0] q_idx  = (st == S_CORR) ? bCQp[10:4] : bMQp[10:4];
    wire signed [15:0] pk_row = P ? kb1[pk_idx] : kb0[pk_idx];
    wire signed [15:0] kc_row_n = P ? kb0[kc_idx] : kb1[kc_idx];
    wire signed [15:0] q_row_n  = qreg[q_idx];
    wire [3:0] pu_cb = (st == S_IDLE) ? dbg_beat : bKUp[3:0];
    wire [3:0] uc_cb = bCKp[3:0];
    wire [3:0] ak_bp = fMKp ? bMKp[3:0] : bCAp[3:0];
    logic signed [33:0] pu_l [0:7];
    logic signed [33:0] uc_n [0:7];
    always_comb for (int l = 0; l < 8; l++) begin
        pu_l[l] = P ? ub1[{pu_cb, 3'(l)}] : ub0[{pu_cb, 3'(l)}];
        uc_n[l] = P ? ub0[{uc_cb, 3'(l)}] : ub1[{uc_cb, 3'(l)}];
    end
    // prefetched operand registers
    reg signed [15:0] pk_pre, kc_row, q_row;
    reg signed [33:0] pu_pre [0:7];
    reg signed [33:0] uc_l   [0:7];
    reg signed [43:0] akv [0:7];
    reg signed [43:0] aqv [0:7];
    always_ff @(posedge clk) begin
        pk_pre <= pk_row; kc_row <= kc_row_n; q_row <= q_row_n;
        for (int l = 0; l < 8; l++) begin
            pu_pre[l] <= pu_l[l]; uc_l[l] <= uc_n[l];
            akv[l] <= acck[{ak_bp, 3'(l)}];
            aqv[l] <= accq[{bMQp[3:0], 3'(l)}];
        end
    end
    assign dbg_pk = pk_row;
    generate for (genvar l = 0; l < 8; l++) begin : g_dbg
        assign dbg_pu[l*34 +: 34] = pu_l[l];
    end endgenerate

    // ------------------------------------------------------------------ per-lane datapath
    reg  [127:0]       r_cap;
    reg                t1_rd;
    reg signed [19:0]  p1_r  [0:7];
    reg signed [43:0]  ku_r  [0:7];   // NMUL=5: rs(pk*pu, 14+pE) registered at KU
    reg signed [51:0]  kraw_r [0:7];  // NMUL=1 (v2c): shared product >>> sh_a registered at KU; WR finishes the rs52
    reg signed [15:0]  rp_r  [0:7];
    reg signed [16:0]  md_r  [0:7];
    reg signed [33:0]  err_r [0:7];
    reg signed [33:0]  ck_r  [0:7];   // x = rs(k_i * u_j, 14 + E)
    reg signed [51:0]  px_r  [0:7];

    // multiplier operands / products
    logic signed [17:0] m1a, m3a;
    logic signed [16:0] m1b [0:7];
    logic signed [16:0] m3b [0:7];
    logic signed [17:0] m2a [0:7];
    logic signed [33:0] m2b [0:7];
    logic signed [17:0] m4a;
    logic signed [16:0] m4b [0:7];
    logic signed [17:0] m5a;
    logic signed [33:0] m5b [0:7];
    logic signed [34:0] m1p [0:7];
    logic signed [51:0] m2p [0:7];
    logic signed [34:0] m3p [0:7];
    logic signed [34:0] m4p [0:7];
    logic signed [51:0] m5p [0:7];
    logic signed [33:0] x_l  [0:7];
    logic signed [33:0] err_n [0:7];
    always_comb begin
        m1a = 18'($signed({1'b0, pa}));
        m3a = 18'($signed({1'b0, a_r}));
        m4a = 18'(kc_row);
        m5a = 18'(q_row);
        for (int l = 0; l < 8; l++) begin
            logic signed [51:0] sa, xx;
            m1b[l] = 17'($signed(r_cap[l*16 +: 16]));
            m3b[l] = (mode == MD_PEND) ? 17'(rp_r[l]) : 17'($signed(r_cap[l*16 +: 16]));
            m4b[l] = md_r[l];
            // err = (v << 7) - shi(acck, E - 14)
            sa = shi52(52'(acck[{bUE[3:0], 3'(l)}]), n_Em14);
            xx = (52'(vreg[{bUE[3:0], 3'(l)}]) <<< 7) - sa;
            err_n[l] = xx[33:0];
            x_l[l] = ck_r[l];
            // M2: KU (pk * pu) | UB (beta * err) | CK (k * u) | BND1 lane 0 (max|k| * max|u|)
            if (st == S_BND1)      begin m2a[l] = 18'($signed({3'd0, mk})); m2b[l] = $signed(mu); end
            else if (st == S_UC)   begin m2a[l] = 18'($signed({1'b0, b_r})); m2b[l] = err_r[l]; end
            else if (st == S_CORR) begin m2a[l] = 18'(kc_row); m2b[l] = uc_l[l]; end
            else                   begin m2a[l] = 18'(pk_pre); m2b[l] = pu_pre[l]; end
            m5b[l] = (st == S_CORR) ? x_l[l] : 34'(md_r[l]);
        end
    end

    generate if (NMUL_PER_LANE == 5) begin : g_m5
        for (genvar l = 0; l < 8; l++) begin : g_l
            assign m1p[l] = m1a * m1b[l];
            assign m2p[l] = m2a[l] * m2b[l];
            assign m3p[l] = m3a * m3b[l];
            assign m4p[l] = m4a * m4b[l];
            assign m5p[l] = m5a * m5b[l];
        end
    end else begin : g_m1
        // one shared 18x34 multiplier per lane; at most one op fires per cycle by construction of the schedule.
        // M10b-route-v2: the operand-select flags are registered one cycle early from the LIVE counters (ph, nb, eng),
        // so the select tree starts at flops instead of the ph_d/nb_d fire() decode (v1 critical path: nb_d -> decode
        // -> operand mux -> 18x34 mul -> rs52 -> ku_r, -1.56 ns). sX_r(t) == fX(t) exactly: mode/NBEATS only change
        // in cycles where eng_d(t) = 0 (S_IDLE/S_LOAD/S_BND3 have eng = 0; S_PASS->S_UC fires on elast_d). Schedule,
        // latency and arithmetic unchanged; the simulation audit below asserts the equality every cycle.
        reg sP1_r, sMD_r, sMK_r, sMQ_r;
        wire nxt = eng && !elast_d;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin sP1_r <= 1'b0; sMD_r <= 1'b0; sMK_r <= 1'b0; sMQ_r <= 1'b0; end
            else begin
                sP1_r <= nxt && fire(oP1, ph, nb, NBEATS);
                sMD_r <= nxt && fire(oMD, ph, nb, NBEATS);
                sMK_r <= nxt && fire(oMK, ph, nb, NBEATS);
                sMQ_r <= nxt && (fire(oMQ, ph, nb, NBEATS) || fire(oCQ, ph, nb, NBEATS));
            end
        end
`ifndef SYNTHESIS
        always_ff @(posedge clk) if (rst_n && (sP1_r != fP1 || sMD_r != fMD || sMK_r != fMK || sMQ_r != (fMQ || fCQ)))
            $display("M10B_OVF gdn m8 registered operand-select mismatch");
`endif
        for (genvar l = 0; l < 8; l++) begin : g_l
            logic signed [17:0] oa;
            logic signed [33:0] ob;
            logic signed [51:0] pp;
            always_comb begin
                if (sP1_r)                       begin oa = m1a; ob = 34'(m1b[l]); end
                else if (sMD_r)                  begin oa = m3a; ob = 34'(m3b[l]); end
                else if (sMK_r)                  begin oa = m4a; ob = 34'(m4b[l]); end
                else if (sMQ_r)                  begin oa = m5a; ob = m5b[l]; end
                else                             begin oa = m2a[l]; ob = m2b[l]; end
            end
            assign pp = oa * ob;
            assign m1p[l] = pp[34:0];
            assign m3p[l] = pp[34:0];
            assign m4p[l] = pp[34:0];
            assign m2p[l] = pp;
            assign m5p[l] = pp;
        end
    end endgenerate

    // M10b-route-v2 (NMUL=1 post-route timing: pE -> 14+pE -> rs52 -> add -> shi52(-ps) -> mem_wdata was -0.42 ns):
    // the KU/WR shift amounts come from registers. pE/ps only change in S_FIN / at op start (-> IDLE / CLEAR), >= 48
    // LOAD beats before any KU/WR, so the one-cycle-late copies equal the live values whenever they are used (checked
    // in simulation below). NMUL=5 keeps the live wires (gdn40 logic unchanged).
    reg [6:0] sh_kpE_r;
    reg signed [7:0] nps_r;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin sh_kpE_r <= 7'd14; nps_r <= '0; end
        else begin sh_kpE_r <= sh_kpE; nps_r <= -8'(ps); end
    wire [6:0] sh_kpE_u = M5 ? sh_kpE : sh_kpE_r;
    wire signed [7:0] nps_u = M5 ? -8'(ps) : nps_r;
    // NMUL=1 (v2c): rs52(x, k) = rs(x >>> (k-1)) is split across KU / WR. Arithmetic floor shifts compose exactly,
    // so KU stores x >>> a (a = (k-1) & ~7, 3 mux levels after the multiplier) and WR applies the remaining
    // b = (k-1) & 7 plus the rounding (k = 0: x unchanged) - bit-exact with the single rs52, 3 fewer levels to mem_wdata
    // y readout (v2d, NMUL=1): E only changes at op start / in S_FIN, never within a cycle of S_YOUT, so the y shift
    // amount E - 14 comes from a register (checked in simulation below)
    reg signed [7:0] nEy_r;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) nEy_r <= -8'sd14;
        else nEy_r <= n_Em14;
    wire signed [7:0] nEy_u = M5 ? n_Em14 : nEy_r;
    // CK capture (v2e, NMUL=1): same argument for 14 + E (E is static in S_CORR)
    reg [6:0] sh_kE_r;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) sh_kE_r <= 7'd14;
        else sh_kE_r <= sh_kE;
    wire [6:0] sh_kE_ck = M5 ? sh_kE : sh_kE_r;
    wire [6:0] km1 = sh_kpE_u - 7'd1;
    wire [6:0] sh_a = {km1[6:3], 3'b000};
    wire [2:0] sh_b = km1[2:0];

    // write-back value of the pending apply: shi(rs(pa*r,15) + rs(pk*pu, 14+pE), -ps)
    logic signed [15:0] wn_l [0:7];
    logic signed [43:0] w_l  [0:7];
    logic [127:0] wr_data;
    always_comb for (int l = 0; l < 8; l++) begin
        logic signed [19:0] p1;
        logic signed [51:0] ww;
        logic signed [51:0] kq;
        logic kz;
        p1 = p1_r[l];
        // M10b-route-v2 (NMUL=1 timing): WR is always the cycle right after KU (pend P=5: KU 3 / WR 4; drain: KU 3 /
        // WR 4) and pE only changes in S_FIN, so finishing rs52 of the registered product here equals v1's ku_r
        // bit-exactly (kraw_r = m2p >>> sh_a, see the KU register write)
        // v2d: the rs52 rounding bit enters the p1 add as a third operand (one carry chain, not increment + add)
        kq = kraw_r[l] >>> sh_b;
        kz = (sh_kpE_u == 7'd0);
        w_l[l] = M5 ? 44'(p1) + ku_r[l]
                    : 44'(p1) + (kz ? kraw_r[l][43:0] : 44'(kq >>> 1)) + 44'(kz ? 1'b0 : kq[0]);
        ww = shi52(52'(w_l[l]), nps_u);
        wn_l[l] = ww[15:0];
        wr_data[l*16 +: 16] = wn_l[l];
    end

    // ------------------------------------------------------------------ SRAM port
    wire clr_wr = (st == S_CLEAR);
    assign mem_cen   = (fRD | fWR | clr_wr) ? 4'hF : 4'h0;
    assign mem_we    = fWR | clr_wr;
    assign mem_addr  = clr_wr ? clr_a : (fWR ? bWR[10:0] : bRD[10:0]);
    assign mem_wdata = fWR ? wr_data : 128'd0;

    // ------------------------------------------------------------------ choose_s (exact)
    function automatic logic signed [6:0] choose_s(input logic signed [40:0] bnd, input logic signed [6:0] Ev,
                                                  input logic idv);
        logic [5:0] dn, up;
        dn = '0; up = '0;
        for (int i = 0; i < 48; i++) if (64'(bnd) > (64'd16383 << i)) dn = dn + 6'd1;
        for (int u = 1; u < 64; u++)
            if ((64'(bnd) <= (64'd16383 >> u)) && (8'(Ev) - 8'(u) >= -8'sd4)) up = up + 6'd1;
        if (idv) return 7'sd0;
        if (dn != 6'd0) return 7'(dn);
        return -7'(up);
    endfunction

    // ------------------------------------------------------------------ outputs
    assign in_ready = (st == S_LOAD);
    assign busy = (st != S_IDLE);
    assign e_o = E; assign pend_o = pend; assign pa_o = pa; assign ps_o = ps; assign pe_o = pE; assign pbnz_o = pbnz;

    // y = shi(accq + corr, E - 14)
    // v2f (NMUL=1 post-route timing: the 4-bit beat select lb fanned out to 8 lanes x 2 x 44 bits of 16:1 muxes and its
    // buffer tree cost ~9 ns): 32 kept copies of lb[3:0] (one per lane x 11-bit slice), written at every lb update
    // with the same value (lbc[i] == lb[3:0] always, checked in simulation). NMUL=5 keeps the single lb select.
    (* keep *) reg [3:0] lbc [0:31];
    logic signed [47:0] y_l [0:7];
    always_comb for (int l = 0; l < 8; l++) begin
        logic signed [51:0] t;
        logic signed [43:0] aqs, aks;
        for (int g = 0; g < 4; g++) begin
            aqs[g*11 +: 11] = accq[{M5 ? lb[3:0] : lbc[l*4+g], 3'(l)}][g*11 +: 11];
            aks[g*11 +: 11] = acck[{M5 ? lb[3:0] : lbc[l*4+g], 3'(l)}][g*11 +: 11];
        end
        t = shi52(52'(aqs) + 52'(aks), nEy_u);
        y_l[l] = t[47:0];
    end

    // ------------------------------------------------------------------ per-column register writes
    // one read-mux + adder per lane (8 per accumulator), the sum is written to the selected beat's 8 columns
    logic acc_clr_all, acck_clr;
    logic [3:0] ak_b;
    logic signed [43:0] ak_sum [0:7];
    logic signed [43:0] aq_sum [0:7];
    logic signed [33:0] u_l [0:7];
    always_comb begin
        acc_clr_all = (st == S_LOAD) && (lb == 6'd0);
        acck_clr = (st == S_BND1);
        ak_b = fMK ? bMK[3:0] : bCA[3:0];
        for (int l = 0; l < 8; l++) begin
            logic signed [51:0] uu;
            ak_sum[l] = akv[l] + (fMK ? 44'(m4p[l]) : 44'(px_r[l]));
            aq_sum[l] = aqv[l] + 44'(m5p[l]);
            uu = rs52(m2p[l], 7'd15);
            u_l[l] = uu[33:0];
        end
    end
    generate for (genvar c = 0; c < 128; c++) begin : g_col
        localparam int L = c % 8;
        localparam logic [3:0] B = 4'(c / 8);
        always_ff @(posedge clk) begin
            if (st == S_LOAD && lb[5:4] == 2'd0 && lb[3:0] == B) qreg[c] <= $signed(in_data[L*16 +: 16]);
            if (st == S_LOAD && lb[5:4] == 2'd1 && lb[3:0] == B) begin
                if (P) kb0[c] <= $signed(in_data[L*16 +: 16]); else kb1[c] <= $signed(in_data[L*16 +: 16]);
            end
            if (st == S_LOAD && lb[5:4] == 2'd2 && lb[3:0] == B) vreg[c] <= $signed(in_data[L*16 +: 16]);
            if (fUB && bUB[3:0] == B) begin
                if (P) ub0[c] <= u_l[L]; else ub1[c] <= u_l[L];
            end
            if (acc_clr_all || acck_clr) acck[c] <= '0;
            else if ((fMK || fCA) && ak_b == B) acck[c] <= ak_sum[L];
            if (acc_clr_all) accq[c] <= '0;
            else if (fMQ && bMQ[3:0] == B) accq[c] <= aq_sum[L];
        end
    end endgenerate

    // max |k| over the 8 lanes of a k beat (separate comb max so the register update is a single compare)
    logic [14:0] kbeat_max;
    always_comb begin
        kbeat_max = '0;
        for (int l = 0; l < 8; l++) begin
            logic signed [15:0] kv;
            logic [14:0] ak;
            kv = $signed(in_data[l*16 +: 16]);
            ak = kv[15] ? 15'(-kv) : kv[14:0];
            if (ak > kbeat_max) kbeat_max = ak;
        end
    end
    // max |u| and max |md|: per-lane magnitudes registered first, then a pairwise max tree one cycle later
    reg  [33:0] ua_r [0:7];
    reg         ua_v, mdm_v1;
    logic [33:0] ubeat_max;
    logic [14:0] mdbeat_max;
    always_comb begin
        logic [33:0] u4 [0:3];
        logic [33:0] u2 [0:1];
        logic [14:0] am [0:7];
        logic [14:0] m4 [0:3];
        logic [14:0] m2 [0:1];
        for (int l = 0; l < 8; l++) am[l] = md_r[l][16] ? 15'(-md_r[l]) : md_r[l][14:0];
        for (int i = 0; i < 4; i++) begin
            u4[i] = (ua_r[2*i] > ua_r[2*i+1]) ? ua_r[2*i] : ua_r[2*i+1];
            m4[i] = (am[2*i] > am[2*i+1]) ? am[2*i] : am[2*i+1];
        end
        for (int i = 0; i < 2; i++) begin
            u2[i] = (u4[2*i] > u4[2*i+1]) ? u4[2*i] : u4[2*i+1];
            m2[i] = (m4[2*i] > m4[2*i+1]) ? m4[2*i] : m4[2*i+1];
        end
        ubeat_max = (u2[0] > u2[1]) ? u2[0] : u2[1];
        mdbeat_max = (m2[0] > m2[1]) ? m2[0] : m2[1];
    end
    // ------------------------------------------------------------------ control + lane registers
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; done <= 1'b0; out_valid <= 1'b0; out_data <= '0;
            E <= '0; pend <= 1'b0; P <= 1'b0; pa <= '0; ps <= '0; pE <= '0; pbnz <= 1'b0;
            a_r <= '0; b_r <= '0; s_r <= '0; mxd <= '0; mk <= '0; mu <= '0; bprod_r <= '0; bound_r <= '0;
            mode <= MD_NOP; ph <= '0; nb <= '0; lb <= '0; for (int i = 0; i < 32; i++) lbc[i] <= '0; clr_a <= '0; t1_rd <= 1'b0; r_cap <= '0;
            ph_d <= '0; nb_d <= '0; eng_d <= 1'b0; elast_d <= 1'b0; ubm_v <= 1'b0; mdm_v <= 1'b0; ua_v <= 1'b0; mdm_v1 <= 1'b0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            t1_rd <= fRD;
            if (t1_rd) r_cap <= mem_rdata;
            if (eng) begin
                if (ph == Pp - 3'd1) begin ph <= '0; nb <= nb + 12'd1; end else ph <= ph + 3'd1;
            end
            ph_d <= ph; nb_d <= nb;
            eng_d <= eng && !elast_d;
            elast_d <= eng && eng_last;
            ua_v <= fUB; ubm_v <= ua_v; mdm_v1 <= fMD; mdm_v <= mdm_v1;
            if (ubm_v && ubm_r > mu) mu <= ubm_r;
            if (mdm_v && mdm_r > mxd) mxd <= mdm_r;
            case (st)
                S_IDLE: if (start) begin
                    case (op)
                        2'd1: begin st <= S_CLEAR; clr_a <= '0; end
                        2'd2: if (pend) begin st <= S_DRAIN; mode <= MD_DRN; ph <= '0; nb <= '0; end
                              else done <= 1'b1;
                        default: begin
                            st <= S_LOAD; lb <= '0; for (int i = 0; i < 32; i++) lbc[i] <= '0; a_r <= a_in; b_r <= b_in; mxd <= '0; mk <= '0; mu <= '0;
                        end
                    endcase
                end
                S_CLEAR: begin
                    clr_a <= clr_a + 11'd1;
                    if (clr_a == 11'd2047) begin
                        E <= '0; pend <= 1'b0; P <= 1'b0; pa <= '0; ps <= '0; pE <= '0; pbnz <= 1'b0;
                        st <= S_IDLE; done <= 1'b1;
                    end
                end
                S_LOAD: begin
                    lb <= lb + 6'd1; for (int i = 0; i < 32; i++) lbc[i] <= lbc[i] + 4'd1;
                    if (lb[5:4] == 2'd1 && kbeat_max > mk) mk <= kbeat_max;
                    if (lb == 6'd47) begin
                        st <= S_PASS; mode <= pend ? MD_PEND : MD_NOP; ph <= '0; nb <= '0;
                    end
                end
                S_PASS: if (elast_d) begin st <= S_UC; mode <= MD_UC; ph <= '0; nb <= '0; end
                S_UC:   if (elast_d) st <= S_BND0;
                S_BND0: st <= S_BND0B;
                S_BND0B: st <= S_BND1;  // registered |u| max tree lands in mu
                S_BND1: begin bprod_r <= m2p[0]; st <= S_BND2; end
                S_BND2: begin
                    logic signed [51:0] t;
                    t = rs52(bprod_r, sh_kE);
                    bound_r <= 41'(mxd) + t[40:0];
                    st <= S_BND3;
                end
                S_BND3: begin
                    s_r <= choose_s(bound_r, E, ident);
                    if (b_r != 17'd0) begin st <= S_CORR; mode <= MD_CORR; ph <= '0; nb <= '0; end
                    else begin st <= S_YOUT; lb <= '0; for (int i = 0; i < 32; i++) lbc[i] <= '0; end
                end
                S_CORR: if (elast_d) begin st <= S_YOUT; lb <= '0; for (int i = 0; i < 32; i++) lbc[i] <= '0; end
                S_YOUT: begin
                    for (int l = 0; l < 8; l++) out_data[l*48 +: 48] <= y_l[l];
                    out_valid <= 1'b1;
                    lb <= lb + 6'd1; for (int i = 0; i < 32; i++) lbc[i] <= lbc[i] + 4'd1;
                    if (lb == 6'd15) st <= S_FIN;
                end
                S_FIN: begin
                    if (ident) pend <= 1'b0;
                    else begin
                        pend <= 1'b1; P <= ~P; pa <= a_r; ps <= s_r; pE <= E; pbnz <= (b_r != 17'd0);
                    end
                    E <= E + s_r;
                    st <= S_IDLE; done <= 1'b1;
                end
                S_DRAIN: if (elast_d) begin pend <= 1'b0; st <= S_IDLE; done <= 1'b1; end
                default: st <= S_IDLE;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        ubm_r <= ubeat_max; mdm_r <= mdbeat_max;
        for (int l = 0; l < 8; l++) if (fUB) ua_r[l] <= u_l[l][33] ? 34'(-u_l[l]) : u_l[l];
        for (int l = 0; l < 8; l++) begin
            if (fMD) md_r[l] <= 17'(rs15(m3p[l]));
            if (fP1) p1_r[l] <= rs15(m1p[l]);
            if (fKU) begin
                logic signed [51:0] t;
                t = rs52(m2p[l], sh_kpE_u);
                if (M5) ku_r[l] <= t[43:0];
                else kraw_r[l] <= (sh_kpE_u == 7'd0) ? m2p[l] : (m2p[l] >>> sh_a);
            end
            if (fWR) rp_r[l] <= wn_l[l];
            if (fUE) err_r[l] <= err_n[l];
            if (fCK) begin
                logic signed [51:0] xs;
                xs = rs52(m2p[l], sh_kE_ck);
                ck_r[l] <= xs[33:0];
            end
            if (fCQ) px_r[l] <= m5p[l];
        end
    end

`ifndef SYNTHESIS
    // simulation-only finite-width audit (must print nothing on every trace)
    always_ff @(posedge clk) begin
        if (rst_n && (fKU || fWR) && (sh_kpE_r != sh_kpE || nps_r != -8'(ps)))
            $display("M10B_OVF gdn registered shift-amount mismatch");
        if (rst_n && st == S_YOUT && nEy_r != n_Em14) $display("M10B_OVF gdn registered y shift mismatch");
        if (rst_n && fCK && sh_kE_r != sh_kE) $display("M10B_OVF gdn registered CK shift mismatch");
        for (int i = 0; i < 32; i++) if (rst_n && lbc[i] != lb[3:0]) $display("M10B_OVF gdn lb copy %0d mismatch", i);
        for (int l = 0; l < 8; l++) begin
            logic signed [63:0] t, w;
            if (fKU) begin
                t = 64'(rs52(m2p[l], sh_kpE));
                if (t != 64'(44'(t))) $display("M10B_OVF gdn ku_sh lane %0d", l);
            end
            if (fWR) begin
                w = 64'(shi52(52'(w_l[l]), -8'(ps)));
                if (w > 64'sd16383 || w < -64'sd16383) $display("M10B_OVF gdn store %0d", w);
                if (!ps[6] && 7'(ps) > 7'd51) $display("M10B_OVF gdn ps");
                if (ps[6] && 7'(-ps) > 7'd8) $display("M10B_OVF gdn up-shift > 8 (left shift of 44b)");
            end
            if (fMD) begin
                t = 64'(rs15(m3p[l]));
                if (t != 64'(17'(t))) $display("M10B_OVF gdn md");
            end
            if (fUE) begin
                t = 64'(shi52(52'(acck[{bUE[3:0], 3'(l)}]), n_Em14));
                w = (64'(vreg[{bUE[3:0], 3'(l)}]) <<< 7) - t;
                if (n_Em14 > 8'sd0) $display("M10B_OVF gdn err left shift E-14=%0d", n_Em14);
                if (w != 64'(err_n[l])) $display("M10B_OVF gdn err");
            end
            if (fUB) begin
                t = 64'(rs52(m2p[l], 7'd15));
                if (t != 64'(34'(t))) $display("M10B_OVF gdn u");
            end
            if (fCK) begin
                t = 64'(rs52(m2p[l], sh_kE));
                if (t != 64'(34'(t))) $display("M10B_OVF gdn corr x");
            end
            if (fMK) begin
                t = 64'(acck[{bMK[3:0], 3'(l)}]) + 64'(m4p[l]);
                if (t != 64'(44'(t))) $display("M10B_OVF gdn acck");
            end
            if (fMQ) begin
                t = 64'(accq[{bMQ[3:0], 3'(l)}]) + 64'(m5p[l]);
                if (t != 64'(44'(t))) $display("M10B_OVF gdn accq");
            end
            if (fCA) begin
                t = 64'(acck[{bCA[3:0], 3'(l)}]) + 64'(px_r[l]);
                if (t != 64'(44'(t))) $display("M10B_OVF gdn corr");
            end
            if (st == S_YOUT) begin
                t = 64'(accq[{lb[3:0], 3'(l)}]) + 64'(acck[{lb[3:0], 3'(l)}]);
                if (n_Em14 > 8'sd0) $display("M10B_OVF gdn y left shift");
            end
        end
        if (st == S_BND2) begin
            logic signed [63:0] t;
            t = 64'(rs52(bprod_r, sh_kE));
            if (t != 64'(41'(t))) $display("M10B_OVF gdn bound");
        end
        if (st == S_FIN && (8'(E) + 8'(s_r) > 8'sd40 || 8'(E) + 8'(s_r) < -8'sd4)) $display("M10B_OVF gdn E range");
    end
`endif
endmodule
`default_nettype wire
