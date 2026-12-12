// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// T1-C elapsed-tick wake controller for NH heads sharing one dn_head_tile_wk engine. No multiplier, no divider.
// While idle only the 26-bit gap counter (clocked on ticks) and the FSM flops (clocked on requests) can move; the engine clock is off.
// Event: n = gap, gap = 0, engine clock on; for each head: ctx = wake(ctx, n) -> engine context load -> engine start ->
// engine done -> ctx store.  wake(ctx, n), n > 0 (== n repetitions of the software silent tick, di = 17):
//   bh == 0 : lambda = CANON, valid = 0
//   else    : lambda = max(lambda - (n << 7), INT32_MIN); dead_rule -> bh = 0, lambda = CANON, valid = 0
// n == 0 leaves the context unchanged. The closed form equals the tick loop because the dead rule is monotone in lambda.
// Timer wrap: the counter saturates at 2^25 ticks and never wraps. n = 2^25 subtracts 2^32, more than the whole int32 range,
// so every gap >= 2^25 gives the same clamped lambda as n = 2^25 and the result stays exact for any gap length.
`default_nettype none
module dn_wake_ctrl #(
    parameter int NH = 8,
    parameter int HW = (NH > 1) ? $clog2(NH) : 1
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          tick,        // one-cycle pulse per silent tick
    input  wire          ev_req,      // hold until ev_done
    output reg           ev_done,     // one-cycle pulse
    input  wire          gap_ld,      // restore a saved gap (idle only)
    input  wire [25:0]   gap_in,
    output wire [25:0]   gap_o,
    output wire          busy,
    output wire          gclk_eng,    // engine clock: runs only while an event is being processed
    output wire [HW-1:0] eng_head,
    output wire          eng_ctx_ld,
    output wire          eng_start,
    output wire [31:0]   eng_lam,
    output wire [14:0]   eng_bh,
    output wire [127:0]  eng_valid,
    input  wire          eng_done,
    input  wire [31:0]   eng_lam_i,
    input  wire [14:0]   eng_bh_i,
    input  wire [127:0]  eng_valid_i
);
    localparam logic [31:0] CANON = 32'd262144;
    typedef enum logic [2:0] {W_IDLE, W_SEL, W_SUB, W_DEAD, W_LD, W_RUN, W_SAVE, W_FIN} st_t;
    st_t st;
    reg          started;
    reg [HW-1:0] h;
    reg [25:0]   gap, n;
    reg [31:0]   w_lam;
    reg [14:0]   w_bh;
    reg [127:0]  w_valid;
    reg [31:0]   c_lam   [0:NH-1];
    reg [14:0]   c_bh    [0:NH-1];
    reg [127:0]  c_valid [0:NH-1];

    // ---------------------------------------------------------------- clock gates
    wire act    = ev_req | (st != W_IDLE) | ev_done;
    wire accept = (st == W_IDLE) && ev_req && !ev_done;
    wire gap_en = tick | gap_ld | accept;
    wire w_en   = (st == W_SEL) | (st == W_SUB) | (st == W_DEAD);
    wire gclk_fsm, gclk_gap, gclk_w;
    sky130_fd_sc_hd__dlclkp_4 icg_eng (.CLK(clk), .GATE(act),    .GCLK(gclk_eng));
    sky130_fd_sc_hd__dlclkp_2 icg_fsm (.CLK(clk), .GATE(act),    .GCLK(gclk_fsm));
    sky130_fd_sc_hd__dlclkp_2 icg_gap (.CLK(clk), .GATE(gap_en), .GCLK(gclk_gap));
    sky130_fd_sc_hd__dlclkp_2 icg_w   (.CLK(clk), .GATE(w_en),   .GCLK(gclk_w));

    // ---------------------------------------------------------------- saturating gap counter
    wire [25:0] gap_inc = gap[25] ? gap : gap + 26'd1;
    always_ff @(posedge gclk_gap or negedge rst_n)
        if (!rst_n) gap <= '0;
        else if (gap_ld) gap <= gap_in[25] ? 26'h2000000 : gap_in;
        else if (accept) gap <= {25'd0, tick};
        else if (tick) gap <= gap_inc;
    assign gap_o = gap;

    // ---------------------------------------------------------------- wake arithmetic (shift, subtract, compare)
    wire signed [34:0] diff = 35'($signed(w_lam)) - $signed({2'b00, n, 7'd0});
    wire        [31:0] jump = (diff < -35'sd2147483648) ? 32'h80000000 : diff[31:0];
    wire signed [32:0] lq   = 33'($signed(w_lam) >>> 12) + 33'(w_lam[11]);      // rs(lambda, 12)
    wire signed [17:0] ne   = -18'($signed(lq[20:4]));
    wire dead = (w_bh == 15'd0) || (ne >= 18'sd17) ||
                ((ne >= 18'sd0) && ({1'b0, w_bh, 2'b00} <= (18'd1 << ne[4:0])));
    always_ff @(posedge gclk_w) case (st)
        W_SEL:  begin w_lam <= c_lam[h]; w_bh <= c_bh[h]; w_valid <= c_valid[h]; end
        W_SUB:  if (n != '0) w_lam <= (w_bh == 15'd0) ? CANON : jump;
        W_DEAD: if (n != '0 && dead) begin w_lam <= CANON; w_bh <= '0; w_valid <= '0; end
        default: ;
    endcase
    assign eng_lam = w_lam;
    assign eng_bh = w_bh;
    assign eng_valid = w_valid;

    // ---------------------------------------------------------------- per-head context store (one ICG per head)
    genvar g;
    generate for (g = 0; g < NH; g++) begin : g_ctx
        wire we = (st == W_SAVE) && (h == HW'(g));
        wire gk;
        sky130_fd_sc_hd__dlclkp_2 icg_ctx (.CLK(clk), .GATE(we), .GCLK(gk));
        always_ff @(posedge gk or negedge rst_n)
            if (!rst_n) begin c_lam[g] <= CANON; c_bh[g] <= '0; c_valid[g] <= '0; end
            else if (we) begin c_lam[g] <= eng_lam_i; c_bh[g] <= eng_bh_i; c_valid[g] <= eng_valid_i; end
    end endgenerate

    // ---------------------------------------------------------------- FSM
    assign busy       = (st != W_IDLE);
    assign eng_head   = h;
    assign eng_ctx_ld = (st == W_LD);
    assign eng_start  = (st == W_RUN) && !started;
    always_ff @(posedge gclk_fsm or negedge rst_n)
        if (!rst_n) begin st <= W_IDLE; h <= '0; n <= '0; started <= 1'b0; ev_done <= 1'b0; end
        else begin
            ev_done <= 1'b0;
            case (st)
                W_IDLE: if (accept) begin n <= gap; h <= '0; st <= W_SEL; end
                W_SEL:  st <= W_SUB;
                W_SUB:  st <= W_DEAD;
                W_DEAD: st <= W_LD;
                W_LD:   begin st <= W_RUN; started <= 1'b0; end
                W_RUN:  begin started <= 1'b1; if (started && eng_done) st <= W_SAVE; end
                W_SAVE: if (h == HW'(NH - 1)) st <= W_FIN; else begin h <= h + 1'b1; st <= W_SEL; end
                W_FIN:  begin st <= W_IDLE; ev_done <= 1'b1; end
            endcase
        end
endmodule
`default_nettype wire
