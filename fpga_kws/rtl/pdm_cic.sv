// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// 3rd-order CIC decimator, R = 64, M = 1: 1-bit PDM (1 -> +1, 0 -> -1) -> 16-bit PCM. 0 multipliers.
// 20-bit wrapping registers (Bin + N log2 R = 2 + 18); output pcm = sat16(c3 >>> 2). Bit-exact with
// c/kws_fe.h fe_push_pdm (uint32 wrapping) and shift_frontend.cic_int (int64).
module pdm_cic (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               clr,
  input  logic               ce,        // one PDM bit
  input  logic               pdm,
  output logic               pcm_valid, // 1-cycle pulse every 64 bits
  output logic signed [15:0] pcm
);
  logic [19:0] i1, i2, i3, d0, d1, d2;
  logic [5:0]  ph;
  logic [19:0] n1, n2, n3, c1, c2, c3;
  logic signed [17:0] q;
  always_comb begin
    n1 = i1 + (pdm ? 20'd1 : 20'hFFFFF);
    n2 = i2 + n1;
    n3 = i3 + n2;
    c1 = n3 - d0;
    c2 = c1 - d1;
    c3 = c2 - d2;
    q  = 18'($signed(c3) >>> 2);
  end
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      {i1, i2, i3, d0, d1, d2} <= '0; ph <= '0; pcm_valid <= 1'b0; pcm <= '0;
    end else if (clr) begin
      {i1, i2, i3, d0, d1, d2} <= '0; ph <= '0; pcm_valid <= 1'b0;
    end else begin
      pcm_valid <= 1'b0;
      if (ce) begin
        i1 <= n1; i2 <= n2; i3 <= n3;
        ph <= ph + 6'd1;
        if (ph == 6'd63) begin
          d0 <= n3; d1 <= c1; d2 <= c2;
          pcm <= (q > 18'sd32767) ? 16'sd32767 : (q < -18'sd32768) ? -16'sd32768 : q[15:0];
          pcm_valid <= 1'b1;
        end
      end
    end
endmodule
