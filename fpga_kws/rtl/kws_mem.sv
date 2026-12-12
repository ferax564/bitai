// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Memories for the M7 iCE40UP5K KWS design.
//   ebr_ram  : 1R1W synchronous RAM (Yosys infers SB_RAM40_4K), 1-cycle read latency
//   ebr_rom  : synchronous ROM initialised from a hex file (SB_RAM40_4K with init data in the bitstream)
//   spram64k : 64K x 16 = 4 x SB_SPRAM256KA (128 KB) under SYNTHESIS, behavioural model otherwise
module ebr_ram #(parameter int W = 8, parameter int D = 256, parameter int A = $clog2(D)) (
  input  logic         clk,
  input  logic         we,
  input  logic [A-1:0] waddr,
  input  logic [W-1:0] wdata,
  input  logic [A-1:0] raddr,
  output logic [W-1:0] rdata
);
  logic [W-1:0] mem [0:D-1];
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    rdata <= mem[raddr];
  end
endmodule

module ebr_rom #(parameter int W = 8, parameter int D = 256, parameter int A = $clog2(D), parameter FILE = "fe_tw.hex") (
  input  logic         clk,
  input  logic [A-1:0] raddr,
  output logic [W-1:0] rdata
);
  logic [W-1:0] mem [0:D-1];
  initial $readmemh(FILE, mem);
  always_ff @(posedge clk) rdata <= mem[raddr];
endmodule

module spram64k (
  input  logic        clk,
  input  logic        en,
  input  logic        we,
  input  logic [15:0] addr,
  input  logic [15:0] wdata,
  output logic [15:0] rdata
);
`ifdef SYNTHESIS
  logic [15:0] dout [0:3];
  logic [1:0]  bq;
  always_ff @(posedge clk) if (en) bq <= addr[15:14];
  genvar b;
  generate for (b = 0; b < 4; b++) begin : bank
    SB_SPRAM256KA u (.ADDRESS(addr[13:0]), .DATAIN(wdata), .MASKWREN(4'b1111), .WREN(we && addr[15:14] == b),
                     .CHIPSELECT(en && addr[15:14] == b), .CLOCK(clk), .STANDBY(1'b0), .SLEEP(1'b0),
                     .POWEROFF(1'b1), .DATAOUT(dout[b]));
  end endgenerate
  assign rdata = dout[bq];
`else
  logic [15:0] mem [0:65535];
  always_ff @(posedge clk) if (en) begin
    if (we) mem[addr] <= wdata;
    rdata <= mem[addr];
  end
`endif
endmodule
