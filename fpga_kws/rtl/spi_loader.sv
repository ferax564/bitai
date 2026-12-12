// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Boot loader: SPRAM has no configuration-time init on iCE40UP5K, so the packed ternary weights / biases / gains
// (build/kws_flash.bin) are copied from the UPduino SPI flash (offset BASE, after the bitstream) into SPRAM.
// SPI mode 0, SCK = clk/2: release-from-power-down (0xAB), then READ (0x03) + 24-bit address, NWORDS x 2 bytes
// (little-endian words, each byte MSB first).
module spi_loader #(parameter int NWORDS = 1, parameter logic [23:0] BASE = 24'h100000) (
  input  logic        clk,
  input  logic        rst_n,
  output logic        sck,
  output logic        ss_n,
  output logic        mosi,
  input  logic        miso,
  output logic        we,
  output logic [15:0] waddr,
  output logic [15:0] wdata,
  output logic        done
);
  typedef enum logic [2:0] {S_WAKE, S_GAP, S_CMD, S_DATA, S_DONE} st_t;
  st_t st;
  logic [31:0] sh;       // outgoing bits (MSB first)
  logic [5:0]  nb;       // bits left in sh
  logic [15:0] rx;
  logic [3:0]  rbit;
  logic [7:0]  gap;
  logic        ph;       // 0: SCK low half, 1: SCK high half
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      st <= S_WAKE; sck <= 1'b0; ss_n <= 1'b1; mosi <= 1'b0; we <= 1'b0; waddr <= '0; wdata <= '0; done <= 1'b0;
      sh <= {8'hAB, 24'h0}; nb <= 6'd8; rx <= '0; rbit <= '0; gap <= '0; ph <= 1'b0;
    end else begin
      we <= 1'b0;
      case (st)
        S_WAKE, S_CMD: begin
          ss_n <= 1'b0;
          if (!ph) begin
            if (nb == 0) begin
              sck <= 1'b0;
              if (st == S_WAKE) begin st <= S_GAP; ss_n <= 1'b1; gap <= '0; end
              else begin st <= S_DATA; rbit <= '0; end
            end else begin
              sck <= 1'b0; mosi <= sh[31]; ph <= 1'b1;
            end
          end else begin
            sck <= 1'b1; sh <= {sh[30:0], 1'b0}; nb <= nb - 6'd1; ph <= 1'b0;
          end
        end
        S_GAP: begin  // > 3 us CS high after release-from-power-down
          gap <= gap + 8'd1;
          if (gap == 8'd255) begin st <= S_CMD; sh <= {8'h03, BASE}; nb <= 6'd32; end
        end
        S_DATA: begin
          if (!ph) begin
            sck <= 1'b1; ph <= 1'b1;
          end else begin
            sck <= 1'b0; ph <= 1'b0;
            rx <= {rx[14:0], miso};
            rbit <= rbit + 4'd1;
            if (rbit == 4'd15) begin
              we <= 1'b1; wdata <= {rx[6:0], miso, rx[14:7]};  // byte0 (first) = low byte
            end
          end
          if (we) begin
            if (waddr == 16'(NWORDS - 1)) begin st <= S_DONE; ss_n <= 1'b1; done <= 1'b1; end
            waddr <= waddr + 16'd1;
          end
        end
        default: begin ss_n <= 1'b1; sck <= 1'b0; done <= 1'b1; end
      endcase
    end
endmodule
