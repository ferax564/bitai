// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Shared opcodes + zero-multiply integer helpers (included inside modules).
`ifndef TILE_COMMON_SVH
`define TILE_COMMON_SVH

// opcodes (same encoding in all three tiles)
`define OP_NOP      4'd0
`define OP_MV_CLR   4'd1   // acc  = w * x          (first input element)
`define OP_MV_ACC   4'd2   // acc += w * x
`define OP_MV_OUT   4'd3   // y0 = scale(acc) + va  (bias)
`define OP_NS_CLR   4'd4   // norm stat = f(x)
`define OP_NS_ACC   4'd5   // norm stat += f(x)
`define OP_NS_FIN   4'd6   // norm stat -> exponent / inverse
`define OP_NORM_OUT 4'd7   // y0 = norm(va) * gain(pl)
`define OP_REC      4'd8   // va=f vb=c vc=g vd=h -> y0=h', y1=o
`define OP_ACT      4'd9   // xrac: relu(va); m1/int8: silu(va)
`define OP_ADD      4'd10  // y0 = va + vb
`define OP_QUANT    4'd11  // int8 tile only: y0 = sat8(scale(va))

`endif
