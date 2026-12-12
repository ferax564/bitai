// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Zero-multiply integer helpers, bit-exact with tools/bench_r5_m3_ablation.py IntOps.
// Included inside module bodies (Yosys-friendly: no packages).

// IntOps.rshift: round-half-up arithmetic right shift, (x + 2^(k-1)) >>> k.
// |x| < 2^33 here, so every k >= 35 gives 0; clamping k to 40 is exact.
function automatic logic signed [40:0] rsh(input logic signed [40:0] x, input logic [6:0] k);
  logic [6:0] kk;
  logic signed [40:0] half;
  kk   = (k > 7'd40) ? 7'd40 : k;
  half = (kk == 7'd0) ? 41'sd0 : (41'sd1 <<< (kk - 7'd1));
  rsh = (x + half) >>> kk;
endfunction

// IntOps.shift: x * 2^s for signed s (left shift, or rounding right shift).
function automatic logic signed [32:0] bsh(input logic signed [32:0] x, input logic signed [8:0] s);
  logic signed [40:0] r;
  if (s >= 0) r = 41'(x) <<< s[5:0];
  else        r = rsh(41'(x), 7'(-s));
  bsh = r[32:0];
endfunction

// select +v / -v / 0 from a 2-bit sign code (01 = +1, 10 = -1, else 0): mux, no multiply
function automatic logic signed [32:0] sgnsel(input logic signed [32:0] v, input logic [1:0] s);
  sgnsel = (s == 2'b01) ? v : (s == 2'b10) ? -v : 33'sd0;
endfunction

// q-form shift: q = floor(x * 2^(s+1)). Then bsh(x, s) == (q >>> 1) + q[0] for every s
// (s >= 0: q = x << (s+1), q[0] = 0;  s = -k < 0: q = x >>> (k-1) and floor((q+1)/2) = rsh(x, k)).
function automatic logic signed [33:0] bshq(input logic signed [32:0] x, input logic signed [8:0] s);
  logic signed [9:0]  t;
  logic signed [40:0] r;
  t = 10'(s) + 10'sd1;
  if (t >= 0)         r = 41'(x) <<< t[5:0];
  else if (t < -10'sd40) r = 41'(x) >>> 40;
  else                r = 41'(x) >>> 7'(-t);
  bshq = r[33:0];
endfunction
