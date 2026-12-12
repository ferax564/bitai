# M10b-pre frozen RTL verification vectors

Produced by `tools/bench_m10b_preroute_qual.py --mq-eval --seed 0`. Checkpoints are not committed; their SHA-256
hashes are in `../manifest.json` (`checkpoints_not_committed`). SHA-256 of every file here is in `../manifest.json`.

Workload: first 4 complete sequences of the 128-seq held-out draw `MQAR(default_rng(9001 + P), 256, P)` (sliced,
not redrawn), P in {64, 128}, all 4 layers x 2 heads, every token, reset through drain. T = 256 (P=64), 384 (P=128).

## Common fields
- `tokens` int16 (4, T): the input token ids.
- `order_lhs` int16 (N, 3): (layer, head, seq) of row j of every per-head array below, N = 4 x 2 x 4 = 32.
- `y_hash` uint64 (N, T), `state_hash` uint64 (N, T): per-step hashes. `h8(a, b, ...)` = SHA-256 over the int64
  little-endian bytes of each array concatenated, first 8 bytes read big-endian.
- `beats_rw` int16 (N, T, 2): (read beats, write beats) at that step. 1 beat = 8 x 16-bit lanes = 128 bits =
  4 x 32-bit single-port banks enabled; row = d_v / 8 = 16 beats. Bytes = 16 x beats. Bank enables = 4 x beats.

## C128_s0_P{64,128}.npz — dn_unbuf_b16 (DN4 lazy-i16, B=16 / 3-term CSD, headroom 6, e0=4)
Stimulus (layer, seq, t, head, ...): `ki` uint8 (..., 8) key row indices (distinct), `ks` int8 (..., 8) signs,
`qi`/`qs` same for the query, `v` int32 (..., 128) Q16 value (clipped to +-2^17), `di` uint8 decay level
(16 = no decay), `bj` uint8 beta exponent (beta = 2^-bj, bj >= 5 -> beta = 0 exactly).
- `y_hash` = h8(y) with y the int64 Q16 mixer output (128,).
- `state_hash` = h8(S, [lambda, B_h]) with S the LOGICAL committed int16 state (128 x 128, rows whose valid bit is
  0 read as 0), lambda the saturating int32 Q.16 log2 accumulator, B_h the tracked bound. Drain: none (0 beats).

## H128_s0_P{64,128}.npz — gdn_la_i16 (GDN lookahead, 16-bit block-exponent state)
Stimulus (layer, seq, head, t, ...): `q`, `k` int16 (..., 128) Q1.14; `v` int16 (..., 128) Q8.7; `a`, `b` int32
Q0.15 with exact unity 32768 (a 1-bit unity flag in hardware) and exact zero.
- `y_hash` = h8(y) with y the int64 output in Q.14 (128,).
- `state_hash` = h8(M_logical, [E]) where M_logical is the int16 128 x 128 mantissa INCLUDING the pending update
  (physical memory with step t's pending (alpha, k, u, s, E) applied), E the per-head exponent (state = M 2^(E-14)).
- `phys_state_hash` uint64 (N, T): h8(M_physical, [E]) of the physical SRAM array BEFORE applying step t's pending update.
- `pend_hash` uint64 (N, T): h8([0]) when no pending update exists (identity step), else
  h8([1, pa, ps, pE, pb_nz], pk, pu) — allows an RTL testbench to check physical SRAM + pending registers directly
  without reimplementing the logical pending-apply step.
- `flushed_phys_hash` uint64 (N,): h8(M_flushed, [E]) after the end-of-sequence drain pass.
- `drain_beats` int32 (N, 2): end-of-sequence flush pass (read, write beats); `(2048, 2048)` iff final step left
  pending work, else `(0, 0)`.
- `multiplies` int64 (N,): exact conditional datapath multiply count for the sequence (pass products, correction
  q^T round(k u^T), u, drain; excludes the single scalar `max|k| * max|u|` bound product per step).

## Directed edge-case archives (exercising paths not hit in seed-0 trained traces)
- `directed_dn_edge.npz` (L=1, S=2, H=1, T=96, dk=128, K=8): includes `init_mem` int16 (2, 128, 128) of nonzero stale
  SRAM contents behind `valid=0`; seq 0 triggers `state-dead` on an active-write step (`bj=0`) with valid-clear and
  immediate post-death write + mixed valid/invalid K + rescales; seq 1 triggers `state-dead` on a read-only step
  followed by active writes and rescales.
- `directed_gdn_edge.npz` (L=1, S=2, H=1, T=120, dk=128): seq 0 exercises a 30-step exact-identity (no-pending) window
  and a 30-step decay-only up-shift window ending with drain `(2048, 2048)`; seq 1 ends on an exact-identity step with
  `drain_beats = (0, 0)`.

Self-consistency: all six `.npz` files were re-loaded and re-run from the `.npz` alone by `replay_rtl()` during
`--report` (verifying `y_hash`, `state_hash`, `beats_rw`, and for GDN `phys_state_hash`, `pend_hash`,
`flushed_phys_hash`, `drain_beats`, expected drain formula, and `multiplies`), yielding 0 mismatches (`rtl_replay_detail`
in `../summary.json`). Note: Python self-replay checks archive/tile self-consistency; independent Verilator and
post-route gate-level replay is required in M10b-route.
