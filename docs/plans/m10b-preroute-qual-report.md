# M10b-pre — Pre-Route Qualification: Unbuffered Extrema Lazy DN4 (`d_k=128`, B=16/3-term) vs Executable Deployed Lookahead 16-bit GDN (`H128`), FineWeb-Edu Portability, Paired Suffix NLL

**Date:** 2026-12-02 · **Training/Eval VM:** `bx_s2f6n2cu` (boat.dev `large`, 8 vCPU / 16 GB, name `m10b-preroute-qual`), created 12:30:27Z, `boat stop` → `stopped` at 15:04:13Z (2 h 34 min) · `bx_xae4e3df` not touched · **No Sky130 place-and-route** (held per Astra/Fable) · torch 2.15.0+cpu, 4 lanes × `OMP_NUM_THREADS=2`. **Post-audit verification pass (local, no retraining):** after read-only reviews by Fable 5.2 ([fable-review-m10b-pre-2026-12-02.md](fable-review-m10b-pre-2026-12-02.md)) and Astra ([astra-review-m10b-pre-2026-12-02.md](astra-review-m10b-pre-2026-12-02.md)), all raw `mq/*.json` and `lm/*.json` evidence was preserved verbatim while tightening `tools/bench_m10b_preroute_qual.py` (strict `--report` completeness gating, full `replay_rtl` field/drain checks, GDN `phys_state_hash`/`pend_hash`/`flushed_phys_hash`, directed edge-case tests & `.npz` archives, and post-exit `--manifest`/`--verify-manifest`).

Code: `tools/bench_m10b_preroute_qual.py` (imports M10a/M8A/M9/M4/M8B read-only). Artifacts: `results/m10b_preroute/` (`summary.json`, `report_tables.md`, `selftest.json`, `manifest.json` with verified SHA-256 of every file + checkpoint hashes, `mq/`, `lm/`, `logs/`, and `rtl_vectors/`). Per unanimous Fable 5.2 + Astra review guidance, the frozen `.npz` RTL stimulus/golden archives (18,803,069 bytes / 17.93 MiB across 6 files) are committed with `FORMAT.md` and `manifest.json` so M10b-route is checkpoint-independent; no `.pt` checkpoints are committed (eight checkpoint hashes recorded in `manifest.json`; off-VM checkpoint backup remains unverified from the repository).

## 0. Verdict (pre-registered gates, evaluated verbatim)

| gate | criterion | measured | verdict |
|---|---|---|---|
| **P1** bit-exactness & directed edge cases | 0 trained + directed mismatches (incl. long β=0 decay-then-write), 0 unaccounted clips / λ wrap, exact bank counters incl. drain, both tiles | **122,880 trained head-steps, 0 mismatches** of any kind (y, committed state, vs vectorised forward, bank counters; GDN also flushed-physical state, exponent, and drain formula). 4 directed long-`β=0` DN tests + 5 directed DN edge cases (boundary `==/±1`, same-step death+active-write, stale nonzero SRAM, both tie signs, distinct-`K` guard, `sat32` poles) + 4 synthetic GDN tests (incl. final-identity `drain=(0,0)`) all bit-exact. All 6 `.npz` RTL archives re-loaded and replayed from `.npz` alone: 0 mismatches. 0 λ saturations, 0 int16 store overflows (storage is a real int16 array that raises) | **PASS** |
| **P2** deployed recall parity, 3 seeds | \|B16 − i32\| ≤ 0.5 pp; C128 ≥ H128_LA − 1.5 pp (3-seed mean); both ≥ 99 % @P=64, ≥ 93 % @P=128 | max per-seed \|B16−i32\| **0.00 pp** (P=64), **0.0244 pp** (`< 0.025 pp`, observed `0.0244140625 pp`, P=128). Means: C128 B16 **99.97 / 95.41 %**, H128 LA-i16 **99.97 / 95.09 %** → C − H = **+0.004 / +0.32 pp** | **PASS** |
| **P3** physical bank traffic vs deployed LA | ≥ 2.0× bytes at P=64, all reads/writes/rescales/drain | **7.26× pooled** (seeds 7.89 / 6.47 / 7.59); P=128 **6.96×** (min 6.23×) — structural top-K sparse-key vs dense-key state traffic | **PASS** |
| **P4** FineWeb-Edu LM portability (`d_k=64`, 1 seed, 4,000 steps) | \|ΔBPB(B16 − i32)\| ≤ 0.002 at T=256 and T=2048, 0 clips | **+0.00017** [−0.00055, +0.00089] (T=256, 195 windows), **+0.00012** [−0.00053, +0.00074] (T=2048, 16 docs); 0 clips, 0 λ sat, LM G2 0 mismatches over 81,920 head-steps | **PASS** |
| **P5** paired suffix NLL | report NLL(full) − NLL(256) with 95 % CI, DN4 & A4 | A4 **−0.00226** nats/tok [−0.00330, −0.00127] (14/16 docs better). DN4 **+0.00310** [−0.000024, +0.00632] (3/16) — **no detectable distant-context benefit for DN4** | **REPORTED** |

**Pre-route qualification passes all four pass/fail gates.** Physical closure (M10b-route) is technically unblocked pending user go-ahead and RTL finite-width freeze (§2, §6) — with the core caveats that P3 is a *state-memory* ledger only, `P4` was evaluated at `d_k=64` (not routed `d_k=128`), and `P5` is an honest negative result for DN4 distant-context language modeling.

## 1. Part 1 — DN4 lazy-i16 "B16" (what changed vs M10a)

Config: B=16 bins, 3-term CSD gain/inverse-gain ROM (max rel. err 1.65 % each; λ bin step ±2.19 %), headroom 6, e0=4, `d_k=d_v=128`, K=8.

1. **Saturating signed int32 Q.16 λ.** Every update `clip(λ + Δ, −2^31, 2^31−1)` (counted; 0 events anywhere). Empty heads (`B_h = 0`) hold the canonical `λ = e0<<16` and do not accumulate decay. Because `dead_rule` floors `−e ≤ 17` for every live head (`λ ≥ −17·2^16 = −1,114,112 ≫ −2^31`), negative `int32` saturation is unreachable under live state; both saturation poles of `sat32` are verified explicitly in `dn_edge_cases`.
2. **Exact `state-dead` rule (sufficient certificate for a zero read at that instant):** dead ⇔ `B_h·4 ≤ 2^−e` (always true for `−e ≥ 17` since `B_h ≤ 2^14`).
   - *3-line bound:* with `K = 8`, `m = log2(K) = 3`, and forward CSD ROM gain `g < 2`, any pre-rounded query read satisfies
     `|y_pre| ≤ K · B_h · g · 2^(e − m) = B_h · g · 2^e < 2 · B_h · 2^e ≤ 1/2` LSB whenever `4 · B_h ≤ 2^(−e)`.
     Because the inequality is strict (`< 0.5` LSB), even the positive round-half-up tie (`+0.5 → +1`) cannot fire, so every read at that instant rounds to exactly `0` (asserted on the dense side).
   - *Operation order (frozen for RTL):* if `B_h == 0`, select canonical `λ` and clear valid bits; else apply decay with widened saturating arithmetic, derive rounded `(e, f)`, test `dead_rule` (comparing `4 · B_h` without 16-bit overflow, since `4 × 16,384 = 65,536`), and on death set `B_h ← 0`, `λ ← e0<<16`, and clear the `d_k`-bit **valid-bit register** (no SRAM zeroing pass; invalid rows are never read and masked to `0` regardless of stale SRAM contents); then perform the current write and query. Equivalence is to dense `B16` with the same death semantics. All right shifts go through `rsg`, which raises for `k > 62` (none fired).
3. **Unbuffered per-column extrema tile (`dn_unbuf_b16`, 0 retained K rows).** Requires `K` **distinct** key row indices (asserted in both `dn_dense_b16` and `dn_unbuf_b16`; RTL top-K must guarantee distinct indices). Pass 1 reads the valid rows in `K` once (masking invalid rows to `0`), accumulating `v_old` and per-column min/max of `sign_i·row_i` (`2 × 128 × 16 b = 512 B`). Since `|old_i + sign_i·δ'| = |sign_i·old_i + δ'|` is convex in `sign_i·old_i` and both endpoints are attained among the distinct `K` rows, `max_col max(|cmin+δ'|, |cmax+δ'|)` is the exact candidate max before any write.
   - *Finite-width RTL requirement:* signed 16-bit registers suffice for old `cmin`/`cmax` (live `|M| ≤ 16,384`, so `−32768` is unreachable), but `cmin/cmax + δ'`, magnitude comparison, CSD intermediates, and rounding-bias addition MUST widen before adding (`max_abs_dlp` reaches `943,718,400` in C128 MQAR and `4,127,195,136` in LM, i.e., 31–33 signed bits).
   - `cand ≤ 2^14` → pass 2 re-reads + commits `K` rows (+ valid `q\k` reads for `y`); `cand > 2^14` → one fused whole-head pass (valid rows + `K` only) with the `K` updates folded in. Physical memory is a real `int16` array, 16 beats/row, `4 × 32-bit` banks per beat, every access counted.
4. Three independent implementations of the same arithmetic: `mix_b16` (vectorised), `dn_dense_b16` (full-matrix, overflow max taken directly over written rows — no extrema), and `dn_unbuf_b16` (beat-level). G2 compares `y`, per-step logical committed state + `λ` + `B_h` (SHA-256 `h8`), `y` vs vectorised forward, and unbuffered bank beats vs an analytic ledger computed from `dn_dense_b16`'s own state.

**Directed long-β=0 tests** (`selftest.json`, 64 writes → L decay-only steps → 1 read → 32 mixed steps, vs float64 real recurrence):

| L | level (δ) | deaths | read after run: lazy / real max\|y\| (Q16 LSB) | first write max signed err | phase-C rel RMS err | M10a arithmetic: pre-shift bits at next write | M10a: steps to int32 λ wrap |
|---|---|---|---|---|---|---|---|
| 100 | strongest (0.75) | 1 | 0 / 6.5e-56 | 0 | 1.67 % | **166** | 16,386 |
| 5000 | strongest (0.75) | 1 | 0 / 0 | 0 | 1.63 % | **9,966** | 16,386 |
| 100 | weakest (1/256) | 0 | 44,176 / 43,916 | −789 Q16 LSB (live state, CSD gain error) | 1.68 % | 0 | 5.8 M |
| 5000 | weakest (1/256) | 1 | 0 / 1.7e-4 | −1.3e-4 | 1.98 % | 0 | 5.8 M |

Dead-drop: 15,694–16,090 old nonzero mantissas per death (row ages 11–72 steps strongest, 3,549–3,610 weakest), all certified by `dead_rule` to produce an exact `0` read at the instant of death. Rescale old-row underflow 416–7,292 mantissas (ages 1–162). Signed round-half-up ties in rescale shifts: `63/66 … 108/117` (pos/neg) — tie operands are sign-balanced, while round-half-up (`+0.5 → +1`, `−0.5 → 0`) biases each tie `+0.5` LSB toward `+∞` (~10² ties per directed run, negligible relative to the `1.65%` CSD gain error). Additional directed edge tests (`dn_edge_cases` in `selftest.json` and `directed_dn_edge.npz`) pass with 0 mismatches: exact `4·B_h == 2^(−e)` boundary & ±1, death firing on the **same active-write step** (`bj=0`) with valid-clear and immediate post-death write, stale nonzero SRAM contents behind `valid=0`, mixed valid/invalid `K`, both tie signs, duplicate-`K` assertion, and both `sat32` poles.

## 2. Part 2 — executable deployed lookahead 16-bit GDN (`gdn_la_i16`)

Formats: `q, k` Q1.14 `int16`; `v` Q8.7 `int16` (0 clips on every trained trace); `α, β` Q0.15 with exact unity `32768` (1-bit unity flag) and exact zero; float→int conversion at the tile boundary is round-half-even, everything inside is round-half-up. State `M·2^(E−14)`, `|M| ≤ 2^14−1`, per-head exponent `E ∈ [−4, 40]`. `y` output Q.14 (int).

Renormalisation is **fused, 0 extra passes**: the shift `s` is chosen before the write from an exact bound `max|α·M| + round(max|k|·max|u|·2^−(14+E))` (`max|α·M|` is computed free during the pass that already touches every row); down-shift so the bound fits `2^14−1`, else exact up-shift. One pass per step: read row, apply step `t−1`'s pending `(α, k, u, s, E)`, write back, form `α_t·row` for `kᵀ`/`qᵀ`; `y_t` adds the correction `qᵀ round(k uᵀ)`; identity steps (`α=1 ∧ β=0` exactly) leave no pending; end-of-sequence drain pass (`(2048, 2048)` beats iff last step left pending work, else `(0, 0)`).

Equivalence (trained H128, 3 seeds × 2 P × 4 seqs × 8 heads = 61,440 head-steps; plus 4 synthetic tests incl. 30-step identity, 30-step decay-only up-shift, and final-identity `drain=(0, 0)`): `gdn_la_i16` matches `gdn_vec` (vectorised reference) on `y` every step, and matches `gdn_dense_ref` (numpy int64, two-pass) on `y`, per-step logical state **including pending**, flushed physical state, `E`, per-step bank ledger, and end-of-sequence drain formula — **0 mismatches**.

Datapath widths (**observed vs full-domain gap — freeze before M10b-route RTL**):
- Max observed over all **trained H128 traces** (`E ≤ 3`, signed bits): `kᵀ·αM` 31, `v−v_old` 18, `β·err` 33, `k·u` 31, pre-shift row `W` 21, `qᵀW` 33 (`34`-bit accumulators suffice on the observed trained traces only).
- Max observed in **synthetic `selftest.json`** (`vmax=32767`, `E ≤ 8`): `beta_err` reaches **39 bits** and `ku` reaches **36 bits**; declared domain extends to `E = 40`. Thus `34` bits is a trace observation, NOT a full-domain proof — M10b-route must freeze ≥40-bit widths (or golden-defined saturation/input bounds) before synthesis!
- Analytic: `|kᵀM| ≤ ‖k‖₁·2^14 ≤ √128·2^28 ≈ 2^31.5` (33 b) and same for `qᵀ·αM`. Synthetic 16-bit vs float GDN on dequantised inputs: `0.03–0.05 %` relative RMS.

Multiplies (exact **conditional datapath product** counts): **~113 k per head-step** for LA (`α·row`, pending `k·u`, decay, `kᵀ`, `qᵀ`, correction `2·d_k·d_v`, `β·err`; excludes the single scalar `max|k|·max|u|` bound product per step at line 699); DN tile: **0**.

## 3. Part 3 — trained C128 vs H128, 3 seeds (fresh draw 9001+P; raw counts in `report_tables.md` §A)

| | P=64 float | P=64 deployed | P=128 float | P=128 deployed |
|---|---|---|---|---|
| C128 (seeds 0/1/2) | **99.98 %** | **B16 99.97 %** (i32 99.97) | 95.37 % | **B16 95.41 %** (i32 95.42) [95.78, 93.06, 97.39] |
| H128 | 99.97 % | **LA-i16 99.97 %** | 94.94 % | **LA-i16 95.09 %** [94.10, 95.48, 95.68] |

(float = first 128 seqs, same subset as deployed; C128 P=64 float128 mean is `99.9756%` → `99.98%`.) B16 vs i32 argmax agreement `99.84–100 %`. The retrained checkpoints reproduce M10a's float recall on M10a's own draw (`7777+P`) **exactly in all 12 cells** (`report_tables.md` §A2), so training was deterministic and M10a's numbers stand.

**Executable state-memory ledgers** (4 seqs/P/seed, all layers/heads, reset → drain; `report_tables.md` §C):

| per head-step, P=64 | C128 unbuffered B16 | H128 LA-i16 |
|---|---|---|
| bytes (R+W+drain, 16 B/beat) | 8.3 / 10.2 / 8.7 KB | 65.7 KB (every seed) |
| rescale (fused-pass) rate | 6.4–15.6 % | n/a (0 extra passes) |
| conditional datapath multiplies | 0 | ~113 k |
| cycles (provisional model: 40-mul assumption) | ~520–635 | ~6,920 |

Physical state-SRAM byte ratio LA/DN: **`7.26×` pooled at P=64 (min seed `6.47×`)**, **`6.96×`** at P=128 (`min 6.23×`). **Attribution:** this byte ratio is driven by **top-K sparse-key access vs dense-key access** (enabled at all decay rates by lazy decay), not lazy decay alone. **Why a gate deadband cannot flip P3:** trained H128 has `b_zero = 0` and `ident = 0` (every step reads + writes); even if every H write were eliminated (100% identity), LA still reads the full `128`-row state every step for dense `q`-readout (`32,768 B/step` floor → **`~3.62×`** pooled over DN4's `~9.04 KB/step`). **Cycle ratio caveat:** the `12.3×` / `11.8×` cycle ratio is a **provisional model** pricing DN at `R + W` (zero control/reduction overhead) and H at `R + W + ceil(total_multiplies / 40)` (charging all counted multiplies serially against memory under a 40-multiplier assumption); actual latency comparisons must come from M10b-route RTL cycle counts.

**RTL verification package** `results/m10b_preroute/rtl_vectors/` (format in `FORMAT.md`):
- Trained seed-0 traces: `C128_s0_P{64,128}.npz` (2.1 / 3.5 MB), `H128_s0_P{64,128}.npz` (5.0 / 7.5 MB) — full integer stimulus per `(layer, head, seq, step)`, per-step `y_hash` & logical `state_hash`, per-step `beats_rw`, and for GDN also `phys_state_hash`, `pend_hash`, `flushed_phys_hash`, `drain_beats`, and `multiplies`.
- Directed edge-case traces: `directed_dn_edge.npz` (stale nonzero SRAM behind `valid=0`, same-step death+active-write, read-only death, mixed valid/invalid `K`, rescales) and `directed_gdn_edge.npz` (30-step identity window, 30-step decay-only up-shift window, final-identity `drain=(0,0)`).
- Python self-replay (`replay_rtl()` run live inside `--report` on all 6 `.npz` archives): **0 mismatches** across all fields (self-consistency through the same Python tile; independent Verilator and post-route gate-level replay is required in M10b-route).

## 4. Part 4 — FineWeb-Edu (`d_k=64`, 1 seed, 4,000 steps; 6 `prep.json` metadata fields match M8A)

Steps: **4,000** (16.38 M tokens; half of M8A/M9's 8,000-step budget because the contended 8-step pilot gave 1.53/1.57 s/step > 1.05 cutoff). DN4 (M8A arm, `d_k=64`, lr 3e-3) test PPL **71.57**; A4 BitNet-GDN (lr 4e-3) **62.04** — half-budget runs, not comparable to M8A/M9's 8,000-step PPL table (`62.08` / `52.90`).

**Lazy B16 on the trained DN4 (`d_k=64`; shift + ReLU² LUT FFN + ternary head preserved; only the state recurrence swapped):**

| | rows | i32 BPB | i16pre − i32 | B16 − i32 [95 % CI] | B16/i32 argmax | i16pre/i32 argmax | rescale/hs | deaths/hs | old-row uflow / rescale | λ range | e range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T=256 | 195 windows | 1.81639 | −0.00009 | **+0.00017** [−0.00055, +0.00089] | 93.75 % | 95.67 % | 8.41 % | 0.07 % | **806.8** (`19.7%` of `64²`) | [−977k, 793k] | [−15, 12] |
| T=2048 | 16 docs | 1.76239 | −0.00077 | **+0.00012** [−0.00053, +0.00074] | 93.32 % | 95.40 % | 8.31 % | 0.10 % | **835.0** (`20.4%` of `64²`) | [−982k, 800k] | [−15, 12] |

0 clips (M9 `i16pre` predicate: 0; B16 store bound max `16,384`), 0 λ saturations (`|λ| < 2^20`), LM-trace G2 (4 windows + 2 long docs, `81,920` head-steps at `d_k=64`): **0 mismatches**; unbuffered traffic `4.05–4.21 KB/head-step`. **Scope & honesty:** `P4` ran at **`d_k=64`** (1 seed, half budget), NOT the routed `d_k=128` width; raw old-row underflows (`54.2M` at T=256 over `67,175` rescales; `36.4M` at T=2048 over `43,544` rescales) and argmax drop (`95.4–95.7% → 93.3–93.8%`) are real element-level information loss alongside flat aggregate teacher-forced BPB (logit margins and free-running generation were not measured — claim **BPB-equivalence**, never token-identity; MQAR P2 parity is the retention evidence).

**Paired suffix NLL, identical targets `[1024, 2048)` × 16 FineWeb-Edu docs** (rolling exact-256-token history with recurrent *and* shift/conv history reset per target; secondary: single reset at 768; note `suffix_nll` calls the trained model forward, so P5 cannot attribute the DN4 result to B16):

| arm | full − 256-history (nats/token) [doc-bootstrap 95 % CI] | docs better with full | full − reset@768 |
|---|---|---|---|
| A4 BitNet-GDN | **−0.00226** [−0.00330, −0.00127] | 14/16 | −0.00060 [−0.00092, −0.00030] |
| DN4 | **+0.00310** [−0.000024, +0.00632] | 3/16 | +0.00167 [+0.0000002, +0.00357] |

> **Paper wording (main text):** *"On identical suffix targets from 16 FineWeb-Edu documents, at one seed and 4,000 training steps, full history reduced A4 NLL by 0.00226 nats/token relative to a fresh rolling 256-token history (95% document-bootstrap CI −0.00330 to −0.00127; 14/16 documents improved). For DN4, full-minus-256 NLL was +0.00310 (−0.000024 to +0.00632; 3/16 improved; reset-768 CI [+2e−7, +0.00357]). We found no evidence of a DN4 benefit from history beyond 256 tokens under this protocol; point estimate is slightly harmful. We claim associative recall and edge silicon, not long-context language modeling."*

## 5. What this does and does not establish

- **Establishes:** an executable, bit-exact (vs two independent references), `int16`-storage, multiplier-free unbuffered lazy-decay tile (`dn_unbuf_b16`) with bounded shifts, exact `dead_rule` semantics and non-wrapping `λ`, at deployed MQAR recall indistinguishable from `int32` and from an executable 16-bit lookahead GDN (`gdn_la_i16`) at `d_k=128`; **`7.26×`** fewer physical state-SRAM bytes (`6.96×` at `P=128`) and `0` vs `~113 k` conditional datapath multiplies per head-step on native traces; BPB-equivalent numerical portability to a `d_k=64` LM at both lengths.
- **Does not establish:** silicon energy (no P&R, no SRAM macro characterization), whole-model traffic/energy (conv4, gates, projections, FFN, head, idle leakage excluded on both sides), LM portability at routed `d_k=128`, or that DN4's state helps on language beyond 256 tokens (`P5` says it does not at this budget).

## 6. Threats / honest caveats

1. **P3 is a state-memory ledger only**; the `12.3×` cycle ratio is a provisional 40-multiplier model (`R + W + ceil(total_multiplies / 40)` vs `R + W`) that charges all counted multiplies serially and omits DN control/reduction overhead. Whole-model MQAR energy and RTL cycle counts are owed in M10b-route.
2. **Ledgers/G2 cover 4 sequences per P per seed** (`122,880` head-steps), not all 128; recall covers 128.
3. **Trained H128 writes every step** (`0` exact-identity steps). Even at 100% identity, LA's dense query read leaves a `~3.62×` byte floor over C128; M10a's `J128` native LA used `65,079 B/head-step` at `90.1%` P=128 recall (below the 93% floor).
4. **Old-row underflow is large and real:** each DN rescale rounds many small old mantissas to `0` (`1,193.1`/rescale = `7.3%` of `128²` on C128 s0 P=64; `806.8`/rescale = `19.7%` of `64²` on LM T=256; `835.0`/rescale = `20.4%` on LM T=2048). Recall and aggregate BPB stay flat, but retained information is lost — the price of a single per-head exponent.
5. **LM argmax agreement & scope:** `P4` ran at `d_k=64` (1 seed, 4,000 steps; first DN4 LM launch inherited M10a's zero-safe top-K STE, was killed after ~3 min before its first 200-step log line, and relaunched with original M4 STE per `logs/timeline.txt`). B16 agrees with `i32` on `93.3–93.8%` of next-token argmaxes vs `95.4–95.7%` for `i16pre`; logit margins and free-running generation were not measured.
6. **Finite-width RTL contract:** GDN `34`-bit accumulators are an observed maximum on trained traces (`E ≤ 3`), NOT a full-domain proof (synthetic `vmax=32767` hits 39-bit `beta_err` / 36-bit `ku`; declared `E ∈ [−4, 40]`). DN `cmin/cmax + δ'` reaches 31–33 signed bits (`max_abs_dlp = 9.44×10⁸` MQAR / `4.13×10⁹` LM) and must widen before adding. Freeze both before M10b-route synthesis.
7. **Empty `logs/eval_chain.log` (0 bytes):** stdout redirect artifact of the backgrounded `launch_eval.sh` wrapper (each sub-lane logged to its own `logs/eval_*.log`).
8. **Training under 4-lane contention** was slower than M10a (C128 `2,731–3,210 s`), irrelevant to results (float recall reproduces M10a bit-for-bit on all 12 cells).

## 7. Reproduce (boat VM for training/eval; local verification-only for selftest/replay/manifest)

```bash
# from the repo root on a boat.dev VM (~/venv = torch 2.15.0+cpu, numpy, datasets, tokenizers):
bash results/m10b_preroute/launch_train.sh   # prep, pilots, C128/H128 x 3 seeds, DN4 + A4 FineWeb
bash results/m10b_preroute/launch_eval.sh    # --self-test -> mq/lm evals -> --augment-rtl -> --report -> --manifest -> --verify-manifest
```
