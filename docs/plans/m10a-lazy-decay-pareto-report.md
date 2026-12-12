# M10a — Lazy-Decay Block-Exponent `O(K)` State, Iso-Recall Pareto (`d_k ∈ {32, 64, 128}`), Bit-Exact Dense-Replay vs. Pass-Fused 16-bit GDN Transaction Audit

**Date:** 2026-12-02 · **VM:** `bx_ezp3xb29` (boat.dev `large`, 8 vCPU / 16 GB, name `m10a-lazy-decay`) · **No other VM touched** (`bx_xae4e3df` and the M9 VM were not accessed) · **0 local compute**: all Python/NumPy/PyTorch ran on the VM, including `--report`. **No Sky130 place-and-route** was done, per the brief.

## 0. Verdict (pre-registered gates, evaluated verbatim)

| gate | criterion | measured | verdict |
|---|---|---|---|
| **G1** lazy-decay accuracy & stability | `|acc(lazy-i16) − acc(int32)| ≤ 0.5 pp`, P ∈ {16,32,64,128}, d_k ∈ {32,64,128}, 0 uncounted clips, rescale rate measured | **max 0.05 pp** on DN4_conv4 (all 3 d_k, all P, 8 checkpoints), **max 0.12 pp** across every DN4 arm incl. DN4_shift (14 trained checkpoints + M6). Max stored \|M\| = 16384 = 2^14 every time; dense replay asserted `max|M| ≤ B_h ≤ 2^14` on every audited step; **0 clips**. Rescale rate 6.4–15.0 % of head-steps, every one counted | **PASS** |
| **G2** bit-exact dense replay vs sparse | 0 state/output hash mismatches, int32 and lazy-i16, ≥ 1,000 trained head-steps | **55,296 trained head-steps per arithmetic** (14 trained DN4 models; note `part1/g2_m6` replays the same checkpoint as `S32_s0` and is not double-counted) + self-test: **0** y mismatches, **0** state-digest mismatches, **0** sparse-vs-vectorised-forward mismatches, **0** steps where the buffered sparse simulator ledger ≠ the frozen formula; FNV-64 dense == sparse for every model. *(Caveat: `g2_for_model` drew `n=1` seq independently rather than slicing the 256-seq eval draw; only the K-row buffered schedule passed G2 — unbuffered counts are inferred and an executable extrema tile is qualified in M10b-pre.)* | **PASS** (buffered schedule) |
| **G3** iso-recall traffic dominance | smallest d_k where lazy DN4_conv4 matches NativeGDN_16bit at P=64 (≤ 1.5 pp or ≥ 95 %); PASS ≥ 2.0× physical state bytes/head-step vs frozen pass-fused 16-bit GDN on Trace A and Trace B (incl. quantised-gate GDN); KILL < 1.5× | **selected d_k = 32**: lazy DN4_conv4 **95.3 %** vs GDN+shift 16-bit **94.3 %** (n=2 each; DN is +1.0 pp, satisfies both clauses). Logical state byte ratios vs frozen `gdn_v2`: **Trace A 3.25×**, **Trace B continuous-gate 3.88×**, **Trace B quantised-gate 3.84×** → min **3.25×** | **PASS** (logical traffic) |
| **G3 stretch** | ≥ 4.0× at d_k = 128 | min over Trace A / B-continuous / B-quantised = **7.97×** buffered (`11,767` vs `93,725–98,304` B/head-step); **7.00×** unbuffered Trace A (`13,393` vs `93,725`) / **7.34×** Trace B | **PASS** (logical traffic) |

**Authorisation:** G3 passes, so **M10b-pre (pre-route qualification) → M10b (post-route Sky130HD)** is authorised. Route **`d_k = 128`, 8 value lanes, unbuffered extrema `dn_head_tile_v2` (`B=16/3-term`, saturating `λ` + `state-dead` guard) vs. bit-exact lookahead `16-bit` `gdn_head_tile_v2`** (holding P&R until both implementations pass trained-checkpoint replay and the non-MQAR LM portability check). Do **not** treat the `3.25×` at `d_k = 32` as robust to every schedule (`1.80×` under post-hoc unbuffered `LA_lazy`); **`d_k = 128` is the robust high-recall selling point (`95.1%` vs `94.9%` at `P=128` OOD; `≥ 4.63×` under every sensitivity)**.

### What changed versus the brief's premises (honest corrections)

1. **"82.9 % no-decay" was a layer-0-only statistic.** Over all 4 layers, the M6 DN4S checkpoint takes α = 1 on only **20.8 %** of head-steps. On `C128` (`P=64`, this MQAR config only), layer-0 no-decay is `100% / 50% / 100%` across seeds 0/1/2 (mean `83.3%`), while layers 1–3 are `0%` in all three (`20.8%` overall). Thus M6's RTL audit (layer 0 only) mispredicted all-layer traffic; lazy decay removes that layer-0 trace-luck dependence. *(Note: the `9.01×` modeled byte drop from `dn_eager` `106,005` to `dn_lazy_buf` `11,767` combines **`4.50×`** logical row reduction [`207.04 → 45.96`] with **`2×`** row-width compression [`32 → 16` bits].)*
2. **The native no-shift GDN does not learn MQAR here** (G128: 3.5 % at P=64; Q128: 3.2 %). That replicates M6's `FPGDNN` (3.8 %). The brief's "FP-GDN" with the −14.8 pp lead is M6's `FPGDNS` (GDN + the 1-token shift). I discovered this mid-run (G128/Q128 loss stuck at ≈ 4.1 at step 1300), pulled the remaining no-shift GDN jobs from the live queue, and replaced them with **H (GDN+shift)** and **J (quantised-gate GDN+shift)**, which do learn (99.9 % at P=64, d_k = 128). All G3 numbers use H/J. The two no-shift runs are kept as a labelled 1-seed negative replication only.
3. **With conv4, DN4 no longer trails GDN at d_k = 32.** DN4_conv4 reaches 95.3 % against GDN+shift's 94.3 % at P=64. The −14.8 pp gap was DN4_**shift** (76.0 % here), not a d_k problem. The iso-recall point therefore lands at the cheapest shape, d_k = 32.
4. **Lazy decay costs rescale passes, and they are not rare.** 6.4–15 % of head-steps trigger a whole-head rescale, because trained layers 1–3 decay on every step, often strongly. Every one is counted at d_k R + d_k W. At d_k = 32, rescale passes are ~34 % of the lazy ledger's rows (8.4 of 24.7 rows/head-step).

## Run log / budget

- VM created 07:53:54 UTC, stopped 11:36:09 UTC (**3 h 42 min**; target was 2–3 h). Queue ran 07:59:39 → 11:34:57 with 4 lanes × `OMP_NUM_THREADS=2`. `boat stop bx_ezp3xb29` completed; `boat info` shows `"state":"stopped"`, `stoppedAt 2026-12-02T11:36:09Z`.
- The pilot (`logs/pilot.jsonl`, about 1 min, 4 lanes) measured 0.65–1.47 s/step at P=32. Real runs took 15–30 min of training plus 0.3–7 min of eval (`train_s` / `eval_s` in each JSON). The overrun came from (a) the mid-run swap to the H/J families and (b) adding third seeds.
- **Seeds:** 2 seeds for every cell. **3 seeds** for the d=256 frontier cells C64, C128, H64, H128, J64, J128. The d_k = 32 cells (including the G3-selected C32/H32/J32) have **2 seeds**: G3 selected d_k = 32 only after the third-seed jobs were already queued for d=256. No headline number is single-seed. G128/Q128 (n=1) are a negative replication only.
- 38 run JSONs in `results/m10a_lazy_decay/runs/`. `.pt` weights stayed on the VM; none were synced.



## 1. What was built (design, frozen before trained traces were analysed)

Everything is in `tools/bench_m10a_lazy_decay_pareto.py`. MQAR protocol, models, curriculum, training, and the integer forward's building blocks are imported **read-only** from `tools/bench_m4_int8_shift_deltanet.py`, `tools/bench_m8b_mqar_anatomy_hybrid.py` and `tools/bench_m6_fair_mqar.py`. The script makes one process-level patch: `m4.tern_topk := m8b.tern_topk_safe`. Every DN4 arm (shift and conv4) therefore uses the same zero-safe STE. Hard top-K values are identical; only the soft-path epsilon differs.

### 1.1 Lazy-decay `int16` state (`dn_head_tile_v2` arithmetic)

Per head, `S_eff = M · 2^λ`. Here `M ∈ int16^{d_k×d_v}` with `|M| ≤ 2^14`, and `λ` is an **int32 Q.16 log2 accumulator** (one 32-bit register per head).

- **Decay (0 row accesses):** `λ += LOG2A[level]`. LOG2A is a 17-entry ROM of `round(log2(1−δ)·2^16)` for DN4's fixR levels, plus the exact no-decay level (0). No multiply, and the state SRAM is never touched.
- **Why λ is not the gain-table index.** If decay snapped `(e_h, f_h)` straight to a coarse grid, a trained `α = 0.996` (log2 = −0.0056 octaves) would round to "no decay" on every step, and decay would silently vanish. So λ is accumulated at 2^-16-octave resolution. It is rounded to the `1/B`-octave grid only when a gain is applied: `λ_q = rs(λ, 16 − log2 B)`, `e = λ_q >> log2 B`, `f = λ_q & (B−1)`.
- **Read:** `y = rs( Σ_{i∈q} ±M[i,:] · g(f) · 2^{e−m} )`, with `m = log2 K`. Only the K q-rows are read. `g(f) ≈ 2^{f/B}` is an optimal `NT`-term signed-power-of-two (CSD) constant, applied as shifts plus adds with one final rounding.
- **Write:** `δ' = δ · g⁻¹(f) · 2^{−e}` (CSD shifts), added to only the K k-rows.
- **Anti-scan overflow trigger, `O(K)`:** rows that weren't written are unchanged and already ≤ 2^14, so only the K freshly written rows can overflow. The check is a max over those K rows, which are already on the wire. No whole-head max scan happens on normal steps.
- **Rescale (counted):** if a written row exceeds 2^14, do `M >>= s + h` and `λ += s + h`, where `s` is the minimal shift and `h` is the headroom. This costs **d_k reads + d_k writes** and is counted in every ledger. A λ-underflow guard does a whole-head shift when `−e > 30`; it is also counted (`pre`).
- **Tracked bound `B_h`:** one 16-bit register per head. It holds the monotone max of written-row maxima and is reset to the exact max during each rescale pass. The dense replay asserts `max|M| ≤ B_h ≤ 2^14` on every step, which is the "0 uncounted clips" audit.
- **Initial exponent:** `e0 = 4`, a static design constant.

### 1.2 Arithmetics compared on the same trained DN4 checkpoints

| tag | state | decay | notes |
|---|---|---|---|
| `int32` | int64-held Q16 | eager `S − rs(S,k1) − rs(S,k2)` | `int_fwd2('i32')` is bit-exact to `m8b.int_fwd('i32')` (self-test) |
| `eager-i16` | M8B block-exp int16 | eager | `m8b.int_fwd('i16')`, read-only reuse. Needs a whole-head max scan every step. Evaluated at P=64 only (cost) |
| `lazy-i16` | §1.1 | lazy (scalar λ) | this milestone |

### 1.3 Frozen transaction ledgers (rows per head-step)

Row width: `d_v × 16 bit = 2·d_k` bytes for every 16-bit design, `4·d_k` bytes for eager-int32. `U = |k ∪ q|`. "act" means β > 0.

| design | β = 0, α = 1 | β = 0, α < 1 | β > 0, α = 1 | β > 0, α < 1 | + per whole-head pass |
|---|---|---|---|---|---|
| **`dn_lazy_buf`** (v2, K-row on-chip buffer) | K R | K R | U R + K W | U R + K W | +d_k R + d_k W (overflow step: the K W are subsumed) |
| `dn_lazy_nobuf` (0-row buffer) | K R | K R | (U+K) R + K W | (U+K) R + K W | same |
| `dn_eager` (M6 v1 + β-write-gating + fused v_old/y, **32-bit rows**) | K R | d_k R + d_k W | U R + K W | d_k R + d_k W | — |
| `dn_dense_replay` (visit all rows, same lazy arithmetic) | d_k R | d_k R | 2d_k R + d_k W | 2d_k R + d_k W | +d_k R + d_k W |
| **`gdn_v2`** (FROZEN pre-registered hostile control) | d_k R | d_k R + d_k W | 2d_k R + d_k W | 2d_k R + d_k W | — |
| `gdn_v2_LA` (stricter, post-hoc) | d_k R | d_k R + d_k W | d_k R + d_k W | d_k R + d_k W | (+1 flush/sequence) |
| `gdn_v2_LA_lazy` (LA + lazy scalar decay in GDN too; analytic) | d_k R | d_k R | d_k R + d_k W | d_k R + d_k W | — |

The table counts rows. In the next three paragraphs, R and W are the bit-exact Python row-SRAM simulators of these schedules.

**`gdn_v2` (frozen).** A β > 0 step needs `v_old = kᵀ(αS)` before any row can be updated, so the minimal exact schedule with two separate passes is one read pass plus one RMW pass: **2 d_k R + d_k W = 3 d_k, not 4 d_k**. The `y = qᵀS_new` accumulation rides on the RMW pass. β = 0 & α < 1 is a single fused RMW pass; β = 0 & α = 1 is a single read pass. The simulator `gdn_sched_v2`, run on an integer fixed-point GDN with 40% α=1 and 40% β=0, is **bit-exact** in `y` and `S` against the dense reference. Its per-step counts equal this table (`selftest.json`).

**`gdn_v2_LA` (stricter than the brief).** Step t's rank-1 write is deferred into step t+1's single pass: read row i, apply the pending `(α_{t−1}, k_{t−1}, u_{t−1})` update, write the row back, and accumulate `k_tᵀ(α_t S)` and `q_tᵀ(α_t S)` from the same row. `y_t` then adds `q_tᵀ rs(k_t u_tᵀ)` from registers. This gives **d_k R + d_k W per step**, and it is also bit-exact in the simulator (`gdn_sched_la`, including the end-of-sequence flush). The pre-registered gate is evaluated against frozen `gdn_v2`. `LA` and `LA_lazy` are reported as sensitivity analyses, because a hostile reviewer will find them.

`analytic_step()` / `dn_ledger()` / `gdn_ledger()` hold the formulas. The G2 audit checks every simulated DN step's (R, W) against `analytic_step()`.

### 1.4 G2 audit (dense replay vs sparse schedule)

For each trained DN4 model (sequence 0 of the P=64 eval set, all 4 layers, all heads) and for each arithmetic (`int32` and `lazy-i16`):

- **Dense replay** (`dense_head`): dense ternary k/q vectors, full-matrix decay/update/readout, every row touched every step. Its overflow trigger is a full-matrix max, and it asserts `max|M| ≤ B_h ≤ 2^14`.
- **Sparse schedule** (`sparse_head`): an explicit row SRAM with read/write counters. Only rows in k ∪ q, plus counted whole-head passes, are touched. It has a K-row buffer and a y accumulator.
- **Vectorised forward** (`mix_i32` / `mix_lazy` inside `int_fwd2`): the per-layer mixer output that actually drives the model's accuracy.

Per step, `y` and the state are compared exactly, and a blake2b-64 digest is taken. A FNV-1a-64 hash is chained over the per-step digests. That chain is a fingerprint; the exact array compare is the actual test. The simulated ledger is compared to the analytic ledger on every step.

### 1.5 Models (Part 2)

d=192/H=6 for d_k=32; d=256/H=4 for d_k=64; d=256/H=2 for d_k=128. All models have 4 layers, K=8, and use the M4/M6/M8B MQAR protocol: 1,500 steps, lr 2e-3, B=32, curriculum {4,8}→{8,16}→{16,32}→{16,32,64}. Eval uses **fresh draws with rng seed 7777+P**: 256 sequences for float, and the first 128 sequences for every integer / 16-bit mode.

| tag | family |
|---|---|
| `C<dk>` | **DN4_conv4**: 0-mul DN4 + ternary causal 4-tap conv on q/k/v (int32, eager-i16 @P=64, lazy-i16) |
| `S<dk>` | DN4_shift: 0-mul DN4 + M4 half-channel 1-token shift (int32, lazy-i16) |
| `F<dk>` | FloatDN4_conv4: float DN4 + float conv4 (float only) |
| `H<dk>` | **NativeGDN_conv4 + shift**: `m4.FPGDN` (float conv4 + SiLU, continuous gates) + M6's 1-token shift (= M6 `FPGDNS`). Float32 and 16-bit block-exp state |
| `J<dk>` | **QGateGDN_conv4 + shift**: same as H, with gates trained through DN4's STE quantisers (α ∈ fixR levels ∪ {exactly 1}, β ∈ {2^-j} ∪ {exactly 0}). Float32 and 16-bit |
| `G128`, `Q128` | no-shift GDN (continuous / quantised gates). **1 seed each, negative replication only** (§5.1) |

GDN 16-bit state (`gdr_patched`): sequential recurrence. After every step the state is rounded to a per-head block-exponent int16 mantissa (`|mant| ≤ 2^14`, round-to-nearest). Gates and multiplies stay float, as a dense GDN with multipliers would have them. This is **generous to GDN**: its ledger charges no renormalisation passes. Gate traces count α as exact unity if `1−α < 2^-17`, and β as exact zero if `β < 2^-17` (what a 16-bit gate register would hold).

## 2. Part 1: lazy-decay falsification first (M6 `fair_DN4S_s0` checkpoint + synthetic traces)

### 2.1 CSD grid × rescale headroom (M6 ckpt, d_k=32, 128 seqs, eval seed 7777+P)

int32 reference: P=16 99.02 %, P=32 94.17 %, P=64 71.15 %, P=128 37.30 % (`part1/m6_base.json`).

| grid (bins B, CSD terms) | max rel. gain error | headroom h | max \|lazy − int32\| pp over P | rescales / head-step (P=64) |
|---|---|---|---|---|
| B=4, 2-term | 6.07 % | 1 | 0.07 | 0.194 |
| B=4, 3-term | 1.65 % | 1 | 0.04 | 0.193 |
| B=8, 2-term | 6.07 % | 1 | 0.04 | 0.193 |
| B=8, 3-term | 1.65 % | 1 | 0.02 | 0.193 |
| B=16, 2-term | 7.70 % | 1 | 0.07 | 0.193 |
| B=16, 3-term | 1.65 % | 1 | 0.07 | 0.193 |
| B=4, 2-term | | 2 | 0.05 | 0.150 |
| B=4, 2-term | | 4 | 0.07 | 0.106 |
| **B=4, 2-term (LOCKED)** | 6.07 % | **6** | **0.09** | **0.083** |
| B=4, 2-term | | 8 | 0.17 | 0.069 |

**Locked config:** `--bins 4 --terms 2 --headroom 6 --e0 4`. This is the simplest grid within ≤ 0.2 pp of int32: a 4-entry quarter-octave table, 2-term CSD, 0 multiplies. h=6 sits at the knee: rescales fall 2.3× versus h=1 while every P stays within 0.09 pp. h=8 touched 0.17 pp, too close to the 0.2 pp bar.

**Honest numeric caveat.** Two separate error sources apply: **bin-quantisation of `λ`** (`±9%` gain error at `B=4` vs `±2.2%` at `B=16`) plus **CSD approximation error** (`6.07%` 2-term vs `1.65%` 3-term). On synthetic traces with decay present (`part1/synth_*.json`, exact real-arithmetic reference), `B=4/2-term` has **≈ 11–12 % relative RMS output error**, versus ≈ 0.003 % for int32 and **≈ 2.0–2.2 % for `B=16/3-term`**. At `d_k=128`, 100% decay, rescale rates are nearly equal but not identical (`0.04138` for B4 vs `0.04156` for B16). MQAR argmax is insensitive to this (G1 holds at 0.05 pp), but softer tasks such as LM perplexity may not be. **Decision for M10b-pre: qualify `B=16 / 3-term` on trained checkpoints and on a real FineWeb-Edu LM before routing.** The pre-registered "simplest grid" rule picked B=4 and is kept for this historical M10a report.

### 2.2 Synthetic stress (16 seqs × 512 tokens × 2 heads, K=8, P(β=0)=0.5, locked config)

| d_k | P(α<1) | levels | lazy rel. RMS err | rescales / head-step | steps between rescales | lazy rows | eager rows | gdn_v2 rows | gdn_v2_LA_lazy rows |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 0 % | — | 1.5 % | 0.002 | 512 | 15.2 | 15.1 | 64.3 | 48.1 |
| 32 | 50 % | all 16 | 11.2 % | 0.022 | 45 | 16.2 | 39.6 | 72.0 | 47.9 |
| 32 | 100 % | all 16 | 11.0 % | 0.042 | 24 | 17.3 | 64.0 | 79.8 | 47.8 |
| 128 | 0 % | — | 1.4 % | 0.002 | 512 | 16.2 | 15.7 | 255.7 | 191.9 |
| 128 | 50 % | all 16 | 11.1 % | 0.022 | 45 | 21.3 | 134.5 | 287.8 | 192.0 |
| 128 | 100 % | all 16 | 11.0 % | 0.041 | 24 | 26.0 | 256.0 | 319.9 | 191.9 |
| 128 | 100 % | δ ≤ 1/16 | 11.7 % | 0.006 | 171 | 17.2 | 256.0 | 319.8 | 191.8 |

At 100 % decay, eager DN degrades to a dense scan (256 rows at d_k=128), while lazy stays at **26 rows**, a structural **9.8×** over eager and **7.4×** over the strictest dense GDN. The trained models rescale 2–4× more often than these synthetic traces (§3.2); the trained number is the one used in G3.

### 2.3 G2 on the M6 checkpoint

6,144 trained head-steps (seq 0, P=64, 4 layers × 6 heads) for each arithmetic. **0 / 0 / 0 / 0 mismatches** (y, state, vs vectorised, ledger). FNV-64: int32 `1b3a863bc91533c1` = `1b3a863bc91533c1`; lazy `6ad651e60b904578` = `6ad651e60b904578`. 505 rescales were inside the audited window. Sparse-schedule rows per head-step: **lazy 17.6** (16-bit) vs **eager int32 53.2** (32-bit rows).

## 3. Part 2: recall (fresh eval draws, rng seed 7777+P; mean [min, max] over seeds)

### 3.1 P=64 and P=128 OOD (headline modes; full table with every mode in `results/m10a_lazy_decay/report_tables.md` §A)

| family (mode) | d_k=32 P=64 | d_k=32 P=128 | d_k=64 P=64 | d_k=64 P=128 | d_k=128 P=64 | d_k=128 P=128 |
|---|---|---|---|---|---|---|
| **DN4_conv4 lazy-i16** | **95.3** [94.8, 95.9] n=2 | 67.3 [66.8, 67.8] | **98.6** [97.1, 99.6] n=3 | 77.5 [71.1, 83.2] | **100.0** [99.9, 100.0] n=3 | **95.1** [92.8, 96.8] |
| DN4_conv4 int32 | 95.3 | 67.3 | 98.6 | 77.5 | 100.0 | 95.1 |
| DN4_conv4 eager-i16 (M8B) | 95.3 | — | 98.6 | — | 100.0 | — |
| DN4_shift lazy-i16 | 76.0 [71.7, 80.3] n=2 | 40.7 | 92.1 [91.9, 92.3] n=2 | 58.3 | 76.0 [54.4, 97.6] n=2 ⚠ | 57.0 |
| FloatDN4_conv4 (float) | 99.8 n=2 | 90.9 | 100.0 n=2 | 94.3 | 100.0 n=2 | 96.4 |
| **GDN+shift 16-bit** (H) | **94.3** [94.1, 94.4] n=2 | 63.2 | **99.0** [98.0, 99.6] n=3 | 80.3 [73.1, 85.1] | **99.9** [99.9, 100.0] n=3 | 94.9 [93.9, 95.5] |
| GDN+shift float32 (H) | 94.4 | 62.9 | 98.9 | 80.7 | 99.9 | 94.8 |
| **QGate-GDN+shift 16-bit** (J) | 91.1 [90.2, 92.0] n=2 | 56.1 | 98.4 [96.2, 99.7] n=3 | 78.6 | 99.8 [99.6, 99.9] n=3 | 90.1 [88.7, 90.8] |
| GDN no-shift 16-bit (G128, n=1, negative) | — | — | — | — | 3.5 | 1.9 |
| QGate-GDN no-shift 16-bit (Q128, n=1, negative) | — | — | — | — | 3.2 | 2.1 |

Findings:
- **Quantisation cost is now small with conv4.** DN4_conv4 sits within 4.5 pp of FloatDN4_conv4 at P=64, d_k=32 (95.3 vs 99.8), and the gap closes to 0 at d_k=128. At P=128 OOD the 0-mul DN4 still trails its float twin: by 23.6 pp at d_k=32 and 1.3 pp at d_k=128.
- **DN4_conv4 ≥ native GDN at iso-shape, every d_k, at P=64 and P=128, except d_k=64**: −0.4 pp at P=64 and −2.8 pp at P=128, both inside the seed ranges.
- **Quantised-gate GDN (J) loses 3.2 pp at d_k=32 and 4.8 pp at d_k=128 P=128** relative to continuous-gate GDN. Fable's Trace-B concern is real in the opposite direction: quantising GDN's gates buys almost no gate sparsity (§3.2) and costs recall.
- **⚠ DN4_shift at d_k=128 is unstable.** One seed reached 97.6 % and the other 54.4 % at P=64. With the shift mixer, wide heads do not train reliably in 1,500 steps; conv4 fixes it (3/3 seeds ≥ 99.9 %).
- **16-bit state costs GDN nothing** (float32 vs 16-bit block-exp agree to ≤ 0.4 pp), and lazy-i16 costs DN4 nothing (≤ 0.12 pp vs int32).

### 3.2 Gate occupancy (the traces the ledgers are computed on, P=64)

| trace | P(α = 1 exactly) | P(β = 0 exactly) | mean \|k ∪ q\| (β>0) | rescales / head-step |
|---|---|---|---|---|
| A: DN4_conv4 d_k=32 (n=2) | 0.167 | 0.403 | 14.00 | 0.150 |
| A: DN4_conv4 d_k=64 (n=3) | — | — | — | 0.120 |
| A: DN4_conv4 d_k=128 (n=3) | 0.208 | 0.106 | 14.81 | 0.100 |
| B: GDN+shift d_k=32 (continuous) | 0.080 | 0.000 | — | — |
| B: QGate-GDN+shift d_k=32 | 0.219 | 0.020 | — | — |
| B: GDN+shift d_k=128 (continuous) | 0.049 | 0.000 | — | — |
| B: QGate-GDN+shift d_k=128 | 0.130 | 0.014 | — | — |

The continuous-gate GDN hits α = 1 (within a 16-bit register) on 5–8 % of steps, from saturated sigmoids, and **never** hits β = 0. Quantised-gate training raises α = 1 to 13–22 % but β = 0 to only 1.4–2.0 %. Dense GDN pays its write pass on ~98–100 % of steps either way.

## 4. Part 3: frozen ledgers, Pareto frontier, break-even

### 4.1 Iso-recall Pareto frontier (P=64 recall; rows and bytes per head-step; bytes per layer-token = H × bytes/head-step)

| design | d_k | H | recall P=64 | recall P=128 | state B/layer | R/hs | W/hs | **B/head-step** | B/layer-token | rescale/hs |
|---|---|---|---|---|---|---|---|---|---|---|
| **DN4_conv4 lazy-i16 (buf K)** | 32 | 6 | 95.3 | 67.3 | 12,324 | 16.37 | 8.37 | **1,583** | 9,497 | 0.150 |
| DN4_conv4 lazy-i16 (no buf) | 32 | 6 | 95.3 | 67.3 | 12,324 | 19.94 | 8.37 | 1,812 | 10,871 | 0.150 |
| DN4_conv4 eager int32 (M6 v1 + β-gate) | 32 | 6 | 95.3 | 67.3 | 24,576 | 28.49 | 27.34 | 7,147 | 42,880 | — |
| DN4_conv4 dense replay (lazy arith.) | 32 | 6 | 95.3 | 67.3 | 12,324 | 55.88 | 23.88 | 5,105 | 30,628 | 0.150 |
| GDN+shift `gdn_v2` (frozen) | 32 | 6 | 94.3 | 63.2 | 12,294 | 64.00 | 32.00 | **6,144** | 36,864 | — |
| GDN+shift `gdn_v2_LA` | 32 | 6 | 94.3 | 63.2 | 12,294 | 32.00 | 32.00 | 4,096 | 24,576 | — |
| QGate-GDN+shift `gdn_v2` | 32 | 6 | 91.1 | 56.1 | 12,294 | 63.38 | 31.48 | 6,071 | 36,425 | — |
| QGate-GDN+shift `gdn_v2_LA_lazy` | 32 | 6 | 91.1 | 56.1 | 12,294 | 32.00 | 31.38 | 4,056 | 24,336 | — |
| **DN4_conv4 lazy-i16 (buf K)** | 64 | 4 | 98.6 | 77.5 | 32,792 | 21.03 | 12.99 | **4,354** | 17,416 | 0.120 |
| GDN+shift `gdn_v2` | 64 | 4 | 99.0 | 80.3 | 32,772 | 128.00 | 64.00 | 24,576 | 98,304 | — |
| GDN+shift `gdn_v2_LA` | 64 | 4 | 99.0 | 80.3 | 32,772 | 64.00 | 64.00 | 16,384 | 65,536 | — |
| **DN4_conv4 lazy-i16 (buf K)** | 128 | 2 | 100.0 | 95.1 | 65,548 | 26.85 | 19.11 | **11,767** | 23,534 | 0.100 |
| DN4_conv4 lazy-i16 (no buf) | 128 | 2 | 100.0 | 95.1 | 65,548 | 33.20 | 19.11 | 13,393 | 26,787 | 0.100 |
| DN4_conv4 eager int32 | 128 | 2 | 100.0 | 95.1 | 131,072 | 104.31 | 102.73 | 106,005 | 212,011 | — |
| GDN+shift `gdn_v2` | 128 | 2 | 99.9 | 94.9 | 65,538 | 256.00 | 128.00 | 98,304 | 196,608 | — |
| GDN+shift `gdn_v2_LA` | 128 | 2 | 99.9 | 94.9 | 65,538 | 128.00 | 128.00 | 65,536 | 131,072 | — |
| QGate-GDN+shift `gdn_v2` | 128 | 2 | 99.8 | 90.1 | 65,538 | 254.21 | 126.21 | 97,388 | 194,775 | — |

State-byte pricing: lazy-i16 = H·d_k²·2 + H·(4 B λ + 2 B B_h); GDN 16-bit block-exp = H·d_k²·2 + H·1. Lazy DN carries 5 B/head more scalar state than the GDN block-exp (6 B: λ + B_h, vs 1 B), i.e. +0.24 % (d_k=32) to +0.02 % (d_k=128) of state bytes. The K-row on-chip buffer is **K·d_v·2 B = 512 B (d_k=32) to 2 KB (d_k=128)** of registers per head-tile. The no-buffer rows show what happens without it: +14 % bytes at both d_k=32 and d_k=128.

Cross-d_k reading, per layer-token at the same total width class. To reach ≥ 95 % at P=64, GDN needs d_k=64 (98,304 B/layer-token frozen, 65,536 with LA). DN4_conv4 gets there at d_k=32 (9,497 B/layer-token). That is **6.9–10.4×** cheaper per layer-token, but GDN at d_k=64 over-delivers recall (99.0 %), so I don't use it as a gate number.

### 4.2 G3 ratios at the selected d_k = 32 (physical bytes/head-step, ALL reads + writes + rescale passes)

| dense control | Trace A (DN4 gates) | Trace B continuous GDN (H32) | Trace B quantised-gate GDN (J32) |
|---|---|---|---|
| **`gdn_v2` (FROZEN, pre-registered)**, lazy buffered | **3.25×** | **3.88×** | **3.84×** |
| `gdn_v2`, lazy unbuffered | 2.84× | 3.39× | 3.35× |
| `gdn_v2_LA` (stricter, post-hoc), buffered | 2.48× | 2.59× | 2.57× |
| `gdn_v2_LA`, unbuffered | 2.17× | 2.26× | 2.24× |
| `gdn_v2_LA_lazy` (GDN also lazy-decays), buffered | 2.07× | 2.59× | 2.56× |
| `gdn_v2_LA_lazy`, unbuffered | **1.80×** | 2.26× | 2.24× |

At d_k = 128 (stretch), the same table runs from **7.97×** (frozen, Trace A) down to **4.63×** (LA_lazy, unbuffered, Trace A). Every cell is ≥ 4×.

### 4.3 Break-even curve (analytic, frozen formulas; `summary.json["break_even"]`, `report_tables.md` §G)

Lazy rows per head-step = P(β>0)·(U+K) + (1−P(β>0))·K + P(rescale)·(2d_k − K), with U = 2K − K²/d_k. Swept over d_k ∈ {32,64,128}, K ∈ {4..128}, P(α=1) ∈ {0, 0.5, 0.83}, P(β>0) ∈ {0.33, 1}, P(rescale) ∈ {0, 1, 5, 10, 25 %}: 450 cells.

**Where dense wins (exact regions):**
1. **Against frozen `gdn_v2`: nowhere** (0/450 cells). At `K=8, P(β>0)=1` the break-even rescale rate exceeds `1.0` (`1.32 / 1.41 / 1.45` at `d_k = 32/64/128`); at `d_k=32, K=8, P(α=1)=0.83, P(β>0)=0.33`, `summary.json` gives `pr_star_v2 = 0.788` (still well above measured `0.15`).
2. **Against `gdn_v2_LA`:** only at **K = d_k** (no sparsity: U = K = d_k) with P(β>0)=1 and any rescale ≥ 1 % (ratios 0.89–1.00), plus K = d_k, P(α=1)=0.83, P(β>0)=0.33, rescale 25 % (0.91). 39/450 cells.
3. **Against `gdn_v2_LA_lazy`:** only at **K = d_k** (72/450 cells, ratio 0.84–1.00). At `K = 8, P(β>0)=1` the break-even rescale rate is **75 % (d_k=32), 88 % (d_k=64), 94 % (d_k=128)** (`53.5%` at `d_k=32, P(α=1)=0.83, P(β>0)=0.33`). Measured: 10–15 %.
4. **Eager DN beats lazy DN** when no-decay steps dominate *and* rescales are frequent: P(α=1)=0.83 with P(rescale)=25 % at K ≤ 16 (ratios 0.72–0.86), and P(α=1)=0.83 with 10 % rescales at K=16/d_k=32 (0.98). That is M6's layer-0 regime.

The d_k = 32 margin is thin for a structural reason, not a measured-noise one. At d_k = 32 a rescale pass (64 rows) costs about 3× a normal sparse step (~22 rows), and trained DN4 rescales on 15 % of steps, so rescales are ~34 % of lazy traffic. At d_k = 128 the same 10 % rescale rate is a smaller share against a dense pass 4× longer. The advantage grows with d_k (on ordinary steps `O(K)` plus `O(p_rescale · d_k)`): **Trace A `3.25× → 5.14× → 7.97×`** (`Trace B`: `3.88× → 5.64× → 8.35×`) across `d_k = 32 → 64 → 128`!

## 5. Negative and side results

### 5.1 No-shift native GDN fails MQAR (n=1 per gate type, d_k=128)
G128 (continuous) and Q128 (quantised) reach 3.5 % / 3.2 % at P=64. The training loss stalled at ≈ 4.1 (chance ≈ 4.85). This replicates M6's 3-seed `FPGDNN` result at d_k=32. **Any future "native GDN" baseline in this repo must carry the 1-token shift (or an adjacency-initialised conv), or it is a strawman.**

### 5.2 DN4_shift at d_k=128 is seed-unstable (97.6 % vs 54.4 % at P=64)
The conv4 mixer removes this (3/3 seeds at 99.9–100 %).

## 6. Threats to validity (read before quoting any ratio)

- **Transaction counts are logical row events in Python simulators, not silicon.** No P&R, no SRAM macro, no energy. Bytes/head-step = rows × row width. Real energy needs M10b's post-route numbers.
- **G3 at d_k = 32 rests on 2 seeds per cell** and a +1.0 pp recall difference (95.3 vs 94.3). Both inclusion clauses hold, but the DN4 seeds span 1.1 pp.
- **Lazy decay changes rounding relative to eager decay.** G1 is an accuracy gate, not bit-exactness. B=4/2-term has ~11 % RMS output error on synthetic traces (§2.1); MQAR argmax hides it. Use B=16/3-term for anything softer.
- **The GDN 16-bit ledger is generous to GDN.** It charges no block-exponent renormalisation passes, no gate/SiLU/conv/norm traffic, and dense GDN's multipliers are free in this ledger. Conversely, the `gdn_v2_LA` and `LA_lazy` schedules are *stricter than the brief's spec*. They are shown because a hostile reviewer would derive them, and the d_k=32 margin falls to 1.80× under the harshest combination.
- **Trace B α = 1 / β = 0 detection** uses a 2^-17 threshold, modelling a 16-bit gate register. A cruder 8-bit gate register would flag more unity/zero steps and would help GDN slightly, at P(β=0) ≤ 2 %.
- **The G2 audit draws `n=1` seq independently** (`g2_for_model()`) rather than slicing the 256-seq eval draw, and verifies the K-row buffered schedule (`4,096 / 8,192 / 16,384` flip-flops per head at `d_k = 32 / 64 / 128`, not area-costed here). Unbuffered counts (`dn_lazy_nobuf`) are inferred from `dn_ledger` — M10b-pre builds and verifies Astra's executable per-column extrema unbuffered tile with 0 retained K-rows.
- **Active-only exponent guard & long `β=0` drift (caught by Fable 5.2 + Astra):** In `bench_m10a_lazy_decay_pareto.py`, the underflow guard (`-e > 30`) fires only on active writes (`β > 0`), allowing `e` to drift to `−66` (`C128`) and `−307` in tables, which can trigger large shifts and a double whole-head pass on the next write; `λ` also lacks int32 saturation for very long LM streams. M10b-pre fixes this with **saturating `λ` + `state-dead` zeroing** and adds a directed long-`β=0` test against `float64` reference.
- **Dense lookahead qualification:** `gdn_sched_la` was verified on synthetic fixed-point `d_k = 32, 64` (`selftest.json`), whereas trained `H` recall used double-precision `gdr_patched` + `bexp16`; `LA_lazy` is analytic-only with no deployed recall measurement. M10b-pre qualifies an executable fixed-point / 16-bit lookahead `H128` golden on all 3 trained seeds before routing.
- **Seed counts & manifest:** `C64/C128/H64/H128/J64/J128` have `n=3` seeds; `S32/S64/S128/F32/F64/F128/C32/H32/J32` have `n=2`. `chain.sh` reflects the initial 30-job plan; `logs/queue.log` and the 38 JSONs in `runs/` are the executed record.
- **Eager-i16 (M8B) was evaluated at P=64 only**, for compute reasons.
- The run took 3 h 42 min instead of 2–3 h (see Run log).

## 7. Reproduce (boat VM only, never locally)

```bash
# on the VM, from the repo root, with ~/venv (torch CPU + numpy)
OMP_NUM_THREADS=2 ~/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py --self-test
bash results/m10a_lazy_decay/part1.sh          # CSD grid sweep, M6 base, self-test
GRID="--bins 4 --terms 2" bash results/m10a_lazy_decay/part1b.sh   # headroom sweep
bash results/m10a_lazy_decay/chain.sh          # pilot -> Part 1 synth + G2 -> 4-lane queue (jobs_planned.txt)
# actual queue as executed (incl. live edits: G/Q no-shift dropped, H/J + 3rd seeds added): logs/queue.log
OMP_NUM_THREADS=2 ~/venv/bin/python tools/bench_m10a_lazy_decay_pareto.py --report   # -> report_tables.md, summary.json
```

Artifacts in `results/m10a_lazy_decay/`:
- `runs/*.json` (38 runs)
- `part1/*.json`
- `report_tables.md` (all tables, including the full break-even grid)
- `summary.json` (gates, Pareto, 450-cell break-even)
- `selftest.json` (CSD errors, G2 self-tests, GDN schedule proofs)
- `logs/` (queue, per-run, pilot, Part 1)

