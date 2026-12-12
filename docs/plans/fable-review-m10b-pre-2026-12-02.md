# M10b-pre review: conditional GO for M10b-route, after six fixes

Nothing executed; all from reading code, tables and JSONs. `results/m10b_preroute/summary.json` not opened: gate numbers taken from `report_tables.md` §F and report logic in `tools/bench_m10b_preroute_qual.py`.

## 1. P1 — unbuffered extrema + state-dead

**Extrema test: exact.**
- `new_i = old_i + s_i·δ'`, `s_i = ±1` → `|new_i| = |s_i·old_i + δ'|`. Pure integer add, no rounding. Per column, max over K rows sits at `cmin` or `cmax`. Convexity holds in finite integers.
- Invalid rows enter as `x = 0`. Correct: logical value is 0.
- `B_h = 0`: λ forced to canonical, valid bits cleared, no decay applied. Consistent across all three implementations.
- −32768: never stored. Dense path asserts `|M| ≤ 2^14`; `Banks` only checks int16 range. Safe in golden.

**Holes, ranked:**

| # | Hole | Why it matters |
|---|---|---|
| 1 | Dead-rule soundness is asserted, not proven. Bit-exactness cannot validate it: all three implementations share `dead_rule`. Only check is "dead q-read == 0", and only when `track=True`. K-read of dead state not asserted. | I could not derive constant 4 from K=8 × gain<2 without `Cfg.scale` internals. Report needs a 3-line bound: `8·B_h·g_max·2^e` < half output LSB. |
| 2 | λ saturation path has zero coverage: 0 events trained, 0 directed, `assert lambda_sat == 0` in directed test. | Either force it in a directed test or prove unreachable (death rule floors λ at about e = −17; rescale ceiling). |
| 3 | Extrema proof needs K distinct indices. Duplicates would make dense and unbuf diverge. | Add assert in `dn_unbuf_b16`; RTL top-K must guarantee it. |
| 4 | Tie wording wrong. `signed_ties_pos_neg` balanced (67/62, 86/78) shows tie operands are sign-balanced. Round-half-up still pushes every tie toward +∞. | Reword: "bias +0.5 LSB per tie, about 10² ties per directed run, negligible vs 1.65% gain error". |
| 5 | RTL width trap: `s·row` negate and `cmin/cmax + δ'` need more than 16 bits. δ' width is tracked `max_abs_dlp`, not 16. | Freeze widths from observed max + margin, add RTL assertion. |

**Verified numbers:**
- 4 directed tests (L=100/5,000 × strong/mild) all bit-exact on y, state and bank ledger (`results/m10b_preroute/selftest.json`).
- Death fires in 3 of 4; read after decay = 0 vs real ≤ 1.7e-4 Q16.
- Table B: 12 cells, 0 mismatches. Trained deaths total 6, all C128 seeds 1–2 at P=64.

`★ Insight ─────────────────────────────────────`
- Three implementations agreeing proves schedule faithful to arithmetic. Shared rule (`dead_rule`, `rsg`) gets no check from agreement; needs own proof or float reference.
- Extrema trick turns "buffer K rows until shift known" into 2×128 registers. Works only because sign multiply is exact; any rounding inside pass 1 would break it.
`─────────────────────────────────────────────────`

## 2. P2/P3 — lookahead GDN golden and ledger

**Bit-exactness: holds.** Vectorised = dense = lookahead on y, logical state, flushed physical state, E, ledger.

**Ledger arithmetic checks out:**
- 65,664 B/head-step = 2,048 R + 2,048 W beats × 16 B + amortised drain.
- Cycles: 2,048 + 2,048 + 113k/40 ≈ 6,920.
- DN 8.3–10.5 KB ÷ 16 = 520–658 beats.

**Fairness:**
- **7.26× bytes is hard number.** 12.3× cycles is soft: rests on assumed 40 multipliers (`LANES*5`) and DN having zero compute cycles beyond beats. Label it "modeled, 40-multiplier assumption".
- Ratio is top-K sparse access vs dense-key access, not lazy decay. Report should say so in one sentence.
- **J128 / deadband cannot flip P3.** LA reads full state every step (q-read) → floor 32,768 B/step even at 100% identity. 32,768 / ~9,040 ≈ 3.6× > 2.0 gate. Only a sparse-key GDN breaks it, and that is DN.
- 0 identity steps in trained H128: true, but means identity/no-pending path in LA is exercised only by synthetic `gdn_synth`.
- **Width claim inconsistent.** Report says 34-bit accumulators suffice (trained). Selftest synthetic shows `beta_err` 39 b, `ku` 36 b. RTL: size 40 b or define saturation and put it in golden.
- Golden is generous to GDN on compute (multipliers free in byte ledger). Fine, conservative for DN claim.

## 3. P4/P5

**P4 numbers verified:** +0.00017 / +0.00012 BPB, gate 0.002, 0 λ sat, G2 0 mismatches on 16,384 + 65,536 LM head-steps.

**Hidden risks:**
- P4 ran at **d_k = 64**; route is d_k = 128. One seed, half budget, relaunched once for wrong STE. Portability evidence does not cover routed width. Disclose.
- Argmax 93.3–93.8% vs 95.4–95.7% for i16pre: about 2 pp extra flips from CSD gain error at near-ties. BPB flat, so no quality risk. Claim "BPB-equivalent", never "token-identical".
- 54M old-row underflows + 765k dead-drops are real information loss from one exponent per head + headroom 6. LM cannot detect it because P5 shows model barely uses distant context. So P4 does not certify retention; MQAR P2 parity (≤0.5 pp vs i32) is the retention evidence. Report raw counts lack denominator: give rate per mantissa-rescale.

**P5 wording for paper:**
> "On 16 documents, full history vs 256-token history on identical targets: A4 −0.0023 nats/token (14/16 documents); DN4 +0.0031 (3/16; reset-768 CI [+2e-7, +0.0036]). No detectable distant-context benefit for DN4; point estimate slightly harmful. We claim associative recall and edge hardware, not long-context language modelling."

Put it in main text, not threats.

## 4. Go / No-Go

**Conditional GO.** All routing-blocking gates pass on evidence. Not cleanly unblocked until fixes below.

**Fix before push:**
1. **Pull checkpoints off stopped VM first.** `.npz` vectors cannot be regenerated without them; `manifest.json` only holds hashes.
2. **Commit the 18 MB `.npz`.** They are frozen RTL contract, hashed in manifest. Use LFS if repo already has it; plain commit otherwise. Excluding them leaves M10b-route unreproducible.
3. Add directed vectors to package: one death + valid-clear + first write after death (seed 0 has 0 deaths), one LA identity/no-pending window. Otherwise RTL never tested on those paths.
4. Add physical-state hash and pending-register hash to GDN vectors. Current `state_hash` is logical (pending applied) → testbench would need to reimplement golden to compare.
5. Report edits: dead-rule bound proof, tie wording, cycle-ratio label, 34 vs 39-bit widths, d_k=64 scope on P4, sparse-vs-dense sentence, `replay_rtl` = self-consistency through same Python tile. Remove or explain 0-byte `eval_chain.log`.
6. Any tool edit changes tool sha256 → regenerate `manifest.json` on VM, not locally.

**M10b-route spec (resolves Astra/Fable conflict):**

| Item | Freeze |
|---|---|
| Tiles | `dn_head_tile_v2` unbuffered extrema B=16/3-term; `gdn_head_tile_v2` lookahead i16 block-exponent |
| Size | d_k = d_v = 128, K = 8, 8 lanes, one time-multiplexed head engine (Astra spec; Fable's d_k=64 superseded) |
| Memory | 4 × 32-bit × 2,048-word banks per head, same on both. Primary: characterised Sky130 macro if Liberty power is credible; else same latch-array both sides, labelled |
| Flow | Sky130HD TT 1.8 V/25 °C, CTS, detailed route, SPEF, setup+hold STA, 0 route violations |
| Clock | 25 MHz primary; 10/20/25 + each design's fmax |
| Deadline | 10 ms/token primary; 5 and 20 ms sensitivity |
| Activity | C128/H128 seed 0, 4 seqs × P=64,128, reset through drain, plus directed vectors from fix 3 |
| Verification | Verilator: y, state, beats per head-step vs `.npz`, 100%. Post-route gate-level: same vectors, same check |
| Gates | Keep Astra's: ≥2.5× head-step stretch, ≥2× whole-model for headline, ≤1× retires claim |

**Hardware traps:**
- **Idle leakage at equal deadline.** DN finishes about 12× sooner, then leaks. 8 heads × 32 KiB state leak identically on both sides → ratio compresses toward 1. Declare clock-gating and retention policy before seeing power.
- **Macro Liberty.** Open Sky130 SRAM macro power views are not something I verified; if read/write energy is not characterised, ratio is traffic ratio in disguise. Check before choosing primary.
- **Latch-array size.** 262k bits per head in standard cells: large area, long route, slow gate-level sim. Route one head, model the rest, say so.
- **GDN multiplier count.** 40 multipliers is my-model assumption; freeze count before route and sweep one alternative (8), else cycle ratio is tunable.
- **Gate-level VCD volume.** About 57M GDN cycles for P=64 alone. Use SAIF over full windows; no truncation.
- **Whole-model ledger.** H128 surrounding layers use multipliers, C128 do not. Tag each term extracted / characterised / modeled; do not charge macro energy twice.
- **DN random row access vs GDN sequential.** Same macro energy per access, but address toggling differs; needs real VCD, not counters.

**Track 1: 8.0/10** (was 7.5). Pre-route clean, exact unbuffered schedule, one non-MQAR portability number. Held back by: no silicon number, P5 negative, P4 at wrong width. Clean route with ≥2× whole-model → 8.5–9. Head-only ≥2.5× with modeled whole-model → 8.5. ≤1× → 7.

`★ Insight ─────────────────────────────────────`
- State-traffic ratio 7.26× is upper bound on energy ratio. Every shared cost (leakage, clock tree, surrounding layers) pulls routed number down, never up.
- LA read floor (32.8 KB/step) is why competitor cannot close gap by skipping writes: dense query read is structural, not tuning.
`─────────────────────────────────────────────────`

Skipped: `summary.json`, `Cfg.ef`/`Cfg.scale`/`nbits_over` bodies in `tools/bench_m10a_lazy_decay_pareto.py`, `mq/eval_*.json` raw files, npz contents; nothing run.
Risk: dead-rule constant unproven by me and Sky130 macro power views unchecked — settle both before RTL freeze.
