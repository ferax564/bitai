No plan file: session has no write tool, and this is review, not implementation. Read-only, nothing run.

**Verdict: ESP8266 result real, mislabeled in three places. Fix in ~1 h board time, then stop. Close T1-C on evidence, not coverage. Skip T1-D confirmation before release. Tag release 2026-12-16.**

## 1. ESP8266EX audit

Numbers honest as measured. Not publication-grade yet.

- **GRU 48/50 is not a bug.** `results_m35/summary.md`: INT8-GRU d=128 own accuracy 91.2%, d=76 53.2%. Physical 90/100, 48/50, 47/100 match that.
- **But the column is the wrong test.** `replay_500.py` compares GRU output to XRAC's golden. That measures agreement with XRAC, not GRU bit-exactness. Control never verified on silicon. Rerun with `--golden gru_d128_golden.json` and `gru_d76_golden.json`; expect 100%.
- **"500/500" is bit-exact, not accuracy.** XRAC task accuracy is 99.2%. Table must show both columns for every engine.
- **Headline is 2.89×, not 3.25×.** 3.25× compares pinned XRAC against unpinned GRU. Run GRU with same 28 KB pin (covers 9% of its 311 KB vs 27% of XRAC's 102 KB; expect small gain).
- **n=50 on every QIO row.** Rerun all three at n=500: about 7 min per XRAC run, 23 min for GRU.
- **Missing row:** GRU d=76 at QIO. Needed for iso-flash claim.
- **Pinned config is Wi-Fi-off only.** 6.6 KB free heap cannot host Wi-Fi stack. Deployable figure is 85 tok/s.
- **Delete the mJ/tok estimate.** 70–80 mA is Wi-Fi-on current; I'd expect modem-off draw well under half (from memory, not measured). Measure with inline meter or say nothing.
- **Finding 1 says "0 multiplies" loosely.** Audit covers four functions. State that scope.
- **`replay_500.py:18` has absolute home path.** Privacy hook will reject it.

`★ Insight ─────────────────────────────────────`
- Both engines cost same per weight byte at QIO: GRU 5.43M cyc / 311 KB = 17.4; XRAC 1.88M / 102 KB = 18.3 cycles per byte.
- So the 2.89× is the 3.04× byte ratio and nothing else. Win comes from 4 trits/byte on flash-XIP, not from zero-multiply. QEMU instruction ratio was only 1.74×.
`─────────────────────────────────────────────────`

**More optimization: no.** Chip is flash-bound; only lever left is RAM it does not have. 100 tok/s is a vanity number. Frame result as "ternary packing wins on XIP-flash MCUs, at higher accuracy than iso-flash GRU".

## 2. T1-C closing plan

Stage-0 plan says everything off VM by 2026-12-10T01:00Z. Working time is to that mark, not full TTL.

Snapshot gaps I see: no `gdn40_cg` gate-level or power files (2 of 102 files not listed to me), no routed netlist / SPEF / DEF for either head, no h1, h8 or ASAP7 phase-2 output.

Order:
1. **Now:** pull routed `.v`, `.spef`, `.def` for `dn_cg` and `gdn40_cg`, compressed, with sha256. T1-B lost exactly this.
2. **`gdn40_cg` gate-level replay + SAIF power** (P64, P128, idle), same recipe as `dn_cg`. Cap 3 h. Without it there is no ratio.
3. **SRAM22 FF diagnosis**, in parallel (light ngspice). FF is 937 µW/macro vs TT 35.4, at 25 °C. That is 26.5× from process alone; smells like static periphery current, not leakage. Get per-branch supply current, cells vs periphery.
4. **ASAP7 pair**, 4 ns, one seed. Start only if step 2 finished.
5. **h1 routed**, if time. Not needed for kill verdict.
6. **h8: stop.** Report "24.84 mm² placed, 16 overlaps, not legal, area gate unresolved".

Stop rules: no new job after 23:00Z. Final pull and hash check 01:00Z. VM stopped and absent in `boat list` by 02:00Z.

Kill rule, from `sram22/tran_ff.json` and T1-B figures (my arithmetic; 23.4 µJ GDN step carried from last review):

| Arm at 160 tok/s | DN4 per head-token | vs GDN-40 23.4 µJ | 1.5× rule |
|---|---:|---:|---|
| SRAM22 TT | 0.79 + 0.88 = 1.67 µJ | 14× | pass |
| SRAM22 FF | 0.79 + 23.4 = 24.2 µJ | 0.97× | **trips** |
| Latch TT | 0.79 + 0.03 µJ | ~28× | pass, fails area |

Report it as written: no arm meets both energy and area. That is the T1-C result.

What audits will check; score follows these, not outcome:
- Every number maps to hashed file in manifest.
- Both sides of each ratio at same corner. GDN-40 and latch arm need FF rows too.
- FF gap explained, or labeled unexplained. Unexplained costs points; expect about 8.5.
- h8 called not legal. Dropped claims listed. No 7 nm memory claim.
- VM stop confirmed in report.

## 3. T1-D confirmation: skip before release

I recommended it yesterday. Changing that.

- **Cost:** 3 seeds × 3.2× tokens × ~5 arms, plus two new controls and audits. About 3–4 calendar days.
- **Benefit:** upgrades A1 from "parity, 1 seed" to "non-inferior, 3 seeds". A9 gain likely shrinks. Nothing in Track 1 release depends on either.
- **Do the free parts only:** correct headlines (A1 parity; whole-model ~0.76×; drop dynamic exit; drop "mechanism discovered"), rerun WHT self-test on random non-multiple-of-256 inputs.
- Ship as "Stage-0 screen, unconfirmed". Run confirmation after release only if someone outside asks.

## 4. Release blueprint

**Frame:** "Bit-exact, multiplier-free sequence inference, verified from Python to routed silicon, with every negative result." Not "a new LLM".

Lead with, in this order:
1. **Regime statement and negatives** (T1-A, T1-A2): four real-data screens, zero wins; where DN4 does and does not help.
2. **`xrac_infer.h`**: portable C99, one golden file matched across Python, x86, RV32IC, wasm, Verilator, physical ESP8266EX.
3. **ESP8266 table** after fixes in section 1.
4. **iCE40UP5K KWS**, 0 of 8 DSP. Say "routed, not run on physical board" unless it was.
5. **Sky130 head tiles** (M10b, T1-B, T1-C): DN4 vs GDN-40 post-route, plus CTS recipe (10,358 → 70 ICGs). OpenROAD users will reuse that.
6. **SRAM findings**: OpenRAM idle hazard, SRAM22 TT/FF, kill-rule table above.
7. **T1-D** as labeled screen.

Leave out: Jul-2026 MLX era files, uncommitted PLD/ds4 work, `.pt` checkpoints. Put netlists and SPEF in a DOI archive, not git.

Each claim in README gets one command that reproduces it and one line saying simulated, routed, or physical.

Dates:
- Dec 10: T1-C closed, VM gone, ESP8266 reruns.
- Dec 11: Fable/Astra audits.
- Dec 12–15: README, STATUS, tech report.
- **Dec 16: tag v1.0, public.**
- **2027-01-31: spending stop** unless an outside issue, PR or email shows up. No shuttle.

Skipped: golden JSON schemas, raw per-prompt rows, `int8_gru_infer.h` internals, 2 unlisted snapshot files, T1-C live VM state.
Risk: kill-rule table rests on my carried-over 23.4 µJ and 786 nJ figures and on FF at 25 °C; hot corner will be worse. Modem-off current is from memory.
