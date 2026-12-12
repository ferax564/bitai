Read plan, `README.md`, `STATUS.md`, `CLAUDE.md`, ledger §9, Astra audit in full; HTML brief by grep plus two sections. No RTL, no tests run, M9 outcome not seen.

## 1. Doc edits: mostly fixed, not all

`CLAUDE.md` clean. Remaining problems:

| File | Still wrong | Fix |
|---|---|---|
| `docs/bitai-xrac-breakthrough-summary.html` L597 | "100% P=64" still rounded | `99.99%` (simulator) |
| same, L533 / L583 / L593 | "4.45× E" unscoped; "3.1× XRAC-I8 E" rounds 3.06 up and is the clock-gating projection | "4.45× head-step (modeled)"; "2.35–3.06×" |
| same, table L624–629 | "Measured Sky130HD Silicon", "Measured Logic E" | No silicon exists. "Post-placement gate-level estimate" |
| same, footnote L668 | "also holds 4.45× at modeled 7 nm" | Delete. Astra: ratio identical by construction of scaling |
| same, KPI L252–254 | "0 / 29M Bit-Exact 5-Stack Parity" | Conflation. 29M is `xrac_tile_i8` RTL vs Python; 5-stack hash is 20 KWS clips; DN4 is 3 stacks |
| same | "PROVEN", "Zero hype", "Zero cherry-picking", "unanimous" | Self-praise; cut. Three summary-based LLM reviews agreeing is not evidence |
| `README.md` L3 | "verified bit-exact across … iCE40 FPGA … Sky130HD RTL" | No single model crosses all six. iCE40 leg is Verilator of `kws_system`, not board. Say "simulation" |
| `README.md` M8B row, §9 M8B | "0-mul DN4 hits 99.99%" | That is float training simulator. Integer evidence is 95.48 / 95.49 on 128-seq subset; lead with it |
| `README.md` M3.5 row vs §9.2 | "instr/trit" vs "instr/weight" | Pick one unit |
| `README.md` L19, L67, §9 M7 | ".bin gitignored, rebuild" | `results/m7_ice40_kws/hw/kws_top_up5k.bin` and `kws_flash.bin` sit in tree, and Astra hashed "checked-in" images. Run `git ls-files 'results/m7_ice40_kws/hw/*.bin'`; one statement is false |
| `README.md` Track 2, `STATUS.md` M8A | "+275% at 8× context"; "confirmed … length extrapolation" | 1 seed, 16 docs, different text positions. Flat score ≠ uses history. Drop "confirmed" |
| `STATUS.md` M6 | 4.45× without post-placement / modeled-SRAM caveat | Add |
| `STATUS.md` M5B, M8B | "tied Q16"; "2.3× super-additive" | "Competitive, 3 seeds, no equivalence"; "1 seed, interaction not allocatable" |
| §9 M6 | "7.66× lower measured logic energy", "STRONG PASS" | "Estimated"; note GDN activity window is 112 steps, heads 0–2 only |
| §9 title, §9.3 | "Silicon Breakthroughs"; "4.45× memory-inclusive energy win" unscoped | Rename; scope it |

## 2. Plan stress-test

**What moves score:** only M10, and only if ratio survives hostile baseline. Everything else is hygiene or a side quest. Scores in decision matrix are self-awarded: "7.0 → 7.5" for doc edits is not real, and Track 2 "3 → 8" from a 4.2M-param result is fantasy.

**Phase 1: is ≥2.5× head realistic? Coin flip, leaning miss.** Back-of-envelope from Astra's table (not checked against RTL):

- Plan omits **pass fusion**. GDN writes every row twice (decay, then update). Hostile reviewer fuses into one write. Plan's β=0 suppression alone barely moves traffic (128 → ~106 rows); fusion plus α=1 bypass plus β=0 moves GDN to ~57 rows.
- DN after same treatment: ~29–34 rows. Traffic ratio drops from 3.22× to **~1.6–2.0×**.
- Logic: GDN 216 nJ falls maybe 2–3× with narrow accumulators and gated multipliers. Head-step ratio lands **~1.8–2.6×**.
- Plan gives `int16` state only to DN. GDN must get 16-bit state too, or asymmetry objection returns.

**The trap that sinks M10: iso-quality sizing.** At `d_k=32`, DN4 trails Float-DN4 by 13.2 pp at P=64. Parity needed `d_k=128`, 5.33× more state. Reviewer sizes dense GDN at smallest width hitting same recall, with fused pass and 16-bit state. DN's sparse-row edge is then spent on wider state. "Matched quality" in plan is undefined: no task, no metric, no sizing sweep.

Other Phase 1 flaws:
- Trace B paradox: trained float GDN has no exact-zero β or exact-one α, so suppression does nothing and ratio looks great. Reviewer answers "quantize GDN gates too". Report both.
- Whole-model ≥2.0× gate does not depend on head work (head is ~8.9% of software work). It rides on `xrac_tile_i8`'s 2.35–3.06×, whose top end is projected clock gating. Baseline architecture and task unnamed.
- 32 rows × 1024 bits is no OpenRAM macro shape. Realistic memory is latch array: read is a mux, write is expensive. Could swing ratio either way.
- 50 MHz timing-met: both tiles already miss 20 ns post-placement by 2.4 and 4.9 ns. Sweep frequency; report energy at iso-throughput.
- Five designs post-route in "2–3 days" is 2–3 weeks. Route two: best DN, best GDN.
- Gate is "pre-registered" but author still designs baseline. Freeze `gdn_head_tile_v2` spec before any power number. Pre-commit to publish a miss; 1.7× with 0 `$mul` and bit-exactness is still a paper.

**Phase 2: do 11A only, after M10, reworded. Drop 11B.**

- ESP32-C3 has hardware multiplier. Win there proves "ternary LUT packing beats INT8 MAC per weight in software, even with free `mul`". Legit and useful. It proves **nothing** about multiplier-free hardware. Compiling `-march=rv32ic` on M-capable chip is cosplay.
- INA219 adds little: C3 active current is near constant, so mJ/tok ≈ time ratio. Still worth $15 for "measured" label.
- Softcore on iCE40 is not stronger: M7 already showed 1-MAC INT8 uses fewer LCs.
- For thesis "removing multipliers and row traffic saves energy", **post-route ASIC is strongest evidence**. DAC/MICRO do not expect tapeout.
- 11B: agree with Astra. FAR gap of 14–24 pp is modeling problem, not board problem. Demo only.

**Phase 3:** branch logic sound, matches Astra. Two flaws:
- H100 ladder budget off ~4–8×. 30M→125M at 20 tok/param × 5 archs × 3 seeds ≈ 60B+ token-passes, roughly 40+ GPU-hours, not $15–25.
- Batch-1 CPU decode benchmark at 4.2M params fits in cache; says nothing about DRAM regime. Defer until ≥100M.
- Track 2 is separate paper. Do not let it into Track 1 title or timeline.

**Phase 4:** all cheap, do first. Paper title lists everything; pick one claim.

**Minimum-effort ordering:**
1. Today, ~2 h: doc fixes above, CI, `git mv` Qwen docs, `--approach all` bug.
2. M9 closure, eval-only.
3. **M10a, $0, 1–2 days:** Python/Verilator row and cycle counts only. Fused, gated, 16-bit GDN vs DN, traces A and B, iso-recall sizing sweep. Gate: ≥2× traffic at iso-quality. No P&R until pass.
4. M10b: post-route two designs, realistic memory model.
5. M11A, one weekend, optional.
6. Track 2 branch seeds in background on `boat.dev`.

## 3. Killer idea: lazy decay folded into block exponent

`★ Insight ─────────────────────────────────────`
- Current DN advantage leans on trace luck: 82.9% no-decay steps. Any step with α≠1 touches all rows, same as dense.
- Bottou's sparse-SGD trick (store `w = s·v`, decay scalar `s` only) applies directly: store `S̃ = S / Πα`. Decay becomes one per-head scalar update. Zero row traffic.
- Block-exponent `int16` state already provides the scalar: integer part of `log2 Πα` goes to `e_h`, fractional part is a small CSD shift-add gain on the write vector — same CSD machinery as the FFT.
`─────────────────────────────────────────────────`

Result: every step touches only top-K rows (~16–24), **regardless of gate statistics**. Rare whole-head renorm when headroom runs out, amortized. Dense GDN cannot copy it: dense `k` touches every row anyway. Advantage becomes structural, O(K) vs O(d_k), and grows with `d_k`. That turns the 5.33× wide-state penalty into the selling point: sparse access makes wide state cheap, which is exactly what iso-quality sizing needs.

Untested. Risks: renorm rate when α is small, underflow of old rows, STE training through log-quantized α. Falsify inside M10a at $0: integer sim on M6 trace, count rows, check MQAR delta.

Benchmark move to pair with it: replace single ratio with **energy-vs-recall Pareto** across `d_k` for both tiles. Curve dominance is undeniable; one ratio is always arguable.

**Skipped / risk:** no git or tests run, so `.bin` tracking status unverified; M6/M7/M8 reports and RTL not opened; all M10 ratios are my estimates from Astra's table, and the lazy-decay idea has zero experimental backing.
