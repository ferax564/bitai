# BitAi review: status, T1-D audit, use cases (2026-12-09)

Read-only. No files changed, no compute run. T1-C live numbers are taken from your message; they are not in the repo, so I could not verify them.

**Verdict: no real use case survives your razor, on silicon or on ESP32. Publish open source plus a paper. Use the ESP32 as the project's first physical measurement, not as a product.**

## 1. Status and technical assessment

**T1-A / A2: solid negatives.** Four real-data screens gave zero application wins. The regime statement is the contribution: DN4 needs an event rate above the retention knee and a non-enumerable key space. Only synthetic MQAR sits there.

**T1-B / T1-C: strong methods work, one new problem.**
- The clock-gate fix is real (70→70 and 140→140 ICGs, 0 electrical violators). It closes my T1-B P1 findings on `dn_cg`.
- **SRAM22 retention is far worse than latches.** 141.4 µW/head TT is 26× the latch figure (5.465 µW) and 19× the vendor figure in the Stage-0 verdict (7.46 µW). FF is 26.5× TT. Both gaps need an explanation before they are published.
- **The 1.5× worst-corner kill rule is now computable and probably trips.** At FF and 100 tok/s, retention alone is 3.75 mW × 10 ms = 37.5 µJ per token per head. The GDN-40 head step is 23.4 µJ (T1-B). This is my arithmetic, not a ledger row.
- **The body caps throughput near 160 tok/s.** 88.9 µJ/tok at 14.4 mW is about 6.2 ms per token (derived from T1-B figures). The SRAM TT knee is about 180 tok/s (141.4 µW ÷ 786 nJ). So with SRAM22 the heads are retention-bound even at full speed.
- **h8 is not closed.** 16 overlapping cells means no legal placement, and 24.84 mm² leaves 0.6% margin on the 25 mm² gate. It is placed, not routed.
- **Artifacts live only on the VM.** T1-B lost the `gdn40_cg` netlist this way. Pull finished results now, not at the end.

**T1-D: promising screen, headlines overstated.**

| Claim | What the files show | Status |
|---|---|---|
| A1 beats dense on LM | Test −0.71 PPL, 1 seed; val says −2.13. M11b seed spread was ±0.24–0.85 | Parity within noise |
| A1 +10.1 pp MQAR P=128 | A1 seeds 73.05 / 61.06, B0 59.81 / 54.05. A1's own spread (12 pp) exceeds the effect | Not established at n=2 |
| MQAR regime | B0 reaches 57% at P=128 in 1,500 steps; the flagship reached 95.41% | Measures convergence speed, not capacity |
| A9 −17.8% PPL | Engram doubles params (4.22M → 8.41M). No param-matched or n-gram-interpolation control | Confounded |
| "0.000 LSB" WHT twin | Self-test inputs are multiples of 256, so `>> 4` is exact by construction | Proves nothing about real inputs |
| Body 0.638× | Ledger excludes the `lm_head` (256×4096 ≈ 1.05M ops). Whole-model is about 0.76× | Overstated |
| µJ/tok estimates | Linear in op count. T1-B found body energy is 94% clock and flops, 6% datapath | Unvalidated |
| Dynamic early exit | Eval runs all layers, then picks an output. Real skipping leaves deeper DN4 state stale | Invalid for streaming hardware |
| "Mechanism discovered" | One seed, A9 vs A10 | Hypothesis |

Further points on T1-D:
- **Engram is a hashed n-gram table.** N-gram shortcuts help most in undertrained models; at 10.24M tokens the gain will likely shrink at 32.77M. Your own text8 result had Witten–Bell beating the neural model.
- **Engram does not fit cheaply anywhere.** 4 MiB fills a 4 MB ESP32 flash; on Sky130 it must sit off-chip, and I'd expect the 5–20 nJ/tok read estimate to be low for external flash.
- **Dynamic exit saves almost nothing anyway.** Average depth is 3.64–3.97 of 4 layers, and each exit check costs a head evaluation.
- **The A1 floor is the mixer.** In A1 the dense mixer is 96% of body ops, and the WHT mixer arms (A2, A3) were killed. The body cut stops near 1.5× without Engram.
- **The defensible claims:** A1 holds parity at 0.65× body ops. A9 at fixed L=2 (75.90) roughly matches dense + Engram (A6, 74.49) at a third of the body. Both are one seed.

`★ Insight ─────────────────────────────────────`
- The same trap recurs across the project: a learned memory is compared with another learned memory, not with the trivial exact structure. Register files killed CAN and IoT; Engram needs the n-gram control for the same reason.
- Op count is not energy in this design. A serialized tile pays per clocked cycle, so a butterfly network must be routed before any µJ claim.
`─────────────────────────────────────────────────`

## 2. Use-case filter

Razor: (a) upstream compute already touches the data, (b) table / regex / DSP / tiny GRU wins, (c) software on a commodity CPU makes silicon pointless.

| Candidate | Verdict | Reason |
|---|---|---|
| Custom ASIC / NPU IP block | **KILL** as product | (c). No workload beyond synthetic MQAR, body capped near 160 tok/s, no customer, Sky130 open flow is not licensable evidence |
| Edge-server / robotics / telecom | **KILL** | Unscreened; these have GPUs or DSPs with multipliers |
| ESP32 UART / syslog / packet monitor | **KILL** | (b). Keys are exact tokens; a 2 KB hash map gives 100% where DN4 gives 95% with 256 KiB |
| ESP32 BLE / RF multi-device stream | **KILL** | (b). MAC → last value is a hash table |
| ESP32-S3 on-board KWS | **DEMO ONLY** | Real category, no edge. Vendor wake-word stacks are free, and KWS uses XRAC, not DN4 |
| ESP32 offline autocomplete | **KILL** | (b). PPL ~69 at 4M params; a trie or n-gram wins at this scale |
| ESP32 smart-home NL→JSON | **DEMO ONLY** | (a) and (b). Templated task, a grammar solves it. But it is the verified bit-exact artifact |

**No ESP32 use case needs DN4.** Zero-multiply buys nothing on a chip with a hardware multiplier. The honest niche for 0-mul is multiplier-less soft cores and DSP-free FPGAs, which the iCE40 demo already covers.

## 3. What to run on the ESP32

Use it as a measurement instrument. Every speed and energy number in `esp32_xrac/` is a QEMU instruction count with an assumed CPI (`m35_summary.py` says so).

1. **Identify the board.** A C3 runs the existing RV32 build and `wokwi/sketch.ino` directly. A classic ESP32 or S3 is Xtensa; `xrac_infer.h` is portable C99 and recompiles.
2. **Flash Demo B with the LUT81 kernel** (149 KB). Replay the 500 prompts over serial and compare against `smarthome_golden.json`. Gate: 500/500 bit-exact.
3. **Measure real tok/s and µJ/token** with a timer and a USB power meter. Run INT8-GRU d=128 on the same board as the control.
4. **Stop there.** Do not port A9: the Engram does not fit a 4 MB flash, and the model has no integer end-to-end audit.

The result is the repo's first physical data point, and it serves the release.

## 4. Cactus comparison and T1-D value

- **Not the same league.** Cactus ships 8–29 MB models with task quality, in software, on chips with multipliers. BitAi's LM is about 4M params at PPL 69.
- **T1-D borrows their ideas.** The novelty is the integer-exact, multiplier-free form plus a silicon path. A Hadamard transform is add-only by nature, so that part is modest.
- **T1-D strengthens the paper, not the business.** It attacks the real T1-B bottleneck (the body is 90–95% of energy), and a cheaper shared body raises the DN4-vs-GDN whole-model ratio. That holds only if it survives routing and the controls.
- **Commercially it cuts the other way.** Cactus shows these tricks pay off in software on commodity CPUs. That is razor (c).

## 5. Recommendation

**Open-source release plus paper. No product.** Your own rule applies: no use case was found, so publish and see what gets built.

1. **Tonight:** pull finished T1-C artifacts off the VM. Priority for the remaining hours: `gdn40_cg` gate-level and anchors, then the ASAP7 pair, then h8 legalization, then h1.
2. **Tomorrow:** stop the VM, confirm it is gone, verify the manifest, run the audits. Add the FF retention row to the MQAR ledger and apply the 1.5× kill rule as written.
3. **No more use-case screens.** Four of four failed on data; five ESP32 ideas fail on paper.
4. **One time-boxed T1-D confirmation**, with gates set first: 3 seeds at 32.77M tokens; a param-matched control; a trigram-interpolation control; a full integer twin on real inputs. Report A1 as non-inferiority.
5. **ESP32 measurement** from section 3.
6. **Release** with the negative results and the regime statement up front. Set a date after which you stop spending unless outside interest appears.
7. **No shuttle money** without a use case.

Skipped: T1-D raw JSONs and the MQAR early-exit code path (LM path read in full), `m4`/`r5` quantizer internals, hash recomputation. No plan file written; this session has no write tool.
Risk: the SRAM corner arithmetic and the 160 tok/s cap are my estimates from your live numbers and T1-B figures. Check the FF temperature and whether GDN-40's state is charged to the same macro before acting on them.
