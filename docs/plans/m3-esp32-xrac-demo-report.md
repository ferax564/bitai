# Milestone 3: XRAC on an ESP32-C3 (`rv32ic`), with no float and no multiply

**Date:** 2026-11-30 · **Compute:** one `boat.dev small` VM (`m3-esp32-xrac`, `bx_27f3yqby`, 2 vCPU / 4 GB, Ubuntu 24.04). No compilation, training or QEMU runs on the Mac. The VM is **stopped** (checked with `boat list --all`).
**Code:** `esp32_xrac/` · **Raw evidence:** `esp32_xrac/results/`

## Gates

| Gate | Criterion | Result | Verdict |
|---|---|---|---|
| Bit-exact, Demo A (text8 LM) | 0 int32 logit mismatches, Python vs `rv32ic` binary in QEMU | **0 / 131,072** logits (512 val bytes × 256) | **PASS** |
| Bit-exact, Demo B (smart-home) | same | **0 hash mismatches** over **5,344,384** int32 logits (510 prompts), **0 / all** greedy-token mismatches | **PASS** |
| Binary purity | 0 mul/div/rem/float instructions and 0 soft-mul/soft-float calls in `xrac_step()` | 0 in `xrac_step` (235 insns), `xr_lin` (116) and `xr_norm` (107). 0 in the whole ELF (838 insns). **0 undefined symbols.** Runs on a QEMU CPU with M/A/F/D disabled | **PASS** |
| Demo B utility | ≥ 90 % exact JSON on 500 held-out prompts, < 120 KB packed weights, < 16 KB SRAM | **99.2 %** exact, 100 % valid JSON. **102,400 B** packed ternary. **5,960 B** SRAM | **PASS** |
| ESP32 fit | B: `.text+.rodata+.bss` < 200 KB. A: < 400 KB | B = **137,296 B** (134 KB). A = **349,322 B** (341 KB) | **PASS** |

## 1. What was built

| File | Role |
|---|---|
| `xrac_infer.h` | Single-header C99 engine, about 200 lines. `xrac_step(model, state, token)` turns one token into Q16 logits plus the greedy argmax. It uses only `int32/uint32/int8/uint8/uint16`. |
| `xrac_tables.h` | Generated from the reference script: `REC_THR[15]`, `REC_K1/K2[16]` (fixR) and `GATE_THR[4]` (pow2 gate), all in Q16. |
| `export_xrac_c.py` | Packs the weights (2 bits per trit, 4 trits per byte, `00=0 01=+1 10=-1`). Writes the model header, the golden vectors and the Demo A checker. |
| `train_smarthome_xrac.py` | Dataset, held-out split, training, export, and the QEMU checker for Demo B. |
| `main_qemu.c`, `link.ld` | Bare-metal harness for `qemu-system-riscv32 -M virt -bios none`: UART output, sifive_test exit, `rdinstret`, stack canary. |
| `vm_setup.sh`, `vm_build.sh`, `audit.sh` | VM toolchain setup, rv32ic build plus QEMU run, and the disassembly/footprint audit. |
| `text8_weights.h`, `smarthome_weights.h`, `*_test.h` | Generated model headers and test inputs. |
| `wokwi/` | `sketch.ino`, `diagram.json`, `wokwi.toml`, `README.md`, plus copies of the three headers. |

**Golden reference.** `tools/bench_r5_m3_ablation.py` is imported read-only, and its own `export_int()` plus `int_forward()` serve as the golden model. That is the same Q16 int pipeline that gave `int BPB = 2.1377` for `XRAC_lm_s1.pt`. "Bit-exact" here therefore means "matches the repo's integer reference", not a re-implementation of it.

**Engine notes (each point is why it works without multiplies):**
- Ternary MAC: an `if/switch` per 2-bit code adds or subtracts into a `uint32_t` accumulator. Modular wraparound gives the exact sum whenever the true result fits in int32. The reference certifies max |int| = 20.2M (A) and 16.0M (B).
- The L1 norm sum `Σ|x|` is a `uint32`. The largest value observed was 36.8M (A) and 16.2M (B), against a limit of 4.29G, i.e. 117× headroom.
- `floor(log2 s)` is a 5-step compare ladder. `__builtin_clz` would become a libgcc `__clzsi2` call, because rv32ic has no Zbb.
- Embedding rows come from an offline offset table (`emb_off[token]`), and blocks are walked with a pointer. The step has no `index × stride` arithmetic.
- Vocab-pruned embedding: only the rows of tokens that can be fed are stored (27 for text8, 43 for smart-home). Unknown bytes map to a fallback row (`a`/space). All 256 or 128 output logits are still computed.

## 2. Toolchain and how the binaries are checked

- `gcc-riscv64-unknown-elf` 13.2 with `-march=rv32ic -mabi=ilp32 -O2 -ffreestanding -fno-builtin -nostdlib -nostartfiles`. There is **no libc and no libgcc**. Any compiler-inserted `__mulsi3`, `__divsi3`, `__clzsi2` or soft-float helper would be an undefined-symbol **link error**, and `nm -u` shows 0 such symbols.
- `qemu-system-riscv32` 8.2.2: `-M virt -cpu rv32,m=false,a=false,f=false,d=false,zawrs=false,zfa=false,zmmul=false -icount shift=0`. The emulated hart has no multiply or FPU, so a stray `mul` would trap. `-icount` makes `instret` the exact retired-instruction count.
- ELF attribute: `Tag_RISCV_arch: "rv32i2p1_c2p0"` for both demos.
- `rdinstret` is emitted as a raw `.word 0xC0202573`, because `-march=rv32ic` deliberately has no Zicsr. It is harness-only and sits outside `xrac_step`.

## 3. Demo A: real trained text8 LM (`XRAC_lm_s1.pt`, d=192, 4 layers, 1,280,448 params)

**Bit-exactness (QEMU vs Python `int_forward`)**, from `results/check_A.txt`:
```
DEMO A bit-exact: 512 tokens x 256 logits = 131072 int32 logits, mismatches = 0
DEMO A argmax mismatches = 0, BPB on these 511 next-byte targets (C logits) = 1.8841
DEMO A greedy generation: python int_forward reproduces 200/200 generated bytes
DEMO A T=0.5 sampling: python int_forward + sampler replay reproduces 200/200 bytes
```
The 512 bytes are the first 512 of the repo's text8 validation slice (offset 90,000,000). The BPB of 1.88 on this short window is not comparable to the full-split 2.1377.

**Live generation in QEMU** (prompt `"the history of "`, 200 bytes, both outputs verified byte-for-byte):
- Greedy: `the article of the article of the article of the article of …` This is the expected greedy loop of a 2.14-BPB char model.
- T = 0.5 sampling, zero-multiply Gumbel-max: `argmax(logit + (G[rng & 255] >> 1))`, with a 256-entry Q16 Gumbel table and an xorshift32 RNG.
  `the many of the alchemy biography revels and the providing and other successful as lines of the speech of the superon and one of the final and a french of the produced the electricism which is a light`

## 4. Demo B: smart-home NL to JSON (d=128, 3 layers, ASCII vocab 128)

**Dataset** (`train_smarthome_xrac.py`, deterministic, no downloads): 8 rooms × 6 devices. The ops are on/off/dim/set/open/close/lock/unlock. Values run 0–100, temperatures 16–28, and the optional `at HH:MM` runs 06:00–23:00 (input `7:30` is normalized to `07:30`). There are 69 phrasing templates. Room synonyms include lounge, study, terrace and master bedroom; device synonyms include a/c, aircon, shades, lamps, television and door. Random prefixes and suffixes (`pls`, `hey`, `now`, `thanks`) and 15 % typos (adjacent swap or dropped letter) are added.

**Strict held-out split (500 prompts):**
- 125 prompts use **6 (room, device) pairs that never occur in training**: garage-tv, patio-ac, bath-blinds, office-lock, kitchen-fan and hall-lights.
- 375 prompts use seen pairs, but each has a `(room, dev, op, val, time, template)` key that is excluded from the training stream.
- The training sampler rejects any held-out pair or test key. Across 20k training samples, 0 test-prompt strings collide (`selftest`).

**Training:** the exact `LM(arm_cfg("XRAC"))` class from the reference, 3000 steps, B=64, AdamW lr 3e-3 with cosine schedule, loss on JSON bytes only. Training took 675 s on 2 vCPU, with final loss 0.0002.

**Held-out accuracy, measured on the compiled `rv32ic` binary in QEMU** (`results/smarthome_check.json`):

| Split | n | valid JSON | **exact** | room | dev | op | val | at |
|---|---|---|---|---|---|---|---|---|
| All held-out | 500 | 100 % | **99.2 %** | 99.8 % | 100 % | 99.6 % | 99.8 % | 100 % |
| Never-trained room/dev pairs | 125 | 100 % | **99.2 %** | 100 % | 100 % | 99.2 % | 100 % | 100 % |
| Seen pairs, unseen combination | 375 | 100 % | **99.2 %** | 99.7 % | 100 % | 99.7 % | 99.7 % | 100 % |

The float STE model scored 99.4 %. The int path is a net one prompt worse, which is expected from Q16 rounding. The int path itself is bit-exact between Python and C.

All 4 failures:
- `pls power down the tv in the garage at 11:00`: predicted `"op":"on"` (gold `off`)
- `pls bath tv off pease`: predicted `"op":"on"` (gold `off`)
- `patio lamps 3%`: predicted `"val":33` (gold `3`)
- `liing room air conditioner to 26c now`: predicted `"room":"office"` (a typo on the room word)

**10 hand-written prompts, decoded live by the RISC-V binary** (none of them is produced by the generator):
```
please dim the bedroom lights to 30 percent -> {"room":"bedroom","dev":"lights","op":"dim","val":30}
turn off kitchen ac                         -> {"room":"kitchen","dev":"ac","op":"off"}
hey can you lock the garage door            -> {"room":"garage","dev":"lock","op":"lock"}
set the living room ac to 21 degrees        -> {"room":"living","dev":"ac","op":"set","val":21}
open the patio blinds                       -> {"room":"patio","dev":"blinds","op":"open"}
office tv volume 15                         -> {"room":"office","dev":"tv","op":"set","val":15}
turn on the hallway lamps at 07:30          -> {"room":"hall","dev":"lights","op":"on","at":"07:30"}
kill the bathroom fan                       -> {"room":"bath","dev":"fan","op":"off"}
unlock the hall door lock now               -> {"room":"hall","dev":"lock","op":"unlock"}
set lounge blinds to 65%                    -> {"room":"living","dev":"blinds","op":"set","val":65}
```
"Turn on the hallway lamps" and "kitchen fan" are held-out pairs, i.e. compositions the model never saw in training.

**How bit-exactness is checked.** For each of the 510 prompts, C hashes every int32 logit of every step (prompt and generated tokens) with `h = rotl(h,5) ^ v; h += 0x9E3779B9`. Python recomputes the same hash from `int_forward` on the exact token stream the binary fed itself. All 510 hashes match, which covers 5,344,384 logits. Separately, Python's argmax reproduces every generated token.

**Deviation from the brief:** the parameter count is **427,264**, not about 350K. The reference block has `hid = 2d`, so 409,600 ternary weights pack to 102,400 B. That is still under the 120 KB gate. I kept the reference architecture unchanged rather than shrinking the MLP.

## 5. Disassembly audit (`objdump -d`, `results/audit_{A,B}.txt`)

```
Tag_RISCV_arch: "rv32i2p1_c2p0"
undefined symbols: 0
<xrac_step.constprop.0>: 235 instructions; mul/div/rem/float = 0; helper calls = 0; calls -> <xr_lin> <xr_norm.constprop.0>
<xr_lin>:                116 instructions; mul/div/rem/float = 0; helper calls = 0
<xr_norm.constprop.0>:   107 instructions; mul/div/rem/float = 0; helper calls = 0
whole binary: 838 instructions, mul/div/rem/float = 0, helper-call sites = 0      (Demo B: 784, same zeros)
```
Mnemonics used by `xrac_step + xr_lin + xr_norm`: addi, lw, add, lui, li, sw, bne, sub, j, sll, beqz, srli, sra, mv, jal, slli, lb, bltz, bge, not, andi, bgeu, beq, ret, neg, lbu, srl, srai, lhu, blt, blez, xor, snez, bnez, bltu, bgtz, bgez. That is integer ALU, shifts, loads/stores and branches only.

How the audit was validated: the matching regex is applied to the mnemonic column only. Run against a known `rv32imf` object, it correctly flags `mul`, `div`, `flw` and `fmul.s`. A first version gave false positives on objdump comments (`# ffff`), and those were fixed.

## 6. Memory footprint (footprint ELF: engine + model + 1-step main; `results/demo_*_fp.size`)

| | `.text` | `.rodata` | of which: packed ternary | `.data` | `.bss` (state + buffers) | measured stack | **total `.text+.rodata+.bss`** | recurrent state `h` |
|---|---|---|---|---|---|---|---|---|
| **Demo A** text8 (1.28M) | 1,874 | 337,956 | 307,200 | 4 | 9,488 | 184 B | **349,322 B (341 KB)** | 3,072 B |
| **Demo B** smart-home (427K) | 1,872 | 129,772 | 102,400 | 4 | 5,648 | 312 B | **137,296 B (134 KB)** | 1,536 B |

The remaining rodata is the pruned int32 embedding (A 20,736 B, B 22,016 B), the per-channel CSD gains (int8), the Q16 biases and the token offset table.

- **ESP32-C3** (400 KB SRAM, 4 MB flash): Demo B needs 5.96 KB SRAM for state and stack, against the 16 KB target, and 134 KB in total. **Verified with the real Arduino-ESP32 core 4.0.0 (`arduino-cli compile --fqbn esp32:esp32:esp32c3`):**
  - SRAM-weights variant: `.dram0.data` 136,389 B plus `.dram0.bss` 12,504 B, out of 320 KB DRAM.
  - Flash-weights variant: "Sketch uses 420,551 bytes (32 %) … Global variables use 19,744 bytes (6 %)".
- **ESP32-S3** (512 KB SRAM, 8 MB flash): Demo A totals 341 KB, under the 400 KB gate. Its runtime SRAM is 9.7 KB (bss plus stack), and the 330 KB of model rodata can stay in flash (XIP) or move to SRAM. Demo A does **not** fit in C3 DRAM, but it would run there from flash.

## 7. Instruction counts and real-chip speed estimates

The counts below are exact retired RV32IC instructions per `xrac_step()`, measured with `rdinstret` under `-icount shift=0`:

| | tokens measured | mean instr/token | min / max | instr per ternary weight |
|---|---|---|---|---|
| Demo A | 942 | **7,416,904** | 7,412,701 / 7,423,254 | 6.04 (1,228,800 trits) |
| Demo B | 41,753 | **2,506,582** | 2,501,776 / 2,509,429 | 6.12 (409,600 trits) |

The cost is almost constant per token (max/min within 0.3 %). O(1) recurrence means no growth with context. At about 6 instructions per weight, the ternary decode-and-add loop dominates (not profiled separately).

**Estimates: not measured on silicon.** Cycles = instructions × CPI. I assume CPI 1.2–2.0 on the ESP32-C3's in-order RV32IMC core with SRAM-resident weights; the code is branch-heavy, with one branch per trit.

| | ESP32-C3 @160 MHz | ESP32-S3 @240 MHz, 1 core | S3, 2 cores (output rows split, assumed ~1.8×) |
|---|---|---|---|
| Demo B (smart-home) | **32–53 tok/s** (19–31 ms/tok) | 48–80 tok/s | about 85–140 tok/s |
| Demo A (text8) | 11–18 tok/s, minus flash-streaming cost | **16–27 tok/s** | about 29–48 tok/s |

- A typical Demo B command (about 45 prompt plus 50 JSON tokens, ~95 steps) takes about **1.8–3.0 s on a C3**.
- Flash-resident weights add streaming cost: roughly 104 KB (B) or 307 KB (A) per token through a 16–32 KB cache, about 2.5–8 ms per token at ~40 MB/s QIO. That is why the sketch defaults to SRAM weights.
- The S3 is Xtensa LX7, not RISC-V. Its figures reuse the RV32 instruction count as a proxy and carry roughly ±30 % extra uncertainty.
- Neither chip was benchmarked. The Wokwi sketch prints `us/tok`, but Wokwi is not cycle-accurate. The number to trust is a physical board.

## 8. Wokwi browser demo (`esp32_xrac/wokwi/`)

`sketch.ino` reads a line from Serial, lower-cases it, runs the prompt plus `|`, then streams the JSON one byte at a time as it is decoded, followed by `[prompt N tok: X us/tok | json M tok: Y us/tok, worst Z us | T ms total]`. The board is `board-esp32-c3-devkitm-1`, with TX/RX wired to `$serialMonitor` in terminal mode. `wokwi.toml` points to `build/sketch.ino.merged.bin`, a file the arduino-cli build does produce.

Three steps (full version in `wokwi/README.md`):
1. Open `wokwi.com/projects/new/esp32-c3-devkitm-1`.
2. Paste in `sketch.ino` and `diagram.json`, and add the files `xrac_infer.h`, `xrac_tables.h` and `smarthome_weights.h`.
3. Press ▶ and type `turn off kitchen ac`.

**Verified:** the sketch compiles for ESP32-C3 in both weight placements. **Not verified:** it has not been run in the Wokwi web UI and not on a physical board. The 0.5 MB weights header has not been tested against the Wokwi editor's paste and size limits; the VS Code extension or `wokwi-cli` with the prebuilt `merged.bin` avoids that.

## 9. Reproduce (on the VM only)

```
bash esp32_xrac/vm_setup.sh
export BENCH_DIR=<repo>/tools TEXT8=/tmp/t8/text8 OMP_NUM_THREADS=2
cd esp32_xrac && mkdir -p gen
python export_xrac_c.py demo-a XRAC_lm_s1.pt gen && ./vm_build.sh A && python export_xrac_c.py check-a gen build/qemu_A.log XRAC_lm_s1.pt
python train_smarthome_xrac.py train gen --steps 3000 && ./vm_build.sh B && python train_smarthome_xrac.py check gen build/qemu_B.log
./audit.sh A; ./audit.sh B
```
The Demo B QEMU run takes 112 s wall time and Demo A about 10 s.

## 10. Caveats

- During the first Demo B run, the stack-canary painter used `__builtin_frame_address(0)`, which is the top of main's frame, and overwrote main's own spilled locals. The harness then hung after all 510 results had printed. This was fixed with a `noinline` painter that reads the live `sp`, and both demos were rerun cleanly with identical results and hashes.
- Logits are in Q16 nats. The Gumbel sampler's 256-level table truncates the tails; it is an approximation of temperature sampling, but it is exactly reproducible.
- In the Wokwi sketch, input bytes outside the trained 43-character alphabet map to the space embedding. Python verification applies the same mapping.
- The Python code was linted with pyflakes (clean). No type checker is configured for these scripts. C was built with `-Wall -Wextra`, and the only warning left is the linker's RWX-segment notice for the flat bare-metal image.
