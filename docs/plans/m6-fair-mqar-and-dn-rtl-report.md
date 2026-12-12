# Milestone 6: fair shifted-MQAR control, literal zero-multiply DN4 on x86 and bare-metal rv32ic, and a 1-head Shift-DeltaNet Sky130 tile

Date: 2026-12-01. Compute: one `boat.dev` `large` VM (`m6-fair-mqar-dn-rtl`, 8 vCPU / 16 GB, Ubuntu 24.04), **stopped** at the end. The laptop only edited files.

Closes the three gaps both reviewers flagged (`docs/plans/fable-review-triangulation-2026-12-01.md`, `docs/plans/astra-review-triangulation-2026-12-01.md`):

1. Unfair MQAR control.
2. No literal multiplier-free execution of a trained DN4.
3. No Shift-DeltaNet RTL tile.

## 0. Verdict

- **Gap 1 (fair control): closed. The answer is unfavourable to the M4 claim.**
  - The half-channel 1-token shift is the whole MQAR mechanism. Without it **every** architecture fails at 1,500 steps: DN4, FPGDN, and FPTF even at 4,500 steps with two LRs. All sit at 2–16%.
  - With the shift, **every** architecture learns, and the float arms beat DN4.
  - At P ≤ 32, DN4 is within 3.3 pp of shifted Float-DN4 and FPGDN. At P=64 the gap opens to **−13.2 pp vs Float-DN4** and **−14.8 pp vs FPGDN + shift**; at P=128 it is −16.2 pp and −18.4 pp.
  - Shifted FPTF wins outright: 100% at P=64 and 94.5% at OOD P=128 on all 3 seeds.
  - The supported claim is narrower than M4's. DN4 keeps most of its float counterpart's recall at zero multiplies: **parity within ~3 pp up to P=32, and a 13–16 pp quantization gap at P ≥ 64.** M4's "only DN4 learns MQAR" was the shift.
- **Astra's variable-gap test (1B): binding here is adjacency-only, for every architecture.**
  - With 0/1/2 fillers between key and value, Float-DN4 and FPTF + shift answer gap=0 pairs at 91–100% and gap 1–2 pairs far below that. FPTF partly generalizes: 67–69% at P=8, 14% at P=64.
  - DN4 and FPGDN + shift did not learn the gap task at all in 1,500 steps (loss ≥ 4.3).
  - **No arm here shows multi-hop binding beyond the 1-token shift.** DN4 does strictly worse than its float twin.
- **Gap 2 (literal zero-multiply DN4): closed, PASS.**
  - The trained DN4 + shift checkpoint (seed 0) runs in pure C99 with no `*`, `/`, `%`, float or double in the code.
  - On native x86_64 and on bare-metal **rv32ic** (no libc, no libgcc, `m=false,zmmul=false`) it reproduces M4's Python `int_forward_v2` on 20 held-out MQAR sequences (4,480 tokens).
  - Result: **0 logit-hash mismatches, 0 of 17,920 per-token per-layer state-hash mismatches, 0 element mismatches on all 49,344 exact int32 logits of sequence 0.**
  - The FNV-64 is **identical across all three: `064b385f36a9a42b`**.
  - The ELF has **0** mul/div/rem/float instructions and **0** undefined symbols or helper calls.
  - Cost: 7.94 M retired rv32ic instructions/token for the whole model, of which 0.706 M are the Shift-DeltaNet state kernel (29.4 k per head per layer).
- **Gap 3 (DN RTL tile): closed, PASS on every hard gate.** `dn_head_tile.sv` is bit-exact on 10,752 real trained-DN4 layer-0 head-steps (0 mismatches on y, v_old, S). It has **0 `$mul` / 0 `$macc`**, against 64 `$mul` in the matched fixed-point GDN head. Against the GDN head, on the trained trace: **2.4× less logic area, 44.6 vs 40.2 MHz, 1.8× fewer cycles, 3.2× fewer SRAM row accesses, 7.7× less measured logic energy and 4.45× less memory-inclusive energy per head-step** (130 nm measured logic + modeled SRAM; also 4.45× at modeled 7 nm). The GDN gate-level / power check covers a 112-step partial window (see gate table).

Gate table:

| Gate | Result | Evidence |
|---|---|---|
| 1A matrix: 7 arms (6 × 3 seeds at 1,500 steps + FPTF-long × 2 LRs at 4,500) | **DONE** | `results/m6_mqar_dn_rtl/mqar/` |
| 1A DN4 + shift integer forward, \|Δ acc\| int vs float, P=16–128, 3 seeds | **PASS**: ≤ 0.0025; max\|S\| ≤ 1,220,526 (0.057% of 2³¹); recurrence drift ≤ 11.8 Q16 LSB | §1.2 |
| Shifted float ≥ DN4 (reviewer prediction) | **CONFIRMED**: Float-DN4 −13.2 pp, FPGDN + shift −14.8 pp vs DN4 at P=64 | §1.1 |
| 1B variable-gap test (4 arms, 1 seed) | **DONE. Negative**: no arm binds beyond adjacency | §1.3 |
| 2: x86_64 C vs Python, 4,480 tokens | **PASS**: 0 / 0 / 0 mismatches; UBSan clean | `part2/x86.log`, `x86_ubsan.log` |
| 2: rv32ic bare-metal: 0 mul/div/rem/float, 0 undefined symbols, 0 helper calls (whole ELF) | **PASS** | `part2/rv32_audit.txt` |
| 2: rv32ic QEMU vs Python vs x86: identical FNV-64 | **PASS**: `064b385f36a9a42b` (all 20 per-sequence hashes identical too) | `part2/summary.json` |
| 3A `dn_head_tile` Verilator co-sim, trained layer-0 trace, ≥ 1,000 steps | **PASS**: 10,752 head-steps (6 heads × 1,792 tokens, P=64 / 128), 0 / 0 / 0 | `part3/rtl_dn_full.json` |
| 3A `gdn_head_tile` vs its fixed-point reference, same tokens | **PASS**: 10,752 head-steps, 0 / 0 / 0 | `part3/rtl_gdn_full.json` |
| 3B Yosys coarse `$mul` / `$macc` on `dn_head_tile` | **PASS**: 0 / 0 (GDN control: 64 / 0) | `part3/*_coarse_stat.txt` |
| 3B sky130hd mapping + OpenROAD placement, both tiles | **DONE** | §3 |
| 3B Icarus gate-level (placed netlist) vs RTL, trained trace subset | **PASS** for DN on 288 head-steps (48 tokens × 6 heads, 11,229 cycles): 0 mismatches, per-step log byte-identical to RTL. **PARTIAL** for GDN: the 1.5M-cell multiplier netlist simulated at ~1 s/cycle in Icarus and was stopped after ~2 h. Its 112 completed head-steps have 0 mismatches and are identical to RTL | `part3/gl_*.json` |
| 3B OpenSTA `read_vcd` power, both tiles | **DONE**: DN 35.29 mW (351,653 pins annotated); GDN 150.20 mW (731,191 pins, on the 112.8-step window) | `part3/sta_*.txt` |

## 1. Part 1: fair shifted-MQAR control (`tools/bench_m6_fair_mqar.py`)

### 1.0 Setup

**Imported read-only from `tools/bench_m4_int8_shift_deltanet.py`:** the MQAR generator, the curriculum {4,8}→{8,16}→{16,32}→{16,32,64}, L(P), d=192, 4 layers, B=32, AdamW + warmup/cosine, and the DN4 / FPGDN / FPTF code and integer forward.

**Arms (all at lr 2e-3 and 1,500 steps unless noted; held-out eval at n=256 per P, eval seed 999+P):**

| arm | what it is |
|---|---|
| `DN4S` | DN4 + shift, as in M4 |
| `DN4N` | DN4 with `tshift` removed |
| `FDN4S` | **Float-DN4**: the same block in float32. Float linears, L2-normalised q/k, float sigmoid α/β/gate, float RMSNorm, same v-clip, ReLU MLP and the **same shift**. |
| `FPGDNS` | M4 FPGDN + the shift on the normalised mixer input in every layer |
| `FPGDNN` | M4 FPGDN, no shift |
| `FPTFS` | RoPE Transformer + the shift |
| `FPTFN` | FPTF-long: no shift, 4,500 steps, lr ∈ {1e-3, 2e-3} |

**Pairing:** shift / no-shift variants are built from the same seed and only swap the block class. The init and batch stream are identical; `--self-test` asserts this.

**Run:** 4 parallel slots × `OMP_NUM_THREADS=2`. The speed check measured DN4 0.83 s/step, FPGDN 0.82 and FPTF 0.47 at P=16 under 4-slot load. That allowed 3 seeds; queue wall time was about 3 h.

### 1.1 Float accuracy, mean ± σ over 3 seeds (`mqar/report_tables.md`)

| arm | P=8 | P=16 | P=32 | P=64 | P=128 (OOD) |
|---|---|---|---|---|---|
| **DN4 + shift** (0-mul int8) | 0.999 ± 0.001 | 0.995 ± 0.005 | 0.966 ± 0.021 | **0.790 ± 0.067** | **0.436 ± 0.060** |
| DN4, no shift | 0.133 ± 0.009 | 0.078 ± 0.004 | 0.047 ± 0.006 | 0.031 ± 0.003 | 0.020 ± 0.002 |
| **Float-DN4 + shift** | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.001 | **0.922 ± 0.029** | **0.598 ± 0.061** |
| **FPGDN + shift** | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.001 | **0.938 ± 0.009** | **0.620 ± 0.020** |
| FPGDN, no shift | 0.157 ± 0.031 | 0.099 ± 0.017 | 0.062 ± 0.011 | 0.038 ± 0.008 | 0.022 ± 0.001 |
| **FPTF + shift** | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | **1.000 ± 0.000** | **0.945 ± 0.003** |
| FPTF-long, no shift, 4,500 steps, lr 1e-3 (1 seed) | 0.143 | 0.098 | 0.067 | 0.044 | 0.028 |
| FPTF-long, no shift, 4,500 steps, lr 2e-3 (1 seed) | 0.130 | 0.077 | 0.043 | 0.026 | 0.017 |

**Paired DN4 + shift minus Float-DN4 + shift, same seed / init / batches:**

| P | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| 32 | −5.6 pp | −2.6 pp | −1.2 pp | −3.1 pp |
| 64 | −23.6 pp | −11.2 pp | −5.0 pp | **−13.2 pp** |
| 128 | −29.8 pp | −11.3 pp | −7.6 pp | **−16.2 pp** |

Against FPGDN + shift, the gaps are −3.2 pp at P=32 and **−14.8 pp** at P=64.

What this says:

- **The shift is the mechanism, for every architecture.**
  - Removing it drops DN4 from 79% to 3% at P=64. FPGDN with its own width-4 short conv still fails without it (3.8%).
  - Unshifted FPTF fails even at 3× the budget with either LR: final train loss 2.83 / 2.95, near-chance accuracy.
  - M4's failed float pilot was therefore not a DN4 advantage. It was the shift's built-in key→value adjacency, exactly as both reviewers suspected.
- **Quantization cost.** Float-DN4 isolates DN4's arithmetic restriction: same block, same shift, same init. The zero-multiply integer version keeps parity at P ≤ 16 (≤ 0.5 pp) and is −3.1 pp at P=32. It costs **13.2 pp at P=64 and 16.2 pp at P=128**. The gap varies a lot by seed (5–24 pp at P=64), and DN4 itself has the largest seed spread.
- **FPGDN + shift ≈ Float-DN4.** They are within 1.6 pp at every P. Top-8 trits, pow2 gates and shift norms cost about the same as the full quantization gap, so the delta-rule structure is not the bottleneck.
- **FPTF + shift dominates** (100% at P=64, 94.5% at OOD P=128). For a model that already has the adjacency cue, attention is the better retrieval mechanism at this scale.
- **Reproducibility note.** DN4 + shift seed 0 here (P=64 72.0%) is below M4's seed 0 (82.1%). The code, torch 2.15.0 and LR are the same. The only difference is 2 vs 1 intra-op threads, which changes float reduction order, and MQAR training is chaotic. M4's number lies inside the M6 3-seed spread (σ 6.7 pp).

### 1.2 DN4 + shift: pure-integer forward audit (M4 `int_forward_v2`, all 3 seeds)

| seed | P=16 \|Δ\| | P=32 \|Δ\| | P=64 \|Δ\| | P=128 \|Δ\| | max\|S\| | max drift vs float64 shadow |
|---|---|---|---|---|---|---|
| 0 | 0.0005 | 0.0015 | 0.0021 | 0.0008 | 1,220,526 | 11.8 Q16 LSB |
| 1 | 0.0002 | 0.0006 | 0.0025 | 0.0008 | 980,800 | 7.8 |
| 2 | 0.0005 | 0.0011 | 0.0001 | 0.0015 | 702,548 | 7.8 |

- Integer accuracy equals float within 0.25 pp everywhere.
- Per-query int/float prediction agreement is 99.7–99.95% at P=16 and 86–92% at P=128. Aggregate accuracy agrees much more closely than individual predictions.
- The state peaks at 0.057% of the int32 range.

### 1.3 Variable key–value gap test (1B, 1 seed, 1,500 steps, gap ∈ {0,1,2} fillers, L = L(P) + 2P)

Float accuracy split by the gap of the queried pair:

| arm | P=8 all / g0 / g1 / g2 | P=16 | P=32 | P=64 |
|---|---|---|---|---|
| DN4 + shift | 0.247 / 0.471 / 0.131 / 0.140 | 0.182 / 0.384 / 0.078 / 0.073 | 0.139 / 0.323 / 0.044 / 0.049 | 0.091 / 0.216 / 0.028 / 0.028 |
| Float-DN4 + shift | 0.485 / **1.000** / 0.217 / 0.241 | 0.439 / **1.000** / 0.142 / 0.141 | 0.381 / **0.991** / 0.075 / 0.076 | 0.332 / **0.914** / 0.040 / 0.041 |
| FPGDN + shift | 0.159 / 0.141 / 0.189 / 0.145 | 0.101 / 0.110 / 0.102 / 0.090 | 0.062 / 0.057 / 0.067 / 0.061 | 0.037 / 0.037 / 0.038 / 0.038 |
| FPTF + shift | 0.785 / **1.000** / 0.671 / 0.686 | 0.649 / **1.000** / 0.458 / 0.469 | 0.518 / **1.000** / 0.277 / 0.275 | 0.429 / **0.997** / 0.142 / 0.145 |

Final train losses: DN4 4.33, Float-DN4 3.00, FPGDN 4.31, FPTF 2.03. None converged.

**Honest reading:**

- About 2/3 of pairs are non-adjacent. On those, **no model learns real non-adjacent binding within this budget.**
- Float-DN4 and FPTF solve exactly the gap=0 pairs and stay near the floor otherwise. FPTF is the only arm clearly above the floor on gap 1–2: 67–69% at P=8, falling to 14% at P=64.
- The integer DN4 learns less than its float twin even on gap=0 pairs (47% vs 100% at P=8). Under the harder mixed curriculum, the quantised model fails to bootstrap.
- FPGDN + shift does not learn at all. That is surprising, because its width-4 short conv can see a key up to 3 tokens back. One seed, so it could be bimodal-training bad luck.
- **Conclusion:** on MQAR, DN4's recall at this scale and budget is the shift-adjacency cue, not demonstrated multi-layer associative binding. A longer budget or multi-seed rerun is needed before claiming anything about gap > 0.

## 2. Part 2: literal zero-multiply DN4 in C99, x86_64 and bare-metal rv32ic

**Files:**

- `tools/export_dn4_c.py`: checkpoint → `build/dn4_model.h`, 4.9 MB generated, not committed. Ternary matrices are stored as per-output-row +/− index lists, 969,015 nonzero trits.
- `tools/dn4_zero_mul_verify.c`
- `tools/m6_part2_run.sh`

**Checkpoint and data:**

- Checkpoint: `fair_DN4S_s0_n1500_lr0.002.pt`, the seed-0 DN4 + shift from §1 (d=192, 4 layers, H=6, d_k=32, K=8, int8 pow2 inputs).
- Data: 20 held-out MQAR sequences, 10 at P=32 (T=192) and 10 at P=64 (T=256), 4,480 tokens. Integer accuracy on them is 92.2% and 74.8%.

**Where the goldens come from:**

- Goldens come straight from M4's `int_forward_v2`. Its numpy calls run through a proxy whose `put_along_axis` records the state after every per-token scatter-add (the only write to S).
- The proxied run is asserted bit-identical to a plain run.
- Hash: FNV-1a-64 over int32 words. Per token, `H_logit` covers the 257 logits and `H_S[l]` covers the 6,144 state words of each layer. The global hash chains all of them.

**C implementation:**

- One token at a time, exactly M4's integer semantics: fixA shift-norm, 1-token delay buffer, per-token int8 pow2 quantiser, ternary add/sub, fixC CSD, top-8 with lowest-index ties, fixR decay, 8-row gather / scatter-add / readout, pow2 β and output gate.
- Source rule: with `//` comments stripped, neither source nor header contains `*`, `/`, `%`, `float` or `double` (`part2/source_purity.txt`: 0 and 0). No pointers.
- Bare-metal I/O (UART, exit, `rdinstret`) is inline asm.
- **Pitfall found:** written as 64-bit shifts and adds, the FNV prime multiply was re-folded by GCC 13 into a 64-bit constant multiply, emitting a `__muldi3` libcall on rv32ic. The link failed, so the audit caught it. Fix: 32-bit halves with explicit carries.

| check | x86_64 `gcc -O2` | bare-metal rv32ic, QEMU |
|---|---|---|
| tokens | 4,480 | 4,480 |
| logit-hash mismatches (tokens) | 0 | 0 |
| state-hash mismatches (token × layer, of 17,920) | 0 | 0 |
| per-sequence hash mismatches (of 20) | 0 | 0 |
| exact int32 logit mismatches, sequence 0 (49,344 values) | 0 | 0 |
| global FNV-64 (Python golden `064b385f36a9a42b`) | `064b385f36a9a42b` | `064b385f36a9a42b` |
| UBSan (signed overflow, shifts), x86 | clean, PASS | — |

**rv32ic build** (`riscv64-unknown-elf-gcc 13.2 -march=rv32ic -mabi=ilp32 -O2 -ffreestanding -fno-builtin -fno-tree-loop-distribute-patterns -nostdlib -nostartfiles`):

- Run with `qemu-system-riscv32 -M virt -bios none -cpu rv32,m=false,a=false,f=false,d=false,zawrs=false,zfa=false,zmmul=false -icount shift=0`.
- Whole-ELF audit:
  - arch `rv32i2p1_c2p0`
  - 1,463 instructions
  - **0 mul, 0 mul/div/rem/float, 0 helper-call sites, 0 undefined symbols**
  - `.text` 4.2 KB, `.rodata` 2.57 MB, `.bss` 113 KB
- The 4 `.word`s are the harness-only `csrrs instret` reads (no Zicsr in `-march`), the same convention as M3.
- QEMU wall time: 33 s.

**Exact retired-instruction counts** (`rdinstret`, `-icount shift=0`), per token, averaged over 4,480 tokens:

- **whole 4-layer DN4 forward: 7,942,065** (excludes the verification hashing)
- **Shift-DeltaNet state kernel, all 4 layers × 6 heads: 706,246**, i.e. 29,427 per head per layer. Covers top-8 for q and k, decay, gather, update and readout.
- The kernel is 8.9% of the forward. The ternary projections (two tight add-loop instructions per nonzero trit) dominate.

## 3. Part 3: 1-head Shift-DeltaNet tile vs matched fixed-point GDN head (`rtl_xrac/dn/`)

All new files are in `rtl_xrac/dn/`. No existing `rtl_xrac/*.sv` or M5 file was touched; the generic M2 `../pnr.tcl` and `../sta.tcl` were used read-only.

**Shared interface:**

- The 32 × 32 int32 state lives in an **external row-wide 1R1W SRAM**: 32 rows × 1024 bits, synchronous read.
- The SRAM is modeled in the testbench, so every state access is a counted port event.
- Both tiles have 32 lanes × 32 bit and the same best-case **fused 2-pass schedule**.

**`dn_head_tile.sv` (0 multipliers):**

- **Top-k:** two 32-way max-|x| tournament trees, ties to the lower index. They pick one k and one q row per cycle, 8 cycles.
- **PASSA:** if decaying, 32 row read-modify-writes `S − rs(S,k1) − rs(S,k2)`, accumulating ±S_dec of the 8 k rows (phases 1 and 2 fused). With no decay, it reads only the 8 k rows.
- **DELTA:** 1 cycle.
- **PASSB:** visits only rows in k ∪ q (8–16). k rows get S ± δ and are written back; q rows accumulate ±S_new (phases 3 and 4 fused).
- **Y:** y = rs(acc, 3).

**`gdn_head_tile.sv` (multiplier control):**

- Dense q/k in int16 Q1.14, α/β in Q0.15.
- Per lane, multiplier A computes α·S | β·err | k_i·δ and multiplier B computes k_i·S_dec | q_i·S_new, with one pipeline register between them.
- PASSA does 32 RMW rows (decay + dense v_old); PASSB does 32 RMW rows (update + dense y). Accumulators are 64-bit.
- Its golden is a Python fixed-point reference driven by the same trained tokens: dense L2-normalised q/k, α = 1 − level, β = 2^−j.

**Trace** (`gen_dn_vectors.py`):

- Layer-0 heads 0–5 of the trained seed-0 DN4 + shift, on 4 P=64 + 2 P=128 held-out sequences: 1,792 tokens × 6 heads = **10,752 head-steps**.
- The streaming reference state is asserted equal to the state captured from M4's `int_forward_v2` after **every** token before any stim line is written.
- Measured trace statistics:
  - 82.9% of head-steps select **no decay** (level 16)
  - 67.4% have **β = 0**
  - mean |k ∪ q| = 14.18 rows

### 3.1 Measured and modeled cost (`part3/dn_system_tables.md`, `part3/dn_system.json`; sky130_fd_sc_hd tt 25 °C 1.8 V)

| metric | `dn_head_tile` (0-mul Shift-DeltaNet) | `gdn_head_tile` (fixed-point GDN) |
|---|---|---|
| Yosys coarse `$mul` / `$macc` | 0 / 0 | 64 / 0 |
| sky130hd mapped logic area (µm²) | 640,342.9 | 1,521,744.5 |
| mapped cells / flops | 89,859 / 4,089 | 198,987 / 5,601 |
| placed cell area (µm², 15% util, repaired) | 1,229,449.0 | 2,999,345.0 |
| post-placement worst slack @20 ns (ns) | -2.42 | -4.90 |
| f_max (MHz, post-placement, ideal clock) | 44.6 | 40.2 |
| cycles / head-step (full trace mean) | 39.29 | 71.00 |
| SRAM row reads / head-step | 26.29 | 64.00 |
| SRAM row writes / head-step | 13.48 | 64.00 |
| ns / head-step at f_max | 881.0 | 1,766.2 |
| logic power (mW, VCD, 50 MHz sim) | 35.285 | 150.199 |
| **logic energy / head-step (pJ, MEASURED 130 nm)** | 28,222.9 | 216,295.6 |
| SRAM energy / head-step (pJ, MODELED 130 nm) | 73,536.2 | 236,657.8 |
| **total / head-step (pJ, 130 nm)** | 101,759.1 | 452,953.4 |
| logic / head-step (pJ, MODELED 7 nm) | 263.84 | 2,021.99 |
| SRAM / head-step (pJ, MODELED 7 nm) | 687.44 | 2,212.35 |
| **total / head-step (pJ, MODELED 7 nm)** | 951.27 | 4,234.34 |

DN per-step split (full trace): decay steps 1,842 (59.16 cyc, 46.16 R / 40.00 W), no-decay steps 8,910 (35.18 cyc, 22.18 R / 8.00 W).

MODELED SRAM row energy (128 B row): 130 nm 1849 pJ, 7 nm 17.3 pJ (Horowitz 45 nm 1.25 pJ/B, CV² scaled).

### 3.2 Reading

- **Zero multipliers, verified.** `dn_head_tile` has 0 `$mul` / 0 `$macc` in Yosys coarse stat. Its arithmetic is 422 `$add`/`$sub`, 109 shifts and 64 comparators; the comparators are mostly the two top-8 tournaments. The matched GDN head needs 64 multipliers (32 × 47-bit + 32 × 48-bit Yosys widths).
- **Bit-exact on the trained model.** DN RTL matches M4's integer forward on all 10,752 trained head-steps. The DN placed netlist matches RTL on a representative 288-step subset; the GDN netlist matches on its first 112 steps.
- **Logic: 2.4× smaller, 1.1× faster clock, 1.8× fewer cycles.**
  - Areas: 640K vs 1.52M µm² mapped, 1.23M vs 3.00M µm² placed.
  - f_max: 44.6 vs 40.2 MHz. DN's critical path is the `k_raw` → 32-way |x| tournament; GDN's runs through a lane multiplier.
  - Cycles per head-step: 39.3 vs 71.0. DN skips the 32-row decay scan on the 82.9% of steps where the trained model chose "no decay", and it visits only |k ∪ q| ≈ 14.2 rows in pass B.
  - Latency at f_max: 0.88 µs vs 1.77 µs per head-step.
- **Logic energy, measured (VCD → OpenSTA): 28.2 nJ vs 216.3 nJ per head-step at 130 nm, 7.7× lower.**
  - Both tiles spend most of it in combinational logic toggling on the 1024-bit lane datapaths (DN 74%, GDN 88%).
  - The DN number is from a subset whose decay / β mix matches the full trace. The GDN number is from a 112.8-step window. GDN's schedule is data-independent (always 71 cycles, 64 R / 64 W), so per-step energy depends only on data activity there.
- **SRAM row traffic: 26.3 R + 13.5 W = 39.8 row accesses vs 64 + 64 = 128 per head-step (3.2× fewer).**
  - DN with decay: 46.2 R / 40.0 W (32 decay RMWs + |k ∪ q| reads + 8 k-row writes).
  - DN without decay: 22.2 R / 8.0 W.
  - That is better than the 24-active-row + 0–32-decay budget in the brief, because v_old is fused into the decay scan.
- **Memory-inclusive totals per head-step:**
  - 130 nm: DN 102 nJ vs GDN 453 nJ (4.45× lower).
  - 7 nm, MODELED: 0.95 nJ vs 4.23 nJ (4.45× lower).
  - The modeled SRAM is 72% of DN's 7 nm total and 52% of GDN's. Once memory is counted, DN's advantage is mostly fewer row accesses, not cheaper arithmetic. The modeled SRAM constant (Horowitz 8 KB / 64-bit, CV²-scaled) is the largest uncertainty in these totals.
- **Not implemented, measured opportunity.** On 67.4% of the trained head-steps β = 0 (δ = 0). DN still writes back its 8 k rows unchanged and reads them in pass B. Gating those writes and skipping k-only rows would remove up to 8 W per such step; the GDN control could equally skip its PASSB writes when β = 0. Neither tile does this today, so the comparison is like for like.
- **Caveats specific to this table:**
  - Both tiles are post-placement at 15% utilization, forced by 7,192 / 6,168 I/O pins. There is no CTS and no routing.
  - Power is at the 50 MHz simulation clock, and the per-cycle energy includes the testbench's one idle load cycle per step.
  - OpenSTA prints M2's "real-text8 activity" banner (`sta.tcl` was reused read-only). The activity is the trained-DN4 MQAR trace.

## 4. What changed in the paper claim

1. **Retracted:** "DN4 learns MQAR where float GDN / Transformer cannot" (M4). The shift does it for every architecture.
2. **Supported:** a zero-multiply integer delta-rule model (DN4) reaches float-delta-rule parity at P ≤ 16 and is within ~3 pp at P=32. It is **13–16 pp below shifted Float-DN4 / FPGDN at P ≥ 64** (3 seeds), and its integer forward is accuracy-identical to its float simulation.
3. **Not supported yet:** binding beyond 1-token adjacency (§1.3). No arm, float included, showed it at this budget.
4. **New, and strong:** a trained DN4 runs literally multiplier-free on an M-less RISC-V core with a hash identical to the Python reference and x86, and a trained-trace-verified 0-`$mul` head tile exists with memory-inclusive accounting (§2, §3).

## 5. Limitations

- MQAR at 1,500 steps and d=192 only; Zoology-scale budgets were not run. 1B used 1 seed, and its arms did not converge.
- FPTF-long has 1 seed per LR.
- The rv32ic run is QEMU instruction-accurate (`rdinstret`), not cycle-accurate. No real silicon or FPGA.
- Part 3 timing is post-placement with estimated RC and an ideal clock (no CTS, no routing), tt corner. The die is at 15% utilization because of the 1024-bit lane ports (7,192 pins); the reported area is cell area.
- SRAM energy is **modeled** (Horowitz 45 nm, CV²-scaled), not a compiled macro. Gate-level power covers a 48-token × 6-head subset of the trace. Its decay / β mix (DN subset: 83.3% no-decay vs 82.9% on the full trace, 38.99 vs 39.29 cycles/step. GDN window: 112.8 head-steps, heads 0–2 of sequence 0) is reported next to the full-trace means.
- The GDN control is a fixed-point re-implementation driven by DN4's tokens, not a trained GDN. Its arithmetic is verified, but it says nothing about GDN accuracy.

## 6. Reproduce (boat VM only)

```bash
bash rtl_xrac/dn/vm_setup.sh; bash rtl_xrac/dn/vm_build_opensta.sh
python tools/bench_m6_fair_mqar.py --self-test && bash tools/m6_part1_queue.sh
python tools/bench_m6_fair_mqar.py --report --outdir results/m6_mqar_dn_rtl/mqar
bash tools/m6_part2_run.sh
cd rtl_xrac/dn && ./run_dn.sh gen rtl synth pnr gl power model
```
