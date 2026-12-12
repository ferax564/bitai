# CLAUDE.md — Project Instructions for Agents Working in BitAi

## Project Overview (Updated Dec 2026)

BitAi is a research repository with **one active program** and **two archived historical eras**:

1. **Active Program (Nov–Dec 2026): `XRAC` & `Shift-DeltaNet` (`DN4`)**
   - **Training vs. Inference:** Models are trained in PyTorch using standard floating-point straight-through-estimator (STE) gradients, and **executed with 0 multiplies, 0 divides, and 0 floating-point operations** in bit-exact integer arithmetic across distinct verified stacks:
     - M6 `DN4`: Python / x86-64 / bare-metal `RV32IC` (`m=false`, `064b385f36a9a42b`, 4,480 tokens).
     - M7 KWS `XRAC-I8`: Python / x86-64 / `RV32IC` / `wasm32` / Verilator `kws_system` (`f911ab07d533187b`, 20 PDM clips), synthesized into routed `iCE40UP5K` `kws_top_up5k` (`0 / 8` DSP).
     - M5A `xrac_tile_i8.sv` & M6 `dn_head_tile.sv`: Python vs Sky130HD Verilator RTL & post-placement gate-level netlists (`0 $mul`).
   - **Track 1 (Core Publishable Breakthrough):** Strict `0-multiply, O(1)-state` (constant in sequence length at fixed dimensions) edge silicon (`rtl_xrac/`, `rtl_xrac/dn/`, `esp32_xrac/`, `fpga_kws/`).
   - **Track 2 (Scaled Efficient LLMs, Separate Program):** Ternary weights (`1.58-bit`) + `O(1)` GatedDeltaNet + low-bit `lm_head` (gated by M8A falsification and running M9 recipe ablation).
   - See `STATUS.md`, `docs/plans/bonsai-2.5-review-and-bitai-bridge.md`, and `docs/plans/bitai-10-of-10-breakthrough-plan.md`.

2. **Archived Era — Jul 2026 (Qwen3.6-35B MLX Sparse Runtime):** `tools/*mlx*`, `tools/bitai_infer.py`, `docs/plans/qwen3.6-*`. Superseded by upstream `escha-mlx`. Do not modify uncommitted PLD/ds4 files unless explicitly asked.

3. **Archived Era — Feb 2026 (Integer-Only Rust Training):** `rust_bitai/`, `binary_*.py`, `benchmark*.py`. Zero-dependency Rust Binary ELM (`93.1%` digits) and N-gram Feature Perceptron (`2.51` BPB Gutenberg; on `text8`, `d1/16K` `2.2354` BPB was beaten by classical Order-5 Witten–Bell at `1.9612` BPB). Still built and tested as a deterministic Rust benchmark harness.

## Repository Layout (Active Research)

```text
BitAi/
  README.md                                    # Front-door overview & quick verification
  STATUS.md                                    # Live milestone dashboard & review index
  docs/bitai-xrac-breakthrough-summary.html    # 2-page print-ready visual summary
  docs/plans/
    bonsai-2.5-review-and-bitai-bridge.md      # Full audited ledger (Rounds 1–7, M1–M8B)
    bitai-10-of-10-breakthrough-plan.md        # Master plan from 7/10 to 10/10
    m1-*.md .. m9-*.md                         # Per-milestone self-contained reports
    astra-review-*.md                          # Repo-reading code & artifact audits
    fable/grok/opus-review-*.md                # Strategic & plan reviews
  rtl_xrac/                                    # Sky130HD XRAC tiles (Q16, I8) & OpenROAD/OpenSTA flow
  rtl_xrac/dn/                                 # Sky130HD Shift-DeltaNet head tile vs GDN control
  esp32_xrac/                                  # Bare-metal RV32IC LUT-81, INT8 GRU, & offline WASM demo
  fpga_kws/                                    # iCE40UP5K 0-DSP PDM->CIC->0-mul FFT->XRAC KWS
  tools/bench_m*.py, dn4_zero_mul_verify.c     # Training, evaluation, and bit-exact verification scripts
  results/m*/                                  # Machine-readable JSONs, logs, and verification hashes
  rust_bitai/                                  # Zero-dependency Rust harness (Feb 2026 era)
```

## Non-Negotiable Engineering & Scientific Rules

1. **Zero Local Heavy Compute:** Never run PyTorch training, EDA synthesis (`yosys`/`OpenROAD`/`OpenSTA`), `Verilator` sweeps, or `QEMU` benchmarks on the local laptop. Run heavy workloads on cloud CPU/GPU VMs and stop every VM immediately upon completion.
2. **Pre-Commit Privacy Hook:** Never commit absolute home-directory paths containing local macOS/Linux usernames. Use repo-relative paths everywhere in reports, scripts, and reviews. Never bypass git hooks (`--no-verify`).
3. **Artifact Hygiene:** Do not commit multi-MB `.pt` checkpoints, `.vcd` traces, or `.bin` bitstreams (`.gitignore` excludes `*.bin`); keep reproducible scripts, JSON metrics, hashes, and concise logs.
4. **Scientific Integrity:** Set pre-registered pass/kill gates before running experiments. Distinguish clearly between:
   - PyTorch float STE training vs. integer-only inference;
   - simulated/estimated power vs. physical board measurements;
   - head-step / kernel metrics vs. whole-model metrics;
   - repo-reading code audits vs. summary-based reviews.

## Quick Local Checks (< 60s)

```bash
node esp32_xrac/wasm/verify_wasm.mjs \
  esp32_xrac/wasm/smarthome.wasm \
  esp32_xrac/results_m35/smarthome_golden.json

cd rust_bitai && cargo test --release && cargo build --release && cd ..
```
