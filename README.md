# BitAi — Multiplier-Free, Bit-Exact `O(1)`-State Sequence Inference

> **Bit-exact, multiplier-free (`0 $mul`, `0` floats) sequence inference — verified from Python to routed Sky130HD silicon, `iCE40UP5K` FPGA, WebAssembly, bare-metal RISC-V, and a physical `$2 ESP8266EX` — published with every negative result included.**

BitAi investigates ternary-weight, `O(1)`-state sequence architectures (**XRAC** and **Shift-DeltaNet `DN4`**) trained with standard PyTorch float STE gradients and executed in strictly bit-exact, multiplier-free integer arithmetic. Rather than hyping another "LLM killer", this repository documents both **what actually works on real hardware** and **exactly where multiplier-free associative memory fails** against classical data structures, tiny GRUs, and off-the-shelf SRAM leakage.

---

## 1. Where This Works — And Where It Doesn't (Honest Operating Regime)

| Regime / Question | Verdict | Evidence Type | Bottom Line |
|---|---|---|---|
| **Flash-XIP `$2` MCUs (`ESP8266EX`, `80 KB` RAM)** | **Real win (`2.89×` speed, `+8..+46 pp` acc)** | **Physical silicon** | 4-trits/byte ternary packing cuts slow SPI-Flash reads by `3.04×` (`85.26` vs `29.46 tok/s` `INT8-GRU d=128`, `500/500` exact JSON match). |
| **Portable bit-exact C99 (`xrac_infer.h`)** | **Verified (`0` mismatches)** | **Physical + Sim + RTL** | Single header-only integer engine verified bit-exact across Python, x86-64, `RV32IC`, `wasm32`, Verilator RTL, and physical `ESP8266EX`. |
| **Sky130HD 130 nm head logic & OpenROAD CTS** | **Closed (`0` DRC, `44.7×` tile-only ratio)** | **Post-route SPEF+SAIF** | Fixed `CTS-0233` ICG explosion (`10,358 → 70` ICGs on `dn_cg`, `23,733 → 140` on `gdn40_cg`; `33.7× / 70.8×` idle cuts, `0` electrical violations, `TT-only` timing). |
| **Sky130HD `32 KiB`/head memory + area gate (`T1-C`)** | **No off-the-shelf arm passes both** | **SPICE + PnR** | Latches pass energy (`30.2×` TT / `25.4×` FF) but fail area (`108 mm² > 25 mm²`); `SRAM22` trips `1.5×` FF kill rule (`1.36×` @ `100 tok/s`) due to `99.1%` periphery standby current, and 8-head floorplan (`h8`) had `16` overlaps (`DPL-0033`, not legal). |
| **4 real edge-sensing tasks (`ECG`, `CAN`, `Wearable`, `IoT`)** | **Zero wins (`KILL` / `HOLD`)** | **Real public datasets** | Simple register files (`848 B` CAN, `46 B` IoT) and tiny GRUs (`MIT-BIH ECG`) crush `32 KiB` associative memory whenever keys are enumerable or streams are slow (`< 4.6 events/s`). |
| **0-DSP `iCE40UP5K` FPGA speech KWS (`M7`)** | **Fits (`0/8` DSP), falsified on LUT/FAR** | **Routed FPGA (not board-run)** | `95.24%` Speech Commands 12-class (`5,079 / 5,280` LCs, `14.6 MHz`), but 1-MAC INT8 uses fewer LUTs and DS-CNN wins equal-FAR. |
| **CPUs & 1B–2B LLMs (`Track 2`: `M11b`, `T2-A`)** | **Closed (`KILL`)** | **Measured `llama.cpp`** | Recurrence is only `1.44%` of `Qwen3.5-2B` CPU decode time; hard Top-8 sparse keys degraded LM PPL by `+21.5%`. |

---

## 2. Physical `$2 ESP8266EX` Silicon Benchmark (`160 MHz`, `4 MB` Flash, `80 KB` DRAM)

Measured directly on a physical **`ESP8266EX`** via `ESP.getCycleCount()` and `micros()` (`QIO 80 MHz + IRAM_ATTR`, Wi-Fi OFF, `500/500` held-out Demo B prompts = `123,050` tokens total, each verified against its **own** golden file). Electrical power (`mJ/tok`) was not measured and is omitted.

| Engine (`ESP8266EX @ 160 MHz`, `PIN_DRAM = 0 B`) | `.irom` Flash | Weight B/tok | Free Heap | Exact JSON (Own Golden) | Task Acc (`results_m35`) | `cyc / tok` | `cyc / wt-B` | **Real `tok/s`** | **vs `GRU d=128`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`XRAC-LUT81`** (`0` hw/sw mul in 4 fns) | `369.3 KB` | `102,400` | `35.7 KB` | **`500/500`** | **`99.2%`** | `1,876,563` | `18.3` | **`85.26`** | **`2.89×`** |
| `INT8-GRU d=76` *(iso-Flash)* | `368.8 KB` | `113,696` | `46.5 KB` | **`500/500`** | `53.2%` | `2,103,984` | `18.5` | `76.05` | `2.58×` |
| `INT8-GRU d=128` *(iso-width)* | `576.0 KB` | `311,296` | `46.5 KB` | **`500/500`** | `91.2%` | `5,431,816` | `17.4` | `29.46` | `1.00×` |

- **Why it wins:** All three engines cost **`17.4–18.5` cycles per Flash weight byte**. The **`2.89×`** throughput win comes directly from 4-trits/byte ternary packing (`3.04×` less SPI-Flash XIP traffic), not zero-multiply ALU savings alone.
- **Fair `28 KB` DRAM-pinned control (`n=50`, Wi-Fi OFF only):** `XRAC-LUT81` **`95.67 tok/s`** (`6.6 KB` free heap, `28.0%` of weights pinned) vs `INT8-GRU d=128` **`30.30 tok/s`** (`17.5 KB` free heap, `9.2%` pinned) → **`3.16×`**.
- **Full evidence:** [`esp32_xrac/esp8266_phys/RESULTS_ESP8266EX.md`](esp32_xrac/esp8266_phys/RESULTS_ESP8266EX.md) · [`elf_audit_xrac_qio80.txt`](esp32_xrac/esp8266_phys/elf_audit_xrac_qio80.txt) (`0` hw mul/div/rem & `0` `__mulsi3`/`__divsi3`/`__modsi3` calls).

---

## 3. Sky130HD Post-Route ASIC Closure, OpenROAD CTS Fix & `SRAM22` Kill Check (`T1-C`)

<p align="center">
  <img src="results/t1c_accel/mqar_operating_point.svg" alt="T1-C Sky130HD Per-Head-Token Energy vs Rate (TT and FF)" width="820"/>
</p>

### Reusable OpenROAD `CTS-0233` Recipe & Routed Head Power (`25 MHz`, `0` DRC, `0` Elec. Violators)
Dropping `-sink_clustering_enable`, setting `set_max_transition 1.0`, enabling `POST_CTS_REPAIR=1`, and iterating post-global-route repair prevented OpenROAD `CTS-0233` from shattering RTL clock gates (`10,358 → 70` ICGs on `dn_cg`, `23,733 → 140` ICGs on `gdn40_cg`), achieving `[INFO DRT-0199] Number of violations = 0.`, `0` GL mismatches, `0` 4-state `iverilog` X-prop X/Z cycles, and `0.000%` `latchchk` delta across `100.0%` of SAIF activity pins (`TT-only` timing closure):

| Block (`Sky130HD @ 25 MHz`) | ICGs | `f_max` (TT) | TT `P64` | TT `idle` | Idle Cut | FF `P64` (`-40 °C, 1.95 V`) | FF `idle` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`dn_cg`** (`0 $mul`) | `70` | `34.47 MHz` | `10.30 mW` | `305.8 µW` | **`33.7×`** | `11.95 mW` | `357.2 µW` |
| **`gdn40_cg`** (`40 $mul`) | `140` | `27.72 MHz` | `45.67 mW` | `644.8 µW` | **`70.8×`** | `53.03 mW` | `750.1 µW` |
| **`dn_wake_ctrl`** (`di=17`, `0 $mul`) | — | `97.91 MHz` | `501.7 µW` (event) | `57.7 µW` | `0` idle pulses | — | — |

### `SRAM22` Standby Isolation & Honest `1.5×` FF Kill-Rule Ledger (`P64`, `CG_RET`)
- **OpenRAM `512×32` idle hazard (Stage-0):** Unprecharged deselected bitlines drift to mid-rail, pulling `2.19 mW` (TT) / `19.5 mW` (FF) per head — rejected.
- **`SRAM22 512×128m4w8` (`4×` per `32 KiB` head, 5 ms SPICE `25 °C, 1.8 V`):** Flat standby (`35.35 µW/macro` TT = `141.4 µW/head`; `937.32 µW/macro` FF = `3,749.3 µW/head`), `7/7` reads pass. Splitting `vdd` into three `0 V` probe rails (`sram22_diag/diag_ff.json`) isolated **`99.10%`** (`928.85 µW`) of FF standby current to the **periphery supply branch (`Vper`)**, while the 6T bitcell array (`Varr`) draws only **`0.238 µW/macro` (`0.03%`)**.
- **Kill verdict (`100 tok/s`, `10 ms` primary deadline):** Latches pass energy (`30.18×` TT / `25.44×` FF) but fail area (`108 mm² > 25 mm²`). Off-the-shelf `SRAM22` passes TT (`7.72×`) but **trips the `1.5×` FF kill rule** (`1.36×` both-SRAM22; `0.394×` vs `GDN-40 + Latch`; `25 °C` FF, hot FF untested), and the `24.62 mm²` 8-head floorplan (`h8`) ended with `16` overlaps (`DPL-0033`, not legal).
- **Full evidence:** [`docs/plans/t1c-accelerator-closure-report.md`](docs/plans/t1c-accelerator-closure-report.md) · [`results/t1c_accel/summary.json`](results/t1c_accel/summary.json) · [`fable-audit-t1c-esp8266-2026-12-10.md`](docs/plans/fable-audit-t1c-esp8266-2026-12-10.md) (`8.3/10`, all 6 P1 fixes applied).

---

## 4. Exploratory `T1-D` Screen (Unconfirmed) & Earlier Milestones

- **`T1-D` (`WHT-256` + Engram + Depth-Ladder) — *Stage-0 screen, unconfirmed*:** Single-seed FineWeb-Edu LM (`10.24M` train / `49,920` test tokens): `A1_wht_diag_mlp` reaches parity (`83.02` vs `83.73` Test PPL) at `0.65×` body / `~0.76×` whole-model ops; `A9` (Engram + ladder) reaches `68.81` Test PPL (parameter-confounded `+4.19M` static ROM params, no trigram control). Dynamic per-token early exit is explicitly invalidated for streaming stateful `DN4`. See [`docs/plans/t1d-wht-ladder-engram-screen.md`](docs/plans/t1d-wht-ladder-engram-screen.md).
- **`T1-B` (Post-Route Body Closure, `8.3–8.4/10`):** `xrac_tile_i8` (`62.12 MHz`, `0 $mul`) & `int8_tile` (`25.71 MHz`, `101 $mul`), `0` DRC, `93.8–95.7%` strict extracted active energy, `3.54×` native / `2.06×` `matched_int8` whole-model MQAR win ([T1-B Report](docs/plans/t1b-body-closure-and-head-icg-report.md) · [Astra](docs/plans/astra-review-t1b-2026-12-07.md) · [Fable](docs/plans/fable-review-t1b-2026-12-06.md)).
- **`M10b-route-v2` (`8.0/10`):** Ungated Sky130HD post-route head closure ([Report](docs/plans/m10b-route-v2-sky130-report.md)).
- **`M7` (`iCE40UP5K` `0/8` DSP KWS, routed not board-run):** `95.24%` Speech Commands, `5,079 / 5,280` LCs, honestly falsified on LUTs & equal-FAR ([Report](docs/plans/m7-ice40-zero-mul-kws-report.md)).
- **`T1-A` & `T1-A2` (Four negative edge-sensing screens):** [ECG](docs/plans/t1a-continuous-idle-skip-report.md) · [CAN](docs/plans/t1a2-can-screen.md) · [Wearable](docs/plans/t1a2-wearable-screen.md) · [IoT](docs/plans/t1a2-iot-screen.md) · [DVS Kill](docs/plans/dvs-stage0-kill-report.md).
- **Track 2 (`CLOSED`):** [M11a Head Diet](docs/plans/m11a-bitnet-head-diet-report.md) · [M11b Sparse-Key Kill](docs/plans/m11b-a1-deconfound-sparse-lm-report.md) · [M12 Deconfound](docs/plans/m12-branch-a-deconfound-report.md) · [T2-A Pretrained Profile](docs/plans/t2a-pretrained-screen-report.md).
- **Full status & archived eras:** See [`STATUS.md`](STATUS.md) (Nov–Dec 2026 Track 1/2 active archive; Jul 2026 sparse MLX superseded; Feb 2026 `rust_bitai` archived).

---

## 5. Local Verification Commands (One Command per Claim, No Cloud VM Needed)

```bash
# 1. Verify T1-C ledger & SHA-256 manifest (173/173 files, 0 path leaks, 0 files >5 MB)
python3 rtl_xrac/t1c_banked_wake/build_t1c_ledger.py --verify

# 2. Verify offline 0-mul WebAssembly inference (60 prompts, 4,888 tokens, 0 mismatches)
node esp32_xrac/wasm/verify_wasm.mjs \
  esp32_xrac/wasm/smarthome.wasm \
  esp32_xrac/results_m35/smarthome_golden.json

# 3. Verify frozen T1-B and earlier milestone manifests
python3 rtl_xrac/t1b_body_icg/make_manifest.py --verify results/t1b_body_and_icg/manifest.json
python3 rtl_xrac/dn_v2/summarize.py --verify-manifest results/m10b_route_v2
python3 tools/bench_m10b_preroute_qual.py --verify-manifest results/m10b_preroute
python3 tools/bench_t1a_continuous_idle_skip.py --verify-manifest
python3 tools/bench_t2a_pretrained_screen.py --verify-manifest

# 4. Replay physical ESP8266EX benchmark on your own board (QIO 80 MHz + IRAM)
#    Compile & flash esp32_xrac/esp8266_phys/xrac_bench with arduino-cli, then:
python3 esp32_xrac/esp8266_phys/replay_500.py \
  --port /dev/ttyUSB0 \
  --golden esp32_xrac/results_m35/smarthome_golden.json \
  --n 500 --out /tmp/xrac_500.json

# 5. Build & test archived Feb 2026 zero-dependency Rust integer engine
cd rust_bitai && cargo test --release && cd ..
```

*Note: Large Sky130HD routed `.routed.v`/`.routed.def`/`.spef` netlists (`t1c_routed_archive.tar.gz`, `263 MB`, `sha256: f5bb4f235f7ad96f48aeb889f45123def06bc29117187cbebc9dbdf0935b57c5`; `t1c_wake_routed.tar.gz`, `3.6 MB`, `sha256: 5918f97b0a6b8d3a7a07002d545d049ba06cb30a0f8eb798e42b69f488286cf7`) are distributed as release archives outside git.*

## License
Apache-2.0.
