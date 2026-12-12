# Physical Silicon Benchmark on ESP8266EX (`160 MHz`, `4 MB` Flash, `80 KB` DRAM)

**Date:** 2026-12-09  
**Device:** Physical `ESP8266EX` (`160 MHz` Xtensa LX106, `26 MHz` crystal, Winbond `ef 4016` `4 MB` SPI Flash, `80 KB` DRAM, Wi-Fi OFF via `WiFi.forceSleepBegin()`), USB serial  
**Toolchain:** `arduino-cli 1.6.0` + `esp8266:esp8266@3.1.2` (`xtensa-lx106-elf-gcc 10.3`, `-O2`)  
**ELF 0-mul audit ([`elf_audit_xrac_qio80.txt`](elf_audit_xrac_qio80.txt), `xtensa-lx106-elf-objdump -d -C` & `xtensa-lx106-elf-size -A`, scoped to the 4 XRAC inference functions):** `0` hardware `mul`/`div`/`rem` instructions and **`0` software `__mulsi3`/`__divsi3`/`__modsi3` calls** in `xrac_step` (347 lines), `xr_lin` (184 lines), `xr_norm` (174 lines; embedded `.literal` constant-pool word at `4020114b` excluded — LX106 has no hardware `rems`), and `xr_build_lut81` (67 lines).

---

## Real-Silicon Measurements (`ESP.getCycleCount()` + `micros()`, Wi-Fi OFF)

All three `QIO 80 MHz + IRAM_ATTR` engines were verified over all **`500/500`** held-out Demo B prompts (`41,006` / `41,034` / `41,010` tokens = `123,050` tokens total) against **each engine's own reference golden file** (`smarthome_golden.json`, `gru_d128_golden.json`, `gru_d76_golden.json` from `esp32_xrac/results_m35/`). Every engine achieved **`500/500` (`100%`) exact match of the generated JSON string** with its own reference implementation (`lhash` is logged for XRAC only; `0` for GRU). Task accuracy on the 500-prompt Demo B smart-home NL→JSON benchmark is shown separately from `esp32_xrac/results_m35/summary.md`. All runs were measured with Wi-Fi OFF; `35.7 KB` free heap leaves headroom for the Wi-Fi stack (not measured with Wi-Fi active).

### Primary Fair Comparison: `QIO 80 MHz` + `IRAM_ATTR`, `PIN_DRAM = 0 B` (Wi-Fi-Headroom Heap, Measured Wi-Fi OFF)

| Engine (`ESP8266EX @ 160 MHz`) | Binary Flash (`.irom`) | Weight Bytes/Tok | Free Heap | Prompts (Tokens) | Bit-Exact (Own Golden) | Task Accuracy (`results_m35`) | Real `cyc/tok` | `cyc / wt-byte` | Real `ms/tok` | **Real `tok/s`** | **vs `GRU d=128`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`XRAC-LUT81` (`0` hw mul in 4 fns)** | `369.3 KB` | `102,400 B` | `35.7 KB` | **500** (`41,006`) | **`500/500`** (`0` err) | **`99.2%`** | `1,876,563` | `18.3` | `11.73 ms` | **`85.26`** | **`2.89×`** |
| `INT8-GRU d=76` (iso-Flash) | `368.8 KB` | `113,696 B` | `46.5 KB` | **500** (`41,034`) | **`500/500`** (`0` err) | `53.2%` | `2,103,984` | `18.5` | `13.15 ms` | `76.05` | `2.58×` |
| `INT8-GRU d=128` (iso-width) | `576.0 KB` | `311,296 B` | `46.5 KB` | **500** (`41,010`) | **`500/500`** (`0` err) | `91.2%` | `5,431,816` | `17.4` | `33.95 ms` | `29.46` | `1.00×` |

### Sensitivity Rows: Default `DOUT 40 MHz` (Unoptimized) and `28 KB` DRAM-Pinned Control (**Wi-Fi OFF Only**)

| Engine (`ESP8266EX @ 160 MHz`) | Config & Scope | DRAM Pinned | Free Heap | Prompts (Tokens) | Bit-Exact (Own Golden) | Real `cyc/tok` | Real `ms/tok` | Real `tok/s` | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `XRAC-LUT81` | `DOUT 40 MHz`, IROM | `0 B` | `35.7 KB` | 500 (`41,006`) | `500/500` | `3,716,598` | `23.23 ms` | `43.06` | `2.90×` vs DOUT GRU d=128 |
| `INT8-GRU d=76` | `DOUT 40 MHz`, IROM | `0 B` | `46.5 KB` | 100 (`8,282`) | *(unoptimized pre-QIO)* | `4,142,531` | `25.89 ms` | `38.62` | `2.60×` vs DOUT GRU d=128 |
| `INT8-GRU d=128` | `DOUT 40 MHz`, IROM | `0 B` | `46.5 KB` | 100 (`8,275`) | *(unoptimized pre-QIO)* | `10,783,486` | `67.39 ms` | `14.84` | `1.00×` (DOUT baseline) |
| `XRAC-LUT81` (**Wi-Fi OFF only**) | `QIO 80 MHz`, `IRAM_ATTR` | `28,672 B` (`28.0%` of wts) | `6.6 KB`* | 50 (`4,110`) | `50/50` | `1,672,608` | `10.45 ms` | `95.67` | **`3.16×`** vs pinned GRU d=128 |
| `INT8-GRU d=128` (**Wi-Fi OFF only**) | `QIO 80 MHz`, `IRAM_ATTR` | `28,672 B` (`9.2%` of wts) | `17.5 KB` | 50 (`4,110`) | `50/50` | `5,280,030` | `33.00 ms` | `30.30` | `1.00×` (pinned baseline) |

*\*At `6.6 KB` free heap, `XRAC-LUT81 + 28 KB DRAM pin` cannot host the ESP8266 Wi-Fi stack and is valid for offline / Wi-Fi-OFF operation only; both pinned rows use `n=50` prompts vs `n=500` for unpinned QIO rows. The unpinned headline figure (`35.7 KB` free heap, measured Wi-Fi OFF) is **`85.26 tok/s`** (`961.9 ms` per full NL→JSON command).*

---

## Key Physical Findings

1. **Ternary 4-trits/byte packing drives the real-silicon win on Flash-XIP MCUs:** Across all three engines at `QIO 80 MHz + IRAM_ATTR`, physical execution time scales almost linearly with Flash weight bytes read per token — **`18.3` cycles/byte** (`XRAC-LUT81`), **`18.5` cycles/byte** (`INT8-GRU d=76`), and **`17.4` cycles/byte** (`INT8-GRU d=128`). The **`2.89×`** fair throughput advantage (`85.26` vs `29.46 tok/s`) comes directly from 4-trits/byte weight packing (`3.04×` fewer Flash bytes per token: `102.4 KB` vs `311.3 KB`), not from multiplier-free ALU instructions alone (QEMU RV32IC instruction ratio was only `1.74×`).
2. **Simultaneous speed + accuracy + footprint advantage:** At matched Flash footprint (`~369 KB`), `XRAC-LUT81` (`85.26 tok/s`, **`99.2%`** task accuracy) beats `INT8-GRU d=76` (`76.05 tok/s`, **`53.2%`** task accuracy) by **`1.12×`** in speed and **`+46.0 pp`** in accuracy. Against iso-width `INT8-GRU d=128` (`29.46 tok/s`, **`91.2%`** task accuracy, `576.0 KB` Flash), `XRAC-LUT81` is **`2.89×`** faster, **`+8.0 pp`** more accurate, and `207 KB` smaller in Flash.
3. **100% bit-exact verification across all three engines on physical silicon:** Every QIO 80 MHz engine matched its own reference golden file on **`500/500`** held-out prompts (`0` mismatches across `123,050` tokens).
4. **Fair DRAM-pinning control:** Giving both engines the exact same `28,672 B` (`28 KB`) DRAM weight-pinning budget (`Wi-Fi OFF only`) increases `XRAC-LUT81` by `+12.2%` (`85.26 → 95.67 tok/s`, covering `28.0%` of its weights) and `INT8-GRU d=128` by `+2.9%` (`29.46 → 30.30 tok/s`, covering `9.2%` of its weights), yielding a fair pinned ratio of **`3.16×`**.
5. **Electrical power not measured:** Cycle counts (`ESP.getCycleCount()`) and wall-clock latency (`micros()`) are direct physical measurements on the board. Supply current / `mJ/tok` was **not** measured with an inline power meter and is deliberately omitted rather than estimated.

---

## Reproducible Raw Logs (`esp32_xrac/esp8266_phys/`)

- `xrac_lut81_qio80_500.json` — `XRAC-LUT81` QIO 80 MHz + IRAM, `n=500` vs `smarthome_golden.json` (`500/500`, `85.26 tok/s`)
- `gru_d76_qio80_500.json` — `INT8-GRU d=76` QIO 80 MHz + IRAM, `n=500` vs `gru_d76_golden.json` (`500/500`, `76.05 tok/s`)
- `gru_d128_qio80_500.json` — `INT8-GRU d=128` QIO 80 MHz + IRAM, `n=500` vs `gru_d128_golden.json` (`500/500`, `29.46 tok/s`)
- `phys_xrac_lut81_qio80_dram_50.json` — `XRAC-LUT81` QIO 80 MHz + `28 KB` DRAM pin (`Wi-Fi OFF only`, `n=50`, `95.67 tok/s`)
- `gru_d128_qio80_dram28_50.json` — `INT8-GRU d=128` QIO 80 MHz + `28 KB` DRAM pin (`Wi-Fi OFF only`, `n=50`, `30.30 tok/s`)
- `phys_xrac_lut81_500.json` — `XRAC-LUT81` DOUT 40 MHz baseline (`n=500`, `43.06 tok/s`)
