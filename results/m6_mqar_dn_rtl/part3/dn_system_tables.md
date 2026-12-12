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
