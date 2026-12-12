# XRAC smart-home parser on a simulated ESP32-C3 (Wokwi, zero hardware)

Natural-language smart-home command in, JSON out, computed by a 427K-parameter ternary XRAC recurrent model.
The model runs on integer adds, subtracts and shifts only: no float, no multiply, no divide.
It uses 100 KB of packed ternary weights (4 trits per byte) and 1.5 KB of recurrent state.
Since M3.5 it runs the **LUT81** kernel: weights are stored as base-3 bytes, and one 81-entry activation-sum table is
built per 4 inputs. On RV32IC (QEMU-exact) that is 903K instructions/token, against 2.53M for the original branch
kernel. The cost is +10.4 KB of SRAM for the table.

```
> please dim the bedroom lights to 30 percent
{"room":"bedroom","dev":"lights","op":"dim","val":30}
[prompt 44 tok: <n> us/tok | json 53 tok: <n> us/tok, worst <n> us | <n> ms total]
```

## Run it in the browser (3 steps)

1. Open <https://wokwi.com/projects/new/esp32-c3-devkitm-1>. This creates a new ESP32-C3 Arduino project.
2. Replace the contents of `sketch.ino` and `diagram.json` with the files from this folder. Then use the
   editor's file-tab menu (▾ → "New file…") to add these three files, pasting in the contents of each:
   `xrac_infer.h`, `xrac_tables.h` and `smarthome_weights_lut81.h`. The weights header is a large text file
   (about 0.5 MB of decimal literals), so paste it whole.
3. Press ▶. When the serial monitor shows `> `, type a command and press Enter. Some commands to try:
   - `turn off kitchen ac`
   - `set the living room ac to 21 degrees`
   - `hey can you lock the garage door`
   - `office tv volume 15`
   - `turn on the hallway lamps at 07:30`

Wokwi does not simulate the ESP32-C3 cycle-accurately, so the `us/tok` figures shown in the browser are not
real-chip timings. The parent report (`docs/plans/m3-esp32-xrac-demo-report.md`) has instruction counts
measured in QEMU and the derived real-chip estimates.

## Run it locally (VS Code Wokwi extension or wokwi-cli)

The folder must be named `sketch` so that arduino-cli accepts `sketch.ino` as its main file:

```
cp -r wokwi /tmp/sketch && cd /tmp/sketch
arduino-cli compile --fqbn esp32:esp32:esp32c3 --output-dir build .
wokwi-cli .            # or: open the folder in VS Code and run "Wokwi: Start Simulator"
```

`wokwi.toml` points the simulator at `build/sketch.ino.merged.bin`.

## Notes

- `#define XRAC_RODATA` (left empty in the sketch) makes the weight arrays non-const. They are then copied into
  SRAM at boot, which is the fast path. Build with `-DXRAC_RODATA=const` to keep the weights in flash and read them
  through the cache instead.
- Kernel: `XRAC_KERNEL` 2 = LUT81 (default, fastest, +10.4 KB SRAM tables), 1 = LUT16 (+2 KB SRAM, 1.55x slower than
  LUT81, needs `smarthome_weights_lut16.h` from `esp32_xrac/`), 0 = original branch kernel (`smarthome_weights.h`).
  All three are bit-exact with each other.
- The sketch sets `#pragma GCC optimize("O2")`. Arduino's default `-Os` skips the unrolled table build, and the reported
  instruction counts and 0-`mul` audit are for `-O2`. Even with the hardware multiplier available (`rv32imc`), the
  real esp32c3 ELF has 0 `mul`/`div` in `xrac_step`, `xr_lin`, `xr_norm` and `xr_build_lut81`
  (`esp32_xrac/results_m35/arduino_esp32c3_compile.txt`).
- Input is lower-cased before inference. Characters the model never saw in training map to the space embedding.
- Vocabulary: 8 rooms (kitchen, bedroom, living, bath, office, garage, hall, patio), 6 devices
  (lights, ac, fan, blinds, lock, tv), the ops on/off/dim/set/open/close/lock/unlock, values 0–100,
  temperatures 16–28, and an optional `at HH:MM` between 06:00 and 23:00.
- `xrac_infer.h`, `xrac_tables.h` and `smarthome_weights_lut81.h` in this folder are copies of the files in `esp32_xrac/`.
  Regenerate them on the build VM with `train_smarthome_xrac.py export gen --pack lut81` and copy the result here.
- Verified (M3.5): this sketch compiles for `esp32:esp32:esp32c3` with arduino-cli and Arduino-ESP32 core 4.0.0, for
  LUT81 and LUT16, each with weights in SRAM and in flash. LUT81 + SRAM weights uses 159,264 B of DRAM (48% of
  327,680) and 422,275 B of flash. LUT81 + flash weights uses 30,112 B of DRAM. It has not been run in the Wokwi UI or
  on a physical board.
