#!/bin/bash
# ESP32-C3 compile check of wokwi/sketch.ino on the VM (never on the Mac): LUT81 and LUT16, weights in SRAM or flash.
# Also disassembles the real esp32c3 ELF (rv32imc toolchain) to confirm the XRAC engine itself still has 0 mul.
cd "$(dirname "$0")"
R=results_m35; OUT=$R/arduino_esp32c3_compile.txt; : > $OUT
for K in 2 1; do for RO in sram flash; do
  S=/tmp/ard_${K}_$RO/sketch; rm -rf /tmp/ard_${K}_$RO; mkdir -p $S /tmp/ard_${K}_$RO/build
  cp wokwi/sketch.ino xrac_infer.h xrac_tables.h gen/smarthome_weights_lut81.h gen/smarthome_weights_lut16.h $S/
  FL="-DXRAC_KERNEL=$K"; [ $RO = flash ] && FL="$FL -DXRAC_RODATA=const"
  echo "== XRAC_KERNEL=$K weights=$RO ($FL)" >> $OUT
  ~/bin/arduino-cli compile --fqbn esp32:esp32:esp32c3 --build-path /tmp/ard_${K}_$RO/build \
    --build-property "compiler.cpp.extra_flags=$FL" $S > /tmp/ard_${K}_$RO/log 2>&1; echo "  rc=$?" >> $OUT
  grep -E "Sketch uses|Global variables|error" /tmp/ard_${K}_$RO/log >> $OUT
  E=/tmp/ard_${K}_$RO/build/sketch.ino.elf
  for fn in xrac_step xr_lin xr_norm xr_build_lut81 xr_build_lut16; do
    riscv64-unknown-elf-objdump -d $E | awk '/^[0-9a-f]+ <[^>]*'$fn'[^>]*>:/{p=1} p&&/^$/{p=0} p' > /tmp/ard_fn.dis
    [ -s /tmp/ard_fn.dis ] && echo "  esp32c3 ELF $(head -1 /tmp/ard_fn.dis | grep -oE '<[^>]+>'): $(grep -cE '^ *[0-9a-f]+:' /tmp/ard_fn.dis) instr, mul/div = $(awk -F'\t' '{split($3,a," "); print a[1]}' /tmp/ard_fn.dis | grep -cE '^(mul|mulh|mulhsu|mulhu|div|divu|rem|remu)$')" >> $OUT
  done
done; done
cat $OUT
