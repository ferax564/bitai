#!/bin/bash
# Build + run one demo on the VM (never on the Mac).
#   vm_build.sh A|B K   XRAC demo with kernel K (0 BRANCH, 1 LUT16, 2 LUT81), rv32ic, no multiplier in the hart
#   vm_build.sh G D     INT8 GRU baseline d=D on the Demo B harness, rv32imc, hardware multiplier enabled
# Outputs build/demo_<tag>{,_fp}.{elf,size,dis,nm} and build/qemu_<tag>.log, tag = A_k2, B_k0, G_d76, ...
set -e
cd "$(dirname "$0")"
D=$1; K=${2:-2}; shift 2 || shift $#
if [ "$D" = G ]; then
  TAG=G_d$K; MARCH=rv32imc; SRC=main_int8_qemu.c; CPU=m=true; DEF=(-DGRU_WEIGHTS="\"gru_d${K}_weights.h\"")
else
  TAG=${D}_k$K; MARCH=rv32ic; SRC=main_qemu.c; CPU=m=false; DEF=(-DDEMO_$D -DXRAC_KERNEL=$K)
fi
CC=riscv64-unknown-elf-gcc
CFLAGS="-march=$MARCH -mabi=ilp32 -O2 -std=c99 -Wall -Wextra -Wno-unused-function -ffreestanding -fno-builtin \
  -nostdlib -nostartfiles -ffunction-sections -fdata-sections -T link.ld -Wl,--gc-sections -I . -I gen"
mkdir -p build
for V in "" FOOTPRINT; do
  N=demo_${TAG}${V:+_fp}
  $CC $CFLAGS "${DEF[@]}" ${V:+-D$V} -o build/$N.elf $SRC 2>&1 | grep -v 'RWX permissions' || true
  test -f build/$N.elf
  riscv64-unknown-elf-size -A build/$N.elf > build/$N.size
  riscv64-unknown-elf-objdump -d build/$N.elf > build/$N.dis
  riscv64-unknown-elf-nm -S --size-sort build/$N.elf > build/$N.nm
done
# exact instruction counts: -icount shift=0 makes instret == retired guest instructions
timeout 3000 qemu-system-riscv32 -M virt -cpu rv32,$CPU,a=false,f=false,d=false,zawrs=false,zfa=false,zmmul=false -m 128M \
  -bios none -nographic -icount shift=0 -kernel build/demo_$TAG.elf "$@" > build/qemu_$TAG.log
tail -5 build/qemu_$TAG.log
