#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M7 Part 3 (boat VM only). usage: run_hw.sh verify|fpga|int8   (env: TAG=_random EXPORT_ARGS=--random SKIP_EXPORT=1)
#   verify : export -> x86_64 / bare-metal rv32ic (QEMU m=false) / wasm32 (Node) / Verilator kws_system;
#            objdump audits (0 mul/div/float); one FNV-1a 64 hash over 20 real PDM clips on every target
#   fpga   : yosys synth_ice40 (no -dsp) -> nextpnr-ice40 --up5k sg48 -> icetime -> icepack (UPduino v3.1 .bin)
#   int8   : the single-MAC INT8 control core through the identical flow (soft multiplier and 1x SB_MAC16)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/venv/bin/python}
OCS=${OCS:-$HOME/tools/oss-cad-suite/bin}
B=build
O=../results/m7_ice40_kws/hw${TAG:-}
mkdir -p $O $B
RTL="../rtl/kws_mem.sv ../rtl/pdm_cic.sv ../rtl/fft_frontend.sv ../rtl/xrac_kws_core.sv ../rtl/spi_loader.sv ../rtl/kws_top_up5k.sv"

verify() {
  [ -n "${SKIP_EXPORT:-}" ] || OMP_NUM_THREADS=4 $PY xrac_kws_int.py --export ${EXPORT_ARGS:-} 2>&1 | grep -v Warn | tail -1 | tee $O/export.log
  cp ../results/m7_ice40_kws/hash_python.json $O/hash_python.json
  echo "== x86_64"
  gcc -O2 -std=c99 -Wall -Wextra -I$B -Ic c/kws_main.c -o $B/kws_x86
  ./$B/kws_x86 > $O/x86.log; tail -1 $O/x86.log
  echo "== rv32ic bare metal"
  P=riscv64-unknown-elf
  E=$B/kws_rv32.elf
  $P-gcc -DBAREMETAL -march=rv32ic -mabi=ilp32 -O2 -std=c99 -Wall -ffreestanding -fno-builtin \
    -fno-tree-loop-distribute-patterns -nostdlib -nostartfiles -T c/link.ld -I$B -Ic c/kws_main.c -o $E 2>&1 | grep -v 'RWX' || true
  test -f $E
  $P-objdump -d $E > $B/kws_rv32.dis
  mn() { awk -F'\t' '/^ *[0-9a-f]+:\t/{split($3,a," "); print a[1]}'; }
  BAD='^(mul|mulh|mulhsu|mulhu|div|divu|rem|remu|c\.f(l|s)[wd](sp)?|f(l|s)[whdq]|f(add|sub|mul|div|sqrt|min|max|cvt|mv|eq|lt|le|class|sgnj|sgnjn|sgnjx|madd|msub|nmadd|nmsub|neg|abs)\..*|fmv|fcvt.*)$'
  CALLS='<__(mul|div|mod|udiv|umod|ashl|ashr|lshr|fix|float|extend|trunc|clz|ctz|mem)[a-z0-9]*>|<(memset|memcpy)>'
  {
    echo "readelf arch: $($P-readelf -A $E | grep -i arch | tr -s ' ')"
    echo "undefined symbols: $($P-nm -u $E | wc -l)"
    echo "instructions: $(mn < $B/kws_rv32.dis | wc -l)"
    echo "mul/div/rem/float: $(mn < $B/kws_rv32.dis | grep -cE "$BAD" || true)"
    echo "helper-call sites: $(grep -cE "$CALLS" $B/kws_rv32.dis || true)"
    echo "mnemonic histogram: $(mn < $B/kws_rv32.dis | sort | uniq -c | sort -rn | head -25 | awk '{printf "%s:%s ", $2, $1}')"
    $P-size -A $E | grep -E '^\.(text|rodata|data|bss|stack)'
  } | tee $O/rv32_audit.txt
  grep -q '^undefined symbols: 0$' $O/rv32_audit.txt && grep -q '^mul/div/rem/float: 0$' $O/rv32_audit.txt \
    && grep -q '^helper-call sites: 0$' $O/rv32_audit.txt
  t0=$SECONDS
  timeout 5000 qemu-system-riscv32 -M virt -cpu rv32,m=false,a=false,f=false,d=false,zawrs=false,zfa=false,zmmul=false \
    -m 128M -bios none -nographic -kernel $E > $O/rv32_qemu.log
  echo "qemu wall s: $((SECONDS - t0))" | tee $O/rv32_qemu.time; tail -1 $O/rv32_qemu.log
  echo "== wasm32"
  clang --target=wasm32 -O2 -DWASM -nostdlib -fno-builtin -Wl,--no-entry -Wl,--export=kws_run -Wl,--export=kws_out \
    -Wl,--initial-memory=33554432 -Wl,-z,stack-size=1048576 -I$B -Ic c/kws_main.c -o $B/kws.wasm
  wasm-objdump -d $B/kws.wasm > $B/kws_wasm.dis
  {
    echo "wasm bytes: $(stat -c %s $B/kws.wasm)"
    echo "instructions: $(grep -cE '^ [0-9a-f]+:' $B/kws_wasm.dis)"
    echo "mul/div/rem: $(grep -cE '\b(i32|i64)\.(mul|div_s|div_u|rem_s|rem_u)\b' $B/kws_wasm.dis || true)"
    echo "float ops: $(grep -cE '\bf(32|64)\.' $B/kws_wasm.dis || true)"
    echo "imports: $(wasm-objdump -x -j Import $B/kws.wasm | grep -c ' - ' || true)"
  } | tee $O/wasm_audit.txt
  grep -q '^mul/div/rem: 0$' $O/wasm_audit.txt && grep -q '^float ops: 0$' $O/wasm_audit.txt
  node c/run_wasm.js $B/kws.wasm 20 > $O/wasm.log; tail -2 $O/wasm.log
  echo "== Verilator kws_system (PDM_DIV=12: 12 MHz clock / 1 MHz PDM)"
  (cd $B && $OCS/verilator --cc --exe --build -O3 -j 6 -Wno-fatal -Wno-lint -Wno-style -I. --top-module kws_system \
      $RTL ../rtl/tb_kws.cpp -o tb_kws --Mdir obj_kws > ../$O/verilator_build.log 2>&1 || (tail -40 ../$O/verilator_build.log; exit 1))
  t0=$SECONDS
  (cd $B && ./obj_kws/tb_kws kws_flash.bin hash20_pdm.bin 20 12) > $O/verilator.log
  echo "verilator wall s: $((SECONDS - t0))" >> $O/verilator.log; tail -4 $O/verilator.log
  echo "== hash audit"
  $PY - $O <<'EOF'
import json, re, sys
o = sys.argv[1]
fh = lambda f: re.search(r"FINAL_HASH ([0-9a-f]{16})", open(f"{o}/{f}").read()).group(1)
preds = lambda f: [int(x, 16) for x in re.findall(r"pred ([0-9a-f]+)", open(f"{o}/{f}").read())]
hp = json.load(open(f"{o}/hash_python.json"))
H = {"python_int_ref": hp["python_hash"], "x86_64": fh("x86.log"), "rv32ic_qemu": fh("rv32_qemu.log"),
     "wasm32_node": fh("wasm.log"), "verilator_rtl": fh("verilator.log")}
P = {"python_int_ref": [c["pred"] for c in hp["per_clip"]], "x86_64": preds("x86.log"), "rv32ic_qemu": preds("rv32_qemu.log"),
     "wasm32_node": preds("wasm.log"), "verilator_rtl": preds("verilator.log")}
ok = len(set(H.values())) == 1 and all(p == P["python_int_ref"] for p in P.values())
res = {"hashes": H, "all_equal": ok, "mismatching_targets": [k for k, v in H.items() if v != H["python_int_ref"]],
       "preds": P["python_int_ref"], "labels": hp["labels"], "clips": hp["clips"],
       "pred_correct": sum(int(a == b) for a, b in zip(P["python_int_ref"], hp["labels"]))}
import numpy as np
for part in ("fe", "core"):
    try:
        a, b = np.fromfile(f"build/py_{part}0.bin", "<i4"), np.fromfile(f"build/tb_{part}0.bin", "<i4")
    except OSError:
        continue
    n = min(len(a), len(b))
    bad = np.flatnonzero(a[:n] != b[:n])
    res[f"clip0_{part}_words_py_rtl"] = [int(len(a)), int(len(b))]
    res[f"clip0_{part}_first_mismatch"] = int(bad[0]) if len(bad) else (None if len(a) == len(b) else n)
    if len(bad):
        i = int(bad[0])
        res[f"clip0_{part}_ctx"] = {"py": a[max(0, i - 3):i + 5].tolist(), "rtl": b[max(0, i - 3):i + 5].tolist(), "n_bad": int(len(bad))}
json.dump(res, open(f"{o}/hash_audit.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "clips"}))
sys.exit(0 if ok else 1)
EOF
}

fpga() {
  cd $B
  echo "== yosys (synth_ice40, no -dsp)"
  $OCS/yosys -q -l ../$O/yosys_pre.log -p "read_verilog -sv -DSYNTHESIS -I. $RTL; hierarchy -top kws_top_up5k; proc; flatten; opt; stat" >/dev/null
  $OCS/yosys -l ../$O/yosys.log -p "read_verilog -sv -DSYNTHESIS -I. $RTL; synth_ice40 -top kws_top_up5k -json kws_top_up5k.json; stat" >/dev/null
  echo "pre-techmap \$mul cells: $(grep -E '^\s+\$mul\b' ../$O/yosys_pre.log | awk '{s+=$2} END{print s+0}')" | tee ../$O/fpga_summary.txt
  grep -E 'SB_MAC16|SB_RAM40_4K|SB_SPRAM256KA|SB_LUT4|SB_CARRY|SB_DFF' ../$O/yosys.log | tail -12 | tee -a ../$O/fpga_summary.txt
  echo "== nextpnr-ice40 --up5k --package sg48"
  $OCS/nextpnr-ice40 --up5k --package sg48 --json kws_top_up5k.json --pcf ../rtl/upduino_v31.pcf --asc kws_top_up5k.asc \
    --freq 12 --report ../$O/nextpnr_report.json --seed 1 > ../$O/nextpnr.log 2>&1 || (tail -30 ../$O/nextpnr.log; exit 1)
  grep -A12 'Device utilisation' ../$O/nextpnr.log | tee -a ../$O/fpga_summary.txt
  grep -E 'Max frequency for clock' ../$O/nextpnr.log | tail -2 | tee -a ../$O/fpga_summary.txt
  echo "== icetime / icepack"
  $OCS/icetime -d up5k -P sg48 -c 12 -mtr ../$O/kws_top_up5k.rpt kws_top_up5k.asc 2>&1 | tail -3 | tee -a ../$O/fpga_summary.txt
  $OCS/icepack kws_top_up5k.asc kws_top_up5k.bin
  echo "== XRAC core alone (apples-to-apples with the INT8 control core)"
  $OCS/yosys -q -l ../$O/core_only_yosys.log -p "read_verilog -sv -DSYNTHESIS -I. $RTL; synth_ice40 -top xrac_core_only_up5k -json core_only.json; stat" >/dev/null
  $OCS/nextpnr-ice40 --up5k --package sg48 --json core_only.json --pcf ../rtl/xrac_core_only.pcf --asc core_only.asc --freq 12 \
    --report ../$O/core_only_nextpnr.json --seed 1 > ../$O/core_only_nextpnr.log 2>&1 || true
  { echo "== xrac core only"; grep -E "ICESTORM_LC:|ICESTORM_RAM:|ICESTORM_DSP:|ICESTORM_SPRAM:" ../$O/core_only_nextpnr.log | tail -4;
    grep "Max frequency" ../$O/core_only_nextpnr.log | tail -1; } | tee -a ../$O/fpga_summary.txt
  ls -la kws_top_up5k.bin | tee -a ../$O/fpga_summary.txt
  sha256sum kws_top_up5k.bin kws_flash.bin | tee -a ../$O/fpga_summary.txt
}

int8() {
  cd $B
  $PY ../rtl/int8_ref.py gen . small > /dev/null
  rm -f ../$O/int8_summary.txt
  for V in soft:0: mac16:0:-dsp serial:1:; do
    N=${V%%:*}; M=$(echo $V | cut -d: -f2); D=$(echo $V | cut -d: -f3)
    $OCS/yosys -l ../$O/int8_${N}_yosys.log -p "read_verilog -sv -DSYNTHESIS -DINT8_MULT=$M -I. ../rtl/kws_mem.sv ../rtl/int8_serial_core.sv; synth_ice40 $D -top int8_top_up5k -json int8_${N}.json; stat" >/dev/null
    $OCS/nextpnr-ice40 --up5k --package sg48 --json int8_${N}.json --pcf ../rtl/int8_up5k.pcf --asc int8_${N}.asc --freq 12 \
      --report ../$O/int8_${N}_nextpnr.json --seed 1 > ../$O/int8_${N}_nextpnr.log 2>&1 || true
    { echo "== int8 control: $N (MULT=$M $D)"; grep -E 'SB_MAC16|SB_LUT4|SB_CARRY' ../$O/int8_${N}_yosys.log | tail -3;
      grep -E 'ICESTORM_LC:|ICESTORM_RAM:|ICESTORM_DSP:|ICESTORM_SPRAM:' ../$O/int8_${N}_nextpnr.log | tail -4;
      grep -E 'Max frequency for clock' ../$O/int8_${N}_nextpnr.log | tail -1;
      $OCS/icetime -d up5k -P sg48 -c 12 -mtr ../$O/int8_${N}.rpt int8_${N}.asc 2>&1 | grep -E 'Timing estimate'; } | tee -a ../$O/int8_summary.txt
  done
  echo "== int8 functional + cycle checks (Verilator vs exact Python reference)"
  for M in 0 1; do
    $OCS/verilator --cc --exe --build -O3 -j 6 -Wno-fatal -Wno-lint -Wno-style -I. -GMULT=$M --top-module int8_serial_core \
        ../rtl/kws_mem.sv ../rtl/int8_serial_core.sv ../rtl/tb_int8.cpp -o tb_int8 --Mdir obj_int8_$M > ../$O/int8_verilator_build_$M.log 2>&1 \
        || (tail -30 ../$O/int8_verilator_build_$M.log; exit 1)
    for NET in small dscnn64; do
      $PY ../rtl/int8_ref.py gen . $NET > /dev/null
      FB=$($PY -c "import json;print(json.load(open('int8_expect.json'))['final_base'])")
      NO=$($PY -c "import json;print(len(json.load(open('int8_expect.json'))['expect']))")
      ./obj_int8_$M/tb_int8 int8_wmem.hex int8_amem.hex $FB $NO > ../$O/int8_tb_${M}_${NET}.log
      echo -n "MULT=$M ($([ $M = 0 ] && echo parallel || echo bit-serial)) " | tee -a ../$O/int8_summary.txt
      $PY ../rtl/int8_ref.py check . ../$O/int8_tb_${M}_${NET}.log | tee -a ../$O/int8_summary.txt
    done
  done
}

"$@"
