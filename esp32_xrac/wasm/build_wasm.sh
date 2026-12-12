#!/bin/bash
# Build + audit + verify the WASM demo on the VM (never on the Mac). Needs ../gen (Demo B lut81 header + golden json).
set -e
cd "$(dirname "$0")"
R=../results_m35; mkdir -p $R
clang --target=wasm32 -O2 -std=c99 -nostdlib -fno-builtin -ffreestanding -Wall -Wextra -Wno-unused-function \
  -I .. -I ../gen -Wl,--no-entry -Wl,--export=xr_reset -Wl,--export=xr_step -Wl,--export=xr_logits \
  -Wl,--export=xr_vocab -Wl,--export=xr_state_bytes -o smarthome.wasm xrac_wasm.c
ls -l smarthome.wasm | awk '{print "wasm bytes", $5}' | tee $R/wasm_audit.txt
wasm-objdump -x -j Import smarthome.wasm | tee -a $R/wasm_audit.txt
wasm-objdump -d smarthome.wasm > $R/wasm_objdump.txt
wasm2wat smarthome.wasm > smarthome.wat
BAD='(i32|i64)\.(mul|div_s|div_u|rem_s|rem_u)|f32\.|f64\.'
{
  echo "== whole module: $(grep -cE '^ [0-9a-f]+:' $R/wasm_objdump.txt) instruction lines; mul/div/rem/float = $(grep -cE "$BAD" $R/wasm_objdump.txt); in wat: $(grep -cE "$BAD" smarthome.wat)"
  awk '/^[0-9a-f]+ func\[[0-9]+\] <[^>]+>:/{match($0,/<[^>]+>/); f=substr($0,RSTART,RLENGTH)} /^ [0-9a-f]+:/{n[f]++; if ($0 ~ /'"$BAD"'/) b[f]++} END{for (f in n) printf "== %s: %d instruction lines; mul/div/rem/float = %d\n", f, n[f], b[f]+0}' $R/wasm_objdump.txt | sort
  echo "== opcode histogram (whole module)"
  awk -F'[|] ' '/^ [0-9a-f]+:/{split($2,a," "); print a[1]}' $R/wasm_objdump.txt | sort | uniq -c | sort -rn | awk '{printf "%s:%s ", $2, $1} END{print ""}'
} | tee -a $R/wasm_audit.txt
node verify_wasm.mjs smarthome.wasm ../gen/smarthome_golden.json | tee $R/wasm_verify.txt
python3 build_html.py smarthome.wasm index.template.html index.html | tee -a $R/wasm_verify.txt
