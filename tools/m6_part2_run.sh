#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M6 Part 2 (boat VM only): trained DN4 + shift -> C header -> x86_64 (gcc -O2, + UBSan run) and bare-metal rv32ic
# (no libc / libgcc) in qemu-system-riscv32 with m=false,zmmul=false and -icount shift=0. Writes results/m6_mqar_dn_rtl/part2/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/venv/bin/python}
CK=${CK:-results/m6_mqar_dn_rtl/mqar/fair_DN4S_s0_n1500_lr0.002.pt}
O=results/m6_mqar_dn_rtl/part2
mkdir -p $O build
SRC=tools/dn4_zero_mul_verify.c

[ -n "${SKIP_EXPORT:-}" ] || OMP_NUM_THREADS=2 $PY tools/export_dn4_c.py --ckpt $CK --out build/dn4_model.h --json $O/export.json | tail -1

echo "== source purity (code with // comments stripped; header included)"
n_src=$(sed 's://.*$::' $SRC | grep -cE '[*/%]|\bfloat\b|\bdouble\b' || true)
n_hdr=$(sed 's://.*$::' build/dn4_model.h | grep -cE '[*/%]|\bfloat\b|\bdouble\b' || true)
echo "lines with * / % float double: source=$n_src header=$n_hdr" | tee $O/source_purity.txt
[ "$n_src" = 0 ] && [ "$n_hdr" = 0 ]

echo "== native x86_64"
gcc -O2 -std=c99 -Wall -Wextra -Ibuild $SRC -o build/dn4_x86
./build/dn4_x86 > $O/x86.log; tail -9 $O/x86.log
gcc -O1 -g -std=c99 -fsanitize=undefined,signed-integer-overflow,shift -fno-sanitize-recover=all -Ibuild $SRC -o build/dn4_x86_ubsan
./build/dn4_x86_ubsan > $O/x86_ubsan.log 2>&1; tail -2 $O/x86_ubsan.log

echo "== bare-metal rv32ic"
P=riscv64-unknown-elf
E=build/dn4_rv32.elf
$P-gcc -DBAREMETAL -march=rv32ic -mabi=ilp32 -O2 -std=c99 -Wall -Wextra -ffreestanding -fno-builtin \
  -fno-tree-loop-distribute-patterns -nostdlib -nostartfiles -T esp32_xrac/link.ld -Ibuild $SRC -o $E 2>&1 | grep -v 'RWX permissions' || true
test -f $E
$P-objdump -d $E > build/dn4_rv32.dis
mn() { awk -F'\t' '/^ *[0-9a-f]+:\t/{split($3,a," "); print a[1]}'; }
MUL='^(mul|mulh|mulhsu|mulhu)$'
BAD='^(mul|mulh|mulhsu|mulhu|div|divu|rem|remu|c\.f(l|s)[wd](sp)?|f(l|s)[whdq]|f(add|sub|mul|div|sqrt|min|max|cvt|mv|eq|lt|le|class|sgnj|sgnjn|sgnjx|madd|msub|nmadd|nmsub|neg|abs)\..*|fmv|fcvt.*|frcsr|fscsr|frrm|fsrm|frflags|fsflags)$'
CALLS='<__(mul|div|mod|udiv|umod|clz|ctz|add|sub|neg|cmp|ashl|ashr|lshr|fix|float|extend|trunc)[a-z0-9]*>'
{
  echo "readelf arch: $($P-readelf -A $E | grep -i arch | tr -s ' ')"
  echo "undefined symbols: $($P-nm -u $E | wc -l)"
  echo "instructions: $(mn < build/dn4_rv32.dis | wc -l)"
  echo "mul: $(mn < build/dn4_rv32.dis | grep -cE "$MUL" || true)"
  echo "mul/div/rem/float: $(mn < build/dn4_rv32.dis | grep -cE "$BAD" || true)"
  echo "helper-call sites: $(grep -cE "$CALLS" build/dn4_rv32.dis || true)"
  echo "mnemonic histogram: $(mn < build/dn4_rv32.dis | sort | uniq -c | sort -rn | awk '{printf "%s:%s ", $2, $1}')"
  $P-size -A $E | grep -E '^\.(text|rodata|data|bss|stack)'
} | tee $O/rv32_audit.txt
grep -q '^undefined symbols: 0$' $O/rv32_audit.txt && grep -q '^mul/div/rem/float: 0$' $O/rv32_audit.txt \
  && grep -q '^helper-call sites: 0$' $O/rv32_audit.txt
t0=$SECONDS; timeout 7000 qemu-system-riscv32 -M virt -cpu rv32,m=false,a=false,f=false,d=false,zawrs=false,zfa=false,zmmul=false \
  -m 128M -bios none -nographic -icount shift=0 -kernel $E > $O/rv32_qemu.log
echo "qemu wall s: $((SECONDS - t0))" | tee $O/rv32_qemu.time
tail -9 $O/rv32_qemu.log
$PY - "$O" <<'EOF'
import json, re, sys
o = sys.argv[1]
def parse(f):
    t = open(f).read()
    kv = {k: v for k, v in re.findall(r"^([a-z0-9_]+)=(?:0x)?([0-9a-f]+)$", t, re.M)}
    kv["result"] = "PASS" if "RESULT PASS" in t else "FAIL"
    kv["seq"] = re.findall(r"^seq [0-9a-f]+ fnv64=([0-9a-f]+)$", t, re.M)
    return kv
x, r, e = parse(f"{o}/x86.log"), parse(f"{o}/rv32_qemu.log"), json.load(open(f"{o}/export.json"))
nt = int(r["tokens"], 16)
s = {"python_global_fnv64": e["global_fnv64"], "x86_global_fnv64": x["global_fnv64"], "rv32_global_fnv64": r["global_fnv64"],
     "identical_3way": e["global_fnv64"] == x["global_fnv64"] == r["global_fnv64"],
     "per_seq_identical_3way": e["seq_fnv64"] == x["seq"] == r["seq"],
     "tokens": nt, "x86_result": x["result"], "rv32_result": r["result"],
     **{f"{p}_{k}": int(d[k], 16) for p, d in (("x86", x), ("rv32", r)) for k in
        ("logit_hash_mismatch_tokens", "state_hash_mismatch_token_layers", "seq_hash_mismatch", "seq0_logit_element_mismatch")},
     "rv32_instret_per_token_total": round(int(r["instret_total_forward"], 16) / nt, 1),
     "rv32_instret_per_token_dn_mixer_state_4layers": round(int(r["instret_dn_mixer_state"], 16) / nt, 1),
     "rv32_instret_per_token_per_layer_per_head_state": round(int(r["instret_dn_mixer_state"], 16) / nt / 24, 1)}
json.dump(s, open(f"{o}/summary.json", "w"), indent=1)
print(json.dumps(s, indent=1))
EOF
