#!/bin/bash
# Binary purity + footprint audit of build/demo_<tag>{,_fp}.elf (tag from vm_build.sh, e.g. B_k2, G_d76).
cd "$(dirname "$0")"
T=$1; E=build/demo_$T.elf; F=build/demo_${T}_fp.elf
P=riscv64-unknown-elf
echo "== ELF arch attribute"; $P-readelf -A $E | grep -i arch
echo "== undefined symbols (must be none: no libgcc / soft-mul / soft-float helpers linked or referenced)"
$P-nm -u $E | sed 's/^/  /'; echo "  count: $($P-nm -u $E | wc -l)"
# mnemonic column only (objdump tab-separated field 3)
mn() { awk -F'\t' '/^ *[0-9a-f]+:\t/{split($3,a," "); print a[1]}'; }
MUL='^(mul|mulh|mulhsu|mulhu)$'
BAD='^(mul|mulh|mulhsu|mulhu|div|divu|rem|remu|c\.f(l|s)[wd](sp)?|f(l|s)[whdq]|f(add|sub|mul|div|sqrt|min|max|cvt|mv|eq|lt|le|class|sgnj|sgnjn|sgnjx|madd|msub|nmadd|nmsub|neg|abs)\..*|fmv|fcvt.*|frcsr|fscsr|frrm|fsrm|frflags|fsflags)$'
CALLS='<__(mul|div|mod|udiv|umod|clz|ctz|add|sub|neg|cmp|fix|float|extend|trunc)[a-z0-9]*>'
$P-objdump -d $E > build/$T.dis.all
for fn in xrac_step xr_lin xr_norm xr_build_lut16 xr_build_lut81 i8gru_step i8_lin; do
  awk '/^[0-9a-f]+ <'$fn'(\.[a-z0-9.]+)?>:/{p=1} p&&/^$/{p=0} p' build/$T.dis.all > build/${T}_$fn.dis
  [ -s build/${T}_$fn.dis ] || { rm -f build/${T}_$fn.dis; continue; }
  n=$(mn < build/${T}_$fn.dis | wc -l)
  echo "== $(head -1 build/${T}_$fn.dis | grep -oE '<[^>]+>'): $n instructions; mul = $(mn < build/${T}_$fn.dis | grep -cE "$MUL"); mul/div/rem/float = $(mn < build/${T}_$fn.dis | grep -cE "$BAD"); helper calls = $(grep -cE "$CALLS" build/${T}_$fn.dis); calls -> $(grep -oE '(jal|call)\s.*<[^>]+>' build/${T}_$fn.dis | grep -oE '<[^>]+>' | sort -u | tr '\n' ' ')"
done
echo "== whole binary: $(mn < build/$T.dis.all | wc -l) instructions, mul = $(mn < build/$T.dis.all | grep -cE "$MUL"), mul/div/rem/float = $(mn < build/$T.dis.all | grep -cE "$BAD"), helper-call sites = $(grep -cE "$CALLS" build/$T.dis.all)"
echo "== mnemonic histogram of the engine functions"
cat build/${T}_*.dis | mn | sort | uniq -c | sort -rn | awk '{printf "%s:%s ", $2, $1} END{print ""}'
echo "== footprint build ($F): sections"
$P-size -A $F | grep -E '^\.(text|rodata|data|bss|stack)'
echo "  text+rodata+data+bss = $($P-size -A $F | awk '$1 ~ /^\.(text|rodata|data|bss)$/ {s+=$2} END{print s}')"
echo "== footprint: largest symbols"
$P-nm -S --size-sort $F | tail -6
W=$($P-nm -S $F | awk 'toupper($3)=="R" && $4 ~ /^(text8|smarthome|gru)_/ {s+=strtonum("0x"$2)} END{print s}')
TW=$($P-nm -S $F | awk 'toupper($3)=="R" && $4 ~ /^(text8|smarthome|gru)_.*_w$/ {s+=strtonum("0x"$2)} END{print s}')
echo "  model rodata bytes (all model arrays) = $W ; of which weight matrices (packed ternary or int8) = $TW"
