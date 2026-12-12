#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M10b-route-v2 job driver (boat.dev VM ONLY). Work dir $W (default ~/m10b2). One job per call:
#   txn                      record the per-cycle SRAM request streams (400k cycles, RTL DN C128 P64 / GDN-40 H128 P64)
#                            replayed onto latch_bank_slice
#   glbuild <d> <kind>       post-route gate-level Verilator model: kind = saif | vcd (flattened, flatten_gl.ys) or
#                            hsaif | hvcd (HIERARCHICAL routed netlist + Liberty-function cell modules, no flattening)
#   dn_gl                    DN: FULL C128 P64 + P128 (3 shards each) + directed + idle 20k + 32 x 8-step prefixes
#   slice_gl                 latch_bank_slice: dn_all / dn_wonly / gdn40_all / gdn40_wonly / idle
#   anchor <d> <arch> <j>    one FULL single-trace replay with phase-separated SAIFs (M10B_PHASE_SAIF=1)
#   xchk <d>                 equal-coverage SAIF-vs-VCD window: DN cycles [0,1000) of C128_s0_P64; GDN cycles
#                            [10000,11000) of H128_s0_P64 trace 0 (steady compute of step 1), +verilator+rand+reset+0
#                            in every build so all models see identical activity
#   xchkpw <d>               the five xchk power reports (flat SAIF pin-rescoped / unrescoped, flat VCD, hier SAIF, hier VCD)
#   power <d>                main post-route power reports (+ .inst.rpt for the clock-gating bound)
#   anchorpw <d> <arch> <j>  fix the anchor's phase SAIFs (saif_window_fix.py) and run power per phase
#   xprop <d> [nstep]        4-state Icarus replay of the routed netlist (tb_xprop_4state.sv), all-X start
#   pw <d> <act> <kind> <rpt> [rescope]   OpenSTA report_power (SPEF + SAIF/VCD) at 25 MHz
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
W=${W:-$HOME/m10b2}
PDK=${PDK:-$HOME/pdk}
LIB=$PDK/sky130_fd_sc_hd__tt_025C_1v80.lib
STA=${STA:-$HOME/OpenSTA/build/sta}
PY=${PY:-$HOME/venv/bin/python}
export PATH=$HOME/oss-cad-suite/bin:$PATH
mkdir -p $W/gl $W/power $W/logs $W/txn $W/xprop
name() { case $1 in dn) echo dn_head_tile_v2;; gdn40) echo gdn_head_tile_v2;; gdn8) echo gdn_head_tile_v2_m8;; slice) echo latch_bank_slice;; esac; }
tbof() { case $1 in dn) echo tb_dn_v2.cpp;; slice) echo tb_slice.cpp;; *) echo tb_gdn_v2.cpp;; esac; }
pfxof() { case $1 in dn) echo Vdn_head_tile_v2;; slice) echo Vlatch_bank_slice;; *) echo Vgdn_head_tile_v2;; esac; }
# --output-split-cfuncs (v2, after the GDN flat/hier builds' single giant eval function took cc1plus to 9.5-12.5 GB):
# compile-only, splits the generated C++ into many small functions; the simulated model is unchanged
GLF="--cc --exe --build -O3 -j ${GLJ:-2} --output-split 20000 --output-split-cfuncs 1000 -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT -Wno-MULTIDRIVEN --x-assign unique --x-initial unique"
GLC="-CFLAGS -O2 -CFLAGS -I$HERE -LDFLAGS -lcrypto"
JOB=$1; shift

flat() {  # flattened Liberty-function model of the routed netlist (identical recipe to v1)
  local D=$1
  if [ ! -f $W/gl/$D.flat.v ] || [ $W/pnr/$D.routed.v -nt $W/gl/$D.flat.v ]; then
    sed -e "s#@LIB@#$LIB#" -e "s#@ICG@#$HERE/sky130_icg_models.v#" -e "s#@IN@#$W/pnr/$D.routed.v#" -e "s#@TOP@#$(name $D)#" \
        -e "s#@OUT@#$W/gl/$D.flat.v#" flatten_gl.ys > $W/gl/${D}_flatten.ys
    yosys -q -l $W/logs/flatten_$D.log -s $W/gl/${D}_flatten.ys > /dev/null
  fi
}
cells() {  # Liberty-function cell modules (hierarchical simulation) - same functions as the flattened model
  [ -f $W/gl/sky130_cells.v ] || yosys -q -l $W/logs/sky130_cells.log -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr $W/gl/sky130_cells.v" > /dev/null
}
pw() {  # $1 design $2 activity $3 saif|vcd $4 report [$5 rescope 1|0]
  local A=$2
  if [ "$3" = saif ] && [ "${5:-1}" = 1 ]; then $PY saif_pinscope.py "$2" "${2%.saif}.pin.saif" > /dev/null; A="${2%.saif}.pin.saif"
  elif [ "$3" = saif ] && grep -q '^ *(\$auto\$' "$2"; then
    # yosys write_verilog temp nets ($auto$verilog_backend...) of the flattened latch model are not in the routed netlist
    # and break the OpenSTA SAIF parser: drop them
    grep -v '^ *(\$auto\$' "$2" > "${2%.saif}.c.saif"; A="${2%.saif}.c.saif"; fi
  LIB=$LIB NET=$W/pnr/$1.routed.v TOP=$(name $1) SPEF=$W/pnr/$1.spef MODE=power PERIOD_NS=40 ACT=$A ACTKIND=$3 \
    SCOPE=TOP/$(name $1) INST_RPT=${INST_RPT:-} $STA -no_init -exit sta_power.tcl > "$4" 2>&1
  grep -q "^Total" "$4" || { echo "report_power FAILED: $4" >&2; return 1; }
}

case $JOB in
txn)
  for d in dn gdn40; do
    case $d in dn) a=C128_s0_P64;; *) a=H128_s0_P64;; esac
    M10B_TXN=$W/txn/$d.bin M10B_TXN_CYCLES=400000 obj_rtl_$d/Vtb $W/vec $W/gold $a $W/txn/${d}_rtl > $W/txn/$d.out 2>&1
    echo "txn $d: $(stat -c %s $W/txn/$d.bin) bytes"
  done ;;
glbuild)
  D=$1; K=$2; TR=""; SRC=""; OBJ=$W/gl/obj_${D}_$K
  case $K in
    saif) flat $D; SRC=$W/gl/$D.flat.v; TR="--trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF";;
    vcd)  flat $D; SRC=$W/gl/$D.flat.v; TR="--trace-vcd --trace-underscore -CFLAGS -DTRACE_VCD";;
    hsaif) cells; SRC="$W/gl/sky130_cells.v $HERE/sky130_icg_models.v $W/pnr/$D.routed.v"; TR="--trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF";;
    hvcd)  cells; SRC="$W/gl/sky130_cells.v $HERE/sky130_icg_models.v $W/pnr/$D.routed.v"; TR="--trace-vcd --trace-underscore -CFLAGS -DTRACE_VCD";;
  esac
  rm -rf $OBJ
  # two steps: verilator_bin (~8.5 GB on the GDN flat models) exits before cc1plus (~5.7 GB each) starts - with --build
  # both are resident at once and user.slice (16.2 GB, swap.max = 0) OOM-kills the build
  verilator ${GLF/--build /} $GLC $TR --top-module $(name $D) --prefix $(pfxof $D) $SRC $(tbof $D) -Mdir $OBJ -o Vtb > $W/logs/glbuild_${D}_$K.log 2>&1 && \
    make -C $OBJ -f $(pfxof $D).mk -j ${GLJ:-2} >> $W/logs/glbuild_${D}_$K.log 2>&1
  [ -x $OBJ/Vtb ] && echo "glbuild $D $K OK" || { echo "glbuild $D $K FAILED"; tail -20 $W/logs/glbuild_${D}_$K.log; exit 1; } ;;
dn_gl)
  X=$W/gl/obj_dn_saif/Vtb; RR="+verilator+rand+reset+2"; pids=()
  ./gl_shards.sh dn C128_s0_P64 3 > $W/logs/gl_dn_P64.log 2>&1 & pids+=($!)
  ./gl_shards.sh dn C128_s0_P128 3 > $W/logs/gl_dn_P128.log 2>&1 & pids+=($!)
  $X $W/vec $W/gold directed_dn_edge $W/gl/dn_directed_dn_edge $RR > $W/gl/dn_directed_dn_edge.out 2>&1 & pids+=($!)
  M10B_IDLE=20000 $X $W/vec $W/gold directed_dn_edge $W/gl/dn_idle $W/gl/dn_idle.saif $RR > $W/gl/dn_idle.out 2>&1 & pids+=($!)
  M10B_TMAX=8 TAG=_prefix8 ./gl_shards.sh dn C128_s0_P64 1 > $W/logs/gl_dn_P64_prefix8.log 2>&1 & pids+=($!)
  M10B_TMAX=8 TAG=_prefix8 ./gl_shards.sh dn C128_s0_P128 1 > $W/logs/gl_dn_P128_prefix8.log 2>&1 & pids+=($!)
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc ;;
slice_gl)
  X=$W/gl/obj_slice_saif/Vtb; RR="+verilator+rand+reset+2"; pids=()
  for S in dn gdn40; do for M in all wonly; do
    $X $W/txn/$S.bin $M 400000 $W/gl/slice_${S}_$M.saif $RR > $W/gl/slice_${S}_$M.out 2>&1 & pids+=($!)
  done; done
  $X $W/txn/dn.bin idle 100000 $W/gl/slice_idle.saif $RR > $W/gl/slice_idle.out 2>&1 & pids+=($!)
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc ;;
anchor)
  D=$1; A=$2; J=$3; mkdir -p $W/gl/anchors
  P=$W/gl/anchors/${D}_${A}_j$J
  M10B_PHASE_SAIF=1 M10B_J0=$J M10B_J1=$((J + 1)) $W/gl/obj_${D}_saif/Vtb $W/vec $W/gold $A $P $P.saif \
    +verilator+rand+reset+2 > $P.out 2>&1 ;;
xchk)
  D=$1; RR="+verilator+rand+reset+0"; mkdir -p $W/gl/xchk
  if [ $D = dn ]; then
    for K in saif vcd hsaif hvcd; do
      case $K in *saif) f=$W/gl/xchk/dn_$K.saif;; *) f=$W/gl/xchk/dn_$K.vcd;; esac
      M10B_J0=0 M10B_J1=1 $W/gl/obj_dn_$K/Vtb $W/vec $W/gold C128_s0_P64 $W/gl/xchk/dn_$K $f 1000 $RR > $W/gl/xchk/dn_$K.out 2>&1 &
    done; wait
  else
    for K in saif vcd hsaif hvcd; do
      M10B_WIN=10000:1000 M10B_TMAX=3 M10B_J0=0 M10B_J1=1 $W/gl/obj_${D}_$K/Vtb $W/vec $W/gold H128_s0_P64 \
        $W/gl/xchk/${D}_$K $W/gl/xchk/${D}_$K $RR > $W/gl/xchk/${D}_$K.out 2>&1 &
    done; wait
    for K in saif vcd hsaif hvcd; do  # window start from the tb JSON, then exact SAIF fix / VCD time shift to t=0
      P=$W/gl/xchk/${D}_$K
      ts=$($PY -c "import json,sys; print([json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')][-1]['phase_cycles']['win'][1])" $P.out)
      case $K in
        *saif) $PY saif_window_fix.py 0,$ts ${P}_pre.saif ${P}_win.saif ;;
        *) $PY saif_window_fix.py --vcd $ts ${P}_win.vcd ${P}_win.shift.vcd ;;
      esac
    done
  fi ;;
xchkpw)  # the five xchk power reports read by v2_analysis.py xchk
  D=$1; X=$W/gl/xchk/$D; R=$W/power/${D}_xchk
  if [ $D = dn ]; then fs=${X}_saif.saif; fv=${X}_vcd.vcd; hs=${X}_hsaif.saif; hv=${X}_hvcd.vcd
  else fs=${X}_saif_win.fix.saif; fv=${X}_vcd_win.shift.vcd; hs=${X}_hsaif_win.fix.saif; hv=${X}_hvcd_win.shift.vcd; fi
  pw $D $fs saif ${R}_flat_saif_pin.rpt 1
  pw $D $fs saif ${R}_flat_saif.rpt 0
  pw $D $fv vcd ${R}_flat_vcd.rpt
  pw $D $hs saif ${R}_hier_saif.rpt 0
  pw $D $hv vcd ${R}_hier_vcd.rpt ;;
xprop)
  D=$1; N=${2:-4}; flat $D
  case $D in dn) DEF=XP_DN; A=directed_dn_edge; K=dn;; *) DEF=XP_GDN; A=directed_gdn_edge; K=gdn;; esac
  $PY xprop_vectors.py gen $HERE/../../results/m10b_preroute/rtl_vectors/$A.npz $K $N $W/xprop/${D}_vec > /dev/null
  iverilog -g2012 -D$DEF -DXP_TOP=$(name $D) -o $W/xprop/$D.vvp -s tb_xprop_4state tb_xprop_4state.sv $W/gl/$D.flat.v \
    > $W/xprop/${D}_iverilog.log 2>&1
  vvp -n $W/xprop/$D.vvp +ctrl=$W/xprop/${D}_vec_ctrl.hex +data=$W/xprop/${D}_vec_data.hex +nstep=$N > $W/xprop/${D}_vvp.log 2>&1 || true
  $PY xprop_vectors.py check $HERE/../../results/m10b_preroute/rtl_vectors/$A.npz $K $N $W/xprop/${D}_vvp.log $W/xprop/${D}_xprop.json ;;
power)  # main post-route power reports (+ per-instance reports for the clock-gating bound), sequential (RAM)
  D=$1; P=$W/power
  case $D in
    slice) for t in dn_all dn_wonly gdn40_all gdn40_wonly idle; do
             INST_RPT=$([ $t = idle ] && echo $P/slice_idle.inst.rpt) pw slice $W/gl/slice_$t.saif saif $P/slice_$t.rpt 0; done ;;
    dn) for x in C128_s0_P64:P64 C128_s0_P128:P128 idle:idle; do
          s=$([ ${x%%:*} = idle ] && echo dn_idle || echo dn_${x%%:*})
          INST_RPT=$P/dn_${x#*:}.inst.rpt pw dn $W/gl/$s.saif saif $P/dn_${x#*:}.rpt 1; done
        for x in P64 P128; do pw dn $W/gl/dn_C128_s0_${x}_prefix8.saif saif $P/dn_${x}_prefix8.rpt 1; done ;;
    *) for x in H128_s0_P64:P64 H128_s0_P128:P128 idle:idle; do
         s=$([ ${x%%:*} = idle ] && echo ${D}_idle || echo ${D}_${x%%:*})
         INST_RPT=$P/${D}_${x#*:}.inst.rpt pw $D $W/gl/$s.saif saif $P/${D}_${x#*:}.rpt 1; done ;;
  esac ;;
anchorpw)  # exact phase-window fix of one anchor's SAIFs, then OpenSTA power per phase (pin-rescoped, + .inst.rpt)
  D=$1; A=$2; J=$3; P=$W/gl/anchors/${D}_${A}_j$J; fs=""; ts=""
  for ph in clear t0 s1 s2 s3 drain; do
    t=$($PY -c "import json,sys; print([json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')][-1]['phase_cycles']['$ph'][1])" $P.out)
    fs="$fs ${P}_$ph.saif"; ts="$ts${ts:+,}$t"
  done
  $PY saif_window_fix.py $ts $fs
  for ph in clear t0 s1 s2 s3 drain; do
    INST_RPT=$W/power/anchor_${D}_${A}_j${J}_$ph.inst.rpt pw $D ${P}_$ph.fix.saif saif $W/power/anchor_${D}_${A}_j${J}_$ph.rpt 1
  done ;;
pw)
  pw "$@" ;;
*) echo "unknown job $JOB"; exit 2 ;;
esac
