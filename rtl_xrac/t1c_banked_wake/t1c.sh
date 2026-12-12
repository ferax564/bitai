#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C Phase 2 job driver (boat VM only). Derived from t1b_body_icg/t1b.sh, head blocks only. Work dir $W (~/t1c/p2).
# prep | rtlgate | synth <d..> | route <d> | sta <d> | glbuild <d> <kind> | dn_gl | gdn_gl | anchor | xchk | xchkpw | xprop | power | anchorpw | pw
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
W=${W:-$HOME/t1c/p2}
PDK=${PDK:-$HOME/pdk}
LIB=$PDK/sky130_fd_sc_hd__tt_025C_1v80.lib
STA=${STA:-$HOME/OpenSTA/build/sta}
PY=${PY:-$HOME/venv/bin/python}
REPO=$(cd ../.. && pwd)
export PATH=$HOME/oss-cad-suite/bin:$PATH
# NODE=asap7: same verification jobs on the ASAP7 routed heads (asap7/run.sh fills $W/pnr); libraries in ps / fF / pW, 250 MHz
ICGM=sky130_icg_models.v; ICGL=sky130_icg_latch_models.v; STAT=sta_power.tcl; PER=40
if [ "${NODE:-sky130}" = asap7 ]; then
  [ $W != $HOME/t1c/p2 ] || { echo "NODE=asap7 needs its own W"; exit 2; }
  LIB=$(echo $HOME/pdk7/*.lib); ICGM=asap7/icg_asap7_models.v; ICGL=asap7/icg_asap7_latch_models.v; STAT=asap7/sta_asap7.tcl; PER=4000
fi
rdlib() { local l; for l in $LIB; do echo "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $l"; done; }
export W LIB
mkdir -p $W/synth $W/pnr $W/sta $W/gl $W/power $W/logs $W/xprop $W/rtl
L=$W/logs/phase.log
log() { echo "$(date -u +%FT%T) $*" | tee -a $L; }
name() { case $1 in dn_cg) echo dn_head_tile_cg;; gdn40_cg) echo gdn_head_tile_cg;; xrac) echo xrac_tile_i8;; int8) echo int8_tile;; esac; }
readcmd() { case $1 in
  dn_cg) echo "read_slang -DSYNTHESIS -I. dn_head_tile_cg.sv --top dn_head_tile_cg";;
  gdn40_cg) echo "read_slang -DSYNTHESIS -I. gdn_head_tile_cg.sv --top gdn_head_tile_cg -G NMUL_PER_LANE=5";;
  xrac) echo "read_slang -DSYNTHESIS -I. -Igen tern_lane_i8.sv xrac_tile_i8.sv --top xrac_tile_i8 -G L=16";;
  int8) echo "read_slang -DSYNTHESIS -I. -Igen int8_lane.sv m1_post.sv int8_tile.sv --top int8_tile -G L=16";;
esac; }
tbof() { case $1 in dn_cg) echo tb_dn_v2.cpp;; gdn40_cg) echo tb_gdn_v2.cpp;; *) echo tb_body.cpp;; esac; }
pfxof() { case $1 in dn_cg) echo Vdn_head_tile_v2;; gdn40_cg) echo Vgdn_head_tile_v2;; *) echo Vbody;; esac; }
wbof() { case $1 in xrac) echo 2;; int8) echo 8;; *) echo 0;; esac; }
isbody() { [ "$1" = xrac ] || [ "$1" = int8 ]; }
# --output-split-cfuncs: compile-only split of the generated C++ (v2 OOM lesson); simulated model unchanged
GLF="--cc --exe -O3 --output-split 20000 --output-split-cfuncs 1000 -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT -Wno-MULTIDRIVEN --x-assign unique --x-initial unique"
[ "${NODE:-}" = asap7 ] && HP="-CFLAGS -DHALF_PS=2000" || HP=""
GLC="$HP -CFLAGS -O2 -CFLAGS -I$HERE -LDFLAGS -lcrypto"
JOB=$1; shift

flat() {  # $1 design, $2 ICG model file, $3 output suffix
  local D=$1 M=${2:-$ICGM} O=$1${3:-}
  if [ ! -f $W/gl/$O.flat.v ] || [ $W/pnr/$D.routed.v -nt $W/gl/$O.flat.v ]; then
    { rdlib; grep -v '^read_liberty' flatten_gl.ys; } | sed -e "s#@ICG@#$HERE/$M#" -e "s#@IN@#$W/pnr/$D.routed.v#" -e "s#@TOP@#$(name $D)#" \
        -e "s#@OUT@#$W/gl/$O.flat.v#" > $W/gl/${O}_flatten.ys
    yosys -q -l $W/logs/flatten_$O.log -s $W/gl/${O}_flatten.ys > /dev/null
  fi
}
cells() {
  [ -f $W/gl/cells.v ] || { rdlib > $W/gl/cells.ys; echo "write_verilog -noattr $W/gl/cells.v" >> $W/gl/cells.ys; yosys -q -l $W/logs/cells.log -s $W/gl/cells.ys > /dev/null; }
}
pw() {  # $1 design $2 activity $3 saif|vcd $4 report [$5 rescope 1|0]
  local A=$2
  # Yosys-internal $auto$ nets (inlined ICG-model processes) are not netlist nets: OpenSTA's SAIF reader rejects them
  if [ "$3" = saif ] && [ "${5:-1}" = 1 ]; then $PY saif_pinscope.py "$2" "${2%.saif}.pin0.saif" $W/pnr/$1.routed.v > /dev/null
    { grep -v '^ *(\$auto\$' "${2%.saif}.pin0.saif" || true; } > "${2%.saif}.pin.saif"; rm -f "${2%.saif}.pin0.saif"; A="${2%.saif}.pin.saif"
  elif [ "$3" = saif ] && grep -q '^ *(\$auto\$' "$2"; then grep -v '^ *(\$auto\$' "$2" > "${2%.saif}.c.saif"; A="${2%.saif}.c.saif"; fi
  LIB="$LIB" NET=$W/pnr/$1.routed.v TOP=$(name $1) SPEF=$W/pnr/$1.spef MODE=power PERIOD_NS=$PER ACT=$A ACTKIND=$3 \
    SCOPE=TOP/$(name $1) INST_RPT=${INST_RPT:-} $STA -no_init -exit $STAT > "$4" 2>&1
  grep -q "^Total" "$4" || { echo "report_power FAILED: $4" >&2; return 1; }
}
vbuild() {  # $1 obj dir, $2 log, rest: verilator args. Two steps (verilator_bin exits before cc1plus starts; v2 OOM lesson)
  local OBJ=$1 LOGF=$2; shift 2
  rm -rf $OBJ
  verilator $GLF $GLC "$@" -Mdir $OBJ -o Vtb > $LOGF 2>&1 && make -C $OBJ -f $(ls $OBJ | grep -E '^V.*\.mk$' | grep -v _classes | head -1) -j ${GLJ:-2} >> $LOGF 2>&1
  [ -x $OBJ/Vtb ]
}

case $JOB in
prep)
  $PY npz2bin.py $REPO/results/m10b_preroute/rtl_vectors $W/vec > $W/logs/npz2bin.log 2>&1
  for a in C128_s0_P64 C128_s0_P128 directed_dn_edge H128_s0_P64 H128_s0_P128 directed_gdn_edge; do
    OMP_NUM_THREADS=1 $PY golden_ref.py $REPO/results/m10b_preroute/rtl_vectors $W/gold $a >> $W/logs/golden_ref.log 2>&1 &
  done; wait
  cat $W/logs/golden_ref.log ;;
rtlgate)  # the mandatory RTL bit-exact gate before PnR
  RF="-Wno-fatal -Wno-WIDTH -Wno-UNUSEDSIGNAL -Wno-DECLFILENAME -Wno-MULTIDRIVEN -Wno-LATCH -Wno-COMBDLY"
  (GLJ=4 vbuild $W/rtl/obj_dn_cg $W/logs/build_rtl_dn_cg.log $RF --top-module dn_head_tile_cg --prefix Vdn_head_tile_v2 \
     sky130_icg_models.v dn_head_tile_cg.sv tb_dn_v2.cpp; echo "rtl build dn_cg rc=$?") &
  (GLJ=4 vbuild $W/rtl/obj_gdn40_cg $W/logs/build_rtl_gdn40_cg.log $RF --top-module gdn_head_tile_cg --prefix Vgdn_head_tile_v2 \
     -GNMUL_PER_LANE=5 sky130_icg_models.v gdn_head_tile_cg.sv tb_gdn_v2.cpp; echo "rtl build gdn40_cg rc=$?") &
  wait
  for d in dn_cg:C128_s0_P64 dn_cg:C128_s0_P128 dn_cg:directed_dn_edge gdn40_cg:H128_s0_P64 gdn40_cg:H128_s0_P128 gdn40_cg:directed_gdn_edge; do
    D=${d%%:*}; a=${d#*:}
    $W/rtl/obj_$D/Vtb $W/vec $W/gold $a $W/rtl/${D}_$a > $W/rtl/${D}_$a.out 2>&1 &
  done; wait
  "$0" rtlgate_summary ;;
rtlgate_summary)
  bad=$({ grep -h -o '"[a-z_]*\(mismatch\|violations\)": [1-9][0-9]*' $W/rtl/{dn,gdn40}_cg_*.out || true; } | wc -l)
  ovf=$({ cat $W/rtl/{dn,gdn40}_cg_*.out | grep M10B_OVF || true; } | wc -l)
  n=$({ grep -l '"total_cycles"' $W/rtl/{dn,gdn40}_cg_*.out || true; } | wc -l)
  log "RTL GATE (dn_cg x3, gdn40_cg x3, final T1-B RTL): runs=$n nonzero_mismatch_fields=$bad M10B_OVF=$ovf"
  [ "$n" = 6 ] && [ "$bad" = 0 ] && [ "$ovf" = 0 ] ;;
synth)
  for D in "$@"; do
    O=$W/synth/$D
    sed -e "s#@READ@#$(readcmd $D)#" -e "s#@TOP@#$(name $D)#g" -e "s#@NAME@#$(name $D)#" \
        -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$O#g" -e "s#@DPS@#40000#" synth.ys > $O.ys
    (yosys -m slang -q -l $O.yosys.log -s $O.ys > /dev/null 2>&1; echo "synth $D rc=$?") &
  done; wait
  for D in "$@"; do
    echo "== $D coarse \$mul/\$macc/\$div/\$mod: $(grep -E '\$(mul|macc|div|mod|divfloor|modfloor|pow)(_[0-9]+)? *$' $W/synth/${D}_coarse_stat.txt | tr -s ' ' | tr '\n' ';' || true)"
    grep -E "Chip area|cells$|dlclkp" $W/synth/${D}_mapped_stat.txt | head -5
  done ;;
route)
  D=$1; U=${UTIL:-25}; DN=${DENS:-0.4}; PMD=${PIN_MIN_DIST:-4.0}; T=${THREADS:-6}
  N=$W/synth/${D}_netlist.v
  if grep -q "1'h[01];" $N; then  # tie-cell post-pass (no-op for the corrected synth.ys order)
    cp $N $W/synth/${D}_netlist.pre_tie.v
    sed -e "s#@IN@#$W/synth/${D}_netlist.pre_tie.v#" -e "s#@OUT@#$N#g" -e "s#@LIB@#$LIB#" -e "s#@TOP@#$(name $D)#" fixup_ties.ys > $W/synth/${D}_fixup.ys
    yosys -q -l $W/synth/${D}_fixup.log -s $W/synth/${D}_fixup.ys > /dev/null
  fi
  ( PDK=$PDK NET=$N TOP=$(name $D) OUT=$W/pnr/$D PERIOD_NS=40 UTIL=$U DENS=$DN PIN_MIN_DIST=$PMD THREADS=$T POST_CTS_REPAIR=1 \
      ./or_docker.sh -no_init -exit route_sky130.tcl > $W/logs/pnr_$D.log 2>&1 ) &
  rp=$!
  sleep 60
  for c in $(sudo docker ps -q); do
    sudo docker inspect --format '{{json .Config.Env}}' $c | tr ',' '\n' | grep -E 'OUT=|UTIL|DENS|PIN_MIN|PERIOD|THREADS|NET=|TOP=|POST_CTS' | sed "s#$HOME/#~/#"
  done > $W/logs/pnr_env_$D.txt
  log "$D route launched; env: $(tr '\n' ' ' < $W/logs/pnr_env_$D.txt)"
  wait $rp || true
  log "$D route exited"
  if ! grep -q ROUTE_DONE $W/logs/pnr_$D.log; then
    [ -f $W/pnr/$D.droute.odb ] || { log "$D: no droute.odb - route failed"; exit 1; }
    PDK=$PDK OUT=$W/pnr/$D PERIOD_NS=40 THREADS=$T ./or_docker.sh -no_init -exit post_route.tcl > $W/logs/pnr_${D}_post.log 2>&1
    grep -q ROUTE_DONE $W/logs/pnr_${D}_post.log || { log "$D post_route FAILED"; exit 1; }
    log "$D post-route resumed from droute.odb OK"
  fi
  log "$D DRC: $(grep 'Number of violations' $W/logs/pnr_$D.log | tail -1) ; drc.rpt lines $(grep -c . $W/pnr/$D.drc.rpt || true)"
  touch $W/pnr/$D.ready ;;
sta)
  D=$1
  LIB="$LIB" NET=$W/pnr/$D.routed.v TOP=$(name $D) SPEF=$W/pnr/$D.spef MODE=timing $STA -no_init -exit $STAT > $W/sta/${D}_timing.rpt 2>&1
  grep -E "^TIMING|^FMAX|^ICG" $W/sta/${D}_timing.rpt | tee -a $L
  v=$(sed -n '/=== ELECTRICAL_VIOLATORS ===/,/=== ELECTRICAL_VIOLATORS_END/p' $W/sta/${D}_timing.rpt | grep -c VIOLATED || true)
  log "$D SPEF electrical violators: $v ; dlclkp in routed netlist: $(grep -cE 'sky130_fd_sc_hd__dlclkp|ICGx' $W/pnr/$D.routed.v || true)"
  [ "$v" = 0 ] ;;
glbuild)
  D=$1; K=$2; TR=""; SRC=""; OBJ=$W/gl/obj_${D}_$K; EX=""
  case $K in
    saif) flat $D; SRC=$W/gl/$D.flat.v; TR="--trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF";;
    vcd)  flat $D; SRC=$W/gl/$D.flat.v; TR="--trace-vcd --trace-underscore -CFLAGS -DTRACE_VCD";;
    lsaif) flat $D $ICGL _latch; SRC=$W/gl/${D}_latch.flat.v; TR="--trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF";;
    hsaif) cells; SRC="$W/gl/cells.v $HERE/$ICGM $W/pnr/$D.routed.v"; TR="--trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF";;
    hvcd)  cells; SRC="$W/gl/cells.v $HERE/$ICGM $W/pnr/$D.routed.v"; TR="--trace-vcd --trace-underscore -CFLAGS -DTRACE_VCD";;
  esac
  isbody $D && EX="-CFLAGS -DTOPC=Vbody -CFLAGS -DLANES=16 -CFLAGS -DWB=$(wbof $D)"
  vbuild $OBJ $W/logs/glbuild_${D}_$K.log $TR $EX --top-module $(name $D) --prefix $(pfxof $D) $SRC $(tbof $D) \
    && echo "glbuild $D $K OK" || { echo "glbuild $D $K FAILED"; tail -20 $W/logs/glbuild_${D}_$K.log; exit 1; } ;;
dn_gl)
  X=$W/gl/obj_dn_cg_saif/Vtb; RR="+verilator+rand+reset+2"; pids=()
  ./gl_shards.sh dn_cg C128_s0_P64 3 > $W/logs/gl_dn_cg_P64.log 2>&1 & pids+=($!)
  ./gl_shards.sh dn_cg C128_s0_P128 3 > $W/logs/gl_dn_cg_P128.log 2>&1 & pids+=($!)
  # v2 hygiene item 6: the directed run passes an explicit SAIF path
  $X $W/vec $W/gold directed_dn_edge $W/gl/dn_cg_directed_dn_edge $W/gl/dn_cg_directed_dn_edge.saif $RR > $W/gl/dn_cg_directed_dn_edge.out 2>&1 & pids+=($!)
  M10B_IDLE=20000 $X $W/vec $W/gold directed_dn_edge $W/gl/dn_cg_idle $W/gl/dn_cg_idle.saif $RR > $W/gl/dn_cg_idle.out 2>&1 & pids+=($!)
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc ;;
gdn_gl)  # FULL directed (2 shards) + 32 x 8-step P64/P128 samples (4 shards each) + idle
  D=gdn40_cg; X=$W/gl/obj_${D}_saif/Vtb; pids=()
  M10B_IDLE=20000 $X $W/vec $W/gold directed_gdn_edge $W/gl/${D}_idle $W/gl/${D}_idle.saif +verilator+rand+reset+2 > $W/gl/${D}_idle.out 2>&1 & pids+=($!)
  ./gl_shards.sh $D directed_gdn_edge 2 > $W/logs/gl_${D}_directed.log 2>&1 & pids+=($!)
  M10B_TMAX=8 ./gl_shards.sh $D H128_s0_P64 4 > $W/logs/gl_${D}_P64.log 2>&1 & pids+=($!)
  M10B_TMAX=8 ./gl_shards.sh $D H128_s0_P128 4 > $W/logs/gl_${D}_P128.log 2>&1 & pids+=($!)
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc ;;
anchor)
  D=$1; A=$2; J=$3; mkdir -p $W/gl/anchors
  P=$W/gl/anchors/${D}_${A}_j$J
  M10B_PHASE_SAIF=1 M10B_J0=$J M10B_J1=$((J + 1)) $W/gl/obj_${D}_saif/Vtb $W/vec $W/gold $A $P $P.saif \
    +verilator+rand+reset+2 > $P.out 2>&1 ;;
xchk)
  D=$1; RR="+verilator+rand+reset+0"; mkdir -p $W/gl/xchk
  if [ $D = dn_cg ]; then
    for K in saif vcd hsaif hvcd; do
      case $K in *saif) f=$W/gl/xchk/${D}_$K.saif;; *) f=$W/gl/xchk/${D}_$K.vcd;; esac
      M10B_J0=0 M10B_J1=1 $W/gl/obj_${D}_$K/Vtb $W/vec $W/gold C128_s0_P64 $W/gl/xchk/${D}_$K $f 1000 $RR > $W/gl/xchk/${D}_$K.out 2>&1 &
    done; wait
  elif isbody $D; then
    S=$(ls/$D/*.stim | head -1)
    for K in saif vcd hsaif hvcd; do
      case $K in *saif) f=$W/gl/xchk/${D}_$K.saif;; *) f=$W/gl/xchk/${D}_$K.vcd;; esac
      T1B_TRACE_CYCLES=2000 $W/gl/obj_${D}_$K/Vtb $S ${S%.stim}.gold $W/gl/xchk/${D}_$K.json $f $RR > $W/gl/xchk/${D}_$K.out 2>&1 &
    done; wait
  else
    for K in saif vcd hsaif hvcd; do
      M10B_WIN=10000:1000 M10B_TMAX=3 M10B_J0=0 M10B_J1=1 $W/gl/obj_${D}_$K/Vtb $W/vec $W/gold H128_s0_P64 \
        $W/gl/xchk/${D}_$K $W/gl/xchk/${D}_$K $RR > $W/gl/xchk/${D}_$K.out 2>&1 &
    done; wait
    for K in saif vcd hsaif hvcd; do
      P=$W/gl/xchk/${D}_$K
      ts=$($PY -c "import json,sys; print([json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')][-1]['phase_cycles']['win'][1])" $P.out)
      case $K in
        *saif) $PY saif_window_fix.py 0,$ts ${P}_pre.saif ${P}_win.saif ;;
        *) $PY saif_window_fix.py --vcd $ts ${P}_win.vcd ${P}_win.shift.vcd ;;
      esac
    done
  fi ;;
xchkpw)
  D=$1; X=$W/gl/xchk/$D; R=$W/power/${D}_xchk
  if [ $D = gdn40_cg ]; then fs=${X}_saif_win.fix.saif; fv=${X}_vcd_win.shift.vcd; hs=${X}_hsaif_win.fix.saif; hv=${X}_hvcd_win.shift.vcd
  else fs=${X}_saif.saif; fv=${X}_vcd.vcd; hs=${X}_hsaif.saif; hv=${X}_hvcd.vcd; fi
  pw $D $fs saif ${R}_flat_saif_pin.rpt 1
  pw $D $fs saif ${R}_flat_saif.rpt 0
  pw $D $fv vcd ${R}_flat_vcd.rpt
  pw $D $hs saif ${R}_hier_saif.rpt 0
  pw $D $hv vcd ${R}_hier_vcd.rpt ;;
latchchk)  # same stimulus, same init, true transparent-low latch vs negedge-captured ICG model: outputs and power
  D=$1; mkdir -p $W/gl/latchchk
  [ $D = dn_cg ] && A=directed_dn_edge || A=directed_gdn_edge
  for K in saif lsaif; do
    P=$W/gl/latchchk/${D}_$K
    M10B_J0=0 M10B_J1=1 M10B_TMAX=8 $W/gl/obj_${D}_$K/Vtb $W/vec $W/gold $A $P $P.saif +verilator+rand+reset+0 > $P.out 2>&1 &
  done; wait
  for K in saif lsaif; do pw $D $W/gl/latchchk/${D}_$K.saif saif $W/power/${D}_latchchk_$K.rpt 1; done ;;
xprop)  # 4-state, hierarchical (cells.v + netlist), true transparent-low ICG latch. xprop <design> <nstep> [pre|routed]
  D=$1; N=${2:-4}; V=${3:-pre}; X=$W/xprop/${D}_$V; cells
  NL=$W/synth/${D}_netlist.v; [ $V = routed ] && NL=$W/pnr/$D.routed.v
  case $D in dn_cg) DEF=XP_DN; A=directed_dn_edge; K=dn;; *) DEF=XP_GDN; A=directed_gdn_edge; K=gdn;; esac
  Z=$REPO/results/m10b_preroute/rtl_vectors/${XA:-$A}.npz
  $PY xprop_vectors.py gen $Z $K $N ${X}_vec > /dev/null
  iverilog -g2012 -D$DEF -DXP_TOP=$(name $D) -o $X.vvp -s tb_xprop_4state tb_xprop_4state.sv $ICGL $W/gl/cells.v $NL > ${X}_iverilog.log 2>&1
  vvp -n $X.vvp +ctrl=${X}_vec_ctrl.hex +data=${X}_vec_data.hex +nstep=$N > ${X}_vvp.log 2>&1 || true
  rm -f $X.vvp
  $PY xprop_vectors.py check $Z $K $N ${X}_vvp.log ${X}_xprop.json ;;
power)
  D=$1; P=$W/power
  case $D in
    dn_cg) for x in C128_s0_P64:P64 C128_s0_P128:P128 idle:idle; do
             s=$([ ${x%%:*} = idle ] && echo dn_cg_idle || echo dn_cg_${x%%:*})
             INST_RPT=$P/dn_cg_${x#*:}.inst.rpt pw dn_cg $W/gl/$s.saif saif $P/dn_cg_${x#*:}.rpt 1; done
           pw dn_cg $W/gl/dn_cg_directed_dn_edge.saif saif $P/dn_cg_directed.rpt 1 ;;
    gdn40_cg) for x in H128_s0_P64:P64 H128_s0_P128:P128 idle:idle; do
             s=$([ ${x%%:*} = idle ] && echo gdn40_cg_idle || echo gdn40_cg_${x%%:*})
             INST_RPT=$P/gdn40_cg_${x#*:}.inst.rpt pw gdn40_cg $W/gl/$s.saif saif $P/gdn40_cg_${x#*:}.rpt 1; done ;;
  esac ;;
anchorpw)
  D=$1; A=$2; J=$3; P=$W/gl/anchors/${D}_${A}_j$J; fs=""; ts=""
  for ph in clear t0 s1 s2 s3 drain; do
    t=$($PY -c "import json,sys; print([json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')][-1]['phase_cycles']['$ph'][1])" $P.out)
    fs="$fs ${P}_$ph.saif"; ts="$ts${ts:+,}$t"
  done
  $PY saif_window_fix.py $ts $fs
  for ph in clear t0 s1 s2 s3 drain; do
    INST_RPT=$W/power/anchor_${D}_${A}_j${J}_$ph.inst.rpt pw $D ${P}_$ph.fix.saif saif $W/power/anchor_${D}_${A}_j${J}_$ph.rpt 1
  done ;;
anchorpw_partial)  # anchor stopped after its s1 window (time budget): no result record, so each phase file's window
  # start is the previous phase file's DURATION (the SAIF DURATION is the absolute end time of that phase)
  D=$1; A=$2; J=$3; P=$W/gl/anchors/${D}_${A}_j$J; fs=""; ts=""; t=0
  for ph in clear t0 s1; do
    fs="$fs ${P}_$ph.saif"; ts="$ts${ts:+,}$t"
    t=$(head -c 4096 ${P}_$ph.saif | grep -o '(DURATION [0-9]*)' | tr -dc 0-9)
  done
  $PY saif_window_fix.py $ts $fs
  for ph in clear t0 s1; do
    INST_RPT=$W/power/anchor_${D}_${A}_j${J}_$ph.inst.rpt pw $D ${P}_$ph.fix.saif saif $W/power/anchor_${D}_${A}_j${J}_$ph.rpt 1
  done ;;
pw)
  pw "$@" ;;
*) echo "unknown job $JOB"; exit 2 ;;
esac
