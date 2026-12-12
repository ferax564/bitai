#!/bin/bash
# M11b driver (boat VM only, never on the Mac).
# Usage: T0=$(date +%s) bash results/m11b_a1_sparse_lm/logs/m11b_main.sh
# Fresh-run guard: refuses to reuse existing runs/ or sweeps/ unless RESUME=1 is explicitly set.
# Stage 0: prep -> self-test -> 8-arm x 5-LR sweep (4 lanes x OMP 2). Stage 1+2: 16 x 8,000-step runs on 4 static lanes
# (core 4 arms x 3 seeds, then FPTF + 3 leave-one-out arms at seed 0). Wave 5 iff elapsed < 8.5 h.
# report -> manifest -> verify-manifest run AFTER every log writer has exited. Done marker lives outside results/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
O=${M11B_OUT:-results/m11b_a1_sparse_lm}; L=$O/logs
mkdir -p "$L"
if [ "${RESUME:-0}" != "1" ] && { [ -n "$(ls -A "$O/runs" 2>/dev/null || true)" ] || [ -n "$(ls -A "$O/sweeps" 2>/dev/null || true)" ]; }; then
  echo "ERROR: $O already contains sweeps/ or runs/. Use a fresh M11B_OUT or set RESUME=1 explicitly." >&2
  exit 9
fi
PY="$HOME/venv/bin/python tools/bench_m11b_a1_sparse_lm.py --out $O"
SWEEP_FLAGS=""
[ "${RESUME:-0}" = "1" ] || SWEEP_FLAGS="--overwrite"
T0=${T0:-$(date +%s)}
t() { echo "$(date -u +%FT%TZ) $*" >> "$L/timeline.txt"; }
fin() { echo "$1" > "$HOME/m11b_DONE"; exit "$1"; }
export OMP_NUM_THREADS=2
t "driver start (T0 $(date -u -d @$T0 +%FT%TZ) out=$O resume=${RESUME:-0})"
set +e
$HOME/venv/bin/python tools/bench_m8a_token_survival.py --prep --data "$HOME/m11b_data" > "$L/prep.log" 2>&1; rc=$?; t "prep rc=$rc"; [ $rc -eq 0 ] || fin 10
$PY --self-test > "$L/selftest.log" 2>&1; rc=$?; t "selftest rc=$rc"; [ $rc -eq 0 ] || fin 11

lanes() {  # $1 = tag; remaining args = 4 lane specs "cmd|cmd|..." ; propagates ANY child failure
  local tag=$1; shift; local pids=() i=0
  for spec in "$@"; do
    i=$((i + 1))
    ( local lrc=0
      IFS='|'; for c in $spec; do
        IFS=' '; set -- $c
        if [ "$1" = sweep ]; then
          $PY --sweep $SWEEP_FLAGS --arm "$2" > "$L/sweep_$2.log" 2>&1; r=$?; t "sweep $2 rc=$r"
        else
          $PY --run --arm "$2" --seed "$3" > "$L/run_$2_s$3.log" 2>&1; r=$?; t "run $2 s$3 rc=$r"
        fi
        if [ $r -ne 0 ]; then lrc=$r; break; fi
        IFS='|'
      done
      exit $lrc ) & pids+=($!)
  done
  local f=0; for p in "${pids[@]}"; do wait "$p" || f=1; done
  t "$tag lanes done rc=$f"
  [ $f -eq 0 ] || fin 12
}
lanes sweeps "sweep FPGDN|sweep FPTF" "sweep A1|sweep A1_shift" "sweep A1_swiglu|sweep A1_ogate" "sweep A1_topk8_dk64|sweep A1_topk8_dk256"
lanes train \
  "run FPGDN 0|run FPGDN 1|run FPGDN 2|run FPTF 0" \
  "run A1 0|run A1 1|run A1 2|run A1_shift 0" \
  "run A1_topk8_dk64 0|run A1_topk8_dk64 1|run A1_topk8_dk64 2|run A1_swiglu 0" \
  "run A1_topk8_dk256 0|run A1_topk8_dk256 1|run A1_topk8_dk256 2|run A1_ogate 0"
el=$(( $(date +%s) - T0 ))
$PY --wave5 --elapsed "$el" > "$L/wave5.out" 2> "$L/wave5.err"; rc_w5=$?
t "wave5 rc=$rc_w5 (elapsed ${el}s)"
[ $rc_w5 -eq 0 ] || fin 13
dec=$(tail -1 "$L/wave5.out")
t "wave5 decision: $dec"
if [ "${dec%% *}" = RUN ]; then
  d=${dec#RUN }
  lanes wave5 "run FPTF 1" "run FPTF 2" "run $d 1" "run $d 2"
fi
$PY --report > "$L/report.log" 2>&1; rc_rep=$?; t "report rc=$rc_rep"
[ $rc_rep -eq 0 ] || fin $(( 20 + rc_rep ))
t "driver done"
# manifest strictly after report succeeded and every writer (incl. timeline.txt) has exited
$PY --manifest > "$HOME/m11b_manifest.log" 2>&1 && $PY --verify-manifest >> "$HOME/m11b_manifest.log" 2>&1; rc_man=$?
fin $(( rc_man != 0 ? 30 : 0 ))
