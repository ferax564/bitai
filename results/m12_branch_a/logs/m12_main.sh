#!/bin/bash
# M12 driver (boat VM only, never on the Mac).
# Usage (from anywhere): T0=$(date +%s) bash results/m12_branch_a/logs/m12_main.sh
# Fresh-run guard: refuses to reuse existing runs/ unless RESUME=1 (then completed runs are skipped, not retrained).
# Stage 0: prep -> self-test -> zero-training CPU microbench (machine idle).
# Waves 1-4: 4 static lanes x OMP 2; each lane = one core arm x seeds 0,1,2 (decisive lag arms first), then one
# Wave-4 confound closure. Wave 5 iff elapsed < 20 h (pre-registered), else SKIP.
# report -> manifest -> verify-manifest -> self-test-report run AFTER every log writer has exited.
# ANY child or wave-decision failure propagates: the done marker (outside results/) carries the non-zero code.
set -euo pipefail
cd "$(dirname "$0")/../../.."
O=${M12_OUT:-results/m12_branch_a}; L=$O/logs
mkdir -p "$L"
if [ "${RESUME:-0}" != "1" ] && [ -n "$(ls -A "$O/runs" 2>/dev/null || true)" ]; then
  echo "ERROR: $O/runs is not empty. Use a fresh M12_OUT or set RESUME=1 explicitly." >&2
  exit 9
fi
PY="$HOME/venv/bin/python tools/bench_m12_branch_a.py --out $O"
T0=${T0:-$(date +%s)}
t() { echo "$(date -u +%FT%TZ) $*" >> "$L/timeline.txt"; }
fin() { echo "$1" > "$HOME/m12_DONE"; exit "$1"; }
export OMP_NUM_THREADS=2
rm -f "$HOME/m12_DONE"
t "driver start (T0 $(date -u -d @"$T0" +%FT%TZ) out=$O resume=${RESUME:-0})"
# executed-code provenance: archive the exact training tool + C source (verify-manifest checks the stamped digest)
mkdir -p "$O/provenance"
for f in tools/bench_m12_branch_a.py tools/bench_m12_cpu_microbench.c; do
  if [ -e "$O/provenance/$(basename "$f")" ]; then cmp -s "$f" "$O/provenance/$(basename "$f")" || { t "provenance mismatch $f"; fin 8; }
  else cp "$f" "$O/provenance/"; fi
done
set +e
done_ok() { [ -f "$O/runs/$1_s$2.json" ] && grep -q '"status": "complete"' "$O/runs/$1_s$2.json"; }
if [ "${RESUME:-0}" != "1" ] || [ ! -f "$O/selftest.json" ]; then
  $HOME/venv/bin/python tools/bench_m8a_token_survival.py --prep --data "$HOME/m12_data" > "$L/prep.log" 2>&1; rc=$?; t "prep rc=$rc"; [ $rc -eq 0 ] || fin 10
  $PY --self-test --data "$HOME/m12_data" > "$L/selftest.log" 2>&1; rc=$?; t "selftest rc=$rc"; [ $rc -eq 0 ] || fin 11
fi
if [ "${RESUME:-0}" != "1" ] || [ ! -f "$O/cpu_microbench.json" ]; then
  $PY --cpu-bench > "$L/cpu_microbench.log" 2>&1; rc=$?; t "cpu-bench rc=$rc"; [ $rc -eq 0 ] || fin 14
fi

lanes() {  # $1 = tag; remaining args = lane specs "run seed|run seed|..."; propagates ANY child failure
  local tag=$1; shift; local pids=()
  for spec in "$@"; do
    ( lrc=0
      IFS='|' read -ra jobs <<< "$spec"
      for j in "${jobs[@]}"; do
        read -r r s <<< "$j"
        if [ "${RESUME:-0}" = "1" ] && done_ok "$r" "$s"; then t "run $r s$s skipped (complete, RESUME)"; continue; fi
        $PY --run --run-name "$r" --seed "$s" --data "$HOME/m12_data" > "$L/run_${r}_s${s}.log" 2>&1; x=$?
        t "run $r s$s rc=$x"
        if [ $x -ne 0 ]; then lrc=$x; break; fi
      done
      exit $lrc ) & pids+=($!)
  done
  local f=0; for p in "${pids[@]}"; do wait "$p" || f=1; done
  t "$tag lanes done rc=$f"
  [ $f -eq 0 ] || fin 12
}
lanes waves1-4 \
  "L0 0|L0 1|L0 2|A1_anchor 0" \
  "L1 0|L1 1|L1 2|A1_shift_4e3 0" \
  "LM 0|LM 1|LM 2|A1_shift_qkv_only_4e3 0" \
  "C0 0|C0 1|C0 2|FPGDN_plus_A1conv4_4e3 0"
el=$(( $(date +%s) - T0 ))
$PY --wave5 --elapsed "$el" > "$L/wave5.out" 2> "$L/wave5.err"; rc_w5=$?
t "wave5 rc=$rc_w5 (elapsed ${el}s)"
[ $rc_w5 -eq 0 ] || fin 13
dec=$(tail -1 "$L/wave5.out")
t "wave5 decision: $dec"
case "$dec" in
  RUN) lanes wave5 "L0_8e3 0" "L1_8e3 0" "A1_plus_SiLU_4e3 0" "A1_plus_headnorm_4e3 0" ;;
  SKIP) ;;
  *) t "wave5 decision unparseable"; fin 13 ;;
esac
$PY --report > "$L/report.log" 2>&1; rc_rep=$?; t "report rc=$rc_rep"
[ $rc_rep -eq 0 ] || fin $(( 20 + rc_rep ))
t "driver done"
# manifest strictly after report succeeded and every writer (incl. timeline.txt) has exited; logs of these go outside results/
$PY --manifest > "$HOME/m12_manifest.log" 2>&1 && $PY --verify-manifest >> "$HOME/m12_manifest.log" 2>&1 \
  && $PY --self-test-report >> "$HOME/m12_manifest.log" 2>&1; rc_man=$?
fin $(( rc_man != 0 ? 30 : 0 ))
