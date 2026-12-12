#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# GDN post-route gate-level job (boat VM): flatten -> Verilator SAIF model -> FULL directed_gdn_edge replay (both
# traces, reset -> drain) + trained-archive SAMPLES (all 32 head traces x first $TMAX steps from reset, per-step bit-exact
# checks; drain/flush not compared for truncated traces) + idle window. usage: gdn_gl_job.sh <gdn40|gdn8> [TMAX]
set -euo pipefail
set -x
D=$1; TMAX=${2:-8}
W=${W:-$HOME/m10b}; HERE=$(cd "$(dirname "$0")" && pwd); cd $HERE
export PATH=$HOME/oss-cad-suite/bin:$PATH
LIB=$HOME/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
TOP=$([ $D = gdn8 ] && echo gdn_head_tile_v2_m8 || echo gdn_head_tile_v2)
sed -e "s#@LIB@#$LIB#" -e "s#@ICG@#$HERE/sky130_icg_models.v#" -e "s#@IN@#$W/pnr/$D.routed.v#" -e "s#@TOP@#$TOP#" \
    -e "s#@OUT@#$W/gl/$D.flat.v#" flatten_gl.ys > $W/gl/${D}_flatten.ys
if [ -z "${SKIPBUILD:-}" ]; then  # v2: SKIPBUILD=1 reuses the identical model already built by v2_jobs.sh glbuild <d> saif
yosys -q -l $W/logs/flatten_$D.log -s $W/gl/${D}_flatten.ys > /dev/null
rm -rf $W/gl/obj_${D}_saif
verilator --cc --exe --build -O3 -j ${GLJ:-3} -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT -Wno-MULTIDRIVEN \
  --x-assign unique --x-initial unique -CFLAGS -O2 -CFLAGS -I$HERE -LDFLAGS -lcrypto --trace-underscore \
  --trace-saif -CFLAGS -DTRACE_SAIF --top-module $TOP --prefix Vgdn_head_tile_v2 $W/gl/$D.flat.v tb_gdn_v2.cpp \
  -Mdir $W/gl/obj_${D}_saif -o Vtb > $W/logs/glbuild_${D}_saif.log 2>&1
fi
X=$W/gl/obj_${D}_saif/Vtb
pids=()
M10B_IDLE=20000 $X $W/vec $W/gold directed_gdn_edge $W/gl/${D}_idle $W/gl/${D}_idle.saif +verilator+rand+reset+2 > $W/gl/${D}_idle.out 2>&1 &
pids+=($!)
./gl_shards.sh $D directed_gdn_edge 2 > $W/logs/gl_${D}_directed.log 2>&1 &
pids+=($!)
M10B_TMAX=$TMAX ./gl_shards.sh $D H128_s0_P64 4 > $W/logs/gl_${D}_P64.log 2>&1 &
pids+=($!)
M10B_TMAX=$TMAX ./gl_shards.sh $D H128_s0_P128 4 > $W/logs/gl_${D}_P128.log 2>&1 &
pids+=($!)
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
exit $rc
