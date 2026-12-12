#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M10b-route one-shot toolchain setup on the boat.dev VM (Ubuntu 24.04 x86_64). Never run on the laptop.
# - oss-cad-suite (recent Verilator with --trace-saif, Yosys, Icarus) ; OpenROAD (litex-hub conda, OpenRCX + TritonRoute)
# - standalone OpenSTA (read_spef / read_saif / read_vcd / report_power), same as M2/M6
# - ORFS sky130hd collateral (TT 1.8 V / 25 C lib, tlef, merged lef, setRC, rcx_patterns.rules, tracks, pdn)
# - VLSIDA sky130_sram_macros (2 KiB 1rw1r 32x512 and 1 KiB 32x256) for the Liberty power audit
set -ex
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q gcc g++ make python3-venv python3-pip curl bzip2 xz-utils \
  git libssl-dev zlib1g-dev cmake tcl-dev swig bison flex libeigen3-dev autoconf automake libtool libgtest-dev
python3 -m venv ~/venv && ~/venv/bin/pip install -q --no-cache-dir numpy
cd ~
if [ ! -d oss-cad-suite ]; then
  U=$(curl -fsSL https://api.github.com/repos/YosysHQ/oss-cad-suite-build/releases/latest | python3 -c \
    'import json,sys; print([a["browser_download_url"] for a in json.load(sys.stdin)["assets"] if "linux-x64" in a["name"] and a["name"].endswith(".tgz")][0])')
  curl -fsSL "$U" | tar -xz
fi
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
[ -x ~/or/bin/openroad ] || ~/bin/micromamba create -y -q -p ~/or -c litex-hub -c conda-forge openroad
# standalone OpenSTA (+CUDD)
[ -d cudd ] || git clone -q --depth 1 https://github.com/ivmai/cudd.git
(cd cudd && (autoreconf -fi >/dev/null 2>&1 || true) && ./configure -q --prefix=$HOME/cudd-inst && make -j8 -s && make -s install)
[ -d OpenSTA ] || git clone -q --depth 1 https://github.com/The-OpenROAD-Project/OpenSTA.git
mkdir -p OpenSTA/build && (cd OpenSTA/build && cmake .. -DCUDD_DIR=$HOME/cudd-inst -DCMAKE_BUILD_TYPE=Release >/dev/null && make -j8 -s)
# ORFS sky130hd collateral
O=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd
mkdir -p ~/pdk/lef
for f in lib/sky130_fd_sc_hd__tt_025C_1v80.lib lef/sky130_fd_sc_hd.tlef lef/sky130_fd_sc_hd_merged.lef setRC.tcl \
         rcx_patterns.rules make_tracks.tcl pdn.tcl tapcell.tcl config.mk; do
  curl -fsSL -o ~/pdk/$(basename $f) $O/$f || echo "MISSING $f"
done
# rcx_patterns.rules is a git symlink in ORFS (raw download = 30-byte stub): take the real file from the ORFS image
sudo docker pull -q openroad/orfs:latest && sudo docker run --rm openroad/orfs:latest \
  cat /OpenROAD-flow-scripts/flow/platforms/sky130hd/rcx_patterns.rules > ~/pdk/rcx_patterns.rules
# VLSIDA sky130 SRAM macros (sparse: only the two audited macros)
if [ ! -d sram ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/VLSIDA/sky130_sram_macros.git sram
  (cd sram && git sparse-checkout set sky130_sram_2kbyte_1rw1r_32x512_8 sky130_sram_1kbyte_1rw1r_32x256_8)
fi
ls -la ~/pdk ~/sram/* | head -60
export PATH=$HOME/oss-cad-suite/bin:$PATH
verilator --version; yosys -V; ~/or/bin/openroad -version; ~/OpenSTA/build/sta -version
echo SETUP_DONE
