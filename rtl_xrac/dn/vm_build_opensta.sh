#!/bin/bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# OpenSTA (with CUDD) from source on the boat VM, for read_vcd + report_power (the litex-hub OpenROAD build
# f12e2f47 has report_power but no read_vcd). Same toolchain as M2 (OpenSTA 3.x + CUDD).
set -ex
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q cmake tcl-dev swig bison flex libeigen3-dev zlib1g-dev \
  autoconf automake libtool git libgtest-dev
cd ~
[ -d cudd ] || git clone -q --depth 1 https://github.com/ivmai/cudd.git
cd cudd && autoreconf -fi >/dev/null 2>&1 || true
./configure -q --prefix=$HOME/cudd-inst && make -j2 -s && make -s install
cd ~
[ -d OpenSTA ] || git clone -q --depth 1 https://github.com/The-OpenROAD-Project/OpenSTA.git
mkdir -p OpenSTA/build && cd OpenSTA/build
cmake .. -DCUDD_DIR=$HOME/cudd-inst -DCMAKE_BUILD_TYPE=Release > /dev/null
make -j2 -s
./sta -version
echo OPENSTA_DONE
