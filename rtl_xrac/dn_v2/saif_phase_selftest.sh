#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M10b-route-v2 self-test of phase-separated SAIF (boat VM only): a toy counter is traced once into one full-window
# SAIF and once into 3 consecutive phase SAIFs (close/reopen, baseline sample at the previous file's last sample time,
# exactly as tb_gdn_v2.cpp M10B_PHASE_SAIF=1). saif_window_fix.py + merge_saif.py must reproduce the full SAIF exactly.
set -euo pipefail
export PATH=$HOME/oss-cad-suite/bin:$PATH
HERE=$(cd "$(dirname "$0")" && pwd)
D=${1:-$HOME/saiftest}; rm -rf $D; mkdir -p $D; cd $D
cat > toy.v <<'V'
module toy(input clk, input rst_n, output reg [7:0] q);
always @(posedge clk or negedge rst_n) if (!rst_n) q <= 0; else q <= q + 1;
endmodule
V
cat > tb.cpp <<'C'
#include "Vtoy.h"
#include <verilated.h>
#include <verilated_saif_c.h>
#include <cstdio>
Vtoy* top; VerilatedSaifC* tfp=nullptr; uint64_t t=0;
void tick(){ top->clk=0; top->eval(); if(tfp) tfp->dump(t); t+=5; top->clk=1; top->eval(); if(tfp) tfp->dump(t); t+=5; }
void ph(const char* f){ if(tfp){tfp->close(); delete tfp; tfp=nullptr;} if(f){ tfp=new VerilatedSaifC; top->trace(tfp,99); tfp->open(f); if(t) { tfp->dump(t-5); printf("start %lu\n", t-5);} } }
int main(int c,char**v){ Verilated::commandArgs(c,v); Verilated::traceEverOn(true); top=new Vtoy; top->rst_n=0;
 bool split = c>1;
 ph(split? "a.saif" : "full.saif");
 for(int i=0;i<3;i++) tick(); top->rst_n=1;
 for(int i=0;i<97;i++) tick();
 if(split) ph("b.saif");
 for(int i=0;i<100;i++) tick();
 if(split) ph("c.saif");
 for(int i=0;i<56;i++) tick();
 ph(nullptr); delete top; return 0; }
C
verilator --cc --exe --build --trace-saif toy.v tb.cpp -o Vtb > build.log 2>&1
./obj_dir/Vtb; ./obj_dir/Vtb split
python3 $HERE/saif_window_fix.py 0,995,1995 a.saif b.saif c.saif
python3 $HERE/merge_saif.py merged.saif a.fix.saif b.fix.saif c.fix.saif
grep DURATION full.saif merged.saif
diff <(grep -v DURATION full.saif) <(grep -v DURATION merged.saif) && echo "PHASE_SAIF_SELFTEST PASS: corrected phase SAIFs sum to the full-window SAIF exactly"
