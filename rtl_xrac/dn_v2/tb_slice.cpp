// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// latch_bank_slice characterization TB: replays a per-cycle SRAM transaction window recorded from a tile run
// (cen, we, addr, bank-0 32-bit data) onto ONE slice (addr[5:0]; every access treated as hitting this slice), with
// a reference memory check. modes: all | ronly (writes -> idle) | wonly (reads -> idle) | idle.
// usage: Vtb <txn.bin> <mode> <max_cycles> [trace_file]
#include "Vlatch_bank_slice.h"
#include <verilated.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(TRACE_SAIF)
#include <verilated_saif_c.h>
typedef VerilatedSaifC TraceT;
#elif defined(TRACE_VCD)
#include <verilated_vcd_c.h>
typedef VerilatedVcdC TraceT;
#endif
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    FILE* f = fopen(argv[1], "rb");
    std::vector<uint64_t> tx;
    uint64_t r;
    while (fread(&r, 8, 1, f) == 1) tx.push_back(r);
    fclose(f);
    const char* mode = argv[2];
    uint64_t maxc = strtoull(argv[3], nullptr, 10);
    if (tx.size() > maxc) tx.resize(maxc);
    auto* top = new Vlatch_bank_slice;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    TraceT* tfp = nullptr;
    if (argc > 4) { Verilated::traceEverOn(true); tfp = new TraceT; top->trace(tfp, 99); tfp->open(argv[4]); }
#endif
    uint32_t ref[64];
    bool known[64];
    memset(known, 0, sizeof known);
    uint64_t t = 0, nr = 0, nw = 0, bad = 0, idle = 0;
    for (uint64_t c = 0; c < tx.size(); c++) {
        uint64_t x = tx[c];
        bool cen = x & 1, we = (x >> 1) & 1;
        uint32_t a = (x >> 2) & 0x3f, d = (uint32_t)(x >> 32);
        if (!strcmp(mode, "ronly") && we) cen = false;
        if (!strcmp(mode, "wonly") && !we) cen = false;
        if (!strcmp(mode, "idle")) cen = false;
        top->clk = 0; top->cs = cen; top->we = we; top->addr = a; top->wdata = d;
        top->eval();
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
        if (tfp) tfp->dump(t);
#endif
        t += 20000;
        top->clk = 1; top->eval();  // posedge ending the request cycle: registered read data now valid
        if (cen && we) { ref[a] = d; known[a] = true; nw++; }
        else if (cen) { nr++; if (known[a]) bad += top->rdata != ref[a]; }
        else idle++;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
        if (tfp) tfp->dump(t);
#endif
        t += 20000;
    }
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp) tfp->close();
#endif
    printf("{\"mode\": \"%s\", \"cycles\": %zu, \"reads\": %lu, \"writes\": %lu, \"idle\": %lu, \"read_mismatch\": %lu, \"sim_time_ps\": %lu}\n",
           mode, tx.size(), nr, nw, idle, bad, t);
    delete top;
    return bad ? 1 : 0;
}
