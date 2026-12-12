// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// dn_head32k testbench (RTL or routed netlist + sram22 behavioural macros). usage: Vtb <vec.bin> [trace.saif]
// env: SEL=1|0 (head_sel; 0 = the engine runs out of the external SRAM model, local banks deselected), ISO_DIS=0|1,
//      IDLE=<n> (n idle cycles, no events), NSTEP=<n>
#include "Vdn_head32k.h"
#include "tb_v2_common.h"
#include <algorithm>
static const int RW = 164;
static const uint64_t HALF = 20000;
static Vdn_head32k* top;
static Sram sram;
static uint64_t simt = 0, cycles = 0, xacc = 0;
static const int64_t* vb = nullptr;
static int vptr = 0;
static std::vector<int64_t> ybuf;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
static TraceT* tfp = nullptr;
static void dump() { if (tfp) tfp->dump(simt); }
#else
static void dump() {}
#endif
static void cyc() {
    top->clk = 0;
    if (top->in_ready && vb) { for (int l = 0; l < 8; l++) wset(top->in_data, l * 20, 20, vb[(vptr % 16) * 8 + l]); vptr++; }
    top->eval(); dump(); simt += HALF;
    bool cen = top->x_cen && top->rst_n, we = top->x_we;
    uint32_t a = top->x_addr;
    int16_t wd[8];
    for (int l = 0; l < 8; l++) wd[l] = (int16_t)wget(top->x_wdata, l * 16, 16);
    top->clk = 1; top->eval();
    if (cen) {
        xacc++;
        for (int l = 0; l < 8; l++) { if (we) sram.m[a * 8 + l] = wd[l]; else sram.rdata[l] = sram.m[a * 8 + l]; }
        if (!we) for (int l = 0; l < 8; l++) wset(top->x_rdata, l * 16, 16, sram.rdata[l]);
    }
    top->eval(); dump(); simt += HALF; cycles++;
    if (top->out_valid) for (int l = 0; l < 8; l++) ybuf.push_back(wget(top->out_data, l * 48, 48));
}
static uint64_t event() {
    uint64_t c0 = cycles;
    top->ev_req = 1;
    do { cyc(); if (cycles - c0 > 100000) { fprintf(stderr, "TIMEOUT\n"); exit(3); } } while (!top->ev_done);
    top->ev_req = 0;
    uint64_t c = cycles - c0;
    cyc();
    return c;
}
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto env = [](const char* n, long d) { return getenv(n) ? atol(getenv(n)) : d; };
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    int64_t n = f.tellg() / 8 / RW;
    std::vector<int64_t> d(n * RW);
    f.seekg(0); f.read((char*)d.data(), d.size() * 8);
    n = std::min<int64_t>(n, env("NSTEP", n));
    top = new Vdn_head32k;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (argc > 2 && argv[2][0] != '+') { Verilated::traceEverOn(true); tfp = new TraceT; top->trace(tfp, 99); tfp->open(argv[2]); }
#endif
    top->clk = 0; top->rst_n = 1; top->tick = 0; top->ev_req = 0; top->gap_ld = 0; top->gap_in = 0; top->op_seq = 0;
    top->head_sel = env("SEL", 1); top->iso_dis = env("ISO_DIS", 0); top->di = 16; top->bj = 5; top->ki = 0; top->qi = 0; top->ks_neg = 0; top->qs_neg = 0;
    sram.garbage(0x9e3779b97f4a7c15ull);
    top->eval();
    top->rst_n = 0;
    for (int i = 0; i < 3; i++) cyc();
    top->rst_n = 1; cyc();
    uint64_t bad = 0, steps = 0, ticks = 0, ev_cyc = 0, ev_max = 0;
    if (env("IDLE", 0)) { for (long i = 0; i < env("IDLE", 0); i++) cyc(); n = 0; }
    else { top->op_seq = 1; event(); top->op_seq = 0; }
    for (int64_t t = 0; t < n; t++) {
        const int64_t* r = &d[t * RW];
        for (int64_t i = 0; i < r[0]; i++) { top->tick = 1; cyc(); top->tick = 0; ticks++; }
        uint64_t kv = 0, qv = 0; uint32_t kn = 0, qn = 0;
        for (int m = 0; m < 8; m++) {
            kv |= (uint64_t)r[1 + m] << (7 * m); kn |= (uint32_t)(r[9 + m] < 0) << m;
            qv |= (uint64_t)r[17 + m] << (7 * m); qn |= (uint32_t)(r[25 + m] < 0) << m;
        }
        top->ki = kv; top->ks_neg = kn; top->qi = qv; top->qs_neg = qn; top->di = r[33]; top->bj = r[34];
        vb = r + 35; vptr = 0; ybuf.clear();
        uint64_t c = event();
        ev_cyc += c; ev_max = std::max(ev_max, c); steps++;
        bool ok = ybuf.size() == 128 && H8().add(ybuf).fin() == (uint64_t)r[163];
        if (!ok && bad < 5) fprintf(stderr, "mismatch step %ld (%zu y)\n", (long)t, ybuf.size());
        bad += !ok;
    }
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp) tfp->close();
#endif
    printf("{\"steps\": %lu, \"y_hash_mismatch\": %lu, \"silent_ticks\": %lu, \"event_cycles\": %lu, \"max_event_cycles\": %lu, \"cycles\": %lu, "
           "\"external_accesses\": %lu, \"sel\": %ld, \"iso_dis\": %ld, \"sim_time_ps\": %lu}\n",
           steps, bad, ticks, ev_cyc, ev_max, cycles, xacc, env("SEL", 1), env("ISO_DIS", 0), simt);
    return bad ? 1 : 0;
}
