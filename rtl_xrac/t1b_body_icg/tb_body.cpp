// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// T1-B body-tile replay (xrac_tile_i8 WB=2 / int8_tile WB=8, L=16 lanes), RTL or post-route gate level, 25 MHz.
//   Vtb <stim.stim> <stim.gold> <out.json> [trace file] [+verilator+...]
// stim: packed little-endian records {u8 op; u32 x_in; u32 ps; u8 w[2*WB]} - one per clock (real MQAR body matmul
// stream from body_vectors.py: MV_CLR / MV_ACC x din / MV_OUT per 16-row pass); va..vd, pl tied to 0 (bias 0).
// gold: int32[16] per MV_OUT in issue order = the Python golden integer MAC + requant output (body_vectors.py).
// Every y_valid is compared on all 16 lanes of y0 (y1 is only written by REC and is not part of a matvec).
// env: T1B_IDLE=N  -> reset, then N NOP cycles with the clock running (ALWAYS_ON idle / clock-tree power)
//      T1B_TRACE_CYCLES=N -> trace only the first N cycles from time 0 (incl. the 4 reset cycles; equal-coverage
//      SAIF-vs-VCD window, same convention as the v2 DN cross-check)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define TB_STR2(a) #a
#define TB_STR(a) TB_STR2(a)
#include TB_STR(TOPC.h)
#include <verilated.h>
#if defined(TRACE_SAIF)
#include <verilated_saif_c.h>
typedef VerilatedSaifC TraceT;
#elif defined(TRACE_VCD)
#include <verilated_vcd_c.h>
typedef VerilatedVcdC TraceT;
#endif
#ifndef LANES
#define LANES 16
#endif
#ifndef WB
#define WB 2
#endif
static const int L = LANES, WBYTES = WB * LANES / 8, REC = 9 + WB * LANES / 8;
static const uint64_t HALF = 20000;  // ps: 40 ns clock
static TOPC* top;
static uint64_t simt = 0, cycles = 0, trace_c0 = 0, trace_n = ~0ull;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
static TraceT* tfp = nullptr;
#endif

static inline void setw(CData& p, const uint8_t* b) { p = b[0]; }
static inline void setw(SData& p, const uint8_t* b) { p = (SData)(b[0] | (b[1] << 8)); }
static inline void setw(IData& p, const uint8_t* b) { memcpy(&p, b, 4); }
static inline void setw(QData& p, const uint8_t* b) { memcpy(&p, b, 8); }
template <std::size_t N> static inline void setw(VlWide<N>& p, const uint8_t* b) { for (std::size_t i = 0; i < N; i++) memcpy(&p[i], b + 4 * i, 4); }
template <std::size_t N> static inline void zero(VlWide<N>& p) { for (std::size_t i = 0; i < N; i++) p[i] = 0; }
static inline void zero(IData& p) { p = 0; }
static inline void zero(QData& p) { p = 0; }

static void dump() {
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp && cycles >= trace_c0 && cycles - trace_c0 < trace_n) tfp->dump(simt);
#endif
}
static void tick() {
    top->clk = 0; top->eval(); dump(); simt += HALF;
    top->clk = 1; top->eval(); dump(); simt += HALF;
    cycles++;
}
static void drive(const uint8_t* r) {
    top->op = r[0];
    uint32_t x, ps; memcpy(&x, r + 1, 4); memcpy(&ps, r + 5, 4);
    top->x_in = x; top->ps = ps;
    setw(top->w_in, r + 9);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc < 4) { fprintf(stderr, "usage: Vtb stim gold out.json [trace]\n"); return 2; }
    std::string stimf = argv[1], goldf = argv[2], outf = argv[3];
    top = new TOPC;
    zero(top->va); zero(top->vb); zero(top->vc); zero(top->vd); zero(top->pl);
    uint8_t nop[64] = {0};
    drive(nop);
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (argc > 4 && argv[4][0] != '+') {
        Verilated::traceEverOn(true);
        tfp = new TraceT;
        top->trace(tfp, 99);
        tfp->open(argv[4]);
        if (getenv("T1B_TRACE_CYCLES")) trace_n = strtoull(getenv("T1B_TRACE_CYCLES"), nullptr, 10);
    }
#endif
    top->rst_n = 0;
    for (int i = 0; i < 3; i++) tick();
    top->rst_n = 1;
    tick();
    FILE* fo = fopen(outf.c_str(), "w");
    if (getenv("T1B_IDLE")) {
        uint64_t n = strtoull(getenv("T1B_IDLE"), nullptr, 10), c0 = cycles;
        while (cycles - c0 < n) tick();
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
        if (tfp) tfp->close();
#endif
        fprintf(fo, "{\"idle_cycles\": %lu, \"total_cycles\": %lu, \"sim_time_ps\": %lu}\n", (unsigned long)n,
                (unsigned long)cycles, (unsigned long)simt);
        fclose(fo);
        printf("idle %lu cycles\n", (unsigned long)n);
        return 0;
    }
    std::vector<uint8_t> stim;
    {
        FILE* f = fopen(stimf.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", stimf.c_str()); return 2; }
        uint8_t buf[1 << 16]; size_t k;
        while ((k = fread(buf, 1, sizeof buf, f)) > 0) stim.insert(stim.end(), buf, buf + k);
        fclose(f);
    }
    std::vector<int32_t> gold;
    {
        FILE* f = fopen(goldf.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", goldf.c_str()); return 2; }
        int32_t buf[4096]; size_t k;
        while ((k = fread(buf, 4, 4096, f)) > 0) gold.insert(gold.end(), buf, buf + k);
        fclose(f);
    }
    if (stim.size() % REC || gold.size() % L) { fprintf(stderr, "bad stim/gold size\n"); return 2; }
    uint64_t nrec = stim.size() / REC, ngold = gold.size() / L, gi = 0, mism = 0, lane_mism = 0, extra = 0;
    uint64_t hist[16] = {0}, c_start = cycles;
    auto check = [&]() {
        if (!top->y_valid) return;
        if (gi >= ngold) { extra++; return; }
        bool bad = false;
        for (int l = 0; l < L; l++) if ((int32_t)top->y0[l] != gold[gi * L + l]) { lane_mism++; bad = true; }
        mism += bad;
        gi++;
    };
    for (uint64_t i = 0; i < nrec; i++) {
        const uint8_t* r = &stim[i * REC];
        hist[r[0] & 15]++;
        drive(r);
        tick();
        check();
    }
    drive(nop);
    for (int i = 0; i < 8; i++) { tick(); check(); }  // drain the LAT=4 pipeline
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp) tfp->close();
#endif
    fprintf(fo, "{\"stim\": \"%s\", \"records\": %lu, \"stream_cycles\": %lu, \"total_cycles\": %lu, \"gold_outputs\": %lu, "
                "\"outputs_checked\": %lu, \"output_mismatches\": %lu, \"lane_mismatches\": %lu, \"extra_outputs\": %lu, "
                "\"missing_outputs\": %lu, \"sim_time_ps\": %lu, \"op_hist\": [",
            stimf.substr(stimf.find_last_of('/') + 1).c_str(), (unsigned long)nrec, (unsigned long)(cycles - c_start),
            (unsigned long)cycles, (unsigned long)ngold, (unsigned long)gi, (unsigned long)mism, (unsigned long)lane_mism,
            (unsigned long)extra, (unsigned long)(ngold - gi), (unsigned long)simt);
    for (int i = 0; i < 16; i++) fprintf(fo, "%s%lu", i ? ", " : "", (unsigned long)hist[i]);
    fprintf(fo, "]}\n");
    fclose(fo);
    printf("%s: outputs %lu/%lu mismatches %lu\n", stimf.c_str(), (unsigned long)gi, (unsigned long)ngold, (unsigned long)mism);
    delete top;
    return (mism || extra || gi != ngold) ? 1 : 0;
}
