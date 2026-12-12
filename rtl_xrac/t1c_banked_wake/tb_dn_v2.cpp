// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M10b-route DN testbench: replays a frozen dn_unbuf_b16 archive (every layer/head/seq/token, reset through end) on
// dn_head_tile_v2 (RTL or post-route gate-level netlist) and checks per step: y_hash, logical state_hash
// (valid-masked SRAM + lambda + B_h), beats_rw, golden read/write ADDRESS digests, all-4-bank enables, and the
// dense-vs-sparse control (dn_dense_b16 digests). SRAM starts with stale garbage (or the archive's init_mem).
// usage: Vtb <vec_dir> <golden_dir> <name> <out_prefix> [trace_file [trace_cycles]]
#include "Vdn_head_tile_v2.h"
#include "tb_v2_common.h"
#include <algorithm>

static Vdn_head_tile_v2* top;
static Sram sram;
static uint64_t simt = 0, cycles = 0, trace_cycles = ~0ull;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
static TraceT* tfp = nullptr;
#endif
#ifndef HALF_PS
#define HALF_PS 20000
#endif
static const uint64_t HALF = HALF_PS;  // ps: 40 ns clock (25 MHz)
static std::vector<int64_t> vbeat;   // 128 v values for this step
static int vptr = 0;
static std::vector<int64_t> ybuf;
static FILE* txf = nullptr;
static uint64_t txn_max = 0;

static void dump() {
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp && cycles < trace_cycles) tfp->dump(simt);
#endif
}

static void tick() {
    top->clk = 0;
    if (top->in_ready) {
        for (int l = 0; l < 8; l++) wset(top->in_data, l * 20, 20, vbeat[(vptr % 16) * 8 + l]);
        vptr++;
    }
    top->eval();
    dump();
    simt += HALF;
    uint32_t cen = top->mem_cen, we = top->mem_we, addr = top->mem_addr;
    int16_t wd[8];
    for (int l = 0; l < 8; l++) wd[l] = (int16_t)wget(top->mem_wdata, l * 16, 16);
    if (txf && cycles < txn_max) {  // per-cycle SRAM request record: cen | we<<1 | addr<<2 | bank-0 data<<32
        uint64_t rec = (cen ? 1u : 0u) | ((uint64_t)(we & 1) << 1) | ((uint64_t)addr << 2) |
                       ((uint64_t)(uint16_t)wd[0] << 32) | ((uint64_t)(uint16_t)wd[1] << 48);
        fwrite(&rec, 8, 1, txf);
    }
    top->clk = 1;
    top->eval();
    if (cen) {
        sram.enables += 4;
        if (cen != 0xF) sram.cen_bad++;
        if (we) { for (int l = 0; l < 8; l++) sram.m[addr * 8 + l] = wd[l]; sram.wbeats++; sram.wlog.push_back(addr); }
        else { for (int l = 0; l < 8; l++) sram.rdata[l] = sram.m[addr * 8 + l]; sram.rbeats++; sram.rlog.push_back(addr); }
    }
    for (int l = 0; l < 8; l++) wset(top->mem_rdata, l * 16, 16, sram.rdata[l]);
    top->eval();
    dump();
    simt += HALF;
    cycles++;
    if (top->out_valid) for (int l = 0; l < 8; l++) ybuf.push_back(wget(top->out_data, l * 48, 48));
}

static uint64_t run_cmd(bool seq) {  // returns cycles from start to done (inclusive)
    uint64_t c0 = cycles;
    top->start = 1; top->op_seq = seq;
    tick();
    top->start = 0;
    while (!top->done) {
        tick();
        if (cycles - c0 > 100000) { fprintf(stderr, "TIMEOUT\n"); exit(3); }
    }
    return cycles - c0;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (getenv("M10B_TXN")) { txf = fopen(getenv("M10B_TXN"), "wb"); txn_max = strtoull(getenv("M10B_TXN_CYCLES"), nullptr, 10); }
    if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
    std::string vdir = argv[1], gdir = argv[2], name = argv[3], outp = argv[4];
    auto z = load_dir(vdir + "/" + name);
    const Arr &ki = z["ki"], &ks = z["ks"], &qi = z["qi"], &qs = z["qs"], &v = z["v"], &di = z["di"], &bj = z["bj"];
    const Arr &ord = z["order_lhs"], &yh = z["y_hash"], &sh = z["state_hash"], &br = z["beats_rw"];
    bool has_init = z.count("init_mem");
    int64_t S = ki.shape[1], T = ki.shape[2], H = ki.shape[3], N = ord.shape[0];
    auto ah = load_raw(gdir + "/" + name + "/addr_hash.bin", N * T * 2);
    auto dh = load_raw(gdir + "/" + name + "/dense_hash.bin", N * T * 2);
    top = new Vdn_head_tile_v2;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (argc > 5) {
        Verilated::traceEverOn(true);
        tfp = new TraceT;
        top->trace(tfp, 99);
        tfp->open(argv[5]);
        if (argc > 6 && argv[6][0] != '+') trace_cycles = strtoull(argv[6], nullptr, 10);  // skip +verilator plusargs
    }
#endif
    vbeat.assign(128, 0);
    top->rst_n = 0; top->start = 0; top->op_seq = 0;
    for (int i = 0; i < 3; i++) tick();
    top->rst_n = 1;
    tick();
    if (getenv("M10B_IDLE")) {  // idle window: clock running, no command (ALWAYS_ON idle / clock-tree power)
        uint64_t n = strtoull(getenv("M10B_IDLE"), nullptr, 10), c0 = cycles;
        while (cycles - c0 < n) tick();
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
        if (tfp) tfp->close();
#endif
        printf("{\"idle_cycles\": %lu, \"sim_time_ps\": %lu}\n", (unsigned long)n, (unsigned long)simt);
        return 0;
    }
    uint64_t bad_y = 0, bad_s = 0, bad_b = 0, bad_ar = 0, bad_aw = 0, bad_dy = 0, bad_ds = 0, steps = 0;
    uint64_t step_cycles = 0, seq_cycles = 0, max_step = 0, min_step = ~0ull;
    std::vector<int32_t> cyc(N * T);
    // shard selection (independent head traces, each from reset): M10B_J0 <= j < M10B_J1
    int64_t J0 = getenv("M10B_J0") ? atoll(getenv("M10B_J0")) : 0, J1 = getenv("M10B_J1") ? atoll(getenv("M10B_J1")) : N;
    for (int64_t j = J0; j < J1; j++) {
        int64_t li = ord.d[j * 3], h = ord.d[j * 3 + 1], s = ord.d[j * 3 + 2];
        if (has_init) for (int i = 0; i < 2048 * 8; i++) sram.m[i] = (int16_t)z["init_mem"].d[j * 2048 * 8 + i];
        else sram.garbage(0x9e3779b97f4a7c15ull ^ (uint64_t)j);
        seq_cycles += run_cmd(true);
        // M10b-route-v2: optional sampled prefix (first M10B_TMAX steps of every trace) for the prefix-vs-full check
        int64_t TM = getenv("M10B_TMAX") ? std::min<int64_t>(T, atoll(getenv("M10B_TMAX"))) : T;
        for (int64_t t = 0; t < TM; t++) {
            int64_t base = (((li * S + s) * T + t) * H + h);
            uint64_t kv = 0, qv = 0; uint32_t kn = 0, qn = 0;
            for (int m = 0; m < 8; m++) {
                kv |= (uint64_t)ki.d[base * 8 + m] << (7 * m); qv |= (uint64_t)qi.d[base * 8 + m] << (7 * m);
                if (ks.d[base * 8 + m] < 0) kn |= 1u << m;
                if (qs.d[base * 8 + m] < 0) qn |= 1u << m;
            }
            top->ki = kv; top->qi = qv; top->ks_neg = kn; top->qs_neg = qn;
            top->di = (uint32_t)di.d[base]; top->bj = (uint32_t)bj.d[base];
            for (int c = 0; c < 128; c++) vbeat[c] = v.d[base * 128 + c];
            vptr = 0;
            ybuf.clear(); sram.rlog.clear(); sram.wlog.clear();
            uint64_t r0 = sram.rbeats, w0 = sram.wbeats;
            uint64_t c = run_cmd(false);
            cyc[j * T + t] = (int32_t)c; step_cycles += c; steps++;
            if (c > max_step) max_step = c;
            if (c < min_step) min_step = c;
            // y
            if (ybuf.size() != 128) { fprintf(stderr, "y beats %zu\n", ybuf.size()); exit(4); }
            uint64_t hy = H8().add(ybuf).fin();
            // logical state: rows with valid==0 read as 0
            std::vector<int64_t> L(128 * 128);
            for (int r = 0; r < 128; r++) {
                bool vb = (top->valid_o[r >> 5] >> (r & 31)) & 1;
                for (int col = 0; col < 128; col++) L[r * 128 + col] = vb ? sram.m[(r * 16 + col / 8) * 8 + col % 8] : 0;
            }
            int64_t lb[2] = {(int64_t)(int32_t)top->lam_o, (int64_t)top->bh_o};
            uint64_t hs = H8().add(L).add(lb, 2).fin();
            int64_t jt = j * T + t;
            bad_y += hy != (uint64_t)yh.d[jt];
            bad_s += hs != (uint64_t)sh.d[jt];
            bad_b += (int64_t)(sram.rbeats - r0) != br.d[jt * 2] || (int64_t)(sram.wbeats - w0) != br.d[jt * 2 + 1];
            bad_ar += H8().add(sram.rlog).fin() != (uint64_t)ah[jt * 2];
            bad_aw += H8().add(sram.wlog).fin() != (uint64_t)ah[jt * 2 + 1];
            bad_dy += hy != (uint64_t)dh[jt * 2];
            bad_ds += hs != (uint64_t)dh[jt * 2 + 1];
        }
    }
    for (int i = 0; i < 4; i++) tick();
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp) tfp->close();
#endif
    FILE* fc = fopen((outp + "_cycles.bin").c_str(), "wb");
    fwrite(cyc.data(), 4, cyc.size(), fc);
    fclose(fc);
    printf("{\"tmax\": %ld, \"shard\": [%ld, %ld], \"archive\": \"%s\", \"kind\": \"dn\", \"head_traces\": %ld, \"head_steps\": %lu, "
           "\"y_hash_mismatch\": %lu, \"state_hash_mismatch\": %lu, \"beats_rw_mismatch\": %lu, "
           "\"read_addr_mismatch\": %lu, \"write_addr_mismatch\": %lu, \"bank_enable_violations\": %lu, "
           "\"dense_ctrl_y_mismatch\": %lu, \"dense_ctrl_state_mismatch\": %lu, "
           "\"R_beats\": %lu, \"W_beats\": %lu, \"bank_enables\": %lu, \"step_cycles\": %lu, \"seq_start_cycles\": %lu, "
           "\"total_cycles\": %lu, \"min_step_cycles\": %lu, \"max_step_cycles\": %lu, \"sim_time_ps\": %lu}\n",
           (long)(getenv("M10B_TMAX") ? atoll(getenv("M10B_TMAX")) : -1), (long)J0, (long)J1, name.c_str(), (long)N, steps, bad_y, bad_s, bad_b, bad_ar, bad_aw, sram.cen_bad, bad_dy, bad_ds,
           sram.rbeats, sram.wbeats, sram.enables, step_cycles, seq_cycles, cycles, min_step, max_step, simt);
    if (txf) fclose(txf);
    delete top;
    return (bad_y | bad_s | bad_b | bad_ar | bad_aw | sram.cen_bad | bad_dy | bad_ds) ? 1 : 0;
}
