// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M10b-route GDN testbench: replays a frozen gdn_la_i16 archive on gdn_head_tile_v2 (40-mul or 8-mul; RTL or
// post-route gate-level). Per sequence: stale-garbage SRAM -> CLEAR (explicit zero-init, 2048 W beats, charged) ->
// every step -> DRAIN. Checks per step y_hash, logical state_hash (physical SRAM with the pending registers applied),
// phys_state_hash, pend_hash (pending registers read through the debug port), beats_rw, golden read/write ADDRESS
// digests, all-4-bank enables; per sequence drain_beats, drain address digests and flushed_phys_hash.
// usage: Vtb <vec_dir> <golden_dir> <name> <out_prefix> [trace_file [trace_cycles]]
// M10B_PHASE_SAIF=1 (M10b-route-v2 steady-state anchors): trace_file is a prefix; one SAIF per phase is written:
//   <prefix>_clear.saif (reset + CLEAR), _t0.saif (step 0), _s1/_s2/_s3.saif (steps 1..T-1 in early/mid/late thirds),
//   _drain.saif (DRAIN + 4 trailing cycles); JSON phase_cycles = {phase: [cycles, t_start_ps]}. Correct the files with
//   saif_window_fix.py (validated exact by saif_phase_selftest.sh) before OpenSTA.
#include "Vgdn_head_tile_v2.h"
#include "tb_v2_common.h"
#include <algorithm>

static Vgdn_head_tile_v2* top;
static Sram sram;
static uint64_t simt = 0, cycles = 0, trace_cycles = ~0ull;
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
static TraceT* tfp = nullptr;
#endif
#ifndef HALF_PS
#define HALF_PS 20000
#endif
static const uint64_t HALF = HALF_PS;
static std::vector<int64_t> inbeat;  // 48 beats x 8 (q, k, v)
static int iptr = 0;
static std::vector<int64_t> ybuf;
static FILE* txf = nullptr;
static uint64_t txn_max = 0;

static void dump() {
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp && cycles < trace_cycles) tfp->dump(simt);
#endif
}

// phase-separated tracing: close the current trace file and continue in a new one (same model, same time base)
static std::string phase_pfx;
struct PhaseRec { std::string name; uint64_t cycles, t_start_ps; };
static std::vector<PhaseRec> phase_log;
static uint64_t phase_c0 = 0, phase_t0 = 0;
static std::string phase_cur;
static void phase(const std::string& nm) {
    if (phase_pfx.empty()) return;
    if (!phase_cur.empty()) phase_log.push_back({phase_cur, cycles - phase_c0, phase_t0});
    phase_c0 = cycles; phase_cur = nm;
    phase_t0 = simt ? simt - HALF : 0;  // = time of the previous file's last sample (model state unchanged since)
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp) { tfp->close(); delete tfp; tfp = nullptr; }
    if (!nm.empty()) {
        tfp = new TraceT;
        top->trace(tfp, 99);
#if defined(TRACE_VCD)
        tfp->open((phase_pfx + "_" + nm + ".vcd").c_str());
#else
        tfp->open((phase_pfx + "_" + nm + ".saif").c_str());
#endif
        // baseline sample at the previous file's last sample time: boundary transitions land in this phase and
        // saif_window_fix.py removes the writer's from-time-0 / start-at-0 artefacts exactly
        if (simt) tfp->dump(phase_t0);
    }
#endif
}

// M10B_WIN=C0:LEN (equal-coverage SAIF-vs-VCD check): trace exactly cycles [C0, C0+LEN) into <prefix>_win.{saif,vcd};
// SAIF builds also trace [0, C0) into <prefix>_pre.saif (needed by saif_window_fix.py for the exact start values).
static uint64_t win_c0 = 0, win_len = 0;
static void phase(const std::string& nm);
static void tick() {
    top->clk = 0;
    if (top->in_ready) {
        for (int l = 0; l < 8; l++) wset(top->in_data, l * 16, 16, inbeat[(iptr % 48) * 8 + l]);
        iptr++;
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
    if (cen && top->rst_n) {  // T1-C: no SRAM access while in reset (randomised flops issued 1 spurious read beat)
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
    if (win_len) {
        if (cycles == win_c0) phase("win");
        else if (cycles == win_c0 + win_len) { phase(""); win_len = 0; }
    }
}

static uint64_t run_cmd(int op) {
    uint64_t c0 = cycles;
    top->start = 1; top->op = op;
    tick();
    top->start = 0;
    while (!top->done) {
        tick();
        if (cycles - c0 > 1000000) { fprintf(stderr, "TIMEOUT\n"); exit(3); }
    }
    return cycles - c0;
}

// read the pending registers through the debug port (combinational evals between dumps, restored afterwards)
static void read_pending(std::vector<int64_t>& pk, std::vector<int64_t>& pu) {
    pk.assign(128, 0); pu.assign(128, 0);
    for (int r = 0; r < 128; r++) { top->dbg_row = r; top->eval(); pk[r] = sext(top->dbg_pk, 16); }
    for (int b = 0; b < 16; b++) {
        top->dbg_beat = b; top->eval();
        for (int l = 0; l < 8; l++) pu[b * 8 + l] = wget(top->dbg_pu, l * 34, 34);
    }
    top->dbg_row = 0; top->dbg_beat = 0; top->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (getenv("M10B_TXN")) { txf = fopen(getenv("M10B_TXN"), "wb"); txn_max = strtoull(getenv("M10B_TXN_CYCLES"), nullptr, 10); }
    if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
    std::string vdir = argv[1], gdir = argv[2], name = argv[3], outp = argv[4];
    auto z = load_dir(vdir + "/" + name);
    const Arr &q = z["q"], &k = z["k"], &v = z["v"], &a = z["a"], &b = z["b"];
    const Arr &ord = z["order_lhs"], &yh = z["y_hash"], &sh = z["state_hash"], &br = z["beats_rw"];
    const Arr &ph = z["phys_state_hash"], &pdh = z["pend_hash"], &fh = z["flushed_phys_hash"], &db = z["drain_beats"];
    int64_t S = q.shape[1], H = q.shape[2], T = q.shape[3], N = ord.shape[0];
    auto ah = load_raw(gdir + "/" + name + "/addr_hash.bin", N * T * 2);
    auto dah = load_raw(gdir + "/" + name + "/drain_addr_hash.bin", N * 2);
    top = new Vgdn_head_tile_v2;
    bool winmode = argc > 5 && getenv("M10B_WIN");
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (argc > 5 && (getenv("M10B_PHASE_SAIF") || winmode)) {
        Verilated::traceEverOn(true);
        phase_pfx = argv[5];
        size_t dot = phase_pfx.rfind('.');
        if (dot != std::string::npos && phase_pfx.find('/', dot) == std::string::npos) phase_pfx.resize(dot);
        if (winmode) sscanf(getenv("M10B_WIN"), "%lu:%lu", (unsigned long*)&win_c0, (unsigned long*)&win_len);
    } else if (argc > 5) {
        Verilated::traceEverOn(true);
        tfp = new TraceT;
        top->trace(tfp, 99);
        tfp->open(argv[5]);
        if (argc > 6 && argv[6][0] != '+') trace_cycles = strtoull(argv[6], nullptr, 10);  // skip +verilator plusargs
    }
#endif
#if defined(TRACE_SAIF)
    if (winmode) phase("pre");
#endif
    if (!winmode) phase("clear");
    inbeat.assign(48 * 8, 0);
    top->rst_n = 0; top->start = 0; top->op = 0; top->dbg_row = 0; top->dbg_beat = 0;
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
    uint64_t bad_y = 0, bad_s = 0, bad_p = 0, bad_pd = 0, bad_b = 0, bad_ar = 0, bad_aw = 0, bad_f = 0, bad_d = 0;
    uint64_t bad_da = 0, steps = 0, step_cycles = 0, clear_cycles = 0, drain_cycles = 0, init_wbeats = 0;
    uint64_t drain_r = 0, drain_w = 0, drains = 0, max_step = 0, min_step = ~0ull;
    std::vector<int32_t> cyc(N * T);
    std::vector<int64_t> pk, pu, M(128 * 128), Lg(128 * 128), yv;
    // shard selection (independent head traces, each from reset): M10B_J0 <= j < M10B_J1
    int64_t J0 = getenv("M10B_J0") ? atoll(getenv("M10B_J0")) : 0, J1 = getenv("M10B_J1") ? atoll(getenv("M10B_J1")) : N;
    if (!phase_pfx.empty() && J1 - J0 != 1) { fprintf(stderr, "M10B_PHASE_SAIF needs exactly one head trace\n"); return 2; }
    for (int64_t j = J0; j < J1; j++) {
        int64_t li = ord.d[j * 3], h = ord.d[j * 3 + 1], s = ord.d[j * 3 + 2];
        sram.garbage(0x51ed270b2f9a4b3dull ^ (uint64_t)j);
        uint64_t w0 = sram.wbeats;
        clear_cycles += run_cmd(1);
        init_wbeats += sram.wbeats - w0;
        int64_t TM = getenv("M10B_TMAX") ? std::min<int64_t>(T, atoll(getenv("M10B_TMAX"))) : T;  // sampled prefix
        int64_t tb1 = 1 + (TM - 1) / 3, tb2 = 1 + 2 * (TM - 1) / 3;  // steady-state thirds (phase mode)
        for (int64_t t = 0; t < TM; t++) {
            if (win_len || winmode) {}
            else if (t == 0) phase("t0");
            else if (t == 1) phase("s1");
            else if (t == tb1 && tb1 > 1) phase("s2");
            else if (t == tb2 && tb2 > tb1) phase("s3");
            int64_t base = ((li * S + s) * H + h) * T + t;
            for (int c = 0; c < 128; c++) {
                inbeat[c] = q.d[base * 128 + c]; inbeat[128 + c] = k.d[base * 128 + c]; inbeat[256 + c] = v.d[base * 128 + c];
            }
            iptr = 0;
            top->a_in = (uint32_t)a.d[base]; top->b_in = (uint32_t)b.d[base];
            ybuf.clear(); sram.rlog.clear(); sram.wlog.clear();
            uint64_t r0 = sram.rbeats; w0 = sram.wbeats;
            uint64_t c = run_cmd(0);
            cyc[j * T + t] = (int32_t)c; step_cycles += c; steps++;
            if (c > max_step) max_step = c;
            if (c < min_step) min_step = c;
            if (ybuf.size() != 128) { fprintf(stderr, "y beats %zu\n", ybuf.size()); exit(4); }
            int64_t jt = j * T + t;
            uint64_t hy = H8().add(ybuf).fin();
            int64_t E = sext(top->e_o, 7);
            for (int i = 0; i < 2048 * 8; i++) M[(i / 128) * 128 + i % 128] = sram.m[i];
            uint64_t hp = H8().add(M).add(&E, 1).fin();
            uint64_t hpd, hs;
            if (top->pend_o) {
                read_pending(pk, pu);
                int64_t pa = top->pa_o, ps = sext(top->ps_o, 7), pE = sext(top->pe_o, 7), pb = top->pbnz_o;
                int64_t hdr[5] = {1, pa, ps, pE, pb};
                hpd = H8().add(hdr, 5).add(pk).add(pu).fin();
                for (int r = 0; r < 128; r++)
                    for (int col = 0; col < 128; col++)
                        Lg[r * 128 + col] = shi64(rs64(pa * M[r * 128 + col], 15) + shi64(pk[r] * pu[col], -(14 + (int)pE)),
                                                  -(int)ps);
                hs = H8().add(Lg).add(&E, 1).fin();
            } else {
                int64_t z0 = 0;
                hpd = H8().add(&z0, 1).fin();
                hs = hp;
            }
            bad_y += hy != (uint64_t)yh.d[jt];
            bad_s += hs != (uint64_t)sh.d[jt];
            bad_p += hp != (uint64_t)ph.d[jt];
            bad_pd += hpd != (uint64_t)pdh.d[jt];
            bad_b += (int64_t)(sram.rbeats - r0) != br.d[jt * 2] || (int64_t)(sram.wbeats - w0) != br.d[jt * 2 + 1];
            bad_ar += H8().add(sram.rlog).fin() != (uint64_t)ah[jt * 2];
            bad_aw += H8().add(sram.wlog).fin() != (uint64_t)ah[jt * 2 + 1];
        }
        sram.rlog.clear(); sram.wlog.clear();
        uint64_t r0 = sram.rbeats; w0 = sram.wbeats;
        if (!winmode) phase("drain");
        drain_cycles += run_cmd(2);
        int64_t dr = sram.rbeats - r0, dw = sram.wbeats - w0;
        drain_r += dr; drain_w += dw; drains += (dr | dw) != 0;
        bool full = TM == T;  // drain/flush golden values refer to the complete sequence
        if (full) bad_d += dr != db.d[j * 2] || dw != db.d[j * 2 + 1];
        if (full) bad_da += H8().add(sram.rlog).fin() != (uint64_t)dah[j * 2] || H8().add(sram.wlog).fin() != (uint64_t)dah[j * 2 + 1];
        int64_t E = sext(top->e_o, 7);
        for (int i = 0; i < 2048 * 8; i++) M[(i / 128) * 128 + i % 128] = sram.m[i];
        if (full) bad_f += H8().add(M).add(&E, 1).fin() != (uint64_t)fh.d[j];
    }
    for (int i = 0; i < 4; i++) tick();
    if (!winmode || win_len) phase("");
#if defined(TRACE_SAIF) || defined(TRACE_VCD)
    if (tfp) tfp->close();
#endif
    std::string pj = "{";
    for (size_t i = 0; i < phase_log.size(); i++)
        pj += (i ? ", \"" : "\"") + phase_log[i].name + "\": [" + std::to_string(phase_log[i].cycles) + ", " +
              std::to_string(phase_log[i].t_start_ps) + "]";
    pj += "}";
    FILE* fc = fopen((outp + "_cycles.bin").c_str(), "wb");
    fwrite(cyc.data(), 4, cyc.size(), fc);
    fclose(fc);
    printf("{\"tmax\": %ld, \"shard\": [%ld, %ld], \"archive\": \"%s\", \"kind\": \"gdn\", \"head_traces\": %ld, \"head_steps\": %lu, "
           "\"y_hash_mismatch\": %lu, \"state_hash_mismatch\": %lu, \"phys_state_hash_mismatch\": %lu, "
           "\"pend_hash_mismatch\": %lu, \"beats_rw_mismatch\": %lu, \"read_addr_mismatch\": %lu, "
           "\"write_addr_mismatch\": %lu, \"bank_enable_violations\": %lu, \"drain_beats_mismatch\": %lu, "
           "\"drain_addr_mismatch\": %lu, \"flushed_phys_hash_mismatch\": %lu, \"drains\": %lu, "
           "\"drain_R_beats\": %lu, \"drain_W_beats\": %lu, \"init_clear_W_beats\": %lu, \"R_beats\": %lu, "
           "\"W_beats\": %lu, \"bank_enables\": %lu, \"step_cycles\": %lu, \"clear_cycles\": %lu, \"drain_cycles\": %lu, "
           "\"total_cycles\": %lu, \"min_step_cycles\": %lu, \"max_step_cycles\": %lu, \"sim_time_ps\": %lu, \"phase_cycles\": %s}\n",
           (long)(getenv("M10B_TMAX") ? atoll(getenv("M10B_TMAX")) : -1), (long)J0, (long)J1, name.c_str(), (long)N, steps, bad_y, bad_s, bad_p, bad_pd, bad_b, bad_ar, bad_aw, sram.cen_bad, bad_d, bad_da,
           bad_f, drains, drain_r, drain_w, init_wbeats, sram.rbeats, sram.wbeats, sram.enables, step_cycles,
           clear_cycles, drain_cycles, cycles, min_step, max_step, simt, pj.c_str());
    if (txf) fclose(txf);
    delete top;
    return (bad_y | bad_s | bad_p | bad_pd | bad_b | bad_ar | bad_aw | sram.cen_bad | bad_d | bad_da | bad_f) ? 1 : 0;
}
