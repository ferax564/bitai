// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Generic per-cycle stimulus runner for xrac_tile / m1_tile / int8_tile, RTL or post-synthesis netlist.
// Stim = real text8 port traffic captured by tb_xrac_cosim (one full layer of one token).
//   ./Vtile --stim F [--out F] [--cmp F] [--vcd F] [--ref m1|int8]
//   --out : write every valid output (y0[,y1]) as hex          (RTL run)
//   --cmp : compare every valid output against a previous --out (netlist == RTL equivalence on real data)
//   --ref : check against the bit-exact C++ model of the M1 / INT8 control datapath
//   --vcd : dump switching activity (OpenSTA read_vcd -> power)
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#define TB_STR2(a) #a
#define TB_STR(a) TB_STR2(a)
#include TB_STR(TOPC.h)   // e.g. -DTOPC=Vm1_tile -> "Vm1_tile.h"
#include "tb_common.h"
#include "verilated_vcd_c.h"
#include "gen/m1_luts.h"
#ifndef WB
#define WB 2
#endif

// ------------------------------------------------------------------ bit-exact C++ model of m1_post.sv (+ MAC lanes)
static inline int64_t wrap(int64_t v, int bits) { int s = 64 - bits; return (int64_t)((uint64_t)v << s) >> s; }
static inline int64_t rs(int64_t x, int k) { return (x + (k ? (int64_t)1 << (k - 1) : 0)) >> k; }
static inline uint16_t sig(int32_t v) {
  int32_t t = v >> 13; t = t > 127 ? 127 : t < -128 ? -128 : t;
  return SIG_LUT[(uint8_t)t];
}
static inline uint32_t get_bits(const std::vector<uint32_t>& v, int bit, int width) {
  uint32_t r = 0;
  for (int i = 0; i < width; i++) r |= ((v[(bit + i) >> 5] >> ((bit + i) & 31)) & 1u) << i;
  return r;
}
struct Out { int32_t y0[64], y1[64]; bool has1; };
struct Ref {
  bool int8;
  int32_t acc[64] = {0};
  uint64_t nsq = 0;
  uint32_t inv_y1 = 32768; int inv_sh = 0;
  uint32_t p_y1 = 0; int p_sh = 0, cnt = 0;
  std::deque<Out> exp;
  void step(const Ports& P) {
    Out o; o.has1 = false; bool out = has_out(P.op) && (int8 || P.op != QUANT);
    for (int l = 0; l < L; l++) {
      int64_t a = (int32_t)P.va[l], b = (int32_t)P.vb[l], c = (int32_t)P.vc[l], d = (int32_t)P.vd[l];
      int64_t gain = (int16_t)get_bits(P.pl, 24 * l, 16);
      int64_t y = 0, y1 = 0;
      switch (P.op) {
        case MV_OUT: {
          int64_t ma = wrap(acc[l] * (int64_t)(P.ps & 0xffff), 49);
          int k = (15 - (int8_t)(P.ps >> 16)) & 0x7f;
          y = wrap(wrap(rs(ma, k) + a, 33), 32);
          break;
        }
        case NORM_OUT: {
          int64_t ma = wrap(a * (int64_t)inv_y1, 49);
          int64_t r2 = wrap(rs(ma, (15 - inv_sh) & 0x7f), 33);
          y = wrap(rs(wrap(r2 * gain, 49), 14), 32);
          break;
        }
        case REC: {
          int64_t sf = sig((int32_t)a); if (sf < 256) sf = 256;
          int64_t sc = sig((int32_t)b), sg = sig((int32_t)c);
          int64_t silu = wrap(rs(wrap(b * sc, 49), 15), 33);
          int64_t ah = wrap(d * sf, 49);
          int64_t hn = wrap(rs(wrap(ah + wrap(silu * (32768 - sf), 49), 49), 15), 32);
          y = hn; y1 = wrap(rs(wrap(hn * sg, 49), 15), 32); o.has1 = true;
          break;
        }
        case ACT: y = wrap(wrap(rs(wrap(a * (int64_t)sig((int32_t)a), 49), 15), 33), 32); break;
        case ADD: y = wrap(a + b, 32); break;
        case QUANT: {
          int64_t q = rs(wrap(a * (int64_t)(P.ps & 0xffff), 49), (P.ps >> 16) & 63);
          y = q > 127 ? 127 : q < -128 ? -128 : q;
          break;
        }
        default: break;
      }
      o.y0[l] = (int32_t)y; o.y1[l] = (int32_t)y1;
    }
    if (out) exp.push_back(o);
    // ---- state updates of this edge
    for (int l = 0; l < L; l++) {
      int64_t term;
      if (int8) {
        int8_t w = (int8_t)get_bits(P.w, 8 * l, 8);
        term = (int64_t)(int8_t)P.x * w;
      } else {
        uint32_t wc = get_bits(P.w, 2 * l, 2);
        term = wc == 1 ? (int64_t)(int32_t)P.x : wc == 2 ? -(int64_t)(int32_t)P.x : 0;
      }
      if (P.op == MV_CLR) acc[l] = (int32_t)wrap(term, 32);
      if (P.op == MV_ACC) acc[l] = (int32_t)wrap(acc[l] + term, 32);
    }
    int32_t xs = (int32_t)P.x >> 4;
    int64_t x16 = xs > 32767 ? 32767 : xs < -32768 ? -32768 : xs;
    uint64_t sq = (uint64_t)(x16 * x16) & 0xffffffffu;
    uint64_t nsq_old = nsq;
    if (P.op == NS_CLR) nsq = sq;
    if (P.op == NS_ACC) nsq = (nsq + sq) & ((1ull << 40) - 1);
    if (cnt > 0 && --cnt == 0) { inv_y1 = p_y1; inv_sh = p_sh; }
    if (P.op == NS_FIN) {
      uint64_t pm = nsq_old * 21845ull;
      uint32_t ms = (uint32_t)(pm >> 22); if (!ms) ms = 1;
      int p = 0; for (int i = 1; i < 32; i++) if (ms >= (1u << i)) p = i;
      int pe = p & ~1;
      uint32_t vn = (pe >= 15 ? ms >> (pe - 15) : ms << (15 - pe)) & 0x1ffff;
      uint64_t y0 = RSQ_LUT[(vn >> 11) & 63];
      uint64_t t1 = ((y0 * y0) >> 15) & 0x1ffff;
      uint64_t t2 = ((t1 * vn) >> 15) & 0x1ffff;
      p_y1 = (uint32_t)(((y0 * ((98304 - t2) & 0x3ffff)) >> 16) & 0x1ffff);
      p_sh = (int8_t)(12 - (pe >> 1));
      cnt = 4;
    }
  }
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  std::string stimf, outf, cmpf, vcdf, refm;
  uint64_t half_ps = 10000;   // VCD time per half clock (timescale 1ps): 20 ns period by default
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--stim") stimf = nx(); else if (a == "--out") outf = nx(); else if (a == "--cmp") cmpf = nx();
    else if (a == "--vcd") vcdf = nx(); else if (a == "--period-ns") half_ps = (uint64_t)(std::stod(nx()) * 500); else if (a == "--ref") refm = nx();
  }
  FILE* fs = fopen(stimf.c_str(), "r");
  if (!fs) throw std::runtime_error("stim");
  FILE* fo = outf.empty() ? nullptr : fopen(outf.c_str(), "w");
  FILE* fc = cmpf.empty() ? nullptr : fopen(cmpf.c_str(), "r");
  TOPC* t = new TOPC;
  VerilatedVcdC* vcd = nullptr;
  if (!vcdf.empty()) { Verilated::traceEverOn(true); vcd = new VerilatedVcdC; t->trace(vcd, 99); vcd->open(vcdf.c_str()); }
  Ref ref; ref.int8 = refm == "int8";
  bool use_ref = !refm.empty();
  Ports P(WB);
  t->rst_n = 0; t->clk = 0; apply(t, P); t->eval(); t->rst_n = 1; t->eval();
  uint64_t cyc = 0, nout = 0, mism = 0, rmism = 0, simt = 0, ops[16] = {0};
  static char line[1 << 16], cl[1 << 14];
  int flush = 0;   // after EOF: 8 NOP cycles (ports held) so the deepest pipeline (LAT=4) drains and is checked
  while (true) {
    if (flush == 0 && fgets(line, sizeof line, fs)) { if (!P.read(line)) throw std::runtime_error("bad stim line"); }
    else if (++flush <= 8) P.op = NOP;
    else break;
    ops[P.op & 15]++;
    apply(t, P);
    if (use_ref) ref.step(P);
    t->eval();
    if (vcd) { vcd->dump(simt); simt += half_ps; };
    t->clk = 1; t->eval();
    if (vcd) { vcd->dump(simt); simt += half_ps; };
    if (t->y_valid) {
      nout++;
      int32_t y0[64], y1[64];
      for (int l = 0; l < L; l++) { y0[l] = lane_of(t->y0, l); y1[l] = lane_of(t->y1, l); }
      if (fo) { for (int l = 0; l < L; l++) fprintf(fo, "%08x", (uint32_t)y0[l]); fputc(' ', fo);
                for (int l = 0; l < L; l++) fprintf(fo, "%08x", (uint32_t)y1[l]); fputc('\n', fo); }
      if (fc) {
        if (!fgets(cl, sizeof cl, fc)) { mism++; }
        else for (int l = 0; l < L; l++) {
          char b0[9] = {0}, b1[9] = {0};
          memcpy(b0, cl + 8 * l, 8); memcpy(b1, cl + 8 * L + 1 + 8 * l, 8);
          if ((uint32_t)strtoul(b0, nullptr, 16) != (uint32_t)y0[l] || (uint32_t)strtoul(b1, nullptr, 16) != (uint32_t)y1[l]) mism++;
        }
      }
      if (use_ref) {
        if (ref.exp.empty()) rmism++;
        else {
          Out e = ref.exp.front(); ref.exp.pop_front();
          for (int l = 0; l < L; l++) if (e.y0[l] != y0[l] || (e.has1 && e.y1[l] != y1[l])) rmism++;
        }
      }
    }
    t->clk = 0; t->eval();
    cyc++;
  }
  if (vcd) vcd->close();
  printf("{\"stim\":\"%s\",\"cycles\":%llu,\"outputs\":%llu,\"cmp_mismatches\":%lld,\"ref_mismatches\":%lld,\"ref_pending\":%zu,"
         "\"op_hist\":[", stimf.c_str(), (unsigned long long)cyc, (unsigned long long)nout,
         fc ? (long long)mism : -1LL, use_ref ? (long long)rmism : -1LL, ref.exp.size());
  for (int i = 0; i < 16; i++) printf("%s%llu", i ? "," : "", (unsigned long long)ops[i]);
  printf("]}\n");
  delete t;
  return (mism || rmism || (use_ref && !ref.exp.empty())) ? 1 : 0;
}
