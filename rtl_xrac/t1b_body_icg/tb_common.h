// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Shared port shadow / stim-line helpers for tb_xrac_cosim.cpp and tb_stim.cpp.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "verilated.h"

#ifndef LANES
#define LANES 16
#endif
static const int L = LANES;
enum { NOP = 0, MV_CLR, MV_ACC, MV_OUT, NS_CLR, NS_ACC, NS_FIN, NORM_OUT, REC, ACT, ADD, QUANT };
static inline bool has_out(int op) { return op == MV_OUT || op == NORM_OUT || op == REC || op == ACT || op == ADD || op == QUANT; }

static inline void put_bits(std::vector<uint32_t>& v, int bit, int width, uint32_t val) {
  for (int i = 0; i < width; i++) {
    int b = bit + i;
    uint32_t m = 1u << (b & 31);
    if ((val >> i) & 1) v[b >> 5] |= m; else v[b >> 5] &= ~m;
  }
}

// Port shadow: exactly the DUT input ports. wb = weight bits per lane (2 ternary, 8 int8).
struct Ports {
  int wb, op = 0;
  uint32_t x = 0, ps = 0;
  std::vector<uint32_t> w, va, vb, vc, vd, pl;
  explicit Ports(int wb_) : wb(wb_), w((wb_ * L + 31) / 32), va(L), vb(L), vc(L), vd(L), pl((24 * L + 31) / 32) {}
  static void hex(FILE* f, const std::vector<uint32_t>& v) {
    fputc(' ', f);
    for (int i = (int)v.size() - 1; i >= 0; i--) fprintf(f, "%08x", v[i]);
  }
  void write(FILE* f) const {
    fprintf(f, "%x %08x", op, x);
    hex(f, w); hex(f, va); hex(f, vb); hex(f, vc); hex(f, vd); hex(f, pl);
    fprintf(f, " %08x\n", ps);
  }
  static bool rd(const char*& p, std::vector<uint32_t>& v) {
    while (*p == ' ') p++;
    for (int i = (int)v.size() - 1; i >= 0; i--) {
      char t[9] = {0};
      for (int j = 0; j < 8; j++) { if (!p[j]) return false; t[j] = p[j]; }
      v[i] = (uint32_t)strtoul(t, nullptr, 16);
      p += 8;
    }
    return true;
  }
  bool read(const char* line) {
    char* e;
    op = (int)strtol(line, &e, 16);
    x = (uint32_t)strtoul(e, &e, 16);
    const char* p = e;
    if (!rd(p, w) || !rd(p, va) || !rd(p, vb) || !rd(p, vc) || !rd(p, vd) || !rd(p, pl)) return false;
    ps = (uint32_t)strtoul(p, nullptr, 16);
    return true;
  }
};

// Verilator port setters / getters for any packed width
static inline void setp(CData& p, const std::vector<uint32_t>& v) { p = (CData)v[0]; }
static inline void setp(SData& p, const std::vector<uint32_t>& v) { p = (SData)v[0]; }
static inline void setp(IData& p, const std::vector<uint32_t>& v) { p = v[0]; }
static inline void setp(QData& p, const std::vector<uint32_t>& v) { p = v[0] | ((uint64_t)v[1] << 32); }
template <std::size_t N> static inline void setp(VlWide<N>& p, const std::vector<uint32_t>& v) {
  for (std::size_t i = 0; i < N; i++) p[i] = v[i];
}
template <std::size_t N> static inline int32_t lane_of(const VlWide<N>& p, int l) { return (int32_t)p[l]; }

template <class D> static inline void apply(D* t, const Ports& P) {
  t->op = P.op; t->x_in = P.x; t->ps = P.ps;
  setp(t->w_in, P.w); setp(t->va, P.va); setp(t->vb, P.vb); setp(t->vc, P.vc); setp(t->vd, P.vd); setp(t->pl, P.pl);
}
