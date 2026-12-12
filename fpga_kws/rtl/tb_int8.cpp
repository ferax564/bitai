// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Verilator TB for int8_serial_core: SPRAM models (1-cycle registered read, nibble write mask), one inference,
// dump of the final activation buffer + cycle count. usage: tb_int8 <wmem.hex> <amem.hex> <final_base> <n_out>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "Vint8_serial_core.h"
#include "verilated.h"

static std::vector<uint16_t> load(const char *p, size_t n) {
  std::vector<uint16_t> v(n, 0);
  FILE *f = fopen(p, "r");
  if (!f) { perror(p); exit(2); }
  unsigned x; size_t i = 0;
  while (i < n && fscanf(f, "%x", &x) == 1) v[i++] = (uint16_t)x;
  fclose(f);
  return v;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::vector<uint16_t> wm = load(argv[1], 32768), am = load(argv[2], 32768);
  int fb = atoi(argv[3]), nout = atoi(argv[4]);
  Vint8_serial_core *t = new Vint8_serial_core;
  uint16_t wrd = 0, ard = 0;
  t->rst_n = 0; t->start = 0;
  auto tick = [&]() {
    t->w_rd = wrd; t->a_rd = ard;
    t->clk = 0; t->eval();
    // registered SPRAM read of this cycle's address; write with nibble mask
    uint16_t wa = t->w_addr & 0x7FFF, aa = t->a_addr & 0x7FFF;
    uint16_t nw = wm[wa], na = am[aa];
    if (t->a_we) {
      uint16_t m = 0;
      for (int k = 0; k < 4; k++) if ((t->a_mask >> k) & 1) m |= 0xF << (4 * k);
      am[aa] = (am[aa] & ~m) | (t->a_wd & m);
    }
    t->clk = 1; t->eval();
    wrd = nw; ard = na;
  };
  for (int i = 0; i < 4; i++) tick();
  t->rst_n = 1; tick();
  t->start = 1; tick(); t->start = 0;
  uint64_t n = 0;
  while (!t->done) { tick(); if (++n > 400000000ull) { printf("TIMEOUT\n"); return 1; } }
  printf("CYCLES %u\nOUT", t->cycles);
  for (int i = 0; i < nout; i++) {
    int a = fb + i;
    uint8_t b = (a & 1) ? (am[a >> 1] >> 8) : (am[a >> 1] & 255);
    printf(" %d", (int)(int8_t)b);
  }
  printf("\n");
  delete t;
  return 0;
}
