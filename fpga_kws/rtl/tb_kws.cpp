// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Verilator testbench for kws_system (the routed iCE40UP5K design minus the HFOSC/POR wrapper):
//   SPI flash model (READ 0x03, bit-level, mode 0) serving build/kws_flash.bin at 0x100000 -> SPRAM loader
//   20 real speech clips as raw 1-bit PDM (build/hash20_pdm.bin), one bit every PDM_DIV clocks
//   per clip: FNV-1a 64 over [front-end trace words][core trace words] (same order as Python / C targets)
// usage: tb_kws <flash.bin> <pdm.bin> <nclip> <pdm_div>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "Vkws_system.h"
#include "verilated.h"

static Vkws_system *top;
static uint64_t cyc = 0;
static std::vector<uint8_t> flash;
// flash model state
static int f_sck = 0, f_bits = 0, f_reading = 0, f_obit = 0;
static uint32_t f_sh = 0, f_addr = 0;

static void flash_edge() {
  if (top->spi_ss_n) { f_bits = 0; f_reading = 0; f_sh = 0; f_sck = top->spi_sck; return; }
  int s = top->spi_sck;
  if (s && !f_sck && !f_reading) {               // rising: sample MOSI
    f_sh = (f_sh << 1) | (top->spi_mosi & 1);
    if (++f_bits == 32 && (f_sh >> 24) == 0x03) { f_reading = 1; f_addr = f_sh & 0xFFFFFF; f_obit = 0; }
  } else if (!s && f_sck && f_reading) {         // falling: drive next MISO bit
    uint32_t off = f_addr - 0x100000;
    uint8_t byte = off < flash.size() ? flash[off] : 0xFF;
    top->spi_miso = (byte >> (7 - f_obit)) & 1;
    if (++f_obit == 8) { f_obit = 0; f_addr++; }
  }
  f_sck = s;
}

static std::vector<int32_t> fe_w, co_w;
static uint64_t fr_done = 0, core_start_cyc = 0, core_cyc_sum = 0, core_cyc_max = 0, fe_cyc_sum = 0, fe_cyc_max = 0;
static int core_busy_q = 0, fe_busy_q = 0;
static uint64_t fe_start_cyc = 0, fe_frames = 0;

static void tick() {
  top->clk = 0; top->eval();
  top->clk = 1; top->eval();
  cyc++;
  flash_edge();
  if (top->fe_tv) fe_w.push_back((int32_t)top->fe_td);
  if (top->co_tv) co_w.push_back((int32_t)top->co_td);
  if (top->core_busy && !core_busy_q) core_start_cyc = cyc;
  if (top->frame_done) { uint64_t d = cyc - core_start_cyc; core_cyc_sum += d; if (d > core_cyc_max) core_cyc_max = d; }
  if (top->fe_busy && !fe_busy_q) fe_start_cyc = cyc;
  if (!top->fe_busy && fe_busy_q) { uint64_t d = cyc - fe_start_cyc; fe_cyc_sum += d; fe_frames++; if (d > fe_cyc_max) fe_cyc_max = d; }
  core_busy_q = top->core_busy; fe_busy_q = top->fe_busy;
  if (top->frame_done) fr_done++;
}

static uint64_t fnv(uint64_t h, const std::vector<int32_t> &w) {
  for (int32_t x : w) {
    uint32_t u = (uint32_t)x;
    for (int b = 0; b < 4; b++) { h ^= (u >> (8 * b)) & 255u; h *= 0x100000001b3ull; }
  }
  return h;
}

static std::vector<uint8_t> readf(const char *p) {
  FILE *f = fopen(p, "rb");
  if (!f) { perror(p); exit(2); }
  std::vector<uint8_t> v;
  int c;
  while ((c = fgetc(f)) != EOF) v.push_back((uint8_t)c);
  fclose(f);
  return v;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  if (argc < 5) { fprintf(stderr, "usage: tb_kws flash.bin pdm.bin nclip pdm_div\n"); return 2; }
  flash = readf(argv[1]);
  std::vector<uint8_t> pdm = readf(argv[2]);
  int nclip = atoi(argv[3]), div = atoi(argv[4]);
  size_t nbytes = pdm.size() / nclip;
  top = new Vkws_system;
  top->rst_n = 0; top->clr = 0; top->pdm_ce = 0; top->pdm_bit = 0; top->spi_miso = 1;
  for (int i = 0; i < 8; i++) tick();
  top->rst_n = 1;
  while (!top->ready) { tick(); if (cyc > 50000000ull) { printf("LOADER TIMEOUT\n"); return 1; } }
  printf("loader_cycles %llu flash_bytes %zu\n", (unsigned long long)cyc, flash.size());
  uint64_t h = 0xCBF29CE484222325ull, t0 = cyc;
  int errs = 0;
  core_cyc_sum = core_cyc_max = 0; fe_cyc_sum = fe_cyc_max = 0; fe_frames = 0;
  uint64_t frames_total = 0;
  for (int c = 0; c < nclip; c++) {
    top->clr = 1; tick(); top->clr = 0;
    while (top->core_busy || top->fe_busy) tick();
    fe_w.clear(); co_w.clear();
    uint64_t f0 = fr_done;
    const uint8_t *row = pdm.data() + (size_t)c * nbytes;
    for (size_t n = 0; n < nbytes * 8; n++) {
      for (int k = 0; k < div - 1; k++) tick();
      top->pdm_ce = 1; top->pdm_bit = (row[n >> 3] >> (n & 7)) & 1;
      tick();
      top->pdm_ce = 0;
    }
    for (int idle = 0; idle < 4 * div + 64;) {   // settle: last CIC sample -> frame trigger -> FFT -> core start
      tick();
      idle = (top->core_busy || top->fe_busy) ? 0 : idle + 1;
    }
    uint64_t nf = fr_done - f0;
    if (c == 0) {
      FILE *f = fopen("tb_fe0.bin", "wb"); fwrite(fe_w.data(), 4, fe_w.size(), f); fclose(f);
      f = fopen("tb_core0.bin", "wb"); fwrite(co_w.data(), 4, co_w.size(), f); fclose(f);
    }
    frames_total += nf;
    h = fnv(h, fe_w);
    h = fnv(h, co_w);
    if (top->err) errs++;
    printf("clip %02x pred %02x hash %016llx frames %llu fe_words %zu core_words %zu err %d\n", c, top->best_k,
           (unsigned long long)h, (unsigned long long)nf, fe_w.size(), co_w.size(), (int)top->err);
  }
  printf("core_cycles_per_frame mean %.1f max %llu | frontend_cycles_per_frame mean %.1f max %llu | frames %llu\n",
         (double)core_cyc_sum / frames_total, (unsigned long long)core_cyc_max, (double)fe_cyc_sum / fe_frames,
         (unsigned long long)fe_cyc_max, (unsigned long long)frames_total);
  printf("sim_cycles %llu pdm_div %d errors %d\nFINAL_HASH %016llx\n", (unsigned long long)(cyc - t0), div, errs,
         (unsigned long long)h);
  delete top;
  return errs ? 1 : 0;
}
