// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 4-target hash driver: 20 real Google Speech Commands test clips as raw 1-bit PDM -> CIC -> shift-add FFT
// front-end -> XRAC-I8-KWS core; FNV-1a 64 (multiply-free) over per clip [front-end words][core words].
//   x86_64     : gcc -O2 (prints)
//   rv32ic     : -DBAREMETAL -march=rv32ic -mabi=ilp32 -nostdlib, qemu-system-riscv32 m=false (UART prints)
//   wasm32     : -DWASM clang --target=wasm32 -nostdlib, Node.js calls kws_run() and reads kws_out
#include <stdint.h>
#include "kws_fe.h"
#include "kws_core.h"
#include "hash20_pdm.h"   // generated: HASH_NCLIP, HASH_NBYTES, pdm20[] (clip-major, packed little-endian bits)

#define CORE_WORDS 32768

static fe_state FE;
static kws_core CORE;
static int32_t core_buf[CORE_WORDS];
static uint32_t core_n;
static int8_t fe_buf[64 * 64];
static uint32_t fe_n;

// h = (h ^ b) * 0x100000001b3 as 7 shift-adds on 32-bit halves. The shift amounts are read from a volatile table so
// the compiler cannot re-fold the shift-add chain into a multiply (LLVM does that for wasm32 with constant shifts).
static volatile uint8_t FNV_SH[7] = {0, 1, 4, 5, 7, 8, 40};
static uint64_t fnv_byte(uint64_t h, uint32_t b) {
  uint32_t h0 = (uint32_t)h ^ b, h1 = (uint32_t)(h >> 32), a0 = 0, a1 = 0;
  for (int i = 0; i < 7; i++) {
    uint32_t s = FNV_SH[i], s0, s1;
    if (s >= 32u) { s1 = h0 << (s - 32u); s0 = 0; }
    else if (s == 0u) { s1 = h1; s0 = h0; }
    else { s1 = (h1 << s) | (h0 >> (32u - s)); s0 = h0 << s; }
    uint32_t n0 = a0 + s0;
    a1 = a1 + s1 + (n0 < a0);
    a0 = n0;
  }
  return ((uint64_t)a1 << 32) | a0;
}
static uint64_t fnv_word(uint64_t h, int32_t w) {
  uint32_t u = (uint32_t)w;
  h = fnv_byte(h, u & 255u); h = fnv_byte(h, (u >> 8) & 255u);
  h = fnv_byte(h, (u >> 16) & 255u); return fnv_byte(h, u >> 24);
}
static void emit(int32_t w, void *ctx) { (void)ctx; if (core_n < CORE_WORDS) core_buf[core_n++] = w; }

// results: per clip pred, then hash (lo, hi) after the clip; final hash at the end
uint32_t kws_out[2 + 3 * HASH_NCLIP];

uint32_t kws_run(void) {
  uint64_t h = 0xCBF29CE484222325ull;
  const uint8_t *row = pdm20;
  uint32_t oi = 2;
  for (int c = 0; c < HASH_NCLIP; c++, row += HASH_NBYTES) {
    fe_clear(&FE);
    core_clear(&CORE);
    core_n = 0; fe_n = 0;
    int8_t feats[FE_F];
    for (uint32_t byte = 0; byte < HASH_NBYTES; byte++) {
      uint32_t v = row[byte];
      for (int b = 0; b < 8; b++, v >>= 1) {
        int32_t pcm;
        if (fe_push_pdm(&FE, v & 1u, &pcm) && fe_push_pcm(&FE, pcm, feats)) {
          for (int i = 0; i < FE_F; i++) fe_buf[fe_n++] = feats[i];
          core_frame(&CORE, feats, emit, 0);
        }
      }
    }
    for (uint32_t i = 0; i < fe_n; i++) h = fnv_word(h, fe_buf[i]);
    for (uint32_t i = 0; i < core_n; i++) h = fnv_word(h, core_buf[i]);
    int32_t best = 0;
    for (int k = 1; k < 12; k++) if (CORE.D[KWS_POOL + k] > CORE.D[KWS_POOL + best]) best = k;
    kws_out[oi++] = (uint32_t)best;
    kws_out[oi++] = (uint32_t)h;
    kws_out[oi++] = (uint32_t)(h >> 32);
  }
  kws_out[0] = (uint32_t)h;
  kws_out[1] = (uint32_t)(h >> 32);
  return fe_n + core_n;
}

#if defined(WASM)
// Node.js entry: instance.exports.kws_run(); results in kws_out
#elif defined(BAREMETAL)
static void putc_(char c) {
  uint32_t s;
  do { __asm__ volatile("lbu %0, 5(%1)" : "=r"(s) : "r"(0x10000000u)); } while ((s & 0x20u) == 0);
  __asm__ volatile("sb %0, 0(%1)" : : "r"(c), "r"(0x10000000u) : "memory");
}
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void puthex(uint32_t v, int nib) { for (int i = nib - 1; i >= 0; i--) putc_("0123456789abcdef"[(v >> (i << 2)) & 15u]); }
static void exit_(uint32_t code) {
  uint32_t v = code ? ((code << 16) | 0x3333u) : 0x5555u;
  __asm__ volatile("sw %0, 0(%1)" : : "r"(v), "r"(0x100000u) : "memory");
  for (;;) {}
}
int main(void) {
  uint32_t n = kws_run();
  for (uint32_t c = 0, o = 2; c < HASH_NCLIP; c++, o += 3) {
    puts_("clip "); puthex(c, 2); puts_(" pred "); puthex(kws_out[o], 2);
    puts_(" hash "); puthex(kws_out[o + 2], 8); puthex(kws_out[o + 1], 8); puts_("\n");
  }
  puts_("words_last_clip "); puthex(n, 8); puts_("\nFINAL_HASH "); puthex(kws_out[1], 8); puthex(kws_out[0], 8); puts_("\n");
  exit_(0);
  return 0;
}
__attribute__((naked, section(".text.start"))) void _start(void) {
  __asm__ volatile("la sp, _stack_top\n"
                   "la t0, _bss_start\n la t1, _bss_end\n"
                   "1: bgeu t0, t1, 2f\n sw zero, 0(t0)\n addi t0, t0, 4\n j 1b\n"
                   "2: call main\n 3: j 3b\n");
}
#else
#include <stdio.h>
int main(void) {
  uint32_t n = kws_run();
  for (int c = 0; c < HASH_NCLIP; c++)
    printf("clip %02x pred %02x hash %08x%08x\n", c, kws_out[2 + 3 * c], kws_out[4 + 3 * c], kws_out[3 + 3 * c]);
  printf("words_last_clip %08x\nFINAL_HASH %08x%08x\n", n, kws_out[1], kws_out[0]);
  return 0;
}
#endif
