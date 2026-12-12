/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Bare-metal RV32 test harness for xrac_infer.h on qemu-system-riscv32 -M virt -bios none.
 * Built with -march=rv32ic -mabi=ilp32 -nostdlib (no libc, no libgcc): any compiler helper call
 * (__mulsi3, __divsi3, __clzsi2, soft-float) would be an undefined symbol at link time.
 * I/O: NS16550 UART @0x10000000, exit via sifive_test @0x100000. Numbers printed in hex (no division).
 * Instruction counts: rdinstret (exact with qemu -icount shift=0), encoded with .insn (no Zicsr in -march).
 *
 *   -DDEMO_A  text8 LM: dump all 256 logits for 512 val bytes, then greedy generation from a prompt
 *   -DDEMO_B  smart-home NL->JSON: greedy-decode every test prompt, hash of all logits per prompt
 *   -DFOOTPRINT  engine + weights + one step only (memory-footprint build)
 *   -DXRAC_KERNEL=0|1|2  BRANCH | LUT16 | LUT81 kernel (selects the matching weights header)
 *   -DINT8_GRU -DGRU_WEIGHTS=...  INT8 GRU baseline (via main_int8_qemu.c, built for rv32imc)
 */
#include <stdint.h>

#ifndef XRAC_KERNEL
#define XRAC_KERNEL 2 /* 0 BRANCH, 1 LUT16, 2 LUT81 (must match the weights header's packing) */
#endif
#if defined(INT8_GRU) /* main_int8_qemu.c: INT8 GRU baseline on the same Demo B prompts and harness */
#include GRU_WEIGHTS /* -DGRU_WEIGHTS='"gru_d76_weights.h"'; includes int8_gru_infer.h with I8GRU_MAX_D = d */
#include "smarthome_test.h"
#define MODEL gru
#define DEMO_B
#define STATE_T i8gru_state_t
#define ENGINE_STEP i8gru_step
#define ENGINE_RESET i8gru_reset
#elif defined(DEMO_A)
#if XRAC_KERNEL == 0
#include "text8_weights.h"
#elif XRAC_KERNEL == 1
#include "text8_weights_lut16.h"
#else
#include "text8_weights_lut81.h"
#endif
#include "text8_test.h"
#define MODEL text8
#elif defined(DEMO_B)
#define XRAC_MAX_D 128
#define XRAC_MAX_HID 256
#define XRAC_MAX_LAYERS 3
#define XRAC_MAX_VOCAB 128
#if XRAC_KERNEL == 0
#include "smarthome_weights.h"
#elif XRAC_KERNEL == 1
#include "smarthome_weights_lut16.h"
#else
#include "smarthome_weights_lut81.h"
#endif
#include "smarthome_test.h"
#define MODEL smarthome
#else
#error "define DEMO_A or DEMO_B"
#endif
#ifndef STATE_T
#define STATE_T xrac_state_t
#define ENGINE_STEP xrac_step
#define ENGINE_RESET xrac_reset
#endif

void *memset(void *p, int c, unsigned long n) { unsigned char *q = p; while (n--) *q++ = (unsigned char)c; return p; }
void *memcpy(void *d, const void *s, unsigned long n) {
  unsigned char *a = d; const unsigned char *b = s; while (n--) *a++ = *b++; return d;
}

#define UART ((volatile uint8_t *)0x10000000)
static void putc_(char c) { while (!(UART[5] & 0x20)) {} UART[0] = (uint8_t)c; }
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void hex32(uint32_t v) { int i; for (i = 28; i >= 0; i -= 4) putc_("0123456789abcdef"[(v >> i) & 15]); }
static void exit_(uint32_t code) { *(volatile uint32_t *)0x100000 = code ? ((code << 16) | 0x3333) : 0x5555; for (;;) {} }

/* csrrs a0, instret, x0 as a raw word: -march=rv32ic has no Zicsr, and the CSR read is harness-only */
static inline uint32_t instret(void) { register uint32_t v __asm__("a0"); __asm__ volatile(".word 0xC0202573" : "=r"(v)); return v; }

static inline uint32_t hstep(uint32_t h, uint32_t v) { h = ((h << 5) | (h >> 27)) ^ v; return h + 0x9E3779B9u; }

static STATE_T S;
static uint64_t ins_tot; /* 64-bit adds only (add + sltu carry), no multiply */
static uint32_t ins_tok, ins_min = 0xFFFFFFFFu, ins_max;

static int step(int tok) {
  uint32_t a = instret(), b;
  int r = ENGINE_STEP(&MODEL, &S, tok);
  b = instret() - a;
  ins_tot += b; ins_tok++;
  if (b < ins_min) ins_min = b;
  if (b > ins_max) ins_max = b;
  return r;
}

extern uint32_t _stack_lo[], _stack_top[];
/* fill the unused stack below the live sp with a canary for high-water measurement (noinline: own frame) */
__attribute__((noinline)) static void paint_stack(void) {
  uint32_t *p = _stack_lo, *sp;
  __asm__ volatile("mv %0, sp" : "=r"(sp));
  while (p + 16 < sp) *p++ = 0xA5A5A5A5u;
}
static uint32_t stack_used(void) { uint32_t *p = _stack_lo; while (*p == 0xA5A5A5A5u) p++; return (uint32_t)((char *)_stack_top - (char *)p); }

static void report(void) {
  puts_("INSTRET tokens="); hex32(ins_tok);
  puts_(" total_hi="); hex32((uint32_t)(ins_tot >> 32)); puts_(" total_lo="); hex32((uint32_t)ins_tot);
  puts_(" min="); hex32(ins_min); puts_(" max="); hex32(ins_max);
  puts_("\nSTACK_USED "); hex32(stack_used()); puts_("\nSTATE_BYTES "); hex32((uint32_t)sizeof(S)); puts_("\n");
}

int main(void) {
  int t, i;
  (void)t; (void)i;
  paint_stack();
#if defined(FOOTPRINT)
  ENGINE_RESET(&MODEL, &S);
  hex32((uint32_t)step(1));
  puts_("\n");
#elif defined(DEMO_A)
  ENGINE_RESET(&MODEL, &S);
  for (t = 0; t < (int)sizeof(TEST_SEQ); t++) {
    step(TEST_SEQ[t]);
    puts_("L "); hex32((uint32_t)t);
    for (i = 0; i < MODEL.vocab; i++) { putc_(' '); hex32((uint32_t)S.logits[i]); }
    putc_('\n');
  }
  {
    int nxt = 0;
    ENGINE_RESET(&MODEL, &S);
    for (t = 0; t < (int)sizeof(PROMPT); t++) nxt = step(PROMPT[t]);
    puts_("GEN ");
    for (t = 0; t < 200; t++) { putc_((char)nxt); nxt = step(nxt); }
    putc_('\n');
  }
  { /* temperature 0.5 sampling, Gumbel-max: argmax(logit + T*G), T = 2^-1 -> G >> 1; xorshift32 RNG */
    uint32_t r = 0x2545F491u;
    ENGINE_RESET(&MODEL, &S);
    for (t = 0; t < (int)sizeof(PROMPT); t++) step(PROMPT[t]);
    puts_("SMP ");
    for (t = 0; t < 200; t++) {
      int best = -1;
      int32_t bv = 0;
      for (i = 0; i < (int)sizeof(SAMPLE_TOK); i++) {
        int32_t v;
        r ^= r << 13; r ^= r >> 17; r ^= r << 5;
        v = S.logits[SAMPLE_TOK[i]] + (GUMBEL[r & 255u] >> 1);
        if (best < 0 || v > bv) { bv = v; best = SAMPLE_TOK[i]; }
      }
      putc_((char)best);
      step(best);
    }
    putc_('\n');
  }
#elif defined(DEMO_B)
  for (i = 0; i < N_PROMPTS; i++) {
    const uint8_t *p = PROMPTS + PROMPT_OFF[i];
    uint32_t h = 2166136261u;
    int nxt = 0, n = 0, k;
    char out[GEN_MAX + 1];
    ENGINE_RESET(&MODEL, &S);
    for (; *p; p++) {
      nxt = step(*p);
      for (k = 0; k < MODEL.vocab; k++) h = hstep(h, (uint32_t)S.logits[k]);
    }
    while (n < GEN_MAX) {
      out[n++] = (char)nxt;
      if (nxt == '\n') break;
      nxt = step(nxt);
      for (k = 0; k < MODEL.vocab; k++) h = hstep(h, (uint32_t)S.logits[k]);
    }
    puts_("P "); hex32((uint32_t)i); putc_(' '); hex32(h); putc_(' ');
    for (k = 0; k < n && out[k] != '\n'; k++) putc_(out[k]);
    putc_('\n');
  }
#endif
  report();
#if !defined(INT8_GRU) && !defined(FOOTPRINT)
  { /* split one layer-0 cost: one d-wide table build vs one d x d matvec that reuses it (MICRO line) */
    const xrac_lin_t *L = &MODEL.blocks[0].wf;
    uint32_t a = instret(), b, c, e;
#if XRAC_KERNEL != 0
    xr_build_lut(S.xn, S.lut, L->in >> 2);
#endif
    b = instret();
    xr_lin(L, S.xn, S.f, S.lut, 1);
    c = instret();
    xr_lin(L, S.xn, S.f, S.lut, 0);
    e = instret();
    puts_("MICRO build="); hex32(b - a); puts_(" lin_reuse="); hex32(c - b); puts_(" lin_build="); hex32(e - c);
    puts_(" in="); hex32(L->in); puts_(" out="); hex32(L->out); puts_("\n");
  }
#endif
  puts_("DONE\n");
  exit_(0);
  return 0;
}

__attribute__((naked, section(".text.start"))) void _start(void) {
  __asm__ volatile("la sp, _stack_top\n"
                   "la t0, _bss_start\n la t1, _bss_end\n"
                   "1: bgeu t0, t1, 2f\n sw zero, 0(t0)\n addi t0, t0, 4\n j 1b\n"
                   "2: call main\n 3: j 3b\n");
}
