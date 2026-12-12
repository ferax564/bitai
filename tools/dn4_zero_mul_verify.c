// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// M6 Part 2: literal zero-multiply execution of a TRAINED 4-layer DN4 + shift (Shift-DeltaNet) MQAR model.
// Pure C99 integer code using only + - << >> & | ^ compares and selects: the code part of this file contains no
// multiply, divide, modulo, float or double (checked by grep in tools/m6_part2_run.sh; comments are excluded),
// and no pointers. Weights, test sequences and goldens come from build/dn4_model.h (tools/export_dn4_c.py).
//
// Two targets, same source:
//   native x86_64:  gcc -O2 -std=c99 tools/dn4_zero_mul_verify.c        (stdio only for printing)
//   bare-metal rv32ic: -DBAREMETAL -march=rv32ic -mabi=ilp32 -ffreestanding -fno-builtin -nostdlib -nostartfiles
//                   qemu-system-riscv32 -M virt -bios none -cpu rv32,m=false,...,zmmul=false -icount shift=0
//                   UART / exit / instret through inline asm, no libc, no libgcc.
//
// Integer semantics follow tools/bench_m4_int8_shift_deltanet.int_forward_v2 exactly:
//   rs(x,k) = (x + 2^(k-1)) >> k (round half up), shift(x,s) = x << s or rs(x,-s), csd = two shifts + add/sub,
//   fixA L1 shift-norm, per-token int8 pow2 quantiser, ternary +/- index lists, half-channel 1-token shift,
//   top-8 signed trits with lowest-index tie-break (== numpy stable argsort of -|x|), fixR shift decay,
//   8-row gather, err = v - v_old, pow2 beta shift, 8-row scatter-add, 8-row readout, pow2 output gate.
#include <stdint.h>
#include "dn4_model.h"

#ifdef BAREMETAL
static void putc_(char c) {
  uint32_t s;
  do { __asm__ volatile("lbu %0, 5(%1)" : "=r"(s) : "r"(0x10000000u)); } while ((s & 0x20u) == 0);
  __asm__ volatile("sb %0, 0(%1)" : : "r"(c), "r"(0x10000000u) : "memory");
}
static void exit_(uint32_t code) {
  uint32_t v = code ? ((code << 16) | 0x3333u) : 0x5555u;
  __asm__ volatile("sw %0, 0(%1)" : : "r"(v), "r"(0x100000u) : "memory");
  for (;;) {}
}
// csrrs a0, instret, x0 as a raw word (no Zicsr in -march=rv32ic); exact with qemu -icount shift=0
static inline uint32_t instret(void) { register uint32_t v __asm__("a0"); __asm__ volatile(".word 0xC0202573" : "=r"(v)); return v; }
#else
#include <stdio.h>
static void putc_(char c) { putchar(c); }
static uint32_t instret(void) { return 0; }
#endif

static void puts_(const char s[]) { int i = 0; while (s[i]) putc_(s[i++]); }
static void hex32(uint32_t v) { int i; for (i = 28; i >= 0; i -= 4) putc_("0123456789abcdef"[(v >> i) & 15u]); }
static void hex64(uint64_t v) { hex32((uint32_t)(v >> 32)); hex32((uint32_t)v); }
static void kv(const char k[], uint32_t v) { puts_(k); puts_("=0x"); hex32(v); putc_('\n'); }

// ------------------------------------------------------------------ integer primitives
static int32_t rs(int32_t x, int32_t k) {  // round-half-up arithmetic right shift, k >= 0
  if (k <= 0) return x;
  if (k >= 32) return 0;  // |x| < 2^31 <= 2^(k-1): (x + 2^(k-1)) >> k == 0
  return (x + (int32_t)(1u << (k - 1))) >> k;
}
static int32_t shl(int32_t x, int32_t s) { return s >= 0 ? (int32_t)((uint32_t)x << s) : rs(x, -s); }
static int32_t csd(int32_t x, int32_t e1, int32_t s, int32_t e2) {
  int32_t lo = shl(x, e2);
  return shl(x, e1) + (s > 0 ? lo : (s < 0 ? -lo : 0));
}
static uint32_t uabs(int32_t x) { return x < 0 ? (uint32_t)0 - (uint32_t)x : (uint32_t)x; }

// FNV-1a-64 over 32-bit words; h x 0x100000001b3 = (h<<40) + (h<<8) + (h<<7) + (h<<5) + (h<<4) + (h<<1) + h.
// Done on 32-bit halves with explicit carries: written as 64-bit shifts+adds, GCC re-folds the sum into a
// 64-bit constant multiply and emits a __muldi3 libcall on rv32ic.
#define ADDSH(k) sl = lo << k; sh = (hi << k) | (lo >> (32 - k)); rl += sl; rh += sh + (rl < sl);
static uint64_t fnv(uint64_t h, uint32_t w) {
  uint32_t lo = (uint32_t)h ^ w, hi = (uint32_t)(h >> 32), rl, rh, sl, sh;
  rl = lo; rh = hi;
  ADDSH(1) ADDSH(4) ADDSH(5) ADDSH(7) ADDSH(8)
  rh += lo << 8;  // + h<<40: its low word is 0
  return ((uint64_t)rh << 32) | rl;
}
#define FNV0 0xCBF29CE484222325ull

// ------------------------------------------------------------------ model state and scratch
static int32_t S[NL][H][DK][DK];   // Shift-DeltaNet state, int32
static int32_t PREV[NL][D];        // 1-token shift delay buffer (normalised input of the previous token)
static int32_t HID_[D], HN[D], XS[D], QR[D], KR[D], VV[D], GG[D], YY[D], OO[D], TMP[D], FA[H], FB[H];
static int32_t ZZ[HID], LOG[VOC], XQ[HID];
static int32_t QSH;                // pow2 exponent of the current XQ
static uint64_t ins_mix, ins_tok;  // rdinstret sums (64-bit add only)

static void q8(const int32_t x[], int n) {  // per-token int8 pow2 quantiser into XQ, exponent into QSH
  uint32_t amax = 0;
  int i, sh = 0;
  for (i = 0; i < n; i++) { uint32_t a = uabs(x[i]); if (a > amax) amax = a; }
  for (i = 0; i <= 24; i++) sh += amax > (127u << i);  // amax < 2^31 never exceeds 127<<25
  for (i = 0; i < n; i++) { int32_t v = rs(x[i], sh); XQ[i] = v > 127 ? 127 : (v < -127 ? -127 : v); }
  QSH = sh;
}

static void lin(int mi, int32_t y[]) {  // ternary matrix mi on XQ (index lists), fixC CSD scale, optional bias
  int ci = MAT[(mi << 3) + 0], ii = MAT[(mi << 3) + 1], nout = MAT[(mi << 3) + 3];
  int32_t e1 = MAT[(mi << 3) + 4] + QSH, s = MAT[(mi << 3) + 5], e2 = MAT[(mi << 3) + 6] + QSH, bo = MAT[(mi << 3) + 7];
  int o, j;
  for (o = 0; o < nout; o++) {
    int32_t acc = 0;
    int np = LCNT[ci], nn = LCNT[ci + 1];
    ci += 2;
    for (j = 0; j < np; j++) acc += XQ[LIDX[ii++]];
    for (j = 0; j < nn; j++) acc -= XQ[LIDX[ii++]];
    acc = csd(acc, e1, s, e2);
    y[o] = bo >= 0 ? acc + LBIAS[bo + o] : acc;
  }
}

static void norm(const int32_t x[], int g, int32_t y[]) {  // fixA L1 shift-norm, gains NG_*[g]
  uint32_t sum = 0, s, r;
  int i, fl = 0, e, big, go = (g << 7) + (g << 6);  // g * 192
  for (i = 0; i < D; i++) sum += uabs(x[i]);
  s = sum >> 8;  // ceil(log2 192) = 8
  if (s < 1) s = 1;
  for (i = 1; i < 32; i++) fl += s >= (1u << i);
  e = fl - 16;
  r = s - (1u << fl);
  big = (r + (r << 1)) >= (1u << fl);  // 3s >= 4*2^fl  <=>  3(s - 2^fl) >= 2^fl
  for (i = 0; i < D; i++) {
    int32_t v = csd(x[i], NG_E1[go + i] - e, NG_S[go + i], NG_E2[go + i] - e);
    y[i] = big ? v - rs(v, 2) : v;
  }
}

static void topk(const int32_t x[], int base, int idx[], int sg[]) {  // top-8 |x|, lowest index wins ties
  uint32_t used = 0;
  int j, i;
  for (j = 0; j < KTOP; j++) {
    int best = -1;
    uint32_t bv = 0;
    for (i = 0; i < DK; i++) {
      uint32_t a = uabs(x[base + i]);
      if (((used >> i) & 1u) == 0 && (best < 0 || a > bv)) { best = i; bv = a; }
    }
    used |= 1u << best;
    idx[j] = best;
    sg[j] = x[base + best] >= 0 ? 1 : -1;
  }
}

static void dn_mixer(int l) {  // per-head Shift-DeltaNet state update + readout into YY
  int h, i, j, c;
  for (h = 0; h < H; h++) {
    int ki[KTOP], ks[KTOP], qi[KTOP], qs[KTOP], di = 0, bj = 0, hb = h << 5;
    int32_t k1, k2;
    topk(KR, hb, ki, ks);
    topk(QR, hb, qi, qs);
    for (i = 0; i < NDTHR; i++) di += FA[h] >= DTHR[i];
    for (i = 0; i < NBTHR; i++) bj += FB[h] <= BTHR[i];
    k1 = DK1[di]; k2 = DK2[di];
    if (k1 > 0)
      for (i = 0; i < DK; i++)
        for (c = 0; c < DK; c++) {
          int32_t v = S[l][h][i][c];
          S[l][h][i][c] = v - rs(v, k1) - (k2 > 0 ? rs(v, k2) : 0);
        }
    for (c = 0; c < DK; c++) {
      int32_t acc = 0, err, dl, row[KTOP];
      for (j = 0; j < KTOP; j++) { row[j] = S[l][h][ki[j]][c]; acc += ks[j] > 0 ? row[j] : -row[j]; }
      err = VV[hb + c] - rs(acc, 3);  // ||k||^2 = 8 = 2^3
      dl = bj >= 5 ? 0 : rs(err, bj);
      for (j = 0; j < KTOP; j++) S[l][h][ki[j]][c] = row[j] + (ks[j] > 0 ? dl : -dl);
    }
    for (c = 0; c < DK; c++) {
      int32_t acc = 0;
      for (j = 0; j < KTOP; j++) { int32_t v = S[l][h][qi[j]][c]; acc += qs[j] > 0 ? v : -v; }
      YY[hb + c] = rs(acc, 3);
    }
  }
}

static void forward_token(int tok) {
  int l, i, j;
  uint32_t a0 = instret(), a1, b0;
  int eo = (tok << 7) + (tok << 6);  // tok * 192
  for (i = 0; i < D; i++) HID_[i] = EMB[eo + i];
  for (l = 0; l < NL; l++) {
    int mb = (l << 3) + l;  // l * 9 matrices
    norm(HID_, l << 1, HN);
    for (i = 0; i < D; i++) {  // half-channel 1-token shift: second half comes from the previous token
      if (i < (D >> 1)) XS[i] = HN[i];
      else { XS[i] = PREV[l][i]; PREV[l][i] = HN[i]; }
    }
    q8(XS, D);
    lin(mb + 0, QR); lin(mb + 1, KR); lin(mb + 2, VV); lin(mb + 3, FA); lin(mb + 4, FB); lin(mb + 5, GG);
    for (i = 0; i < D; i++) VV[i] = VV[i] > (2 << 16) ? (2 << 16) : (VV[i] < -(2 << 16) ? -(2 << 16) : VV[i]);
    b0 = instret();
    dn_mixer(l);
    ins_mix += (uint64_t)(instret() - b0);
    for (i = 0; i < D; i++) {  // pow2 output gate: 2^-j (j <= 3) or 0
      int g = 0;
      for (j = 0; j < NGTHR; j++) g += GG[i] <= GTHR[j];
      OO[i] = g <= 3 ? rs(YY[i], g) : 0;
    }
    q8(OO, D); lin(mb + 6, TMP);
    for (i = 0; i < D; i++) HID_[i] += TMP[i];
    norm(HID_, (l << 1) + 1, HN);
    q8(HN, D); lin(mb + 7, ZZ);
    for (i = 0; i < HID; i++) ZZ[i] = ZZ[i] > 0 ? ZZ[i] : 0;
    q8(ZZ, HID); lin(mb + 8, TMP);
    for (i = 0; i < D; i++) HID_[i] += TMP[i];
  }
  norm(HID_, NL << 1, HN);
  q8(HN, D); lin(NMAT - 1, LOG);
  a1 = instret();
  ins_tok += (uint64_t)(a1 - a0);
}

int main(void) {
  int sq, t, l, h, i, c, g = 0, to = 0;
  uint32_t bad_lh = 0, bad_sh = 0, bad_seq = 0, bad_l0 = 0, ntok = 0;
  uint64_t gh = FNV0;
  puts_("DN4 zero-multiply verify: NSEQ="); hex32(NSEQ); putc_('\n');
  for (sq = 0; sq < NSEQ; sq++) {
    uint64_t sh = FNV0;
    for (l = 0; l < NL; l++) {
      for (i = 0; i < D; i++) PREV[l][i] = 0;
      for (h = 0; h < H; h++) for (i = 0; i < DK; i++) for (c = 0; c < DK; c++) S[l][h][i][c] = 0;
    }
    for (t = 0; t < SEQ_T[sq]; t++, g++) {
      uint64_t lh = FNV0, hs[NL];
      forward_token(TOK[to + t]);
      for (i = 0; i < VOC; i++) lh = fnv(lh, (uint32_t)LOG[i]);
      if (sq == 0) {  // element-exact int32 logits of sequence 0
        int lo = (t << 8) + t;  // t * 257
        for (i = 0; i < VOC; i++) bad_l0 += (uint32_t)LOG[i] != GL_LOGIT0[lo + i];
      }
      for (l = 0; l < NL; l++) {
        uint64_t x = FNV0;
        for (h = 0; h < H; h++) for (i = 0; i < DK; i++) for (c = 0; c < DK; c++) x = fnv(x, (uint32_t)S[l][h][i][c]);
        hs[l] = x;
      }
      bad_lh += ((uint32_t)lh != GL_LH[g << 1]) | ((uint32_t)(lh >> 32) != GL_LH[(g << 1) + 1]);
      for (l = 0; l < NL; l++) {
        int k = (((g << 2) + l) << 1);
        bad_sh += ((uint32_t)hs[l] != GL_SH[k]) | ((uint32_t)(hs[l] >> 32) != GL_SH[k + 1]);
      }
      gh = fnv(fnv(gh, (uint32_t)lh), (uint32_t)(lh >> 32));
      sh = fnv(fnv(sh, (uint32_t)lh), (uint32_t)(lh >> 32));
      for (l = 0; l < NL; l++) {
        gh = fnv(fnv(gh, (uint32_t)hs[l]), (uint32_t)(hs[l] >> 32));
        sh = fnv(fnv(sh, (uint32_t)hs[l]), (uint32_t)(hs[l] >> 32));
      }
      ntok++;
    }
    bad_seq += ((uint32_t)sh != GL_SEQ[sq << 1]) | ((uint32_t)(sh >> 32) != GL_SEQ[(sq << 1) + 1]);
    to += SEQ_T[sq];
    puts_("seq "); hex32((uint32_t)sq); puts_(" fnv64="); hex64(sh); putc_('\n');
  }
  kv("tokens", ntok);
  kv("logit_hash_mismatch_tokens", bad_lh);
  kv("state_hash_mismatch_token_layers", bad_sh);
  kv("seq_hash_mismatch", bad_seq);
  kv("seq0_logit_element_mismatch", bad_l0);
  puts_("global_fnv64="); hex64(gh); putc_('\n');
  puts_("golden_fnv64="); hex32(GL_ALL_HI); hex32(GL_ALL_LO); putc_('\n');
  puts_("instret_total_forward="); hex64(ins_tok); putc_('\n');
  puts_("instret_dn_mixer_state="); hex64(ins_mix); putc_('\n');
  {
    uint32_t fail = bad_lh | bad_sh | bad_seq | bad_l0 | ((uint32_t)gh != GL_ALL_LO) | ((uint32_t)(gh >> 32) != GL_ALL_HI);
    puts_(fail ? "RESULT FAIL\n" : "RESULT PASS\n");
#ifdef BAREMETAL
    exit_(fail ? 1 : 0);
#endif
    return fail ? 1 : 0;
  }
}

#ifdef BAREMETAL
__attribute__((naked, section(".text.start"))) void _start(void) {
  __asm__ volatile("la sp, _stack_top\n"
                   "la t0, _bss_start\n la t1, _bss_end\n"
                   "1: bgeu t0, t1, 2f\n sw zero, 0(t0)\n addi t0, t0, 4\n j 1b\n"
                   "2: call main\n 3: j 3b\n");
}
#endif
