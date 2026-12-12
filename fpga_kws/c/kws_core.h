// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 XRAC-I8-KWS integer core: interpreter of the exported microprogram (build/kws_model.h), the same program the
// RTL core (rtl/xrac_kws_core.sv) executes. Semantics == fpga_kws/xrac_kws_int.py int_forward (numpy, structural):
//   MV    8-lane ternary matvec over packed 2-bit SPRAM words, csd scale (e1+sh, s, e2+sh), bias, write/add/relu
//   NORM  fixA L1 shift-norm (sum|x| >> DSH, floor_log2, per-channel CSD gain, x0.75 half step)
//   Q8    per-frame pow2 int8 quantiser (shift = #{i < 25 : amax > 127 << i}, rounding shift, clip +-127)
//   REC   fixR shift-leak recurrence + pow2 output gate (o overwrites g), traces hs
//   POOL  pooled[k] += logit[k], traces (logit, pooled)
// Only +, -, shifts, compares, selects, table reads. Ranges certified < 2^30 in xrac_kws_int.py (range_peaks).
#ifndef KWS_CORE_H
#define KWS_CORE_H
#include <stdint.h>
#include "kws_model.h"

typedef struct {
  int32_t D[1024];
  int8_t xq[256];
  int32_t qsh;
} kws_core;

typedef void (*kws_emit_fn)(int32_t w, void *ctx);

static void core_clear(kws_core *c) {
  for (int i = 0; i < 1024; i++) c->D[i] = 0;
  c->qsh = 0;
}

static inline int32_t k_rsh(int32_t x, int32_t k) {  // round-half-up; |x| < 2^30 certified so k >= 31 -> 0
  if (k <= 0) return x;
  if (k >= 31) return 0;
  return (x + (1 << (k - 1))) >> k;
}

static inline int32_t k_shift(int32_t x, int32_t s) {  // x * 2^s
  if (s >= 0) return s >= 32 ? 0 : (int32_t)((uint32_t)x << s);
  return k_rsh(x, -s);
}

static inline int32_t k_csd(int32_t x, int32_t a, int32_t sc, int32_t b) {  // sc: 1 -> +, 2 -> -, 0 -> none
  int32_t t1 = k_shift(x, a), t2 = k_shift(x, b);
  return t1 + (sc == 1 ? t2 : (sc == 2 ? -t2 : 0));
}

// 1, read through volatile: keeps "s + (s << 1)" a shift-add (LLVM would otherwise fold it into an i32.mul by 3)
static volatile uint32_t k_one = 1u;

static inline int32_t sext6(uint32_t v) { return (v & 32u) ? (int32_t)v - 64 : (int32_t)v; }

static void op_mv(kws_core *c, const kws_ins *p, const int8_t *feat) {
  uint32_t wp = (uint32_t)p->wbase;
  int32_t sc = p->s > 0 ? 1 : (p->s < 0 ? 2 : 0);
  int32_t sh = p->shfix ? 12 : c->qsh;
  int32_t o0 = 0;
  for (int ob = 0; ob < p->nob; ob++, o0 += 8) {
    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < p->nin; i++) {
      int32_t x = p->xsrc ? feat[i] : c->xq[i];
      uint32_t w = kws_img[wp++];
      for (int l = 0; l < 8; l++) {
        uint32_t code = (w >> (l + l)) & 3u;
        acc[l] += code == 1u ? x : (code == 2u ? -x : 0);
      }
    }
    for (int l = 0; l < 8; l++) {
      int32_t o = o0 + l;
      if (o >= p->nout) break;
      int32_t y = k_csd(acc[l], p->e1 + sh, sc, p->e2 + sh);
      if (p->bbase != 0xFFFF) {
        uint32_t ba = (uint32_t)p->bbase + (uint32_t)(o + o);
        y += (int32_t)((uint32_t)kws_img[ba] | ((uint32_t)kws_img[ba + 1] << 16));
      }
      int32_t *dst = &c->D[p->dst + o];
      if (p->mode == 1) *dst += y;
      else if (p->mode == 2) *dst = y < 0 ? 0 : y;
      else *dst = y;
    }
  }
}

static void op_norm(kws_core *c, const kws_ins *p) {
  uint32_t sum = 0;
  for (int i = 0; i < p->n; i++) { int32_t v = c->D[p->src + i]; sum += (uint32_t)(v < 0 ? -v : v); }
  uint32_t s = sum >> KWS_DSH;
  if (s == 0) s = 1;
  int32_t fl = 0;
  for (int i = 1; i < 32; i++) if (s >= (1u << i)) fl = i;
  int32_t e = fl - 16;
  int big = (s + (s << k_one)) >= (1u << (fl + 2));
  for (int i = 0; i < p->n; i++) {
    uint32_t g = kws_img[p->gbase + i];
    int32_t y = k_csd(c->D[p->src + i], sext6(g >> 10) - e, (int32_t)((g >> 8) & 3u), sext6(g & 63u) - e);
    c->D[p->dst + i] = big ? y - k_rsh(y, 2) : y;
  }
}

static void op_q8(kws_core *c, const kws_ins *p) {
  uint32_t amax = 0;
  for (int i = 0; i < p->n; i++) { int32_t v = c->D[p->src + i]; uint32_t a = (uint32_t)(v < 0 ? -v : v); if (a > amax) amax = a; }
  int32_t sh = 0;
  for (int i = 0; i < 25; i++) if (amax > (127u << i)) sh = i + 1;
  c->qsh = sh;
  for (int i = 0; i < p->n; i++) {
    int32_t v = k_rsh(c->D[p->src + i], sh);
    c->xq[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
  }
}

static void op_rec(kws_core *c, const kws_ins *p, kws_emit_fn emit, void *ctx) {
  for (int i = 0; i < p->n; i++) {
    int32_t f = c->D[p->f + i], cc = c->D[p->c + i], g = c->D[p->g + i], hs = c->D[p->hs + i];
    int32_t u = cc > (2 << 16) ? (2 << 16) : (cc < -(2 << 16) ? -(2 << 16) : cc);
    int kk = 0;
    for (int t = 0; t < 15; t++) kk += f >= kws_kthr[t];
    int32_t dd = u - hs;
    hs = hs + k_rsh(dd, kws_rk1[kk]) + (kws_rk2[kk] > 0 ? k_rsh(dd, kws_rk2[kk]) : 0);
    c->D[p->hs + i] = hs;
    emit(hs, ctx);
    int j = 0;
    for (int t = 0; t < 4; t++) j += g <= kws_gthr[t];
    c->D[p->g + i] = j <= 3 ? k_rsh(hs, j) : 0;
  }
}

static void op_pool(kws_core *c, const kws_ins *p, kws_emit_fn emit, void *ctx) {
  for (int k = 0; k < p->n; k++) {
    int32_t lg = c->D[p->src + k];
    int32_t pv = c->D[p->dst + k] + lg;
    c->D[p->dst + k] = pv;
    emit(lg, ctx);
    emit(pv, ctx);
  }
}

static void core_frame(kws_core *c, const int8_t *feat, kws_emit_fn emit, void *ctx) {
  for (int pc = 0; pc < KWS_NPROG; pc++) {
    const kws_ins *p = &kws_prog[pc];
    switch (p->op) {
      case 1: op_mv(c, p, feat); break;
      case 2: op_norm(c, p); break;
      case 3: op_q8(c, p); break;
      case 4: op_rec(c, p, emit, ctx); break;
      case 5: op_pool(c, p, emit, ctx); break;
      default: return;
    }
  }
}
#endif
