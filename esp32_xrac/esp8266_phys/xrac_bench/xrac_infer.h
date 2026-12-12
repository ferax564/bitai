/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * ESP8266EX Flash-XIP-safe (PROGMEM aligned-32b) copy of esp32_xrac/xrac_infer.h.
 * Identical bit-exact arithmetic (+, -, <<, >>, &, compares, selects; 0 float, 0 mul).
 */
#ifndef XRAC_INFER_ESP8266_H
#define XRAC_INFER_ESP8266_H

#include <stdint.h>
#include <pgmspace.h>
#include "xrac_tables.h"

#ifndef XRAC_RODATA
#define XRAC_RODATA const PROGMEM __attribute__((aligned(4)))
#endif
#ifndef XRAC_MAX_D
#define XRAC_MAX_D 128
#endif
#ifndef XRAC_MAX_HID
#define XRAC_MAX_HID 256
#endif
#ifndef XRAC_MAX_LAYERS
#define XRAC_MAX_LAYERS 3
#endif
#ifndef XRAC_MAX_VOCAB
#define XRAC_MAX_VOCAB 128
#endif

#define XRAC_KERNEL_BRANCH 0
#define XRAC_KERNEL_LUT16 1
#define XRAC_KERNEL_LUT81 2
#ifndef XRAC_KERNEL
#define XRAC_KERNEL XRAC_KERNEL_LUT81
#endif
#if XRAC_KERNEL == XRAC_KERNEL_LUT81
#define XRAC_LUT_N 81
#elif XRAC_KERNEL == XRAC_KERNEL_LUT16
#define XRAC_LUT_N 16
#elif XRAC_KERNEL == XRAC_KERNEL_BRANCH
#define XRAC_LUT_N 0
#endif
#define XRAC_LUT_G (XRAC_MAX_D / 4)
#define XRAC_LUT_WORDS (XRAC_LUT_N ? XRAC_LUT_N * XRAC_LUT_G : 1)
#define XRAC_FRAC 16
#define XRAC_TWO (2 << XRAC_FRAC)

typedef struct {
  const uint8_t *w;
  const int32_t *b;
  uint16_t in, out;
  int8_t e1, s, e2;
} xrac_lin_t;

typedef struct {
  const int8_t *e1, *s, *e2;
} xrac_norm_t;

typedef struct {
  xrac_norm_t n1, n2;
  xrac_lin_t wf, wc, wg, wo, w1, w2;
} xrac_block_t;

typedef struct {
  uint16_t d, hid, vocab, n_layers;
  uint8_t log2d;
  const int32_t *emb;
  const uint32_t *emb_off;
  const xrac_block_t *blocks;
  xrac_norm_t nf;
  xrac_lin_t head;
} xrac_model_t;

typedef struct {
  int32_t h[XRAC_MAX_LAYERS][XRAC_MAX_D];
  int32_t x[XRAC_MAX_D], xn[XRAC_MAX_D], f[XRAC_MAX_D], c[XRAC_MAX_D], g[XRAC_MAX_D];
  int32_t hb[XRAC_MAX_HID];
  int32_t logits[XRAC_MAX_VOCAB];
  uint32_t lut[XRAC_LUT_WORDS];
} xrac_state_t;

#define XR_HIDE(v) __asm__("" : "+r"(v))

static inline int32_t xr_rsh(int32_t x, int k) {
  return k > 0 ? (int32_t)((uint32_t)x + (1u << (k - 1))) >> k : x;
}
static inline int32_t xr_sh(int32_t x, int s) {
  return s >= 0 ? (int32_t)((uint32_t)x << s) : xr_rsh(x, -s);
}
static inline int32_t xr_csd(int32_t x, int e1, int s, int e2) {
  int32_t y = xr_sh(x, e1);
  if (s > 0) y = (int32_t)((uint32_t)y + (uint32_t)xr_sh(x, e2));
  else if (s < 0) y = (int32_t)((uint32_t)y - (uint32_t)xr_sh(x, e2));
  return y;
}
static inline int xr_flog2(uint32_t s) {
  int r = 0;
  if (s >= 0x10000u) { s >>= 16; r += 16; }
  if (s >= 0x100u) { s >>= 8; r += 8; }
  if (s >= 0x10u) { s >>= 4; r += 4; }
  if (s >= 0x4u) { s >>= 2; r += 2; }
  if (s >= 0x2u) { r += 1; }
  return r;
}
static inline int32_t xr_out(const xrac_lin_t *L, uint32_t acc, int o) {
  int32_t v = xr_csd((int32_t)acc, L->e1, L->s, L->e2);
  return L->b ? (int32_t)((uint32_t)v + (uint32_t)pgm_read_dword(&L->b[o])) : v;
}

#if XRAC_KERNEL == XRAC_KERNEL_LUT81
static inline void xr_tri(uint32_t *p, const int n, const uint32_t a) {
  for (int i = 0; i < n; i++) {
    const uint32_t t = p[i];
    p[i] = t - a; p[i + n] = t; p[i + n + n] = t + a;
  }
}
IRAM_ATTR __attribute__((noinline))
static void xr_build_lut81(const int32_t *x, uint32_t *lut, int n4) {
  for (; n4 > 0; n4--, x += 4, lut += 81) {
    lut[0] = -(uint32_t)x[0]; lut[1] = 0; lut[2] = (uint32_t)x[0];
    xr_tri(lut, 3, (uint32_t)x[1]);
    xr_tri(lut, 9, (uint32_t)x[2]);
    xr_tri(lut, 27, (uint32_t)x[3]);
  }
}
#define xr_build_lut xr_build_lut81
#elif XRAC_KERNEL == XRAC_KERNEL_LUT16
__attribute__((noinline))
static void xr_build_lut16(const int32_t *x, uint32_t *lut, int n4) {
  for (; n4 > 0; n4--, x += 4, lut += 16) {
    const uint32_t a0 = (uint32_t)x[0], a1 = (uint32_t)x[1], a2 = (uint32_t)x[2], a3 = (uint32_t)x[3];
    const uint32_t s01 = a0 + a1, s02 = a0 + a2, s12 = a1 + a2, s012 = s01 + a2;
    lut[0] = 0; lut[1] = a0; lut[2] = a1; lut[3] = s01;
    lut[4] = a2; lut[5] = s02; lut[6] = s12; lut[7] = s012;
    lut[8] = a3; lut[9] = a0 + a3; lut[10] = a1 + a3; lut[11] = s01 + a3;
    lut[12] = a2 + a3; lut[13] = s02 + a3; lut[14] = s12 + a3; lut[15] = s012 + a3;
  }
}
#define xr_build_lut xr_build_lut16
#endif

IRAM_ATTR __attribute__((noinline))
static void xr_lin(const xrac_lin_t *L, const int32_t *x, int32_t *y, uint32_t *lut, int reuse) {
  const int n4 = L->in >> 2, out = L->out;
  for (int j0 = 0, rem = n4; rem > 0; j0 += XRAC_LUT_G, rem -= XRAC_LUT_G) {
    XR_HIDE(rem);
    const int nj = rem < XRAC_LUT_G ? rem : XRAC_LUT_G;
    const uint8_t *wr = L->w + j0;
    if (!(reuse && n4 <= XRAC_LUT_G)) xr_build_lut(x + (j0 << 2), lut, nj);
    for (int o = 0; o < out; o++, wr += n4) {
      /* 32-bit aligned Flash XIP word loads (L->in % 16 == 0 -> wr is 4-byte aligned) */
      const uint32_t *w32 = (const uint32_t *)wr;
      const uint32_t *const we32 = (const uint32_t *)(wr + nj);
      const uint32_t *lp = lut;
      uint32_t acc = j0 ? (uint32_t)y[o] : 0u;
#if XRAC_KERNEL == XRAC_KERNEL_LUT81
      for (; w32 != we32; w32++, lp += 4 * 81) {
        const uint32_t w4 = *w32;
        acc += lp[w4 & 0xFFu] + lp[81 + ((w4 >> 8) & 0xFFu)]
             + lp[162 + ((w4 >> 16) & 0xFFu)] + lp[243 + (w4 >> 24)];
      }
#else
      for (; w32 != we32; w32++, lp += 4 * 16) {
        const uint32_t w4 = *w32;
        const uint32_t b0 = w4 & 0xFFu, b1 = (w4 >> 8) & 0xFFu, b2 = (w4 >> 16) & 0xFFu, b3 = w4 >> 24;
        acc += lp[b0 & 15u] - lp[b0 >> 4] + lp[16 + (b1 & 15u)] - lp[16 + (b1 >> 4)]
             + lp[32 + (b2 & 15u)] - lp[32 + (b2 >> 4)] + lp[48 + (b3 & 15u)] - lp[48 + (b3 >> 4)];
      }
#endif
      y[o] = (int32_t)acc;
    }
  }
  for (int o = 0; o < out; o++) y[o] = xr_out(L, (uint32_t)y[o], o);
}

__attribute__((noinline))
static void xr_norm(const xrac_norm_t *N, const int32_t *x, int32_t *y, int d, int log2d) {
  uint32_t s = 0, s2;
  for (int i = 0; i < d; i++) s += (uint32_t)(x[i] < 0 ? -x[i] : x[i]);
  s >>= log2d;
  if (s == 0) s = 1;
  int fl = xr_flog2(s);
  int e = fl - XRAC_FRAC;
  s2 = s << 1;
  XR_HIDE(s2);
  int big = (s + s2) >= (1u << (fl + 2));
  for (int i = 0; i < d; i++) {
    int8_t e1 = (int8_t)pgm_read_byte(&N->e1[i]);
    int8_t sg = (int8_t)pgm_read_byte(&N->s[i]);
    int8_t e2 = (int8_t)pgm_read_byte(&N->e2[i]);
    int32_t v = xr_csd(x[i], e1 - e, sg, e2 - e);
    y[i] = big ? v - xr_rsh(v, 2) : v;
  }
}

static inline void xrac_reset(const xrac_model_t *M, xrac_state_t *S) {
  for (int l = 0; l < M->n_layers; l++)
    for (int i = 0; i < M->d; i++) S->h[l][i] = 0;
}

__attribute__((noinline))
static int xrac_step(const xrac_model_t *M, xrac_state_t *S, int tok) {
  const int d = M->d, lg = M->log2d;
  const xrac_block_t *B = M->blocks;
  int32_t *x = S->x, *xn = S->xn, *f = S->f, *c = S->c, *g = S->g, *hb = S->hb;
  int32_t *hl = S->h[0];
  uint32_t *lut = S->lut;
  const uint32_t off = pgm_read_dword(&M->emb_off[tok]);
  const int32_t *e = M->emb + off;
  for (int i = 0; i < d; i++) x[i] = (int32_t)pgm_read_dword(&e[i]);
  for (int l = 0; l < M->n_layers; l++, B++, hl += XRAC_MAX_D) {
    xr_norm(&B->n1, x, xn, d, lg);
    xr_lin(&B->wf, xn, f, lut, 0);
    xr_lin(&B->wc, xn, c, lut, 1);
    xr_lin(&B->wg, xn, g, lut, 1);
    for (int i = 0; i < d; i++) {
      int32_t u = c[i], dd, hh;
      int k = 0, j = 0;
      const int32_t fi = f[i], gi = g[i];
      if (u > XRAC_TWO) u = XRAC_TWO;
      if (u < -XRAC_TWO) u = -XRAC_TWO;
      while (k < 15 && fi >= XRAC_REC_THR[k]) k++;
      dd = u - hl[i];
      hh = hl[i] + xr_rsh(dd, XRAC_REC_K1[k]);
      if (XRAC_REC_K2[k]) hh += xr_rsh(dd, XRAC_REC_K2[k]);
      hl[i] = hh;
      while (j < 4 && gi <= XRAC_GATE_THR[j]) j++;
      c[i] = j <= 3 ? xr_rsh(hh, j) : 0;
    }
    xr_lin(&B->wo, c, f, lut, 0);
    for (int i = 0; i < d; i++) x[i] += f[i];
    xr_norm(&B->n2, x, xn, d, lg);
    xr_lin(&B->w1, xn, hb, lut, 0);
    for (int i = 0; i < M->hid; i++) if (hb[i] < 0) hb[i] = 0;
    xr_lin(&B->w2, hb, f, lut, 0);
    for (int i = 0; i < d; i++) x[i] += f[i];
  }
  xr_norm(&M->nf, x, xn, d, lg);
  xr_lin(&M->head, xn, S->logits, lut, 0);
  int best = 0;
  for (int i = 1; i < M->vocab; i++) if (S->logits[i] > S->logits[best]) best = i;
  return best;
}

#endif /* XRAC_INFER_ESP8266_H */
