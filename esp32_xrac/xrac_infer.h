/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * xrac_infer.h -- single-header, zero-dependency, zero-float, zero-multiply XRAC inference engine.
 *
 * Bit-exact C99 port of int_forward() in tools/bench_r5_m3_ablation.py for the XRAC arm
 * (F111 + fixR + fixA + fixC):
 *   fixA  L1 shift-norm: s = sum|x| >> ceil(log2 d), floor(log2 s) by compares, x0.75 = y - (y >> 2)
 *         half-step, 2-term CSD per-channel gain (2^e1 +- 2^e2)
 *   fixC  2-term CSD projection scale on packed 2-bit ternary weights (acc >> e1) +- (acc >> e2)
 *   fixR  16-level half-octave complementary shift-leak h += ((u-h) >> k1) [+ ((u-h) >> k2)]
 *   pow2 output gate (h >> j or 0), u = clip(c, -2, 2) in Q16, ReLU MLP.
 *
 * Arithmetic in the step: +, -, <<, >>, &, compares, selects. No *, /, %, float, double.
 * Weights: 4 trits/byte (in/4 bytes per row) in one of three encodings, chosen at compile time by XRAC_KERNEL:
 *   XRAC_KERNEL_BRANCH (0) 2-bit codes, 00 = 0, 01 = +1, 10 = -1, trit j in bits 2j..2j+1; switch loop (reference)
 *   XRAC_KERNEL_LUT16  (1) two bitplanes: low nibble bit j = (w[j] == +1), high nibble bit j = (w[j] == -1);
 *                          16 subset sums per 4 activations, acc += T[pos] - T[neg]   (+16 words SRAM per 4 inputs)
 *   XRAC_KERNEL_LUT81  (2) base 3: byte = (w0+1) + 3(w1+1) + 9(w2+1) + 27(w3+1) in 0..80; 81 signed sums per
 *                          4 activations, acc += T[byte]                               (+81 words SRAM per 4 inputs)
 * LUT kernels are bit-exact with BRANCH: acc is a wrapping uint32 and modular addition is associative. Tables are
 * built with adds/subs only, once per input vector (shared by wf/wc/wg), tiled to XRAC_MAX_D inputs (w2 in 2 tiles).
 * Right shifts of negative int32 are arithmetic (GCC/Clang guarantee; matches numpy right_shift).
 * State is O(1): h[layers][d] + ping-pong buffers, no KV cache.
 */
#ifndef XRAC_INFER_H
#define XRAC_INFER_H

#include <stdint.h>
#include "xrac_tables.h" /* XRAC_REC_THR[15], XRAC_REC_K1/K2[16], XRAC_GATE_THR[4] (generated, Q16) */

/* storage qualifier of generated weight arrays: const = flash/rodata; define empty to copy them into SRAM */
#ifndef XRAC_RODATA
#define XRAC_RODATA const
#endif
#ifndef XRAC_MAX_D
#define XRAC_MAX_D 192
#endif
#ifndef XRAC_MAX_HID
#define XRAC_MAX_HID 384
#endif
#ifndef XRAC_MAX_LAYERS
#define XRAC_MAX_LAYERS 4
#endif
#ifndef XRAC_MAX_VOCAB
#define XRAC_MAX_VOCAB 256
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
#else
#error "XRAC_KERNEL must be 0 (BRANCH), 1 (LUT16) or 2 (LUT81)"
#endif
#define XRAC_LUT_G (XRAC_MAX_D / 4) /* 4-input groups per table tile */
#if XRAC_LUT_N && (XRAC_MAX_D % 16)
#error "LUT kernels need XRAC_MAX_D % 16 == 0 (and every layer input width % 16 == 0, checked by the exporter)"
#endif
#define XRAC_LUT_WORDS (XRAC_LUT_N ? XRAC_LUT_N * XRAC_LUT_G : 1)

#define XRAC_FRAC 16
#define XRAC_TWO (2 << XRAC_FRAC)

typedef struct {
  const uint8_t *w;  /* out rows of in/4 bytes */
  const int32_t *b;  /* Q16 bias or 0 */
  uint16_t in, out;
  int8_t e1, s, e2;  /* output scale 2^e1 + s 2^e2 */
} xrac_lin_t;

typedef struct {
  const int8_t *e1, *s, *e2; /* per-channel CSD gain */
} xrac_norm_t;

typedef struct {
  xrac_norm_t n1, n2;
  xrac_lin_t wf, wc, wg, wo, w1, w2;
} xrac_block_t;

typedef struct {
  uint16_t d, hid, vocab, n_layers;
  uint8_t log2d;             /* ceil(log2 d) */
  const int32_t *emb;        /* Q16 rows for the tokens the model can be fed */
  const uint32_t *emb_off;   /* token -> int32 offset of its row in emb (precomputed, no index multiply) */
  const xrac_block_t *blocks;
  xrac_norm_t nf;
  xrac_lin_t head;
} xrac_model_t;

typedef struct {
  int32_t h[XRAC_MAX_LAYERS][XRAC_MAX_D]; /* recurrent state: the only thing carried between tokens */
  int32_t x[XRAC_MAX_D], xn[XRAC_MAX_D], f[XRAC_MAX_D], c[XRAC_MAX_D], g[XRAC_MAX_D];
  int32_t hb[XRAC_MAX_HID];
  int32_t logits[XRAC_MAX_VOCAB];
  uint32_t lut[XRAC_LUT_WORDS]; /* activation sum tables (LUT kernels only) */
} xrac_state_t;

/* compiler-only value barrier (emits no instruction): stops shift-add patterns being rewritten as multiplies */
#if defined(__GNUC__)
#define XR_HIDE(v) __asm__("" : "+r"(v))
#else
#define XR_HIDE(v) ((void)0)
#endif

/* round-half-up arithmetic shift, k >= 0 (IntOps.rshift) */
static inline int32_t xr_rsh(int32_t x, int k) {
  return k > 0 ? (int32_t)((uint32_t)x + (1u << (k - 1))) >> k : x;
}

/* x * 2^s for either sign of s (IntOps.shift) */
static inline int32_t xr_sh(int32_t x, int s) {
  return s >= 0 ? (int32_t)((uint32_t)x << s) : xr_rsh(x, -s);
}

/* x * (2^e1 + s 2^e2), s in {-1,0,1} (IntOps.csd) */
static inline int32_t xr_csd(int32_t x, int e1, int s, int e2) {
  int32_t y = xr_sh(x, e1);
  if (s > 0) y = (int32_t)((uint32_t)y + (uint32_t)xr_sh(x, e2));
  else if (s < 0) y = (int32_t)((uint32_t)y - (uint32_t)xr_sh(x, e2));
  return y;
}

/* floor(log2 s) for s >= 1 by compares (no clz: rv32ic has no Zbb, __builtin_clz would call libgcc) */
static inline int xr_flog2(uint32_t s) {
  int r = 0;
  if (s >= 0x10000u) { s >>= 16; r += 16; }
  if (s >= 0x100u) { s >>= 8; r += 8; }
  if (s >= 0x10u) { s >>= 4; r += 4; }
  if (s >= 0x4u) { s >>= 2; r += 2; }
  if (s >= 0x2u) { r += 1; }
  return r;
}

/* acc -> CSD scale + bias (shared epilogue) */
static inline int32_t xr_out(const xrac_lin_t *L, uint32_t acc, int o) {
  int32_t v = xr_csd((int32_t)acc, L->e1, L->s, L->e2);
  return L->b ? (int32_t)((uint32_t)v + (uint32_t)L->b[o]) : v;
}

#if XRAC_KERNEL == XRAC_KERNEL_BRANCH
/* y = ternary(x) scaled by CSD, + bias. uint32 accumulator: modular sum is exact when the result fits int32. */
static void xr_lin(const xrac_lin_t *L, const int32_t *x, int32_t *y, uint32_t *lut, int reuse) {
  const uint8_t *w = L->w;
  const int n4 = L->in >> 2;
  int o, j;
  (void)lut; (void)reuse;
  for (o = 0; o < L->out; o++) {
    uint32_t acc = 0;
    const int32_t *xp = x;
    for (j = 0; j < n4; j++, xp += 4) {
      uint32_t t = *w++;
      if (t == 0) continue;
      switch (t & 3u) { case 1: acc += (uint32_t)xp[0]; break; case 2: acc -= (uint32_t)xp[0]; break; default: break; }
      switch ((t >> 2) & 3u) { case 1: acc += (uint32_t)xp[1]; break; case 2: acc -= (uint32_t)xp[1]; break; default: break; }
      switch ((t >> 4) & 3u) { case 1: acc += (uint32_t)xp[2]; break; case 2: acc -= (uint32_t)xp[2]; break; default: break; }
      switch (t >> 6) { case 1: acc += (uint32_t)xp[3]; break; case 2: acc -= (uint32_t)xp[3]; break; default: break; }
    }
    y[o] = xr_out(L, acc, o);
  }
}
#else

/* (lp + b)[k] with k in lw's 12-bit immediate. GCC otherwise folds k into the index ((b + k) << 2: one extra addi
 * per load); the empty asm (no instruction emitted) hides the pointer so the offset stays in the load. */
#if defined(__riscv) && defined(__GNUC__)
#define XR_OPAQUE(p) __asm__("" : "+r"(p))
#else
#define XR_OPAQUE(p) ((void)0)
#endif
static inline uint32_t xr_ld(const uint32_t *lp, uint32_t b, const int k) {
  const uint32_t *p = lp + b;
  XR_OPAQUE(p);
  return p[k];
}

#if XRAC_KERNEL == XRAC_KERNEL_LUT16
/* per 4 inputs: T[m] = sum of x[j] for bits j set in m (11 adds, 0 multiplies) */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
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
#else
/* {T - a, T, T + a} at offsets 0, n, 2n: extends a 3^k-entry signed-sum table by one activation (fully unrolled) */
static inline void xr_tri(uint32_t *p, const int n, const uint32_t a) {
  int i;
#if defined(__clang__)
#pragma unroll
#elif defined(__GNUC__)
#pragma GCC unroll 27
#endif
  for (i = 0; i < n; i++) {
    const uint32_t t = p[i];
    p[i] = t - a; p[i + n] = t; p[i + n + n] = t + a;
  }
}
/* per 4 inputs: T[(t0+1) + 3(t1+1) + 9(t2+1) + 27(t3+1)] = sum t_j x[j], t in {-1,0,1}: 3 -> 9 -> 27 -> 81 entries,
 * 80 adds/subs, 0 multiplies, straight-line */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static void xr_build_lut81(const int32_t *x, uint32_t *lut, int n4) {
  for (; n4 > 0; n4--, x += 4, lut += 81) {
    lut[0] = -(uint32_t)x[0]; lut[1] = 0; lut[2] = (uint32_t)x[0];
    xr_tri(lut, 3, (uint32_t)x[1]);
    xr_tri(lut, 9, (uint32_t)x[2]);
    xr_tri(lut, 27, (uint32_t)x[3]);
  }
}
#define xr_build_lut xr_build_lut81
#endif

/* y = ternary(x) via activation-sum tables. Inputs are processed in tiles of XRAC_LUT_G groups (one table each);
 * partial sums of later tiles are carried in y as raw uint32. reuse = table already holds x (single-tile only).
 * Requires L->in % 16 == 0: no tail loops, so no compiler-computed end pointers (gcc -Os on rv32imc would use mul). */
static void xr_lin(const xrac_lin_t *L, const int32_t *x, int32_t *y, uint32_t *lut, int reuse) {
  const int n4 = L->in >> 2, out = L->out;
  int j0, o, rem;
  for (j0 = 0, rem = n4; rem > 0; j0 += XRAC_LUT_G, rem -= XRAC_LUT_G) {
    int nj;
    XR_HIDE(rem); /* keeps gcc -Os/rv32imc from rewriting the tile counter as tile_index * -G (a mul) */
    nj = rem < XRAC_LUT_G ? rem : XRAC_LUT_G;
    const uint8_t *wr = L->w + j0;
    if (!(reuse && n4 <= XRAC_LUT_G)) xr_build_lut(x + (j0 << 2), lut, nj);
    for (o = 0; o < out; o++, wr += n4) {
      const uint8_t *w = wr, *const we = wr + nj; /* nj % 4 == 0: no tail loop */
      const uint32_t *lp = lut;
      uint32_t acc = j0 ? (uint32_t)y[o] : 0u;
#if XRAC_KERNEL == XRAC_KERNEL_LUT81
      for (; w != we; w += 4, lp += 4 * 81) /* lbu, slli, add, lw, add per byte */
        acc += lp[w[0]] + xr_ld(lp, w[1], 81) + xr_ld(lp, w[2], 162) + xr_ld(lp, w[3], 243);
#else
      for (; w != we; w += 4, lp += 4 * 16) {
        const uint32_t b0 = w[0], b1 = w[1], b2 = w[2], b3 = w[3];
        acc += lp[b0 & 15u] - lp[b0 >> 4] + xr_ld(lp, b1 & 15u, 16) - xr_ld(lp, b1 >> 4, 16)
             + xr_ld(lp, b2 & 15u, 32) - xr_ld(lp, b2 >> 4, 32) + xr_ld(lp, b3 & 15u, 48) - xr_ld(lp, b3 >> 4, 48);
      }
#endif
      y[o] = (int32_t)acc;
    }
  }
  for (o = 0; o < out; o++) y[o] = xr_out(L, (uint32_t)y[o], o);
}
#endif

/* fixA CSD half-step L1 shift-norm (IntOps.norm with fixA) */
static void xr_norm(const xrac_norm_t *N, const int32_t *x, int32_t *y, int d, int log2d) {
  uint32_t s = 0, s2;
  int i, fl, e, big;
  for (i = 0; i < d; i++) s += (uint32_t)(x[i] < 0 ? -x[i] : x[i]);
  s >>= log2d;
  if (s == 0) s = 1;
  fl = xr_flog2(s);
  e = fl - XRAC_FRAC;
  s2 = s << 1;
  XR_HIDE(s2); /* LLVM (e.g. the wasm32 build) would otherwise canonicalize s + (s << 1) into a multiply by 3 */
  big = (s + s2) >= (1u << (fl + 2)); /* 3s >= 4 * 2^floor(log2 s)  <=>  s / 2^fl >= 4/3 */
  for (i = 0; i < d; i++) {
    int32_t v = xr_csd(x[i], N->e1[i] - e, N->s[i], N->e2[i] - e);
    y[i] = big ? v - xr_rsh(v, 2) : v;
  }
}

static inline void xrac_reset(const xrac_model_t *M, xrac_state_t *S) {
  int l, i;
  for (l = 0; l < M->n_layers; l++)
    for (i = 0; i < M->d; i++) S->h[l][i] = 0;
}

/* One token in, vocab Q16 logits out (S->logits). Returns greedy argmax (first max, like numpy). */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static int xrac_step(const xrac_model_t *M, xrac_state_t *S, int tok) {
  const int d = M->d, lg = M->log2d;
  const xrac_block_t *B = M->blocks;
  int32_t *x = S->x, *xn = S->xn, *f = S->f, *c = S->c, *g = S->g, *hb = S->hb;
  int32_t *hl = S->h[0];
  uint32_t *lut = S->lut;
  int l, i, best;
  {
    const int32_t *e = M->emb + M->emb_off[tok];
    for (i = 0; i < d; i++) x[i] = e[i];
  }
  for (l = 0; l < M->n_layers; l++, B++, hl += XRAC_MAX_D) {
    xr_norm(&B->n1, x, xn, d, lg);
    xr_lin(&B->wf, xn, f, lut, 0);
    xr_lin(&B->wc, xn, c, lut, 1); /* same xn: table reused */
    xr_lin(&B->wg, xn, g, lut, 1);
    for (i = 0; i < d; i++) {
      int32_t u = c[i], dd, hh;
      int k = 0, j = 0;
      const int32_t fi = f[i], gi = g[i];
      if (u > XRAC_TWO) u = XRAC_TWO;
      if (u < -XRAC_TWO) u = -XRAC_TWO;
      while (k < 15 && fi >= XRAC_REC_THR[k]) k++; /* thresholds ascending: count == first failing index */
      dd = u - hl[i];
      hh = hl[i] + xr_rsh(dd, XRAC_REC_K1[k]);
      if (XRAC_REC_K2[k]) hh += xr_rsh(dd, XRAC_REC_K2[k]);
      hl[i] = hh;
      while (j < 4 && gi <= XRAC_GATE_THR[j]) j++; /* gate thresholds descending */
      c[i] = j <= 3 ? xr_rsh(hh, j) : 0;            /* pow2 output gate */
    }
    xr_lin(&B->wo, c, f, lut, 0);
    for (i = 0; i < d; i++) x[i] += f[i];
    xr_norm(&B->n2, x, xn, d, lg);
    xr_lin(&B->w1, xn, hb, lut, 0);
    for (i = 0; i < M->hid; i++) if (hb[i] < 0) hb[i] = 0;
    xr_lin(&B->w2, hb, f, lut, 0); /* in = hid: 2 tiles when hid = 2 * XRAC_MAX_D */
    for (i = 0; i < d; i++) x[i] += f[i];
  }
  xr_norm(&M->nf, x, xn, d, lg);
  xr_lin(&M->head, xn, S->logits, lut, 0);
  best = 0;
  for (i = 1; i < M->vocab; i++) if (S->logits[i] > S->logits[best]) best = i;
  return best;
}

#endif /* XRAC_INFER_H */
