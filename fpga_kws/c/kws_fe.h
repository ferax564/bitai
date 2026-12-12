// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// M7 zero-multiply streaming audio front-end (C twin of fpga_kws/shift_frontend.py, MODE=fft).
//   PDM bit -> 3rd-order CIC (R=64, wrapping uint32) -> pcm = sat16(c3 >> 2)
//   pcm -> pre-emphasis p = x - x1 + (x1 >> 4) -> 1024-entry ring
//   every 256 samples once 512 are in: bit-reversed load, 512-pt radix-2 DIT shift-add FFT (twiddle products =
//   3 signed rounding right shifts), A_k = (|re|+|im|) >> 4, mel-band sums, log2q, int8 clip, delta.
// Only +, -, shifts, compares, selects, table reads. No multiply, divide, modulo or float anywhere.
#ifndef KWS_FE_H
#define KWS_FE_H
#include <stdint.h>
#include "kws_fe_tables.h"   // generated: FE_NB, FE_OFF, FE_PRE, FE_FSH, fe_edges[], tw_cs/ce/ss/se[256][3]

#define FE_N 512
#define FE_HOP 256
#define FE_F (FE_NB + FE_NB)

typedef struct {
  uint32_t i1, i2, i3, d0, d1, d2;  // CIC integrators / comb delays (wrapping)
  uint32_t ph;                      // PDM phase 0..63
  int32_t x1;                       // pre-emphasis previous sample
  int32_t ring[1024];
  uint32_t cnt;                     // pcm samples since clear
  int32_t fprev[FE_NB];
  int32_t re[FE_N], im[FE_N];
} fe_state;

static void fe_clear(fe_state *s) {
  s->i1 = s->i2 = s->i3 = s->d0 = s->d1 = s->d2 = 0u;
  s->ph = 0u; s->x1 = 0; s->cnt = 0u;
  for (int b = 0; b < FE_NB; b++) s->fprev[b] = 0;
}

static inline int32_t fe_rsh(int32_t v, int32_t e) {  // round-half-up arithmetic shift, 0 <= e <= 14
  return e ? ((v + (1 << (e - 1))) >> e) : v;
}

static inline int32_t fe_cm(int32_t v, const int8_t *sg, const int8_t *ex) {  // v * (sum sg_i 2^-ex_i)
  int32_t acc = 0;
  for (int t = 0; t < 3; t++) {
    int32_t r = fe_rsh(v, ex[t]);
    acc += sg[t] > 0 ? r : (sg[t] < 0 ? -r : 0);
  }
  return acc;
}

static inline uint32_t fe_bitrev9(uint32_t i) {
  uint32_t r = 0;
  for (int b = 0; b < 9; b++) { r = (r << 1) | (i & 1u); i >>= 1; }
  return r;
}

static int32_t fe_log2q(uint32_t e) {  // 8*floor_log2(e) + 3 bits below the MSB; 0 for e == 0
  int32_t fl = 0;
  for (int i = 1; i < 32; i++) if (e >= (1u << i)) fl = i;
  uint32_t ep = e << 3;   // e < 2^29 here (band sums < 2^28, see shift_frontend.self_test)
  return (fl << 3) + (int32_t)((ep >> fl) & 7u);
}

// one frame from the ring -> feats[FE_F] (interleaved f_b, d_b). Returns nothing; state updated (fprev).
static void fe_frame(fe_state *s, int8_t *feats) {
  uint32_t base = s->cnt - FE_N;
  for (uint32_t i = 0; i < FE_N; i++) {
    s->re[fe_bitrev9(i)] = s->ring[(base + i) & 1023u];
    s->im[fe_bitrev9(i)] = 0;
  }
  for (int st = 0; st < 9; st++) {
    uint32_t half = 1u << st;
    for (uint32_t g = 0; g < FE_N; g += half + half) {
      for (uint32_t j = 0; j < half; j++) {
        uint32_t k = j << (8 - st), a = g + j, b = a + half;
        int32_t br = s->re[b], bi = s->im[b];
        int32_t tr = fe_cm(br, tw_cs[k], tw_ce[k]) + fe_cm(bi, tw_ss[k], tw_se[k]);
        int32_t ti = fe_cm(bi, tw_cs[k], tw_ce[k]) - fe_cm(br, tw_ss[k], tw_se[k]);
        int32_t ar = s->re[a], ai = s->im[a];
        s->re[a] = ar + tr; s->im[a] = ai + ti;
        s->re[b] = ar - tr; s->im[b] = ai - ti;
      }
    }
  }
  for (int bnd = 0; bnd < FE_NB; bnd++) {
    uint32_t e = 0;
    for (int k = fe_edges[bnd]; k < fe_edges[bnd + 1]; k++) {
      int32_t r = s->re[k], m = s->im[k];
      e += (uint32_t)(((r < 0 ? -r : r) + (m < 0 ? -m : m)) >> FE_FSH);
    }
    int32_t f = fe_log2q(e) - FE_OFF;
    f = f > 127 ? 127 : (f < -127 ? -127 : f);
    int32_t d = (f - s->fprev[bnd]) >> 1;
    s->fprev[bnd] = f;
    feats[bnd + bnd] = (int8_t)f;
    feats[bnd + bnd + 1] = (int8_t)d;
  }
}

// push one PCM sample; returns 1 and fills feats when a frame completes.
static int fe_push_pcm(fe_state *s, int32_t x, int8_t *feats) {
  int32_t p = FE_PRE ? (x - s->x1 + (s->x1 >> 4)) : x;
  s->x1 = x;
  s->ring[s->cnt & 1023u] = p;
  s->cnt++;
  if (s->cnt >= FE_N && ((s->cnt - FE_N) & (FE_HOP - 1)) == 0) {
    fe_frame(s, feats);
    return 1;
  }
  return 0;
}

// push one PDM bit (1 -> +1, 0 -> -1); returns 1 when a PCM sample is produced into *pcm.
static int fe_push_pdm(fe_state *s, uint32_t bit, int32_t *pcm) {
  s->i1 += bit ? 1u : 0xFFFFFFFFu;
  s->i2 += s->i1;
  s->i3 += s->i2;
  if (++s->ph < 64u) return 0;
  s->ph = 0u;
  uint32_t c1 = s->i3 - s->d0; s->d0 = s->i3;
  uint32_t c2 = c1 - s->d1;    s->d1 = c1;
  uint32_t c3 = c2 - s->d2;    s->d2 = c2;
  int32_t v = ((int32_t)c3) >> 2;
  *pcm = v > 32767 ? 32767 : (v < -32768 ? -32768 : v);
  return 1;
}
#endif
