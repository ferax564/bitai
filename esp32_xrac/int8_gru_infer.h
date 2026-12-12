/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * int8_gru_infer.h -- INT8 GRU baseline engine for the Demo B harness (integer only, uses the hardware multiplier).
 *
 * Bit-exact C99 port of int_step() in baseline_int8_gru.py. PyTorch nn.GRU equations, gate order (r, z, n):
 *   r = sig(Wir x + Whr h + b_r)   z = sig(Wiz x + Whz h + b_z)   n = tanh(Win x + b_in + r * (Whn h + b_hn))
 *   h = n + z * (h - n)  (== (1 - z) n + z h),  logits = Wo h + bo
 * Weights: int8, symmetric per output row. Activations: int16 Q12 (layer-0 input = the int8 embedding itself; its
 * per-tensor scale is folded into layer 0's row multipliers). Matvec: int32 acc of int8 x int16 products, then one
 * per-row requantization y = ((int64)acc * m[o] + 2^23) >> 24, + int32 Q12 bias. sigmoid/tanh: 257-entry Q12 tables
 * with linear interpolation (one multiply). Built for rv32imc: mul/mulh are hardware instructions.
 */
#ifndef INT8_GRU_INFER_H
#define INT8_GRU_INFER_H

#include <stdint.h>
#include "int8_gru_tables.h" /* I8GRU_SIG[257] over [-8, 8), I8GRU_TANH[257] over [-4, 4), Q12 (generated) */

#ifndef I8GRU_MAX_D
#define I8GRU_MAX_D 128
#endif
#ifndef I8GRU_MAX_LAYERS
#define I8GRU_MAX_LAYERS 3
#endif
#ifndef I8GRU_MAX_VOCAB
#define I8GRU_MAX_VOCAB 128
#endif
#define I8GRU_Q 12
#define I8GRU_SH 24

typedef struct {
  const int8_t *w;          /* out rows of in int8 */
  const int32_t *m, *b;     /* per-row requant multiplier (Q24) and Q12 bias */
  uint16_t in, out;
} i8_lin_t;

typedef struct { i8_lin_t wi, wh; } i8gru_layer_t; /* each 3d rows: r, z, n */

typedef struct {
  uint16_t d, vocab, n_layers;
  const int8_t *emb;        /* int8 rows for the tokens the model can be fed */
  const uint32_t *emb_off;  /* token -> offset of its row in emb */
  const i8gru_layer_t *layers;
  i8_lin_t head;
} i8gru_model_t;

typedef struct {
  int16_t h[I8GRU_MAX_LAYERS][I8GRU_MAX_D]; /* recurrent state */
  int16_t x[I8GRU_MAX_D];
  int32_t gi[3 * I8GRU_MAX_D], gh[3 * I8GRU_MAX_D];
  int32_t logits[I8GRU_MAX_VOCAB];
} i8gru_state_t;

/* y = requant(W x) + b; in is a multiple of 4 (unrolled by 4: the fair, MAC-friendly form for rv32imc) */
static void i8_lin(const i8_lin_t *L, const int16_t *x, int32_t *y) {
  const int8_t *w = L->w;
  const int in = L->in;
  int o, j;
  for (o = 0; o < L->out; o++) {
    int32_t acc = 0;
    for (j = 0; j < in; j += 4, w += 4)
      acc += w[0] * x[j] + w[1] * x[j + 1] + w[2] * x[j + 2] + w[3] * x[j + 3];
    y[o] = (int32_t)(((int64_t)acc * L->m[o] + (1 << (I8GRU_SH - 1))) >> I8GRU_SH) + L->b[o];
  }
}

static inline int32_t i8_sig(int32_t p) { /* table step 1/16: u in [0, 65535] */
  int32_t u = p + (8 << I8GRU_Q), i, f;
  if (u < 0) u = 0;
  if (u > 65535) u = 65535;
  i = u >> 8; f = u & 255;
  return I8GRU_SIG[i] + (((I8GRU_SIG[i + 1] - I8GRU_SIG[i]) * f) >> 8);
}

static inline int32_t i8_tanh(int32_t p) { /* table step 1/32: u in [0, 32767] */
  int32_t u = p + (4 << I8GRU_Q), i, f;
  if (u < 0) u = 0;
  if (u > 32767) u = 32767;
  i = u >> 7; f = u & 127;
  return I8GRU_TANH[i] + (((I8GRU_TANH[i + 1] - I8GRU_TANH[i]) * f) >> 7);
}

static inline void i8gru_reset(const i8gru_model_t *M, i8gru_state_t *S) {
  int l, i;
  for (l = 0; l < M->n_layers; l++)
    for (i = 0; i < M->d; i++) S->h[l][i] = 0;
}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
static int i8gru_step(const i8gru_model_t *M, i8gru_state_t *S, int tok) {
  const int d = M->d;
  const int32_t *gi = S->gi, *gh = S->gh;
  const int16_t *x = S->x;
  int l, i, best;
  {
    const int8_t *e = M->emb + M->emb_off[tok];
    for (i = 0; i < d; i++) S->x[i] = e[i];
  }
  for (l = 0; l < M->n_layers; l++) {
    const i8gru_layer_t *G = &M->layers[l];
    int16_t *h = S->h[l];
    i8_lin(&G->wi, x, S->gi);
    i8_lin(&G->wh, h, S->gh);
    for (i = 0; i < d; i++) {
      const int32_t r = i8_sig(gi[i] + gh[i]);
      const int32_t z = i8_sig(gi[d + i] + gh[d + i]);
      const int32_t n = i8_tanh(gi[2 * d + i] + ((r * gh[2 * d + i]) >> I8GRU_Q));
      h[i] = (int16_t)(n + ((z * (h[i] - n)) >> I8GRU_Q));
    }
    x = h;
  }
  i8_lin(&M->head, x, S->logits);
  best = 0;
  for (i = 1; i < M->vocab; i++) if (S->logits[i] > S->logits[best]) best = i;
  return best;
}

#endif /* INT8_GRU_INFER_H */
