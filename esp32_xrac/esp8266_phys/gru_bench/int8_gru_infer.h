/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 * ESP8266EX Flash-XIP-safe (PROGMEM aligned-32b) copy of esp32_xrac/int8_gru_infer.h.
 */
#ifndef INT8_GRU_INFER_H
#define INT8_GRU_INFER_H

#include <stdint.h>
#include <pgmspace.h>
#include "int8_gru_tables.h"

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
  const int8_t *w;
  const int32_t *m, *b;
  uint16_t in, out;
#ifdef PIN_DRAM_KB
  const int8_t *w_ram;
  uint16_t ram_rows;
#endif
} i8_lin_t;

typedef struct { i8_lin_t wi, wh; } i8gru_layer_t;

typedef struct {
  uint16_t d, vocab, n_layers;
  const int8_t *emb;
  const uint32_t *emb_off;
  const i8gru_layer_t *layers;
  i8_lin_t head;
} i8gru_model_t;

typedef struct {
  int16_t h[I8GRU_MAX_LAYERS][I8GRU_MAX_D];
  int16_t x[I8GRU_MAX_D];
  int32_t gi[3 * I8GRU_MAX_D], gh[3 * I8GRU_MAX_D];
  int32_t logits[I8GRU_MAX_VOCAB];
} i8gru_state_t;

IRAM_ATTR __attribute__((noinline))
static void i8_lin(const i8_lin_t *L, const int16_t *x, int32_t *y) {
#ifdef PIN_DRAM_KB
  const uint32_t *w32 = (const uint32_t *)(L->ram_rows ? L->w_ram : L->w);
#else
  const uint32_t *w32 = (const uint32_t *)L->w;
#endif
  const int in = L->in;
  for (int o = 0; o < L->out; o++) {
#ifdef PIN_DRAM_KB
    if (L->ram_rows && o == L->ram_rows) w32 = (const uint32_t *)(L->w + (uint32_t)o * (uint32_t)in);
#endif
    int32_t acc = 0;
    for (int j = 0; j < in; j += 4) {
      uint32_t w4 = *w32++;
      int8_t w0 = (int8_t)(w4 & 0xFFu);
      int8_t w1 = (int8_t)((w4 >> 8) & 0xFFu);
      int8_t w2 = (int8_t)((w4 >> 16) & 0xFFu);
      int8_t w3 = (int8_t)(w4 >> 24);
      acc += (int32_t)w0 * x[j] + (int32_t)w1 * x[j + 1] + (int32_t)w2 * x[j + 2] + (int32_t)w3 * x[j + 3];
    }
    int32_t mo = (int32_t)pgm_read_dword(&L->m[o]);
    int32_t bo = (int32_t)pgm_read_dword(&L->b[o]);
    y[o] = (int32_t)(((int64_t)acc * mo + (1 << (I8GRU_SH - 1))) >> I8GRU_SH) + bo;
  }
}

static inline int32_t i8_sig(int32_t p) {
  int32_t u = p + (8 << I8GRU_Q);
  if (u < 0) u = 0;
  if (u > 65535) u = 65535;
  int32_t i = u >> 8, f = u & 255;
  return I8GRU_SIG[i] + (((I8GRU_SIG[i + 1] - I8GRU_SIG[i]) * f) >> 8);
}

static inline int32_t i8_tanh(int32_t p) {
  int32_t u = p + (4 << I8GRU_Q);
  if (u < 0) u = 0;
  if (u > 32767) u = 32767;
  int32_t i = u >> 7, f = u & 127;
  return I8GRU_TANH[i] + (((I8GRU_TANH[i + 1] - I8GRU_TANH[i]) * f) >> 7);
}

static inline void i8gru_reset(const i8gru_model_t *M, i8gru_state_t *S) {
  for (int l = 0; l < M->n_layers; l++)
    for (int i = 0; i < M->d; i++) S->h[l][i] = 0;
}

__attribute__((noinline))
static int i8gru_step(const i8gru_model_t *M, i8gru_state_t *S, int tok) {
  const int d = M->d;
  const int32_t *gi = S->gi, *gh = S->gh;
  const int16_t *x = S->x;
  const uint32_t off = pgm_read_dword(&M->emb_off[tok]);
  const int8_t *e = M->emb + off;
  for (int i = 0; i < d; i++) S->x[i] = (int8_t)pgm_read_byte(&e[i]);
  for (int l = 0; l < M->n_layers; l++) {
    const i8gru_layer_t *G = &M->layers[l];
    int16_t *h = S->h[l];
    i8_lin(&G->wi, x, S->gi);
    i8_lin(&G->wh, h, S->gh);
    for (int i = 0; i < d; i++) {
      const int32_t r = i8_sig(gi[i] + gh[i]);
      const int32_t z = i8_sig(gi[d + i] + gh[d + i]);
      const int32_t n = i8_tanh(gi[2 * d + i] + ((r * gh[2 * d + i]) >> I8GRU_Q));
      h[i] = (int16_t)(n + ((z * (h[i] - n)) >> I8GRU_Q));
    }
    x = h;
  }
  i8_lin(&M->head, x, S->logits);
  int best = 0;
  for (int i = 1; i < M->vocab; i++) if (S->logits[i] > S->logits[best]) best = i;
  return best;
}

#endif /* INT8_GRU_INFER_H */
