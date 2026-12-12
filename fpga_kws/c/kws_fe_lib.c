// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Host-side batch wrapper around kws_fe.h for Python (ctypes): exact integer features for training / eval.
// (Index arithmetic here is host glue, not part of the deployed path; the deployed path is kws_fe.h.)
#include <stdint.h>
#include <stdlib.h>
#include "kws_fe.h"

// pcm: nclip x nsamp int16 -> out: nclip x nframes x FE_F int8 ; returns frames per clip (of the last clip)
int fe_pcm_clips(const int16_t *pcm, int nclip, int nsamp, int8_t *out, int nframes) {
#pragma omp parallel for schedule(dynamic, 16)
  for (int c = 0; c < nclip; c++) {
    fe_state *s = (fe_state *)malloc(sizeof(fe_state));
    fe_clear(s);
    int t = 0;
    for (int n = 0; n < nsamp && t < nframes; n++)
      if (fe_push_pcm(s, pcm[(long)c * nsamp + n], out + ((long)c * nframes + t) * FE_F)) t++;
    free(s);
  }
  return nframes;
}

// bits: nclip x nbits uint8 PDM -> pcm (nclip x nbits/64 int16) and features (nclip x nframes x FE_F)
void fe_pdm_clips(const uint8_t *bits, int nclip, long nbits, int16_t *pcm_out, int8_t *out, int nframes) {
#pragma omp parallel for schedule(dynamic, 4)
  for (int c = 0; c < nclip; c++) {
    fe_state *s = (fe_state *)malloc(sizeof(fe_state));
    fe_clear(s);
    int t = 0;
    long np = 0;
    for (long n = 0; n < nbits; n++) {
      int32_t x;
      if (fe_push_pdm(s, bits[(long)c * nbits + n], &x)) {
        pcm_out[(long)c * (nbits >> 6) + np++] = (int16_t)x;
        if (t < nframes && fe_push_pcm(s, x, out + ((long)c * nframes + t) * FE_F)) t++;
      }
    }
    free(s);
  }
}
