// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Microphone simulator (NOT part of the deployed 0-multiply path): 2nd-order CIFB sigma-delta, STF = 1,
// NTF = (1 - z^-1)^2, 1-bit quantiser, integrator clamps for stability. x: 1.024 MHz float in [-0.5, 0.5].
#include <stdint.h>

void sdm2(const double *x, long n, uint8_t *out) {
  double i1 = 0.0, i2 = 0.0;
  for (long k = 0; k < n; k++) {
    double y = (i2 >= 0.0) ? 1.0 : -1.0;
    out[k] = (uint8_t)(y > 0.0);
    i1 += x[k] - y;
    i2 += i1 - y;
    if (i1 > 4.0) i1 = 4.0; else if (i1 < -4.0) i1 = -4.0;
    if (i2 > 8.0) i2 = 8.0; else if (i2 < -8.0) i2 = -8.0;
  }
}
