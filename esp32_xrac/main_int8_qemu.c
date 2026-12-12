/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * INT8 GRU baseline on the exact Demo B harness of main_qemu.c (same prompts, same logit hash, same rdinstret
 * accounting, same stack/state report). Build with -march=rv32imc (hardware multiply) and
 * -DGRU_WEIGHTS='"gru_d<D>_weights.h"'; run on qemu -cpu rv32,m=true.
 */
#define INT8_GRU
#include "main_qemu.c"
