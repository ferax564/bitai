/* Copyright 2026 BitAi Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * WebAssembly build of the exact same xrac_infer.h (LUT81 kernel) + Demo B smart-home weights.
 *   clang --target=wasm32 -O2 -nostdlib -fno-builtin -Wl,--no-entry -Wl,--export=... (see build_wasm.sh)
 * No libc, no Emscripten, no imports. JS drives it one byte at a time:
 *   xr_reset(); for each byte: next = xr_step(byte); logits at xr_logits() (128 x int32 Q16).
 */
#define XRAC_MAX_D 128
#define XRAC_MAX_HID 256
#define XRAC_MAX_LAYERS 3
#define XRAC_MAX_VOCAB 128
#define XRAC_KERNEL 2
#include "smarthome_weights_lut81.h"

/* clang may lower struct/array copies to these even with -fno-builtin */
void *memset(void *p, int c, unsigned long n) { unsigned char *q = p; while (n--) *q++ = (unsigned char)c; return p; }
void *memcpy(void *d, const void *s, unsigned long n) {
  unsigned char *a = d; const unsigned char *b = s; while (n--) *a++ = *b++; return d;
}

static xrac_state_t S;

void xr_reset(void) { xrac_reset(&smarthome, &S); }
/* trust boundary: browser input -> clamp to the model vocab (unknown bytes map to the space row like the C3 sketch) */
int xr_step(int tok) { return xrac_step(&smarthome, &S, (tok < 0 || tok >= smarthome.vocab) ? ' ' : tok); }
int32_t *xr_logits(void) { return S.logits; }
int xr_vocab(void) { return smarthome.vocab; }
int xr_state_bytes(void) { return (int)sizeof(S); }
