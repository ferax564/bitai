// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// XRAC smart-home NL -> JSON parser on an ESP32-C3. Zero-float, zero-multiply int32 inference
// (xrac_infer.h): 427K ternary params = 100 KB packed weights (4 trits/byte), 1.5 KB recurrent state.
// Kernel: LUT81 by default (base-3 bytes + one 81-entry activation-sum table per 4 inputs: fastest, but the
// table costs +10.4 KB SRAM). -DXRAC_KERNEL=1 selects LUT16 (+2 KB SRAM, slower) with smarthome_weights_lut16.h.
// Type a command in the serial monitor, e.g. "please dim the bedroom lights to 30 percent".
#define XRAC_MAX_D 128
#define XRAC_MAX_HID 256
#define XRAC_MAX_LAYERS 3
#define XRAC_MAX_VOCAB 128
// Arduino builds with -Os, which skips the unrolled table build and lets gcc (rv32imc) pick mul for address math.
// Compile the engine at -O2, the setting whose instruction counts and 0-mul audit are reported.
#pragma GCC optimize("O2")
#ifndef XRAC_RODATA
#define XRAC_RODATA  // empty = weights copied into SRAM at boot (fast); -DXRAC_RODATA=const runs them from flash
#endif
#ifndef XRAC_KERNEL
#define XRAC_KERNEL 2  // 2 LUT81 (default), 1 LUT16 (low SRAM), 0 BRANCH (reference)
#endif
#include "xrac_infer.h"
#if XRAC_KERNEL == 2
#include "smarthome_weights_lut81.h"
#elif XRAC_KERNEL == 1
#include "smarthome_weights_lut16.h"
#else
#include "smarthome_weights.h"
#endif

static xrac_state_t S;

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\nXRAC smart-home parser (ESP32-C3, int32 shift/add only, no multiplies, LUT81 kernel)");
  Serial.println("rooms: kitchen bedroom living bath office garage hall patio");
  Serial.println("devices: lights ac fan blinds lock tv  |  try: turn off kitchen ac");
  Serial.print("> ");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  line.toLowerCase();
  if (line.length() == 0) return;
  Serial.println(line);

  xrac_reset(&smarthome, &S);
  uint32_t t0 = micros();
  int nxt = 0;
  for (unsigned i = 0; i < line.length(); i++) {
    char ch = line[i];
    if (ch < 32 || ch > 126) ch = ' ';  // tokens the model was not trained on map to the space row anyway
    nxt = xrac_step(&smarthome, &S, (uint8_t)ch);
  }
  nxt = xrac_step(&smarthome, &S, '|');  // prompt / answer separator
  uint32_t t1 = micros();

  int n = 0;
  uint32_t worst = 0;
  while (n < 96 && nxt != '\n') {
    Serial.write((char)nxt);  // stream each JSON byte as soon as it is decoded
    n++;
    uint32_t a = micros();
    nxt = xrac_step(&smarthome, &S, nxt);
    uint32_t dt = micros() - a;
    if (dt > worst) worst = dt;
  }
  uint32_t t2 = micros();
  unsigned np = line.length() + 1;
  // timing printout only (integer division here is reporting, not inference)
  Serial.printf("\n[prompt %u tok: %lu us/tok | json %d tok: %lu us/tok, worst %lu us | %lu ms total]\n> ",
                np, (unsigned long)((t1 - t0) / np), n, (unsigned long)(n ? (t2 - t1) / n : 0),
                (unsigned long)worst, (unsigned long)((t2 - t0) / 1000));
}
