// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Physical silicon benchmark on ESP8266EX (160 MHz, Wi-Fi OFF): XRAC Demo B (LUT81 / LUT16).
// Replays all 500 held-out prompts from Flash PROGMEM (or serial interactive), prints exact
// JSON + FNV1a-32 logit hash + ESP.getCycleCount() + micros() per prompt.
#pragma GCC optimize("O2")
#include <Arduino.h>
#include <ESP8266WiFi.h>

#define XRAC_MAX_D 128
#define XRAC_MAX_HID 256
#define XRAC_MAX_LAYERS 3
#define XRAC_MAX_VOCAB 128
#define XRAC_RODATA const PROGMEM __attribute__((aligned(4)))
#ifndef XRAC_KERNEL
#define XRAC_KERNEL 2
#endif

#include "xrac_infer.h"
#if XRAC_KERNEL == 2
#include "smarthome_weights_lut81.h"
#define KNAME "XRAC-LUT81"
#else
#include "smarthome_weights_lut16.h"
#define KNAME "XRAC-LUT16"
#endif

static xrac_state_t S;
static xrac_block_t ram_blocks[3];
static xrac_model_t ram_model;
static const xrac_model_t *M_ACT = &smarthome;
static uint32_t pinned_bytes = 0;

static void try_pin_lin(xrac_lin_t *L, uint32_t *budget) {
  uint32_t sz = (uint32_t)(L->in >> 2) * (uint32_t)L->out;
  if (sz <= *budget && ESP.getFreeHeap() > sz + 6144) {
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (buf) {
      memcpy_P(buf, L->w, sz);
      L->w = buf;
      *budget -= sz;
      pinned_bytes += sz;
    }
  }
}

static uint32_t fnv1a_logits(const int32_t *lg, int n) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < n; i++) {
    uint32_t v = (uint32_t)lg[i];
    for (int b = 0; b < 4; b++) {
      h ^= (v >> (8 * b)) & 0xFFu;
      h *= 16777619u; // reporting hash only (never inside xrac_step!)
    }
  }
  return h;
}

void setup() {
  WiFi.mode(WIFI_OFF);
  WiFi.forceSleepBegin();
  delay(1);
  Serial.begin(115200);
  delay(300);
#ifdef PIN_DRAM_KB
  if (PIN_DRAM_KB > 0) {
    ram_model = smarthome;
    for (int l = 0; l < 3; l++) ram_blocks[l] = smarthome_blocks[l];
    ram_model.blocks = ram_blocks;
    uint32_t budget = (uint32_t)PIN_DRAM_KB * 1024u;
    for (int l = 0; l < 3; l++) {
      try_pin_lin(&ram_blocks[l].w1, &budget);
      try_pin_lin(&ram_blocks[l].w2, &budget);
      try_pin_lin(&ram_blocks[l].wf, &budget);
      try_pin_lin(&ram_blocks[l].wc, &budget);
      try_pin_lin(&ram_blocks[l].wg, &budget);
      try_pin_lin(&ram_blocks[l].wo, &budget);
    }
    try_pin_lin(&ram_model.head, &budget);
    M_ACT = &ram_model;
  }
#endif
  Serial.printf("\nREADY ENGINE=%s CPU_MHZ=%u FREE_HEAP=%u STATE_B=%u PIN_DRAM_B=%lu\n",
                KNAME, (unsigned)ESP.getCpuFreqMHz(), (unsigned)ESP.getFreeHeap(),
                (unsigned)sizeof(S), (unsigned long)pinned_bytes);
}

void loop() {
  if (!Serial.available()) { delay(1); return; }
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  xrac_reset(M_ACT, &S);
  uint32_t tot_cyc = 0;
  uint32_t tot_us = 0;
  uint32_t min_us = 0xFFFFFFFFu, max_us = 0;
  int nxt = 0;
  int ptok = 0, gtok = 0;

  // Prompt tokens (including trailing '|' if sent, else append '|')
  bool has_bar = (line.charAt(line.length() - 1) == '|');
  for (unsigned i = 0; i < line.length(); i++) {
    char ch = line.charAt(i);
    if (ch < 32 || ch > 126) ch = ' ';
    uint32_t c0 = ESP.getCycleCount();
    uint32_t u0 = micros();
    nxt = xrac_step(M_ACT, &S, (uint8_t)ch);
    uint32_t du = micros() - u0;
    uint32_t dc = ESP.getCycleCount() - c0;
    tot_us += du; tot_cyc += dc;
    if (du < min_us) min_us = du;
    if (du > max_us) max_us = du;
    ptok++;
    ESP.wdtFeed();
  }
  if (!has_bar) {
    uint32_t c0 = ESP.getCycleCount();
    uint32_t u0 = micros();
    nxt = xrac_step(M_ACT, &S, '|');
    uint32_t du = micros() - u0;
    uint32_t dc = ESP.getCycleCount() - c0;
    tot_us += du; tot_cyc += dc;
    if (du < min_us) min_us = du;
    if (du > max_us) max_us = du;
    ptok++;
    ESP.wdtFeed();
  }

  char outbuf[100];
  while (gtok < 96 && nxt != '\n') {
    outbuf[gtok++] = (char)nxt;
    uint32_t c0 = ESP.getCycleCount();
    uint32_t u0 = micros();
    nxt = xrac_step(M_ACT, &S, nxt);
    uint32_t du = micros() - u0;
    uint32_t dc = ESP.getCycleCount() - c0;
    tot_us += du; tot_cyc += dc;
    if (du < min_us) min_us = du;
    if (du > max_us) max_us = du;
    ESP.wdtFeed();
  }
  outbuf[gtok] = '\0';
  uint32_t lhash = fnv1a_logits(S.logits, M_ACT->vocab);
  Serial.printf("RES\t%s\t%d\t%d\t%lu\t%lu\t%lu\t%lu\t%lu\n",
                outbuf, ptok, gtok, (unsigned long)tot_cyc, (unsigned long)tot_us,
                (unsigned long)min_us, (unsigned long)max_us, (unsigned long)lhash);
}
