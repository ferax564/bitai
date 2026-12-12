// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Physical silicon control benchmark on ESP8266EX (160 MHz, Wi-Fi OFF): INT8-GRU d=128 / d=76.
#pragma GCC optimize("O2")
#include <Arduino.h>
#include <ESP8266WiFi.h>

#define I8GRU_MAX_D 128
#define I8GRU_MAX_LAYERS 3
#define I8GRU_MAX_VOCAB 128

#include "int8_gru_infer.h"
#include "gru_weights_progmem.h"

static i8gru_state_t S;
static i8gru_layer_t ram_layers[3];
static i8gru_model_t ram_gru;
static const i8gru_model_t *M_ACT = &gru;
static uint32_t pinned_bytes = 0;

static void try_pin_i8(i8_lin_t *L, uint32_t *budget) {
#ifdef PIN_DRAM_KB
  L->w_ram = NULL;
  L->ram_rows = 0;
  uint32_t row_b = (uint32_t)L->in;
  uint32_t full_sz = row_b * (uint32_t)L->out;
  uint32_t max_heap = (ESP.getFreeHeap() > 6144u) ? (ESP.getFreeHeap() - 6144u) : 0u;
  uint32_t avail = (*budget < max_heap) ? *budget : max_heap;
  uint32_t sz = (full_sz <= avail) ? full_sz : ((avail / row_b) * row_b);
  if (sz >= row_b) {
    int8_t *buf = (int8_t *)malloc(sz);
    if (buf) {
      memcpy_P(buf, L->w, sz);
      L->w_ram = buf;
      L->ram_rows = (uint16_t)(sz / row_b);
      *budget -= sz;
      pinned_bytes += sz;
    }
  }
#else
  (void)L; (void)budget;
#endif
}

void setup() {
  WiFi.mode(WIFI_OFF);
  WiFi.forceSleepBegin();
  delay(1);
  Serial.begin(115200);
  delay(300);
#ifdef PIN_DRAM_KB
  if (PIN_DRAM_KB > 0) {
    ram_gru = gru;
    for (int l = 0; l < 3; l++) ram_layers[l] = gru_layers[l];
    ram_gru.layers = ram_layers;
    uint32_t budget = (uint32_t)PIN_DRAM_KB * 1024u;
    try_pin_i8(&ram_gru.head, &budget);
    for (int l = 0; l < 3; l++) {
      try_pin_i8(&ram_layers[l].wi, &budget);
      try_pin_i8(&ram_layers[l].wh, &budget);
    }
    M_ACT = &ram_gru;
  }
#endif
  Serial.printf("\nREADY ENGINE=INT8-GRU-d%u CPU_MHZ=%u FREE_HEAP=%u STATE_B=%u PIN_DRAM_B=%lu\n",
                (unsigned)M_ACT->d, (unsigned)ESP.getCpuFreqMHz(), (unsigned)ESP.getFreeHeap(),
                (unsigned)sizeof(S), (unsigned long)pinned_bytes);
}

void loop() {
  if (!Serial.available()) { delay(1); return; }
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  i8gru_reset(M_ACT, &S);
  uint32_t tot_cyc = 0, tot_us = 0, min_us = 0xFFFFFFFFu, max_us = 0;
  int nxt = 0, ptok = 0, gtok = 0;
  bool has_bar = (line.charAt(line.length() - 1) == '|');
  for (unsigned i = 0; i < line.length(); i++) {
    char ch = line.charAt(i);
    if (ch < 32 || ch > 126) ch = ' ';
    uint32_t c0 = ESP.getCycleCount();
    uint32_t u0 = micros();
    nxt = i8gru_step(M_ACT, &S, (uint8_t)ch);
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
    nxt = i8gru_step(M_ACT, &S, '|');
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
    nxt = i8gru_step(M_ACT, &S, nxt);
    uint32_t du = micros() - u0;
    uint32_t dc = ESP.getCycleCount() - c0;
    tot_us += du; tot_cyc += dc;
    if (du < min_us) min_us = du;
    if (du > max_us) max_us = du;
    ESP.wdtFeed();
  }
  outbuf[gtok] = '\0';
  Serial.printf("RES\t%s\t%d\t%d\t%lu\t%lu\t%lu\t%lu\t0\n",
                outbuf, ptok, gtok, (unsigned long)tot_cyc, (unsigned long)tot_us,
                (unsigned long)min_us, (unsigned long)max_us);
}
