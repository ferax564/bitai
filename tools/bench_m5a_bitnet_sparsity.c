// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Milestone 5A: sparse column-skipping ternary ffn_down microkernel vs bitnet.cpp's dense I2_S GEMV,
// BitNet-b1.58-2B-4T shapes (ffn_down: 6912 -> 2560, 30 layers), REAL weights, REAL activations.
//
//   weights : the 30 real blk.*.ffn_down.weight I2_S tensors extracted from ggml-model-i2_s.gguf
//             (bench_m5a_bitnet_sparsity.py --extract), 2560 rows x 1728 B, codes {0,1,2} = {-1,0,+1}
//   acts    : the real I8_S rows entering ffn_down (m5a_bitnet_sparsity_probe.cpp dump), token-major
//             [tok][layer] { int8[6912], float scale, int32 sum }
//   dense   : bitnet.cpp's own decode GEMV ggml_gemv_i2_i8_s() (dlsym from the built libggml-cpu.so),
//             on the original I2_S bytes; per thread a contiguous block of rows (like ggml's split)
//   sparse  : "Compact2Bit" column bit-planes: per 640-output tile, per input column j, a +1 mask and a -1
//             mask (640 bits each = 160 B / column / tile, same 2 bits per weight). For every NONZERO
//             int8 activation x_j: acc16 = mask_add(acc16, +x_j) / mask_sub(acc16, -x_j) on 20 zmm int16
//             accumulators (AVX-512BW), spilled to int32 every 255 columns. Zero columns are never read.
//   -DMULW  : variant without k-registers: per 32 outputs one broadcast qword of 2-bit codes, vpsrlvw + and 3
//             -> code c in {0,1,2}, acc16 += c * x_j (vpmullw); sum(x) subtracted once at the end (as bitnet does)
//   --hot   : every layer reuses layer-0 weights (cache-resident): separates DRAM latency from compute
//   colfull : the same column kernel visiting ALL 6912 columns (isolates layout effect from sparsity)
// Every timed layer is checked bit-exact: sparse int32 == dense (float)(sum code*x) - sum(x).
// Cold RAM: each token streams all 30 layers (133 MB of weights > 32 MB L3) before the next token.
//
//   bench --w W.bin --a A.bin --tokens N --threads T --lib libggml-cpu.so [--reps R]
// Prints one JSON line.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NL = 30, NOUT = 2560, NIN = 6912, TILE = 640, NT = NOUT / TILE, G = TILE / 32 };
#define ROWB (NIN / 4)
#define COLB (2 * TILE / 8)  // 160 B: +mask then -mask

typedef void (*gemv_t)(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
static gemv_t gemv;

static uint8_t *Wd[NL];      // dense I2_S bytes (original)
static uint8_t *Ws[NL];      // sparse bit-planes [tile][col][160 B]
static int8_t *A;            // [tok][layer][NIN]
static int32_t *Asum;        // [tok][layer]
static int ntok, nthr, reps = 3, hot = 0;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static int code_at(const uint8_t *row, int j) {   // I2_S x86 packing: 128-wide blocks, 4 groups of 32 per byte
  int blk = j / 128, k = j % 128, grp = k / 32, pos = k % 32;
  return (row[blk * 32 + pos] >> (6 - 2 * grp)) & 3;
}

static void build_sparse(int l) {
  Ws[l] = aligned_alloc(64, (size_t)NT * NIN * COLB);
  memset(Ws[l], 0, (size_t)NT * NIN * COLB);
  for (int r = 0; r < NOUT; r++) {
    const uint8_t *row = Wd[l] + (size_t)r * ROWB;
    int t = r / TILE, o = r % TILE;
    for (int j = 0; j < NIN; j++) {
      int c = code_at(row, j);
      uint8_t *col = Ws[l] + ((size_t)t * NIN + j) * COLB;
#ifdef MULW
      int g = o / 32, ln = o % 32, bp = 16 * (ln % 4) + 2 * (ln / 4);   // int16 lane ln reads chunk ln%4 of qword g
      ((uint64_t *)col)[g] |= (uint64_t)c << bp;
#else
      if (c == 2) col[o >> 3] |= 1u << (o & 7);
      else if (c == 0) col[TILE / 8 + (o >> 3)] |= 1u << (o & 7);
#endif
    }
  }
}

// one 640-output tile; idx/val = nonzero activations (or all, for colfull)
static void tile_kernel(const uint8_t *base, const uint16_t *idx, const int16_t *val, int K, int32_t *out) {
  __m512i acc[G];
  int32_t o32[TILE];
  for (int g = 0; g < G; g++) acc[g] = _mm512_setzero_si512();
  memset(o32, 0, sizeof o32);
  int since = 0;
#ifdef MULW
  static const int16_t shv[32] = {0,0,0,0,2,2,2,2,4,4,4,4,6,6,6,6,8,8,8,8,10,10,10,10,12,12,12,12,14,14,14,14};
  const __m512i SHV = _mm512_loadu_si512(shv), M3 = _mm512_set1_epi16(3);
  int32_t vsum = 0;
  const int SPILL = 128;   // c * |x| <= 2 * 127: 128 * 254 < 2^15
#else
  const int SPILL = 255;   // |x| <= 128: 255 * 128 < 2^15
#endif
  for (int k = 0; k < K; k++) {
#ifndef PFD
#define PFD 8   // software prefetch distance, in nonzero columns
#endif
    if (k + PFD < K) {
      const char *pf = (const char *)base + (size_t)idx[k + PFD] * COLB;
      _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0); _mm_prefetch(pf + 128, _MM_HINT_T0);
    }
    const __m512i v = _mm512_set1_epi16(val[k]);
#ifdef MULW
    const uint64_t *q = (const uint64_t *)(base + (size_t)idx[k] * COLB);
    vsum += val[k];
#pragma clang loop unroll(full)
    for (int g = 0; g < G; g++) {
      __m512i t = _mm512_and_si512(_mm512_srlv_epi16(_mm512_set1_epi64((long long)q[g]), SHV), M3);
      acc[g] = _mm512_add_epi16(acc[g], _mm512_mullo_epi16(t, v));
    }
#else
    const uint32_t *m = (const uint32_t *)(base + (size_t)idx[k] * COLB);
#pragma clang loop unroll(full)
    for (int g = 0; g < G; g++) {
#ifdef GPR_MASK
      acc[g] = _mm512_mask_add_epi16(acc[g], (__mmask32)m[g], acc[g], v);
      acc[g] = _mm512_mask_sub_epi16(acc[g], (__mmask32)m[G + g], acc[g], v);
#else  // kmovd k, m32 straight from memory (no GPR round trip / port-5 kmov)
      acc[g] = _mm512_mask_add_epi16(acc[g], _load_mask32((__mmask32 *)(m + g)), acc[g], v);
      acc[g] = _mm512_mask_sub_epi16(acc[g], _load_mask32((__mmask32 *)(m + G + g)), acc[g], v);
#endif
    }
#endif
    if (++since == SPILL) {
      for (int g = 0; g < G; g++) {
        __m512i lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc[g]));
        __m512i hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc[g], 1));
        _mm512_storeu_si512(o32 + 32 * g, _mm512_add_epi32(_mm512_loadu_si512(o32 + 32 * g), lo));
        _mm512_storeu_si512(o32 + 32 * g + 16, _mm512_add_epi32(_mm512_loadu_si512(o32 + 32 * g + 16), hi));
        acc[g] = _mm512_setzero_si512();
      }
      since = 0;
    }
  }
#ifdef MULW
  const __m512i vs = _mm512_set1_epi32(vsum);
#else
  const __m512i vs = _mm512_setzero_si512();
#endif
  for (int g = 0; g < G; g++) {
    __m512i lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc[g]));
    __m512i hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc[g], 1));
    _mm512_storeu_si512(out + 32 * g, _mm512_sub_epi32(_mm512_add_epi32(_mm512_loadu_si512(o32 + 32 * g), lo), vs));
    _mm512_storeu_si512(out + 32 * g + 16, _mm512_sub_epi32(_mm512_add_epi32(_mm512_loadu_si512(o32 + 32 * g + 16), hi), vs));
  }
}

static int nz_list(const int8_t *x, uint16_t *idx, int16_t *val, int all) {
  int K = 0;
  for (int j = 0; j < NIN; j++)
    if (all || x[j]) { idx[K] = (uint16_t)j; val[K] = x[j]; K++; }
  return K;
}

// ------------------------------------------------------------------ threads (spin barrier, like ggml)
static atomic_int bar_cnt, bar_gen;
static void barrier(void) {
  int g = atomic_load(&bar_gen);
  if (atomic_fetch_add(&bar_cnt, 1) == nthr - 1) { atomic_store(&bar_cnt, 0); atomic_fetch_add(&bar_gen, 1); }
  else while (atomic_load(&bar_gen) == g) _mm_pause();
}
static int mode;                       // 0 dense, 1 sparse, 2 colfull
static float dout[NOUT];
static int32_t sout[NOUT];
static long long checked, mism;
static double tsum[3];
static long long nz_cols, all_cols;

static void *worker(void *arg) {
  int tid = (int)(long)arg;
  uint16_t idx[NIN]; int16_t val[NIN];
  for (int m = 0; m < 3; m++) {
    for (int rep = 0; rep < reps; rep++) {
      barrier();
      double t0 = now();
      for (int t = 0; t < ntok; t++)
        for (int l = 0; l < NL; l++) {
          const int8_t *x = A + ((size_t)t * NL + l) * NIN;
          if (m == 0) {
            int r0 = tid * NOUT / nthr, r1 = (tid + 1) * NOUT / nthr;
            gemv(NIN, dout + r0, 1, Wd[hot ? 0 : l] + (size_t)r0 * ROWB, x, 1, r1 - r0);
          } else {
            int K = nz_list(x, idx, val, m == 2);
            if (tid == 0 && rep == 0 && m == 1) { nz_cols += K; all_cols += NIN; }
            for (int ti = tid; ti < NT; ti += nthr)
              tile_kernel(Ws[hot ? 0 : l] + (size_t)ti * NIN * COLB, idx, val, K, sout + ti * TILE);
          }
          barrier();   // layer l+1 needs all of layer l (as in the real decode graph)
        }
      if (tid == 0) tsum[m] += now() - t0;
    }
  }
  return NULL;
}

static void verify(void) {   // single-threaded, untimed: every (token, layer) sparse == colfull == dense
  uint16_t idx[NIN]; int16_t val[NIN];
  for (int t = 0; t < ntok; t++)
    for (int l = 0; l < NL; l++) {
      const int8_t *x = A + ((size_t)t * NL + l) * NIN;
      int32_t s = Asum[(size_t)t * NL + l];
      const int lw = hot ? 0 : l;
      gemv(NIN, dout, 1, Wd[lw], x, 1, NOUT);
      for (int pass = 0; pass < 2; pass++) {
        int K = nz_list(x, idx, val, pass);
        for (int ti = 0; ti < NT; ti++) tile_kernel(Ws[lw] + (size_t)ti * NIN * COLB, idx, val, K, sout + ti * TILE);
        for (int r = 0; r < NOUT; r++) { checked++; if ((int64_t)sout[r] != (int64_t)dout[r] - s) mism++; }
      }
    }
}

int main(int argc, char **argv) {
  const char *wf = 0, *af = 0, *lib = 0;
  ntok = 32; nthr = 1;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--w")) wf = argv[++i];
    else if (!strcmp(argv[i], "--a")) af = argv[++i];
    else if (!strcmp(argv[i], "--tokens")) ntok = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads")) nthr = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--lib")) lib = argv[++i];
    else if (!strcmp(argv[i], "--hot")) hot = 1;
  }
  void *h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
  if (!h || !(gemv = (gemv_t)dlsym(h, "ggml_gemv_i2_i8_s"))) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }
  FILE *f = fopen(wf, "rb");
  for (int l = 0; l < NL; l++) {
    Wd[l] = aligned_alloc(64, (size_t)NOUT * ROWB);
    if (fread(Wd[l], 1, (size_t)NOUT * ROWB, f) != (size_t)NOUT * ROWB) { fprintf(stderr, "short W\n"); return 2; }
    build_sparse(l);
  }
  fclose(f);
  f = fopen(af, "rb");
  A = aligned_alloc(64, (size_t)ntok * NL * NIN); Asum = malloc(sizeof(int32_t) * ntok * NL);
  for (int t = 0; t < ntok * NL; t++) {
    float sc;
    if (fread(A + (size_t)t * NIN, 1, NIN, f) != NIN || fread(&sc, 4, 1, f) != 1 || fread(Asum + t, 4, 1, f) != 1) { fprintf(stderr, "short A\n"); return 2; }
  }
  fclose(f);
  verify();
  pthread_t th[64];
  for (long i = 1; i < nthr; i++) pthread_create(&th[i], NULL, worker, (void *)i);
  worker((void *)0);
  for (int i = 1; i < nthr; i++) pthread_join(th[i], NULL);
  double per[3];
  for (int m = 0; m < 3; m++) per[m] = tsum[m] / reps / ntok * 1e3;   // ms per token, all 30 ffn_down
  printf("{\"variant\":\"%s\",\"hot\":%d,\"pfd\":%d,\"threads\":%d,\"tokens\":%d,\"reps\":%d,\"layers\":%d,\"shape\":[%d,%d],"
         "\"dense_bitnet_ms_tok\":%.4f,\"sparse_ms_tok\":%.4f,\"colfull_ms_tok\":%.4f,"
         "\"speedup_sparse_vs_dense\":%.3f,\"speedup_colfull_vs_dense\":%.3f,\"nonzero_col_frac\":%.4f,"
         "\"weight_MB_per_tok_dense\":%.2f,\"weight_MB_per_tok_sparse\":%.2f,\"checked\":%lld,\"mismatches\":%lld}\n",
#ifdef MULW
         "mulw",
#elif defined(GPR_MASK)
         "kmask_gpr",
#else
         "kmask_mem",
#endif
         hot, PFD, nthr, ntok, reps, NL, NOUT, NIN, per[0], per[1], per[2], per[0] / per[1], per[0] / per[2],
         (double)nz_cols / all_cols, NL * (double)NOUT * ROWB / 1e6, NL * (double)NOUT * ROWB / 1e6 * nz_cols / all_cols,
         checked, mism);
  return mism ? 1 : 0;
}
