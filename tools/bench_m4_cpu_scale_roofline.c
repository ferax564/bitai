// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// M4 Experiment 4C: real x86 CPU 1.5B batch-1 decode roofline (d=2048, L=28, hid=8192, vocab 32000).
// Random weights (speed does not depend on values), cold DRAM (0.42-0.85 GB of weights >> 32 MB L3).
//
//   XRAC body : ternary 2-bit weights, int8 pow2 activations, exact int32 accumulators.
//               dense matvec = LUT-4 (pair-of-trits 9-entry int16 table, vpshufb lo/hi bytes, int16 acc + flush)
//               sparse w2    = column axpy over the ReLU^2 nonzeros (AVX-512: bitplanes used directly as k-masks)
//               Shift-DeltaNet layers (H=32, dk=dv=64, top-16 signed trits): add/sub/shift state update
//   Head      : int8 32000x2048 (vpmaddubsw; shared by both models, the only multiply in the XRAC token path)
//   Q4_0      : llama.cpp-style Q4_0 x Q8_0 matvec, GQA 32q/8kv x 64, fp16 KV cache, SiLU-gated MLP hid 6144
//
// Build: gcc -O3 -march=native -fopenmp -std=gnu11 bench_m4_cpu_scale_roofline.c -o roof512 -lm
//        gcc -O3 -march=native -mno-avx512f -fopenmp -std=gnu11 bench_m4_cpu_scale_roofline.c -o roof2 -lm
// Modes: selftest | bw | xrac <ndn> <p> <dense|sparse> <ntok> | dnk <nlayers> <ntok> | q4 <ctx> <ntok> [i8] | det <ntok>
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#ifdef __AVX512BW__
#define RB 64
#define ISA "avx512bw"
#else
#define RB 32
#define ISA "avx2"
#endif

enum { D = 2048, NL = 28, HID = 8192, V = 32000, NH = 32, DK = 64, KNZ = 16, NMASK = 64 };
enum { QD = 3072, GH = 6144, KVH = 8 }; // Q4 model: q(2048)+k(512)+v(512), gated MLP hid, kv heads

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static long rss_mb(void) { struct rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_maxrss / 1024; }
static void *amalloc(size_t n) {
    void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
    if (!p) { fprintf(stderr, "oom %zu\n", n); exit(1); }
    memset(p, 0, n);
    return p;
}
// offline weight generation only (uses multiplies; not on the inference path)
static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
// logical ternary model: pair code c = (w0+1)*3 + (w1+1) for weights (r, 2p), (r, 2p+1)
static inline int pcode(uint64_t mid, int r, int p) { return (int)(mix64((mid << 44) ^ ((uint64_t)r << 22) ^ (uint64_t)p) % 9); }
static inline int tw(uint64_t mid, int r, int k) { int c = pcode(mid, r, k >> 1); return (k & 1) ? c % 3 - 1 : c / 3 - 1; }
static inline int32_t rsh(int32_t x, int k) { return k > 0 ? (x + (1 << (k - 1))) >> k : x; }
// shift by s of either sign, saturated to +-2^30 (random weights have no trained scale; keeps the stack UB-free)
static inline int32_t shl(int32_t x, int s) {
    int64_t v = s >= 0 ? (int64_t)x << (s > 32 ? 32 : s) : rsh(x, -s);
    return v > (1 << 30) ? (1 << 30) : (v < -(1 << 30) ? -(1 << 30) : (int32_t)v);
}
static inline int sel(int w, int x) { return w > 0 ? x : (w < 0 ? -x : 0); } // ternary "multiply" = select

// ============================================================================ dense ternary LUT-4
typedef struct { int M, K; uint64_t mid; uint8_t *w; } TMat; // w: [M/RB][K/4][RB] bytes, 2 bits/weight
// byte j of a block feeds int16 lane order produced by unpacklo/hi_epi8 + cvtepi16_epi32; placing row brow(j) there
// makes the stored int32 output come out in natural row order.
static int brow(int j) { return ((((j & 15) >= 8) * (RB / 16)) + j / 16) * 8 + (j & 7); }
static TMat tmat_new(uint64_t mid, int M, int K) {
    TMat W = {M, K, mid, amalloc((size_t)M * K / 4)};
    int nc = K / 4;
#pragma omp parallel for schedule(static)
    for (int rb = 0; rb < M / RB; rb++)
        for (int c = 0; c < nc; c++) {
            uint8_t *dst = W.w + ((size_t)rb * nc + c) * RB;
            for (int j = 0; j < RB; j++) {
                int r = rb * RB + brow(j);
                dst[j] = (uint8_t)(pcode(mid, r, 2 * c) | (pcode(mid, r, 2 * c + 1) << 4));
            }
        }
    return W;
}
// table for pair p: 16 lo bytes then 16 hi bytes of int16 entries {-1,0,1}*x0 + {-1,0,1}*x1 (adds only)
static void build_lut(const int8_t *x, int K, uint8_t *lut) {
#pragma omp for schedule(static)
    for (int p = 0; p < K / 2; p++) {
        int a = x[2 * p], b = x[2 * p + 1];
        int av[3] = {-a, 0, a}, bv[3] = {-b, 0, b};
        uint8_t *L = lut + (size_t)p * 32;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                uint16_t e = (uint16_t)(int16_t)(av[i] + bv[j]);
                L[i * 3 + j] = (uint8_t)(e & 0xFF);
                L[16 + i * 3 + j] = (uint8_t)(e >> 8);
            }
    }
}
static void tmv(const TMat *W, const uint8_t *lut, int32_t *y) {
    const int nc = W->K / 4;
#pragma omp for schedule(static)
    for (int rb = 0; rb < W->M / RB; rb++) {
        const uint8_t *w = W->w + (size_t)rb * nc * RB;
#ifdef __AVX512BW__
        const __m512i m4 = _mm512_set1_epi8(0x0F);
        __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
        for (int c0 = 0; c0 < nc; c0 += 64) { // 64 couples = 128 pairs: |sum| <= 254*128 < 2^15
            int ce = c0 + 64 < nc ? c0 + 64 : nc;
            __m512i a0 = _mm512_setzero_si512(), a1 = a0;
            for (int c = c0; c < ce; c++) {
                __m512i v = _mm512_load_si512((const void *)(w + (size_t)c * 64));
                __m512i i0 = _mm512_and_si512(v, m4), i1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), m4);
                const __m128i *L = (const __m128i *)(lut + (size_t)c * 64);
                __m512i l = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(L)), i0);
                __m512i h = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(L + 1)), i0);
                a0 = _mm512_add_epi16(a0, _mm512_unpacklo_epi8(l, h));
                a1 = _mm512_add_epi16(a1, _mm512_unpackhi_epi8(l, h));
                l = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(L + 2)), i1);
                h = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(L + 3)), i1);
                a0 = _mm512_add_epi16(a0, _mm512_unpacklo_epi8(l, h));
                a1 = _mm512_add_epi16(a1, _mm512_unpackhi_epi8(l, h));
            }
            s0 = _mm512_add_epi32(s0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0)));
            s1 = _mm512_add_epi32(s1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0, 1)));
            s2 = _mm512_add_epi32(s2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1)));
            s3 = _mm512_add_epi32(s3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1, 1)));
        }
        int32_t *o = y + rb * 64;
        _mm512_storeu_si512(o, s0); _mm512_storeu_si512(o + 16, s1);
        _mm512_storeu_si512(o + 32, s2); _mm512_storeu_si512(o + 48, s3);
#else
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
        for (int c0 = 0; c0 < nc; c0 += 64) {
            int ce = c0 + 64 < nc ? c0 + 64 : nc;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0;
            for (int c = c0; c < ce; c++) {
                __m256i v = _mm256_load_si256((const __m256i *)(w + (size_t)c * 32));
                __m256i i0 = _mm256_and_si256(v, m4), i1 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                const __m128i *L = (const __m128i *)(lut + (size_t)c * 64);
                __m256i l = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(L)), i0);
                __m256i h = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(L + 1)), i0);
                a0 = _mm256_add_epi16(a0, _mm256_unpacklo_epi8(l, h));
                a1 = _mm256_add_epi16(a1, _mm256_unpackhi_epi8(l, h));
                l = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(L + 2)), i1);
                h = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(L + 3)), i1);
                a0 = _mm256_add_epi16(a0, _mm256_unpacklo_epi8(l, h));
                a1 = _mm256_add_epi16(a1, _mm256_unpackhi_epi8(l, h));
            }
            s0 = _mm256_add_epi32(s0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0)));
            s1 = _mm256_add_epi32(s1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0, 1)));
            s2 = _mm256_add_epi32(s2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1)));
            s3 = _mm256_add_epi32(s3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1, 1)));
        }
        int32_t *o = y + rb * 32;
        _mm256_storeu_si256((__m256i *)o, s0); _mm256_storeu_si256((__m256i *)(o + 8), s1);
        _mm256_storeu_si256((__m256i *)(o + 16), s2); _mm256_storeu_si256((__m256i *)(o + 24), s3);
#endif
    }
}

// ============================================================================ sparse ternary column axpy (w2)
typedef struct { int M, K; uint64_t mid; uint32_t *pn; } SMat; // column j, group g of 32 rows: P bits, N bits
static SMat smat_new(uint64_t mid, int M, int K) {
    SMat W = {M, K, mid, amalloc((size_t)K * (M / 32) * 2 * 4)};
#pragma omp parallel for schedule(static)
    for (int j = 0; j < K; j++)
        for (int g = 0; g < M / 32; g++) {
            uint32_t P = 0, N = 0;
            for (int i = 0; i < 32; i++) {
                int w = tw(mid, g * 32 + i, j);
                P |= (uint32_t)(w > 0) << i;
                N |= (uint32_t)(w < 0) << i;
            }
            W.pn[((size_t)j * (M / 32) + g) * 2] = P;
            W.pn[((size_t)j * (M / 32) + g) * 2 + 1] = N;
        }
    return W;
}
static void smv(const SMat *W, const int32_t *idx, const int16_t *val, int nnz, int32_t *y) {
    const int G = W->M / 32;
#pragma omp for schedule(static)
    for (int t = 0; t < G / 4; t++) { // 128 rows per task, deterministic row ownership
        int g0 = t * 4;
        int32_t acc[128];
        memset(acc, 0, sizeof acc);
        for (int s = 0; s < nnz; s += 256) { // |sum of 256 int8| < 2^15
            int se = s + 256 < nnz ? s + 256 : nnz;
#ifdef __AVX512BW__
            __m512i a[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
            for (int n = s; n < se; n++) {
                __m512i xb = _mm512_set1_epi16(val[n]);
                const uint32_t *col = W->pn + ((size_t)idx[n] * G + g0) * 2;
                for (int q = 0; q < 4; q++) {
                    a[q] = _mm512_mask_add_epi16(a[q], (__mmask32)col[2 * q], a[q], xb);
                    a[q] = _mm512_mask_sub_epi16(a[q], (__mmask32)col[2 * q + 1], a[q], xb);
                }
            }
            for (int q = 0; q < 4; q++) {
                __m512i lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a[q]));
                __m512i hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a[q], 1));
                _mm512_storeu_si512(acc + 32 * q, _mm512_add_epi32(_mm512_loadu_si512(acc + 32 * q), lo));
                _mm512_storeu_si512(acc + 32 * q + 16, _mm512_add_epi32(_mm512_loadu_si512(acc + 32 * q + 16), hi));
            }
#else
            const __m256i bs = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short)0x8000);
            __m256i a[8];
            for (int q = 0; q < 8; q++) a[q] = _mm256_setzero_si256();
            for (int n = s; n < se; n++) {
                __m256i xb = _mm256_set1_epi16(val[n]);
                const uint32_t *col = W->pn + ((size_t)idx[n] * G + g0) * 2;
                for (int q = 0; q < 8; q++) {
                    uint32_t P = col[2 * (q >> 1)] >> (16 * (q & 1)), N = col[2 * (q >> 1) + 1] >> (16 * (q & 1));
                    __m256i mp = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)P), bs), bs);
                    __m256i mn = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)N), bs), bs);
                    a[q] = _mm256_sub_epi16(_mm256_add_epi16(a[q], _mm256_and_si256(mp, xb)), _mm256_and_si256(mn, xb));
                }
            }
            for (int q = 0; q < 8; q++) {
                __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a[q]));
                __m256i hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a[q], 1));
                _mm256_storeu_si256((__m256i *)(acc + 16 * q), _mm256_add_epi32(_mm256_loadu_si256((__m256i *)(acc + 16 * q)), lo));
                _mm256_storeu_si256((__m256i *)(acc + 16 * q + 8), _mm256_add_epi32(_mm256_loadu_si256((__m256i *)(acc + 16 * q + 8)), hi));
            }
#endif
        }
        memcpy(y + g0 * 32, acc, sizeof acc);
    }
}

// ============================================================================ int8 head (both models)
typedef struct { int M, K; int8_t *w; } I8Mat;
static I8Mat i8mat_new(uint64_t mid, int M, int K) {
    I8Mat W = {M, K, amalloc((size_t)M * K)};
#pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++)
        for (int k = 0; k < K; k += 8) {
            uint64_t h = mix64((mid << 44) ^ ((uint64_t)r << 20) ^ (uint64_t)k);
            for (int b = 0; b < 8; b++) W.w[(size_t)r * K + k + b] = (int8_t)((int)((h >> (8 * b)) & 0xFF) % 255 - 127);
        }
    return W;
}
static void i8mv(const I8Mat *W, const int8_t *x, int32_t *y) {
#pragma omp for schedule(static)
    for (int r = 0; r < W->M; r++) {
        const int8_t *w = W->w + (size_t)r * W->K;
        __m256i acc = _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi16(1);
        for (int k = 0; k < W->K; k += 32) {
            __m256i wv = _mm256_loadu_si256((const __m256i *)(w + k)), xv = _mm256_loadu_si256((const __m256i *)(x + k));
            __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, one));
        }
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        y[r] = _mm_cvtsi128_si32(s);
    }
}
static int argmax32(const int32_t *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

// ============================================================================ helpers: int8 pow2 quant
static int q8v(const int32_t *x, int n, int8_t *o) { // returns shift: x ~= o << sh
    int64_t am = 0;
    for (int i = 0; i < n; i++) { int64_t a = x[i] < 0 ? -(int64_t)x[i] : x[i]; if (a > am) am = a; }
    int sh = 0;
    while (am > ((int64_t)127 << sh)) sh++;
    for (int i = 0; i < n; i++) { int32_t v = rsh(x[i], sh); o[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v)); }
    return sh;
}
static int SQL[128];

// ============================================================================ Shift-DeltaNet head update
static void topk16(const int32_t *x, int *idx, int8_t *sg) { // comparisons only (quickselect), lowest index wins ties
    int32_t a[DK], c[DK];
    for (int i = 0; i < DK; i++) a[i] = c[i] = x[i] < 0 ? -x[i] : x[i];
    int lo = 0, hi = DK - 1, k = KNZ - 1; // k-th largest (0-based) by Hoare partition, descending
    while (lo < hi) {
        int32_t pv = c[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (c[i] > pv) i++;
            while (c[j] < pv) j--;
            if (i <= j) { int32_t t = c[i]; c[i] = c[j]; c[j] = t; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    int32_t thr = c[k];
    int n = 0;
    for (int i = 0; i < DK; i++) if (a[i] > thr) idx[n++] = i;
    for (int i = 0; i < DK && n < KNZ; i++) if (a[i] == thr) idx[n++] = i;
    for (int s = 0; s < KNZ; s++) sg[s] = x[idx[s]] >= 0 ? 1 : -1;
}
// S: DK x DK int32. k1: decay shift (0 = none). bj: beta shift (>=5 -> beta 0). y = (sum q rows) >> 4
static void dn_head(int32_t *S, const int *ki, const int8_t *ks, const int *qi, const int8_t *qs, const int32_t *v,
                    int k1, int bj, int32_t *y) {
    if (k1) {
        const int32_t r = 1 << (k1 - 1);
        for (int e = 0; e < DK * DK; e++) S[e] -= (S[e] + r) >> k1;
    }
    int32_t vo[DK] = {0}, dl[DK];
    for (int i = 0; i < KNZ; i++) {
        const int32_t *row = S + ki[i] * DK;
        if (ks[i] > 0) for (int j = 0; j < DK; j++) vo[j] += row[j];
        else for (int j = 0; j < DK; j++) vo[j] -= row[j];
    }
    for (int j = 0; j < DK; j++) dl[j] = bj >= 5 ? 0 : rsh(v[j] - rsh(vo[j], 4), bj);
    for (int i = 0; i < KNZ; i++) {
        int32_t *row = S + ki[i] * DK;
        if (ks[i] > 0) for (int j = 0; j < DK; j++) row[j] += dl[j];
        else for (int j = 0; j < DK; j++) row[j] -= dl[j];
    }
    int32_t yo[DK] = {0};
    for (int i = 0; i < KNZ; i++) {
        const int32_t *row = S + qi[i] * DK;
        if (qs[i] > 0) for (int j = 0; j < DK; j++) yo[j] += row[j];
        else for (int j = 0; j < DK; j++) yo[j] -= row[j];
    }
    for (int j = 0; j < DK; j++) y[j] = rsh(yo[j], 4);
}

// ============================================================================ XRAC-v2 1.5B integer model
typedef struct {
    int ndn, sparse;
    double p;
    int isdn[NL];
    TMat wmix[NL], wg[NL], wo[NL], w1[NL], w2d[NL];
    SMat w2s[NL];
    I8Mat head, emb;
    uint64_t *mask; // [NMASK][NL][HID/64]
    int32_t *h[NL], *S[NL];
    // scratch
    int32_t *x, *y, *y2, *g, *o, *idx, *logits;
    int16_t *val;
    int8_t *x8;
    uint8_t *lut;
    int sh, nnz;
    long nnz_tot;
} XM;

static XM xm_new(int ndn, double p, int need_dense, int need_sparse) {
    XM m;
    memset(&m, 0, sizeof m);
    m.ndn = ndn; m.p = p;
    for (int l = 0; l < NL; l++) {
        m.isdn[l] = ndn > 0 && (l % (NL / ndn)) == (NL / ndn) - 1 && l / (NL / ndn) < ndn;
        uint64_t b = 100 + 10 * l;
        m.wmix[l] = tmat_new(b, m.isdn[l] ? 3 * D + 64 : 3 * D, D);
        if (m.isdn[l]) m.wg[l] = tmat_new(b + 1, D, D);
        m.wo[l] = tmat_new(b + 2, D, D);
        m.w1[l] = tmat_new(b + 3, HID, D);
        if (need_dense) m.w2d[l] = tmat_new(b + 4, D, HID);
        if (need_sparse) m.w2s[l] = smat_new(b + 4, D, HID); // same logical matrix as w2d
        m.h[l] = amalloc(D * 4);
        if (m.isdn[l]) m.S[l] = amalloc((size_t)NH * DK * DK * 4);
    }
    m.head = i8mat_new(7, V, D);
    m.emb = i8mat_new(8, V, D);
    m.mask = amalloc((size_t)NMASK * NL * HID / 8);
    for (size_t i = 0; i < (size_t)NMASK * NL * HID; i++)
        if (p > 0 && (double)(mix64(0xABCDEFull ^ i) >> 11) * 0x1.0p-53 < p) m.mask[i / 64] |= 1ull << (i % 64);
    m.x = amalloc(D * 4); m.y = amalloc((3 * D + 64) * 4); m.y2 = amalloc(HID * 4); m.g = amalloc(D * 4); m.o = amalloc(D * 4);
    m.idx = amalloc(HID * 4); m.val = amalloc(HID * 2); m.x8 = amalloc(HID); m.lut = amalloc(HID / 2 * 32);
    m.logits = amalloc(V * 4);
    for (int i = 0; i < 128; i++) SQL[i] = i * i; // offline table build
    return m;
}
static void xm_reset(XM *m) {
    for (int l = 0; l < NL; l++) {
        memset(m->h[l], 0, D * 4);
        if (m->isdn[l]) memset(m->S[l], 0, (size_t)NH * DK * DK * 4);
    }
    m->nnz_tot = 0;
}
#define ESD (-8) // output shift for fan-in 2048 (~1/sqrt(K)/8): keeps the random-weight residual bounded
#define ESH (-9) // fan-in 8192
static int step_xrac(XM *m, int tok, int t) {
#pragma omp parallel
    {
#pragma omp single
        for (int i = 0; i < D; i++) m->x[i] = (int32_t)m->emb.w[(size_t)tok * D + i] << 10;
        for (int l = 0; l < NL; l++) {
#pragma omp single
            m->sh = q8v(m->x, D, m->x8);
            build_lut(m->x8, D, m->lut);
            tmv(&m->wmix[l], m->lut, m->y);
            if (!m->isdn[l]) {
#pragma omp single
                {
                    int s = m->sh + ESD;
                    int32_t *h = m->h[l];
                    for (int i = 0; i < D; i++) {
                        int32_t f = shl(m->y[i], s), c = shl(m->y[D + i], s), g = shl(m->y[2 * D + i], s);
                        int32_t u = c > (2 << 16) ? (2 << 16) : (c < -(2 << 16) ? -(2 << 16) : c);
                        int k = 1 + ((f >> 13) & 7);
                        h[i] += rsh(u - h[i], k);
                        int j = (g >> 14) & 3;
                        m->o[i] = j == 3 ? 0 : rsh(h[i], j);
                    }
                    m->sh = q8v(m->o, D, m->x8);
                }
            } else {
                tmv(&m->wg[l], m->lut, m->g); // gate shares the mixer input LUT
                int s = m->sh + ESD;
#pragma omp for schedule(static)
                for (int hh = 0; hh < NH; hh++) {
                    int32_t qr[DK], kr[DK], v[DK];
                    int ki[KNZ], qi[KNZ];
                    int8_t ks[KNZ], qs[KNZ];
                    for (int j = 0; j < DK; j++) {
                        qr[j] = shl(m->y[hh * DK + j], s);
                        kr[j] = shl(m->y[D + hh * DK + j], s);
                        int32_t vv = shl(m->y[2 * D + hh * DK + j], s);
                        v[j] = vv > (2 << 16) ? (2 << 16) : (vv < -(2 << 16) ? -(2 << 16) : vv);
                    }
                    topk16(kr, ki, ks);
                    topk16(qr, qi, qs);
                    int k1 = 4 + ((shl(m->y[3 * D + hh], s) >> 12) & 3);
                    int bj = (shl(m->y[3 * D + 32 + hh], s) >> 12) & 7;
                    dn_head(m->S[l] + (size_t)hh * DK * DK, ki, ks, qi, qs, v, k1, bj, m->o + hh * DK);
                }
#pragma omp single
                {
                    for (int i = 0; i < D; i++) {
                        int j = (shl(m->g[i], s) >> 14) & 3;
                        m->o[i] = j == 3 ? 0 : rsh(m->o[i], j);
                    }
                    m->sh = q8v(m->o, D, m->x8);
                }
            }
            build_lut(m->x8, D, m->lut);
            tmv(&m->wo[l], m->lut, m->y);
#pragma omp single
            {
                int s = m->sh + ESD;
                for (int i = 0; i < D; i++) m->x[i] += shl(m->y[i], s);
                m->sh = q8v(m->x, D, m->x8);
            }
            build_lut(m->x8, D, m->lut);
            tmv(&m->w1[l], m->lut, m->y2);
#pragma omp single
            {
                int s = m->sh + ESD;
                for (int i = 0; i < HID; i++) { int32_t z = shl(m->y2[i], s); m->y2[i] = z > 0 ? z : 0; }
                int shz = q8v(m->y2, HID, m->x8);
                for (int i = 0; i < HID; i++) m->y2[i] = SQL[(uint8_t)m->x8[i]]; // ReLU^2 = square LUT on int8 code
                int s2 = q8v(m->y2, HID, m->x8);
                (void)s2;
                m->sh = shz; // shortcut: random weights, keep z-scale (true z^2 scale = s2+2shz-16 overflows untrained)
                if (m->p > 0) {
                    const uint64_t *mk = m->mask + ((size_t)(t % NMASK) * NL + l) * (HID / 64);
                    for (int i = 0; i < HID; i++) {
                        int on = mk[i / 64] >> (i % 64) & 1;
                        m->x8[i] = on ? (m->x8[i] ? m->x8[i] : 1) : 0; // replay mask: exactly the masked units fire
                    }
                }
                int n = 0;
                if (m->sparse) {
                    for (int i = 0; i < HID; i++) if (m->x8[i]) { m->idx[n] = i; m->val[n] = m->x8[i]; n++; }
                } else {
                    for (int i = 0; i < HID; i++) n += m->x8[i] != 0;
                }
                m->nnz = n;
                m->nnz_tot += n;
            }
            if (m->sparse) smv(&m->w2s[l], m->idx, m->val, m->nnz, m->y);
            else {
                build_lut(m->x8, HID, m->lut);
                tmv(&m->w2d[l], m->lut, m->y);
            }
#pragma omp single
            {
                int s = m->sh + ESH;
                for (int i = 0; i < D; i++) m->x[i] += shl(m->y[i], s);
            }
        }
#pragma omp single
        q8v(m->x, D, m->x8);
        i8mv(&m->head, m->x8, m->logits);
    }
    return argmax32(m->logits, V);
}

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001B3ull;
    return h;
}
static uint64_t run_xrac(XM *m, int ntok, int warm, double *ms, int threads) {
    omp_set_num_threads(threads);
    xm_reset(m);
    uint64_t hsh = 0xCBF29CE484222325ull;
    int tok = 1;
    double t0 = 0;
    for (int t = 0; t < warm + ntok; t++) {
        if (t == warm) t0 = now();
        tok = step_xrac(m, tok, t);
        hsh = fnv(hsh, m->logits, V * 4);
        hsh = fnv(hsh, &tok, 4);
    }
    *ms = (now() - t0) * 1e3 / ntok;
    for (int l = 0; l < NL; l++) {
        hsh = fnv(hsh, m->h[l], D * 4);
        if (m->isdn[l]) hsh = fnv(hsh, m->S[l], (size_t)NH * DK * DK * 4);
    }
    return hsh;
}
static size_t xm_bytes(const XM *m) {
    size_t b = (size_t)V * D; // head
    for (int l = 0; l < NL; l++) {
        b += (size_t)m->wmix[l].M * D / 4 + (size_t)D * D / 4 + (size_t)HID * D / 4 + (size_t)D * HID / 4;
        if (m->isdn[l]) b += (size_t)D * D / 4;
    }
    return b;
}

// ============================================================================ Q4_0 transformer baseline
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[16]; } BQ4;
typedef struct { float d; int8_t qs[32]; } BQ8;
typedef struct { int M, K; BQ4 *w; } Q4Mat;
static Q4Mat q4_new(uint64_t mid, int M, int K) {
    Q4Mat W = {M, K, amalloc((size_t)M * (K / 32) * sizeof(BQ4))};
#pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++)
        for (int b = 0; b < K / 32; b++) {
            BQ4 *q = &W.w[(size_t)r * (K / 32) + b];
            uint64_t h0 = mix64((mid << 44) ^ ((uint64_t)r << 20) ^ (uint64_t)b), h1 = mix64(h0);
            memcpy(q->qs, &h0, 8);
            memcpy(q->qs + 8, &h1, 8);
            q->d = _cvtss_sh(0.002f + (float)(h0 & 0xFF) * 1e-5f, 0);
        }
    return W;
}
static void quant_q8(const float *x, int K, BQ8 *o) {
    for (int b = 0; b < K / 32; b++) {
        float am = 0;
        for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(x[b * 32 + i]));
        float d = am / 127.f, id = d ? 1.f / d : 0.f;
        o[b].d = d;
        for (int i = 0; i < 32; i++) o[b].qs[i] = (int8_t)lrintf(x[b * 32 + i] * id);
    }
}
static void q4mv(const Q4Mat *W, const BQ8 *x, float *y) {
    const int nb = W->K / 32;
#pragma omp for schedule(static)
    for (int r = 0; r < W->M; r++) {
        const BQ4 *w = W->w + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        const __m256i m4 = _mm256_set1_epi8(0x0F), e8 = _mm256_set1_epi8(8), one = _mm256_set1_epi16(1);
        for (int b = 0; b < nb; b++) {
            __m128i t = _mm_loadu_si128((const __m128i *)w[b].qs);
            __m256i qw = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(t), _mm_srli_epi16(t, 4), 1), m4);
            qw = _mm256_sub_epi8(qw, e8);
            __m256i qx = _mm256_loadu_si256((const __m256i *)x[b].qs);
            __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qx, qw)), one);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w[b].d) * x[b].d), _mm256_cvtepi32_ps(dot), acc);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        y[r] = _mm_cvtss_f32(s);
    }
}
static inline __m256 exp256(__m256 x) { // Cephes expf, x <= 0 here
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.f));
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500E-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894E-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459E-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201E-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}
typedef struct {
    int ctx;
    Q4Mat wqkv[NL], wo[NL], wgu[NL], wd[NL];
    I8Mat head, emb;
    int kv8;               // 0: fp16 KV cache, 1: int8 KV cache + per-(layer,head,token) fp32 scale
    uint16_t *Kc, *Vc;     // [NL][KVH][ctx][64] (fp16)
    int8_t *K8, *V8;       // [NL][KVH][ctx][64] (int8)
    float *Ks, *Vs;        // [NL][KVH][ctx]     (int8 scales)
    float *x, *xn, *qkv, *att, *tmp, *gu, *sc, *part;
    BQ8 *xq;
    int8_t *x8;
    int32_t *logits;
} QM;
#define TC 512
static QM qm_new(int ctx, int kv8) {
    QM m;
    memset(&m, 0, sizeof m);
    m.ctx = ctx;
    m.kv8 = kv8;
    for (int l = 0; l < NL; l++) {
        uint64_t b = 1000 + 10 * l;
        m.wqkv[l] = q4_new(b, QD, D); m.wo[l] = q4_new(b + 1, D, D);
        m.wgu[l] = q4_new(b + 2, 2 * GH, D); m.wd[l] = q4_new(b + 3, D, GH);
    }
    m.head = i8mat_new(7, V, D);
    m.emb = i8mat_new(8, V, D);
    size_t kvn = (size_t)NL * KVH * ctx * 64;
    if (kv8) {
        m.K8 = aligned_alloc(64, kvn); m.V8 = aligned_alloc(64, kvn);
        m.Ks = aligned_alloc(64, kvn / 64 * 4); m.Vs = aligned_alloc(64, kvn / 64 * 4);
        if (!m.K8 || !m.V8 || !m.Ks || !m.Vs) { fprintf(stderr, "oom kv\n"); exit(1); }
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < kvn; i++) {
            m.K8[i] = (int8_t)((int)(mix64(i) % 255) - 127);
            m.V8[i] = (int8_t)((int)(mix64(~i) % 255) - 127);
            if ((i & 63) == 0) m.Ks[i / 64] = m.Vs[i / 64] = 1.f / 254;
        }
    } else {
        m.Kc = aligned_alloc(64, kvn * 2);
        m.Vc = aligned_alloc(64, kvn * 2);
        if (!m.Kc || !m.Vc) { fprintf(stderr, "oom kv\n"); exit(1); }
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < kvn; i++) {
            m.Kc[i] = (uint16_t)(0x3000 | (mix64(i) & 0x3FF) | ((i & 1) << 15)); // small +-fp16 values
            m.Vc[i] = (uint16_t)(0x3000 | (mix64(~i) & 0x3FF) | ((i & 2) << 14));
        }
    }
    m.x = amalloc(D * 4); m.xn = amalloc(GH * 4); m.qkv = amalloc(QD * 4); m.att = amalloc(D * 4); m.tmp = amalloc(D * 4);
    m.gu = amalloc(2 * GH * 4); m.sc = amalloc((size_t)NH * ctx * 4);
    m.part = amalloc((size_t)((ctx + TC - 1) / TC) * NH * 64 * 4);
    m.xq = amalloc(GH / 32 * sizeof(BQ8)); m.x8 = amalloc(D); m.logits = amalloc(V * 4);
    return m;
}
static void rmsnorm(const float *x, float *o, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.f / sqrtf((float)(s / n) + 1e-5f);
    for (int i = 0; i < n; i++) o[i] = x[i] * r;
}
// load one cached 64-wide K or V row (row = (l*KVH + kh)*ctx + t) as 8 fp32 vectors
static inline void ldrow(const QM *m, int isv, size_t row, __m256 *o) {
    if (m->kv8) {
        const int8_t *p = (isv ? m->V8 : m->K8) + row * 64;
        __m256 s = _mm256_set1_ps((isv ? m->Vs : m->Ks)[row]);
        for (int i = 0; i < 8; i++)
            o[i] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 8 * i)))), s);
    } else {
        const uint16_t *p = (isv ? m->Vc : m->Kc) + row * 64;
        for (int i = 0; i < 8; i++) o[i] = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p + 8 * i)));
    }
}
static void attn(QM *m, int l) {
    const int ctx = m->ctx, nch = (ctx + TC - 1) / TC;
    const float *q = m->qkv;
#pragma omp for collapse(2) schedule(static)
    for (int kh = 0; kh < KVH; kh++)
        for (int ch = 0; ch < nch; ch++) {
            int te = (ch + 1) * TC < ctx ? (ch + 1) * TC : ctx;
            for (int t = ch * TC; t < te; t++) {
                __m256 kf[8];
                ldrow(m, 0, ((size_t)l * KVH + kh) * ctx + t, kf);
                for (int gq = 0; gq < NH / KVH; gq++) {
                    int h = kh * (NH / KVH) + gq;
                    __m256 a = _mm256_setzero_ps();
                    for (int i = 0; i < 8; i++) a = _mm256_fmadd_ps(kf[i], _mm256_loadu_ps(q + h * 64 + 8 * i), a);
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    m->sc[(size_t)h * ctx + t] = _mm_cvtss_f32(s) * 0.125f;
                }
            }
        }
#pragma omp for schedule(static)
    for (int h = 0; h < NH; h++) {
        float *s = m->sc + (size_t)h * ctx, mx = -1e30f;
        for (int t = 0; t < ctx; t++) mx = fmaxf(mx, s[t]);
        __m256 sum = _mm256_setzero_ps(), mv = _mm256_set1_ps(mx);
        int t = 0;
        for (; t + 8 <= ctx; t += 8) {
            __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + t), mv));
            _mm256_storeu_ps(s + t, e);
            sum = _mm256_add_ps(sum, e);
        }
        float tot = 0, buf[8];
        _mm256_storeu_ps(buf, sum);
        for (int i = 0; i < 8; i++) tot += buf[i];
        for (; t < ctx; t++) { s[t] = expf(s[t] - mx); tot += s[t]; }
        float inv = 1.f / tot;
        for (t = 0; t < ctx; t++) s[t] *= inv;
    }
#pragma omp for collapse(2) schedule(static)
    for (int kh = 0; kh < KVH; kh++)
        for (int ch = 0; ch < nch; ch++) {
            __m256 acc[NH / KVH][8];
            for (int gq = 0; gq < NH / KVH; gq++)
                for (int i = 0; i < 8; i++) acc[gq][i] = _mm256_setzero_ps();
            int te = (ch + 1) * TC < ctx ? (ch + 1) * TC : ctx;
            for (int t = ch * TC; t < te; t++) {
                __m256 vf[8];
                ldrow(m, 1, ((size_t)l * KVH + kh) * ctx + t, vf);
                for (int gq = 0; gq < NH / KVH; gq++) {
                    __m256 p = _mm256_set1_ps(m->sc[(size_t)(kh * (NH / KVH) + gq) * ctx + t]);
                    for (int i = 0; i < 8; i++) acc[gq][i] = _mm256_fmadd_ps(p, vf[i], acc[gq][i]);
                }
            }
            for (int gq = 0; gq < NH / KVH; gq++)
                for (int i = 0; i < 8; i++)
                    _mm256_storeu_ps(m->part + ((size_t)ch * NH + kh * (NH / KVH) + gq) * 64 + 8 * i, acc[gq][i]);
        }
#pragma omp for schedule(static)
    for (int h = 0; h < NH; h++)
        for (int i = 0; i < 64; i++) {
            float s = 0;
            for (int ch = 0; ch < nch; ch++) s += m->part[((size_t)ch * NH + h) * 64 + i];
            m->att[h * 64 + i] = s;
        }
}
static int step_q4(QM *m, int tok) {
    const int pos = m->ctx - 1;
#pragma omp parallel
    {
#pragma omp single
        for (int i = 0; i < D; i++) m->x[i] = m->emb.w[(size_t)tok * D + i] * (1.f / 127);
        for (int l = 0; l < NL; l++) {
#pragma omp single
            { rmsnorm(m->x, m->xn, D); quant_q8(m->xn, D, m->xq); }
            q4mv(&m->wqkv[l], m->xq, m->qkv);
#pragma omp single
            for (int kh = 0; kh < KVH; kh++) {
                size_t row = ((size_t)l * KVH + kh) * m->ctx + pos;
                const float *kn = m->qkv + D + kh * 64, *vn = m->qkv + D + 512 + kh * 64;
                if (m->kv8) { // per-row absmax int8 (Q8_0-style KV)
                    float ka = 1e-12f, va = 1e-12f;
                    for (int i = 0; i < 64; i++) { ka = fmaxf(ka, fabsf(kn[i])); va = fmaxf(va, fabsf(vn[i])); }
                    m->Ks[row] = ka / 127; m->Vs[row] = va / 127;
                    for (int i = 0; i < 64; i++) {
                        m->K8[row * 64 + i] = (int8_t)lrintf(kn[i] * 127 / ka);
                        m->V8[row * 64 + i] = (int8_t)lrintf(vn[i] * 127 / va);
                    }
                } else
                    for (int i = 0; i < 64; i++) {
                        m->Kc[row * 64 + i] = _cvtss_sh(kn[i], 0);
                        m->Vc[row * 64 + i] = _cvtss_sh(vn[i], 0);
                    }
            }
            attn(m, l);
#pragma omp single
            quant_q8(m->att, D, m->xq);
            q4mv(&m->wo[l], m->xq, m->tmp);
#pragma omp single
            {
                for (int i = 0; i < D; i++) m->x[i] += m->tmp[i];
                rmsnorm(m->x, m->xn, D);
                quant_q8(m->xn, D, m->xq);
            }
            q4mv(&m->wgu[l], m->xq, m->gu);
#pragma omp single
            {
                for (int i = 0; i < GH; i++) { float g = m->gu[i]; m->xn[i] = g / (1.f + expf(-g)) * m->gu[GH + i]; }
                quant_q8(m->xn, GH, m->xq);
            }
            q4mv(&m->wd[l], m->xq, m->tmp);
#pragma omp single
            for (int i = 0; i < D; i++) m->x[i] += m->tmp[i];
        }
#pragma omp single
        {
            rmsnorm(m->x, m->xn, D);
            float am = 0;
            for (int i = 0; i < D; i++) am = fmaxf(am, fabsf(m->xn[i]));
            for (int i = 0; i < D; i++) m->x8[i] = (int8_t)lrintf(m->xn[i] * 127.f / (am + 1e-12f));
        }
        i8mv(&m->head, m->x8, m->logits);
    }
    return argmax32(m->logits, V);
}

// ============================================================================ modes
static int selftest(void) {
    int bad = 0;
    int8_t *x = amalloc(HID);
    for (int i = 0; i < HID; i++) x[i] = (int8_t)((int)(mix64(77 + i) % 255) - 127);
    for (int i = 0; i < 4; i++) x[i] = (int8_t)(i & 1 ? -127 : 127); // extremes
    uint8_t *lut = amalloc(HID / 2 * 32);
    int32_t *y = amalloc(HID * 4), *y2 = amalloc(HID * 4);
    // 1. dense LUT matvec == scalar select-adder, two shapes
    int shapes[2][2] = {{4 * RB, D}, {2 * RB, HID}};
    for (int s = 0; s < 2; s++) {
        TMat W = tmat_new(5 + s, shapes[s][0], shapes[s][1]);
#pragma omp parallel
        { build_lut(x, W.K, lut); tmv(&W, lut, y); }
        for (int r = 0; r < W.M; r++) {
            int32_t ref = 0;
            for (int k = 0; k < W.K; k++) ref += sel(tw(W.mid, r, k), x[k]);
            if (ref != y[r]) { bad++; if (bad < 5) fprintf(stderr, "tmv r%d %d != %d\n", r, y[r], ref); }
        }
        free(W.w);
    }
    // 2. sparse column axpy == scalar == dense LUT on the same logical w2
    TMat Wd = tmat_new(9, D, HID);
    SMat Ws = smat_new(9, D, HID);
    int32_t *idx = amalloc(HID * 4);
    int16_t *val = amalloc(HID * 2);
    int8_t *z = amalloc(HID);
    int n = 0;
    for (int i = 0; i < HID; i++) {
        z[i] = (mix64(5000 + i) % 5 == 0) ? (int8_t)(1 + mix64(9000 + i) % 127) : 0;
        if (z[i]) { idx[n] = i; val[n] = z[i]; n++; }
    }
#pragma omp parallel
    { smv(&Ws, idx, val, n, y); build_lut(z, HID, lut); tmv(&Wd, lut, y2); }
    for (int r = 0; r < D; r++) {
        int32_t ref = 0;
        for (int k = 0; k < HID; k++) ref += sel(tw(9, r, k), z[k]);
        if (ref != y[r] || ref != y2[r]) { bad++; if (bad < 10) fprintf(stderr, "smv r%d %d/%d != %d\n", r, y[r], y2[r], ref); }
    }
    // 3. int8 head == scalar
    I8Mat H = i8mat_new(3, 256, D);
#pragma omp parallel
    i8mv(&H, x, y);
    for (int r = 0; r < 256; r++) {
        int32_t ref = 0;
        for (int k = 0; k < D; k++) ref += H.w[(size_t)r * D + k] * x[k];
        if (ref != y[r]) bad++;
    }
    // 4. Q4_0 dot ~ float reference; 5. exp256 accuracy
    Q4Mat Q = q4_new(4, 64, D);
    float *xf = amalloc(D * 4), *yf = amalloc(64 * 4);
    for (int i = 0; i < D; i++) xf[i] = (float)((int)(mix64(i + 3) % 2001) - 1000) / 500.f;
    BQ8 *xq = amalloc(D / 32 * sizeof(BQ8));
    quant_q8(xf, D, xq);
#pragma omp parallel
    q4mv(&Q, xq, yf);
    double qerr = 0;
    for (int r = 0; r < 64; r++) {
        double ref = 0, sc = 0;
        for (int b = 0; b < D / 32; b++) {
            const BQ4 *w = &Q.w[(size_t)r * (D / 32) + b];
            for (int i = 0; i < 32; i++) {
                int q = (i < 16 ? (w->qs[i] & 15) : (w->qs[i - 16] >> 4)) - 8;
                ref += (double)_cvtsh_ss(w->d) * q * xq[b].d * xq[b].qs[i];
                sc += fabs((double)_cvtsh_ss(w->d) * q * xq[b].d * xq[b].qs[i]);
            }
        }
        qerr = fmax(qerr, fabs(ref - yf[r]) / (sc + 1e-9));
    }
    float ein[8] = {0, -0.5f, -1, -3.3f, -10, -20, -50, -80}, eo[8];
    _mm256_storeu_ps(eo, exp256(_mm256_loadu_ps(ein)));
    double eerr = 0;
    for (int i = 0; i < 8; i++) eerr = fmax(eerr, fabs(eo[i] - expf(ein[i])) / expf(ein[i]));
    if (qerr > 1e-5 || eerr > 1e-6) bad++;
    // 6. Shift-DeltaNet state stays bounded over 4096 random steps (contraction, no int32 overflow)
    int32_t *S = amalloc(DK * DK * 4), v[DK], qr[DK], kr[DK], yo[DK];
    int ki[KNZ], qi[KNZ];
    int8_t ks[KNZ], qs[KNZ];
    int64_t smax = 0;
    for (int t = 0; t < 4096; t++) {
        for (int j = 0; j < DK; j++) {
            v[j] = (int32_t)(mix64(t * 131 + j) % (4 << 16)) - (2 << 16);
            kr[j] = (int32_t)(mix64(t * 977 + j + 1) % 20001) - 10000;
            qr[j] = (int32_t)(mix64(t * 571 + j + 2) % 20001) - 10000;
        }
        topk16(kr, ki, ks);
        topk16(qr, qi, qs);
        dn_head(S, ki, ks, qi, qs, v, (int)(mix64(t) % 9), (int)(mix64(t + 5) % 6), yo);
        for (int e = 0; e < DK * DK; e++) { int64_t a = S[e] < 0 ? -(int64_t)S[e] : S[e]; if (a > smax) smax = a; }
    }
    printf("{\"mode\":\"selftest\",\"isa\":\"%s\",\"rb\":%d,\"mismatches\":%d,\"q4_rel_err\":%.2e,\"exp_rel_err\":%.2e,"
           "\"dn_max_abs_S_4096_steps\":%ld,\"dn_bound_pct_int32\":%.4f,\"pass\":%s}\n",
           ISA, RB, bad, qerr, eerr, (long)smax, 100.0 * smax / 2147483648.0, (bad == 0 && smax < (1L << 30)) ? "true" : "false");
    return bad != 0;
}

static void bw(void) {
    size_t n = (size_t)1 << 29; // 4 GiB of int64
    int64_t *a = aligned_alloc(64, n * 8);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) a[i] = (int64_t)i;
    int tcs[2] = {1, omp_get_max_threads()};
    for (int ti = 0; ti < 2; ti++) {
        omp_set_num_threads(tcs[ti]);
        double best = 1e9;
        int64_t s = 0;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now();
#pragma omp parallel for reduction(+ : s) schedule(static)
            for (size_t i = 0; i < n; i++) s += a[i];
            best = fmin(best, now() - t0);
        }
        printf("{\"mode\":\"bw\",\"threads\":%d,\"read_GBps\":%.2f,\"chk\":%ld}\n", tcs[ti], n * 8 / best / 1e9, (long)(s & 0xFFFF));
    }
    omp_set_num_threads(tcs[1]);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "selftest";
    int T = omp_get_max_threads();
    if (!strcmp(mode, "selftest")) return selftest();
    if (!strcmp(mode, "bw")) { bw(); return 0; }
    if (!strcmp(mode, "xrac")) {
        int ndn = atoi(argv[2]), ntok = atoi(argv[5]);
        double p = atof(argv[3]);
        int sparse = !strcmp(argv[4], "sparse");
        double tb = now();
        XM m = xm_new(ndn, p, !sparse, sparse);
        m.sparse = sparse;
        double build = now() - tb, ms;
        uint64_t h = run_xrac(&m, ntok, 3, &ms, T);
        printf("{\"mode\":\"xrac\",\"isa\":\"%s\",\"threads\":%d,\"ndn\":%d,\"p\":%.3f,\"kernel\":\"%s\",\"ntok\":%d,"
               "\"ms_per_tok\":%.3f,\"tok_s\":%.2f,\"weight_MB\":%.1f,\"eff_GBps_dense_bytes\":%.2f,\"w2_active_frac\":%.4f,"
               "\"rss_MB\":%ld,\"build_s\":%.1f,\"hash\":\"%016lx\"}\n",
               ISA, T, ndn, p, argv[4], ntok, ms, 1e3 / ms, xm_bytes(&m) / 1e6, xm_bytes(&m) / (ms * 1e-3) / 1e9,
               (double)m.nnz_tot / ((double)(ntok + 3) * NL * HID), rss_mb(), build, (unsigned long)h);
        return 0;
    }
    if (!strcmp(mode, "dnk")) { // isolated Shift-DeltaNet state kernel cost (nl layers, H=32 heads each)
        int nl = atoi(argv[2]), ntok = atoi(argv[3]);
        int32_t *S = amalloc((size_t)nl * NH * DK * DK * 4), *v = amalloc((size_t)nl * D * 4), *qr = amalloc((size_t)nl * D * 4),
                *kr = amalloc((size_t)nl * D * 4), *yo = amalloc((size_t)nl * D * 4);
        double acc = 0;
        for (int t = 0; t < ntok + 5; t++) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < nl * D; i++) {
                v[i] = (int32_t)(mix64((uint64_t)t * 7919 + i) % (4 << 16)) - (2 << 16);
                kr[i] = (int32_t)(mix64((uint64_t)t * 104729 + i) % 20001) - 10000;
                qr[i] = (int32_t)(mix64((uint64_t)t * 1299709 + i) % 20001) - 10000;
            }
            double ts = now();
#pragma omp parallel for schedule(static)
            for (int lh = 0; lh < nl * NH; lh++) {
                int ki[KNZ], qi[KNZ];
                int8_t ks[KNZ], qs[KNZ];
                topk16(kr + lh * DK, ki, ks);
                topk16(qr + lh * DK, qi, qs);
                dn_head(S + (size_t)lh * DK * DK, ki, ks, qi, qs, v + lh * DK, 5, 2, yo + lh * DK);
            }
            if (t >= 5) acc += now() - ts;
        }
        printf("{\"mode\":\"dnk\",\"threads\":%d,\"layers\":%d,\"state_MB\":%.2f,\"us_per_tok\":%.2f}\n", T, nl, nl * NH * DK * DK * 4 / 1e6, acc * 1e6 / ntok);
        return 0;
    }
    if (!strcmp(mode, "q4")) {
        int ctx = atoi(argv[2]), ntok = atoi(argv[3]), kv8 = argc > 4 && !strcmp(argv[4], "i8");
        double tb = now();
        QM m = qm_new(ctx, kv8);
        double build = now() - tb;
        int tok = 1;
        for (int t = 0; t < 2; t++) tok = step_q4(&m, tok);
        double t0 = now();
        for (int t = 0; t < ntok; t++) tok = step_q4(&m, tok);
        double ms = (now() - t0) * 1e3 / ntok;
        double wmb = 0;
        for (int l = 0; l < NL; l++) wmb += ((double)QD * D + D * D + 2.0 * GH * D + (double)D * GH) / 32 * 18;
        wmb = (wmb + (double)V * D) / 1e6;
        double kvmb = (double)NL * KVH * ctx * 2 * (kv8 ? 64 + 4 : 64 * 2) / 1e6;
        printf("{\"mode\":\"q4\",\"kv\":\"%s\",\"threads\":%d,\"ctx\":%d,\"ntok\":%d,\"ms_per_tok\":%.3f,\"tok_s\":%.2f,\"weight_MB\":%.1f,"
               "\"kv_MB\":%.1f,\"eff_GBps\":%.2f,\"rss_MB\":%ld,\"build_s\":%.1f,\"tok\":%d}\n",
               kv8 ? "int8" : "fp16", T, ctx, ntok, ms, 1e3 / ms, wmb, kvmb, (wmb + kvmb) / 1e3 / (ms * 1e-3), rss_mb(), build, tok);
        return 0;
    }
    if (!strcmp(mode, "det")) { // bit-exactness: 1 vs T threads, sparse vs dense kernel, (and across ISA builds)
        int ntok = atoi(argv[2]);
        XM m = xm_new(7, 0.20, 1, 1);
        double ms1, ms2, ms3;
        m.sparse = 1;
        uint64_t hT = run_xrac(&m, ntok, 0, &ms1, T);
        uint64_t h1 = run_xrac(&m, ntok, 0, &ms2, 1);
        m.sparse = 0;
        uint64_t hd = run_xrac(&m, ntok, 0, &ms3, T);
        printf("{\"mode\":\"det\",\"isa\":\"%s\",\"ntok\":%d,\"hash_sparse_T%d\":\"%016lx\",\"hash_sparse_T1\":\"%016lx\","
               "\"hash_dense_T%d\":\"%016lx\",\"threads_match\":%s,\"dense_sparse_match\":%s,\"ms_T1\":%.2f,\"ms_T%d\":%.2f}\n",
               ISA, ntok, T, (unsigned long)hT, (unsigned long)h1, T, (unsigned long)hd, hT == h1 ? "true" : "false",
               hT == hd ? "true" : "false", ms2, T, ms1);
        return 0;
    }
    fprintf(stderr, "unknown mode\n");
    return 2;
}
