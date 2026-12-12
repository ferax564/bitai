// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
//
// M12 zero-training CPU kernel microbench (Fable 5.2 direction review, Track 2 "unlocks dyadic decay").
// Batch-1 dense DeltaNet recurrence step at 2B-class width: H=16 heads, d_k=d_v=128, NL layers (default 30),
// so the state working set is NL*16*128*128*4 B = 30 MB FP32 vs 15 MB INT16 (cold w.r.t. L2, ~L3-sized).
//
// Per head and step (all kernels, same inputs, same two-pass structure):
//   pass 1: pred_j = sum_i S_ij k_i                         (read S)
//   delta_j = beta * (v_j - dec * pred_j)                    (dec = a, or 2^-db for dyadic)
//   pass 2: S_ij = decay(S_ij) + k_i delta_j ; o_j += S_ij q_i   (read + write S)
// Kernels:
//   K0 FP32   : float state, decay = float multiply by a
//   K1 INT16  : int16 block-exponent state (value = S16 * 2^-SE, per-head block exponent), continuous decay
//               converted to Q15 (S16 * a_q >> 15, integer multiply), update/readout via float convert
//   K2 INT16D : as K1, but cumulative dyadic decay: db_t = floor(-sum log2 a)_t - floor(-sum log2 a)_{t-1};
//               decay = arithmetic shift S16 >> db (zero decay multiplies; db == 0 on most steps -> no decay op)
// Bit checks: every kernel's OpenMP 4T result == its 1T result == a scalar no-vectorize reference (memcmp of
// state AND outputs; -ffp-contract=off makes the elementwise-over-j float order identical).
// Timing: NROUND interleaved paired rounds (kernel order rotated per round), NSTEP steps each, at 1T and 4T.
// Prints one JSON object on stdout. No file paths are printed.
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// T2-A: shape overridable at compile time (-DNH=8 -DDK=256 -DDV=256 for the pure-GDN 1.3B shape); defaults = M12.
#ifndef NH
#define NH 16
#endif
#ifndef DK
#define DK 128
#endif
#ifndef DV
#define DV 128
#endif
#define HS (DK * DV)
#define SE 12      // int16 block exponent: value = S16 * 2^-12 (range +-8, LSB 2.4e-4)
#define NSET 4     // distinct input sets cycled over steps

static int NL = 30, NSTEP = 60, NROUND = 8, NCHECK = 24, NWARM = 64;
static float *KIN, *QIN, *VIN, *BETA;  // [NSET][NL][NH][DK|DV], beta [NSET][NL][NH]
static float *AS;                       // per step decay a [NTOT][NL][NH]
static int *DB;                         // per step dyadic shift [NTOT][NL][NH]
static int NTOT;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static double urand(void) {  // xorshift64*
    rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
    return ((rs * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}
static double nrand(void) { return sqrt(-2 * log(urand() + 1e-300)) * cos(6.283185307179586 * urand()); }
static void *amalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n)) { fprintf(stderr, "alloc failed\n"); exit(2); }
    memset(p, 0, n);
    return p;
}
static inline size_t io(int s, int l, int h, int n) { return (((size_t)(s % NSET) * NL + l) * NH + h) * n; }
static inline size_t ix(int t, int l, int h) { return ((size_t)t * NL + l) * NH + h; }

// ---------------------------------------------------------------- per-head kernels
#define KERNEL_BODIES(SUFFIX, ATTR)                                                                        \
    ATTR static void f32_##SUFFIX(float *restrict S, const float *restrict k, const float *restrict q,     \
                                  const float *restrict v, float a, float beta, float *restrict o) {      \
        float pred[DV], d[DV];                                                                             \
        for (int j = 0; j < DV; j++) pred[j] = 0.f, o[j] = 0.f;                                           \
        for (int i = 0; i < DK; i++) {                                                                     \
            const float ki = k[i]; const float *r = S + i * DV;                                            \
            for (int j = 0; j < DV; j++) pred[j] += r[j] * ki;                                             \
        }                                                                                                  \
        for (int j = 0; j < DV; j++) d[j] = beta * (v[j] - a * pred[j]);                                   \
        for (int i = 0; i < DK; i++) {                                                                     \
            const float ki = k[i], qi = q[i]; float *r = S + i * DV;                                       \
            for (int j = 0; j < DV; j++) { float s = a * r[j] + ki * d[j]; r[j] = s; o[j] += s * qi; }     \
        }                                                                                                  \
    }                                                                                                      \
    ATTR static void i16_##SUFFIX(int16_t *restrict S, const float *restrict k, const float *restrict q,   \
                                  const float *restrict v, float a, int db, int dyadic, float beta,       \
                                  float *restrict o) {                                                     \
        const float sc = 1.f / (1 << SE), isc = (float)(1 << SE);                                          \
        float pred[DV], dq[DV];                                                                            \
        for (int j = 0; j < DV; j++) pred[j] = 0.f, o[j] = 0.f;                                           \
        for (int i = 0; i < DK; i++) {                                                                     \
            const float ki = k[i]; const int16_t *r = S + i * DV;                                          \
            for (int j = 0; j < DV; j++) pred[j] += (float)r[j] * ki;                                      \
        }                                                                                                  \
        const float dec = dyadic ? ldexpf(1.f, -db) : a;                                                   \
        for (int j = 0; j < DV; j++) dq[j] = beta * (v[j] - dec * (pred[j] * sc)) * isc;                   \
        const int32_t aq = (int32_t)lrintf(a * 32768.f) > 32767 ? 32767 : (int32_t)lrintf(a * 32768.f);     \
        for (int i = 0; i < DK; i++) {                                                                     \
            const float ki = k[i], qs = q[i] * sc; int16_t *r = S + i * DV;                                \
            if (!dyadic) {                                                                                 \
                for (int j = 0; j < DV; j++) {                                                             \
                    float uf = ki * dq[j];                                                                 \
                    int32_t t = (((int32_t)r[j] * aq) >> 15) + (int32_t)(uf + (uf >= 0.f ? 0.5f : -0.5f)); \
                    t = t > 32767 ? 32767 : (t < -32768 ? -32768 : t);                                     \
                    r[j] = (int16_t)t; o[j] += (float)t * qs;                                              \
                }                                                                                          \
            } else if (db > 0) {                                                                           \
                for (int j = 0; j < DV; j++) {                                                             \
                    float uf = ki * dq[j];                                                                 \
                    int32_t t = ((int32_t)r[j] >> db) + (int32_t)(uf + (uf >= 0.f ? 0.5f : -0.5f));        \
                    t = t > 32767 ? 32767 : (t < -32768 ? -32768 : t);                                     \
                    r[j] = (int16_t)t; o[j] += (float)t * qs;                                              \
                }                                                                                          \
            } else {                                                                                       \
                for (int j = 0; j < DV; j++) {                                                             \
                    float uf = ki * dq[j];                                                                 \
                    int32_t t = (int32_t)r[j] + (int32_t)(uf + (uf >= 0.f ? 0.5f : -0.5f));                \
                    t = t > 32767 ? 32767 : (t < -32768 ? -32768 : t);                                     \
                    r[j] = (int16_t)t; o[j] += (float)t * qs;                                              \
                }                                                                                          \
            }                                                                                              \
        }                                                                                                  \
    }

KERNEL_BODIES(opt, )
KERNEL_BODIES(ref, __attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize"))))

// ---------------------------------------------------------------- multi-layer step drivers
// kind: 0 FP32, 1 INT16, 2 INT16+dyadic. t0 = first global step index. ref = scalar reference kernels.
static void run_steps(int kind, void *state, float *out, int t0, int nsteps, int nthr, int ref) {
#pragma omp parallel num_threads(nthr)
    for (int t = t0; t < t0 + nsteps; t++)
        for (int l = 0; l < NL; l++) {
#pragma omp for schedule(static)
            for (int h = 0; h < NH; h++) {
                const size_t sb = ((size_t)l * NH + h) * HS;
                const float *k = KIN + io(t, l, h, DK), *q = QIN + io(t, l, h, DK), *v = VIN + io(t, l, h, DV);
                const float a = AS[ix(t, l, h)], beta = BETA[io(t, l, h, 1)];
                float *o = out + ((size_t)l * NH + h) * DV;
                if (kind == 0) (ref ? f32_ref : f32_opt)((float *)state + sb, k, q, v, a, beta, o);
                else (ref ? i16_ref : i16_opt)((int16_t *)state + sb, k, q, v, a, DB[ix(t, l, h)], kind == 2, beta, o);
            }
        }
}

static int cmp_double(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}
static double median(double *v, int n) {
    double *c = malloc(n * sizeof(double));
    memcpy(c, v, n * sizeof(double));
    qsort(c, n, sizeof(double), cmp_double);
    double m = n % 2 ? c[n / 2] : 0.5 * (c[n / 2 - 1] + c[n / 2]);
    free(c);
    return m;
}

int main(int argc, char **argv) {
    if (argc > 1) NL = atoi(argv[1]);
    if (argc > 2) NSTEP = atoi(argv[2]);
    if (argc > 3) NROUND = atoi(argv[3]);
    int THR = argc > 4 ? atoi(argv[4]) : 4;
    NTOT = NWARM + NCHECK + 2 * NROUND * 3 * NSTEP + 8;
    const size_t nS = (size_t)NL * NH * HS, nO = (size_t)NL * NH * DV;
    KIN = amalloc(sizeof(float) * NSET * NL * NH * DK); QIN = amalloc(sizeof(float) * NSET * NL * NH * DK);
    VIN = amalloc(sizeof(float) * NSET * NL * NH * DV); BETA = amalloc(sizeof(float) * NSET * NL * NH);
    AS = amalloc(sizeof(float) * NTOT * NL * NH); DB = amalloc(sizeof(int) * NTOT * NL * NH);
    for (size_t s = 0; s < (size_t)NSET * NL * NH; s++) {  // unit-norm k, q (A1/FPGDN L2-normalised); v clamped
        double nk = 0, nq = 0;
        for (int i = 0; i < DK; i++) { KIN[s * DK + i] = nrand(); nk += KIN[s * DK + i] * KIN[s * DK + i]; }
        for (int i = 0; i < DK; i++) { QIN[s * DK + i] = nrand(); nq += QIN[s * DK + i] * QIN[s * DK + i]; }
        for (int i = 0; i < DK; i++) KIN[s * DK + i] /= sqrt(nk), QIN[s * DK + i] /= sqrt(nq);
        for (int j = 0; j < DV; j++) { double x = nrand(); VIN[s * DV + j] = x > 2 ? 2 : (x < -2 ? -2 : x); }
        BETA[s] = 0.2 + 0.6 * urand();
    }
    long db_pos = 0, db_tot = 0;
    for (int l = 0; l < NL; l++)
        for (int h = 0; h < NH; h++) {
            double cum = 0;
            for (int t = 0; t < NTOT; t++) {
                double a = 0.9 + 0.099 * urand();
                double c2 = cum - log2(a);
                AS[ix(t, l, h)] = (float)a;
                DB[ix(t, l, h)] = (int)(floor(c2) - floor(cum));
                db_pos += DB[ix(t, l, h)] > 0; db_tot++;
                cum = c2;
            }
        }
    float *S32 = amalloc(sizeof(float) * nS), *S32b = amalloc(sizeof(float) * nS);
    int16_t *S16 = amalloc(sizeof(int16_t) * nS), *S16b = amalloc(sizeof(int16_t) * nS), *S16c = amalloc(sizeof(int16_t) * nS);
    float *o1 = amalloc(sizeof(float) * nO), *o2 = amalloc(sizeof(float) * nO), *o3 = amalloc(sizeof(float) * nO);
    // warm a realistic populated state (FP32), then derive the int16 block-exponent state from it
    run_steps(0, S32, o1, 0, NWARM, THR, 0);
    int sat = 0;
    for (size_t x = 0; x < nS; x++) {
        double m = S32[x] * (1 << SE);
        if (fabs(m) > 32767) sat++;
        S16[x] = (int16_t)(m > 32767 ? 32767 : (m < -32768 ? -32768 : lrint(m)));
    }
    // ---------------- bit checks + accuracy vs FP32 over NCHECK steps
    int bit_ok[3];
    double rel_rms_vs_f32[3] = {0, 0, 0};
    float *of32 = amalloc(sizeof(float) * nO);
    for (int kind = 0; kind < 3; kind++) {
        void *A = kind ? (void *)S16b : (void *)S32b;
        size_t bytes = kind ? sizeof(int16_t) * nS : sizeof(float) * nS;
        void *src = kind ? (void *)S16 : (void *)S32;
        void *B = kind ? (void *)S16c : malloc(bytes);
        void *C = malloc(bytes);
        memcpy(A, src, bytes); memcpy(B, src, bytes); memcpy(C, src, bytes);
        run_steps(kind, A, o1, NWARM, NCHECK, THR, 0);  // optimized, THR threads
        run_steps(kind, B, o2, NWARM, NCHECK, 1, 0);    // optimized, 1 thread
        run_steps(kind, C, o3, NWARM, NCHECK, 1, 1);    // scalar no-vectorize reference
        bit_ok[kind] = !memcmp(A, B, bytes) && !memcmp(A, C, bytes) && !memcmp(o1, o2, sizeof(float) * nO) &&
                       !memcmp(o1, o3, sizeof(float) * nO);
        if (kind == 0) memcpy(of32, o1, sizeof(float) * nO);
        double num = 0, den = 0;
        for (size_t x = 0; x < nO; x++) num += (o1[x] - of32[x]) * (o1[x] - of32[x]), den += of32[x] * of32[x];
        rel_rms_vs_f32[kind] = sqrt(num / (den + 1e-30));
        if (kind == 0) free(B);
        free(C);
    }
    // ---------------- timing: interleaved paired rounds, rotated order, at 1T and THR threads
    const char *names[3] = {"FP32", "INT16", "INT16_dyadic"};
    int thr_list[2] = {1, THR};
    double ms[2][3][64];
    int t = NWARM + NCHECK;
    for (int ti = 0; ti < 2; ti++) {
        memcpy(S32b, S32, sizeof(float) * nS); memcpy(S16b, S16, sizeof(int16_t) * nS); memcpy(S16c, S16, sizeof(int16_t) * nS);
        run_steps(0, S32b, o1, 0, 4, thr_list[ti], 0);  // page-in / thread spin-up warmup (not timed)
        run_steps(1, S16b, o1, 0, 4, thr_list[ti], 0);
        run_steps(2, S16c, o1, 0, 4, thr_list[ti], 0);
        for (int r = 0; r < NROUND; r++)
            for (int p = 0; p < 3; p++) {
                int kind = (p + r) % 3;
                void *st = kind == 0 ? (void *)S32b : (kind == 1 ? (void *)S16b : (void *)S16c);
                double t0 = now();
                run_steps(kind, st, o1, t % (NTOT - NSTEP), NSTEP, thr_list[ti], 0);
                ms[ti][kind][r] = 1e3 * (now() - t0) / NSTEP;
                t += NSTEP;
            }
    }
    char cpu[256] = "unknown";
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "model name", 10)) {
                char *c = strchr(line, ':');
                if (c) { snprintf(cpu, sizeof cpu, "%s", c + 2); cpu[strcspn(cpu, "\n\"\\")] = 0; }
                break;
            }
        fclose(f);
    }
    printf("{\"config\": {\"layers\": %d, \"heads\": %d, \"d_k\": %d, \"d_v\": %d, \"int16_block_exponent_SE\": %d, "
           "\"state_bytes_fp32\": %zu, \"state_bytes_int16\": %zu, \"steps_per_round\": %d, \"rounds\": %d, "
           "\"threads\": [1, %d], \"check_steps\": %d, \"warm_steps\": %d, \"omp_max_threads\": %d, \"cpu_model\": \"%s\", "
           "\"dyadic_steps_with_db_gt_0_frac\": %.6f, \"int16_init_saturated\": %d},\n",
           NL, NH, DK, DV, SE, sizeof(float) * nS, sizeof(int16_t) * nS, NSTEP, NROUND, THR, NCHECK, NWARM,
           omp_get_max_threads(), cpu, (double)db_pos / db_tot, sat);
    printf(" \"bit_checks\": {");
    for (int k = 0; k < 3; k++) printf("\"%s\": %s%s", names[k], bit_ok[k] ? "true" : "false", k < 2 ? ", " : "");
    printf("},\n \"output_rel_rms_vs_fp32_after_check_steps\": {");
    for (int k = 0; k < 3; k++) printf("\"%s\": %.6e%s", names[k], rel_rms_vs_f32[k], k < 2 ? ", " : "");
    printf("},\n \"timing\": {");
    for (int ti = 0; ti < 2; ti++) {
        printf("\"%dT\": {", thr_list[ti]);
        for (int k = 0; k < 3; k++) {
            printf("\"%s_ms_per_step\": [", names[k]);
            for (int r = 0; r < NROUND; r++) printf("%.5f%s", ms[ti][k][r], r < NROUND - 1 ? ", " : "");
            printf("], \"%s_median_ms\": %.5f, ", names[k], median(ms[ti][k], NROUND));
        }
        double r1[64], r2[64], r3[64];
        for (int r = 0; r < NROUND; r++)
            r1[r] = ms[ti][0][r] / ms[ti][1][r], r2[r] = ms[ti][0][r] / ms[ti][2][r], r3[r] = ms[ti][1][r] / ms[ti][2][r];
        printf("\"speedup_INT16_over_FP32_median_paired\": %.5f, \"speedup_INT16_dyadic_over_FP32_median_paired\": %.5f, "
               "\"speedup_INT16_dyadic_over_INT16_median_paired\": %.5f, \"fp32_state_GBps_median\": %.3f}%s",
               median(r1, NROUND), median(r2, NROUND), median(r3, NROUND),
               3.0 * sizeof(float) * nS / (median(ms[ti][0], NROUND) * 1e-3) / 1e9, ti == 0 ? ", " : "");
    }
    printf("}}\n");
    return (bit_ok[0] && bit_ok[1] && bit_ok[2]) ? 0 : 3;
}
