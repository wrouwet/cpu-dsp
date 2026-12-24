/* libdsp_ofdm against ArmRAL where they overlap:
 *   Gold sequence      armral_seq_generator           dsp_seq_gold_packed
 *   precoding cf32     armral_cmplx_mat_vec_mult_batch_f32   dsp_ofdm_precode_cf32
 *   precoding cs16     armral_cmplx_mat_vec_mult_batch_i16   dsp_ofdm_precode_cs16
 *   complex scale      armral_cmplx_vecmul_f32 (by a constant vector)
 *                                                     dsp_ofdm_grid_to_fft_cf32 (w)
 * The batched matrix-vector layout (element-major, vector stride n) is the
 * same as separate per-layer / per-port buffers stacked, so both run on
 * identical memory.
 *
 *   armral_vs_ofdm check                 results agree (Gold bit-exact)
 *   armral_vs_ofdm <case> [n]            one call between two marker() calls
 *   armral_vs_ofdm --time <case> [n]     wall clock (native Arm only)
 * cases: gold_{ours,armral}, pc4x4_{ours,armral}, pc2x2_{ours,armral},
 *        pc16_4x4_{ours,armral}, scale_{ours,armral}
 *
 * Build (see ofdm/docs/armral_comparison.md):
 *   gcc -O2 ofdm/bench/armral_vs_ofdm.c -Iofdm/include -Iarmral/include \
 *       build/ofdm/libdsp_ofdm.a armral/build/libarmral.a -lstdc++ -lm
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "dsp/ofdm.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static size_t N;
static uint8_t *bits;
static float *X, *Y, *A;          /* layers / ports stacked, matrix */
static int16_t *X16, *Y16, *A16;
static dsp_cf32_t W[64], Wv[4096 * 2];
static dsp_cs16_t W16[64];

static void gold_ours(void) { dsp_seq_gold_packed(0x12345678, 0, bits, N); }
static void gold_armral(void) { armral_seq_generator((uint32_t)N, 0x12345678, bits); }

static void pc_ours(unsigned L, unsigned P)
{
    const dsp_cf32_t *x[4];
    dsp_cf32_t *y[8];
    for (unsigned l = 0; l < L; l++) x[l] = (const dsp_cf32_t *)X + l * N;
    for (unsigned p = 0; p < P; p++) y[p] = (dsp_cf32_t *)Y + p * N;
    dsp_ofdm_precode_cf32(x, L, y, P, W, N, 0);
}
static void pc_armral(unsigned L, unsigned P)
{
    armral_cmplx_mat_vec_mult_batch_f32(1, (uint16_t)N, (uint16_t)P, (uint16_t)L,
                                        (const armral_cmplx_f32_t *)A,
                                        (const armral_cmplx_f32_t *)X, (armral_cmplx_f32_t *)Y);
}
static void pc44_ours(void) { pc_ours(4, 4); }
static void pc44_armral(void) { pc_armral(4, 4); }
static void pc22_ours(void) { pc_ours(2, 2); }
static void pc22_armral(void) { pc_armral(2, 2); }
static void pc16_ours(void)
{
    const dsp_cs16_t *x[4];
    dsp_cs16_t *y[4];
    for (unsigned l = 0; l < 4; l++) x[l] = (const dsp_cs16_t *)X16 + l * N;
    for (unsigned p = 0; p < 4; p++) y[p] = (dsp_cs16_t *)Y16 + p * N;
    dsp_ofdm_precode_cs16(x, 4, y, 4, W16, N, 0);
}
static void pc16_armral(void)
{
    armral_cmplx_mat_vec_mult_batch_i16(1, (uint16_t)N, 4, 4, (const armral_cmplx_int16_t *)A16,
                                        (const armral_cmplx_int16_t *)X16, (armral_cmplx_int16_t *)Y16);
}
static void scale_ours(void)
{
    dsp_cf32_t w = {0.6f, 0.8f};
    dsp_ofdm_fft_to_grid_cf32((const dsp_cf32_t *)X, (unsigned)N, (unsigned)N, (int)(N / 2), 0, w, (dsp_cf32_t *)Y);
}
static void scale_armral(void)
{
    armral_cmplx_vecmul_f32((uint32_t)N, (const armral_cmplx_f32_t *)X, (const armral_cmplx_f32_t *)Wv,
                            (armral_cmplx_f32_t *)Y);
}

struct bc { const char *name; void (*fn)(void); size_t n; };
static const struct bc cases[] = {
    {"gold_ours", gold_ours, 10240}, {"gold_armral", gold_armral, 10240},
    {"pc4x4_ours", pc44_ours, 3276}, {"pc4x4_armral", pc44_armral, 3276},
    {"pc2x2_ours", pc22_ours, 3276}, {"pc2x2_armral", pc22_armral, 3276},
    {"pc16_4x4_ours", pc16_ours, 3276}, {"pc16_4x4_armral", pc16_armral, 3276},
    {"scale_ours", scale_ours, 4096}, {"scale_armral", scale_armral, 4096},
};

static void setup(void)
{
    size_t m = N + 64;
    bits = calloc(m / 8 + 64, 1);
    X = calloc(8 * m, 8); Y = calloc(8 * m, 8); A = calloc(64, 8);
    X16 = calloc(8 * m, 4); Y16 = calloc(8 * m, 4); A16 = calloc(64, 4);
    uint32_t r = 1;
    for (size_t i = 0; i < 8 * m; i++) {
        r = r * 1103515245u + 12345u;
        X[2 * i] = (float)((int)(r >> 20) - 2048) / 2048; X[2 * i + 1] = (float)((int)((r >> 8) & 4095) - 2048) / 2048;
        X16[2 * i] = (int16_t)((r >> 16) % 16000 - 8000); X16[2 * i + 1] = (int16_t)(r % 16000 - 8000);
    }
    for (int k = 0; k < 32; k++) {
        W[k].re = 0.1f * (k % 7) - 0.3f; W[k].im = 0.05f * (k % 5) - 0.1f;
        A[2 * k] = W[k].re; A[2 * k + 1] = W[k].im;
        W16[k].re = (int16_t)(3000 * (k % 7) - 9000); W16[k].im = (int16_t)(1500 * (k % 5) - 3000);
        A16[2 * k] = W16[k].re; A16[2 * k + 1] = W16[k].im;
    }
    for (size_t k = 0; k < 4096; k++) { Wv[k].re = 0.6f; Wv[k].im = 0.8f; }
}

static int check(void)
{
    int bad = 0;
    /* Gold: bit-exact for many seeds and lengths */
    uint8_t a[2048], b[2048];
    for (uint32_t s = 0; s < 200; s++) {
        uint32_t ci = s * 2654435761u & 0x7fffffff, n = 8 + (s * 97) % 12000;
        memset(a, 0, sizeof a); memset(b, 0, sizeof b);
        dsp_seq_gold_packed(ci, 0, a, n);
        armral_seq_generator(n, ci, b);
        /* ArmRAL leaves the bits after n in the last byte as generated; ours
         * are zero: compare the first n bits */
        if (n % 8) b[n / 8] &= (uint8_t)(0xff00u >> (n % 8));
        if (memcmp(a, b, (n + 7) / 8)) { bad++; if (bad < 4) printf("gold differs c_init=%u n=%u\n", ci, n); }
    }
    printf("gold: 200 seeds bit-exact against armral_seq_generator: %s\n", bad ? "NO" : "yes");
    /* precoding: same values within float rounding / Q15 rounding */
    N = 3276;
    pc44_ours();
    float *y1 = malloc(8 * N * 8);
    memcpy(y1, Y, 4 * N * 8);
    pc44_armral();
    double e = 0;
    for (size_t i = 0; i < 8 * N; i++) e = fmax(e, fabs(y1[i] - Y[i]));
    printf("precode cf32 4x4: max |ours - armral| = %.3g\n", e);
    bad += e > 1e-5;
    pc16_ours();
    int16_t *z1 = malloc(8 * N * 4);
    memcpy(z1, Y16, 4 * N * 4);
    pc16_armral();
    int d = 0;
    for (size_t i = 0; i < 8 * N; i++) d = abs(z1[i] - Y16[i]) > d ? abs(z1[i] - Y16[i]) : d;
    printf("precode cs16 4x4: max |ours - armral| = %d LSB (ours rounds per product, ArmRAL accumulates in 64 bits)\n", d);
    bad += d > 8;
    free(y1); free(z1);
    return bad != 0;
}

int main(int argc, char **argv)
{
    int timing = 0;
    if (argc > 1 && !strcmp(argv[1], "check")) { N = 16384; setup(); return check(); }
    if (argc > 1 && !strcmp(argv[1], "--time")) { timing = 1; argv++; argc--; }
    if (argc < 2) { fprintf(stderr, "usage: armral_vs_ofdm check | [--time] <case> [n]\n"); return 2; }
    const struct bc *c = NULL;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) if (!strcmp(cases[i].name, argv[1])) c = &cases[i];
    if (!c) { fprintf(stderr, "unknown case\n"); return 2; }
    N = argc > 2 ? strtoul(argv[2], 0, 0) : c->n;
    setup();
    c->fn();
    if (!timing) { marker(); c->fn(); marker(); return 0; }
    struct timespec t0, t1;
    long reps = 1;
    double dt;
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (long r = 0; r < reps; r++) c->fn();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        dt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
        if (dt > 0.2) break;
        reps *= 2;
    }
    printf("%-18s n=%zu  %.3f us/call\n", c->name, N, dt / reps * 1e6);
    return 0;
}
