/* cpu-dsp FFT vs the Arm RAN Acceleration Library (ArmRAL) FFT, one core.
 * AArch64 only.
 *
 *   armral_fft acc                       SNR of both against a double DFT
 *   armral_fft trace <dsp|armral|armralq> <cf32|cs16|rf32> <n>
 *                                        one transform between marker()
 *                                        calls, for tools/fft_mca.py
 *   armral_fft speed [n ...]             ns per transform, both libraries
 *
 * armral: armral_fft_create_plan_cf32/_cs16; armralq: the generic plan with
 * Q0.15 compute (ARMRAL_FFT_COMPUTE_Q0_15, output scaled by 1/n).
 *
 * Cross build (static, ArmRAL is C++ inside):
 *   aarch64-linux-gnu-gcc -O2 -I<armral>/include -Ifft/include -Ifft/test -c \
 *       fft/bench/armral_fft.c fft/test/ref_dft.c
 *   <g++ for aarch64> -static armral_fft.o ref_dft.o libdsp_fft.a libarmral.a -lm
 * Natively (e.g. a GitHub Arm runner): gcc ... -larmral -ldsp_fft -lstdc++ -lm
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "dsp/fft.h"
#include "ref_dft.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile(""); }

static unsigned long long rs = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return ((rs >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static double grand(void) { return sqrt(-2 * log(urand())) * cos(2 * M_PI * urand()); }
static int ilog2c(int n) { int l = 0; while ((1 << l) < n) l++; return l; }
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

enum { DSP, ARM, ARMQ };
/* fixed: 0 cf32, 1 cs16, 2 rf32 (real forward) */
struct lib { int which, fixed, n; dsp_fft_plan *d; armral_fft_plan_t *a; };

static int g_flags;
static int lib_open2(struct lib *l, int which, int fixed, int n, int shift)
{
    l->which = which; l->fixed = fixed; l->n = n; l->d = NULL; l->a = NULL;
    if (which == DSP) {
        dsp_fft_opts o = {shift, DSP_FFT_CORE_AUTO, g_flags};
        l->d = dsp_fft_plan_create(n, fixed == 2 ? DSP_FFT_RF32 : fixed ? DSP_FFT_CS16 : DSP_FFT_CF32,
                                   DSP_FFT_FORWARD, &o);
        return l->d != NULL;
    }
    armral_status s;
    if (fixed == 2)
        s = armral_fft_create_plan(&l->a, n, ARMRAL_FFT_FORWARDS, ARMRAL_FFT_IO_R_F32,
                                   ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32);
    else if (which == ARMQ)
        s = armral_fft_create_plan(&l->a, n, ARMRAL_FFT_FORWARDS, ARMRAL_FFT_IO_C_S16,
                                   ARMRAL_FFT_COMPUTE_Q0_15, ARMRAL_FFT_IO_C_S16);
    else if (fixed)
        s = armral_fft_create_plan_cs16(&l->a, n, ARMRAL_FFT_FORWARDS);
    else
        s = armral_fft_create_plan_cf32(&l->a, n, ARMRAL_FFT_FORWARDS);
    return s == ARMRAL_SUCCESS;
}
static int lib_open(struct lib *l, int which, int fixed, int n) { return lib_open2(l, which, fixed, n, -1); }

static void lib_run(struct lib *l, const void *in, void *out)
{
    if (l->which == DSP) dsp_fft_execute(l->d, in, out);
    else if (l->which == ARMQ || l->fixed == 2) armral_fft_execute(l->a, in, out);
    else if (l->fixed) armral_fft_execute_cs16(l->a, in, out);
    else armral_fft_execute_cf32(l->a, in, out);
}

static void lib_close(struct lib *l)
{
    if (l->d) dsp_fft_plan_destroy(l->d);
    if (l->a) {
        if (l->which == ARMQ || l->fixed == 2) armral_fft_destroy_plan(&l->a);
        else if (l->fixed) armral_fft_destroy_plan_cs16(&l->a);
        else armral_fft_destroy_plan_cf32(&l->a);
    }
}

/* SNR of out against ref after the best power-of-two scale (fixed point
 * libraries differ in their output scaling); *sh = that scale's log2. */
static double snr(const double *ref, const double *got, int cnt, int *sh)
{
    double best = -1e9;
    for (int e = -16; e <= 16; e++) {
        double sc = ldexp(1.0, e), s = 0, d = 0;
        for (int i = 0; i < cnt; i++) {
            s += ref[i] * ref[i] * sc * sc;
            d += (ref[i] * sc - got[i]) * (ref[i] * sc - got[i]);
        }
        double v = d == 0 ? 300 : 10 * log10(s / d);
        if (v > best) { best = v; *sh = -e; }
    }
    return best;
}

/* cf32: Gaussian input. cs16, two conventions: scaled output (cpu-dsp
 * default shift, full-scale input |re|,|im| <= 0.7) and unscaled output
 * (ArmRAL's cs16 FFT; cpu-dsp with shift 0, Q15 engine or float internals),
 * input amplitude 0.15/sqrt(n)
 * so that the output stays in range. */
static void acc(void)
{
    static const int sizes[] = {12, 36, 144, 300, 1200, 1536, 3240, 16, 64, 128, 256, 512,
                                1024, 2048, 4096, 8192};
    printf("%-6s %5s  %-14s %-14s %-14s %-14s\n", "type", "n", "cpu-dsp", "cpu-dsp sh=0",
           "sh=0 float-int", "ArmRAL");
    for (int fixed = 0; fixed < 2; fixed++)
        for (unsigned z = 0; z < sizeof sizes / sizeof *sizes; z++) {
            int n = sizes[z];
            double *x = malloc(16 * (size_t)n), *X = malloc(16 * (size_t)n), *g = malloc(16 * (size_t)n);
            void *in = malloc(8 * (size_t)n), *out = malloc(8 * (size_t)n);
            printf("%-6s %5d ", fixed ? "cs16" : "cf32", n);
            for (int w = 0; w < 4; w++) {
                int lowin = w > 0, which = w == 3 ? ARM : DSP;
                if (!fixed && (w == 1 || w == 2)) { printf(" %-14s", ""); continue; }
                g_flags = w == 2 ? DSP_FFT_FLOAT_INTERNAL : 0;
                for (int i = 0; i < 2 * n; i++) {
                    if (fixed) {
                        double a = (2 * urand() - 1) * 32767 * (lowin ? 0.15 / sqrt(n) : 0.7);
                        x[i] = (int16_t)lrint(a);
                        ((int16_t *)in)[i] = (int16_t)x[i];
                    } else {
                        x[i] = grand();
                        ((float *)in)[i] = (float)x[i];
                    }
                }
                ref_dft(n, x, X, -1);
                struct lib l;
                if (!lib_open2(&l, which, fixed, n, w == 1 || w == 2 ? 0 : -1)) { printf(" %-14s", "unsupported"); continue; }
                lib_run(&l, in, out);
                for (int i = 0; i < 2 * n; i++)
                    g[i] = fixed ? ((int16_t *)out)[i] : ((float *)out)[i];
                int sh = 0;
                double v = snr(X, g, 2 * n, &sh);
                char buf[64];
                snprintf(buf, sizeof buf, "%6.1f dB", v);
                printf(" %-14s", buf);
                lib_close(&l);
            }
            printf("\n");
            free(x); free(X); free(g); free(in); free(out);
        }
    (void)ilog2c;
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "acc")) { acc(); return 0; }
    if (argc > 4 && !strcmp(argv[1], "trace")) {
        int w = !strcmp(argv[2], "armral") ? ARM : !strcmp(argv[2], "armralq") ? ARMQ : DSP;
        int fixed = !strcmp(argv[3], "cs16") ? 1 : !strcmp(argv[3], "rf32") ? 2 : 0, n = atoi(argv[4]);
        struct lib l;
        if (!lib_open(&l, w, fixed, n)) { printf("unsupported\n"); return 1; }
        float *in = calloc(2 * (size_t)n, 4), *out = calloc(2 * (size_t)n, 4);
        for (int i = 0; i < 2 * n; i++) {
            if (fixed) ((int16_t *)in)[i] = (int16_t)(i * 7919 % 2001 - 1000);
            else in[i] = (float)(i % 17) - 8.0f;
        }
        lib_run(&l, in, out);
        marker();
        lib_run(&l, in, out);
        marker();
        lib_close(&l);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "speed")) {
        static const int def[] = {128, 256, 512, 1024, 2048, 4096, 8192, 12, 36, 144, 300, 1200, 3240};
        int cnt = argc > 2 ? argc - 2 : (int)(sizeof def / sizeof *def);
        printf("%-6s %5s %12s %12s\n", "type", "n", "cpu-dsp ns", "ArmRAL ns");
        for (int fixed = 0; fixed < 2; fixed++)
            for (int z = 0; z < cnt; z++) {
                int n = argc > 2 ? atoi(argv[z + 2]) : def[z];
                float *in = calloc(2 * (size_t)n, 4), *out = calloc(2 * (size_t)n, 4);
                printf("%-6s %5d", fixed ? "cs16" : "cf32", n);
                for (int w = DSP; w <= ARM; w++) {
                    struct lib l;
                    if (!lib_open(&l, w, fixed, n)) { printf(" %12s", "-"); continue; }
                    int reps = 1 + 30000000 / (n * 20);
                    lib_run(&l, in, out);
                    double t0 = now();
                    for (int r = 0; r < reps; r++) lib_run(&l, in, out);
                    printf(" %12.1f", (now() - t0) / reps * 1e9);
                    lib_close(&l);
                }
                printf("\n");
                free(in); free(out);
            }
        return 0;
    }
    fprintf(stderr, "usage: armral_fft acc | trace <dsp|armral|armralq> <cf32|cs16> <n> | speed [n...]\n");
    return 2;
}
