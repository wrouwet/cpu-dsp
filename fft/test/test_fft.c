/* Accuracy of every supported size and type against a double-precision
 * DFT, with thresholds. test_fft [-v] prints the SNR table.
 *   cf32/rf32: Gaussian input, SNR of the output.
 *   cs16/rs16: SQNR against the exact scaled DFT of the Q15 input, for the
 *   default shift (1/2^ceil(log2 n), full-scale input with |x| <= 0.7*sqrt2)
 *   and for the power-preserving shift floor(log2(n)/2) (input rms 0.06). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/fft.h"
#include "ref_dft.h"

static unsigned long long rs = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return ((rs >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static double grand(void) { return sqrt(-2 * log(urand())) * cos(2 * M_PI * urand()); }

static int verbose, fails, tests;

static double snr(const double *ref, const double *got, int cnt)
{
    double s = 0, e = 0;
    for (int i = 0; i < cnt; i++) {
        s += ref[i] * ref[i];
        e += (ref[i] - got[i]) * (ref[i] - got[i]);
    }
    return e == 0 ? 300 : 10 * log10(s / e);
}

static int ilog2c(int n) { int l = 0; while ((1 << l) < n) l++; return l; }

static void report(const char *ty, int dir, int n, int shift, double v, double thr)
{
    tests++;
    int bad = !(v >= thr);
    fails += bad;
    if (verbose || bad)
        printf("%-5s %-3s n=%5d shift=%2d snr=%6.1f dB (min %5.1f)%s\n", ty, dir < 0 ? "fwd" : "inv",
               n, shift, v, thr, bad ? "  FAIL" : "");
}

/* complex types */
static int g_flags;

static void test_complex(int n, int dir, int fixed, int shift)
{
    dsp_fft_opts o = {shift, DSP_FFT_CORE_AUTO, g_flags};
    dsp_fft_plan *p = dsp_fft_plan_create(n, fixed ? DSP_FFT_CS16 : DSP_FFT_CF32,
                                          dir, fixed ? &o : NULL);
    if (!p) { printf("plan n=%d failed\n", n); fails++; return; }
    shift = dsp_fft_shift(p);
    size_t nn = (size_t)n;
    double *x = malloc(16 * nn), *X = malloc(16 * nn), *g = malloc(16 * nn);
    void *in = malloc(8 * nn), *out = malloc(8 * nn);
    int full = shift == ilog2c(n);
    for (int i = 0; i < 2 * n; i++) {
        if (!fixed) { x[i] = grand(); ((float *)in)[i] = (float)x[i]; }
        else {
            double v = full ? (2 * urand() - 1) * 0.7 * 32767 : grand() * 0.06 * 32767;
            if (v > 32767) v = 32767;
            if (v < -32768) v = -32768;
            x[i] = (int16_t)lrint(v);
            ((int16_t *)in)[i] = (int16_t)x[i];
        }
    }
    ref_dft(n, x, X, dir);
    double sc = ldexp(1.0, -shift);
    size_t bytes = fixed ? 4 * (size_t)n : 8 * (size_t)n;
    dsp_fft_execute(p, in, out);
    for (int i = 0; i < 2 * n; i++) {
        g[i] = fixed ? ((int16_t *)out)[i] : ((float *)out)[i];
        if (fixed) X[i] *= sc;
    }
    report(fixed ? (g_flags ? "cs16f" : "cs16") : "cf32", dir, n, shift, snr(X, g, 2 * n),
           fixed ? (full ? 72.0 - 3.0 * ilog2c(n) : 60.0 - 1.5 * ilog2c(n)) : 120.0);
    /* in place must give the same bits */
    void *buf = malloc(bytes);
    memcpy(buf, in, bytes);
    dsp_fft_execute(p, buf, buf);
    if (memcmp(buf, out, bytes)) { printf("n=%d in-place differs\n", n); fails++; }
    free(buf);
    free(x); free(X); free(g); free(in); free(out);
    dsp_fft_plan_destroy(p);
}

/* real types: forward n real -> n/2+1 bins, inverse the reverse */
static void test_real(int n, int dir, int fixed, int shift)
{
    dsp_fft_opts o = {shift, DSP_FFT_CORE_AUTO, g_flags};
    dsp_fft_plan *p = dsp_fft_plan_create(n, fixed ? DSP_FFT_RS16 : DSP_FFT_RF32, dir,
                                          fixed ? &o : NULL);
    if (!p) { printf("plan n=%d failed\n", n); fails++; return; }
    shift = dsp_fft_shift(p);
    int full = shift == ilog2c(n), nb = n / 2 + 1;
    size_t nn = (size_t)n;
    double *x = calloc(2 * nn, 8), *X = malloc(16 * nn), *r = malloc(16 * nn), *g = malloc(16 * nn);
    void *in = calloc(nn + 2, 8), *out = calloc(nn + 2, 8);
    double sc = fixed ? ldexp(1.0, -shift) : 1.0;
    if (dir == DSP_FFT_FORWARD) {
        for (int t = 0; t < n; t++) {
            double v = fixed ? (full ? (2 * urand() - 1) * 0.99 * 32767 : grand() * 0.06 * 32767)
                             : grand();
            if (fixed) { v = lrint(fmax(-32768, fmin(32767, v))); ((int16_t *)in)[t] = (int16_t)v; }
            else ((float *)in)[t] = (float)v;
            x[2 * t] = v;
        }
        ref_dft(n, x, X, -1);
        for (int k = 0; k < 2 * nb; k++) r[k] = X[k] * sc;
        dsp_fft_execute(p, in, out);
        for (int k = 0; k < 2 * nb; k++)
            g[k] = fixed ? ((int16_t *)out)[k] : ((float *)out)[k];
        report(fixed ? "rs16" : "rf32", dir, n, shift, snr(r, g, 2 * nb),
               fixed ? (full ? 75.0 - 3.0 * ilog2c(n) : 60.0 - 1.5 * ilog2c(n)) : 120.0);
    } else {
        /* spectrum of a random real signal, scaled to stay in range */
        for (int t = 0; t < n; t++) x[2 * t] = grand();
        ref_dft(n, x, X, -1);
        double a = fixed ? (full ? 0.5 * 32767 / sqrt(n) * 1.0 : 0.06 * 32767 / sqrt(n) * 2) : 1.0;
        if (fixed && full) a = 0.25 * 32767 / sqrt(n);
        for (int k = 0; k < 2 * nb; k++) {
            double v = X[k] * a;
            if (fixed) { v = lrint(fmax(-32768, fmin(32767, v))); ((int16_t *)in)[k] = (int16_t)v; }
            else ((float *)in)[k] = (float)v;
            X[k] = v;
        }
        X[1] = 0; X[2 * (n / 2) + 1] = 0;
        /* full hermitian spectrum */
        for (int k = 1; k < n / 2; k++) { X[2 * (n - k)] = X[2 * k]; X[2 * (n - k) + 1] = -X[2 * k + 1]; }
        double *y = malloc(16 * n);
        ref_dft(n, X, y, 1);
        for (int t = 0; t < n; t++) r[t] = y[2 * t] * sc;
        free(y);
        dsp_fft_execute(p, in, out);
        for (int t = 0; t < n; t++) g[t] = fixed ? ((int16_t *)out)[t] : ((float *)out)[t];
        report(fixed ? "rs16" : "rf32", dir, n, shift, snr(r, g, n),
               fixed ? (full ? 75.0 - 3.0 * ilog2c(n) : 60.0 - 1.5 * ilog2c(n)) : 120.0);
    }
    free(x); free(X); free(r); free(g); free(in); free(out);
    dsp_fft_plan_destroy(p);
}

int main(int argc, char **argv)
{
    verbose = argc > 1 && !strcmp(argv[1], "-v");
    int quick = argc > 1 && !strcmp(argv[1], "-q");
    for (int n = 12; n <= 8192; n++) {
        if (!dsp_fft_supported(n, DSP_FFT_CF32)) continue;
        int pow2 = (n & (n - 1)) == 0;
        /* all powers of two; DFT-s sizes 12*2^a3^b5^c <= 3300 and the LTE/NR
         * 1536/3072/6144; with -q only a sample */
        if (!pow2 && !(n % 12 == 0 && n <= 3300) && n != 1536 && n != 3072 && n != 6144) continue;
        if (quick && !pow2 && n != 12 && n != 300 && n != 1200 && n != 1536) continue;
        for (int dir = -1; dir <= 1; dir += 2) {
            test_complex(n, dir, 0, -1);
            test_complex(n, dir, 1, -1);
            test_complex(n, dir, 1, ilog2c(n) / 2);
            if ((n & (n - 1)) == 0) {        /* float internals for Q15 */
                g_flags = DSP_FFT_FLOAT_INTERNAL;
                test_complex(n, dir, 1, -1);
                g_flags = 0;
            }
        }
    }
    for (int n = 32; n <= 8192; n *= 2)
        for (int dir = -1; dir <= 1; dir += 2) {
            test_real(n, dir, 0, -1);
            test_real(n, dir, 1, -1);
            test_real(n, dir, 1, ilog2c(n) / 2);
        }
    printf("test_fft: %d/%d passed\n", tests - fails, tests);
    return fails != 0;
}
