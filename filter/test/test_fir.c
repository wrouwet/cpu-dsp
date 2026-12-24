/* FIR filters: cf32 (real and complex taps) against a double reference,
 * cs16 bit-exact against an integer reference, streaming with random
 * block sizes, both kernel variants. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/filter.h"
#include "filt_int.h"
#include "ref.h"

#define N 3000

static void *amem(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 16))
        return NULL;
    return p;
}

/* calls in random block sizes (1..max) */
static size_t next_block(size_t left, size_t max)
{
    size_t b = 1 + rnd() % max;
    return b > left ? left : b;
}

static void test_cf32(int T, int ctaps, int cpu)
{
    float *h = malloc(sizeof(float) * 2 * T), *x = malloc(sizeof(float) * 2 * N), *y = malloc(sizeof(float) * 2 * N);
    double *xd = malloc(sizeof(double) * 2 * N), *yd = malloc(sizeof(double) * 2 * N);
    for (int k = 0; k < (ctaps ? 2 * T : T); k++)
        h[k] = (float)(grand() / sqrt(T));
    for (int i = 0; i < 2 * N; i++) {
        x[i] = (float)grand();
        xd[i] = x[i];
    }
    /* reference: y[n] = sum h[k] x[n-k] */
    for (int n = 0; n < N; n++) {
        double ar = 0, ai = 0;
        for (int k = 0; k < T && k <= n; k++) {
            double hr = ctaps ? h[2 * k] : h[k], hi = ctaps ? h[2 * k + 1] : 0;
            ar += hr * xd[2 * (n - k)] - hi * xd[2 * (n - k) + 1];
            ai += hr * xd[2 * (n - k) + 1] + hi * xd[2 * (n - k)];
        }
        yd[2 * n] = ar;
        yd[2 * n + 1] = ai;
    }
    dsp_filt_fir_type ty = ctaps ? DSP_FILT_CF32_CTAPS : DSP_FILT_CF32_RTAPS;
    void *m = amem(dsp_filt_fir_size(ty, T));
    dsp_filt_fir *f = dsp_filt_fir_init(m, ty, h, T);
    CHECK(f != NULL, "init T=%d", T);
    dsp_filt_fir_set_cpu(f, (dsp_filt_cpu)cpu);
    size_t maxb = (rnd() & 1) ? 7 : 700;
    for (size_t i = 0; i < N;) {
        size_t b = next_block(N - i, maxb);
        dsp_filt_fir_cf32(f, x + 2 * i, y + 2 * i, b);
        i += b;
    }
    double s = snr_db(y, yd, N);
    CHECK(s > 120, "cf32 %s T=%d cpu=%d: SNR %.1f dB", ctaps ? "ctaps" : "rtaps", T, cpu, s);
    /* reset restarts the stream */
    dsp_filt_fir_reset(f);
    dsp_filt_fir_cf32(f, x, y, N);
    s = snr_db(y, yd, N);
    CHECK(s > 120, "cf32 after reset T=%d: SNR %.1f dB", T, s);
    free(m); free(h); free(x); free(y); free(xd); free(yd);
}

static int16_t sat16(int64_t v) { return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v); }

static void test_cs16(int T, int cpu)
{
    int16_t *h = malloc(2 * T), *x = malloc(4 * N), *y = malloc(4 * N), *yr = malloc(4 * N);
    /* taps with sum |h| close to the 65535 limit, so saturation happens */
    long s = 0;
    for (int k = 0; k < T; k++) {
        h[k] = (int16_t)((int)(rnd() % 65535) - 32767);
        s += labs(h[k]);
    }
    if (s > 65535)
        for (int k = 0; k < T; k++)
            h[k] = (int16_t)((long)h[k] * 65535 / s);
    for (int i = 0; i < 2 * N; i++)
        x[i] = (int16_t)(rnd() & 0xffff);
    for (int n = 0; n < N; n++)
        for (int c = 0; c < 2; c++) {
            int64_t a = 0;
            for (int k = 0; k < T && k <= n; k++)
                a += (int64_t)h[k] * x[2 * (n - k) + c];
            yr[2 * n + c] = sat16((a + 16384) >> 15);
        }
    void *m = amem(dsp_filt_fir_size(DSP_FILT_CS16_RTAPS, T));
    dsp_filt_fir *f = dsp_filt_fir_init(m, DSP_FILT_CS16_RTAPS, h, T);
    CHECK(f != NULL, "cs16 init T=%d", T);
    dsp_filt_fir_set_cpu(f, (dsp_filt_cpu)cpu);
    for (size_t i = 0; i < N;) {
        size_t b = next_block(N - i, (rnd() & 1) ? 5 : 900);
        dsp_filt_fir_cs16(f, x + 2 * i, y + 2 * i, b);
        i += b;
    }
    int bad = 0;
    for (int i = 0; i < 2 * N; i++)
        bad += y[i] != yr[i];
    CHECK(bad == 0, "cs16 T=%d cpu=%d: %d mismatches", T, cpu, bad);
    free(m); free(h); free(x); free(y); free(yr);
}

int main(void)
{
    int Ts[] = { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 64, 97, 255, 289 };
    for (size_t i = 0; i < sizeof Ts / sizeof *Ts; i++)
        for (int cpu = 1; cpu <= 2; cpu++) {
            test_cf32(Ts[i], 0, cpu);
            test_cf32(Ts[i], 1, cpu);
            test_cs16(Ts[i], cpu);
        }
    /* gain check rejects taps that could overflow */
    int16_t big[3] = { 32767, 32767, 2 };
    char mem[4096] __attribute__((aligned(16)));
    CHECK(dsp_filt_fir_init(mem, DSP_FILT_CS16_RTAPS, big, 3) == NULL, "sum|h| > 65535 accepted");
    CHECK(dsp_filt_fir_size(DSP_FILT_CF32_RTAPS, 0) == 0, "0 taps accepted");
    printf("%s\n", g_fail ? "test_fir: FAILED" : "test_fir: OK");
    return g_fail != 0;
}
