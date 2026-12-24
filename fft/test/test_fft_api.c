/* Public API through the installed-style library: argument checks,
 * batches with strides (OFDM symbols with cyclic prefix), shared plans
 * with caller work buffers, forward/inverse round trips. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/fft.h"

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

int main(void)
{
    CHECK(dsp_fft_plan_create(112, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL) == NULL);
    CHECK(dsp_fft_plan_create(7, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL) == NULL);
    CHECK(dsp_fft_plan_create(16384, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL) == NULL);
    CHECK(dsp_fft_plan_create(1200, DSP_FFT_RF32, DSP_FFT_FORWARD, NULL) == NULL);
    CHECK(dsp_fft_supported(1200, DSP_FFT_CF32) && dsp_fft_supported(3240, DSP_FFT_CS16));
    CHECK(dsp_fft_supported(6144, DSP_FFT_CF32) && dsp_fft_supported(1536, DSP_FFT_CF32));
    dsp_fft_opts bad = {20, DSP_FFT_CORE_AUTO};
    CHECK(dsp_fft_plan_create(1024, DSP_FFT_CS16, DSP_FFT_FORWARD, &bad) == NULL);
    CHECK(dsp_fft_execute(NULL, "", (void *)"") == -1);

    /* 14 symbols of 2048 with a 144-sample CP, batch vs one by one, and
     * round trip through the inverse */
    int n = 2048, cp = 144, ns = 14;
    dsp_cf32_t *td = malloc(sizeof *td * (n + cp) * ns), *f1 = malloc(sizeof *f1 * n * ns),
               *f2 = malloc(sizeof *f2 * n * ns), *back = malloc(sizeof *back * n * ns);
    for (int i = 0; i < (n + cp) * ns; i++) td[i] = (dsp_cf32_t){(float)sin(i * 0.37), (float)cos(i * 0.11)};
    dsp_fft_plan *fw = dsp_fft_plan_create(n, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL);
    dsp_fft_plan *iv = dsp_fft_plan_create(n, DSP_FFT_CF32, DSP_FFT_INVERSE, NULL);
    CHECK(fw && iv && dsp_fft_size(fw) == n);
    CHECK(dsp_fft_execute_batch(fw, td + cp, n + cp, f1, n, ns) == 0);
    void *work = aligned_alloc(16, (dsp_fft_work_size(fw) + 15) & ~(size_t)15);
    for (int s = 0; s < ns; s++)
        CHECK(dsp_fft_execute_ws(fw, td + cp + s * (n + cp), f2 + s * n, work) == 0);
    CHECK(memcmp(f1, f2, sizeof *f1 * n * ns) == 0);
    dsp_fft_execute_batch(iv, f1, n, back, n, ns);
    double e = 0;
    for (int s = 0; s < ns; s++)
        for (int i = 0; i < n; i++) {
            dsp_cf32_t a = td[cp + s * (n + cp) + i], b = back[s * n + i];
            e = fmax(e, fabs(a.re - b.re / n) + fabs(a.im - b.im / n));
        }
    CHECK(e < 1e-4);
    /* in-place batch */
    memcpy(f2, f1, sizeof *f1 * n * ns);
    dsp_fft_execute_batch(iv, f2, n, f2, n, ns);
    CHECK(memcmp(f2, back, sizeof *f2 * n * ns) == 0);
    free(work);

    /* cs16: forward then inverse with shifts 11 + 0 returns the input
     * (up to rounding) */
    dsp_fft_opts o1 = {11, DSP_FFT_CORE_AUTO}, o2 = {0, DSP_FFT_CORE_AUTO};
    dsp_fft_plan *q1 = dsp_fft_plan_create(n, DSP_FFT_CS16, DSP_FFT_FORWARD, &o1);
    dsp_fft_plan *q2 = dsp_fft_plan_create(n, DSP_FFT_CS16, DSP_FFT_INVERSE, &o2);
    CHECK(q1 && q2 && dsp_fft_shift(q1) == 11 && dsp_fft_shift(q2) == 0);
    dsp_cs16_t *a = malloc(4 * n), *b = malloc(4 * n), *c = malloc(4 * n);
    for (int i = 0; i < n; i++) a[i] = (dsp_cs16_t){(int16_t)(8000 * sin(i * 0.05)), (int16_t)(8000 * cos(i * 0.05))};
    dsp_fft_cs16(q1, a, b);
    dsp_fft_cs16(q2, b, c);
    /* rounding noise of the 1/2048-scaled spectrum, summed by the inverse:
     * sqrt(2048/12) = 13 LSB rms with float internals; the Q15 engine adds
     * its per-level rounding (57 dB SQNR at full scale, this tone is at
     * -12 dBFS: about 30 LSB) */
    double e2 = 0;
    for (int i = 0; i < n; i++) e2 += (double)(a[i].re - c[i].re) * (a[i].re - c[i].re);
    e2 = sqrt(e2 / n);
    CHECK(e2 < 40);
    printf("cs16 round trip rms error %.1f LSB\n", e2);

    /* AUTO and A55 give the same bits */
    for (int core = 1; core <= 1; core++) {
        dsp_fft_opts oc = {-1, (dsp_fft_core)core};
        dsp_fft_plan *pc = dsp_fft_plan_create(n, DSP_FFT_CF32, DSP_FFT_FORWARD, &oc);
        dsp_fft_execute(pc, td + cp, f2);
        CHECK(memcmp(f2, f1, sizeof *f1 * n) == 0);
        dsp_fft_plan_destroy(pc);
        pc = dsp_fft_plan_create(n, DSP_FFT_CS16, DSP_FFT_FORWARD, &oc);
        dsp_fft_execute(pc, a, c);
        CHECK(memcmp(c, b, 4 * n) == 0);
        dsp_fft_plan_destroy(pc);
    }
    /* AUTO and A55 plans agree bit for bit (same kernels); A78 plans use
     * radix-8 passes for float and must agree to rounding */
    static const int sz[] = {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 12, 48, 300, 1200, 1536};
    for (unsigned z = 0; z < sizeof sz / sizeof *sz; z++)
        for (int ty = 0; ty < 4; ty++)
            for (int dir = -1; dir <= 1; dir += 2) {
                int nn = sz[z];
                if (!dsp_fft_supported(nn, (dsp_fft_type)ty)) continue;
                dsp_fft_plan *pp[3];
                int16_t *y[3];
                size_t bytes = 8 * (size_t)(nn + 2);
                int16_t *xin = malloc(bytes);
                for (size_t i = 0; i < bytes / 2; i++) xin[i] = (int16_t)((i * 7919) % 4001 - 2000);
                int fl = ty == DSP_FFT_CF32 || ty == DSP_FFT_RF32;
                if (fl)
                    for (size_t i = 0; i < bytes / 4; i++) ((float *)xin)[i] = (float)((i * 31) % 97) - 48;
                for (int c = 0; c < 3; c++) {
                    dsp_fft_opts oc = {-1, (dsp_fft_core)c};
                    pp[c] = dsp_fft_plan_create(nn, (dsp_fft_type)ty, (dsp_fft_dir)dir, &oc);
                    y[c] = calloc(1, bytes);
                    dsp_fft_execute(pp[c], xin, y[c]);
                }
                if (memcmp(y[0], y[1], bytes)) { printf("AUTO/A55 mismatch n=%d type=%d\n", nn, ty); fails++; }
                double sg = 0, er = 0;
                for (size_t i = 0; i < bytes / (fl ? 4 : 2); i++) {
                    double a = fl ? ((float *)y[0])[i] : y[0][i], b = fl ? ((float *)y[2])[i] : y[2][i];
                    sg += a * a; er += (a - b) * (a - b);
                }
                if (er > 0 && 10 * log10(sg / er) < (fl ? 110 : 60)) {
                    printf("A78 plan differs n=%d type=%d: %.1f dB\n", nn, ty, 10 * log10(sg / er));
                    fails++;
                }
                for (int c = 0; c < 3; c++) { free(y[c]); dsp_fft_plan_destroy(pp[c]); }
                free(xin);
            }
    dsp_fft_plan_destroy(fw); dsp_fft_plan_destroy(iv);
    dsp_fft_plan_destroy(q1); dsp_fft_plan_destroy(q2);
    free(td); free(f1); free(f2); free(back); free(a); free(b); free(c);
    printf("test_fft_api: %s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
