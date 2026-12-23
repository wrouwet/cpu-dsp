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
     * sqrt(2048/12) = 13 LSB rms expected */
    double e2 = 0;
    for (int i = 0; i < n; i++) e2 += (double)(a[i].re - c[i].re) * (a[i].re - c[i].re);
    e2 = sqrt(e2 / n);
    CHECK(e2 < 20);
    printf("cs16 round trip rms error %.1f LSB\n", e2);

    /* every core choice gives the same bits */
    for (int core = 1; core <= 2; core++) {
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
    dsp_fft_plan_destroy(fw); dsp_fft_plan_destroy(iv);
    dsp_fft_plan_destroy(q1); dsp_fft_plan_destroy(q2);
    free(td); free(f1); free(f2); free(back); free(a); free(b); free(c);
    printf("test_fft_api: %s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
