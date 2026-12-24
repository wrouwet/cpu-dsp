/* Front-end corrections: DC removal convergence and block-size
 * independence, IQ imbalance estimation and correction, statistics, AGC. */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/filter.h"
#include "ref.h"

#define N 200000

int main(void)
{
    float *x = malloc(8 * N), *y = malloc(8 * N), *y2 = malloc(8 * N);
    int16_t *s = malloc(4 * N), *t = malloc(4 * N), *t2 = malloc(4 * N);

    /* DC: signal + offset, residual after convergence */
    for (int i = 0; i < N; i++) {
        x[2 * i] = (float)(0.1 * grand() + 0.05);
        x[2 * i + 1] = (float)(0.1 * grand() - 0.03);
    }
    dsp_filt_dc dc, dc2;
    dsp_filt_dc_init(&dc, 0.05f);
    dsp_filt_dc_cf32(&dc, x, y, N);
    CHECK(fabsf(dc.d_re - 0.05f) < 0.008f && fabsf(dc.d_im + 0.03f) < 0.008f, "dc estimate %f %f", dc.d_re, dc.d_im);
    dsp_filt_dc_init(&dc2, 0.05f);
    for (size_t i = 0; i < N;) {
        size_t b = 1 + rnd() % 200;
        if (b > N - i) b = N - i;
        dsp_filt_dc_cf32(&dc2, x + 2 * i, y2 + 2 * i, b);
        i += b;
    }
    double e = 0;
    for (int i = 0; i < 2 * N; i++)
        e = fmax(e, fabs(y[i] - y2[i]));
    CHECK(e < 1e-5, "dc cf32 block-size dependence %g", e);
    for (int i = 0; i < 2 * N; i++)
        s[i] = (int16_t)lrint(fmax(-32768, fmin(32767, x[i] * 32768 * 3)));
    dsp_filt_dc_init(&dc, 0.05f);
    dsp_filt_dc_cs16(&dc, s, t, N);
    dsp_filt_dc_init(&dc2, 0.05f);
    for (size_t i = 0; i < N;) {
        size_t b = 1 + rnd() % 200;
        if (b > N - i) b = N - i;
        dsp_filt_dc_cs16(&dc2, s + 2 * i, t2 + 2 * i, b);
        i += b;
    }
    CHECK(!memcmp(t, t2, 4 * N), "dc cs16 depends on block sizes");
    CHECK(fabsf(dc.d_re - 0.15f * 32768) < 800, "dc cs16 estimate %f", dc.d_re);

    /* IQ imbalance: x = mu s + nu conj(s) with gain 1 dB, phase 3 degrees */
    double g = pow(10, 1.0 / 20), ph = 3 * M_PI / 180;
    for (int i = 0; i < N; i++) {
        double si = grand() * 0.2, sq = grand() * 0.2;
        x[2 * i] = (float)si;
        x[2 * i + 1] = (float)(g * (sq * cos(ph) + si * sin(ph)));
    }
    dsp_filt_iq_est est;
    dsp_filt_iq_est_reset(&est);
    dsp_filt_iq_est_cf32(&est, x, N);
    float gdb, pdeg, w[2];
    dsp_filt_iq_imbalance(&est, &gdb, &pdeg);
    CHECK(fabsf(gdb - 1) < 0.1f && fabsf(pdeg - 3) < 0.5f, "iq imbalance %.3f dB %.3f deg", gdb, pdeg);
    dsp_filt_iq_coef(&est, w);
    dsp_filt_iq_corr_cf32(w, x, y, N);
    dsp_filt_iq_est est2;
    dsp_filt_iq_est_reset(&est2);
    dsp_filt_iq_est_cf32(&est2, y, N);
    double irr0 = 10 * log10(est.p / hypot(est.z_re, est.z_im));
    double irr1 = 10 * log10(est2.p / hypot(est2.z_re, est2.z_im));
    CHECK(irr1 > 60 && irr1 > irr0 + 30, "image rejection %.1f -> %.1f dB", irr0, irr1);
    printf("  IQ: estimated %.3f dB / %.3f deg (true 1 / 3); improperness %.1f -> %.1f dB\n", gdb, pdeg, irr0, irr1);
    /* cs16 estimate equals the double computation; cs16 correction exact */
    for (int i = 0; i < 2 * N; i++)
        s[i] = (int16_t)lrint(x[i] * 32768 * 2);
    dsp_filt_iq_est_reset(&est2);
    dsp_filt_iq_est_cs16(&est2, s, N);
    double pp = 0;
    for (int i = 0; i < 2 * N; i++)
        pp += (double)s[i] * s[i];
    CHECK(est2.p == pp, "iq cs16 power not exact");
    int16_t wq[2] = { (int16_t)lrint(w[0] * 32768), (int16_t)lrint(w[1] * 32768) };
    dsp_filt_iq_corr_cs16(wq, s, t, N);
    int bad = 0;
    for (int i = 0; i < N; i++) {
        long xr = s[2 * i], xi = s[2 * i + 1];
        long tr = (wq[0] * xr + wq[1] * xi + 16384) >> 15, ti = (wq[1] * xr - wq[0] * xi + 16384) >> 15;
        tr = tr > 32767 ? 32767 : tr < -32768 ? -32768 : tr;
        ti = ti > 32767 ? 32767 : ti < -32768 ? -32768 : ti;
        long yr = xr + tr, yi = xi + ti;
        yr = yr > 32767 ? 32767 : yr < -32768 ? -32768 : yr;
        yi = yi > 32767 ? 32767 : yi < -32768 ? -32768 : yi;
        bad += t[2 * i] != yr || t[2 * i + 1] != yi;
    }
    CHECK(bad == 0, "iq cs16 correction: %d mismatches", bad);

    /* stats */
    for (int i = 0; i < 2 * N; i++)
        s[i] = (int16_t)(rnd() & 0xffff);
    s[100] = -32768; s[101] = -32768;
    dsp_filt_stats st = dsp_filt_stats_cs16(s, N);
    double sum = 0, pk = 0;
    for (int i = 0; i < N; i++) {
        double q = (double)s[2 * i] * s[2 * i] + (double)s[2 * i + 1] * s[2 * i + 1];
        sum += q;
        pk = fmax(pk, q);
    }
    CHECK(st.power == sum / N && st.peak == pk, "stats cs16 %f %f vs %f %f", st.power, st.peak, sum / N, pk);
    CHECK(dsp_filt_peak_abs_cs16(s, N) == 32768, "peak_abs cs16");
    for (int i = 0; i < 2 * N; i++)
        x[i] = (float)grand();
    st = dsp_filt_stats_cf32(x, N);
    sum = 0; pk = 0;
    double pa = 0;
    for (int i = 0; i < N; i++) {
        double q = (double)x[2 * i] * x[2 * i] + (double)x[2 * i + 1] * x[2 * i + 1];
        sum += q;
        pk = fmax(pk, q);
        pa = fmax(pa, fmax(fabs(x[2 * i]), fabs(x[2 * i + 1])));
    }
    CHECK(fabs(st.power / (sum / N) - 1) < 1e-5 && fabs(st.peak / pk - 1) < 1e-6, "stats cf32");
    CHECK(dsp_filt_peak_abs_cf32(x, N) == (float)pa, "peak_abs cf32");

    /* AGC converges to the target */
    dsp_filt_agc agc;
    dsp_filt_agc_init(&agc, 0.25f, 0.5f, 0.2f, 0.01f, 100.0f);
    for (int blk = 0; blk < 60; blk++)
        dsp_filt_agc_cf32(&agc, x + 2 * 300 * (blk % 50), y, 300);
    st = dsp_filt_stats_cf32(y, 300);
    CHECK(fabs(sqrt(st.power) - 0.25) < 0.03, "agc rms %f", sqrt(st.power));

    printf("%s\n", g_fail ? "test_fe: FAILED" : "test_fe: OK");
    return g_fail != 0;
}
