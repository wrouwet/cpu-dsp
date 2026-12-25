/* Measurements: RSRP / noise / SINR from reference REs, RSSI / RSRQ, and
 * block powers.
 *
 * h_k = y_k conj(x_k) / |x_k|^2. The signal estimate is the average of h
 * over a window of `win` adjacent REs (the channel is assumed flat over
 * the window); its power, corrected for the noise left in the average, is
 * the RSRP; the residual h_k - mean is the noise (scaled by win/(win-1) for
 * the degree of freedom the mean takes). */
#include <math.h>
#include "sync_internal.h"

int dsp_sync_meas_ref(const float *y, const float *x, int n, int win, const float *sym, int nsc,
                      struct dsp_sync_meas *m)
{
    if (n < 2) return -1;
    if (win < 2) win = 2;
    if (win > n) win = n;
    double sp = 0, np = 0;
    int cnt = 0;
    for (int b = 0; b + win <= n; b += win, cnt++) {
        double ar = 0, ai = 0;
        float hr[64], hi[64];
        int w = win > 64 ? 64 : win;
        for (int k = 0; k < w; k++) {
            float yr = y[2 * (b + k)], yi = y[2 * (b + k) + 1], xr = x[2 * (b + k)], xi = x[2 * (b + k) + 1];
            float e = xr * xr + xi * xi;
            e = e > 0 ? 1.f / e : 0.f;
            hr[k] = (yr * xr + yi * xi) * e;
            hi[k] = (yi * xr - yr * xi) * e;
            ar += hr[k];
            ai += hi[k];
        }
        ar /= w;
        ai /= w;
        double res = 0;
        for (int k = 0; k < w; k++) res += (hr[k] - ar) * (hr[k] - ar) + (hi[k] - ai) * (hi[k] - ai);
        double nk = res / (w - 1);
        np += nk;
        sp += ar * ar + ai * ai - nk / w;
    }
    m->noise = (float)(np / cnt);
    m->rsrp = (float)fmax(sp / cnt, 0.0);
    m->sinr_db = m->noise > 0 ? 10.f * log10f(fmaxf(m->rsrp, 1e-30f) / m->noise) : 99.f;
    m->rssi = 0;
    m->rsrq_db = 0;
    if (sym && nsc > 0) {
        m->rssi = dsp_sync_power_cf32(sym, nsc);
        /* RSRQ = N_RB RSRP / RSSI_total, RSSI_total = nsc rssi, N_RB = nsc / 12 */
        if (m->rssi > 0) m->rsrq_db = 10.f * log10f(fmaxf(m->rsrp, 1e-30f) / (12.f * m->rssi));
    }
    return 0;
}

float dsp_sync_power_cf32(const float *x, long n)
{
    double e = 0;
    long i = 0;
#ifdef SYNC_NEON
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t u = vld1q_f32(x + 2 * i), v = vld1q_f32(x + 2 * i + 4);
        a0 = vfmaq_f32(a0, u, u);
        a1 = vfmaq_f32(a1, v, v);
        if ((i & 4095) == 4092) { e += vaddvq_f32(vaddq_f32(a0, a1)); a0 = a1 = vdupq_n_f32(0); }
    }
    e += vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < n; i++) e += (double)x[2 * i] * x[2 * i] + (double)x[2 * i + 1] * x[2 * i + 1];
    return n > 0 ? (float)(e / n) : 0.f;
}

float dsp_sync_power_cs16(const int16_t *x, long n)
{
    int64_t e = 0;
    long i = 0;
#ifdef SYNC_NEON
    uint64x2_t acc = vdupq_n_u64(0);
    for (; i + 4 <= n; i += 4) {   /* each product <= 2^30, as uint32 */
        int16x8_t v = vld1q_s16(x + 2 * i);
        acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vmull_s16(vget_low_s16(v), vget_low_s16(v))));
        acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vmull_high_s16(v, v)));
    }
    e = (int64_t)(vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1));
#endif
    for (; i < n; i++) e += (int32_t)x[2 * i] * x[2 * i] + (int32_t)x[2 * i + 1] * x[2 * i + 1];
    return n > 0 ? (float)((double)e / n) : 0.f;
}
