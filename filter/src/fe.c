/* Front-end corrections: DC offset, IQ imbalance, power/peak, AGC. */
#include <math.h>
#include <string.h>
#include "filt_int.h"
#if FILT_NEON
#include <arm_neon.h>
#endif

#define DC_SUB 64

static inline int16_t sat16(int32_t v)
{
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

/* ---- DC offset ---- */

void dsp_filt_dc_init(dsp_filt_dc *s, float alpha)
{
    memset(s, 0, sizeof(*s));
    s->alpha = alpha;
}

static void dc_update(dsp_filt_dc *s)
{
    float mr = (float)(s->acc_re / DC_SUB), mi = (float)(s->acc_im / DC_SUB);
    s->d_re += s->alpha * (mr - s->d_re);
    s->d_im += s->alpha * (mi - s->d_im);
    s->fill = 0;
    s->acc_re = s->acc_im = 0;
}

static void dc_seg_cf32(const float *in, float *out, size_t c, float dr, float di,
                        double *sr, double *si)
{
    size_t i = 0;
    float ar = 0, ai = 0;
#if FILT_NEON
    float32x4_t d = { dr, di, dr, di }, acc = vdupq_n_f32(0);
    for (; i + 2 <= c; i += 2) {
        float32x4_t x = vld1q_f32(in + 2 * i);
        acc = vaddq_f32(acc, x);
        vst1q_f32(out + 2 * i, vsubq_f32(x, d));
    }
    ar = vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 2);
    ai = vgetq_lane_f32(acc, 1) + vgetq_lane_f32(acc, 3);
#endif
    for (; i < c; i++) {
        float xr = in[2 * i], xi = in[2 * i + 1];
        ar += xr;
        ai += xi;
        out[2 * i] = xr - dr;
        out[2 * i + 1] = xi - di;
    }
    *sr += ar;
    *si += ai;
}

static int32_t f2i(float v)
{
    float r = rintf(v);
    return r > 32767.f ? 32767 : r < -32768.f ? -32768 : (int32_t)r;
}

static void dc_seg_cs16(const int16_t *in, int16_t *out, size_t c, int16_t dr, int16_t di,
                        double *sr, double *si)
{
    size_t i = 0;
    int32_t ar = 0, ai = 0;
#if FILT_NEON
    int16x8_t d = { dr, di, dr, di, dr, di, dr, di };
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    for (; i + 4 <= c; i += 4) {
        int16x8_t x = vld1q_s16(in + 2 * i);
        a0 = vaddw_s16(a0, vget_low_s16(x));
        a1 = vaddw_high_s16(a1, x);
        vst1q_s16(out + 2 * i, vqsubq_s16(x, d));
    }
    int32x4_t a = vaddq_s32(a0, a1);
    ar = vgetq_lane_s32(a, 0) + vgetq_lane_s32(a, 2);
    ai = vgetq_lane_s32(a, 1) + vgetq_lane_s32(a, 3);
#endif
    for (; i < c; i++) {
        ar += in[2 * i];
        ai += in[2 * i + 1];
        out[2 * i] = sat16(in[2 * i] - dr);
        out[2 * i + 1] = sat16(in[2 * i + 1] - di);
    }
    *sr += ar;
    *si += ai;
}

void dsp_filt_dc_cf32(dsp_filt_dc *s, const float *in, float *out, size_t n)
{
    while (n) {
        size_t c = (size_t)(DC_SUB - s->fill);
        if (c > n)
            c = n;
        dc_seg_cf32(in, out, c, s->d_re, s->d_im, &s->acc_re, &s->acc_im);
        s->fill += (int)c;
        if (s->fill == DC_SUB)
            dc_update(s);
        in += 2 * c;
        out += 2 * c;
        n -= c;
    }
}

void dsp_filt_dc_cs16(dsp_filt_dc *s, const int16_t *in, int16_t *out, size_t n)
{
    while (n) {
        size_t c = (size_t)(DC_SUB - s->fill);
        if (c > n)
            c = n;
        dc_seg_cs16(in, out, c, (int16_t)f2i(s->d_re), (int16_t)f2i(s->d_im), &s->acc_re, &s->acc_im);
        s->fill += (int)c;
        if (s->fill == DC_SUB)
            dc_update(s);
        in += 2 * c;
        out += 2 * c;
        n -= c;
    }
}

/* ---- IQ imbalance ---- */

void dsp_filt_iq_est_reset(dsp_filt_iq_est *e)
{
    memset(e, 0, sizeof(*e));
}

void dsp_filt_iq_est_cf32(dsp_filt_iq_est *e, const float *in, size_t n)
{
    double p = 0, zr = 0, zi = 0;
    size_t i = 0;
    while (i < n) {           /* float partial sums over <= 1024 samples */
        size_t end = n - i > 1024 ? i + 1024 : n;
        float fp = 0, fzr = 0, fzi = 0;
#if FILT_NEON
        float32x4_t a2 = vdupq_n_f32(0), ax = vdupq_n_f32(0);
        for (; i + 2 <= end; i += 2) {
            float32x4_t x = vld1q_f32(in + 2 * i);
            a2 = vfmaq_f32(a2, x, x);                  /* re^2 im^2 */
            ax = vfmaq_f32(ax, x, vrev64q_f32(x));     /* re*im im*re */
        }
        fp = vaddvq_f32(a2);
        fzr = vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 2) - vgetq_lane_f32(a2, 1) - vgetq_lane_f32(a2, 3);
        fzi = vaddvq_f32(ax);
#endif
        for (; i < end; i++) {
            float xr = in[2 * i], xi = in[2 * i + 1];
            fp += xr * xr + xi * xi;
            fzr += xr * xr - xi * xi;
            fzi += 2 * xr * xi;
        }
        p += fp;
        zr += fzr;
        zi += fzi;
    }
    e->p += p;
    e->z_re += zr;
    e->z_im += zi;
    e->n += (double)n;
}

void dsp_filt_iq_est_cs16(dsp_filt_iq_est *e, const int16_t *in, size_t n)
{
    int64_t ii = 0, qq = 0, iq = 0;
    size_t i = 0;
#if FILT_NEON
    int64x2_t aii = vdupq_n_s64(0), aqq = vdupq_n_s64(0), aiq = vdupq_n_s64(0);
    for (; i + 8 <= n; i += 8) {
        int16x8x2_t x = vld2q_s16(in + 2 * i);
        aii = vpadalq_s32(aii, vmull_s16(vget_low_s16(x.val[0]), vget_low_s16(x.val[0])));
        aii = vpadalq_s32(aii, vmull_high_s16(x.val[0], x.val[0]));
        aqq = vpadalq_s32(aqq, vmull_s16(vget_low_s16(x.val[1]), vget_low_s16(x.val[1])));
        aqq = vpadalq_s32(aqq, vmull_high_s16(x.val[1], x.val[1]));
        aiq = vpadalq_s32(aiq, vmull_s16(vget_low_s16(x.val[0]), vget_low_s16(x.val[1])));
        aiq = vpadalq_s32(aiq, vmull_high_s16(x.val[0], x.val[1]));
    }
    ii = vaddvq_s64(aii);
    qq = vaddvq_s64(aqq);
    iq = vaddvq_s64(aiq);
#endif
    for (; i < n; i++) {
        int32_t a = in[2 * i], b = in[2 * i + 1];
        ii += a * a;
        qq += b * b;
        iq += a * b;
    }
    e->p += (double)(ii + qq);
    e->z_re += (double)(ii - qq);
    e->z_im += 2.0 * (double)iq;
    e->n += (double)n;
}

int dsp_filt_iq_coef(const dsp_filt_iq_est *e, float w[2])
{
    w[0] = w[1] = 0;
    if (e->n <= 0 || e->p <= 0)
        return -1;
    double z2 = e->z_re * e->z_re + e->z_im * e->z_im;
    double s = sqrt(fmax(e->p * e->p - z2, 0.0));
    double d = e->p + s;
    w[0] = (float)(-e->z_re / d);
    w[1] = (float)(-e->z_im / d);
    return 0;
}

int dsp_filt_iq_imbalance(const dsp_filt_iq_est *e, float *gain_db, float *phase_deg)
{
    if (e->n <= 0 || e->p <= 0)
        return -1;
    double eii = (e->p + e->z_re) / 2, eqq = (e->p - e->z_re) / 2, eiq = e->z_im / 2;
    if (eii <= 0 || eqq <= 0)
        return -1;
    *gain_db = (float)(10 * log10(eqq / eii));
    *phase_deg = (float)(asin(fmax(-1.0, fmin(1.0, eiq / sqrt(eii * eqq)))) * 180.0 / M_PI);
    return 0;
}

void dsp_filt_iq_corr_cf32(const float w[2], const float *in, float *out, size_t n)
{
    float wr = w[0], wi = w[1];
    size_t i = 0;
#if FILT_NEON
    float32x4_t a = { 1 + wr, 1 - wr, 1 + wr, 1 - wr }, b = vdupq_n_f32(wi);
    for (; i + 2 <= n; i += 2) {
        float32x4_t x = vld1q_f32(in + 2 * i);
        vst1q_f32(out + 2 * i, vfmaq_f32(vmulq_f32(x, a), vrev64q_f32(x), b));
    }
#endif
    for (; i < n; i++) {
        float xr = in[2 * i], xi = in[2 * i + 1];
        out[2 * i] = xr * (1 + wr) + xi * wi;
        out[2 * i + 1] = xi * (1 - wr) + xr * wi;
    }
}

void dsp_filt_iq_corr_cs16(const int16_t w_q15[2], const int16_t *in, int16_t *out, size_t n)
{
    int32_t wr = w_q15[0], wi = w_q15[1];
    size_t i = 0;
    if (wr > 16384 || wr < -16384 || wi > 16384 || wi < -16384)
        return;
#if FILT_NEON
    int16x4_t vwr = vdup_n_s16((int16_t)wr), vwi = vdup_n_s16((int16_t)wi);
    for (; i + 8 <= n; i += 8) {
        int16x8x2_t x = vld2q_s16(in + 2 * i);
        int16x8_t I = x.val[0], Q = x.val[1];
        int32x4_t rl = vmlal_s16(vmull_s16(vget_low_s16(I), vwr), vget_low_s16(Q), vwi);
        int32x4_t rh = vmlal_high_s16(vmull_high_s16(I, vcombine_s16(vwr, vwr)), Q, vcombine_s16(vwi, vwi));
        int32x4_t il = vmlsl_s16(vmull_s16(vget_low_s16(I), vwi), vget_low_s16(Q), vwr);
        int32x4_t ih = vmlsl_high_s16(vmull_high_s16(I, vcombine_s16(vwi, vwi)), Q, vcombine_s16(vwr, vwr));
        int16x8_t tr = vqrshrn_high_n_s32(vqrshrn_n_s32(rl, 15), rh, 15);
        int16x8_t ti = vqrshrn_high_n_s32(vqrshrn_n_s32(il, 15), ih, 15);
        int16x8x2_t y = { { vqaddq_s16(I, tr), vqaddq_s16(Q, ti) } };
        vst2q_s16(out + 2 * i, y);
    }
#endif
    for (; i < n; i++) {
        int32_t xr = in[2 * i], xi = in[2 * i + 1];
        int32_t tr = sat16((wr * xr + wi * xi + 16384) >> 15);
        int32_t ti = sat16((wi * xr - wr * xi + 16384) >> 15);
        out[2 * i] = sat16(xr + tr);
        out[2 * i + 1] = sat16(xi + ti);
    }
}

/* ---- power, peak ---- */

dsp_filt_stats dsp_filt_stats_cf32(const float *x, size_t n)
{
    dsp_filt_stats s = { 0, 0 };
    double sum = 0;
    float pk = 0;
    size_t i = 0;
    while (i < n) {
        size_t end = n - i > 1024 ? i + 1024 : n;
        float fs = 0;
#if FILT_NEON
        float32x4_t a0 = vdupq_n_f32(0), m = vdupq_n_f32(0);
        for (; i + 4 <= end; i += 4) {
            float32x4_t u = vld1q_f32(x + 2 * i), v = vld1q_f32(x + 2 * i + 4);
            float32x4_t p = vpaddq_f32(vmulq_f32(u, u), vmulq_f32(v, v));
            a0 = vaddq_f32(a0, p);
            m = vmaxq_f32(m, p);
        }
        fs = vaddvq_f32(a0);
        float mm = vmaxvq_f32(m);
        if (mm > pk)
            pk = mm;
#endif
        for (; i < end; i++) {
            float p = x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
            fs += p;
            if (p > pk)
                pk = p;
        }
        sum += fs;
    }
    if (n) {
        s.power = sum / (double)n;
        s.peak = pk;
    }
    return s;
}

dsp_filt_stats dsp_filt_stats_cs16(const int16_t *x, size_t n)
{
    dsp_filt_stats s = { 0, 0 };
    uint64_t sum = 0;
    uint32_t pk = 0;
    size_t i = 0;
#if FILT_NEON
    uint64x2_t acc = vdupq_n_u64(0);
    uint32x4_t m = vdupq_n_u32(0);
    for (; i + 4 <= n; i += 4) {
        int16x8_t v = vld1q_s16(x + 2 * i);
        uint32x4_t lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(v), vget_low_s16(v)));
        uint32x4_t hi = vreinterpretq_u32_s32(vmull_high_s16(v, v));
        uint32x4_t p = vpaddq_u32(lo, hi);        /* |x|^2 <= 2^31 */
        acc = vpadalq_u32(acc, p);
        m = vmaxq_u32(m, p);
    }
    sum = vaddvq_u64(acc);
    pk = vmaxvq_u32(m);
#endif
    for (; i < n; i++) {
        uint32_t p = (uint32_t)(x[2 * i] * x[2 * i]) + (uint32_t)(x[2 * i + 1] * x[2 * i + 1]);
        sum += p;
        if (p > pk)
            pk = p;
    }
    if (n) {
        s.power = (double)sum / (double)n;
        s.peak = pk;
    }
    return s;
}

float dsp_filt_peak_abs_cf32(const float *x, size_t n)
{
    float m = 0;
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    float32x4_t v = vdupq_n_f32(0);
    for (; i + 4 <= n; i += 4)
        v = vmaxq_f32(v, vabsq_f32(vld1q_f32(x + i)));
    m = vmaxvq_f32(v);
#endif
    for (; i < n; i++)
        if (fabsf(x[i]) > m)
            m = fabsf(x[i]);
    return m;
}

int dsp_filt_peak_abs_cs16(const int16_t *x, size_t n)
{
    int mx = 0, mn = 0;
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    int16x8_t a = vdupq_n_s16(0), b = vdupq_n_s16(0);
    for (; i + 8 <= n; i += 8) {
        int16x8_t v = vld1q_s16(x + i);
        a = vmaxq_s16(a, v);
        b = vminq_s16(b, v);
    }
    mx = vmaxvq_s16(a);
    mn = vminvq_s16(b);
#endif
    for (; i < n; i++) {
        if (x[i] > mx)
            mx = x[i];
        if (x[i] < mn)
            mn = x[i];
    }
    return mx > -mn ? mx : -mn;
}

/* ---- AGC ---- */

void dsp_filt_agc_init(dsp_filt_agc *a, float target_rms, float attack, float decay,
                       float min_gain, float max_gain)
{
    a->gain = 1.0f;
    a->target_rms = target_rms;
    a->attack = attack;
    a->decay = decay;
    a->min_gain = min_gain;
    a->max_gain = max_gain;
    if (a->gain < min_gain)
        a->gain = min_gain;
    if (a->gain > max_gain)
        a->gain = max_gain;
}

void dsp_filt_agc_cf32(dsp_filt_agc *a, const float *in, float *out, size_t n)
{
    if (!n)
        return;
    double p = dsp_filt_stats_cf32(in, n).power;
    float g0 = a->gain, gt = p > 0 ? a->target_rms / (float)sqrt(p) : a->max_gain;
    if (gt > a->max_gain)
        gt = a->max_gain;
    if (gt < a->min_gain)
        gt = a->min_gain;
    float g1 = g0 + (gt < g0 ? a->attack : a->decay) * (gt - g0);
    float step = (g1 - g0) / (float)n;
    size_t i = 0;
#if FILT_NEON
    float32x4_t gb = vaddq_f32(vdupq_n_f32(g0), vmulq_n_f32((float32x4_t){ 1, 1, 2, 2 }, step));
    for (; i + 2 <= n; i += 2) {
        float32x4_t gi = vaddq_f32(gb, vdupq_n_f32(step * (float)i));
        vst1q_f32(out + 2 * i, vmulq_f32(vld1q_f32(in + 2 * i), gi));
    }
#endif
    for (; i < n; i++) {
        float gi = g0 + step * (float)(i + 1);
        out[2 * i] = in[2 * i] * gi;
        out[2 * i + 1] = in[2 * i + 1] * gi;
    }
    a->gain = g1;
}
