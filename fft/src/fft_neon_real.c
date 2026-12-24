/* Real-FFT pre/post-processing: bins k and nc-k are combined pairwise,
 * four (f32) or eight (Q15) k per vector with the mirrored block reversed
 * in registers; the few middle bins and k = 0 in plain C. */
#include <arm_neon.h>
#include "fft_internal.h"

static inline float32x4_t rev4(float32x4_t v)
{
    v = vrev64q_f32(v);
    return vextq_f32(v, v, 2);
}

static inline int16x8_t rev8(int16x8_t v)
{
    v = vrev64q_s16(v);
    return vextq_s16(v, v, 4);
}

static void real_f32_c(const float *tw, const float *x, float *z, int nc, int inverse, int k0);

void fft_real_f32_neon(const float *tw, const float *x, float *z, int nc, int inverse)
{
    const float *twr = tw, *twi = tw + nc;
    int k = 1;
    for (; k + 3 < nc - k - 3; k += 4) {
        int j = nc - k - 3;                  /* mirror block j..j+3 = nc-k-3 .. nc-k */
        float32x4x2_t A = vld2q_f32(x + 2 * k), M = vld2q_f32(x + 2 * j);
        /* B = conj Z[nc-k]: br = rev(M.re), bi = -rev(M.im) = -mq */
        float32x4_t ar = A.val[0], ai = A.val[1];
        float32x4_t br = rev4(M.val[0]), mq = rev4(M.val[1]);
        float32x4_t yr, yi, mr, mi;
        if (!inverse) {
            /* X = (A+B)/2 + W (A-B)/(2j), with W/2 from the table */
            float32x4_t wr = vld1q_f32(twr + 2 * nc + k), wi = vld1q_f32(twi + 2 * nc + k);
            float32x4_t s1 = vaddq_f32(ar, br), s2 = vsubq_f32(ai, mq);
            float32x4_t d1 = vaddq_f32(ai, mq), d2 = vsubq_f32(br, ar);
            float32x4_t tr = vfmsq_f32(vmulq_f32(wr, d1), wi, d2);
            float32x4_t ti = vfmaq_f32(vmulq_f32(wr, d2), wi, d1);
            yr = vfmaq_n_f32(tr, s1, 0.5f); yi = vfmaq_n_f32(ti, s2, 0.5f);
            mr = vnegq_f32(vfmsq_n_f32(tr, s1, 0.5f)); mi = vfmsq_n_f32(ti, s2, 0.5f);
        } else {
            float32x4_t wr = vld1q_f32(twr + k), wi = vld1q_f32(twi + k);
            float32x4_t er = vaddq_f32(ar, br), ei = vsubq_f32(ai, mq);
            float32x4_t dr = vsubq_f32(ar, br), di = vaddq_f32(ai, mq);
            /* O = (A - B) W^-k */
            float32x4_t or_ = vfmaq_f32(vmulq_f32(dr, wr), di, wi);
            float32x4_t oi = vfmsq_f32(vmulq_f32(di, wr), dr, wi);
            yr = vsubq_f32(er, oi); yi = vaddq_f32(ei, or_);
            mr = vaddq_f32(er, oi); mi = vsubq_f32(or_, ei);
        }
        float32x4x2_t Y = {{yr, yi}}, Mo = {{rev4(mr), rev4(mi)}};
        vst2q_f32(z + 2 * k, Y);
        vst2q_f32(z + 2 * j, Mo);
    }
    real_f32_c(tw, x, z, nc, inverse, k);
}

static void real_f32_c(const float *tw, const float *x, float *z, int nc, int inverse, int k0)
{
    if (!inverse) {
        float r0 = x[0], i0 = x[1];
        for (int k = k0; k <= nc / 2; k++) {
            int j = nc - k;
            float ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = -x[2 * j + 1];
            float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
            float or_ = 0.5f * (ai - bi), oi = -0.5f * (ar - br);
            float wr = tw[k], wi = tw[nc + k];
            float tr = wr * or_ - wi * oi, ti = wr * oi + wi * or_;
            z[2 * k] = er + tr; z[2 * k + 1] = ei + ti;
            z[2 * j] = er - tr; z[2 * j + 1] = -(ei - ti);
        }
        z[0] = r0 + i0; z[1] = 0;
        z[2 * nc] = r0 - i0; z[2 * nc + 1] = 0;
    } else {
        float x0 = x[0], xn = x[2 * nc];
        for (int k = k0; k <= nc / 2; k++) {
            int j = nc - k;
            float ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = -x[2 * j + 1];
            float er = ar + br, ei = ai + bi, dr = ar - br, di = ai - bi;
            float wr = tw[k], wi = -tw[nc + k];
            float or_ = dr * wr - di * wi, oi = dr * wi + di * wr;
            z[2 * k] = er - oi; z[2 * k + 1] = ei + or_;
            z[2 * j] = er + oi; z[2 * j + 1] = -ei + or_;
        }
        z[0] = x0 + xn; z[1] = x0 - xn;
    }
}

static inline int sat16(int v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : v; }
/* SQRDMULH, SQRDMLAH, SQRDMLSH on one lane */
static inline int qrdmulh(int a, int b) { return sat16((2 * a * b + 32768) >> 16); }
static inline int qrdmlah(int acc, int a, int b)
{
    long v = ((long)acc * 65536 + 2L * a * b + 32768) >> 16;
    return v > 32767 ? 32767 : v < -32768 ? -32768 : (int)v;
}
static inline int qrdmlsh(int acc, int a, int b) { return qrdmlah(acc, a, -b); }
static inline int hadd(int a, int b, int h) { return h ? (a + b) >> 1 : sat16(a + b); }
static inline int hsub(int a, int b, int h) { return h ? (a - b) >> 1 : sat16(a - b); }

static inline int16x8_t vadd_h(int16x8_t a, int16x8_t b, int h) { return h ? vhaddq_s16(a, b) : vqaddq_s16(a, b); }
static inline int16x8_t vsub_h(int16x8_t a, int16x8_t b, int h) { return h ? vhsubq_s16(a, b) : vqsubq_s16(a, b); }

void fft_real_s16_neon(const int16_t *tw, const int16_t *x, int16_t *z, int nc, int inverse,
                       int halve)
{
    const int16_t *wr_ = tw, *wi_ = tw + nc;
    int k = 1;
    int16_t x0 = x[0], x1 = x[1], xn = x[2 * nc];
    for (; k + 7 < nc - k - 7; k += 8) {
        int j = nc - k - 7;
        int16x8x2_t A = vld2q_s16(x + 2 * k), M = vld2q_s16(x + 2 * j);
        int16x8_t ar = A.val[0], ai = A.val[1];
        int16x8_t br = rev8(M.val[0]), bi = vqnegq_s16(rev8(M.val[1]));
        int16x8_t wr = vld1q_s16(wr_ + k), wi = vld1q_s16(wi_ + k);
        int16x8_t yr, yi, mr, mi;
        if (!inverse) {
            int16x8_t er = vhaddq_s16(ar, br), ei = vhaddq_s16(ai, bi);
            int16x8_t or_ = vhsubq_s16(ai, bi), oi = vhsubq_s16(br, ar);
            int16x8_t tr = vqrdmlshq_s16(vqrdmulhq_s16(wr, or_), wi, oi);
            int16x8_t ti = vqrdmlahq_s16(vqrdmulhq_s16(wr, oi), wi, or_);
            yr = vadd_h(er, tr, halve); yi = vadd_h(ei, ti, halve);
            mr = vsub_h(er, tr, halve); mi = vsub_h(ti, ei, halve);
        } else {
            int16x8_t h1r = vadd_h(ar, br, halve), h1i = vadd_h(ai, bi, halve);
            int16x8_t h2r = vsub_h(ar, br, halve), h2i = vsub_h(ai, bi, halve);
            wi = vnegq_s16(wi);
            int16x8_t or_ = vqrdmlshq_s16(vqrdmulhq_s16(h2r, wr), h2i, wi);
            int16x8_t oi = vqrdmlahq_s16(vqrdmulhq_s16(h2r, wi), h2i, wr);
            yr = vqsubq_s16(h1r, oi); yi = vqaddq_s16(h1i, or_);
            mr = vqaddq_s16(h1r, oi); mi = vqsubq_s16(or_, h1i);
        }
        int16x8x2_t Y = {{yr, yi}}, Mo = {{rev8(mr), rev8(mi)}};
        vst2q_s16(z + 2 * k, Y);
        vst2q_s16(z + 2 * j, Mo);
    }
    if (!inverse) {
        for (; k <= nc / 2; k++) {
            int j = nc - k;
            int ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = sat16(-x[2 * j + 1]);
            int er = (ar + br) >> 1, ei = (ai + bi) >> 1;
            int or_ = (ai - bi) >> 1, oi = (br - ar) >> 1;
            int wr = wr_[k], wi = wi_[k];
            int tr = qrdmlsh(qrdmulh(wr, or_), wi, oi);
            int ti = qrdmlah(qrdmulh(wr, oi), wi, or_);
            z[2 * k] = (int16_t)hadd(er, tr, halve); z[2 * k + 1] = (int16_t)hadd(ei, ti, halve);
            z[2 * j] = (int16_t)hsub(er, tr, halve); z[2 * j + 1] = (int16_t)hsub(ti, ei, halve);
        }
        z[0] = (int16_t)hadd(x0, x1, halve); z[1] = 0;
        z[2 * nc] = (int16_t)hsub(x0, x1, halve); z[2 * nc + 1] = 0;
    } else {
        for (; k <= nc / 2; k++) {
            int j = nc - k;
            int ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = sat16(-x[2 * j + 1]);
            int h1r = hadd(ar, br, halve), h1i = hadd(ai, bi, halve);
            int h2r = hsub(ar, br, halve), h2i = hsub(ai, bi, halve);
            int wr = wr_[k], wi = -wi_[k];
            int or_ = qrdmlsh(qrdmulh(h2r, wr), h2i, wi);
            int oi = qrdmlah(qrdmulh(h2r, wi), h2i, wr);
            z[2 * k] = (int16_t)sat16(h1r - oi); z[2 * k + 1] = (int16_t)sat16(h1i + or_);
            z[2 * j] = (int16_t)sat16(h1r + oi); z[2 * j + 1] = (int16_t)sat16(or_ - h1i);
        }
        z[0] = (int16_t)hadd(x0, xn, halve); z[1] = (int16_t)hsub(x0, xn, halve);
    }
}
