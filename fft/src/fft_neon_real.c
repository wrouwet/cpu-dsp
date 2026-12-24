/* Real-FFT pre/post-processing (placeholder: plain C). */
#include "fft_internal.h"

void fft_real_f32_neon(const float *tw, const float *x, float *z, int nc, int inverse)
{
    if (!inverse) {
        float r0 = x[0], i0 = x[1];
        for (int k = 1; k <= nc / 2; k++) {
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
        for (int k = 1; k <= nc / 2; k++) {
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
static inline int qmul(int a, int w) { return sat16((a * w + 16384) >> 15); }
static inline int hadd(int a, int b, int h) { return h ? (a + b) >> 1 : sat16(a + b); }
static inline int hsub(int a, int b, int h) { return h ? (a - b) >> 1 : sat16(a - b); }

void fft_real_s16_neon(const int16_t *tw, const int16_t *x, int16_t *z, int nc, int inverse,
                       int halve)
{
    const int16_t *wr_ = tw, *wi_ = tw + nc;
    if (!inverse) {
        int r0 = x[0], i0 = x[1];
        for (int k = 1; k <= nc / 2; k++) {
            int j = nc - k;
            int ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = -x[2 * j + 1];
            int er = (ar + br) >> 1, ei = (ai + bi) >> 1;
            int or_ = (ai - bi) >> 1, oi = (br - ar) >> 1;
            int wr = wr_[k], wi = wi_[k];
            int tr = sat16((wr * or_ - wi * oi + 16384) >> 15);
            int ti = sat16((wr * oi + wi * or_ + 16384) >> 15);
            z[2 * k] = (int16_t)hadd(er, tr, halve); z[2 * k + 1] = (int16_t)hadd(ei, ti, halve);
            z[2 * j] = (int16_t)hsub(er, tr, halve); z[2 * j + 1] = (int16_t)hsub(ti, ei, halve);
        }
        z[0] = (int16_t)hadd(r0, i0, halve); z[1] = 0;
        z[2 * nc] = (int16_t)hsub(r0, i0, halve); z[2 * nc + 1] = 0;
    } else {
        int x0 = x[0], xn = x[2 * nc];
        for (int k = 1; k <= nc / 2; k++) {
            int j = nc - k;
            int ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = -x[2 * j + 1];
            int h1r = hadd(ar, br, halve), h1i = hadd(ai, bi, halve);
            int h2r = hsub(ar, br, halve), h2i = hsub(ai, bi, halve);
            int wr = wr_[k], wi = -wi_[k];
            int or_ = sat16((h2r * wr - h2i * wi + 16384) >> 15);
            int oi = sat16((h2r * wi + h2i * wr + 16384) >> 15);
            z[2 * k] = (int16_t)sat16(h1r - oi); z[2 * k + 1] = (int16_t)sat16(h1i + or_);
            z[2 * j] = (int16_t)sat16(h1r + oi); z[2 * j + 1] = (int16_t)sat16(or_ - h1i);
        }
        z[0] = (int16_t)hadd(x0, xn, halve); z[1] = (int16_t)hsub(x0, xn, halve);
    }
    (void)qmul;
}
