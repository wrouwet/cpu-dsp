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

void fft_real_s16_neon(const int16_t *tw, const int16_t *x, int16_t *z, int nc, int inverse,
                       int halve)
{
}
