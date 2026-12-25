/* Minimal receiver: 2 receive antennas, 2 layers, one PRB group of DMRS
 * type 1 (both ports in CDM group 0), LS + CDM despreading, linear
 * frequency interpolation, noise estimate, MMSE, and the demapper inputs
 * (x, nvar). Prints the EVM and the mean |x - s|^2 / nvar (about 1 when
 * nvar is calibrated). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <dsp/eq.h>

/* the API takes dsp_cf32_t; this example keeps interleaved float arrays */
#define CF(p) ((dsp_cf32_t *)(p))
#define CCF(p) ((const dsp_cf32_t *)(p))
#define CFA(p) ((dsp_cf32_t *const *)(p))
#define CCFA(p) ((const dsp_cf32_t *const *)(p))

enum { NPRB = 25, NSC = 12 * NPRB, NPIL = 6 * NPRB };

static unsigned rs = 1;
static float urand(void) { rs = rs * 1103515245u + 12345u; return ((rs >> 8) & 0xffff) / 65536.0f; }
static float gauss(void)
{
    float u = urand() + 1e-7f, v = urand();
    return sqrtf(-2 * logf(u)) * cosf(6.2831853f * v);
}

int main(void)
{
    static float h[4][2 * NSC], y_dmrs[2][2 * NSC], y_data[2][2 * NSC], s[2][2 * NSC];
    static float ref[2 * NPIL], pil[2 * NPIL], est[2 * NPIL], hi[4][2 * NSC], x[2][2 * NSC], nv[2][NSC];
    const float s2 = 0.01f;   /* 20 dB */
    /* a smooth channel per (rx, layer): two paths */
    for (int q = 0; q < 4; q++) {
        float a = gauss(), b = gauss(), c = gauss(), d = gauss(), t = 0.02f * urand();
        for (int k = 0; k < NSC; k++) {
            float ph = -6.2831853f * k * t;
            h[q][2 * k] = 0.6f * a + 0.4f * (c * cosf(ph) - d * sinf(ph));
            h[q][2 * k + 1] = 0.6f * b + 0.4f * (c * sinf(ph) + d * cosf(ph));
        }
    }
    for (int i = 0; i < NPIL; i++) {
        ref[2 * i] = (urand() < 0.5f ? -1 : 1) * 0.70710678f;
        ref[2 * i + 1] = (urand() < 0.5f ? -1 : 1) * 0.70710678f;
    }
    /* transmit: DMRS on even subcarriers (port 1 with w_f = -1 on odd pilot
     * indices), QPSK data in another symbol */
    for (int k = 0; k < NSC; k++)
        for (int l = 0; l < 2; l++) {
            s[l][2 * k] = (urand() < 0.5f ? -1 : 1) * 0.70710678f;
            s[l][2 * k + 1] = (urand() < 0.5f ? -1 : 1) * 0.70710678f;
        }
    for (int r = 0; r < 2; r++)
        for (int k = 0; k < NSC; k++) {
            float dr = gauss() * sqrtf(s2 / 2), di = gauss() * sqrtf(s2 / 2);
            float er = gauss() * sqrtf(s2 / 2), ei = gauss() * sqrtf(s2 / 2);
            for (int l = 0; l < 2; l++) {
                const float *hh = h[r * 2 + l] + 2 * k;
                if (k % 2 == 0) {
                    int i = k / 2;
                    float w = (l == 1 && (i & 1)) ? -1.0f : 1.0f;
                    dr += w * (hh[0] * ref[2 * i] - hh[1] * ref[2 * i + 1]);
                    di += w * (hh[0] * ref[2 * i + 1] + hh[1] * ref[2 * i]);
                }
                er += hh[0] * s[l][2 * k] - hh[1] * s[l][2 * k + 1];
                ei += hh[0] * s[l][2 * k + 1] + hh[1] * s[l][2 * k];
            }
            y_dmrs[r][2 * k] = dr; y_dmrs[r][2 * k + 1] = di;
            y_data[r][2 * k] = er; y_data[r][2 * k + 1] = ei;
        }
    /* channel estimation: extract the CDM group 0 pilots, LS + despread,
     * interpolate from the pair centres (k = 4i + 1: p0 = 2, step 8) */
    float noise = 0;
    for (int r = 0; r < 2; r++)
        for (int l = 0; l < 2; l++) {
            for (int i = 0; i < NPIL; i++) {
                pil[2 * i] = y_dmrs[r][4 * i];
                pil[2 * i + 1] = y_dmrs[r][4 * i + 1];
            }
            int m = dsp_eq_dmrs_ls(NPIL, CCF(pil), NULL, CCF(ref), NULL, 1.0f, l ? -1 : 1, 1, 1, CF(est));
            if (l == 0)
                noise += 2 * dsp_eq_noise_est(m, CCF(est), NULL) / 2;   /* x2: CDM averaging; /2 antennas */
            dsp_eq_interp_freq(m, CCF(est), 2, 8, NSC, CF(hi[r * 2 + l]));
        }
    const float *yp[2] = {y_data[0], y_data[1]};
    const float *hp[4] = {hi[0], hi[1], hi[2], hi[3]};
    float *xp[2] = {x[0], x[1]}, *np[2] = {nv[0], nv[1]};
    struct dsp_eq_cfg cfg = {2, 2, DSP_EQ_MMSE, 1, 0};
    if (dsp_eq_mimo(&cfg, NSC, CCFA(yp), CCFA(hp), noise, NULL, CFA(xp), np))
        return 1;
    double e = 0, c = 0;
    for (int l = 0; l < 2; l++)
        for (int k = 0; k < NSC; k++) {
            double dr = x[l][2 * k] - s[l][2 * k], di = x[l][2 * k + 1] - s[l][2 * k + 1];
            e += dr * dr + di * di;
            c += (dr * dr + di * di) / nv[l][k];
        }
    printf("dsp_eq (%s): noise estimate %.4f (true %.4f), EVM %.1f dB, E|x-s|^2/nvar %.2f\n",
           dsp_eq_impl(), noise, s2, 10 * log10(e / (2 * NSC)), c / (2 * NSC));
    return 0;
}
