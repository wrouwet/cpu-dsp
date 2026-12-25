/* PBCH DMRS hypothesis detection (TS 38.211 7.4.1.4, 7.4.3.1): 8
 * hypotheses of i_SSB_bar, 144 QPSK DMRS REs each. */
#include <math.h>
#include <string.h>
#include "sync_internal.h"

void dsp_sync_nr_pbch_dmrs_extract(const float *grid, int ncellid, float y[2 * 144])
{
    int v = ncellid % 4, m = 0;
    for (int i = 0; i < 60; i++, m++) {
        const float *g = grid + 2 * (240 * 1 + 4 * i + v);
        y[2 * m] = g[0];
        y[2 * m + 1] = g[1];
    }
    for (int i = 0; i < 60; i++) {
        int k = 4 * i + v;
        if (k >= 48 && k < 192) continue;
        const float *g = grid + 2 * (240 * 2 + k);
        y[2 * m] = g[0];
        y[2 * m + 1] = g[1];
        m++;
    }
    for (int i = 0; i < 60; i++, m++) {
        const float *g = grid + 2 * (240 * 3 + 4 * i + v);
        y[2 * m] = g[0];
        y[2 * m + 1] = g[1];
    }
}

/* Groups of 6 consecutive DMRS (24 subcarriers) are summed coherently and
 * combined non-coherently: 12 per group lost 3-10 points of Pd at 3 us of
 * delay spread, 3-4 per group lose ~0.5-1 dB of combining gain. */
#define PBCH_GS 6
int dsp_sync_nr_pbch_dmrs_detect(const float *y, int ncellid, float *metric)
{
    int GS = PBCH_GS;
    double den = 0;
    for (int m = 0; m < 144; m++) den += (double)y[2 * m] * y[2 * m] + (double)y[2 * m + 1] * y[2 * m + 1];
    den *= GS;
    int best = 0;
    float bm = -1;
    for (int i = 0; i < 8; i++) {
        uint32_t cinit = ((uint32_t)(i + 1) * (uint32_t)(ncellid / 4 + 1) << 11) +
                         ((uint32_t)(i + 1) << 6) + (uint32_t)(ncellid % 4);
        uint8_t c[288];
        dsp_sync_gold(cinit, 288, c);
        double m = 0;
        for (int g = 0; g < 144 / GS; g++) {
            float cr = 0, ci = 0;
            for (int k = GS * g; k < GS * g + GS; k++) {
                /* y conj(r), r = ((1-2c0) + j(1-2c1)) / sqrt2; the 1/sqrt2 cancels in the ratio */
                float rr = 1.f - 2.f * c[2 * k], ri = 1.f - 2.f * c[2 * k + 1];
                cr += y[2 * k] * rr + y[2 * k + 1] * ri;
                ci += y[2 * k + 1] * rr - y[2 * k] * ri;
            }
            m += (double)cr * cr + (double)ci * ci;
        }
        float mm = den > 0 ? (float)(m / (2 * den)) : 0.f;   /* |r|^2 = 2 unnormalised */
        if (metric) metric[i] = mm;
        if (mm > bm) { bm = mm; best = i; }
    }
    return best;
}
