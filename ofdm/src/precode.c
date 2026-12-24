/* TX precoding (TS 38.211 6.3.1.5 / 7.3.1.4): y_p = sum_l W[p][l] x_l per
 * RE, 1-4 layers onto 1-16 ports, one matrix per precoding resource group.
 * Kernels in precode_kern.h, compiled for each tuning. */
#include <math.h>
#include <string.h>
#include "internal.h"

#if OFDM_NEON
#define DECL(t)                                                                  \
    void ofdm_precode_cf32_##t(const float *const *, unsigned, float *const *,     \
                               unsigned, const dsp_cf32_t *, size_t) OFDM_HIDDEN; \
    void ofdm_scale_cf32_##t(const float *, float *, dsp_cf32_t, size_t) OFDM_HIDDEN; \
    void ofdm_precode_cs16_##t(const int16_t *const *, unsigned, int16_t *const *, \
                               unsigned, const int16x8_t *, size_t) OFDM_HIDDEN;
DECL(a55)
DECL(a78)
#endif

#define MAXP 16

/* ---- scalar references (also the tails) -------------------------------- */
static void precode_scalar(const dsp_cf32_t *const *x, unsigned L, dsp_cf32_t *const *y,
                           unsigned P, const dsp_cf32_t *w, size_t i0, size_t i1)
{
    for (size_t i = i0; i < i1; i++)
        for (unsigned p = 0; p < P; p++) {
            float yr = 0, yi = 0;
            for (unsigned l = 0; l < L; l++) {
                dsp_cf32_t a = x[l][i], c = w[p * L + l];
                yr = yr + c.re * a.re; yr = yr - c.im * a.im;
                yi = yi + c.re * a.im; yi = yi + c.im * a.re;
            }
            y[p][i].re = yr;
            y[p][i].im = yi;
        }
}

/* SQRDMLAH / SQRDMLSH semantics, so the scalar path matches NEON exactly. */
static inline int16_t rdmlah(int16_t acc, int16_t a, int16_t b, int sub)
{
    int64_t v = ((int64_t)acc << 16) + (sub ? -2 : 2) * (int64_t)a * b + (1 << 15);
    v >>= 16;
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

static void precode16_scalar(const dsp_cs16_t *const *x, unsigned L, dsp_cs16_t *const *y,
                             unsigned P, const dsp_cs16_t *w, size_t i0, size_t i1)
{
    for (size_t i = i0; i < i1; i++)
        for (unsigned p = 0; p < P; p++) {
            int16_t yr = 0, yi = 0;
            for (unsigned l = 0; l < L; l++) {
                dsp_cs16_t a = x[l][i], c = w[p * L + l];
                int16_t ni = a.im == INT16_MIN ? INT16_MAX : (int16_t)-a.im;
                yr = rdmlah(yr, a.re, c.re, 0); yr = rdmlah(yr, ni, c.im, 0);
                yi = rdmlah(yi, a.im, c.re, 0); yi = rdmlah(yi, a.re, c.im, 0);
            }
            y[p][i].re = yr;
            y[p][i].im = yi;
        }
}

/* ---- one matrix over REs [i0, i1) ---------------------------------------- */
static void precode_seg(const dsp_cf32_t *const *x, unsigned L, dsp_cf32_t *const *y,
                        unsigned P, const dsp_cf32_t *w, size_t i0, size_t i1, int tune)
{
    size_t n = i1 - i0;
    (void)n;
#if OFDM_NEON
    /* Ports with at most one non-zero weight: y = w x_l (or zeros). */
    int single = 1;
    unsigned which[MAXP];
    for (unsigned p = 0; p < P && single; p++) {
        int cnt = 0;
        which[p] = 0;
        for (unsigned l = 0; l < L; l++)
            if (w[p * L + l].re != 0 || w[p * L + l].im != 0) { cnt++; which[p] = l; }
        single = cnt <= 1;
    }
    size_t n4 = n & ~(size_t)3;
    if (single && n4) {
        for (unsigned p = 0; p < P; p++) {
            dsp_cf32_t c = w[p * L + which[p]];
            const float *src = (const float *)(x[which[p]] + i0);
            float *dst = (float *)(y[p] + i0);
            if (c.re == 0 && c.im == 0) memset(dst, 0, n4 * sizeof(dsp_cf32_t));
            else if (c.re == 1 && c.im == 0) memcpy(dst, src, n4 * sizeof(dsp_cf32_t));
            else if (tune == OFDM_TUNE_A78) ofdm_scale_cf32_a78(src, dst, c, n4);
            else ofdm_scale_cf32_a55(src, dst, c, n4);
        }
    } else if (n4) {
        /* weights padded to an even layer count (kernel loads lane pairs) */
        unsigned Lp = (L + 1) & ~1u;
        dsp_cf32_t wp[MAXP * 4];
        for (unsigned p = 0; p < P; p++)
            for (unsigned l = 0; l < Lp; l++) {
                dsp_cf32_t z = {0, 0};
                wp[p * Lp + l] = l < L ? w[p * L + l] : z;
            }
        const float *xs[4];
        float *ys[MAXP];
        for (unsigned l = 0; l < L; l++) xs[l] = (const float *)(x[l] + i0);
        for (unsigned p = 0; p < P; p++) ys[p] = (float *)(y[p] + i0);
        if (tune == OFDM_TUNE_A78) ofdm_precode_cf32_a78(xs, L, ys, P, wp, n4);
        else ofdm_precode_cf32_a55(xs, L, ys, P, wp, n4);
    }
    precode_scalar(x, L, y, P, w, i0 + n4, i1);
#else
    (void)tune;
    precode_scalar(x, L, y, P, w, i0, i1);
#endif
}

void dsp_ofdm_precode_cf32(const dsp_cf32_t *const *x, unsigned n_layers, dsp_cf32_t *const *y,
                           unsigned n_ports, const dsp_cf32_t *w, size_t n_re, size_t prg_re)
{
    if (n_layers < 1 || n_layers > 4 || n_ports < 1 || n_ports > MAXP) return;
    int tune = ofdm_tune();
    if (prg_re == 0) prg_re = n_re;
    size_t msz = (size_t)n_ports * n_layers;
    for (size_t i = 0, g = 0; i < n_re; i += prg_re, g++) {
        size_t e = i + prg_re < n_re ? i + prg_re : n_re;
        precode_seg(x, n_layers, y, n_ports, w + g * msz, i, e, tune);
    }
}

void dsp_ofdm_precode_cs16(const dsp_cs16_t *const *x, unsigned n_layers, dsp_cs16_t *const *y,
                           unsigned n_ports, const dsp_cs16_t *w, size_t n_re, size_t prg_re)
{
    if (n_layers < 1 || n_layers > 4 || n_ports < 1 || n_ports > MAXP) return;
    if (prg_re == 0) prg_re = n_re;
    size_t msz = (size_t)n_ports * n_layers;
#if OFDM_NEON
    int tune = ofdm_tune();
#endif
    for (size_t i = 0, g = 0; i < n_re; i += prg_re, g++) {
        size_t e = i + prg_re < n_re ? i + prg_re : n_re;
        const dsp_cs16_t *wg = w + g * msz;
        size_t n8 = 0;
#if OFDM_NEON
        n8 = (e - i) & ~(size_t)(n_layers <= 2 ? 7 : 3);
        if (n8) {
            int16x8_t wv[MAXP];
            for (unsigned p = 0; p < n_ports; p++) {
                int16_t t[8] = {0};
                for (unsigned l = 0; l < n_layers; l++) {
                    t[2 * l] = wg[p * n_layers + l].re;
                    t[2 * l + 1] = wg[p * n_layers + l].im;
                }
                wv[p] = vld1q_s16(t);
            }
            const int16_t *xs[4];
            int16_t *ys[MAXP];
            for (unsigned l = 0; l < n_layers; l++) xs[l] = (const int16_t *)(x[l] + i);
            for (unsigned p = 0; p < n_ports; p++) ys[p] = (int16_t *)(y[p] + i);
            /* The -mtune=cortex-a78 build of this kernel is also the faster
             * one in the A55 model (12.2 vs 13.4 cycles/RE at 4x4), so it
             * is used on both core types. */
            (void)tune;
            ofdm_precode_cs16_a78(xs, n_layers, ys, n_ports, wv, n8);
        }
#endif
        precode16_scalar(x, n_layers, y, n_ports, wg, i + n8, e);
    }
}

/* ---- PUSCH codebook --------------------------------------------------------- */
int dsp_ofdm_pusch_codebook(unsigned n_ports, unsigned n_layers, unsigned tpmi, dsp_cf32_t *w)
{
    for (int t = 0; t < 6; t++) {
        const struct ofdm_cb_table *tb = &ofdm_cb_tables[t];
        if (tb->ports != n_ports || tb->layers != n_layers) continue;
        if (tpmi >= tb->n) return -1;
        const struct ofdm_cb_entry *m = &tb->m[tpmi];
        float s = 1.0f / sqrtf((float)m->inv_scale2);
        for (unsigned k = 0; k < n_ports * n_layers; k++) {
            static const float re[5] = {0, 1, 0, -1, 0}, im[5] = {0, 0, 1, 0, -1};
            w[k].re = s * re[m->code[k]];
            w[k].im = s * im[m->code[k]];
        }
        return 0;
    }
    if (n_ports == 1 && n_layers == 1 && tpmi == 0) { w[0].re = 1; w[0].im = 0; return 0; }
    return -1;
}
