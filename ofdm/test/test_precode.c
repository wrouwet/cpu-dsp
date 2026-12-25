/* Layer mapping and precoding against direct (double) references. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/ofdm.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; if (fails < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t rng = 88172645463325252ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
static float frnd(void) { return (float)((int)(rnd() % 20001) - 10000) / 10000.0f; }

static void test_layers(void)
{
    size_t nmax = 1001;
    dsp_cf32_t *d = malloc(4 * nmax * sizeof *d), *d2 = malloc(4 * nmax * sizeof *d), *x[4];
    dsp_cs16_t *s = malloc(4 * nmax * sizeof *s), *s2 = malloc(4 * nmax * sizeof *s), *xs[4];
    for (int l = 0; l < 4; l++) { x[l] = malloc(nmax * sizeof *x[l]); xs[l] = malloc(nmax * sizeof *xs[l]); }
    for (unsigned L = 1; L <= 4; L++)
        for (size_t n = 1; n < nmax; n += 37 + L) {
            for (size_t i = 0; i < L * n; i++) {
                d[i].re = frnd(); d[i].im = frnd();
                s[i].re = (int16_t)rnd(); s[i].im = (int16_t)rnd();
            }
            dsp_ofdm_layer_map_cf32(d, L, n, x);
            dsp_ofdm_layer_map_cs16(s, L, n, xs);
            int ok = 1;
            for (size_t i = 0; i < n; i++)
                for (unsigned l = 0; l < L; l++)
                    ok &= !memcmp(&x[l][i], &d[L * i + l], 8) && !memcmp(&xs[l][i], &s[L * i + l], 4);
            CHECK(ok, "layer map L=%u n=%zu", L, n);
            dsp_ofdm_layer_demap_cf32((const dsp_cf32_t *const *)x, L, n, d2);
            dsp_ofdm_layer_demap_cs16((const dsp_cs16_t *const *)xs, L, n, s2);
            CHECK(!memcmp(d, d2, L * n * 8) && !memcmp(s, s2, L * n * 4), "layer demap L=%u n=%zu", L, n);
        }
    /* LLR demapping */
    int8_t *ll[4], *out = malloc(4 * 8 * nmax);
    for (int l = 0; l < 4; l++) ll[l] = malloc(8 * nmax);
    static const unsigned qms[] = {1, 2, 4, 6, 8, 10};
    for (unsigned L = 1; L <= 4; L++)
        for (size_t q = 0; q < 6; q++) {
            unsigned qm = qms[q];
            size_t n = 100 + rnd() % 400;
            for (unsigned l = 0; l < L; l++) for (size_t i = 0; i < n * qm; i++) ll[l][i] = (int8_t)rnd();
            dsp_ofdm_layer_demap_llr((const int8_t *const *)ll, L, qm, n, out);
            int ok = 1;
            for (size_t i = 0; i < n; i++)
                for (unsigned l = 0; l < L; l++)
                    ok &= !memcmp(out + (L * i + l) * qm, ll[l] + i * qm, qm);
            CHECK(ok, "llr demap L=%u qm=%u", L, qm);
        }
    printf("layers: map/demap cf32, cs16, LLR (qm 1..10)\n");
    for (int l = 0; l < 4; l++) { free(x[l]); free(xs[l]); free(ll[l]); }
    free(d); free(d2); free(s); free(s2); free(out);
}

static double precode_err(unsigned L, unsigned P, size_t n, size_t prg, const dsp_cf32_t *w, int nw)
{
    dsp_cf32_t *x[4], *y[16];
    for (unsigned l = 0; l < L; l++) {
        x[l] = malloc(n * sizeof *x[l]);
        for (size_t i = 0; i < n; i++) { x[l][i].re = frnd(); x[l][i].im = frnd(); }
    }
    for (unsigned p = 0; p < P; p++) y[p] = malloc(n * sizeof *y[p]);
    dsp_ofdm_precode_cf32((const dsp_cf32_t *const *)x, L, y, P, w, n, prg);
    double emax = 0;
    size_t msz = (size_t)P * L;
    for (size_t i = 0; i < n; i++) {
        size_t g = prg ? i / prg : 0;
        if ((int)g >= nw) g = nw - 1;
        for (unsigned p = 0; p < P; p++) {
            double yr = 0, yi = 0;
            for (unsigned l = 0; l < L; l++) {
                dsp_cf32_t c = w[g * msz + p * L + l];
                yr += (double)c.re * x[l][i].re - (double)c.im * x[l][i].im;
                yi += (double)c.re * x[l][i].im + (double)c.im * x[l][i].re;
            }
            double e = hypot(y[p][i].re - yr, y[p][i].im - yi);
            if (e > emax) emax = e;
        }
    }
    for (unsigned l = 0; l < L; l++) free(x[l]);
    for (unsigned p = 0; p < P; p++) free(y[p]);
    return emax;
}

static void test_precode_cf32(void)
{
    int cnt = 0;
    dsp_cf32_t w[16 * 4 * 8];
    for (unsigned L = 1; L <= 4; L++)
        for (unsigned P = 1; P <= 16; P += (P < 8 ? 1 : 8)) {
            if (P < L) continue;
            size_t n = 1 + rnd() % 700, prg = (rnd() & 1) ? 0 : 48;
            int nw = prg ? (int)((n + prg - 1) / prg) : 1;
            if (nw > 8) { n = 8 * prg; nw = 8; }
            for (size_t k = 0; k < (size_t)nw * P * L; k++) { w[k].re = frnd(); w[k].im = frnd(); }
            double e = precode_err(L, P, n, prg, w, nw);
            CHECK(e < 1e-5, "precode L=%u P=%u n=%zu err %g", L, P, n, e);
            cnt++;
        }
    /* every PUSCH codebook matrix (single-term fast path included) */
    static const unsigned cbs[][2] = {{2, 1}, {4, 1}, {2, 2}, {4, 2}, {4, 3}, {4, 4}};
    int ncb = 0;
    for (int t = 0; t < 6; t++)
        for (unsigned tpmi = 0; dsp_ofdm_pusch_codebook(cbs[t][0], cbs[t][1], tpmi, w) == 0; tpmi++) {
            double e = precode_err(cbs[t][1], cbs[t][0], 333, 0, w, 1);
            CHECK(e < 1e-5, "codebook %ux%u tpmi %u err %g", cbs[t][0], cbs[t][1], tpmi, e);
            ncb++;
        }
    CHECK(ncb == 6 + 28 + 3 + 22 + 7 + 5, "codebook count %d", ncb);
    /* spot checks against the printed tables */
    const float h = 0.70710678f;
    dsp_ofdm_pusch_codebook(2, 1, 4, w);
    CHECK(fabsf(w[0].re - h) < 1e-6 && fabsf(w[1].im - h) < 1e-6 && w[1].re == 0, "2x1 tpmi 4 = [1 j]/sqrt2");
    dsp_ofdm_pusch_codebook(2, 2, 2, w);
    CHECK(w[0].re == 0.5f && w[1].re == 0.5f && w[2].im == 0.5f && w[3].im == -0.5f, "2x2 tpmi 2 = [1 1; j -j]/2");
    dsp_ofdm_pusch_codebook(4, 4, 0, w);
    int ok = 1;
    for (int p = 0; p < 4; p++) for (int l = 0; l < 4; l++) ok &= w[p * 4 + l].re == (p == l ? 0.5f : 0) && w[p * 4 + l].im == 0;
    CHECK(ok, "4x4 tpmi 0 = I/2");
    printf("precode cf32: %d random configurations, %d codebook matrices\n", cnt, ncb);
}

static int16_t rdmlah(int16_t acc, int16_t a, int16_t b, int sub)
{
    int64_t v = ((int64_t)acc << 16) + (sub ? -2 : 2) * (int64_t)a * b + (1 << 15);
    v >>= 16;
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

static void test_precode_cs16(void)
{
    int cnt = 0;
    for (unsigned L = 1; L <= 4; L++)
        for (unsigned P = L; P <= 8; P++) {
            size_t n = 1 + rnd() % 500;
            dsp_cs16_t w[32], *x[4], *y[8];
            for (unsigned k = 0; k < P * L; k++) { w[k].re = (int16_t)(rnd() % 16384) - 8192; w[k].im = (int16_t)(rnd() % 16384) - 8192; }
            for (unsigned l = 0; l < L; l++) {
                x[l] = malloc(n * sizeof *x[l]);
                for (size_t i = 0; i < n; i++) { x[l][i].re = (int16_t)(rnd() % 16000) - 8000; x[l][i].im = (int16_t)(rnd() % 16000) - 8000; }
            }
            for (unsigned p = 0; p < P; p++) y[p] = malloc(n * sizeof *y[p]);
            dsp_ofdm_precode_cs16((const dsp_cs16_t *const *)x, L, y, P, w, n, 0);
            int exact = 1;
            double emax = 0;
            for (size_t i = 0; i < n; i++)
                for (unsigned p = 0; p < P; p++) {
                    int16_t yr = 0, yi = 0;
                    double dr = 0, di = 0;
                    for (unsigned l = 0; l < L; l++) {
                        dsp_cs16_t a = x[l][i], c = w[p * L + l];
                        int16_t ni = a.im == INT16_MIN ? INT16_MAX : (int16_t)-a.im;
                        yr = rdmlah(yr, a.re, c.re, 0); yr = rdmlah(yr, ni, c.im, 0);
                        yi = rdmlah(yi, a.im, c.re, 0); yi = rdmlah(yi, a.re, c.im, 0);
                        dr += (a.re * (double)c.re - a.im * (double)c.im) / 32768.0;
                        di += (a.im * (double)c.re + a.re * (double)c.im) / 32768.0;
                    }
                    exact &= y[p][i].re == yr && y[p][i].im == yi;
                    double e = fmax(fabs(y[p][i].re - dr), fabs(y[p][i].im - di));
                    if (e > emax) emax = e;
                }
            CHECK(exact, "precode cs16 L=%u P=%u not bit-exact to the SQRDMLAH reference", L, P);
            CHECK(emax <= 2.0 * L, "precode cs16 L=%u P=%u error %g LSB", L, P, emax);
            for (unsigned l = 0; l < L; l++) free(x[l]);
            for (unsigned p = 0; p < P; p++) free(y[p]);
            cnt++;
        }
    printf("precode cs16: %d configurations bit-exact, within 2L LSB of double\n", cnt);
}

int main(void)
{
    test_layers();
    for (int tune = 0; tune <= 1; tune++) {
        dsp_ofdm_set_tuning(tune);
        test_precode_cf32();
        test_precode_cs16();
    }
    printf(fails ? "test_precode: %d FAILURES\n" : "test_precode: all passed\n", fails);
    return fails != 0;
}
