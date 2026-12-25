/* CP lengths, CP insertion, phase compensation and the grid <-> FFT map. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/ofdm.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; if (fails < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)
static uint64_t rng = 1234567;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }

static int16_t rdm(int16_t acc, int16_t a, int16_t b)
{
    int64_t v = ((int64_t)acc << 16) + 2 * (int64_t)a * b + (1 << 15);
    v >>= 16;
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

int main(void)
{
    /* every subframe has exactly nfft * 15 kHz * 2^mu ... samples: 1 ms */
    for (unsigned mu = 0; mu <= 4; mu++)
        for (unsigned nfft = 128; nfft <= 4096; nfft *= 2) {
            size_t tot = 0;
            for (unsigned l = 0; l < (14u << mu); l++) tot += nfft + dsp_ofdm_cp_len(mu, nfft, 0, l);
            CHECK(tot == (size_t)nfft * 15 * (1u << mu), "subframe length mu=%u nfft=%u: %zu", mu, nfft, tot);
            CHECK(dsp_ofdm_symbol_start(mu, nfft, 0, 1, 0) == nfft + dsp_ofdm_cp_len(mu, nfft, 0, 0) + dsp_ofdm_cp_len(mu, nfft, 0, 1), "symbol start");
        }
    {   /* extended CP (mu = 2): 12 symbols per slot, 4 slots */
        size_t tot = 0;
        for (unsigned l = 0; l < 48; l++) tot += 4096 + dsp_ofdm_cp_len(2, 4096, 1, l);
        CHECK(tot == 4096u * 15 * 4, "extended subframe %zu", tot);
    }
    CHECK(dsp_ofdm_cp_len(1, 4096, 0, 0) == 352 && dsp_ofdm_cp_len(1, 4096, 0, 1) == 288 && dsp_ofdm_cp_len(1, 4096, 0, 14) == 352, "mu=1 cp");
    CHECK(dsp_ofdm_lte_cp_len(2048, 0, 0) == 160 && dsp_ofdm_lte_cp_len(2048, 0, 3) == 144 && dsp_ofdm_lte_cp_len(2048, 1, 2) == 512, "lte cp");
    /* LTE slot = 15360 samples at 2048 */
    size_t tl = 0;
    for (unsigned l = 0; l < 7; l++) tl += 2048 + dsp_ofdm_lte_cp_len(2048, 0, l);
    CHECK(tl == 15360, "lte slot %zu", tl);

    /* CP insertion */
    dsp_cf32_t s[4096], o[4096 + 512];
    for (int i = 0; i < 4096; i++) { s[i].re = (float)i; s[i].im = -(float)i; }
    dsp_ofdm_cp_insert_cf32(s, 4096, 288, o);
    CHECK(o[0].re == 4096 - 288 && o[287].re == 4095 && o[288].re == 0 && o[288 + 4095].re == 4095, "cp insert");
    memmove(o + 288, s, sizeof s);
    dsp_ofdm_cp_insert_inplace_cf32(o, 4096, 288);
    CHECK(o[0].re == 4096 - 288 && o[288].re == 0, "cp insert in place");

    /* phase compensation against the formula in long double */
    static const uint64_t f0s[] = {700000000ull, 3549540000ull, 27925000000ull, 2140000000ull};
    double emax = 0;
    for (int fi = 0; fi < 4; fi++)
        for (unsigned mu = 0; mu <= 3; mu++)
            for (unsigned l = 0; l < (14u << mu); l++) {
                long double tc = 1.0L / (480000.0L * 4096.0L), t = 0;
                for (unsigned i = 0; i < l; i++) {
                    long double ncp = (i % (7u << mu)) == 0 ? 144.0L * 64 / (1 << mu) + 16 * 64 : 144.0L * 64 / (1 << mu);
                    t += (2048.0L * 64 / (1 << mu) + ncp) * tc;
                }
                long double ncp = (l % (7u << mu)) == 0 ? 144.0L * 64 / (1 << mu) + 16 * 64 : 144.0L * 64 / (1 << mu);
                t += ncp * tc;
                long double cyc = f0s[fi] * t;
                cyc -= floorl(cyc);
                double a = (double)(2 * 3.14159265358979323846L * cyc);
                dsp_cf32_t w = dsp_ofdm_phase_comp(f0s[fi], mu, 0, l, 0);
                double e = hypot(w.re - cos(a), w.im + sin(a));
                if (e > emax) emax = e;
                dsp_cf32_t r = dsp_ofdm_phase_comp(f0s[fi], mu, 0, l, 1);
                CHECK(r.re == w.re && r.im == -w.im, "rx conj");
            }
    CHECK(emax < 1e-5, "phase comp error %g", emax);

    /* grid <-> fft, against the per-subcarrier definition */
    for (int it = 0; it < 60; it++) {
        unsigned nfft = 128u << (rnd() % 6), n_sc = 12 * (1 + rnd() % (nfft / 12 - 1));
        int ks = (int)(rnd() % 7) - 3, lte = (int)(rnd() & 1);
        if (lte) ks = 0;
        if (n_sc + 2 > nfft) n_sc = 12 * ((nfft - 12) / 12);
        dsp_cf32_t *g = malloc(n_sc * sizeof *g), *f = malloc(nfft * sizeof *f), *g2 = malloc(n_sc * sizeof *g);
        for (unsigned k = 0; k < n_sc; k++) { g[k].re = (float)(k + 1); g[k].im = (float)k * 0.5f; }
        dsp_cf32_t w = {0.6f, -0.8f};
        if (it % 4 == 0) { w.re = 1; w.im = 0; }
        dsp_ofdm_grid_to_fft_cf32(g, n_sc, nfft, ks, lte, w, f);
        int ok = 1;
        unsigned used = 0;
        for (unsigned k = 0; k < n_sc; k++) {
            int fr = (int)k + ks - (int)(n_sc / 2);
            if (lte && fr >= 0) fr++;
            unsigned b = (unsigned)((fr % (int)nfft + (int)nfft) % (int)nfft);
            float er = g[k].re * w.re - g[k].im * w.im, ei = g[k].im * w.re + g[k].re * w.im;
            ok &= fabsf(f[b].re - er) < 1e-3f && fabsf(f[b].im - ei) < 1e-3f;
            used++;
        }
        float energy = 0;
        for (unsigned b = 0; b < nfft; b++) energy += fabsf(f[b].re) + fabsf(f[b].im);
        float want = 0;
        for (unsigned k = 0; k < n_sc; k++) {
            float er = g[k].re * w.re - g[k].im * w.im, ei = g[k].im * w.re + g[k].re * w.im;
            want += fabsf(er) + fabsf(ei);
        }
        ok &= fabsf(energy - want) < 1e-2f * want;          /* other bins are zero */
        CHECK(ok, "grid_to_fft nfft=%u n_sc=%u ks=%d lte=%d", nfft, n_sc, ks, lte);
        dsp_cf32_t wc = {w.re, -w.im};
        dsp_ofdm_fft_to_grid_cf32(f, n_sc, nfft, ks, lte, wc, g2);
        ok = 1;
        for (unsigned k = 0; k < n_sc; k++) ok &= fabsf(g2[k].re - g[k].re) < 1e-3f * (k + 2) && fabsf(g2[k].im - g[k].im) < 1e-3f * (k + 2);
        CHECK(ok, "fft_to_grid round trip");
        /* cs16: Q15 semantics */
        dsp_cs16_t *gs = malloc(n_sc * 4), *fs = malloc(nfft * 4), ws = {19661, -26214};
        for (unsigned k = 0; k < n_sc; k++) { gs[k].re = (int16_t)(rnd() % 30000 - 15000); gs[k].im = (int16_t)(rnd() % 30000 - 15000); }
        dsp_ofdm_grid_to_fft_cs16(gs, n_sc, nfft, ks, lte, ws, fs);
        ok = 1;
        for (unsigned k = 0; k < n_sc; k++) {
            int fr = (int)k + ks - (int)(n_sc / 2);
            if (lte && fr >= 0) fr++;
            unsigned b = (unsigned)((fr % (int)nfft + (int)nfft) % (int)nfft);
            int16_t ni = gs[k].im == -32768 ? 32767 : (int16_t)-gs[k].im;
            ok &= fs[b].re == rdm(rdm(0, gs[k].re, ws.re), ni, ws.im) && fs[b].im == rdm(rdm(0, gs[k].im, ws.re), gs[k].re, ws.im);
        }
        CHECK(ok, "grid_to_fft cs16");
        free(g); free(f); free(g2); free(gs); free(fs);
    }
    printf("symbol: CP lengths (NR mu 0-4, extended, LTE), CP insertion, phase compensation (max err %.2g), grid<->FFT map cf32/cs16\n", emax);
    printf(fails ? "test_symbol: %d FAILURES\n" : "test_symbol: all passed\n", fails);
    return fails != 0;
}
