/* O-RAN BFP / mu-law: bit-exact against the Annex A reference (test/ref.c),
 * the library's portable path and the NEON path; round trips; SQNR. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/filter.h"
#include "oran_int.h"
#include "ref.h"

#define NPRB 67

/* PRB test patterns: random Gaussian at several levels, uniform full scale,
 * and edge values (+-2^k, 2^k - 1, -2^k - 1, -32768, 0) */
static void make_prb(int16_t *x, int kind)
{
    double lvl = ldexp(1.0, (int)(rnd() % 15));
    for (int i = 0; i < 24; i++) {
        long v;
        switch (kind % 4) {
        case 0: v = lrint(grand() * lvl); break;
        case 1: v = (long)(rnd() & 0xffff) - 32768; break;
        case 2: {
            int k = (int)(rnd() % 16);
            long e[] = { 1L << k, (1L << k) - 1, -(1L << k), -(1L << k) - 1, 0 };
            v = e[rnd() % 5];
            break;
        }
        default: v = (long)(rnd() % 7) - 3; break;
        }
        if (v > 32767)
            v = 32767;
        if (v < -32768)
            v = -32768;
        x[i] = (int16_t)v;
    }
}

static double sqnr(const int16_t *a, const int16_t *b, size_t n)
{
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) {
        s += (double)a[i] * a[i];
        e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    }
    return e == 0 ? 300 : 10 * log10(s / e);
}

static void test_method(int mulaw, int w)
{
    size_t pb = dsp_fh_prb_bytes(w);
    int16_t *x = malloc(NPRB * 48), *y = malloc(NPRB * 48), *ys = malloc(NPRB * 48);
    uint8_t *c = malloc(NPRB * pb + 64), *cs = malloc(NPRB * pb), *cr = malloc(NPRB * pb);
    int bad = 0, badd = 0, badr = 0;
    for (int it = 0; it < 60; it++) {
        for (int p = 0; p < NPRB; p++)
            make_prb(x + 24 * p, it + p);
        memset(c, 0xa5, NPRB * pb + 64);
        int rc = mulaw ? dsp_fh_mulaw_compress(x, c, NPRB, w) : dsp_fh_bfp_compress(x, c, NPRB, w);
        CHECK(rc == 0, "rc %d", rc);
        CHECK(c[NPRB * pb] == 0xa5, "%s w=%d: wrote past the end", mulaw ? "mulaw" : "bfp", w);
        for (int p = 0; p < NPRB; p++) {
            if (mulaw)
                spec_mulaw_compress(x + 24 * p, cs + pb * p, w);
            else
                spec_bfp_compress(x + 24 * p, cs + pb * p, w);
        }
        if (mulaw)
            fh_mulaw_c_ref(x, cr, NPRB, w);
        else
            fh_bfp_c_ref(x, cr, NPRB, w);
        if (memcmp(c, cs, NPRB * pb))
            bad++;
        if (memcmp(cr, cs, NPRB * pb))
            badr++;
        /* decompress the spec stream with the library and with the spec */
        rc = mulaw ? dsp_fh_mulaw_decompress(cs, y, NPRB, w) : dsp_fh_bfp_decompress(cs, y, NPRB, w);
        for (int p = 0; p < NPRB; p++) {
            if (mulaw)
                spec_mulaw_decompress(cs + pb * p, ys + 24 * p, w);
            else
                spec_bfp_decompress(cs + pb * p, ys + 24 * p, w);
        }
        if (memcmp(y, ys, NPRB * 48))
            badd++;
        /* the reserved nibble must be ignored */
        for (int p = 0; p < NPRB; p++)
            cs[pb * p] |= 0xa0;
        if (mulaw)
            dsp_fh_mulaw_decompress(cs, y, NPRB, w);
        else
            dsp_fh_bfp_decompress(cs, y, NPRB, w);
        if (memcmp(y, ys, NPRB * 48))
            badd++;
    }
    /* random compressed streams (any exponent) decompress identically */
    for (int it = 0; it < 20; it++) {
        for (size_t i = 0; i < NPRB * pb; i++)
            cs[i] = (uint8_t)rnd();
        for (int p = 0; p < NPRB; p++)
            cs[pb * p] &= 15;
        if (mulaw)
            dsp_fh_mulaw_decompress(cs, y, NPRB, w);
        else
            dsp_fh_bfp_decompress(cs, y, NPRB, w);
        for (int p = 0; p < NPRB; p++) {
            if (mulaw)
                spec_mulaw_decompress(cs + pb * p, ys + 24 * p, w);
            else
                spec_bfp_decompress(cs + pb * p, ys + 24 * p, w);
        }
        if (memcmp(y, ys, NPRB * 48))
            badd++;
    }
    CHECK(!bad && !badr && !badd, "%s w=%d: compress mismatches %d (portable %d), decompress %d",
          mulaw ? "mulaw" : "bfp", w, bad, badr, badd);
    /* SQNR for Gaussian data at -12 dBFS rms */
    for (int p = 0; p < NPRB; p++)
        for (int i = 0; i < 24; i++) {
            double v = grand() * 32768 / 4;
            x[24 * p + i] = (int16_t)fmax(-32768, fmin(32767, lrint(v)));
        }
    if (mulaw) {
        dsp_fh_mulaw_compress(x, c, NPRB, w);
        dsp_fh_mulaw_decompress(c, y, NPRB, w);
    } else {
        dsp_fh_bfp_compress(x, c, NPRB, w);
        dsp_fh_bfp_decompress(c, y, NPRB, w);
    }
    printf("  %-5s %2d bit: bit-exact vs Annex A reference, SQNR %.1f dB (Gaussian, -12 dBFS)\n",
           mulaw ? "mulaw" : "bfp", w, sqnr(x, y, NPRB * 24));
    free(x); free(y); free(ys); free(c); free(cs); free(cr);
}

int main(void)
{
    int ws[] = { 1, 2, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16 };
    for (size_t i = 0; i < sizeof ws / sizeof *ws; i++)
        test_method(0, ws[i]);
    for (int w = 4; w <= 14; w++)
        test_method(1, w);
    CHECK(dsp_fh_bfp_compress(NULL, NULL, 0, 17) == -1, "w=17 accepted");
    CHECK(dsp_fh_mulaw_compress(NULL, NULL, 0, 15) == -1, "mulaw w=15 accepted");
    printf("%s\n", g_fail ? "test_fh: FAILED" : "test_fh: OK");
    return g_fail != 0;
}
