/* Tests for the modem library:
 *  - constellations against the standards (independent tables and spot
 *    values from TS 36.211 / EN 302 307),
 *  - mapping round trips (unpacked / packed, cf32 / cs16),
 *  - LLRs against a double-precision max-log reference (and statistics
 *    against exact log-MAP),
 *  - SIMD kernels bit-identical to the scalar model (block vs per-symbol
 *    calls), per-symbol SINR, descrambling, hard decisions, EVM.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/modem.h"
#include "modem_internal.h"

static int fails;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            fails++;                                    \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                        \
            printf("\n");                               \
        }                                               \
    } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}
static double gauss(void)
{
    double u1 = (rnd() + 1.0) / 4294967297.0 * 65536.0, u2 = rnd() / 4294967296.0 * 65536.0;
    u1 = fmod(u1, 1.0) + 1e-12;
    u2 = fmod(u2, 1.0);
    return sqrt(-2 * log(u1)) * cos(2 * M_PI * u2);
}

/* ---------------------------------------------------------------- constellations */

/* TS 36.211 Tables 7.1.3-1, 7.1.4-1, 7.1.5-1: I (and Q) level from the
 * even (odd) bits, read MSB first, before normalisation. */
static const int lte16[4] = {1, 3, -1, -3};
static const int lte64[8] = {3, 1, 5, 7, -3, -1, -5, -7};
static const int lte256[16] = {5, 7, 3, 1, 11, 9, 13, 15, -5, -7, -3, -1, -11, -9, -13, -15};

static void test_3gpp(void)
{
    const int *tab[6] = {0, 0, lte16, lte64, lte256, 0};
    const double norm[6] = {0, 2, 10, 42, 170, 682};
    for (int m = 1; m <= 5; m++) {
        const dsp_mod_t *md = dsp_mod_nr(DSP_MOD_QPSK + m - 1);
        CHECK(md == dsp_mod_lte(DSP_MOD_QPSK + m - 1), "LTE descriptor");
        CHECK(dsp_mod_bits(md) == 2 * m, "bits");
        const dsp_cf32_t *p = dsp_mod_points(md);
        double e = 0;
        for (int l = 0; l < 1 << (2 * m); l++) {
            int bi = 0, bq = 0;
            for (int k = 0; k < m; k++) {
                bi = 2 * bi + (l >> (2 * m - 1 - 2 * k) & 1);
                bq = 2 * bq + (l >> (2 * m - 2 - 2 * k) & 1);
            }
            double ri, rq;
            if (m == 1) {
                ri = 1 - 2 * bi;
                rq = 1 - 2 * bq;
            } else if (tab[m]) {
                ri = tab[m][bi];
                rq = tab[m][bq];
            } else {   /* 1024QAM: TS 36.211 7.1.6 / TS 38.211 5.1.7 formula, written out */
                int b[10];
                for (int k = 0; k < 10; k++)
                    b[k] = l >> (9 - k) & 1;
                ri = (1 - 2 * b[0]) * (16 - (1 - 2 * b[2]) * (8 - (1 - 2 * b[4]) * (4 - (1 - 2 * b[6]) * (2 - (1 - 2 * b[8])))));
                rq = (1 - 2 * b[1]) * (16 - (1 - 2 * b[3]) * (8 - (1 - 2 * b[5]) * (4 - (1 - 2 * b[7]) * (2 - (1 - 2 * b[9])))));
            }
            ri /= sqrt(norm[m]);
            rq /= sqrt(norm[m]);
            CHECK(fabs(p[l].re - ri) < 1e-6 && fabs(p[l].im - rq) < 1e-6, "Qm=%d label %d", 2 * m, l);
            const dsp_cs16_t *q = (const dsp_cs16_t *)md->pts16;
            CHECK(q[l].re == (int16_t)lrint(ri * 8192) && q[l].im == (int16_t)lrint(rq * 8192), "cs16 %d", l);
            e += ri * ri + rq * rq;
        }
        CHECK(fabs(e / (1 << (2 * m)) - 1) < 1e-9, "energy");
    }
    /* BPSK (38.211 5.1.2 / 36.211 7.1.1), pi/2-BPSK (38.211 5.1.1) */
    const dsp_cf32_t *b = dsp_mod_points(dsp_mod_nr(DSP_MOD_BPSK));
    CHECK(fabs(b[0].re - M_SQRT1_2) < 1e-7 && fabs(b[0].im - M_SQRT1_2) < 1e-7 &&
          fabs(b[1].re + M_SQRT1_2) < 1e-7 && fabs(b[1].im + M_SQRT1_2) < 1e-7, "BPSK");
    CHECK(dsp_mod_lte(DSP_MOD_PI2_BPSK) == NULL, "LTE pi/2-BPSK");
    uint8_t bits[4] = {0, 0, 1, 1};
    dsp_cf32_t x[4];
    dsp_mod_map_cf32(dsp_mod_nr(DSP_MOD_PI2_BPSK), bits, 4, x);
    /* d(i) = e^{j pi (i mod 2)/2} / sqrt2 ((1-2b) + j(1-2b)) */
    const double ex[4][2] = {{1, 1}, {-1, 1}, {-1, -1}, {1, -1}};
    for (int i = 0; i < 4; i++)
        CHECK(fabs(x[i].re - ex[i][0] * M_SQRT1_2) < 1e-7 && fabs(x[i].im - ex[i][1] * M_SQRT1_2) < 1e-7,
              "pi/2-BPSK %d", i);
    dsp_mod_map_cf32(dsp_mod_nr(DSP_MOD_PI2_BPSK_ODD), bits + 1, 3, x);
    for (int i = 0; i < 3; i++)
        CHECK(fabs(x[i].re - ex[i + 1][0] * M_SQRT1_2) < 1e-7 && fabs(x[i].im - ex[i + 1][1] * M_SQRT1_2) < 1e-7,
              "pi/2-BPSK odd %d", i);
}

static void polar_of(const dsp_mod_t *m, int label, double *r, double *ph)
{
    const dsp_cf32_t *p = dsp_mod_points(m);
    *r = hypot(p[label].re, p[label].im);
    *ph = atan2(p[label].im, p[label].re) / M_PI;
    if (*ph < 0)
        *ph += 2;
}

static int bin(const char *s)
{
    int v = 0;
    for (; *s; s++)
        v = 2 * v + (*s == '1');
    return v;
}

/* label, ring radius relative to R1, phase / pi */
static void spot(const char *mc, int frame, const char *lab, double rr, double ph, double r1)
{
    const dsp_mod_t *m = dsp_mod_dvb(frame, mc);
    CHECK(m != NULL, "%s missing", mc);
    if (!m)
        return;
    double r, p;
    polar_of(m, bin(lab), &r, &p);
    CHECK(fabs(r / r1 - rr) < 1e-4 * rr && fabs(p - ph) < 1e-5, "%s %s: r %.5f (%.5f) ph %.5f (%.5f)", mc, lab,
          r / r1, rr, p, ph);
}

static double ring1(const char *mc, int frame, const char *lab)
{
    double r, p;
    const dsp_mod_t *m = dsp_mod_dvb(frame, mc);
    if (!m)
        return 1;
    polar_of(m, bin(lab), &r, &p);
    return r;
}

static void test_dvb(void)
{
    int n = 0;
    for (int i = 0; i < dsp_dvb_nmods; i++) {
        const struct dsp_mod *m = &dsp_dvb_mods[i];
        double e = 0;
        for (int l = 0; l < 1 << m->bits; l++)
            e += (double)m->pts[2 * l] * m->pts[2 * l] + (double)m->pts[2 * l + 1] * m->pts[2 * l + 1];
        CHECK(fabs(e / (1 << m->bits) - 1) < 1e-6, "%s energy", m->name);
        n++;
    }
    CHECK(n == 49, "%d DVB constellations", n);
    /* EN 302 307-1 figure 9/10: QPSK 00 at pi/4; 8PSK 000 pi/4, 001 0, 100 pi/2, 111 3pi/2 */
    CHECK(dsp_mod_dvb(0, "QPSK 3/4") == dsp_mod_nr(DSP_MOD_QPSK), "DVB QPSK");
    spot("8PSK 3/5", 0, "000", 1, 0.25, 1);
    spot("8PSK 3/5", 0, "001", 1, 0.0, 1);
    spot("8PSK 3/5", 0, "100", 1, 0.5, 1);
    spot("8PSK 3/5", 0, "110", 1, 0.75, 1);
    spot("8PSK 3/5", 0, "111", 1, 1.5, 1);
    /* figure 11 + table 9: 16APSK 1100 inner pi/4, 0000 outer pi/4, 0100 pi/12, 1000 5pi/12 */
    double r1 = ring1("16APSK 2/3", 0, "1100");
    spot("16APSK 2/3", 0, "1100", 1, 0.25, r1);
    spot("16APSK 2/3", 0, "0000", 3.15, 0.25, r1);
    spot("16APSK 2/3", 0, "0100", 3.15, 1.0 / 12, r1);
    spot("16APSK 2/3", 0, "1000", 3.15, 5.0 / 12, r1);
    spot("16APSK 2/3", 0, "0111", 3.15, 1 + 1.0 / 12, r1);
    /* figure 12 + table 10: 32APSK 3/4, gamma 2.84 / 5.27 */
    r1 = ring1("32APSK 3/4", 0, "10001");
    spot("32APSK 3/4", 0, "10001", 1, 0.25, r1);
    spot("32APSK 3/4", 0, "00000", 2.84, 0.25, r1);
    spot("32APSK 3/4", 0, "10000", 2.84, 1.0 / 12, r1);
    spot("32APSK 3/4", 0, "00001", 2.84, 5.0 / 12, r1);
    spot("32APSK 3/4", 0, "11000", 5.27, 0.0, r1);
    spot("32APSK 3/4", 0, "01000", 5.27, 0.125, r1);
    spot("32APSK 3/4", 0, "01101", 5.27, 0.5, r1);
    spot("32APSK 3/4", 0, "11110", 5.27, 1.0, r1);
    spot("32APSK 3/4", 0, "01011", 5.27, 1.5, r1);
    /* EN 302 307-2 table 10a/10b: 2+4+2APSK 100/180: p01 R2 at (1+0.352) pi (p=0) */
    r1 = ring1("2+4+2APSK 100/180", 0, "000");
    spot("2+4+2APSK 100/180", 0, "000", 1, 1.0, r1);
    spot("2+4+2APSK 100/180", 0, "001", 5.32, 1.352, r1);
    spot("2+4+2APSK 100/180", 0, "110", 5.32, 0.352, r1);
    spot("2+4+2APSK 100/180", 0, "111", 6.8, 0.0, r1);
    /* tables 11a/11b: 4+12APSK ratios differ by frame; 11c/11d: 8+8APSK */
    r1 = ring1("4+12APSK 7/15", 1, "1100");
    spot("4+12APSK 7/15", 1, "0000", 3.32, 0.25, r1);
    CHECK(dsp_mod_dvb(0, "4+12APSK 7/15") == NULL, "7/15 is short only");
    r1 = ring1("8+8APSK 90/180", 0, "0000");
    spot("8+8APSK 90/180", 0, "0010", 1, 7.0 / 8, r1);
    spot("8+8APSK 90/180", 0, "1101", 2.19, 13.0 / 8, r1);
    /* table 11e: 8+8APSK 18/30 0001 -> 0.2606 + 0.4718i, 1000 -> 1.2088 + 0.4984i (ratio only) */
    {
        const dsp_cf32_t *p = dsp_mod_points(dsp_mod_dvb(0, "8+8APSK 18/30"));
        double s = p[1].re / 0.2606;
        CHECK(fabs(p[1].im / s - 0.4718) < 1e-4 && fabs(p[8].re / s - 1.2088) < 1e-4 &&
              fabs(p[8].im / s - 0.4984) < 1e-4, "8+8APSK 18/30");
    }
    /* tables 12a-12c: rb 2/3 normal 2.85/5.55, short 2.84/5.54; p11q1 R1 */
    r1 = ring1("4+12+16rbAPSK 2/3", 0, "01101");
    spot("4+12+16rbAPSK 2/3", 0, "00001", 5.55, 9.0 / 16, r1);
    spot("4+12+16rbAPSK 2/3", 0, "11110", 2.85, 23.0 / 12, r1);
    r1 = ring1("4+12+16rbAPSK 2/3", 1, "01101");
    spot("4+12+16rbAPSK 2/3", 1, "00001", 5.54, 9.0 / 16, r1);
    /* table 12d/12e: 4+8+4+16APSK 140/180 */
    r1 = ring1("4+8+4+16APSK 140/180", 0, "00000");
    spot("4+8+4+16APSK 140/180", 0, "01101", 5.6, 15.0 / 16, r1);
    spot("4+8+4+16APSK 140/180", 0, "11010", 3.08, 7.0 / 4, r1);
    /* tables 13a-13f */
    r1 = ring1("16+16+16+16APSK 128/180", 0, "000000");
    spot("16+16+16+16APSK 128/180", 0, "100110", 3.95, 9.0 / 16, r1);
    spot("16+16+16+16APSK 128/180", 0, "111011", 2.72, 27.0 / 16, r1);
    r1 = ring1("8+16+20+20APSK 5/6", 0, "010000");
    spot("8+16+20+20APSK 5/6", 0, "001101", 5.0, 27.0 / 20, r1);
    spot("8+16+20+20APSK 5/6", 0, "111111", 3.5, 19.0 / 20, r1);
    r1 = ring1("4+12+20+28APSK 132/180", 0, "001100");
    spot("4+12+20+28APSK 132/180", 0, "000101", 7, 43.0 / 28, r1);
    spot("4+12+20+28APSK 132/180", 0, "100111", 4.3, 29.0 / 20, r1);
    /* table 14: 128APSK 140/180, qp01011 R6 929/5040 (p=q=0) */
    r1 = ring1("128APSK 140/180", 0, "0000000");
    spot("128APSK 140/180", 0, "0001011", 3.733, 929.0 / 5040, r1);
    spot("128APSK 140/180", 0, "1111110", 2.75, 919.0 / 720, r1);
    /* table 15a-c: 256APSK 128/180: 101qpaaa R7 (4.6), rrrqp010 phi4 = 7pi/32 */
    r1 = ring1("256APSK 128/180", 0, "00000000");
    spot("256APSK 128/180", 0, "10100010", 4.6, 7.0 / 32, r1);
    spot("256APSK 128/180", 0, "01011110", 2.986, 1 + 9.0 / 32, r1);
    /* table 15d: 256APSK 22/30 00100001 -> 1.0525 + 0.8406i (ratio to 00000000) */
    {
        const dsp_cf32_t *p = dsp_mod_points(dsp_mod_dvb(0, "256APSK 22/30"));
        double s = p[0].re / 1.5977;
        CHECK(fabs(p[0x21].re / s - 1.0525) < 1e-4 && fabs(p[0x21].im / s - 0.8406) < 1e-4, "256APSK 22/30");
    }
    CHECK(dsp_mod_dvb(2, "pi/2 BPSK 1/5 medium") == dsp_mod_nr(DSP_MOD_PI2_BPSK), "VL-SNR");
    CHECK(dsp_mod_dvb(0, "64APSK 7/9") == NULL, "unknown name");
}

/* ---------------------------------------------------------------- helpers */

static int nmods;
static const dsp_mod_t *mods[64];

static void collect(void)
{
    for (int s = DSP_MOD_PI2_BPSK; s <= DSP_MOD_PI2_BPSK_ODD; s++)
        mods[nmods++] = dsp_mod_nr(s);
    for (int i = 0; i < dsp_dvb_nmods; i++) {
        /* one per shape plus a few: all are tested for LLRs below */
        mods[nmods++] = &dsp_dvb_mods[i];
        if (nmods == 64)
            break;
    }
}

static dsp_cf32_t ref_point(const dsp_mod_t *m, int lab, size_t k)
{
    dsp_cf32_t p = dsp_mod_points(m)[lab];
    if ((m->kind == MODK_PI2BPSK && (k & 1)) || (m->kind == MODK_PI2BPSK_ODD && !(k & 1)))
        p = (dsp_cf32_t){-p.im, p.re};
    return p;
}

/* natural LLRs, double precision: max-log (logmap = 0) or exact */
static void ref_llr(const dsp_mod_t *m, double re, double im, size_t k, double n0, int logmap, double *L)
{
    const int q = m->bits, M = 1 << q;
    double d[1024], dmin = 1e300;
    for (int l = 0; l < M; l++) {
        dsp_cf32_t p = ref_point(m, l, k);
        d[l] = ((re - p.re) * (re - p.re) + (im - p.im) * (im - p.im)) / n0;
        if (d[l] < dmin)
            dmin = d[l];
    }
    for (int i = 0; i < q; i++) {
        double a0 = 1e300, a1 = 1e300, s0 = 0, s1 = 0;
        for (int l = 0; l < M; l++) {
            int b = l >> (q - 1 - i) & 1;
            if (b) {
                a1 = d[l] < a1 ? d[l] : a1;
                s1 += exp(-(d[l] - dmin));
            } else {
                a0 = d[l] < a0 ? d[l] : a0;
                s0 += exp(-(d[l] - dmin));
            }
        }
        L[i] = logmap ? log(s0) - log(s1) : a1 - a0;
    }
}

static void test_roundtrip(void)
{
    for (int t = 0; t < nmods; t++) {
        const dsp_mod_t *m = mods[t];
        const int q = m->bits;
        const size_t n = 203;
        uint8_t bits[203 * 10], pk[203 * 10 / 8 + 1], hb[203 * 10];
        dsp_cf32_t x[203], xp[203];
        dsp_cs16_t y[203], yp[203];
        for (size_t i = 0; i < n * q; i++)
            bits[i] = rnd() & 1;
        memset(pk, 0, sizeof pk);
        for (size_t i = 0; i < n * q; i++)
            pk[i / 8] |= (uint8_t)(bits[i] << (7 - i % 8));
        dsp_mod_map_cf32(m, bits, n, x);
        dsp_mod_map_packed_cf32(m, pk, n, xp);
        dsp_mod_map_cs16(m, bits, n, y);
        dsp_mod_map_packed_cs16(m, pk, n, yp);
        int bad = 0;
        for (size_t k = 0; k < n; k++) {
            unsigned l = 0;
            for (int i = 0; i < q; i++)
                l = 2 * l + bits[k * q + i];
            dsp_cf32_t r = ref_point(m, (int)l, k);
            bad += x[k].re != r.re || x[k].im != r.im || xp[k].re != r.re || xp[k].im != r.im;
            bad += y[k].re != (int16_t)lrintf(r.re * 8192) || y[k].im != (int16_t)lrintf(r.im * 8192);
            bad += yp[k].re != y[k].re || yp[k].im != y[k].im;
        }
        CHECK(!bad, "%s map: %d", m->name, bad);
        dsp_demod_hard_cf32(m, x, n, hb);
        CHECK(!memcmp(hb, bits, n * q), "%s hard cf32", m->name);
        dsp_demod_hard_cs16(m, y, n, hb);
        CHECK(!memcmp(hb, bits, n * q), "%s hard cs16", m->name);
        CHECK(dsp_demod_evm_cf32(m, x, n) < 1e-12f, "%s evm", m->name);
        /* noiseless LLR signs (n0 small enough that no LLR rounds to 0) */
        int8_t l8[203 * 10];
        dsp_demod_llr_cf32_i8(m, x, n, 1e-3f, NULL, l8);
        /* 256APSK 20/30 and 22/30 have point pairs 2e-4 apart (EN 302 307-2
         * Table 15d): their distinguishing bits get LLR 0 */
        int z0 = strstr(m->name, "/30") && m->bits == 8;
        int sb = 0;
        for (size_t i = 0; i < n * q; i++)
            sb += l8[i] ? (l8[i] < 0) != bits[i] : !z0;
        CHECK(!sb, "%s llr sign cf32 %d", m->name, sb);
        dsp_demod_llr_cs16_i8(m, y, n, 1e-3f, NULL, l8);
        sb = 0;   /* cs16: those pairs are closer than the Q2.13 grid */
        for (size_t i = 0; i < n * q; i++)
            sb += z0 ? 0 : l8[i] ? (l8[i] < 0) != bits[i] : 1;
        CHECK(!sb, "%s llr sign cs16 %d", m->name, sb);
    }
}

/* ---------------------------------------------------------------- LLR accuracy */

#define NS 1203

struct acc { double maxerr, sumerr; long n; };

static void acc_add(struct acc *a, double e)
{
    e = fabs(e);
    if (e > a->maxerr)
        a->maxerr = e;
    a->sumerr += e;
    a->n++;
}

/* expected int LLR from a natural LLR */
static double clipr(double v, double lim) { v = 4 * v; return v > lim ? lim : v < -lim ? -lim : v; }

static void test_llr(int verbose)
{
    static dsp_cf32_t x[NS];
    static dsp_cs16_t y[NS];
    static int8_t l8[NS * 10], l8b[NS * 10];
    static int16_t l16[NS * 10], l16b[NS * 10];
    static float sinr[NS];
    static uint8_t bits[NS * 10];
    if (verbose)
        printf("%-26s %5s | max |err| in LSB vs max-log: cf32>i8 cf32>i16 cs16>i8 cs16>i16 |"
               " mean |i8 - logMAP|\n", "constellation", "SNR");
    for (int t = 0; t < nmods; t++) {
        const dsp_mod_t *m = mods[t];
        const int q = m->bits;
        /* SNRs around the operating range of the constellation */
        const double snrs[3] = {1.5 * q, 3.0 * q, 3.0 * q + 10};
        for (int si = 0; si < 3; si++) {
            double n0 = pow(10, -snrs[si] / 10);
            for (size_t i = 0; i < NS * (size_t)q; i++)
                bits[i] = rnd() & 1;
            dsp_mod_map_cf32(m, bits, NS, x);
            for (int k = 0; k < NS; k++) {
                double s = sqrt(n0 / 2);
                x[k].re += (float)(s * gauss());
                x[k].im += (float)(s * gauss());
                y[k].re = (int16_t)lrintf(fmaxf(fminf(x[k].re * 8192, 32767), -32768));
                y[k].im = (int16_t)lrintf(fmaxf(fminf(x[k].im * 8192, 32767), -32768));
                sinr[k] = (float)(1 / n0) * (0.5f + (rnd() % 1000) / 1000.0f);
            }
            struct acc a[4] = {{0}}, lm = {0};
            dsp_demod_llr_cf32_i8(m, x, NS, (float)n0, NULL, l8);
            dsp_demod_llr_cf32_i16(m, x, NS, (float)n0, NULL, l16);
            for (int k = 0; k < NS; k++) {
                double L[10], G[10];
                ref_llr(m, x[k].re, x[k].im, (size_t)k, (float)n0, 0, L);
                ref_llr(m, x[k].re, x[k].im, (size_t)k, (float)n0, 1, G);
                for (int i = 0; i < q; i++) {
                    acc_add(&a[0], l8[k * q + i] - clipr(L[i], 127));
                    acc_add(&a[1], l16[k * q + i] - clipr(L[i], 32767));
                    acc_add(&lm, l8[k * q + i] - clipr(G[i], 127));
                }
            }
            dsp_demod_llr_cs16_i8(m, y, NS, (float)n0, NULL, l8);
            dsp_demod_llr_cs16_i16(m, y, NS, (float)n0, NULL, l16);
            /* QAM int16 LLRs saturate at 32 d 2^(sh-1) / n0 (natural) by design */
            double sc16 = m->kind == MODK_QAM ? (m->m == 1 ? 0.5 : 1) : 0;
            double cap16 = m->kind == MODK_QAM && m->m >= 3 ? (m->m == 5 ? 0.74 : 0.98) * 4 * 32 * dsp_qam_d[m->m] / n0 : 1e300;
            for (int k = 0; k < NS; k++) {
                double L[10];
                ref_llr(m, y[k].re / 8192.0, y[k].im / 8192.0, (size_t)k, (float)n0, 0, L);
                for (int i = 0; i < q; i++) {
                    acc_add(&a[2], l8[k * q + i] - clipr(L[i], 127));
                    /* int16 output: relative error (large LLRs carry the input quantisation) */
                    double r = clipr(L[i], 32767);
                    if (fabs(r) < cap16)
                        acc_add(&a[3], (l16[k * q + i] - r) / (fabs(r) > 400 ? fabs(r) / 400 : 1));
                }
            }
            if (verbose)
                printf("%-26s %5.1f | %8.2f %8.2f %8.2f %8.2f | %6.2f\n", m->name, snrs[si], a[0].maxerr, a[1].maxerr,
                       a[2].maxerr, a[3].maxerr, lm.sumerr / lm.n);
            /* float: rounding only (float vs double metric); int16 lanes:
             * Q2.13 / Q5.10 arithmetic */
            CHECK(a[0].maxerr <= 1.0 && a[1].maxerr <= 1.5, "%s %.1f dB float err %.2f %.2f", m->name, snrs[si],
                  a[0].maxerr, a[1].maxerr);
            /* one LSB of the int16 arithmetic in LLR LSBs: APSK metrics are
             * Q5.10 (1/(256 n0)), QAM planes Q3.12 (d/(256 n0)) */
            double lsbm = m->kind == MODK_APSK ? 3 / (256 * n0)
                        : m->kind == MODK_QAM ? sc16 * dsp_qam_d[m->m] / (256 * n0) : 0;
            CHECK(a[2].maxerr <= 1.5 + 1.5 * lsbm && a[3].maxerr <= 3.0 + 2 * lsbm, "%s %.1f dB cs16 err %.2f %.2f",
                  m->name, snrs[si], a[2].maxerr, a[3].maxerr);

            /* SIMD == scalar model: block call vs one call per symbol */
            for (int ps = 0; ps < 2; ps++) {
                const float *sp = ps ? sinr : NULL;
                dsp_demod_llr_cf32_i8(m, x, NS, (float)n0, sp, l8);
                dsp_demod_llr_cf32_i16(m, x, NS, (float)n0, sp, l16);
                for (int k = 0; k < NS; k++) {
                    dsp_demod_llr_cf32_i8(m, x + k, 1, (float)n0, sp ? sp + k : NULL, l8b + k * q);
                    dsp_demod_llr_cf32_i16(m, x + k, 1, (float)n0, sp ? sp + k : NULL, l16b + k * q);
                }
                /* pi/2-BPSK: single calls restart at an even index; compare the even symbols only */
                int pi2 = m->kind == MODK_PI2BPSK || m->kind == MODK_PI2BPSK_ODD;
                int bad8 = 0, bad16 = 0;
                for (int i = 0; i < NS * q; i++)
                    if (!pi2 || !(i & 1)) {
                        bad8 += l8[i] != l8b[i];
                        bad16 += l16[i] != l16b[i];
                    }
                CHECK(!bad8 && !bad16, "%s cf32 simd/scalar ps=%d: %d %d", m->name, ps, bad8, bad16);
                dsp_demod_llr_cs16_i8(m, y, NS, (float)n0, sp, l8);
                dsp_demod_llr_cs16_i16(m, y, NS, (float)n0, sp, l16);
                for (int k = 0; k < NS; k++) {
                    dsp_demod_llr_cs16_i8(m, y + k, 1, (float)n0, sp ? sp + k : NULL, l8b + k * q);
                    dsp_demod_llr_cs16_i16(m, y + k, 1, (float)n0, sp ? sp + k : NULL, l16b + k * q);
                }
                bad8 = bad16 = 0;
                for (int i = 0; i < NS * q; i++)
                    if (!pi2 || !(i & 1)) {
                        bad8 += l8[i] != l8b[i];
                        bad16 += l16[i] != l16b[i];
                    }
                CHECK(!bad8 && !bad16, "%s cs16 simd/scalar ps=%d: %d %d", m->name, ps, bad8, bad16);
            }
            /* absolute scale (HARQ): doubling n0 halves every unsaturated LLR */
            {
                int16_t a16[NS * 10], b16[NS * 10];
                dsp_demod_llr_cf32_i16(m, x, NS, (float)n0, NULL, a16);
                dsp_demod_llr_cf32_i16(m, x, NS, (float)(2 * n0), NULL, b16);
                int bad = 0;
                for (int i = 0; i < NS * q; i++)
                    if (abs(a16[i]) < 32000)
                        bad += fabs(b16[i] - a16[i] / 2.0) > 1.0;
                CHECK(!bad, "%s LLR scale not proportional to 1/n0 (%d)", m->name, bad);
            }
            /* per-symbol SINR == block n0 when all equal */
            for (int k = 0; k < NS; k++)
                sinr[k] = 1 / (float)n0;
            dsp_demod_llr_cs16_i8(m, y, NS, (float)n0, NULL, l8);
            dsp_demod_llr_cs16_i8(m, y, NS, 0, sinr, l8b);
            CHECK(!memcmp(l8, l8b, NS * q), "%s sinr vs n0 cs16", m->name);
            /* descrambling */
            uint8_t c[NS * 10 / 8 + 1];
            for (int i = 0; i < NS * 10 / 8 + 1; i++)
                c[i] = (uint8_t)rnd();
            dsp_demod_llr_cs16_i8_descr(m, y, NS, (float)n0, NULL, c, l8b);
            int bad = 0;
            for (int i = 0; i < NS * q; i++)
                bad += l8b[i] != ((c[i / 8] >> (7 - i % 8) & 1) ? -l8[i] : l8[i]);
            CHECK(!bad, "%s descramble %d", m->name, bad);
            dsp_demod_llr_cf32_i8(m, x, NS, (float)n0, NULL, l8);
            dsp_demod_llr_cf32_i8_descr(m, x, NS, (float)n0, NULL, c, l8b);
            bad = 0;
            for (int i = 0; i < NS * q; i++)
                bad += l8b[i] != ((c[i / 8] >> (7 - i % 8) & 1) ? -l8[i] : l8[i]);
            CHECK(!bad, "%s descramble cf32 %d", m->name, bad);
        }
    }
}

int main(int argc, char **argv)
{
    int verbose = argc > 1 && !strcmp(argv[1], "-v");
    collect();
    test_3gpp();
    test_dvb();
    test_roundtrip();
    test_llr(verbose);
    printf("%s (%d failures)\n", fails ? "FAILED" : "all modem tests passed", fails);
    return fails != 0;
}
