#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ref.h"

int g_fail;
static uint64_t g_s = 0x9e3779b97f4a7c15ull;

void rnd_seed(uint32_t s) { g_s = 0x9e3779b97f4a7c15ull ^ ((uint64_t)s << 17); }

uint32_t rnd(void)
{
    g_s ^= g_s << 13;
    g_s ^= g_s >> 7;
    g_s ^= g_s << 17;
    return (uint32_t)((g_s * 0x2545f4914f6cdd1dull) >> 32);   /* xorshift64* */
}

double urand(void) { return rnd() / 4294967296.0; }

double grand(void)
{
    double u = urand() + 1e-12, v = urand();
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}

void ref_resample(const double *x, size_t nx, double *y, size_t ny,
                  const double *h, int nh, int L, int M)
{
    for (size_t o = 0; o < ny; o++) {
        double ar = 0, ai = 0;
        long t = (long)o * M;
        for (int n = 0; n < nh; n++) {
            long k = t - n;
            if (k < 0)
                break;
            if (k % L)
                continue;
            long i = k / L;
            if ((size_t)i >= nx)
                continue;
            ar += h[n] * x[2 * i];
            ai += h[n] * x[2 * i + 1];
        }
        y[2 * o] = ar;
        y[2 * o + 1] = ai;
    }
}

double snr_db(const float *a, const double *r, size_t n)
{
    double s = 0, e = 0;
    for (size_t i = 0; i < 2 * n; i++) {
        s += r[i] * r[i];
        e += (a[i] - r[i]) * (a[i] - r[i]);
    }
    if (e == 0)
        return 300;
    return 10 * log10(s / e);
}

/* ---- O-RAN Annex A ---- */

static void put_bits(uint8_t *o, int *bitpos, uint32_t v, int w)
{
    for (int b = w - 1; b >= 0; b--) {
        int bit = (v >> b) & 1;
        if (bit)
            o[*bitpos / 8] |= (uint8_t)(0x80 >> (*bitpos % 8));
        (*bitpos)++;
    }
}

static int32_t get_bits_signed(const uint8_t *p, int *bitpos, int w)
{
    int32_t v = 0;
    for (int b = 0; b < w; b++) {
        int bit = (p[*bitpos / 8] >> (7 - *bitpos % 8)) & 1;
        v = (v << 1) | bit;
        (*bitpos)++;
    }
    if (v & (1 << (w - 1)))
        v -= 1 << w;
    return v;
}

/* A.1: maxValue = max(maxV, |minV| - 1); exponent from floor(log2) */
void spec_bfp_compress(const int16_t *x, uint8_t *out, int w)
{
    double maxV = 0, minV = 0;
    for (int i = 0; i < 24; i++) {
        if (x[i] > maxV)
            maxV = x[i];
        if (x[i] < minV)
            minV = x[i];
    }
    double maxValue = fmax(maxV, fabs(minV) - 1);
    int exponent = 0;
    if (maxValue > 0) {
        int rawExp = (int)floor(log2(maxValue)) + 1;
        exponent = rawExp + 1 - w;
        if (exponent < 0)
            exponent = 0;
    }
    memset(out, 0, (size_t)(1 + 3 * w));
    out[0] = (uint8_t)exponent;
    int bp = 0;
    for (int i = 0; i < 24; i++) {
        long m = (long)floor(x[i] / ldexp(1.0, exponent));
        put_bits(out + 1, &bp, (uint32_t)m & ((1u << w) - 1), w);
    }
}

void spec_bfp_decompress(const uint8_t *in, int16_t *x, int w)
{
    int e = in[0] & 15, bp = 0;
    for (int i = 0; i < 24; i++) {
        long v = (long)get_bits_signed(in + 1, &bp, w) * (1L << e);
        x[i] = (int16_t)(uint16_t)(v & 0xffff);
    }
}

/* A.2: compShift, then the 15-bit three-segment curve with rounding to
 * nearest (half up) and saturation. */
void spec_mulaw_compress(const int16_t *x, uint8_t *out, int w)
{
    int maxAbs = 0;
    for (int i = 0; i < 24; i++) {
        int a = abs(x[i]);
        if (a > 32767)
            a = 32767;
        if (a > maxAbs)
            maxAbs = a;
    }
    int shift = w - 1;
    if (maxAbs > 0) {
        int s = 14 - (int)floor(log2((double)maxAbs));
        if (s < shift)
            shift = s;
    }
    memset(out, 0, (size_t)(1 + 3 * w));
    out[0] = (uint8_t)shift;
    int bp = 0;
    for (int i = 0; i < 24; i++) {
        int a = abs(x[i]);
        if (a > 32767)
            a = 32767;
        double v = a * ldexp(1.0, shift);
        double c;
        if (v <= 8192)
            c = floor(v / ldexp(1.0, 15 - w) + 0.5);
        else if (v <= 16384)
            c = floor(v / ldexp(1.0, 16 - w) + 0.5) + ldexp(1.0, w - 3);
        else
            c = floor(v / ldexp(1.0, 17 - w) + 0.5) + ldexp(1.0, w - 2);
        double sat = ldexp(1.0, w - 1) - 1;
        if (c > sat)
            c = sat;
        long m = x[i] < 0 ? -(long)c : (long)c;
        put_bits(out + 1, &bp, (uint32_t)m & ((1u << w) - 1), w);
    }
}

void spec_mulaw_decompress(const uint8_t *in, int16_t *x, int w)
{
    int s = in[0] & 15, bp = 0;
    for (int i = 0; i < 24; i++) {
        long c = get_bits_signed(in + 1, &bp, w);
        long v = labs(c);
        long sat = (1L << (w - 1)) - 1;
        if (v > sat)
            v = sat;
        long r;
        if (v <= (1L << (w - 2)))
            r = v * (1L << (15 - w));
        else if (v <= (1L << (w - 2)) + (1L << (w - 3)))
            r = v * (1L << (16 - w)) - 8192;
        else
            r = v * (1L << (17 - w)) - 32768;
        if (c < 0)
            r = -r;
        x[i] = (int16_t)floor(r / ldexp(1.0, s));
    }
}
