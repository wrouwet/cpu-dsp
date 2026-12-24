/* O-RAN WG4 CUS-plane U-plane compression: block floating point (Annex
 * A.1) and mu-law (Annex A.2), one PRB = 24 int16. Portable path; the NEON
 * kernels (oran_neon.c) produce identical bytes. */
#include <string.h>
#include "filt_int.h"
#include "oran_int.h"

size_t dsp_fh_prb_bytes(int w)
{
    return (w >= 1 && w <= 16) ? (size_t)(1 + 3 * w) : 0;
}

/* MSB-first bit packing of 24 values of w bits. */
void fh_pack(const int16_t *v, uint8_t *o, int w)
{
    uint64_t acc = 0;
    int nb = 0;
    uint32_t m = (1u << w) - 1;
    for (int i = 0; i < 24; i++) {
        acc = (acc << w) | ((uint32_t)(uint16_t)v[i] & m);
        nb += w;
        while (nb >= 8) {
            nb -= 8;
            *o++ = (uint8_t)(acc >> nb);
        }
    }
}

/* Inverse: 24 sign-extended w-bit values. */
void fh_unpack(const uint8_t *p, int16_t *v, int w)
{
    uint64_t acc = 0;
    int nb = 0;
    for (int i = 0; i < 24; i++) {
        while (nb < w) {
            acc = (acc << 8) | *p++;
            nb += 8;
        }
        nb -= w;
        int32_t x = (int32_t)((acc >> nb) & ((1u << w) - 1));
        v[i] = (int16_t)((x << (32 - w)) >> (32 - w));
    }
}

int fh_bfp_exponent(const int16_t *x, int w)
{
    int mx = 0, mn = 0;
    for (int i = 0; i < 24; i++) {
        if (x[i] > mx)
            mx = x[i];
        if (x[i] < mn)
            mn = x[i];
    }
    int mv = mx > -mn - 1 ? mx : -mn - 1;
    int bl = 0;
    while (mv >> bl)
        bl++;
    int e = bl + 1 - w;
    return e > 0 ? e : 0;
}

static void bfp_c_ref(const int16_t *in, uint8_t *out, size_t n_prb, int w)
{
    for (size_t p = 0; p < n_prb; p++, in += 24, out += 1 + 3 * w) {
        int16_t m[24];
        int e = fh_bfp_exponent(in, w);
        for (int i = 0; i < 24; i++)
            m[i] = (int16_t)(in[i] >> e);
        out[0] = (uint8_t)e;
        fh_pack(m, out + 1, w);
    }
}

static void bfp_d_ref(const uint8_t *in, int16_t *out, size_t n_prb, int w)
{
    for (size_t p = 0; p < n_prb; p++, out += 24, in += 1 + 3 * w) {
        int e = in[0] & 15;
        fh_unpack(in + 1, out, w);
        for (int i = 0; i < 24; i++)
            out[i] = (int16_t)(uint16_t)((uint32_t)(uint16_t)out[i] << e);
    }
}

int fh_mulaw_shift(const int16_t *x, int w)
{
    int m = 0;
    for (int i = 0; i < 24; i++) {
        int a = x[i] < 0 ? -x[i] : x[i];
        if (a > 32767)
            a = 32767;
        if (a > m)
            m = a;
    }
    int s = 14;               /* 14 - floor(log2 m), m = 0 -> cap */
    for (int b = 1; b <= 14 && m >= (1 << b); b++)
        s = 14 - b;
    if (m == 0 || s > w - 1)
        s = w - 1;
    return s;
}

int16_t fh_mulaw_cval(int16_t x, int s, int w)
{
    int sign = x < 0 ? -1 : 1;
    int a = x < 0 ? -x : x;
    if (a > 32767)
        a = 32767;
    int v = (a << s) & 0xffff;   /* < 2^15 by the choice of s */
    int r;
    if (v <= 1 << 13)
        r = ((v >> (14 - w)) + 1) >> 1;
    else if (v <= 1 << 14)
        r = (((v >> (15 - w)) + 1) >> 1) + (1 << (w - 3));
    else
        r = (((v >> (16 - w)) + 1) >> 1) + (1 << (w - 2));
    int sat = (1 << (w - 1)) - 1;
    if (r > sat)
        r = sat;
    return (int16_t)(sign * r);
}

int16_t fh_mulaw_dval(int16_t c, int s, int w)
{
    int sign = c < 0 ? -1 : 1;
    int v = c < 0 ? -c : c;
    if (v > (1 << (w - 1)) - 1)
        v = (1 << (w - 1)) - 1;
    int r;
    if (v <= 1 << (w - 2))
        r = v << (15 - w);
    else if (v <= (1 << (w - 2)) + (1 << (w - 3)))
        r = (v << (16 - w)) - (1 << 13);
    else
        r = (v << (17 - w)) - (1 << 15);
    return (int16_t)((sign * r) >> s);
}

static void mulaw_c_ref(const int16_t *in, uint8_t *out, size_t n_prb, int w)
{
    for (size_t p = 0; p < n_prb; p++, in += 24, out += 1 + 3 * w) {
        int16_t m[24];
        int s = fh_mulaw_shift(in, w);
        for (int i = 0; i < 24; i++)
            m[i] = fh_mulaw_cval(in[i], s, w);
        out[0] = (uint8_t)s;
        fh_pack(m, out + 1, w);
    }
}

static void mulaw_d_ref(const uint8_t *in, int16_t *out, size_t n_prb, int w)
{
    for (size_t p = 0; p < n_prb; p++, out += 24, in += 1 + 3 * w) {
        int s = in[0] & 15;
        fh_unpack(in + 1, out, w);
        for (int i = 0; i < 24; i++)
            out[i] = fh_mulaw_dval(out[i], s, w);
    }
}

int dsp_fh_bfp_compress(const int16_t *in, uint8_t *out, size_t n_prb, int w)
{
    if (w < 1 || w > 16)
        return -1;
#if FILT_NEON
    if (fh_bfp_c_neon(in, out, n_prb, w))
        return 0;
#endif
    bfp_c_ref(in, out, n_prb, w);
    return 0;
}

int dsp_fh_bfp_decompress(const uint8_t *in, int16_t *out, size_t n_prb, int w)
{
    if (w < 1 || w > 16)
        return -1;
#if FILT_NEON
    if (fh_bfp_d_neon(in, out, n_prb, w))
        return 0;
#endif
    bfp_d_ref(in, out, n_prb, w);
    return 0;
}

int dsp_fh_mulaw_compress(const int16_t *in, uint8_t *out, size_t n_prb, int w)
{
    if (w < 4 || w > 14)
        return -1;
#if FILT_NEON
    if (fh_mulaw_c_neon(in, out, n_prb, w))
        return 0;
#endif
    mulaw_c_ref(in, out, n_prb, w);
    return 0;
}

int dsp_fh_mulaw_decompress(const uint8_t *in, int16_t *out, size_t n_prb, int w)
{
    if (w < 4 || w > 14)
        return -1;
#if FILT_NEON
    if (fh_mulaw_d_neon(in, out, n_prb, w))
        return 0;
#endif
    mulaw_d_ref(in, out, n_prb, w);
    return 0;
}

/* exported to the tests through the internal library */
void fh_bfp_c_ref(const int16_t *in, uint8_t *out, size_t n, int w) { bfp_c_ref(in, out, n, w); }
void fh_bfp_d_ref(const uint8_t *in, int16_t *out, size_t n, int w) { bfp_d_ref(in, out, n, w); }
void fh_mulaw_c_ref(const int16_t *in, uint8_t *out, size_t n, int w) { mulaw_c_ref(in, out, n, w); }
void fh_mulaw_d_ref(const uint8_t *in, int16_t *out, size_t n, int w) { mulaw_d_ref(in, out, n, w); }
