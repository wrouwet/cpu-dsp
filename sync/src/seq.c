/* Reference sequence generators: NR/LTE PSS and SSS, the 38.211 Gold
 * sequence, Zadoff-Chu roots and their DFT. The ofdm/ library provides the
 * production generators; these exist so the sync library is self-contained
 * and testable, and they are used only at set-up time (or in tests). */
#include <math.h>
#include <string.h>
#include "sync_internal.h"

void sync_nr_mseq(int which, int8_t s[127])
{
    uint8_t x[127 + 7];
    if (which == 0) {   /* PSS: x(6..0) = 1 1 1 0 1 1 0 */
        const uint8_t init[7] = {0, 1, 1, 0, 1, 1, 1};
        memcpy(x, init, 7);
    } else {            /* SSS x0, x1: x(0) = 1, others 0 */
        memset(x, 0, 7);
        x[0] = 1;
    }
    for (int i = 0; i < 127; i++)
        x[i + 7] = which == 2 ? (x[i + 1] ^ x[i]) : (x[i + 4] ^ x[i]);
    for (int i = 0; i < 127; i++) s[i] = (int8_t)(1 - 2 * x[i]);
}

void dsp_sync_nr_pss_seq(int nid2, int8_t d[127])
{
    int8_t s[127];
    sync_nr_mseq(0, s);
    for (int n = 0; n < 127; n++) d[n] = s[(n + 43 * nid2) % 127];
}

void dsp_sync_nr_sss_seq(int nid1, int nid2, int8_t d[127])
{
    int8_t a[127], b[127];
    sync_nr_mseq(1, a);
    sync_nr_mseq(2, b);
    int m0 = 15 * (nid1 / 112) + 5 * nid2, m1 = nid1 % 112;
    for (int n = 0; n < 127; n++) d[n] = (int8_t)(a[(n + m0) % 127] * b[(n + m1) % 127]);
}

void dsp_sync_lte_pss_seq(int nid2, float d[2 * 62])
{
    static const int u_tab[3] = {25, 29, 34};
    int u = u_tab[nid2];
    for (int n = 0; n < 62; n++) {
        long e = n < 31 ? (long)u * n * (n + 1) : (long)u * (n + 1) * (n + 2);
        double a = -SYNC_PI * (double)(e % 126) / 63.0;
        d[2 * n] = (float)cos(a);
        d[2 * n + 1] = (float)sin(a);
    }
}

/* LTE length-31 m-sequences: taps (feedback offsets) per 36.211 6.11.2.1. */
static void lte_m31(int kind, int8_t out[31])
{
    uint8_t x[31 + 5] = {0, 0, 0, 0, 1};
    for (int i = 0; i < 31; i++) {
        if (kind == 0) x[i + 5] = x[i + 2] ^ x[i];                          /* s~ */
        else if (kind == 1) x[i + 5] = x[i + 3] ^ x[i];                     /* c~ */
        else x[i + 5] = x[i + 4] ^ x[i + 2] ^ x[i + 1] ^ x[i];              /* z~ */
    }
    for (int i = 0; i < 31; i++) out[i] = (int8_t)(1 - 2 * x[i]);
}

void sync_lte_m0m1(int nid1, int *m0, int *m1)
{
    int qp = nid1 / 30;
    int q = (nid1 + qp * (qp + 1) / 2) / 30;
    int mp = nid1 + q * (q + 1) / 2;
    *m0 = mp % 31;
    *m1 = (*m0 + mp / 31 + 1) % 31;
}

void dsp_sync_lte_sss_seq(int nid1, int nid2, int subframe, int8_t d[62])
{
    int8_t s[31], c[31], z[31];
    lte_m31(0, s);
    lte_m31(1, c);
    lte_m31(2, z);
    int m0, m1;
    sync_lte_m0m1(nid1, &m0, &m1);
    for (int n = 0; n < 31; n++) {
        int s0 = s[(n + m0) % 31], s1 = s[(n + m1) % 31];
        int c0 = c[(n + nid2) % 31], c1 = c[(n + nid2 + 3) % 31];
        int z0 = z[(n + (m0 % 8)) % 31], z1 = z[(n + (m1 % 8)) % 31];
        if (subframe == 0) {
            d[2 * n] = (int8_t)(s0 * c0);
            d[2 * n + 1] = (int8_t)(s1 * c1 * z0);
        } else {
            d[2 * n] = (int8_t)(s1 * c0);
            d[2 * n + 1] = (int8_t)(s0 * c1 * z1);
        }
    }
}

void sync_lte_m31(int kind, int8_t out[31]) { lte_m31(kind, out); }

/* 28 bits per step: with w = x(n..n+30) in bits 0..30, the recurrence
 * x(k+31) = x(k+3) + x(k) gives x(n+31..n+58) = ((w >> 3) ^ w) & (2^28-1). */
void dsp_sync_gold(uint32_t c_init, int len, uint8_t *c)
{
    const uint32_t M28 = (1u << 28) - 1;
    uint32_t x1 = 1, x2 = c_init & 0x7fffffffu;
    for (int n = 0; n < 1600 + len; n += 28) {
        if (n + 28 > 1600) {
            uint32_t o = (x1 ^ x2) & M28;   /* c bits at n..n+27 */
            for (int b = 0; b < 28; b++) {
                int m = n + b - 1600;
                if (m >= 0 && m < len) c[m] = (uint8_t)((o >> b) & 1);
            }
        }
        uint32_t n1 = ((x1 >> 3) ^ x1) & M28;
        uint32_t n2 = ((x2 >> 3) ^ (x2 >> 2) ^ (x2 >> 1) ^ x2) & M28;
        x1 = (x1 >> 28) | (n1 << 3);
        x2 = (x2 >> 28) | (n2 << 3);
    }
}

void dsp_sync_zc(int u, int L, float *x)
{
    for (int n = 0; n < L; n++) {
        long e = ((long)u * n % (2L * L)) * (n + 1) % (2L * L);   /* u n (n+1) mod 2L */
        double a = -SYNC_PI * (double)e / L;
        x[2 * n] = (float)cos(a);
        x[2 * n + 1] = (float)sin(a);
    }
}

/* X_u(k) = X_u(0) conj(x_u(u^-1 k mod L)) for prime L. */
void dsp_sync_zc_dft(int u, int L, float *X)
{
    double s0r = 0, s0i = 0;
    for (int n = 0; n < L; n++) {
        long e = ((long)u * n % (2L * L)) * (n + 1) % (2L * L);
        double a = -SYNC_PI * (double)e / L;
        s0r += cos(a);
        s0i += sin(a);
    }
    int uinv = 1;
    while ((long)uinv * u % L != 1) uinv++;
    for (int k = 0; k < L; k++) {
        long n = (long)uinv * k % L;
        long e = (u * n % (2L * L)) * (n + 1) % (2L * L);
        double a = SYNC_PI * (double)e / L;   /* conj */
        double cr = cos(a), ci = sin(a);
        X[2 * k] = (float)(s0r * cr - s0i * ci);
        X[2 * k + 1] = (float)(s0r * ci + s0i * cr);
    }
}
