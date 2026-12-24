/* SSS detection (NR TS 38.211 7.4.2.3, LTE TS 36.211 6.11.2) with fast
 * m-sequence correlation.
 *
 * An m-sequence of degree m is b(i) = (-1)^x(i) with x(i + j) a linear
 * function of the register state S_i = (x(i), ..., x(i+m-1)):
 * x(i + j) = <L_j, S_i>, where L_j follows the same recurrence as x on
 * vectors (L_j = e_j for j < m). The states S_i (i < 2^m - 1) and the L_j
 * each run through all non-zero m-bit vectors, so the cyclic correlation
 *   C(j) = sum_i w(i) b(i + j) = sum_i w(i) (-1)^<L_j, S_i>
 * is the Walsh-Hadamard transform of W[S_i] = w(i), read at L_j: one
 * 2^m-point FWHT (m 2^m adds) gives all 2^m - 1 shifts.
 *
 * NR: d(n) = a(n + m0) b(n + m1), m0 = 15 q + 5 N_ID2, m1 = N_ID1 mod 112,
 * q = N_ID1 / 112. Per N_ID2: w = z a(. + m0) for the three m0, one
 * 128-point FWHT each, 336 hypotheses.
 * LTE: even subcarriers carry s(n + m0) c0(n), odd ones
 * s(n + m1) c1(n) z(n + m0 mod 8) (subframe 0; m0/m1 swap for subframe 5).
 * Even: one 32-point FWHT E(m); odd: one per z shift j = 0..7, O_j(m);
 * hypothesis metric |E(m0) + O_{m0 mod 8}(m1)|^2 (sf 0) or
 * |E(m1) + O_{m1 mod 8}(m0)|^2 (sf 5).
 *
 * z = sss conj(h) with h = pss d_PSS when the PSS REs are given (coherent,
 * per-subcarrier channel), else z = sss and nseg frequency segments are
 * combined non-coherently. */
#include <math.h>
#include <string.h>
#include "sync_internal.h"

void sync_lte_m0m1(int nid1, int *m0, int *m1);
void sync_lte_m31(int kind, int8_t out[31]);

/* TS 36.211 Table 6.11.2.1-1: m0 | m1 << 5 per N_ID1 (from the 6.11.2.1 formula). */
static const uint16_t lte_m01[168] = {
    32, 65, 98, 131, 164, 197, 230, 263, 296, 329, 362, 395,
    428, 461, 494, 527, 560, 593, 626, 659, 692, 725, 758, 791,
    824, 857, 890, 923, 956, 989, 64, 97, 130, 163, 196, 229,
    262, 295, 328, 361, 394, 427, 460, 493, 526, 559, 592, 625,
    658, 691, 724, 757, 790, 823, 856, 889, 922, 955, 988, 96,
    129, 162, 195, 228, 261, 294, 327, 360, 393, 426, 459, 492,
    525, 558, 591, 624, 657, 690, 723, 756, 789, 822, 855, 888,
    921, 954, 987, 128, 161, 194, 227, 260, 293, 326, 359, 392,
    425, 458, 491, 524, 557, 590, 623, 656, 689, 722, 755, 788,
    821, 854, 887, 920, 953, 986, 160, 193, 226, 259, 292, 325,
    358, 391, 424, 457, 490, 523, 556, 589, 622, 655, 688, 721,
    754, 787, 820, 853, 886, 919, 952, 985, 192, 225, 258, 291,
    324, 357, 390, 423, 456, 489, 522, 555, 588, 621, 654, 687,
    720, 753, 786, 819, 852, 885, 918, 951, 984, 224, 257, 290,
};

void sync_fwht_cf32(float *x, int n)
{
    /* complex FWHT = real FWHT over the interleaved array skipping distance 1 */
    for (int h = 2; h < 2 * n; h *= 2)
        for (int i = 0; i < 2 * n; i += 2 * h)
            for (int j = i; j < i + h; j++) {
                float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
}

/* State index S_i and readout index L_j for an m-sequence with recurrence
 * x(i+m) = xor of x(i + t) over taps. */
static void mseq_maps(int m, const int *taps, int ntaps, int init_bit, int *idx, int *out)
{
    int len = (1 << m) - 1;
    uint8_t x[160];
    memset(x, 0, sizeof x);
    x[init_bit] = 1;   /* the standard's initial state: a single 1 */
    for (int i = 0; i + m < len + m; i++) {
        uint8_t f = 0;
        for (int t = 0; t < ntaps; t++) f ^= x[i + taps[t]];
        x[i + m] = f;
    }
    for (int i = 0; i < len; i++) {
        int s = 0;
        for (int b = 0; b < m; b++) s |= x[i + b] << b;
        idx[i] = s;
    }
    int L[160];
    for (int j = 0; j < m; j++) L[j] = 1 << j;
    for (int j = 0; j + m < len; j++) {
        int f = 0;
        for (int t = 0; t < ntaps; t++) f ^= L[j + taps[t]];
        L[j + m] = f;
    }
    for (int j = 0; j < len; j++) out[j] = L[j];
}

/* The maps are pure functions of constants: computed on the stack per call
 * (a few hundred operations), no shared state. */

static void best2(float m, int id, float *b1, int *i1, float *b2)
{
    if (m > *b1) { *b2 = *b1; *b1 = m; *i1 = id; }
    else if (m > *b2) *b2 = m;
}

/* z[n] = sss[n] conj(h[n]) with h the PSS-based channel estimate
 * pss[n] conj(d[n]) smoothed over SSS_HW subcarriers on each side (the raw
 * per-subcarrier estimate is as noisy as the SSS itself, and coherent
 * detection with it loses to non-coherent below about 0 dB; 7 subcarriers
 * gain 8 dB of estimate SNR while tolerating ~2 us of delay spread at
 * 15 kHz SCS). Without pss: z = sss. */
#define SSS_HW 3
static void prep_z(const float *sss, const float *pss, const float *dpss_cf, const int8_t *dpss,
                   int n, float *z)
{
    if (!pss) {
        for (int k = 0; k < 2 * n; k++) z[k] = sss[k];
        return;
    }
    float hr[127], hi[127];
    for (int k = 0; k < n; k++) {
        if (dpss) { hr[k] = pss[2 * k] * dpss[k]; hi[k] = pss[2 * k + 1] * dpss[k]; }
        else {   /* h = pss conj(d) for complex d (LTE) */
            float dr = dpss_cf[2 * k], di = dpss_cf[2 * k + 1];
            hr[k] = pss[2 * k] * dr + pss[2 * k + 1] * di;
            hi[k] = pss[2 * k + 1] * dr - pss[2 * k] * di;
        }
    }
    for (int k = 0; k < n; k++) {
        float ar = 0, ai = 0;
        int lo = k - SSS_HW < 0 ? 0 : k - SSS_HW, hi2 = k + SSS_HW >= n ? n - 1 : k + SSS_HW;
        for (int j = lo; j <= hi2; j++) { ar += hr[j]; ai += hi[j]; }
        float yr = sss[2 * k], yi = sss[2 * k + 1];
        z[2 * k] = yr * ar + yi * ai;
        z[2 * k + 1] = yi * ar - yr * ai;
    }
}

static void seg_bounds(int n, int nseg, int s, int *lo, int *hi)
{
    *lo = n * s / nseg;
    *hi = n * (s + 1) / nseg;
}

int dsp_sync_nr_sss_detect(const float *sss, const float *pss, int nid2, int nseg,
                           struct dsp_sync_sss_result *res)
{
    if (nseg < 1) nseg = 1;
    if (nseg > 8 || nid2 > 2) return -1;
    static const int tap1[2] = {0, 1};
    int idx1[127], out1[127];
    mseq_maps(7, tap1, 2, 0, idx1, out1);   /* x1: x(0) = 1 */
    int8_t a[127];
    sync_nr_mseq(1, a);
    float b1 = -1, b2 = -1;
    int bi = 0;
    for (int h2 = nid2 < 0 ? 0 : nid2; h2 <= (nid2 < 0 ? 2 : nid2); h2++) {
        float z[2 * 127], acc[336];
        int8_t dp[127];
        dsp_sync_nr_pss_seq(h2, dp);
        prep_z(sss, pss, NULL, dp, 127, z);
        memset(acc, 0, sizeof acc);
        double den = 0;
        for (int s = 0; s < nseg; s++) {
            int lo, hi;
            seg_bounds(127, nseg, s, &lo, &hi);
            double e = 0;
            for (int k = lo; k < hi; k++) e += (double)z[2 * k] * z[2 * k] + (double)z[2 * k + 1] * z[2 * k + 1];
            den += e * (hi - lo);
            for (int q = 0; q < 3; q++) {
                int m0 = 15 * q + 5 * h2;
                float W[2 * 128];
                memset(W, 0, sizeof W);
                /* W[S_n of b] = z(n) a(n + m0) */
                for (int k = lo; k < hi; k++) {
                    float sg = a[(k + m0) % 127];
                    W[2 * idx1[k]] = z[2 * k] * sg;
                    W[2 * idx1[k] + 1] = z[2 * k + 1] * sg;
                }
                sync_fwht_cf32(W, 128);
                for (int m1 = 0; m1 < 112; m1++) {
                    const float *c = W + 2 * out1[m1];
                    acc[112 * q + m1] += c[0] * c[0] + c[1] * c[1];
                }
            }
        }
        float inv = den > 0 ? (float)(1.0 / den) : 0.f;
        for (int i = 0; i < 336; i++) best2(acc[i] * inv, h2 * 336 + i, &b1, &bi, &b2);
    }
    res->nid2 = bi / 336;
    res->nid1 = bi % 336;
    res->ncellid = 3 * res->nid1 + res->nid2;
    res->subframe = 0;
    res->metric = b1;
    res->ratio = b2 > 0 ? b1 / b2 : 1e9f;
    return 0;
}

int dsp_sync_nr_sss_detect_ref(const float *sss, const float *pss, int nid2, int nseg,
                               struct dsp_sync_sss_result *res)
{
    if (nseg < 1) nseg = 1;
    float b1 = -1, b2 = -1;
    int bi = 0;
    for (int h2 = nid2 < 0 ? 0 : nid2; h2 <= (nid2 < 0 ? 2 : nid2); h2++) {
        float z[2 * 127];
        int8_t dp[127], d[127];
        dsp_sync_nr_pss_seq(h2, dp);
        prep_z(sss, pss, NULL, dp, 127, z);
        double den = 0;
        for (int s = 0; s < nseg; s++) {
            int lo, hi;
            seg_bounds(127, nseg, s, &lo, &hi);
            double e = 0;
            for (int k = lo; k < hi; k++) e += (double)z[2 * k] * z[2 * k] + (double)z[2 * k + 1] * z[2 * k + 1];
            den += e * (hi - lo);
        }
        for (int n1 = 0; n1 < 336; n1++) {
            dsp_sync_nr_sss_seq(n1, h2, d);
            double m = 0;
            for (int s = 0; s < nseg; s++) {
                int lo, hi;
                seg_bounds(127, nseg, s, &lo, &hi);
                double cr = 0, ci = 0;
                for (int k = lo; k < hi; k++) { cr += z[2 * k] * d[k]; ci += z[2 * k + 1] * d[k]; }
                m += cr * cr + ci * ci;
            }
            best2((float)(m / den), h2 * 336 + n1, &b1, &bi, &b2);
        }
    }
    res->nid2 = bi / 336;
    res->nid1 = bi % 336;
    res->ncellid = 3 * res->nid1 + res->nid2;
    res->subframe = 0;
    res->metric = b1;
    res->ratio = b2 > 0 ? b1 / b2 : 1e9f;
    return 0;
}

/* ---- LTE ---------------------------------------------------------------- */

int dsp_sync_lte_sss_detect(const float *sss, const float *pss, int nid2, int nseg,
                            struct dsp_sync_sss_result *res)
{
    if (nseg < 1) nseg = 1;
    if (nseg > 8 || nid2 > 2) return -1;
    static const int taps[2] = {0, 2};
    int idx[31], out[31];
    mseq_maps(5, taps, 2, 4, idx, out);   /* s~: x(4) = 1 */
    int8_t ct[31], zt[31];
    sync_lte_m31(1, ct);
    sync_lte_m31(2, zt);
    /* m0/m1 of every N_ID1 */
    int M0[168], M1[168];
    for (int i = 0; i < 168; i++) { M0[i] = lte_m01[i] & 31; M1[i] = lte_m01[i] >> 5; }
    float b1 = -1, b2 = -1;
    int bi = 0;
    for (int h2 = nid2 < 0 ? 0 : nid2; h2 <= (nid2 < 0 ? 2 : nid2); h2++) {
        float z[2 * 62], dp[2 * 62], acc[336];
        dsp_sync_lte_pss_seq(h2, dp);
        prep_z(sss, pss, dp, NULL, 62, z);
        memset(acc, 0, sizeof acc);
        double den = 0;
        for (int s = 0; s < nseg; s++) {
            int lo, hi;   /* segment over n = 0..30 (subcarrier pairs) */
            seg_bounds(31, nseg, s, &lo, &hi);
            double e = 0;
            for (int k = 2 * lo; k < 2 * hi; k++)
                e += (double)z[2 * k] * z[2 * k] + (double)z[2 * k + 1] * z[2 * k + 1];
            den += e * 2 * (hi - lo);
            float E[2 * 32], O[8][2 * 32];
            memset(E, 0, sizeof E);
            memset(O, 0, sizeof O);
            for (int n = lo; n < hi; n++) {
                float c0 = ct[(n + h2) % 31], c1 = ct[(n + h2 + 3) % 31];
                E[2 * idx[n]] = z[4 * n] * c0;
                E[2 * idx[n] + 1] = z[4 * n + 1] * c0;
                for (int j = 0; j < 8; j++) {
                    float g = c1 * zt[(n + j) % 31];
                    O[j][2 * idx[n]] = z[4 * n + 2] * g;
                    O[j][2 * idx[n] + 1] = z[4 * n + 3] * g;
                }
            }
            sync_fwht_cf32(E, 32);
            for (int j = 0; j < 8; j++) sync_fwht_cf32(O[j], 32);
            for (int i = 0; i < 168; i++) {
                int m0 = M0[i], m1 = M1[i];
                const float *e0 = E + 2 * out[m0], *o0 = O[m0 % 8] + 2 * out[m1];
                const float *e5 = E + 2 * out[m1], *o5 = O[m1 % 8] + 2 * out[m0];
                float r0 = e0[0] + o0[0], i0 = e0[1] + o0[1];
                float r5 = e5[0] + o5[0], i5 = e5[1] + o5[1];
                acc[i] += r0 * r0 + i0 * i0;
                acc[168 + i] += r5 * r5 + i5 * i5;
            }
        }
        float inv = den > 0 ? (float)(1.0 / den) : 0.f;
        for (int i = 0; i < 336; i++) best2(acc[i] * inv, h2 * 336 + i, &b1, &bi, &b2);
    }
    res->nid2 = bi / 336;
    res->subframe = (bi % 336) >= 168 ? 5 : 0;
    res->nid1 = bi % 168;
    res->ncellid = 3 * res->nid1 + res->nid2;
    res->metric = b1;
    res->ratio = b2 > 0 ? b1 / b2 : 1e9f;
    return 0;
}

int dsp_sync_lte_sss_detect_ref(const float *sss, const float *pss, int nid2, int nseg,
                                struct dsp_sync_sss_result *res)
{
    if (nseg < 1) nseg = 1;
    float b1 = -1, b2 = -1;
    int bi = 0;
    for (int h2 = nid2 < 0 ? 0 : nid2; h2 <= (nid2 < 0 ? 2 : nid2); h2++) {
        float z[2 * 62], dp[2 * 62];
        dsp_sync_lte_pss_seq(h2, dp);
        prep_z(sss, pss, dp, NULL, 62, z);
        double den = 0;
        for (int s = 0; s < nseg; s++) {
            int lo, hi;
            seg_bounds(31, nseg, s, &lo, &hi);
            double e = 0;
            for (int k = 2 * lo; k < 2 * hi; k++) e += (double)z[2 * k] * z[2 * k] + (double)z[2 * k + 1] * z[2 * k + 1];
            den += e * 2 * (hi - lo);
        }
        for (int sf = 0; sf < 2; sf++)
            for (int n1 = 0; n1 < 168; n1++) {
                int8_t d[62];
                dsp_sync_lte_sss_seq(n1, h2, sf ? 5 : 0, d);
                double m = 0;
                for (int s = 0; s < nseg; s++) {
                    int lo, hi;
                    seg_bounds(31, nseg, s, &lo, &hi);
                    double cr = 0, ci = 0;
                    for (int k = 2 * lo; k < 2 * hi; k++) { cr += z[2 * k] * d[k]; ci += z[2 * k + 1] * d[k]; }
                    m += cr * cr + ci * ci;
                }
                best2((float)(m / den), h2 * 336 + sf * 168 + n1, &b1, &bi, &b2);
            }
    }
    res->nid2 = bi / 336;
    res->subframe = (bi % 336) >= 168 ? 5 : 0;
    res->nid1 = bi % 168;
    res->ncellid = 3 * res->nid1 + res->nid2;
    res->metric = b1;
    res->ratio = b2 > 0 ? b1 / b2 : 1e9f;
    return 0;
}
