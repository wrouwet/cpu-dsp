/* DVB-S2 (EN 302 307-1 5.5) physical-layer synchronisation.
 *
 * PL header: 26 SOF symbols + 64 PLSC symbols, pi/2-BPSK:
 *   x(n) = a_n u_n, a_n = 1 - 2 y_n, u_n = (1+j)/sqrt2 (n even), (-1+j)/sqrt2 (n odd).
 * Differential products d(n) = x(n+1) conj(x(n)) = j (-1)^n a_n a_{n+1}
 * (times e^{j 2 pi f} under a CFO f in cycles/symbol: no CFO sensitivity
 * beyond that common rotation).
 *   SOF:  25 known terms, cS = sum_n k_n d(p + n), k_n = (-1)^n a_n a_{n+1}
 *   PLSC: pairs (26+2i, 27+2i) carry y_i and y_i ^ b7, so after the fixed
 *         scrambler a_{26+2i} a_{27+2i} = (1-2s_2i)(1-2s_2i+1)(1-2 b7):
 *         cP = sum_i k'_i d(p + 26 + 2i), known up to the sign (b7).
 * Both have the phase j e^{j 2 pi f}: metric max(|cS + cP|, |cS - cP|)^2
 * = |cS|^2 + |cP|^2 + 2 |Re cS conj(cP)|, normalised by 57 sum |d|^2 over
 * the taps (1.0 for a clean header).
 *
 * Fast path: d quantised to int8 (planar I and Q), correlated with SDOT
 * ("lanes are lags" with byte offsets: lane j of a load at n + s + k holds
 * d(n + s + 4j + k .. +3), so four loads s = 0..3 serve 16 lags per 4
 * taps). The PLSC taps have stride 2, so they run on the even/odd
 * decimated planes where they are contiguous: 7.5 SDOTs per lag in all. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "sync_internal.h"

static const uint32_t SOF = 0x18D2E82;                       /* 26 bits, MSB first */
static const uint64_t PLSC_SCR = 0x719D83C953422DFAull;      /* 64 bits, MSB first */

static int sof_bit(int n) { return (SOF >> (25 - n)) & 1; }
static int scr_bit(int k) { return (int)((PLSC_SCR >> (63 - k)) & 1); }

static void sof_coefs(int8_t *k25)
{
    for (int n = 0; n < 25; n++) {
        int a0 = 1 - 2 * sof_bit(n), a1 = 1 - 2 * sof_bit(n + 1);
        k25[n] = (int8_t)((n & 1 ? -1 : 1) * a0 * a1);
    }
}

static void plsc_coefs(int8_t *k32)
{
    for (int i = 0; i < 32; i++) k32[i] = (int8_t)((1 - 2 * scr_bit(2 * i)) * (1 - 2 * scr_bit(2 * i + 1)));
}

/* (32,6) code: y_j = b1 (j&1) ^ b2 (j>>1 &1) ^ ... ^ b5 (j>>4 &1) ^ b6 */
static int rm_bit(int b6bits, int j)
{
    int w = 0;   /* bit0 = b1 ... bit4 = b5 */
    for (int i = 0; i < 5; i++) w |= ((b6bits >> (5 - i)) & 1) << i;
    return (__builtin_popcount(w & j) + (b6bits & 1)) & 1;
}

void dsp_sync_dvbs2_header(int pls, float h[2 * 90])
{
    int b = (pls >> 1) & 0x3f, b7 = pls & 1;   /* b1..b6 = modcod (5) + type MSB */
    uint8_t y[90];
    for (int n = 0; n < 26; n++) y[n] = (uint8_t)sof_bit(n);
    for (int j = 0; j < 32; j++) {
        int c = rm_bit(b, j);
        y[26 + 2 * j] = (uint8_t)(c ^ scr_bit(2 * j));
        y[27 + 2 * j] = (uint8_t)(c ^ b7 ^ scr_bit(2 * j + 1));
    }
    const float r = 0.70710678f;
    for (int n = 0; n < 90; n++) {
        float a = (float)(1 - 2 * y[n]) * r;
        h[2 * n] = n & 1 ? -a : a;
        h[2 * n + 1] = a;
    }
}

/* ---- correlation kernels ------------------------------------------------ */

/* out[l] = sum_{t < 4G} c[t] v[l + t], for re and im planes, l < nlag. */
static void corr4_c(const int8_t *re, const int8_t *im, const int8_t *c, int G, long nlag,
                    int32_t *oR, int32_t *oI)
{
    for (long l = 0; l < nlag; l++) {
        int32_t a = 0, b = 0;
        for (int t = 0; t < 4 * G; t++) { a += c[t] * re[l + t]; b += c[t] * im[l + t]; }
        oR[l] = a;
        oI[l] = b;
    }
}

#ifdef SYNC_NEON
/* 16 lags per iteration; G <= 8 coefficient groups held in two registers. */
static void corr4_neon(const int8_t *re, const int8_t *im, const int8_t *c, int G, long nlag,
                       int32_t *oR, int32_t *oI)
{
    int8x16_t K0 = vld1q_s8(c), K1 = vld1q_s8(c + 16);
    for (long l = 0; l < nlag; l += 16) {
        int32x4x4_t aR, aI;
        for (int s = 0; s < 4; s++) aR.val[s] = aI.val[s] = vdupq_n_s32(0);
#define DV_STEP(g, K, lane)                                                         \
        if (G > g) {                                                                \
            for (int s = 0; s < 4; s++) {                                           \
                aR.val[s] = vdotq_laneq_s32(aR.val[s], vld1q_s8(re + l + 4 * g + s), K, lane); \
                aI.val[s] = vdotq_laneq_s32(aI.val[s], vld1q_s8(im + l + 4 * g + s), K, lane); \
            }                                                                       \
        }
        DV_STEP(0, K0, 0) DV_STEP(1, K0, 1) DV_STEP(2, K0, 2) DV_STEP(3, K0, 3)
        DV_STEP(4, K1, 0) DV_STEP(5, K1, 1) DV_STEP(6, K1, 2) DV_STEP(7, K1, 3)
#undef DV_STEP
        vst4q_s32(oR + l, aR);   /* lane j of acc s is lag l + 4j + s */
        vst4q_s32(oI + l, aI);
    }
}
#endif

static void corr4(const int8_t *re, const int8_t *im, const int8_t *c, int G, long nlag,
                  int32_t *oR, int32_t *oI)
{
#ifdef SYNC_NEON
    if (sync_impl() != DSP_SYNC_IMPL_GENERIC) { corr4_neon(re, im, c, G, nlag, oR, oI); return; }
#endif
    corr4_c(re, im, c, G, nlag, oR, oI);
}

static int8_t q8f(float v)
{
    long q = lrintf(v);
    return (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
}

/* keep the nbest strongest lags, >= 90 apart */
static void keep_best(struct dsp_sync_dvbs2_sof *best, int nbest, int *nb, long pos, float m)
{
    for (int i = 0; i < *nb; i++) {
        if (labs(best[i].pos - pos) < 90) {
            if (m <= best[i].metric) return;
            /* replace and re-sort */
            for (int j = i; j + 1 < *nb; j++) best[j] = best[j + 1];
            (*nb)--;
            break;
        }
    }
    int at = *nb;
    while (at > 0 && best[at - 1].metric < m) at--;
    if (at >= nbest) return;
    int last = *nb < nbest ? *nb : nbest - 1;
    for (int j = last; j > at; j--) best[j] = best[j - 1];
    best[at].pos = pos;
    best[at].metric = m;
    if (*nb < nbest) (*nb)++;
}

#define DV_CHUNK 4096

/* d(i) = -j x(i+1) conj(x(i)) quantised to int8 (planar), for i < nd;
 * zero beyond avail. */
static void diff_q8(const float *x, long nd, long avail, float g, int8_t *dr, int8_t *di)
{
    long i = 0;
#ifdef SYNC_NEON
    float32x4_t vg = vdupq_n_f32(g), vn = vdupq_n_f32(-g);
    for (; i + 16 <= nd && i + 16 <= avail; i += 16) {
        int16x8_t r16[2], i16[2];
        for (int h = 0; h < 2; h++) {
            int32x4_t rq[2], iq[2];
            for (int q = 0; q < 2; q++) {
                long k = i + 8 * h + 4 * q;
                float32x4x2_t a = vld2q_f32(x + 2 * k), b = vld2q_f32(x + 2 * k + 2);
                /* re = b.i a.r - b.r a.i ; im = -(b.r a.r + b.i a.i) */
                float32x4_t re = vfmsq_f32(vmulq_f32(b.val[1], a.val[0]), b.val[0], a.val[1]);
                float32x4_t im = vfmaq_f32(vmulq_f32(b.val[0], a.val[0]), b.val[1], a.val[1]);
                rq[q] = vcvtnq_s32_f32(vmulq_f32(re, vg));
                iq[q] = vcvtnq_s32_f32(vmulq_f32(im, vn));
            }
            r16[h] = vcombine_s16(vqmovn_s32(rq[0]), vqmovn_s32(rq[1]));
            i16[h] = vcombine_s16(vqmovn_s32(iq[0]), vqmovn_s32(iq[1]));
        }
        int8x16_t m127 = vdupq_n_s8(-127);
        vst1q_s8(dr + i, vmaxq_s8(vcombine_s8(vqmovn_s16(r16[0]), vqmovn_s16(r16[1])), m127));
        vst1q_s8(di + i, vmaxq_s8(vcombine_s8(vqmovn_s16(i16[0]), vqmovn_s16(i16[1])), m127));
    }
#endif
    for (; i < nd; i++) {
        if (i < avail) {
            const float *a = x + 2 * i, *b = a + 2;
            float r = b[0] * a[0] + b[1] * a[1], q = b[1] * a[0] - b[0] * a[1];
            dr[i] = q8f(q * g);
            di[i] = q8f(-r * g);
        } else dr[i] = di[i] = 0;
    }
}

long dsp_sync_dvbs2_frame_sync(const float *x, long n, float *metric,
                               struct dsp_sync_dvbs2_sof *best, int nbest)
{
    if (n < 90) return -1;
    long nl = n - 89;
    int8_t ks[32] = {0}, kp[32] = {0};
    sof_coefs(ks);
    plsc_coefs(kp);
    float P = dsp_sync_power_cf32(x, n);   /* |d| ~ P */
    float g = P > 0 ? 28.f / P : 1.f;
    long cap = DV_CHUNK + 96 + 32;
    int8_t *buf = malloc(4 * cap + 4 * (cap / 2 + 32));
    int32_t *acc = malloc(sizeof(int32_t) * 6 * (DV_CHUNK + 32));
    int32_t *E1 = malloc(sizeof(int32_t) * 2 * (cap + 4));
    float *mm = malloc(sizeof(float) * (DV_CHUNK + 16));
    if (!buf || !acc || !E1 || !mm) { free(buf); free(acc); free(E1); free(mm); return -1; }
    int32_t *E2 = E1 + cap + 4;
    int8_t *dr = buf, *di = buf + cap, *pr[2], *pi[2];
    pr[0] = buf + 2 * cap;
    pi[0] = pr[0] + cap / 2 + 32;
    pr[1] = pi[0] + cap / 2 + 32;
    pi[1] = pr[1] + cap / 2 + 32;
    long st = DV_CHUNK + 32;
    int32_t *SR = acc, *SI = acc + st, *PR = acc + 2 * st, *PI = acc + 3 * st, *QR = acc + 4 * st,
            *QI = acc + 5 * st;
    int nb = 0;
    for (long c0 = 0; c0 < nl; c0 += DV_CHUNK) {
        long cl = nl - c0 < DV_CHUNK ? nl - c0 : DV_CHUNK;
        long cl16 = (cl + 15) & ~15L;
        long nd = cl16 + 96;                 /* differential samples needed */
        diff_q8(x + 2 * c0, nd, n - 1 - c0, g, dr, di);
        memset(dr + nd, 0, 32);
        memset(di + nd, 0, 32);
        long i = 0;
#ifdef SYNC_NEON
        for (; i + 16 <= nd / 2; i += 16) {
            int8x16x2_t r = vld2q_s8(dr + 2 * i), q = vld2q_s8(di + 2 * i);
            vst1q_s8(pr[0] + i, r.val[0]); vst1q_s8(pr[1] + i, r.val[1]);
            vst1q_s8(pi[0] + i, q.val[0]); vst1q_s8(pi[1] + i, q.val[1]);
        }
#endif
        for (; i < nd / 2; i++) {
            pr[0][i] = dr[2 * i]; pi[0][i] = di[2 * i];
            pr[1][i] = dr[2 * i + 1]; pi[1][i] = di[2 * i + 1];
        }
        for (int p = 0; p < 2; p++) {
            memset(pr[p] + nd / 2, 0, 32);
            memset(pi[p] + nd / 2, 0, 32);
        }
        corr4(dr, di, ks, 7, cl16, SR, SI);
        /* plane p, plane lag t <-> lag 2t + p: taps at plane index t + 13 + i */
        long half = cl16 / 2;
        corr4(pr[0] + 13, pi[0] + 13, kp, 8, half, PR, PI);
        corr4(pr[1] + 13, pi[1] + 13, kp, 8, half, PR + half + 16, PI + half + 16);
        /* back to lag order: Q[2t] = even plane, Q[2t+1] = odd plane */
        for (i = 0; i < half; i++) {
            QR[2 * i] = PR[i]; QR[2 * i + 1] = PR[half + 16 + i];
            QI[2 * i] = PI[i]; QI[2 * i + 1] = PI[half + 16 + i];
        }
        /* energies: E1 prefix over all samples (SOF taps l..l+24),
         * E2[i] = sum of e at i, i-2, ... (PLSC taps l+26..l+88 step 2) */
        int32_t a1 = 0;
        E1[0] = 0;
        E2[0] = E2[1] = 0;
        for (i = 0; i < nd; i++) {
            int32_t e = dr[i] * dr[i] + di[i] * di[i];
            a1 += e;
            E1[i + 1] = a1;
            E2[i + 2] = E2[i] + e;   /* E2[k+2] = sum_{j <= k, j = k mod 2} e_j */
        }
        i = 0;
#ifdef SYNC_NEON
        for (; i + 4 <= cl; i += 4) {
            float32x4_t sr = vcvtq_f32_s32(vld1q_s32(SR + i)), si = vcvtq_f32_s32(vld1q_s32(SI + i));
            float32x4_t qr = vcvtq_f32_s32(vld1q_s32(QR + i)), qi = vcvtq_f32_s32(vld1q_s32(QI + i));
            float32x4_t m = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(sr, sr), si, si), qr, qr), qi, qi);
            float32x4_t c = vabsq_f32(vfmaq_f32(vmulq_f32(sr, qr), si, qi));
            m = vfmaq_n_f32(m, c, 2.f);
            int32x4_t es = vsubq_s32(vld1q_s32(E1 + i + 25), vld1q_s32(E1 + i));
            int32x4_t ep = vsubq_s32(vld1q_s32(E2 + i + 90), vld1q_s32(E2 + i + 26));
            float32x4_t e = vmulq_n_f32(vcvtq_f32_s32(vaddq_s32(es, ep)), 57.f);
            e = vmaxq_f32(e, vdupq_n_f32(1e-30f));
            float32x4_t r = vrecpeq_f32(e);
            r = vmulq_f32(r, vrecpsq_f32(e, r));
            r = vmulq_f32(r, vrecpsq_f32(e, r));
            vst1q_f32(mm + i, vmulq_f32(m, r));
        }
#endif
        for (; i < cl; i++) {
            float sr = (float)SR[i], si = (float)SI[i], qr = (float)QR[i], qi = (float)QI[i];
            float m = sr * sr + si * si + qr * qr + qi * qi + 2.f * fabsf(sr * qr + si * qi);
            float e = 57.f * (float)((E1[i + 25] - E1[i]) + (E2[i + 90] - E2[i + 26]));
            mm[i] = e > 0 ? m / e : 0.f;
        }
        if (metric) memcpy(metric + c0, mm, sizeof(float) * cl);
        if (best && nbest > 0) {
            float thr = nb < nbest ? -1.f : best[nb - 1].metric;
            i = 0;
#ifdef SYNC_NEON
            for (; i + 4 <= cl; i += 4) {
                if (!vmaxvq_u32(vcgtq_f32(vld1q_f32(mm + i), vdupq_n_f32(thr)))) continue;
                for (long j = i; j < i + 4; j++)
                    if (mm[j] > thr) {
                        keep_best(best, nbest, &nb, c0 + j, mm[j]);
                        thr = nb < nbest ? -1.f : best[nb - 1].metric;
                    }
            }
#endif
            for (; i < cl; i++)
                if (mm[i] > thr) {
                    keep_best(best, nbest, &nb, c0 + i, mm[i]);
                    thr = nb < nbest ? -1.f : best[nb - 1].metric;
                }
        }
    }
    free(buf);
    free(acc);
    free(E1);
    free(mm);
    for (int k = nb; k < nbest && best; k++) { best[k].pos = -1; best[k].metric = 0; }
    return nl;
}

long dsp_sync_dvbs2_frame_sync_ref(const float *x, long n, float *metric,
                                   struct dsp_sync_dvbs2_sof *best, int nbest)
{
    if (n < 90) return -1;
    long nl = n - 89;
    int8_t ks[25], kp[32];
    sof_coefs(ks);
    plsc_coefs(kp);
    int nb = 0;
    for (long l = 0; l < nl; l++) {
        double sr = 0, si = 0, qr = 0, qi = 0, e = 0;
        for (int t = 0; t < 89; t++) {
            const float *a = x + 2 * (l + t), *b = a + 2;
            double r = b[0] * a[0] + b[1] * a[1], q = b[1] * a[0] - b[0] * a[1];
            double vr = q, vi = -r;   /* times -j */
            if (t < 25) { sr += ks[t] * vr; si += ks[t] * vi; e += vr * vr + vi * vi; }
            else if (t >= 26 && !((t - 26) & 1)) {
                int i = (t - 26) / 2;
                qr += kp[i] * vr; qi += kp[i] * vi; e += vr * vr + vi * vi;
            }
        }
        double m = sr * sr + si * si + qr * qr + qi * qi + 2 * fabs(sr * qr + si * qi);
        float mm = e > 0 ? (float)(m / (57 * e)) : 0.f;
        if (metric) metric[l] = mm;
        if (best && nbest > 0 && (nb < nbest || mm > best[nb - 1].metric)) keep_best(best, nbest, &nb, l, mm);
    }
    for (int i = nb; i < nbest && best; i++) { best[i].pos = -1; best[i].metric = 0; }
    return nl;
}

/* ---- PLSC decoding and data-aided estimation ----------------------------- */

/* PLSC decoding without a phase reference:
 *   r(n) = h(n) conj(u_n) (pi/2-BPSK rotation removed), PLSC part descrambled.
 * For a CFO hypothesis f: rf(n) = r(n) e^{-j 2 pi f n}; the correlation with
 * codeword (w, b6, b7) over all 90 symbols is
 *   C = S_f + (-1)^b6 FHT32(v)[w],  v_i = rf(26+2i) + (1-2 b7) rf(27+2i),
 *   S_f = sum_{n<26} rf(n) a_n (SOF, known),
 * and the metric is |C|^2: no phase estimate is needed, and the SOF adds
 * coherently. f runs over a grid with step 0.003 cycles/symbol (< 0.45 rad
 * of phase error at the header ends): +-max_cfo around 0 when the caller
 * knows the residual CFO is bounded (after coarse correction), else +-0.03
 * around a coarse estimate from the 57 header differentials. Cost per grid
 * point: 90 complex rotations + 2 complex 32-point FHTs. */
static void hdr_r(const float *h, float *r)
{
    for (int n = 0; n < 90; n++) {
        float ur = n & 1 ? -0.70710678f : 0.70710678f, ui = 0.70710678f;
        float rr = h[2 * n] * ur + h[2 * n + 1] * ui, ri = h[2 * n + 1] * ur - h[2 * n] * ui;
        float sg = n >= 26 ? (float)(1 - 2 * scr_bit(n - 26)) : 1.f;
        r[2 * n] = rr * sg;
        r[2 * n + 1] = ri * sg;
    }
}

int dsp_sync_dvbs2_plsc_decode(const float *h, float max_cfo, struct dsp_sync_dvbs2_plsc *res)
{
    float r[180], ref[180], z[180];
    hdr_r(h, r);
    /* coarse CFO from the differentials: SOF terms and PLSC pairs (sign b7) */
    int8_t ks[25], kp[32];
    sof_coefs(ks);
    plsc_coefs(kp);
    double sr = 0, si = 0, qr = 0, qi = 0;
    for (int n = 0; n < 89; n++) {
        const float *a = h + 2 * n, *b = a + 2;
        double dr = b[0] * a[0] + b[1] * a[1], di = b[1] * a[0] - b[0] * a[1];
        double vr = di, vi = -dr;   /* times -j */
        if (n < 25) { sr += ks[n] * vr; si += ks[n] * vi; }
        else if (n >= 26 && !((n - 26) & 1)) { qr += kp[(n - 26) / 2] * vr; qi += kp[(n - 26) / 2] * vi; }
    }
    double cr = sr + qr, ci = si + qi, dr2 = sr - qr, di2 = si - qi;
    double f0 = (cr * cr + ci * ci >= dr2 * dr2 + di2 * di2 ? atan2(ci, cr) : atan2(di2, dr2)) / SYNC_2PI;
    int8_t as[26];
    for (int n = 0; n < 26; n++) as[n] = (int8_t)(1 - 2 * sof_bit(n));
    double best = -1, bestf = f0;
    int bw = 0, b7 = 0, neg = 0;
    double en = 0;
    for (int n = 0; n < 90; n++) en += (double)r[2 * n] * r[2 * n] + (double)r[2 * n + 1] * r[2 * n + 1];
    /* grid: +-max_cfo around 0 when the caller bounds the CFO, else +-0.03
     * around the coarse estimate */
    double fc = max_cfo > 0 ? 0 : f0, span = max_cfo > 0 ? max_cfo : 0.03;
    int K = (int)ceil(span / 0.003);
    for (int fi = -K; fi <= K; fi++) {
        double f = fc + 0.003 * fi;
        float rf[180];
        for (int n = 0; n < 90; n++) {
            double ang = -SYNC_2PI * f * (n - 45), c = cos(ang), s = sin(ang);
            rf[2 * n] = (float)(r[2 * n] * c - r[2 * n + 1] * s);
            rf[2 * n + 1] = (float)(r[2 * n] * s + r[2 * n + 1] * c);
        }
        float Sr = 0, Si = 0;
        for (int n = 0; n < 26; n++) { Sr += rf[2 * n] * as[n]; Si += rf[2 * n + 1] * as[n]; }
        for (int t = 0; t < 2; t++) {
            float v[64];
            for (int i = 0; i < 32; i++) {
                const float *p0 = rf + 2 * (26 + 2 * i), *p1 = p0 + 2;
                v[2 * i] = p0[0] + (t ? -p1[0] : p1[0]);
                v[2 * i + 1] = p0[1] + (t ? -p1[1] : p1[1]);
            }
            sync_fwht_cf32(v, 32);
            for (int w = 0; w < 32; w++)
                for (int sg = 0; sg < 2; sg++) {
                    float xr = Sr + (sg ? -v[2 * w] : v[2 * w]), xi = Si + (sg ? -v[2 * w + 1] : v[2 * w + 1]);
                    double m = (double)xr * xr + (double)xi * xi;
                    if (m > best) { best = m; bw = w; b7 = t; neg = sg; bestf = f; }
                }
        }
    }
    /* w: bit0 = b1 .. bit4 = b5; negated correlation: b6 = 1 */
    int b6bits = 0;
    for (int i = 0; i < 5; i++) b6bits |= ((bw >> i) & 1) << (5 - i);
    b6bits |= neg;
    int pls = (b6bits << 1) | b7;
    res->modcod = pls >> 2;
    res->type = pls & 3;
    res->metric = en > 0 ? (float)(best / (90.0 * en)) : 0.f;
    /* data-aided re-estimate on all 90 now-known symbols, around bestf */
    dsp_sync_dvbs2_header(pls, ref);
    for (int k = 0; k < 90; k++) {
        double ang = -SYNC_2PI * bestf * k, c = cos(ang), s = sin(ang);
        float zr = h[2 * k] * ref[2 * k] + h[2 * k + 1] * ref[2 * k + 1];
        float zi = h[2 * k + 1] * ref[2 * k] - h[2 * k] * ref[2 * k + 1];
        z[2 * k] = (float)(zr * c - zi * s);
        z[2 * k + 1] = (float)(zr * s + zi * c);
    }
    /* ML refinement: |sum z e^{-j2 pi f k}| on a fine grid + parabola */
    double P[7], bf = 0;
    for (int i = 0; i < 7; i++) {
        double f = 0.001 * (i - 3), ar = 0, ai = 0;
        for (int k = 0; k < 90; k++) {
            double a = -SYNC_2PI * f * (k - 44.5), c = cos(a), s = sin(a);
            ar += z[2 * k] * c - z[2 * k + 1] * s;
            ai += z[2 * k] * s + z[2 * k + 1] * c;
        }
        P[i] = ar * ar + ai * ai;
    }
    int im = 0;
    for (int i = 1; i < 7; i++) if (P[i] > P[im]) im = i;
    bf = 0.001 * (im - 3);
    if (im > 0 && im < 6) {
        double den = P[im - 1] - 2 * P[im] + P[im + 1];
        if (den < 0) bf += 0.001 * 0.5 * (P[im - 1] - P[im + 1]) / den;
    }
    double ar = 0, ai = 0;
    for (int k = 0; k < 90; k++) {
        double a = -SYNC_2PI * bf * k, c = cos(a), s = sin(a);
        ar += z[2 * k] * c - z[2 * k + 1] * s;
        ai += z[2 * k] * s + z[2 * k + 1] * c;
    }
    res->cfo = (float)(bestf + bf);
    res->phase = (float)atan2(ai, ar);
    return pls;
}

/* ---- PL scrambling ------------------------------------------------------- */

void dsp_sync_dvbs2_pl_scrambling(int n, int len, uint8_t *R)
{
    const int M = (1 << 18) - 1;
    uint8_t *x = malloc(M), *y = malloc(M);
    if (!x || !y) { free(x); free(y); return; }
    memset(x, 0, 18);
    x[0] = 1;
    memset(y, 1, 18);
    for (int i = 0; i + 18 < M; i++) {
        x[i + 18] = x[i + 7] ^ x[i];
        y[i + 18] = y[i + 10] ^ y[i + 7] ^ y[i + 5] ^ y[i];
    }
    for (int i = 0; i < len; i++) {
        int i2 = (i + 131072) % M;
        int z0 = x[(i + n) % M] ^ y[i], z1 = x[(i2 + n) % M] ^ y[i2];
        R[i] = (uint8_t)(2 * z1 + z0);
    }
    free(x);
    free(y);
}

/* ---- pilot-aided estimation --------------------------------------------- */

float dsp_sync_dvbs2_pilot_est(const float *x, long len, const uint8_t *R, float *phase,
                               int *npilot)
{
    int nb = 0;
    double prev = 0;
    double st = 0, sp = 0, stt = 0, stp = 0;
    for (long b = 1;; b++) {
        long off = b * 1440 + (b - 1) * 36;
        if (off + 36 > len) break;
        double zr = 0, zi = 0;
        for (int i = 0; i < 36; i++) {
            long k = off + i;
            /* pilot (1+j)/sqrt2 scrambled by j^R */
            static const float pr4[4] = {1, -1, -1, 1}, pi4[4] = {1, 1, -1, -1};
            float pr = pr4[R[k] & 3], pi = pi4[R[k] & 3];
            zr += x[2 * k] * pr + x[2 * k + 1] * pi;
            zi += x[2 * k + 1] * pr - x[2 * k] * pi;
        }
        double p = atan2(zi, zr);
        if (nb) { while (p - prev > SYNC_PI) p -= SYNC_2PI; while (p - prev < -SYNC_PI) p += SYNC_2PI; }
        prev = p;
        if (phase) phase[nb] = (float)p;
        double t = off + 17.5;
        st += t; sp += p; stt += t * t; stp += t * p;
        nb++;
    }
    if (npilot) *npilot = nb;
    if (nb < 2) return 0.f;
    double slope = (nb * stp - st * sp) / (nb * stt - st * st);
    return (float)(slope / SYNC_2PI);
}

/* ---- Gardner timing recovery --------------------------------------------- */

/* Interpolation control as in Rice, "Digital Communications: a discrete-time
 * approach", ch. 8: an NCO register eta decremented by w per input sample
 * underflows once per symbol; mu = eta / w is the fractional interval. At 2
 * samples per symbol the midpoint is one input sample earlier with the same
 * mu. TED e = Re{ y(k-1/2) conj(y(k-1) - y(k)) }, PI loop on w. */
void dsp_sync_gardner_init(struct dsp_sync_gardner *g, float bn, float zeta)
{
    memset(g, 0, sizeof *g);
    double th = bn / (zeta + 0.25 / zeta);
    double d = 1 + 2 * zeta * th + th * th;
    g->kp = (float)(4 * zeta * th / d);
    g->ki = (float)(4 * th * th / d);
    g->eta = 0.5f;
    g->w = 0.5f;
}

static inline void farrow(const float *h, float mu, float *o)
{
    /* cubic Lagrange between h[1] and h[2] from h[0..3] (cf32) */
    float c0 = -mu * (mu - 1) * (mu - 2) / 6, c1 = (mu + 1) * (mu - 1) * (mu - 2) / 2;
    float c2 = -(mu + 1) * mu * (mu - 2) / 2, c3 = (mu + 1) * mu * (mu - 1) / 6;
    o[0] = c0 * h[0] + c1 * h[2] + c2 * h[4] + c3 * h[6];
    o[1] = c0 * h[1] + c1 * h[3] + c2 * h[5] + c3 * h[7];
}

long dsp_sync_gardner_run(struct dsp_sync_gardner *g, const float *in, long n, float *out)
{
    long no = 0;
    for (long i = 0; i < n; i++) {
        memmove(g->hist, g->hist + 2, 8 * sizeof(float));
        g->hist[8] = in[2 * i];
        g->hist[9] = in[2 * i + 1];
        if (g->nh < 5) { g->nh++; continue; }
        float t = g->eta - g->w;
        if (t < 0) {
            float mu = g->eta / g->w;
            float ys[2], ym[2];
            farrow(g->hist + 2, mu, ys);   /* between samples 2 and 3 of 5 */
            farrow(g->hist, mu, ym);       /* half a symbol earlier */
            if (g->have_prev) {
                float e = ym[0] * (ys[0] - g->prev[0]) + ym[1] * (ys[1] - g->prev[1]);
                g->integ += g->ki * e;
                g->w = 0.5f * (1.f + g->integ + g->kp * e);
            }
            g->have_prev = 1;
            g->prev[0] = ys[0];
            g->prev[1] = ys[1];
            out[2 * no] = ys[0];
            out[2 * no + 1] = ys[1];
            no++;
            t += 1;
        }
        g->eta = t;
    }
    return no;
}

/* ---- Decision-directed PLL ----------------------------------------------- */

void dsp_sync_pll_init(struct dsp_sync_pll *p, int mod, float g1, float g2, float bn, float zeta)
{
    memset(p, 0, sizeof *p);
    p->mod = mod;
    p->g1 = g1 > 0 ? g1 : (mod == DSP_SYNC_16APSK ? 2.85f : 2.84f);
    p->g2 = g2 > 0 ? g2 : 5.27f;
    double th = bn / (zeta + 0.25 / zeta);
    double d = 1 + 2 * zeta * th + th * th;
    p->kp = (float)(4 * zeta * th / d);
    p->ki = (float)(4 * th * th / d);
}

/* nearest point: returns it in (dr, di) */
static void decide(const struct dsp_sync_pll *p, float yr, float yi, float *dr, float *di)
{
    float r = sqrtf(yr * yr + yi * yi), th = atan2f(yi, yr);
    (void)r;
    int M;
    float off, rad = 1;
    switch (p->mod) {
    case DSP_SYNC_QPSK: M = 4; off = (float)(SYNC_PI / 4); break;
    case DSP_SYNC_8PSK: M = 8; off = 0; break;
    case DSP_SYNC_16APSK: {
        float r1 = sqrtf(16.f / (4 + 12 * p->g1 * p->g1)), r2 = p->g1 * r1;
        if (r < 0.5f * (r1 + r2)) { M = 4; off = (float)(SYNC_PI / 4); rad = r1; }
        else { M = 12; off = (float)(SYNC_PI / 12); rad = r2; }
        break;
    }
    default: {
        float r1 = sqrtf(32.f / (4 + 12 * p->g1 * p->g1 + 16 * p->g2 * p->g2));
        float r2 = p->g1 * r1, r3 = p->g2 * r1;
        if (r < 0.5f * (r1 + r2)) { M = 4; off = (float)(SYNC_PI / 4); rad = r1; }
        else if (r < 0.5f * (r2 + r3)) { M = 12; off = (float)(SYNC_PI / 12); rad = r2; }
        else { M = 16; off = 0; rad = r3; }
    }
    }
    float step = (float)(SYNC_2PI / M);
    float k = rintf((th - off) / step);
    float a = off + k * step;
    *dr = rad * cosf(a);
    *di = rad * sinf(a);
}

void dsp_sync_pll_run(struct dsp_sync_pll *p, float *x, long n)
{
    for (long i = 0; i < n; i++) {
        float c = cosf(p->phase), s = sinf(p->phase);
        float yr = x[2 * i] * c + x[2 * i + 1] * s, yi = x[2 * i + 1] * c - x[2 * i] * s;
        x[2 * i] = yr;
        x[2 * i + 1] = yi;
        float dr, di;
        decide(p, yr, yi, &dr, &di);
        float e = (yi * dr - yr * di) / (dr * dr + di * di);   /* ~ phase error */
        p->freq += p->ki * e;
        p->phase += p->freq + p->kp * e;
        if (p->phase > SYNC_PI) p->phase -= (float)SYNC_2PI;
        if (p->phase < -SYNC_PI) p->phase += (float)SYNC_2PI;
    }
}
