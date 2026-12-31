/* Frequency / timing estimation and the NCO mixer.
 *
 * CP correlation (van de Beek): gamma(m) = sum_{k<ncp} x[m+k] conj(x[m+k+N]).
 * With a CFO of eps subcarriers x[k+N] = x[k] e^{j 2 pi eps}, so
 * eps = -arg(gamma) / 2 pi. The products are formed with NEON, the sliding
 * sums are prefix sums in double (no drift over long blocks).
 *
 * NCO: the phase is a 64-bit integer (2^-64 turns), exact modulo 2^64. The
 * output phasor for sample b*B + 4g + k is seed_b,k * T[g]:
 *   seed_b,k = e^{j(phi_b + k w)}   (one sincos per block of B samples)
 *   T[g]     = e^{j 4 g w}           (table per call, double recursion)
 * so the error never accumulates beyond one block, and the hot loop is one
 * complex multiply for the phasor and one for the mix. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "sync_internal.h"

/* ---- CP correlation ----------------------------------------------------- */

static int cp_core(long n, int nfft, int ncp, int nsym, const float *pr, const float *pe,
                   struct dsp_sync_cp_est *est)
{
    /* pr: products cf32[np], pe: energies float[np], np = n - nfft */
    long np = n - nfft, nm = np - ncp + 1;
    if (nm <= 0) return -1;
    long Ls = nfft + ncp;
    long msearch = nsym > 1 ? (Ls < nm ? Ls : nm) : nm;
    double *cs = malloc(sizeof(double) * 3 * (np + 1));
    if (!cs) return -1;
    cs[0] = cs[1] = cs[2] = 0;
    for (long i = 0; i < np; i++) {
        cs[3 * (i + 1)] = cs[3 * i] + pr[2 * i];
        cs[3 * (i + 1) + 1] = cs[3 * i + 1] + pr[2 * i + 1];
        cs[3 * (i + 1) + 2] = cs[3 * i + 2] + pe[i];
    }
    double bm = -1, bgr = 0, bgi = 0;
    long bpos = 0;
    for (long m = 0; m < msearch; m++) {
        double gr = 0, gi = 0, e = 0;
        for (int s = 0; s < (nsym > 1 ? nsym : 1); s++) {
            long a = m + s * Ls, b = a + ncp;
            if (b > np) break;
            gr += cs[3 * b] - cs[3 * a];
            gi += cs[3 * b + 1] - cs[3 * a + 1];
            e += cs[3 * b + 2] - cs[3 * a + 2];
        }
        double mag = sqrt(gr * gr + gi * gi), met = e > 0 ? mag / e : 0;
        if (met > bm) { bm = met; bpos = m; bgr = gr; bgi = gi; }
    }
    free(cs);
    est->pos = bpos;
    est->metric = (float)bm;
    est->cfo = (float)(-atan2(bgi, bgr) / SYNC_2PI);
    return 0;
}

int dsp_sync_cp_cfo_cf32(const float *x, long n, int nfft, int ncp, int nsym,
                         struct dsp_sync_cp_est *est)
{
    long np = n - nfft;
    if (np <= ncp || ncp <= 0) return -1;
    float *pr = malloc(sizeof(float) * 3 * np);
    if (!pr) return -1;
    float *pe = pr + 2 * np;
    long i = 0;
#ifdef SYNC_NEON
    for (; i + 4 <= np; i += 4) {
        float32x4x2_t a = vld2q_f32(x + 2 * i), b = vld2q_f32(x + 2 * (i + nfft));
        float32x4x2_t r;
        r.val[0] = vfmaq_f32(vmulq_f32(a.val[0], b.val[0]), a.val[1], b.val[1]);
        r.val[1] = vfmsq_f32(vmulq_f32(a.val[1], b.val[0]), a.val[0], b.val[1]);
        vst2q_f32(pr + 2 * i, r);
        float32x4_t e = vfmaq_f32(vmulq_f32(a.val[0], a.val[0]), a.val[1], a.val[1]);
        e = vfmaq_f32(vfmaq_f32(e, b.val[0], b.val[0]), b.val[1], b.val[1]);
        vst1q_f32(pe + i, vmulq_n_f32(e, 0.5f));
    }
#endif
    for (; i < np; i++) {
        float ar = x[2 * i], ai = x[2 * i + 1], br = x[2 * (i + nfft)], bi = x[2 * (i + nfft) + 1];
        pr[2 * i] = ar * br + ai * bi;
        pr[2 * i + 1] = ai * br - ar * bi;
        pe[i] = 0.5f * (ar * ar + ai * ai + br * br + bi * bi);
    }
    int r = cp_core(n, nfft, ncp, nsym, pr, pe, est);
    free(pr);
    return r;
}

int dsp_sync_cp_cfo_cs16(const int16_t *x, long n, int nfft, int ncp, int nsym,
                         struct dsp_sync_cp_est *est)
{
    long np = n - nfft;
    if (np <= ncp || ncp <= 0) return -1;
    float *pr = malloc(sizeof(float) * 3 * np);
    if (!pr) return -1;
    float *pe = pr + 2 * np;
    long i = 0;
#ifdef SYNC_NEON
    for (; i + 4 <= np; i += 4) {
        int16x4x2_t a = vld2_s16(x + 2 * i), b = vld2_s16(x + 2 * (i + nfft));
        /* exact int32 products: |x|^2 terms <= 2^31 as a sum of two, keep separate */
        int32x4_t rr = vmlal_s16(vmull_s16(a.val[0], b.val[0]), a.val[1], b.val[1]);
        int32x4_t ri = vmlsl_s16(vmull_s16(a.val[1], b.val[0]), a.val[0], b.val[1]);
        float32x4x2_t r = {{vcvtq_f32_s32(rr), vcvtq_f32_s32(ri)}};
        vst2q_f32(pr + 2 * i, r);
        float32x4_t e = vcvtq_f32_s32(vmull_s16(a.val[0], a.val[0]));
        e = vaddq_f32(e, vcvtq_f32_s32(vmull_s16(a.val[1], a.val[1])));
        e = vaddq_f32(e, vcvtq_f32_s32(vmull_s16(b.val[0], b.val[0])));
        e = vaddq_f32(e, vcvtq_f32_s32(vmull_s16(b.val[1], b.val[1])));
        vst1q_f32(pe + i, vmulq_n_f32(e, 0.5f));
    }
#endif
    for (; i < np; i++) {
        float ar = x[2 * i], ai = x[2 * i + 1], br = x[2 * (i + nfft)], bi = x[2 * (i + nfft) + 1];
        pr[2 * i] = ar * br + ai * bi;
        pr[2 * i + 1] = ai * br - ar * bi;
        pe[i] = 0.5f * (ar * ar + ai * ai + br * br + bi * bi);
    }
    int r = cp_core(n, nfft, ncp, nsym, pr, pe, est);
    free(pr);
    return r;
}

/* ---- NCO ---------------------------------------------------------------- */

/* Wrap in integer arithmetic: adding one turn to a small negative
 * fraction in double can discard low bits or round all the way to 1. */
static uint64_t nco_word(double turns)
{
    double whole, frac = modf(turns, &whole);
    uint64_t word = (uint64_t)ldexp(fabs(frac), 64);
    return frac < 0 ? -word : word;
}

void dsp_sync_nco_init(struct dsp_sync_nco *o, double freq_hz, double fs, double phase_rad)
{
    o->step = nco_word(freq_hz / fs);
    o->phase = nco_word(phase_rad / SYNC_2PI);
}

#define NCO_B 256   /* samples per exactly seeded block */

static inline double turns(uint64_t p) { return ldexp((double)p, -64) * SYNC_2PI; }
static inline double sturns(uint64_t p) { return ldexp((double)(int64_t)p, -64) * SYNC_2PI; }

/* T[g] = e^{j 4 g w}, g < NCO_B/4, in double then float; lane offsets e^{j k w}. */
static void nco_tables(uint64_t step, int lanes, float *T, double *lane)
{
    double w = sturns(step);
    double tr = 1, ti = 0, sr = cos(lanes * w), si = sin(lanes * w);
    for (int g = 0; g < NCO_B / lanes; g++) {
        T[2 * g] = (float)tr;
        T[2 * g + 1] = (float)ti;
        double nr = tr * sr - ti * si;
        ti = tr * si + ti * sr;
        tr = nr;
        if ((g & 15) == 15) {   /* re-anchor against drift of the double recursion */
            double a = (g + 1) * lanes * w;
            tr = cos(a);
            ti = sin(a);
        }
    }
    for (int k = 0; k < lanes; k++) {
        lane[2 * k] = cos(k * w);
        lane[2 * k + 1] = sin(k * w);
    }
}

void dsp_sync_nco_mix_cf32(struct dsp_sync_nco *o, const float *x, float *y, long n)
{
    float T[2 * (NCO_B / 4)];
    double lane[8];
    nco_tables(o->step, 4, T, lane);
    long i = 0;
    while (i < n) {
        long bl = n - i < NCO_B ? n - i : NCO_B;
        double ph = turns(o->phase), c = cos(ph), s = sin(ph);
        float sr[4], si[4];
        for (int k = 0; k < 4; k++) {
            sr[k] = (float)(c * lane[2 * k] - s * lane[2 * k + 1]);
            si[k] = (float)(c * lane[2 * k + 1] + s * lane[2 * k]);
        }
        long j = 0;
#ifdef SYNC_NEON
        float32x4_t vsr = vld1q_f32(sr), vsi = vld1q_f32(si);
        /* 8 samples per iteration: two independent chains hide the FMA
         * latency on the in-order A55 */
        for (; j + 8 <= bl; j += 8) {
            float32x4_t t = vld1q_f32(T + 2 * (j / 4));   /* T[g], T[g+1] */
            float32x4x2_t a = vld2q_f32(x + 2 * (i + j)), b = vld2q_f32(x + 2 * (i + j) + 8), r, q;
            float32x4_t wr0 = vmulq_laneq_f32(vsr, t, 0), wi0 = vmulq_laneq_f32(vsi, t, 0);
            float32x4_t wr1 = vmulq_laneq_f32(vsr, t, 2), wi1 = vmulq_laneq_f32(vsi, t, 2);
            wr0 = vfmsq_laneq_f32(wr0, vsi, t, 1);
            wi0 = vfmaq_laneq_f32(wi0, vsr, t, 1);
            wr1 = vfmsq_laneq_f32(wr1, vsi, t, 3);
            wi1 = vfmaq_laneq_f32(wi1, vsr, t, 3);
            r.val[0] = vmulq_f32(a.val[0], wr0);
            r.val[1] = vmulq_f32(a.val[1], wr0);
            q.val[0] = vmulq_f32(b.val[0], wr1);
            q.val[1] = vmulq_f32(b.val[1], wr1);
            r.val[0] = vfmsq_f32(r.val[0], a.val[1], wi0);
            r.val[1] = vfmaq_f32(r.val[1], a.val[0], wi0);
            q.val[0] = vfmsq_f32(q.val[0], b.val[1], wi1);
            q.val[1] = vfmaq_f32(q.val[1], b.val[0], wi1);
            vst2q_f32(y + 2 * (i + j), r);
            vst2q_f32(y + 2 * (i + j) + 8, q);
        }
#endif
        for (; j < bl; j++) {
            int k = (int)(j & 3);
            float tr = T[2 * (j / 4)], ti = T[2 * (j / 4) + 1];
            float wr = sr[k] * tr - si[k] * ti, wi = si[k] * tr + sr[k] * ti;
            float ar = x[2 * (i + j)], ai = x[2 * (i + j) + 1];
            y[2 * (i + j)] = ar * wr - ai * wi;
            y[2 * (i + j) + 1] = ai * wr + ar * wi;
        }
        o->phase += o->step * (uint64_t)bl;
        i += bl;
    }
}

static inline int16_t sat16(float v)
{
    long q = lrintf(v);
    return (int16_t)(q > 32767 ? 32767 : q < -32768 ? -32768 : q);
}

void dsp_sync_nco_mix_cs16(struct dsp_sync_nco *o, const int16_t *x, int16_t *y, long n)
{
#ifdef SYNC_NEON
    /* Q15 phasors: 8 lanes; T[g] = e^{j 8 g w}. */
    float T[2 * (NCO_B / 8)];
    double lane[16];
    nco_tables(o->step, 8, T, lane);
    int16_t Tq[2 * (NCO_B / 8) + 2];
    for (int g = 0; g < NCO_B / 8; g++) {
        Tq[2 * g] = sat16(T[2 * g] * 32767.f);
        Tq[2 * g + 1] = sat16(T[2 * g + 1] * 32767.f);
    }
    Tq[2 * (NCO_B / 8)] = Tq[2 * (NCO_B / 8) + 1] = 0;
#else
    float T[2 * (NCO_B / 4)];
    double lane[8];
    nco_tables(o->step, 4, T, lane);
#endif
    long i = 0;
    while (i < n) {
        long bl = n - i < NCO_B ? n - i : NCO_B;
        double ph = turns(o->phase), c = cos(ph), s = sin(ph);
        long j = 0;
#ifdef SYNC_NEON
        int16_t sr[8], si[8];
        for (int k = 0; k < 8; k++) {
            sr[k] = sat16((float)((c * lane[2 * k] - s * lane[2 * k + 1]) * 32767.0));
            si[k] = sat16((float)((c * lane[2 * k + 1] + s * lane[2 * k]) * 32767.0));
        }
        int16x8_t vsr = vld1q_s16(sr), vsi = vld1q_s16(si);
        for (; j + 16 <= bl; j += 16) {   /* two independent chains (A55 latency) */
            int16x4_t t = vld1_s16(Tq + 2 * (j / 8));   /* T[g], T[g+1] */
            int16x8x2_t a = vld2q_s16(x + 2 * (i + j)), b = vld2q_s16(x + 2 * (i + j) + 16), r, q;
            int16x8_t wr0 = vqrdmulhq_lane_s16(vsr, t, 0), wi0 = vqrdmulhq_lane_s16(vsi, t, 0);
            int16x8_t wr1 = vqrdmulhq_lane_s16(vsr, t, 2), wi1 = vqrdmulhq_lane_s16(vsi, t, 2);
            wr0 = vqrdmlshq_lane_s16(wr0, vsi, t, 1);
            wi0 = vqrdmlahq_lane_s16(wi0, vsr, t, 1);
            wr1 = vqrdmlshq_lane_s16(wr1, vsi, t, 3);
            wi1 = vqrdmlahq_lane_s16(wi1, vsr, t, 3);
            r.val[0] = vqrdmulhq_s16(a.val[0], wr0);
            r.val[1] = vqrdmulhq_s16(a.val[1], wr0);
            q.val[0] = vqrdmulhq_s16(b.val[0], wr1);
            q.val[1] = vqrdmulhq_s16(b.val[1], wr1);
            r.val[0] = vqrdmlshq_s16(r.val[0], a.val[1], wi0);
            r.val[1] = vqrdmlahq_s16(r.val[1], a.val[0], wi0);
            q.val[0] = vqrdmlshq_s16(q.val[0], b.val[1], wi1);
            q.val[1] = vqrdmlahq_s16(q.val[1], b.val[0], wi1);
            vst2q_s16(y + 2 * (i + j), r);
            vst2q_s16(y + 2 * (i + j) + 16, q);
        }
        for (; j + 8 <= bl; j += 8) {
            int16x4_t t = vld1_s16(Tq + 2 * (j / 8));   /* lanes 0, 1 used */
            int16x8_t wr = vqrdmlshq_lane_s16(vqrdmulhq_lane_s16(vsr, t, 0), vsi, t, 1);
            int16x8_t wi = vqrdmlahq_lane_s16(vqrdmulhq_lane_s16(vsi, t, 0), vsr, t, 1);
            int16x8x2_t a = vld2q_s16(x + 2 * (i + j)), r;
            r.val[0] = vqrdmlshq_s16(vqrdmulhq_s16(a.val[0], wr), a.val[1], wi);
            r.val[1] = vqrdmlahq_s16(vqrdmulhq_s16(a.val[1], wr), a.val[0], wi);
            vst2q_s16(y + 2 * (i + j), r);
        }
        /* tail: exact float phasors */
        for (; j < bl; j++) {
            double a = ph + sturns(o->step) * (double)j;
            float wr = (float)cos(a), wi = (float)sin(a);
            float ar = x[2 * (i + j)], ai = x[2 * (i + j) + 1];
            y[2 * (i + j)] = sat16(ar * wr - ai * wi);
            y[2 * (i + j) + 1] = sat16(ai * wr + ar * wi);
        }
#else
        float sr[4], si[4];
        for (int k = 0; k < 4; k++) {
            sr[k] = (float)(c * lane[2 * k] - s * lane[2 * k + 1]);
            si[k] = (float)(c * lane[2 * k + 1] + s * lane[2 * k]);
        }
        for (; j < bl; j++) {
            int k = (int)(j & 3);
            float tr = T[2 * (j / 4)], ti = T[2 * (j / 4) + 1];
            float wr = sr[k] * tr - si[k] * ti, wi = si[k] * tr + sr[k] * ti;
            float ar = x[2 * (i + j)], ai = x[2 * (i + j) + 1];
            y[2 * (i + j)] = sat16(ar * wr - ai * wi);
            y[2 * (i + j) + 1] = sat16(ai * wr + ar * wi);
        }
#endif
        o->phase += o->step * (uint64_t)bl;
        i += bl;
    }
}

/* ---- Timing from the pilot phase slope ----------------------------------- */

/* Two stages: the lag-1 product sum gives an unambiguous coarse slope;
 * after removing it, the lag-D sum (D = n/8, at most 16) measures the
 * residual D times more precisely (its range, +-nfft/(2 spacing D),
 * covers the coarse error with margin above about -3 dB). */
static double lag_angle(const float *h, int n, int D)
{
    double ar = 0, ai = 0;
    for (int i = D; i < n; i++) {
        ar += (double)h[2 * i] * h[2 * (i - D)] + (double)h[2 * i + 1] * h[2 * (i - D) + 1];
        ai += (double)h[2 * i + 1] * h[2 * (i - D)] - (double)h[2 * i] * h[2 * (i - D) + 1];
    }
    return atan2(ai, ar);
}

float dsp_sync_delay_from_pilots(const float *y, const float *x, int n, int spacing, int nfft)
{
    if (n < 2) return 0.f;
    float hb[2 * 512], *h = n <= 512 ? hb : malloc(sizeof(float) * 2 * n);
    if (!h) return 0.f;
    for (int i = 0; i < n; i++) {
        float hr = y[2 * i], hi = y[2 * i + 1];
        if (x) {
            float xr = x[2 * i], xi = x[2 * i + 1];
            h[2 * i] = hr * xr + hi * xi;
            h[2 * i + 1] = hi * xr - hr * xi;
        } else {
            h[2 * i] = hr;
            h[2 * i + 1] = hi;
        }
    }
    double w1 = lag_angle(h, n, 1);   /* = -2 pi spacing tau / nfft */
    int D = n / 8 > 16 ? 16 : n / 8;
    double w = w1;
    if (D >= 2) {
        for (int i = 0; i < n; i++) {
            double a = -w1 * i, c = cos(a), s = sin(a);
            float r = (float)(h[2 * i] * c - h[2 * i + 1] * s), q = (float)(h[2 * i] * s + h[2 * i + 1] * c);
            h[2 * i] = r;
            h[2 * i + 1] = q;
        }
        w = w1 + lag_angle(h, n, D) / D;
    }
    if (h != hb) free(h);
    return (float)(-w * nfft / (SYNC_2PI * spacing));
}
