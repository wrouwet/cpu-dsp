/* PSS search: three-hypothesis sliding correlation with energy
 * normalisation, peak picking and fine CFO.
 *
 * Two methods:
 *  DIRECT  input converted to int8 with one gain per call, correlated with
 *          SDOT (pss_kern.c): L/4 SDOTs per lag and hypothesis, cost
 *          independent of nseg.
 *  FFT     float overlap-save with an N = 4L FFT: one forward FFT per N-L+1
 *          lags plus 3 nseg (multiply + inverse FFT). Cheaper for long
 *          replicas when nseg is small.
 * AUTO picks by a cycle model calibrated with llvm-mca (see docs/design.md).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "sync_internal.h"

struct dsp_sync_pss {
    int rat, L, nseg, method, k0;
    double fs;
    float *rep;           /* float replicas cf32[3][L], unit energy */
    int8_t *rep8;         /* packed int8 replicas */
    double ep8[3];        /* replica energies (int8 units) */
    /* DIRECT scratch */
    int8_t *x8;
    long x8cap;
    float *mbuf;          /* [3][ms] */
    long ms;              /* mbuf row stride */
    float *ebuf;          /* window energies per lag [ms] */
    int32_t *esum;        /* prefix energies (int8 units: < 2^31 per chunk) */
    /* FFT */
    int N;                /* FFT size */
    float *P;             /* conj FFT of segment replicas, cf32[3][nseg][N] */
    float *fx, *fX, *fY, *fy;
    dsp_sync_fft_fn fft;
    void *fft_ctx;
};

#define PSS_CHUNK 2048   /* lags per DIRECT chunk */

static void gen_replica(int rat, int L, int k0, int nid2, float *td)
{
    /* td[t] = sum_n d(n) e^{j 2 pi k_n t / L}, then unit energy */
    float dl[2 * 127];
    int8_t dn[127];
    int nsc;
    if (rat == DSP_SYNC_NR) {
        dsp_sync_nr_pss_seq(nid2, dn);
        nsc = 127;
    } else {
        dsp_sync_lte_pss_seq(nid2, dl);
        nsc = 62;
    }
    double e = 0;
    for (int t = 0; t < L; t++) {
        double ar = 0, ai = 0;
        for (int n = 0; n < nsc; n++) {
            int k = rat == DSP_SYNC_NR ? k0 + n : (n < 31 ? n - 31 : n - 30);
            long ph = ((long)k * t) % L;
            if (ph < 0) ph += L;
            double a = SYNC_2PI * (double)ph / L, c = cos(a), s = sin(a);
            double dr = rat == DSP_SYNC_NR ? dn[n] : dl[2 * n], di = rat == DSP_SYNC_NR ? 0 : dl[2 * n + 1];
            ar += dr * c - di * s;
            ai += dr * s + di * c;
        }
        td[2 * t] = (float)ar;
        td[2 * t + 1] = (float)ai;
        e += ar * ar + ai * ai;
    }
    float g = (float)(1.0 / sqrt(e));
    for (int t = 0; t < 2 * L; t++) td[t] *= g;
}

static int8_t q8(float v)
{
    long q = lrintf(v);
    return (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
}

static void pack_replica(dsp_sync_pss *p, int h)
{
    const float *td = p->rep + 2 * h * p->L;
    float mx = 0;
    for (int t = 0; t < 2 * p->L; t++) mx = fmaxf(mx, fabsf(td[t]));
    float g = 127.f / mx;
    int G = p->L / 8;
    double e = 0;
    for (int gi = 0; gi < G; gi++) {
        int8_t *r = p->rep8 + (h * G + gi) * 32;
        for (int j = 0; j < 8; j++) {
            int8_t pr = q8(td[2 * (8 * gi + j)] * g), pi = q8(td[2 * (8 * gi + j) + 1] * g);
            r[2 * j] = pr;
            r[2 * j + 1] = pi;
            r[16 + 2 * j] = (int8_t)-pi;
            r[16 + 2 * j + 1] = pr;
            e += pr * pr + pi * pi;
        }
    }
    p->ep8[h] = e;
}

static void fft_replica(dsp_sync_pss *p, int h)
{
    if (!p->P) return;
    int N = p->N, L = p->L, ls = L / p->nseg;
    for (int s = 0; s < p->nseg; s++) {
        memset(p->fx, 0, sizeof(float) * 2 * N);
        memcpy(p->fx + 2 * s * ls, p->rep + 2 * (h * L + s * ls), sizeof(float) * 2 * ls);
        float *P = p->P + 2L * N * (h * p->nseg + s);
        p->fft(p->fft_ctx, N, 0, p->fx, P);
        for (int k = 0; k < N; k++) P[2 * k + 1] = -P[2 * k + 1];   /* conj */
    }
}

/* AUTO: measured with tools/mca_trace.py over a 20 ms search (A55 / A78
 * llvm-mca cycles, docs/design.md):
 *   nfft 128: DIRECT  5.7M / 2.8M   FFT 10.8M / 5.1M
 *   nfft 256: DIRECT 19.3M / 9.6M   FFT 21.9M / 10.4M
 *   nfft 512: DIRECT 71.5M / 35M    FFT 46.4M / 22.2M
 * DIRECT costs L/4 SDOTs per lag and hypothesis whatever nseg; the FFT
 * method costs one forward + 3 nseg inverse 4L-point FFTs per 3L+1 lags, so
 * it only wins for long replicas without segmentation. */
static int choose_method(int L, int nseg)
{
    return L >= 512 && nseg == 1 ? DSP_SYNC_PSS_FFT : DSP_SYNC_PSS_DIRECT;
}

dsp_sync_pss *dsp_sync_pss_new(const struct dsp_sync_pss_cfg *cfg)
{
    int L = cfg->nfft, nseg = cfg->nseg ? cfg->nseg : 1;
    if (L < 64 || L > 2048 || (L & (L - 1))) return NULL;
    if (nseg != 1 && nseg != 2 && nseg != 4 && nseg != 8) return NULL;
    if ((L / 8) % nseg) return NULL;
    if (cfg->rat != DSP_SYNC_NR && cfg->rat != DSP_SYNC_LTE) return NULL;
    dsp_sync_pss *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->rat = cfg->rat;
    p->L = L;
    p->nseg = nseg;
    p->fs = cfg->fs > 0 ? cfg->fs : 15000.0 * L;
    p->k0 = cfg->k0 == DSP_SYNC_K0_DEFAULT ? -64 : cfg->k0;
    p->method = cfg->method ? cfg->method : choose_method(L, nseg);
    p->fft = cfg->fft ? cfg->fft : dsp_sync_fft;
    p->fft_ctx = cfg->fft_ctx;
    p->rep = malloc(sizeof(float) * 2 * 3 * L);
    p->rep8 = malloc(3 * 4 * L + 64);   /* + over-read of the A55 kernel pipeline */
    p->x8cap = PSS_CHUNK + L + 16;
    p->x8 = malloc(2 * p->x8cap + 64);
    p->ms = 4L * L > PSS_CHUNK ? 4L * L : PSS_CHUNK;
    p->mbuf = malloc(sizeof(float) * 3 * p->ms);
    p->ebuf = malloc(sizeof(float) * p->ms);
    p->esum = malloc(sizeof(int32_t) * (PSS_CHUNK + L + 8) + sizeof(int16_t) * (PSS_CHUNK + L + 32));
    if (p->method == DSP_SYNC_PSS_FFT) {
        p->N = 4 * L;
        p->P = malloc(sizeof(float) * 2 * p->N * 3 * nseg);
        p->fx = malloc(sizeof(float) * 2 * p->N * 4);
        p->fX = p->fx + 2 * p->N;
        p->fY = p->fX + 2 * p->N;
        p->fy = p->fY + 2 * p->N;
    }
    if (!p->rep || !p->rep8 || !p->x8 || !p->mbuf || !p->ebuf || !p->esum ||
        (p->method == DSP_SYNC_PSS_FFT && (!p->P || !p->fx))) {
        dsp_sync_pss_free(p);
        return NULL;
    }
    for (int h = 0; h < 3; h++) {
        gen_replica(p->rat, L, p->k0, h, p->rep + 2 * h * L);
        pack_replica(p, h);
        fft_replica(p, h);
    }
    return p;
}

void dsp_sync_pss_free(dsp_sync_pss *p)
{
    if (!p) return;
    free(p->rep);
    free(p->rep8);
    free(p->x8);
    free(p->mbuf);
    free(p->ebuf);
    free(p->esum);
    free(p->P);
    free(p->fx);
    free(p);
}

int dsp_sync_pss_set_replica(dsp_sync_pss *p, int nid2, const float *td)
{
    if (!p || nid2 < 0 || nid2 > 2) return -1;
    double e = 0;
    for (int t = 0; t < 2 * p->L; t++) e += (double)td[t] * td[t];
    if (e <= 0) return -1;
    float g = (float)(1.0 / sqrt(e));
    for (int t = 0; t < 2 * p->L; t++) p->rep[2 * nid2 * p->L + t] = td[t] * g;
    pack_replica(p, nid2);
    fft_replica(p, nid2);
    return 0;
}

int dsp_sync_pss_method(const dsp_sync_pss *p) { return p->method; }

/* Gain so that the per-component rms becomes ~24 (clipping at 5.3 sigma). */
static float pss_gain(const int16_t *x, long n)
{
    double e = 0;
    long step = n > 65536 ? 4 : 1;   /* subsample long blocks: an estimate suffices */
    long cnt = 0;
    for (long i = 0; i < n; i += step) {
        double r = x[2 * i], q = x[2 * i + 1];
        e += r * r + q * q;
        cnt++;
    }
    double rms = sqrt(e / (2.0 * (cnt ? cnt : 1)));
    return rms > 0 ? (float)(24.0 / rms) : 1.f;
}

static void to_s8(const int16_t *x, long n, float g, int8_t *y)
{
    long i = 0;
#ifdef SYNC_NEON
    float32x4_t vg = vdupq_n_f32(g);
    for (; i + 8 <= n; i += 8) {
        int16x8_t a = vld1q_s16(x + 2 * i), b = vld1q_s16(x + 2 * i + 8);
        int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))), vg));
        int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a)), vg));
        int32x4_t b0 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))), vg));
        int32x4_t b1 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b)), vg));
        int16x8_t ha = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        int16x8_t hb = vcombine_s16(vqmovn_s32(b0), vqmovn_s32(b1));
        int8x16_t r = vcombine_s8(vqmovn_s16(ha), vqmovn_s16(hb));
        r = vmaxq_s8(r, vdupq_n_s8(-127));
        vst1q_s8(y + 2 * i, r);
    }
#endif
    for (; i < n; i++) {
        y[2 * i] = q8(x[2 * i] * g);
        y[2 * i + 1] = q8(x[2 * i + 1] * g);
    }
}

static void corr_kernel(const int8_t *x, const int8_t *rep, int L, int nseg, long nlag,
                        float *out, long ostride)
{
#ifdef SYNC_NEON
    enum dsp_sync_impl im = sync_impl();
    if (im == DSP_SYNC_IMPL_A55) { sync_pss_corr_s8_a55(x, rep, L, nseg, nlag, out, ostride); return; }
    if (im == DSP_SYNC_IMPL_A78) { sync_pss_corr_s8_neon(x, rep, L, nseg, nlag, out, ostride); return; }
#endif
    sync_pss_corr_s8_c(x, rep, L, nseg, nlag, out, ostride);
}

static void track(struct dsp_sync_pss_peak *b, int h, long pos, float m)
{
    if (m > b[h].metric) {
        b[h].metric = m;
        b[h].pos = pos;
    }
}

/* Normalised metric m_h(n) inv_h / E(n) for a block of cl lags, peak
 * tracking without divisions (m/E > best <=> m > best E for E > 0, four
 * lags per vector, winners redone in scalar); metric written only when
 * asked for (reciprocal estimate + two Newton steps). */
static void track_block(dsp_sync_pss *p, const float *E, long cl, const double *inv, float *metric, long nl,
                        long c0, struct dsp_sync_pss_peak *b)
{
    const float *m0 = p->mbuf, *m1 = m0 + p->ms, *m2 = m1 + p->ms;
    float fi0 = (float)inv[0], fi1 = (float)inv[1], fi2 = (float)inv[2];
    long i = 0;
#ifdef SYNC_NEON
    float32x4_t vb0 = vdupq_n_f32(b[0].metric), vb1 = vdupq_n_f32(b[1].metric), vb2 = vdupq_n_f32(b[2].metric);
    for (; i + 4 <= cl; i += 4) {
        float32x4_t e4 = vld1q_f32(E + i);
        float32x4_t a0 = vmulq_n_f32(vld1q_f32(m0 + i), fi0), a1 = vmulq_n_f32(vld1q_f32(m1 + i), fi1);
        float32x4_t a2 = vmulq_n_f32(vld1q_f32(m2 + i), fi2);
        if (metric) {
            float32x4_t Em = vmaxq_f32(e4, vdupq_n_f32(1e-30f)), r = vrecpeq_f32(Em);
            r = vmulq_f32(r, vrecpsq_f32(Em, r));
            r = vmulq_f32(r, vrecpsq_f32(Em, r));
            vst1q_f32(metric + i, vmulq_f32(a0, r));
            vst1q_f32(metric + nl + i, vmulq_f32(a1, r));
            vst1q_f32(metric + 2 * nl + i, vmulq_f32(a2, r));
        }
        uint32x4_t g = vorrq_u32(vorrq_u32(vcgtq_f32(a0, vmulq_f32(e4, vb0)), vcgtq_f32(a1, vmulq_f32(e4, vb1))),
                                 vcgtq_f32(a2, vmulq_f32(e4, vb2)));
        if (vmaxvq_u32(g)) {   /* rare: a new maximum somewhere in these 4 lags */
            for (long j = i; j < i + 4; j++) {
                if (E[j] <= 0) continue;
                track(b, 0, c0 + j, m0[j] * fi0 / E[j]);
                track(b, 1, c0 + j, m1[j] * fi1 / E[j]);
                track(b, 2, c0 + j, m2[j] * fi2 / E[j]);
            }
            vb0 = vdupq_n_f32(b[0].metric);
            vb1 = vdupq_n_f32(b[1].metric);
            vb2 = vdupq_n_f32(b[2].metric);
        }
    }
#endif
    for (; i < cl; i++) {
        float r = E[i] > 0 ? 1.f / E[i] : 0.f;
        float v0 = m0[i] * fi0 * r, v1 = m1[i] * fi1 * r, v2 = m2[i] * fi2 * r;
        if (metric) { metric[i] = v0; metric[nl + i] = v1; metric[2 * nl + i] = v2; }
        track(b, 0, c0 + i, v0);
        track(b, 1, c0 + i, v1);
        track(b, 2, c0 + i, v2);
    }
}

/* Energy normalisation and peak tracking for one chunk of cl lags.
 * E(n) = sum_{k<L} |x8(n+k)|^2 from int32 prefix sums (exact). The peak
 * search needs no division: m/E > best  <=>  m > best E (E > 0), tested
 * four lags at a time; lanes that win are redone in scalar. Normalised
 * metrics are written only when asked for (one reciprocal per lag). */
static void normalise(dsp_sync_pss *p, long cl, const double *inv, float *metric, long nl, long c0,
                      struct dsp_sync_pss_peak *b)
{
    int L = p->L;
    int32_t *P = p->esum;
    int16_t *e16 = (int16_t *)(P + PSS_CHUNK + L + 8);
    const int8_t *x = p->x8;
    long ne = cl + L - 1, i = 0;
#ifdef SYNC_NEON
    for (; i + 16 <= ne; i += 16) {   /* |x|^2 <= 2 * 127^2 fits int16 */
        int8x16x2_t v = vld2q_s8(x + 2 * i);
        int16x8_t lo = vmlal_s8(vmull_s8(vget_low_s8(v.val[0]), vget_low_s8(v.val[0])),
                                vget_low_s8(v.val[1]), vget_low_s8(v.val[1]));
        int16x8_t hi = vmlal_high_s8(vmull_high_s8(v.val[0], v.val[0]), v.val[1], v.val[1]);
        vst1q_s16(e16 + i, lo);
        vst1q_s16(e16 + i + 8, hi);
    }
#endif
    for (; i < ne; i++) e16[i] = (int16_t)(x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1]);
    int32_t acc = 0;
    P[0] = 0;
    i = 0;
#ifdef SYNC_NEON
    /* prefix sums 4 at a time: in-vector scan (two shifted adds) + carry */
    int32x4_t carry = vdupq_n_s32(0), z = vdupq_n_s32(0);
    for (; i + 4 <= ne; i += 4) {
        int32x4_t v = vmovl_s16(vld1_s16(e16 + i));
        v = vaddq_s32(v, vextq_s32(z, v, 3));
        v = vaddq_s32(v, vextq_s32(z, v, 2));
        v = vaddq_s32(v, carry);
        vst1q_s32(P + i + 1, v);
        carry = vdupq_laneq_s32(v, 3);
    }
    acc = vgetq_lane_s32(carry, 0);
#endif
    for (; i < ne; i++) {
        acc += e16[i];
        P[i + 1] = acc;
    }
    float *E = p->ebuf;
    i = 0;
#ifdef SYNC_NEON
    for (; i + 4 <= cl; i += 4)
        vst1q_f32(E + i, vcvtq_f32_s32(vsubq_s32(vld1q_s32(P + i + L), vld1q_s32(P + i))));
#endif
    for (; i < cl; i++) E[i] = (float)(P[i + L] - P[i]);
    track_block(p, E, cl, inv, metric, nl, c0, b);
}

static long correlate_direct(dsp_sync_pss *p, const int16_t *x, long n, float *metric,
                             struct dsp_sync_pss_peak *b)
{
    int L = p->L;
    long nl = n - L + 1;
    float g = pss_gain(x, n);
    double inv[3];
    for (int h = 0; h < 3; h++) inv[h] = p->nseg / p->ep8[h];
    for (long c0 = 0; c0 < nl; c0 += PSS_CHUNK) {
        long cl = nl - c0 < PSS_CHUNK ? nl - c0 : PSS_CHUNK;
        long cl8 = (cl + 7) & ~7L;
        long ns = cl8 + L + 8;           /* samples the kernel may read */
        long have = n - c0 < ns ? n - c0 : ns;
        to_s8(x + 2 * c0, have, g, p->x8);
        memset(p->x8 + 2 * have, 0, 2 * (ns - have) + 32);
        corr_kernel(p->x8, p->rep8, L, p->nseg, cl8, p->mbuf, p->ms);
        normalise(p, cl, inv, metric ? metric + c0 : NULL, nl, c0, b);
    }
    return nl;
}

static long correlate_fft(dsp_sync_pss *p, const int16_t *x, long n, float *metric,
                          struct dsp_sync_pss_peak *b)
{
    int L = p->L, N = p->N, ns = p->nseg;
    long nl = n - L + 1, step = N - L + 1;
    double es = 0;
    for (long i = 0; i < L - 1 && i < n; i++) es += (double)x[2 * i] * x[2 * i] + (double)x[2 * i + 1] * x[2 * i + 1];
    /* running window energy: E(n) = sum x[n..n+L) */
    long ein = L - 1, eout = 0;
    for (long b0 = 0; b0 < nl; b0 += step) {
        long cnt = n - b0 < N ? n - b0 : N;
        long i0 = 0;
#ifdef SYNC_NEON
        for (; i0 + 4 <= cnt; i0 += 4) {
            int16x8_t v = vld1q_s16(x + 2 * (b0 + i0));
            vst1q_f32(p->fx + 2 * i0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))));
            vst1q_f32(p->fx + 2 * i0 + 4, vcvtq_f32_s32(vmovl_high_s16(v)));
        }
#endif
        for (long i = i0; i < cnt; i++) {
            p->fx[2 * i] = x[2 * (b0 + i)];
            p->fx[2 * i + 1] = x[2 * (b0 + i) + 1];
        }
        for (long i = cnt; i < N; i++) p->fx[2 * i] = p->fx[2 * i + 1] = 0;
        p->fft(p->fft_ctx, N, 0, p->fx, p->fX);
        long nv = nl - b0 < step ? nl - b0 : step;
        for (int h = 0; h < 3; h++) {
            float *m = p->mbuf + h * p->ms;
            for (long i = 0; i < nv; i++) m[i] = 0;
            for (int s = 0; s < ns; s++) {
                const float *P = p->P + 2L * N * (h * ns + s);
                long k = 0;
#ifdef SYNC_NEON
                for (; k + 2 <= N; k += 2) {
                    float32x4_t a = vld1q_f32(p->fX + 2 * k), w = vld1q_f32(P + 2 * k);
                    float32x4_t r = vmulq_f32(a, vtrn1q_f32(w, w));
                    float32x4_t t = vmulq_f32(vtrn2q_f32(w, w), (float32x4_t){-1.f, 1.f, -1.f, 1.f});
                    vst1q_f32(p->fY + 2 * k, vfmaq_f32(r, vrev64q_f32(a), t));
                }
#endif
                for (; k < N; k++) {
                    float ar = p->fX[2 * k], ai = p->fX[2 * k + 1], wr = P[2 * k], wi = P[2 * k + 1];
                    p->fY[2 * k] = ar * wr - ai * wi;
                    p->fY[2 * k + 1] = ar * wi + ai * wr;
                }
                p->fft(p->fft_ctx, N, 1, p->fY, p->fy);
                long i = 0;
#ifdef SYNC_NEON
                for (; i + 4 <= nv; i += 4) {
                    float32x4x2_t v = vld2q_f32(p->fy + 2 * i);
                    vst1q_f32(m + i, vfmaq_f32(vfmaq_f32(vld1q_f32(m + i), v.val[0], v.val[0]), v.val[1], v.val[1]));
                }
#endif
                for (; i < nv; i++)
                    m[i] += p->fy[2 * i] * p->fy[2 * i] + p->fy[2 * i + 1] * p->fy[2 * i + 1];
            }
        }
        for (long i = 0; i < nv; i++) {   /* window energy for lag b0 + i (running, double) */
            while (ein < b0 + i + L) {
                es += (double)x[2 * ein] * x[2 * ein] + (double)x[2 * ein + 1] * x[2 * ein + 1];
                ein++;
            }
            while (eout < b0 + i) {
                es -= (double)x[2 * eout] * x[2 * eout] + (double)x[2 * eout + 1] * x[2 * eout + 1];
                eout++;
            }
            p->ebuf[i] = (float)es;
        }
        double inv[3];
        for (int h = 0; h < 3; h++) inv[h] = (double)ns / ((double)N * N);
        track_block(p, p->ebuf, nv, inv, metric ? metric + b0 : NULL, nl, b0, b);
    }
    return nl;
}

float dsp_sync_pss_cfo_cf32(const dsp_sync_pss *p, int nid2, const float *x)
{
    const float *r = p->rep + 2 * nid2 * p->L;
    int h = p->L / 2;
    double c[2][2] = {{0, 0}, {0, 0}};
    for (int k = 0; k < p->L; k++) {
        double xr = x[2 * k], xi = x[2 * k + 1], pr = r[2 * k], pi = r[2 * k + 1];
        c[k >= h][0] += xr * pr + xi * pi;
        c[k >= h][1] += xi * pr - xr * pi;
    }
    double re = c[1][0] * c[0][0] + c[1][1] * c[0][1], im = c[1][1] * c[0][0] - c[1][0] * c[0][1];
    return (float)(atan2(im, re) / (SYNC_2PI * h) * p->fs);
}

float dsp_sync_pss_cfo_cs16(const dsp_sync_pss *p, int nid2, const int16_t *x)
{
    float buf[2 * 2048];
    for (int k = 0; k < 2 * p->L; k++) buf[k] = x[k];
    return dsp_sync_pss_cfo_cf32(p, nid2, buf);
}

long dsp_sync_pss_correlate(dsp_sync_pss *p, const int16_t *x, long n, float *metric,
                            struct dsp_sync_pss_peak best[3])
{
    if (!p || n < p->L) return -1;
    struct dsp_sync_pss_peak b[3];
    for (int h = 0; h < 3; h++) {
        b[h].pos = 0;
        b[h].nid2 = h;
        b[h].metric = -1;
        b[h].cfo_hz = 0;
        b[h].snr_db = 0;
    }
    long nl = p->method == DSP_SYNC_PSS_FFT ? correlate_fft(p, x, n, metric, b)
                                            : correlate_direct(p, x, n, metric, b);
    for (int h = 0; h < 3; h++) {
        b[h].cfo_hz = dsp_sync_pss_cfo_cs16(p, h, x + 2 * b[h].pos);
        float m = b[h].metric < 0.999f ? b[h].metric : 0.999f;
        b[h].snr_db = m > 0 ? 10.f * log10f(m / (1 - m)) : -99.f;
    }
    if (best) memcpy(best, b, sizeof b);
    return nl;
}
