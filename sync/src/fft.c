/* A small internal FFT: Stockham autosort, radix 4 (one radix-2 stage when
 * log2 n is odd), out of place, unnormalised. It exists so that PRACH and
 * the PSS fast correlation work before fft/ plugs in through
 * dsp_sync_fft_fn; it is reasonably fast (NEON, two complex values per
 * vector) but not tuned like a dedicated FFT library.
 *
 * Twiddle tables (W_N^k, k < N, per power-of-two N) are built on first use
 * and published with a compare-and-swap, so concurrent first calls are
 * safe; a loser frees its copy. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "sync_internal.h"

#define FFT_MAXLOG 13

static float *fft_tw[FFT_MAXLOG + 1];   /* cf32[N]: W_N^k = e^{-j 2 pi k / N} */

static const float *twiddles(int lg)
{
    float *t = __atomic_load_n(&fft_tw[lg], __ATOMIC_ACQUIRE);
    if (t) return t;
    int n = 1 << lg;
    t = malloc(sizeof(float) * 2 * n);
    if (!t) abort();
    for (int k = 0; k < n; k++) {
        double a = -SYNC_2PI * k / n;
        t[2 * k] = (float)cos(a);
        t[2 * k + 1] = (float)sin(a);
    }
    float *expect = NULL;
    if (!__atomic_compare_exchange_n(&fft_tw[lg], &expect, t, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(t);
        return expect;
    }
    return t;
}

/* One radix-4 Stockham stage: length m sub-transforms, stride s, N = m s.
 * tw: W_N table; the stage twiddle W_m^p = W_N^{p s}. inv: conjugate. */
static void stage4_c(int m, int s, const float *x, float *y, const float *tw, int inv)
{
    int m4 = m / 4;
    float sg = inv ? -1.f : 1.f;
    for (int p = 0; p < m4; p++) {
        float w1r = tw[2 * (p * s)], w1i = sg * tw[2 * (p * s) + 1];
        float w2r = tw[2 * (2 * p * s)], w2i = sg * tw[2 * (2 * p * s) + 1];
        float w3r = tw[2 * (3 * p * s)], w3i = sg * tw[2 * (3 * p * s) + 1];
        for (int q = 0; q < s; q++) {
            const float *a = x + 2 * (q + s * p), *b = a + 2 * s * m4, *c = b + 2 * s * m4,
                        *d = c + 2 * s * m4;
            float apcr = a[0] + c[0], apci = a[1] + c[1], amcr = a[0] - c[0], amci = a[1] - c[1];
            float bpdr = b[0] + d[0], bpdi = b[1] + d[1], bmdr = b[0] - d[0], bmdi = b[1] - d[1];
            /* forward: -j (b - d); inverse: +j (b - d) */
            float jr = sg * bmdi, ji = -sg * bmdr;
            float *o = y + 2 * (q + s * 4 * p);
            o[0] = apcr + bpdr;
            o[1] = apci + bpdi;
            float r1 = amcr + jr, i1 = amci + ji, r2 = apcr - bpdr, i2 = apci - bpdi;
            float r3 = amcr - jr, i3 = amci - ji;
            o[2 * s] = r1 * w1r - i1 * w1i;
            o[2 * s + 1] = r1 * w1i + i1 * w1r;
            o[4 * s] = r2 * w2r - i2 * w2i;
            o[4 * s + 1] = r2 * w2i + i2 * w2r;
            o[6 * s] = r3 * w3r - i3 * w3i;
            o[6 * s + 1] = r3 * w3i + i3 * w3r;
        }
    }
}

__attribute__((unused)) static void stage2_c(int m, int s, const float *x, float *y, const float *tw, int inv)
{
    int m2 = m / 2;
    float sg = inv ? -1.f : 1.f;
    for (int p = 0; p < m2; p++) {
        float wr = tw[2 * (p * s)], wi = sg * tw[2 * (p * s) + 1];
        for (int q = 0; q < s; q++) {
            const float *a = x + 2 * (q + s * p), *b = a + 2 * s * m2;
            float *o = y + 2 * (q + s * 2 * p);
            float dr = a[0] - b[0], di = a[1] - b[1];
            o[0] = a[0] + b[0];
            o[1] = a[1] + b[1];
            o[2 * s] = dr * wr - di * wi;
            o[2 * s + 1] = dr * wi + di * wr;
        }
    }
}

#ifdef SYNC_NEON
/* (ar, ai) * (wr, wi) for two complex values, w given as wr = (wr,wr,..),
 * wis = (-wi, wi, ...). */
static inline float32x4_t cmul_ws(float32x4_t a, float32x4_t wr, float32x4_t wis)
{
    return vfmaq_f32(vmulq_f32(a, wr), vrev64q_f32(a), wis);
}

/* Radix-4 stage with s >= 2: two q per vector, twiddles constant over q. */
static void stage4_neon(int m, int s, const float *x, float *y, const float *tw, int inv)
{
    int m4 = m / 4;
    const float32x4_t sgn = {1.f, -1.f, 1.f, -1.f};
    /* -j t = (t.i, -t.r) = rev64(t) * (1, -1); +j t = rev64(t) * (-1, 1) */
    const float32x4_t jsg = inv ? vnegq_f32(sgn) : sgn;
    const float32x4_t wsg = inv ? sgn : vnegq_f32(sgn);   /* (-wi, wi) for conj or not */
    long st = 2L * s * m4;
    for (int p = 0; p < m4; p++) {
        float32x4_t w1r = vdupq_n_f32(tw[2 * (p * s)]), w1i = vmulq_n_f32(wsg, tw[2 * (p * s) + 1]);
        float32x4_t w2r = vdupq_n_f32(tw[2 * (2 * p * s)]),
                    w2i = vmulq_n_f32(wsg, tw[2 * (2 * p * s) + 1]);
        float32x4_t w3r = vdupq_n_f32(tw[2 * (3 * p * s)]),
                    w3i = vmulq_n_f32(wsg, tw[2 * (3 * p * s) + 1]);
        const float *xa = x + 2L * s * p;
        float *o = y + 2L * s * 4 * p;
        for (int q = 0; q < s; q += 2) {
            float32x4_t a = vld1q_f32(xa + 2 * q), b = vld1q_f32(xa + st + 2 * q);
            float32x4_t c = vld1q_f32(xa + 2 * st + 2 * q), d = vld1q_f32(xa + 3 * st + 2 * q);
            float32x4_t apc = vaddq_f32(a, c), amc = vsubq_f32(a, c);
            float32x4_t bpd = vaddq_f32(b, d), bmd = vsubq_f32(b, d);
            float32x4_t t = vrev64q_f32(bmd);
            float32x4_t o1 = vfmaq_f32(amc, t, jsg), o3 = vfmsq_f32(amc, t, jsg);
            vst1q_f32(o + 2 * q, vaddq_f32(apc, bpd));
            vst1q_f32(o + 2 * s + 2 * q, cmul_ws(o1, w1r, w1i));
            vst1q_f32(o + 4 * s + 2 * q, cmul_ws(vsubq_f32(apc, bpd), w2r, w2i));
            vst1q_f32(o + 6 * s + 2 * q, cmul_ws(o3, w3r, w3i));
        }
    }
}

/* First radix-4 stage (s = 1): two p per vector, per-lane twiddles,
 * outputs y[4p + i] interleaved with st4 on 64-bit lanes. */
static void stage4_neon_s1(int m, const float *x, float *y, const float *tw, int inv)
{
    int m4 = m / 4;
    const float32x4_t sgn = {1.f, -1.f, 1.f, -1.f};
    const float32x4_t jsg = inv ? vnegq_f32(sgn) : sgn;
    const float32x4_t wsg = inv ? sgn : vnegq_f32(sgn);
    for (int p = 0; p < m4; p += 2) {
        float32x4_t a = vld1q_f32(x + 2 * p), b = vld1q_f32(x + 2 * (p + m4));
        float32x4_t c = vld1q_f32(x + 2 * (p + 2 * m4)), d = vld1q_f32(x + 2 * (p + 3 * m4));
        float32x4_t w1 = vld1q_f32(tw + 2 * p);
        float32x4_t w2 = vcombine_f32(vld1_f32(tw + 4 * p), vld1_f32(tw + 4 * p + 4));
        float32x4_t w3 = vcombine_f32(vld1_f32(tw + 6 * p), vld1_f32(tw + 6 * p + 6));
        float32x4_t apc = vaddq_f32(a, c), amc = vsubq_f32(a, c);
        float32x4_t bpd = vaddq_f32(b, d), bmd = vsubq_f32(b, d);
        float32x4_t t = vrev64q_f32(bmd);
        float32x4_t o1 = vfmaq_f32(amc, t, jsg), o3 = vfmsq_f32(amc, t, jsg);
        float64x2x4_t r;
        r.val[0] = vreinterpretq_f64_f32(vaddq_f32(apc, bpd));
        r.val[1] = vreinterpretq_f64_f32(
            cmul_ws(o1, vtrn1q_f32(w1, w1), vmulq_f32(vtrn2q_f32(w1, w1), wsg)));
        r.val[2] = vreinterpretq_f64_f32(
            cmul_ws(vsubq_f32(apc, bpd), vtrn1q_f32(w2, w2), vmulq_f32(vtrn2q_f32(w2, w2), wsg)));
        r.val[3] = vreinterpretq_f64_f32(
            cmul_ws(o3, vtrn1q_f32(w3, w3), vmulq_f32(vtrn2q_f32(w3, w3), wsg)));
        vst4q_f64((double *)(y + 8 * p), r);
    }
}
#endif

void sync_fft(int n, int inverse, const float *in, float *out)
{
    int lg = sync_ilog2((unsigned)n);
    if (n == 1) { out[0] = in[0]; out[1] = in[1]; return; }
    const float *tw = twiddles(lg);
    float *buf = NULL, stackbuf[2 * 1024];
    float *tmp = n <= 1024 ? stackbuf : (buf = malloc(sizeof(float) * 2 * n));
    /* Stage count parity decides where the first stage writes so that the
     * last one lands in out. */
    int nst = (lg / 2) + (lg & 1);
    const float *src = in;
    float *dst = (nst & 1) ? out : tmp;
    int m = n, s = 1;
    /* radix-4 stages; when log2 n is odd the radix-2 stage comes last
     * (m = 2, twiddle 1: plain butterflies, vectorised over q) */
    while (m >= 4) {
#ifdef SYNC_NEON
        if (s >= 2) stage4_neon(m, s, src, dst, tw, inverse);
        else if (m >= 8) stage4_neon_s1(m, src, dst, tw, inverse);
        else stage4_c(m, s, src, dst, tw, inverse);
#else
        stage4_c(m, s, src, dst, tw, inverse);
#endif
        m /= 4; s *= 4;
        src = dst; dst = (dst == out) ? tmp : out;
    }
    if (m == 2) {
        int q = 0;
#ifdef SYNC_NEON
        for (; q + 2 <= s; q += 2) {
            float32x4_t a = vld1q_f32(src + 2 * q), b = vld1q_f32(src + 2 * (q + s));
            vst1q_f32(dst + 2 * q, vaddq_f32(a, b));
            vst1q_f32(dst + 2 * (q + s), vsubq_f32(a, b));
        }
#endif
        for (; q < s; q++) {
            float ar = src[2 * q], ai = src[2 * q + 1], br = src[2 * (q + s)], bi = src[2 * (q + s) + 1];
            dst[2 * q] = ar + br; dst[2 * q + 1] = ai + bi;
            dst[2 * (q + s)] = ar - br; dst[2 * (q + s) + 1] = ai - bi;
        }
    }
    free(buf);
}

void dsp_sync_fft(void *ctx, int n, int inverse, const float *in, float *out)
{
    (void)ctx;
    sync_fft(n, inverse, in, out);
}
