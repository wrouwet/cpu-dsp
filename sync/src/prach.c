/* PRACH preamble detection (TS 38.211 6.3.3, TS 36.211 5.7), unrestricted
 * sets.
 *
 * Per root u: Z(k) = sum_rep Y(k) conj(X_u(k)), zero-padded to nifft, one
 * inverse FFT gives the cyclic correlation c(tau) = sum_n r(n + tau)
 * conj(x_u(n)) interpolated by nifft / L. Preamble v (cyclic shift
 * C_v = v N_CS) with delay d peaks at tau = (d - C_v) mod L, so its window
 * is [L - C_v, L - C_v + N_CS) mod L. Antennas add their power delay
 * profiles; the noise floor is the PDP mean with detected peaks removed;
 * the threshold comes from the false-alarm target and the Gamma(nant)
 * statistics of a noise-only bin. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "sync_internal.h"

struct dsp_sync_prach {
    int L, ncs, nroots, npre, per_root, N;
    double scs;
    float pfa, thresh_cfg, thresh, noise;
    float *X;       /* conj X_u: cf32[nroots][L] */
    float *z, *c, *pdp;
    dsp_sync_fft_fn fft;
    void *fft_ctx;
    int nant_last;
};

dsp_sync_prach *dsp_sync_prach_new(const struct dsp_sync_prach_cfg *cfg)
{
    int L = cfg->L;
    if (L != 839 && L != 139 && L != 571 && L != 1151) return NULL;
    if (cfg->ncs < 0 || cfg->ncs > L || cfg->nroots < 1 || !cfg->u) return NULL;
    int per_root = cfg->ncs ? L / cfg->ncs : 1;
    int npre = cfg->npreambles > 0 ? cfg->npreambles : 64;
    if ((npre + per_root - 1) / per_root > cfg->nroots) return NULL;
    int N = cfg->nifft;
    if (!N) { N = 1; while (N < L) N *= 2; }
    if (N <= L || (N & (N - 1)) || N > 8192) return NULL;
    dsp_sync_prach *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->L = L;
    p->ncs = cfg->ncs;
    p->nroots = (npre + per_root - 1) / per_root;
    p->npre = npre;
    p->per_root = per_root;
    p->N = N;
    p->scs = cfg->scs > 0 ? cfg->scs : 1250.0;
    p->pfa = cfg->pfa > 0 ? cfg->pfa : 1e-3f;
    p->thresh_cfg = cfg->thresh;
    p->fft = cfg->fft ? cfg->fft : dsp_sync_fft;
    p->fft_ctx = cfg->fft_ctx;
    p->X = malloc(sizeof(float) * 2 * L * p->nroots);
    p->z = malloc(sizeof(float) * (2 * N + 2 * N + N));
    if (!p->X || !p->z) { dsp_sync_prach_free(p); return NULL; }
    p->c = p->z + 2 * N;
    p->pdp = p->c + 2 * N;
    for (int r = 0; r < p->nroots; r++) {
        float *X = p->X + 2L * L * r;
        if (cfg->zc_freq) memcpy(X, cfg->zc_freq + 2L * L * r, sizeof(float) * 2 * L);
        else dsp_sync_zc_dft(cfg->u[r], L, X);
        double e = 0;
        for (int k = 0; k < L; k++) e += (double)X[2 * k] * X[2 * k] + (double)X[2 * k + 1] * X[2 * k + 1];
        float g = (float)(1.0 / sqrt(e));
        for (int k = 0; k < L; k++) { X[2 * k] *= g; X[2 * k + 1] *= -g; }   /* conj, unit energy */
    }
    return p;
}

void dsp_sync_prach_free(dsp_sync_prach *p)
{
    if (!p) return;
    free(p->X);
    free(p->z);
    free(p);
}

/* P(Gamma(K, 1/K) > t) */
static double gamma_tail(int K, double t)
{
    double x = K * t, term = 1, sum = 1;
    for (int i = 1; i < K; i++) { term *= x / i; sum += term; }
    return exp(-x) * sum;
}

static float threshold(int K, double pfa, int nindep)
{
    double target = 1 - pow(1 - pfa, 1.0 / (nindep > 0 ? nindep : 1));
    double lo = 1, hi = 200;
    for (int it = 0; it < 60; it++) {
        double mid = 0.5 * (lo + hi);
        if (gamma_tail(K, mid) > target) lo = mid; else hi = mid;
    }
    return (float)hi;
}

int dsp_sync_nr_ta(float delay_s, int mu)
{
    double tc = 1.0 / (480e3 * 4096);
    return (int)lround(delay_s / (16.0 * 64.0 * tc / (1 << mu)));
}

float dsp_sync_prach_noise(const dsp_sync_prach *p) { return p->noise; }
float dsp_sync_prach_threshold(const dsp_sync_prach *p) { return p->thresh; }

static void corr_root(dsp_sync_prach *p, int r, const float *y, int nant, int nrep)
{
    int L = p->L, N = p->N;
    const float *X = p->X + 2L * L * r;
    memset(p->pdp, 0, sizeof(float) * N);
    for (int a = 0; a < nant; a++) {
        const float *ya = y + 2L * L * nrep * a;
        int k = 0;
#ifdef SYNC_NEON
        for (; k + 2 <= L; k += 2) {
            float32x4_t s = vld1q_f32(ya + 2 * k);
            for (int q = 1; q < nrep; q++) s = vaddq_f32(s, vld1q_f32(ya + 2L * L * q + 2 * k));
            float32x4_t w = vld1q_f32(X + 2 * k);
            float32x4_t t = vmulq_f32(vtrn2q_f32(w, w), (float32x4_t){-1.f, 1.f, -1.f, 1.f});
            vst1q_f32(p->z + 2 * k, vfmaq_f32(vmulq_f32(s, vtrn1q_f32(w, w)), vrev64q_f32(s), t));
        }
#endif
        for (; k < L; k++) {
            float sr = 0, si = 0;
            for (int q = 0; q < nrep; q++) { sr += ya[2L * L * q + 2 * k]; si += ya[2L * L * q + 2 * k + 1]; }
            float wr = X[2 * k], wi = X[2 * k + 1];
            p->z[2 * k] = sr * wr - si * wi;
            p->z[2 * k + 1] = sr * wi + si * wr;
        }
        memset(p->z + 2 * L, 0, sizeof(float) * 2 * (N - L));
        p->fft(p->fft_ctx, N, 1, p->z, p->c);
        int m = 0;
#ifdef SYNC_NEON
        for (; m + 4 <= N; m += 4) {
            float32x4x2_t v = vld2q_f32(p->c + 2 * m);
            float32x4_t e = vfmaq_f32(vmulq_f32(v.val[0], v.val[0]), v.val[1], v.val[1]);
            vst1q_f32(p->pdp + m, vaddq_f32(vld1q_f32(p->pdp + m), e));
        }
#endif
        for (; m < N; m++) p->pdp[m] += p->c[2 * m] * p->c[2 * m] + p->c[2 * m + 1] * p->c[2 * m + 1];
    }
}

int dsp_sync_prach_detect(dsp_sync_prach *p, const float *y, int nant, int nrep,
                          struct dsp_sync_prach_det *det, int max)
{
    if (!p || nant < 1 || nrep < 1) return -1;
    int L = p->L, N = p->N, ncs = p->ncs ? p->ncs : L;
    int K = nant;
    float th = p->thresh_cfg > 0 ? p->thresh_cfg : threshold(K, p->pfa, ncs);
    p->thresh = th;
    int nd = 0;
    double noise_acc = 0;
    for (int r = 0; r < p->nroots; r++) {
        corr_root(p, r, y, nant, nrep);
        /* noise floor: mean, then mean of the bins below the threshold */
        double s = 0;
        for (int m = 0; m < N; m++) s += p->pdp[m];
        double mean = s / N, lim = th * mean, s2 = 0;
        int c2 = 0;
        for (int m = 0; m < N; m++) if (p->pdp[m] < lim) { s2 += p->pdp[m]; c2++; }
        double noise = c2 ? s2 / c2 : mean;
        noise_acc += noise;
        for (int v = 0; v < p->per_root; v++) {
            int pre = r * p->per_root + v;
            if (pre >= p->npre) break;
            int cv = v * ncs;
            int st = (L - cv) % L;
            long b0 = (long)ceil((double)st * N / L), b1 = (long)ceil((double)(st + ncs) * N / L);
            float bv = -1;
            long bm = b0;
            for (long b = b0; b < b1; b++) {
                float e = p->pdp[b % N];
                if (e > bv) { bv = e; bm = b; }
            }
            float pn = (float)(bv / noise);
            if (pn < th) continue;
            /* parabolic interpolation */
            float em = p->pdp[(bm - 1 + N) % N], ep = p->pdp[(bm + 1) % N];
            float den = em - 2 * bv + ep, frac = den < 0 ? 0.5f * (em - ep) / den : 0.f;
            if (frac > 0.5f) frac = 0.5f;
            if (frac < -0.5f) frac = -0.5f;
            double tau = (bm + frac) * (double)L / N - st;
            if (tau < 0) tau += L;
            if (nd < max) {
                det[nd].preamble = pre;
                det[nd].delay = (float)tau;
                det[nd].delay_s = (float)(tau / (L * p->scs));
                det[nd].peak_to_noise = pn;
                det[nd].power = 10.f * log10f(pn);
            }
            nd++;
        }
    }
    p->noise = (float)(noise_acc / p->nroots);
    return nd < max ? nd : max;
}
