/* Channel estimation helpers: least squares at pilots (generic, NR DMRS
 * with CDM despreading), frequency interpolation (linear, Wiener), time
 * interpolation weights, noise variance and covariance estimation. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/eq.h"
#include "eq_vec.h"
#include "eq_internal.h"

void dsp_eq_ls(int n, const dsp_cf32_t *y_, const dsp_cf32_t *ref_, float scale, dsp_cf32_t *out_)
{
    const float *y = (const float *)y_, *ref = (const float *)ref_;
    float *out = (float *)out_;
    int i = 0;
    const vf s = vf_dup(scale);
    for (; i + 8 <= n; i += 8) {   /* two independent vectors per step */
        vf yr[2], yi[2], rr[2], ri[2], o_r[2], o_i[2];
        for (int u = 0; u < 2; u++) {
            vf_ld2(y + 2 * (i + 4 * u), &yr[u], &yi[u]);
            vf_ld2(ref + 2 * (i + 4 * u), &rr[u], &ri[u]);
        }
        for (int u = 0; u < 2; u++) {
            rr[u] = vf_mul(rr[u], s);
            ri[u] = vf_mul(ri[u], s);
            /* y * conj(r) */
            o_r[u] = vf_fma(vf_mul(yr[u], rr[u]), yi[u], ri[u]);
            o_i[u] = vf_fms(vf_mul(yi[u], rr[u]), yr[u], ri[u]);
        }
        for (int u = 0; u < 2; u++)
            vf_st2(out + 2 * (i + 4 * u), o_r[u], o_i[u]);
    }
    for (; i + 4 <= n; i += 4) {
        vf yr, yi, rr, ri;
        vf_ld2(y + 2 * i, &yr, &yi);
        vf_ld2(ref + 2 * i, &rr, &ri);
        rr = vf_mul(rr, s);
        ri = vf_mul(ri, s);
        vf o_r = vf_fma(vf_mul(yr, rr), yi, ri);
        vf o_i = vf_fms(vf_mul(yi, rr), yr, ri);
        vf_st2(out + 2 * i, o_r, o_i);
    }
    for (; i < n; i++) {
        float yr = y[2 * i], yi = y[2 * i + 1];
        float rr = ref[2 * i] * scale, ri = ref[2 * i + 1] * scale;
        out[2 * i] = yr * rr + yi * ri;
        out[2 * i + 1] = yi * rr - yr * ri;
    }
}

int dsp_eq_dmrs_ls(int n_pilot, const dsp_cf32_t *y0, const dsp_cf32_t *y1,
                   const dsp_cf32_t *ref0, const dsp_cf32_t *ref1, float scale,
                   int port_wf, int port_wt, int cdm, dsp_cf32_t *out_)
{
    /* LS of each symbol into out (n_pilot of room needed), combined in
     * place: the TD-OCC first, then the FD-OCC. */
    dsp_cf32_t tmp[64];
    float *out = (float *)out_;
    float s = y1 ? 0.5f * scale : scale;
    dsp_eq_ls(n_pilot, y0, ref0, s, out_);
    if (y1) {
        float wt = port_wt < 0 ? -1.0f : 1.0f;
        if (!ref1)
            ref1 = ref0;
        for (int c = 0; c < n_pilot; c += 64) {
            int m = n_pilot - c < 64 ? n_pilot - c : 64;
            dsp_eq_ls(m, y1 + c, ref1 + c, s * wt, tmp);
            for (int i = 0; i < m; i++) {
                out[2 * (c + i)] += tmp[i].re;
                out[2 * (c + i) + 1] += tmp[i].im;
            }
        }
    }
    float wf = port_wf < 0 ? -1.0f : 1.0f;
    if (!cdm) {
        if (wf < 0)
            for (int i = 1; i < n_pilot; i += 2) {
                out[2 * i] = -out[2 * i];
                out[2 * i + 1] = -out[2 * i + 1];
            }
        return n_pilot;
    }
    int m = n_pilot / 2;
    for (int i = 0; i < m; i++) {
        out[2 * i] = 0.5f * (out[4 * i] + wf * out[4 * i + 2]);
        out[2 * i + 1] = 0.5f * (out[4 * i + 1] + wf * out[4 * i + 3]);
    }
    return m;
}

/* one output of the linear interpolator (edges included) */
static inline void interp_one(int n_est, const float *est, int p0_half, int step_half, float inv,
                              int k, float *out)
{
    int d = 2 * k - p0_half;
    int i = d >= 0 ? d / step_half : -1;
    if (i < 0)
        i = 0;
    if (i > n_est - 2)
        i = n_est - 2;
    float t = (d - i * step_half) * inv;
    if (t < -0.5f)
        t = -0.5f;
    if (t > 1.5f)
        t = 1.5f;
    const float *e = est + 2 * i;
    out[2 * k] = e[0] + t * (e[2] - e[0]);
    out[2 * k + 1] = e[1] + t * (e[3] - e[1]);
}

#if EQ_NEON
/* Pilot intervals 0.. of the interior: P outputs each, two per FMA.
 * Returns the first interval not done. */
static inline __attribute__((always_inline)) int
interp_interior(const float *est, float *out, int kb0, int n_est, int n_sc, const int P,
                const float32x4_t *W)
{
    int i = 0;
    for (; i + 4 < n_est && kb0 + (i + 4) * P <= n_sc; i += 4) {   /* 4 independent intervals */
        float32x4_t E[4], D[4];
        for (int u = 0; u < 4; u++) {
            float32x2_t a = vld1_f32(est + 2 * (i + u)), b = vld1_f32(est + 2 * (i + u) + 2);
            float32x2_t d = vsub_f32(b, a);
            E[u] = vcombine_f32(a, a);
            D[u] = vcombine_f32(d, d);
        }
        for (int u = 0; u < 4; u++) {
            float *o = out + 2 * (kb0 + (i + u) * P);
            int j = 0;
            for (; j + 2 <= P; j += 2)
                vst1q_f32(o + 2 * j, vfmaq_f32(E[u], D[u], W[j / 2]));
            if (j < P)
                vst1_f32(o + 2 * j, vget_low_f32(vfmaq_f32(E[u], D[u], W[j / 2])));
        }
    }
    for (; i < n_est - 1 && kb0 + (i + 1) * P <= n_sc; i++) {
        float32x2_t a = vld1_f32(est + 2 * i), b = vld1_f32(est + 2 * i + 2);
        float32x4_t E = vcombine_f32(a, a), D = vcombine_f32(vsub_f32(b, a), vsub_f32(b, a));
        float *o = out + 2 * (kb0 + i * P);
        int j = 0;
        for (; j + 2 <= P; j += 2)
            vst1q_f32(o + 2 * j, vfmaq_f32(E, D, W[j / 2]));
        if (j < P)
            vst1_f32(o + 2 * j, vget_low_f32(vfmaq_f32(E, D, W[j / 2])));
    }
    return i;
}
#endif

void dsp_eq_interp_freq(int n_est, const dsp_cf32_t *est_, int p0_half, int step_half,
                        int n_sc, dsp_cf32_t *out_)
{
    const float *est = (const float *)est_;
    float *out = (float *)out_;
    if (n_est <= 1) {
        for (int k = 0; k < n_sc; k++) {
            out[2 * k] = n_est ? est[0] : 0;
            out[2 * k + 1] = n_est ? est[1] : 0;
        }
        return;
    }
    const float inv = 1.0f / step_half;
    int k = 0;
#if EQ_NEON
    /* Interior: with an even step the P = step/2 outputs of every pilot
     * interval i share the weights w_j; out = e_i + w_j (e_{i+1} - e_i),
     * two outputs (one q register) per FMA. */
    if (step_half % 2 == 0 && step_half <= 32 && p0_half >= 0) {
        const int P = step_half / 2, kb0 = (p0_half + 1) / 2;
        float32x4_t W[8];
        for (int j = 0; j < P; j += 2) {
            float w0 = (2 * (kb0 + j) - p0_half) * inv, w1 = (2 * (kb0 + j + 1) - p0_half) * inv;
            float t[4] = {w0, w0, w1, w1};
            W[j / 2] = vld1q_f32(t);
        }
        for (; k < kb0 && k < n_sc; k++)
            interp_one(n_est, est, p0_half, step_half, inv, k, out);
        int i;
        switch (P) {   /* constant periods unroll fully: 2 (step 2 sc), 4, 6 */
        case 2: i = interp_interior(est, out, kb0, n_est, n_sc, 2, W); break;
        case 4: i = interp_interior(est, out, kb0, n_est, n_sc, 4, W); break;
        case 6: i = interp_interior(est, out, kb0, n_est, n_sc, 6, W); break;
        default: i = interp_interior(est, out, kb0, n_est, n_sc, P, W); break;
        }
        k = kb0 + i * P;
        if (k < 0)
            k = 0;
    }
#endif
    for (; k < n_sc; k++)
        interp_one(n_est, est, p0_half, step_half, inv, k, out);
}

/* ---- Wiener interpolation ----------------------------------------------- */

struct dsp_eq_fi {
    int n_est, n_sc, taps;
    int *start;      /* first pilot of each output's window */
    float *w;        /* taps cf32 weights per output */
};

/* Frequency correlation of a uniform delay profile on [0, tau) (tau in
 * units of the OFDM symbol length) at a distance of dk subcarriers. */
static void corr(double dk, double tau, double *re, double *im)
{
    double x = 2 * M_PI * dk * tau;
    if (fabs(x) < 1e-9) {
        *re = 1;
        *im = 0;
        return;
    }
    /* (1 - e^{-jx}) / (jx) */
    *re = sin(x) / x;
    *im = (cos(x) - 1) / x;
}

/* Solve the complex system A w = b (n <= 16), Gaussian elimination with
 * partial pivoting, in place. */
static void csolve(int n, double *ar, double *ai, double *br, double *bi)
{
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++)
            if (hypot(ar[r * n + c], ai[r * n + c]) > hypot(ar[p * n + c], ai[p * n + c]))
                p = r;
        if (p != c) {
            for (int k = 0; k < n; k++) {
                double t = ar[c * n + k]; ar[c * n + k] = ar[p * n + k]; ar[p * n + k] = t;
                t = ai[c * n + k]; ai[c * n + k] = ai[p * n + k]; ai[p * n + k] = t;
            }
            double t = br[c]; br[c] = br[p]; br[p] = t;
            t = bi[c]; bi[c] = bi[p]; bi[p] = t;
        }
        double dr = ar[c * n + c], di = ai[c * n + c], m2 = dr * dr + di * di;
        for (int r = c + 1; r < n; r++) {
            double xr = ar[r * n + c], xi = ai[r * n + c];
            double fr = (xr * dr + xi * di) / m2, fi = (xi * dr - xr * di) / m2;
            for (int k = c; k < n; k++) {
                ar[r * n + k] -= fr * ar[c * n + k] - fi * ai[c * n + k];
                ai[r * n + k] -= fr * ai[c * n + k] + fi * ar[c * n + k];
            }
            br[r] -= fr * br[c] - fi * bi[c];
            bi[r] -= fr * bi[c] + fi * br[c];
        }
    }
    for (int c = n - 1; c >= 0; c--) {
        double sr = br[c], si = bi[c];
        for (int k = c + 1; k < n; k++) {
            sr -= ar[c * n + k] * br[k] - ai[c * n + k] * bi[k];
            si -= ar[c * n + k] * bi[k] + ai[c * n + k] * br[k];
        }
        double dr = ar[c * n + c], di = ai[c * n + c], m2 = dr * dr + di * di;
        br[c] = (sr * dr + si * di) / m2;
        bi[c] = (si * dr - sr * di) / m2;
    }
}

struct dsp_eq_fi *dsp_eq_fi_new(int n_est, int p0_half, int step_half, int n_sc,
                                int taps, float tau_max, float snr_db)
{
    if (taps < 1 || taps > 16 || n_est < 1 || n_sc < 1 || step_half < 1)
        return NULL;
    if (taps > n_est)
        taps = n_est;
    struct dsp_eq_fi *fi = calloc(1, sizeof *fi);
    if (!fi)
        return NULL;
    fi->n_est = n_est;
    fi->n_sc = n_sc;
    fi->taps = taps;
    fi->start = malloc(sizeof(int) * n_sc);
    fi->w = malloc(sizeof(float) * 2 * taps * n_sc);
    if (!fi->start || !fi->w) {
        dsp_eq_fi_free(fi);
        return NULL;
    }
    double nv = pow(10.0, -snr_db / 10.0);
    double ar[256], ai[256], br[16], bi[16];
    for (int k = 0; k < n_sc; k++) {
        double pos = (2.0 * k - p0_half) / step_half;   /* in pilot index units */
        int s = (int)floor(pos) - (taps - 1) / 2;
        if (s < 0)
            s = 0;
        if (s > n_est - taps)
            s = n_est - taps;
        fi->start[k] = s;
        for (int a = 0; a < taps; a++) {
            for (int b = 0; b < taps; b++) {
                double dk = (a - b) * step_half * 0.5;
                corr(dk, tau_max, &ar[a * taps + b], &ai[a * taps + b]);
            }
            ar[a * taps + a] += nv;
            /* E[h_k conj(h_pa)]: distance k - p_a */
            double dk = k - (p0_half + (s + a) * step_half) * 0.5;
            corr(dk, tau_max, &br[a], &bi[a]);
        }
        /* w^T = r^T R^-1 with R Hermitian: solve R^T w = r, i.e. conj(R) w = r */
        for (int q = 0; q < taps * taps; q++)
            ai[q] = -ai[q];
        csolve(taps, ar, ai, br, bi);
        for (int a = 0; a < taps; a++) {
            fi->w[2 * (k * taps + a)] = (float)br[a];
            fi->w[2 * (k * taps + a) + 1] = (float)bi[a];
        }
    }
    return fi;
}

void dsp_eq_fi_run(const struct dsp_eq_fi *fi, const dsp_cf32_t *est_, dsp_cf32_t *out_)
{
    const float *est = (const float *)est_;
    float *out = (float *)out_;
    const int T = fi->taps;
    for (int k = 0; k < fi->n_sc; k++) {
        const float *e = est + 2 * fi->start[k], *w = fi->w + 2 * k * T;
        float sr = 0, si = 0;
        for (int a = 0; a < T; a++) {
            sr += w[2 * a] * e[2 * a] - w[2 * a + 1] * e[2 * a + 1];
            si += w[2 * a] * e[2 * a + 1] + w[2 * a + 1] * e[2 * a];
        }
        out[2 * k] = sr;
        out[2 * k + 1] = si;
    }
}

void dsp_eq_fi_free(struct dsp_eq_fi *fi)
{
    if (!fi)
        return;
    free(fi->start);
    free(fi->w);
    free(fi);
}

/* ---- time interpolation -------------------------------------------------- */

void dsp_eq_time_weights(int n_dmrs, const int *dmrs_sym, int n_sym, const int *sym,
                         int mode, float *w)
{
    for (int t = 0; t < n_sym; t++) {
        float *wt = w + t * n_dmrs;
        for (int d = 0; d < n_dmrs; d++)
            wt[d] = mode == 0 || n_dmrs == 1 ? 1.0f / n_dmrs : 0.0f;
        if (mode == 0 || n_dmrs == 1)
            continue;
        int d = 0;
        while (d < n_dmrs - 2 && sym[t] > dmrs_sym[d + 1])
            d++;
        float u = (float)(sym[t] - dmrs_sym[d]) / (float)(dmrs_sym[d + 1] - dmrs_sym[d]);
        wt[d] = 1.0f - u;
        wt[d + 1] = u;
    }
}

void dsp_eq_combine(int n, int n_in, const dsp_cf32_t *const in_[], const float *w, dsp_cf32_t *out_)
{
    const float *in[16];
    float *out = (float *)out_;
    if (n_in > 16)
        n_in = 16;
    for (int d = 0; d < n_in; d++)
        in[d] = (const float *)in_[d];
    int i = 0;
    for (; i + 8 <= 2 * n; i += 8) {
        vf a0 = vf_mul(vf_ld(in[0] + i), vf_dup(w[0]));
        vf a1 = vf_mul(vf_ld(in[0] + i + 4), vf_dup(w[0]));
        for (int d = 1; d < n_in; d++) {
            a0 = vf_fma(a0, vf_ld(in[d] + i), vf_dup(w[d]));
            a1 = vf_fma(a1, vf_ld(in[d] + i + 4), vf_dup(w[d]));
        }
        vf_st(out + i, a0);
        vf_st(out + i + 4, a1);
    }
    for (; i < 2 * n; i++) {
        float s = 0;
        for (int d = 0; d < n_in; d++)
            s += w[d] * in[d][i];
        out[i] = s;
    }
}

/* ---- noise and covariance ------------------------------------------------ */

float dsp_eq_noise_est(int n, const dsp_cf32_t *ls_, float *pwr)
{
    const float *ls = (const float *)ls_;
    /* e_i = ls_{i-1} - 3 ls_i + 3 ls_{i+1} - ls_{i+2}: zero for any channel
     * quadratic over four pilots; E|e|^2 = 20 s2 for white noise */
    double p2 = 0, e2;
    {
        vf pa = vf_dup(0), pb = vf_dup(0);
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            vf a = vf_ld(ls + 2 * j), b = vf_ld(ls + 2 * j + 4);
            pa = vf_fma(pa, a, a);
            pb = vf_fma(pb, b, b);
        }
        float t[4];
        vf_st(t, vf_add(pa, pb));
        p2 = (double)t[0] + t[1] + t[2] + t[3];
        for (; j < n; j++)
            p2 += (double)ls[2 * j] * ls[2 * j] + (double)ls[2 * j + 1] * ls[2 * j + 1];
    }
    int i = 1;
    vf acc = vf_dup(0), three = vf_dup(3.0f);
    for (; i + 4 <= n - 2; i += 4) {
        vf ar, ai, br, bi, cr, ci, dr, di;
        vf_ld2(ls + 2 * (i - 1), &ar, &ai);
        vf_ld2(ls + 2 * i, &br, &bi);
        vf_ld2(ls + 2 * (i + 1), &cr, &ci);
        vf_ld2(ls + 2 * (i + 2), &dr, &di);
        vf er = vf_fma(vf_sub(ar, dr), vf_sub(cr, br), three);
        vf ei = vf_fma(vf_sub(ai, di), vf_sub(ci, bi), three);
        acc = vf_fma(acc, er, er);
        acc = vf_fma(acc, ei, ei);
    }
    float t[4];
    vf_st(t, acc);
    e2 = (double)t[0] + t[1] + t[2] + t[3];
    for (; i < n - 2; i++) {
        float er = ls[2 * i - 2] - ls[2 * i + 4] + 3 * (ls[2 * i + 2] - ls[2 * i]);
        float ei = ls[2 * i - 1] - ls[2 * i + 5] + 3 * (ls[2 * i + 3] - ls[2 * i + 1]);
        e2 += (double)er * er + (double)ei * ei;
    }
    if (pwr)
        *pwr = n > 0 ? (float)(p2 / n) : 0.0f;
    return n >= 4 ? (float)(e2 / (20.0 * (n - 3))) : 0.0f;
}

void dsp_eq_cov(int n_rx, int n, const dsp_cf32_t *const e_[], dsp_cf32_t *rnn_)
{
    const float *e[8];
    float *rnn = (float *)rnn_;
    for (int r = 0; r < n_rx && r < 8; r++)
        e[r] = (const float *)e_[r];
    for (int i = 0; i < n_rx; i++)
        for (int j = 0; j <= i; j++) {
            /* R_ij = mean e_i conj(e_j) */
            vf sr = vf_dup(0), si = vf_dup(0);
            int k = 0;
            for (; k + 4 <= n; k += 4) {
                vf ar, ai, br, bi;
                vf_ld2(e[i] + 2 * k, &ar, &ai);
                vf_ld2(e[j] + 2 * k, &br, &bi);
                sr = vf_fma(vf_fma(sr, ar, br), ai, bi);
                si = vf_fms(vf_fma(si, ai, br), ar, bi);
            }
            float tr[4], ti[4];
            vf_st(tr, sr);
            vf_st(ti, si);
            double rr = (double)tr[0] + tr[1] + tr[2] + tr[3];
            double ri = (double)ti[0] + ti[1] + ti[2] + ti[3];
            for (; k < n; k++) {
                rr += (double)e[i][2 * k] * e[j][2 * k] + (double)e[i][2 * k + 1] * e[j][2 * k + 1];
                ri += (double)e[i][2 * k + 1] * e[j][2 * k] - (double)e[i][2 * k] * e[j][2 * k + 1];
            }
            float s = n > 0 ? 1.0f / n : 0.0f;
            rnn[2 * (i * n_rx + j)] = (float)rr * s;
            rnn[2 * (i * n_rx + j) + 1] = i == j ? 0.0f : (float)ri * s;
            rnn[2 * (j * n_rx + i)] = (float)rr * s;
            rnn[2 * (j * n_rx + i) + 1] = i == j ? 0.0f : -(float)ri * s;
        }
}
