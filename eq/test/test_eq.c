/* Accuracy of dsp_eq_mimo against a double-precision reference, for every
 * configuration, channel sharing mode, algorithm and channel class
 * (well-conditioned, ill-conditioned, low/high SNR, strong interferer for
 * IRC), and unit tests of the channel estimation helpers.
 *
 * The error metric is the implementation error relative to the noise the
 * equalizer reports itself: e = |x - x_ref|^2 / nvar_ref. An implementation
 * error 30 dB below the post-equalization noise costs < 0.005 dB of SNR. */
#include <stdio.h>
#include <stdlib.h>
#include "dsp/eq.h"
/* the API takes dsp_cf32_t; these tests keep interleaved float arrays */
#define CF(p) ((dsp_cf32_t *)(p))
#define CCF(p) ((const dsp_cf32_t *)(p))
#define CFA(p) ((dsp_cf32_t *const *)(p))
#define CCFA(p) ((const dsp_cf32_t *const *)(p))
#include "eq_internal.h"
#include "eqref.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } } while (0)

enum { CH_IID, CH_MED, CH_HIGH, CH_FADE, CH_NCL };
static const char *chname[] = {"iid", "med", "high", "fade"};

struct res { double emean, emax, nvmax; int nskip, n; };

/* Correlation matrix of TS 36.101 Table B.2.3.1-1 for n = 1, 2, 4, 8
 * antennas: R_ij = a^(((i - j) / (n - 1))^2), lower Cholesky factor in L. */
static void corr_chol(int n, double a, double *L)
{
    double R[64];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double t = n > 1 ? (double)(i - j) / (n - 1) : 0;
            R[i * n + j] = pow(a, t * t);
        }
    for (int j = 0; j < n; j++) {
        double d = R[j * n + j];
        for (int k = 0; k < j; k++)
            d -= L[j * n + k] * L[j * n + k];
        d = sqrt(d > 1e-12 ? d : 1e-12);
        for (int i = 0; i < n; i++)
            L[i * n + j] = 0;
        L[j * n + j] = d;
        for (int i = j + 1; i < n; i++) {
            double t = R[i * n + j];
            for (int k = 0; k < j; k++)
                t -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = t / d;
        }
    }
}

/* H <- Lrx H Ltx^T (Kronecker model, H iid on entry) */
static void kron(int nr, int nl, double brx, double atx, cd *H)
{
    double Lr[64], Lt[64];
    cd T[64];
    corr_chol(nr, brx, Lr);
    corr_chol(nl, atx, Lt);
    for (int r = 0; r < nr; r++)
        for (int l = 0; l < nl; l++) {
            cd s = 0;
            for (int k = 0; k <= r; k++)
                s += Lr[r * nr + k] * H[k * nl + l];
            T[r * nl + l] = s;
        }
    for (int r = 0; r < nr; r++)
        for (int l = 0; l < nl; l++) {
            cd s = 0;
            for (int k = 0; k <= l; k++)
                s += T[r * nl + k] * Lt[l * nl + k];
            H[r * nl + l] = s;
        }
}

static struct res run(int nr, int nl, int algo, int irc, int S, int n_re, int chan, double s2)
{
    int ng = (n_re + S - 1) / S, spr = irc ? 12 : 0;   /* one covariance per PRB */
    int nrnn = irc ? (n_re + spr - 1) / spr : 0;
    float *y[8], *h[32], *x[4], *nv[4];
    cd *Hd = malloc(sizeof(cd) * ng * nr * nl), *Yd = malloc(sizeof(cd) * n_re * nr);
    cd *Rd = malloc(sizeof(cd) * (nrnn + 1) * nr * nr);
    float *rnn = malloc(sizeof(float) * 2 * (nrnn + 1) * nr * nr);
    for (int r = 0; r < nr; r++)
        y[r] = malloc(8 * n_re);
    for (int q = 0; q < nr * nl; q++)
        h[q] = malloc(8 * ng);
    for (int l = 0; l < nl; l++) {
        x[l] = malloc(8 * n_re);
        nv[l] = malloc(4 * n_re);
    }
    for (int g = 0; g < ng; g++) {
        cd *H = Hd + g * nr * nl;
        for (int q = 0; q < nr * nl; q++)
            H[q] = rng_cn(1);
        /* TS 36.101 B.2.3: medium (alpha 0.3, beta 0.9) and high (0.9, 0.9) correlation */
        if (chan == CH_MED)
            kron(nr, nl, 0.9, 0.3, H);
        if (chan == CH_HIGH)
            kron(nr, nl, 0.9, 0.9, H);
        if (chan == CH_FADE && g % 7 == 3)   /* deep fade on one RE group */
            for (int q = 0; q < nr * nl; q++)
                H[q] *= 1e-3;
        for (int q = 0; q < nr * nl; q++) {
            h[q][2 * g] = (float)creal(H[q]);
            h[q][2 * g + 1] = (float)cimag(H[q]);
        }
    }
    /* covariances: white noise plus one strong interferer per group */
    cd gi[8];
    for (int c = 0; c < nrnn; c++) {
        for (int r = 0; r < nr; r++)
            gi[r] = rng_cn(10 * s2 + 1);
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < nr; j++) {
                cd v = gi[i] * conj(gi[j]) + (i == j ? s2 : 0);
                Rd[c * nr * nr + i * nr + j] = v;
                rnn[2 * (c * nr * nr + i * nr + j)] = (float)creal(v);
                rnn[2 * (c * nr * nr + i * nr + j) + 1] = (float)cimag(v);
            }
    }
    for (int i = 0; i < n_re; i++) {
        const cd *H = Hd + (i / S) * nr * nl;
        cd s[4];
        for (int l = 0; l < nl; l++)
            s[l] = ((rng_u64() & 1) ? 1 : -1) * M_SQRT1_2 + I * ((rng_u64() & 1) ? 1 : -1) * M_SQRT1_2;
        cd u = rng_cn(1);
        for (int r = 0; r < nr; r++) {
            cd v = rng_cn(s2);
            if (irc)
                v += gi[r] * u * 0.3;
            for (int l = 0; l < nl; l++)
                v += H[r * nl + l] * s[l];
            Yd[i * nr + r] = v;
            y[r][2 * i] = (float)creal(v);
            y[r][2 * i + 1] = (float)cimag(v);
        }
    }
    struct dsp_eq_cfg cfg = {nr, nl, algo, S, spr};
    int rc = dsp_eq_mimo(&cfg, n_re, CCFA(y), CCFA(h),
                         (float)s2, CCF(rnn), CFA(x), nv);
    CHECK(rc == 0, "dsp_eq_mimo returned %d", rc);
    struct res R = {0, 0, 0, 0, 0};
    for (int i = 0; i < n_re; i++) {
        cd xr[4];
        double nvr[4];
        ref_eq(nr, nl, algo == DSP_EQ_MMSE, Hd + (i / S) * nr * nl, Yd + i * nr, s2,
               irc ? Rd + (i / spr) * nr * nr : NULL, xr, nvr);
        for (int l = 0; l < nl; l++) {
            cd xf = x[l][2 * i] + I * x[l][2 * i + 1];
            if (nvr[l] > 1e5) {   /* SINR < -50 dB: capped by the library, LLR ~ 0 */
                R.nskip++;
                continue;
            }
            double e = pow(cabs(xf - xr[l]), 2) / nvr[l];
            double ne = fabs(nv[l][i] - nvr[l]) / nvr[l];
            if (!(e == e))
                e = 1e9;
            if (!(ne == ne))
                ne = 1e9;
            R.emean += e;
            R.n++;
            if (e > R.emax)
                R.emax = e;
            if (ne > R.nvmax)
                R.nvmax = ne;
        }
    }
    R.emean /= R.n > 0 ? R.n : 1;
    for (int r = 0; r < nr; r++)
        free(y[r]);
    for (int q = 0; q < nr * nl; q++)
        free(h[q]);
    for (int l = 0; l < nl; l++) {
        free(x[l]);
        free(nv[l]);
    }
    free(Hd);
    free(Yd);
    free(Rd);
    free(rnn);
    return R;
}

static double db(double v) { return 10 * log10(v > 1e-30 ? v : 1e-30); }

static void test_mimo(int verbose)
{
    static const int cfgs[][2] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {2, 2}, {4, 2}, {8, 2},
                                  {4, 3}, {4, 4}, {8, 4}};
    static const int Ss[] = {1, 4, 12, 6};
    static const double snr[] = {30, 10, -5};   /* dB, per receive antenna */
    for (unsigned c = 0; c < sizeof cfgs / sizeof cfgs[0]; c++)
        for (int algo = 0; algo < 2; algo++)
            for (int irc = 0; irc < 2; irc++) {
                double worst_mean = -999, worst_max = -999, worst_nv = 0;
                for (unsigned si = 0; si < sizeof Ss / sizeof Ss[0]; si++)
                    for (int ch = 0; ch < CH_NCL; ch++)
                        for (int sn = 0; sn < 3; sn++) {
                            int nr = cfgs[c][0], nl = cfgs[c][1];
                            if ((ch == CH_MED || ch == CH_HIGH) && nl == 1)
                                continue;
                            int n_re = 12 * 8 * Ss[si] + 7;   /* odd tail */
                            struct res R = run(nr, nl, algo, irc, Ss[si], n_re, ch, pow(10, -snr[sn] / 10));
                            /* tolerances: implementation error >= 30 dB below the
                             * noise on average, 20 dB worst case; ZF on
                             * ill-conditioned channels (and after whitening a
                             * strong interferer) squares the condition number
                             * in float: 20/10 dB there; MMSE on the
                             * high-correlation channel 25/10 dB */
                            double tm = -30, tx = -20, tn = 0.05;
                            if (algo == DSP_EQ_ZF && (ch == CH_MED || irc)) {
                                tm = -20;
                                tx = -10;
                                tn = 0.3;
                            }
                            if (ch == CH_HIGH) {
                                tm = -25;
                                tx = -10;
                                tn = 0.1;
                            }
                            if (irc && ch == CH_MED && tx < -15)
                                tx = -15;   /* whitening a strong interferer on a correlated array */
                            /* ZF on the high-correlation channel is rank deficient
                             * in practice (60 dB pivot floor): reported only */
                            int checked = !(algo == DSP_EQ_ZF && ch == CH_HIGH);
                            /* also reported only: ZF with > 2 layers on the medium
                             * correlation channel (receive correlation 0.9: cond(H)
                             * ~ 1e3, cond(H^H H) beyond float), and ZF-IRC with
                             * n_layers = n_rx (no dimension left for the interferer) */
                            if (algo == DSP_EQ_ZF && ((ch == CH_MED && nl > 2) || (irc && nl == nr)))
                                checked = 0;
                            CHECK(!checked || (db(R.emean) < tm && db(R.emax) < tx && R.nvmax < tn),
                                  "%dx%d %s irc=%d S=%d %s snr=%g: err mean %.1f dB max %.1f dB nvar %.3g",
                                  nr, nl, algo ? "MMSE" : "ZF", irc, Ss[si], chname[ch], snr[sn],
                                  db(R.emean), db(R.emax), R.nvmax);
                            if (verbose > 1)
                                printf("  %dx%d %-4s irc=%d S=%-2d %-4s snr=%3g: err mean %6.1f dB max %6.1f dB nvar rel %.2e\n",
                                       nr, nl, algo ? "MMSE" : "ZF", irc, Ss[si], chname[ch], snr[sn],
                                       db(R.emean), db(R.emax), R.nvmax);
                            if (!checked)
                                continue;
                            if (db(R.emean) > worst_mean) worst_mean = db(R.emean);
                            if (db(R.emax) > worst_max) worst_max = db(R.emax);
                            if (R.nvmax > worst_nv) worst_nv = R.nvmax;
                        }
                if (verbose)
                    printf("rx%d x%d layers %-4s %-3s  worst err/noise: mean %6.1f dB  max %6.1f dB  nvar rel %.1e\n",
                           cfgs[c][0], cfgs[c][1], algo ? "MMSE" : "ZF", irc ? "IRC" : "", worst_mean,
                           worst_max, worst_nv);
            }
    struct dsp_eq_cfg bad = {3, 1, 0, 1, 0};
    CHECK(dsp_eq_mimo(&bad, 4, NULL, NULL, 0, NULL, NULL, NULL) == -1, "n_rx=3 accepted");
}

/* ---- channel estimation ------------------------------------------------ */

static void test_chest(void)
{
    enum { NP = 48 };
    float y[2 * NP], ref[2 * NP], ls[2 * NP], out[2 * 200];
    /* LS and linear interpolation reproduce a channel linear in frequency */
    for (int i = 0; i < NP; i++) {
        double k = 2 * i + 1;   /* pilots on odd subcarriers: p0 = 2 half-sc, step 4 */
        cd hk = (0.3 + 0.01 * k) + I * (-0.2 + 0.005 * k);
        cd r = cexp(I * 2 * M_PI * rng_uni());
        cd v = hk * r * 2.0;   /* pilot amplitude 2 */
        y[2 * i] = (float)creal(v); y[2 * i + 1] = (float)cimag(v);
        ref[2 * i] = (float)creal(r); ref[2 * i + 1] = (float)cimag(r);
    }
    dsp_eq_ls(NP, CCF(y), CCF(ref), 0.5f, CF(ls));
    dsp_eq_interp_freq(NP, CCF(ls), 2, 4, 2 * NP, CF(out));
    double emax = 0;
    for (int k = 0; k < 2 * NP; k++) {
        cd hk = (0.3 + 0.01 * k) + I * (-0.2 + 0.005 * k);
        double e = cabs(out[2 * k] + I * out[2 * k + 1] - hk);
        if (e > emax) emax = e;
    }
    CHECK(emax < 1e-5, "linear interpolation error %g", emax);

    /* noise estimate on a smooth channel */
    {
        enum { N = 1200 };
        static float l2[2 * N];
        double s2 = 0.01;
        for (int i = 0; i < N; i++) {
            cd v = cexp(I * 0.01 * i) + rng_cn(s2);
            l2[2 * i] = (float)creal(v); l2[2 * i + 1] = (float)cimag(v);
        }
        float p;
        float e = dsp_eq_noise_est(N, CCF(l2), &p);
        CHECK(fabs(e / s2 - 1) < 0.1, "noise estimate %g vs %g", e, s2);
        CHECK(fabs(p - 1.01) < 0.05, "power estimate %g", p);
    }

    /* DMRS type 1 CDM: two ports in one group, FD-OCC +-1 */
    {
        enum { NPL = 72 };   /* 12 PRB */
        float y0[2 * NPL], y1[2 * NPL], rf[2 * NPL], rf1[2 * NPL], e0[2 * NPL], e1[2 * NPL];
        cd h0 = 0.7 - 0.2 * I, h1 = -0.1 + 0.9 * I;
        for (int i = 0; i < NPL; i++) {
            cd r = cexp(I * 2 * M_PI * rng_uni()), r1 = cexp(I * 2 * M_PI * rng_uni());
            double wf = (i & 1) ? -1 : 1;
            /* double-symbol: port A wt=+1, port B wf=-1, wt=-1 */
            /* symbol 1 has its own sequence (c_init depends on the symbol) */
            cd v0 = (h0 + wf * h1) * r, v1 = (h0 - wf * h1) * r1;
            rf1[2 * i] = (float)creal(r1); rf1[2 * i + 1] = (float)cimag(r1);
            y0[2 * i] = (float)creal(v0); y0[2 * i + 1] = (float)cimag(v0);
            y1[2 * i] = (float)creal(v1); y1[2 * i + 1] = (float)cimag(v1);
            rf[2 * i] = (float)creal(r); rf[2 * i + 1] = (float)cimag(r);
        }
        int m = dsp_eq_dmrs_ls(NPL, CCF(y0), NULL, CCF(rf), NULL, 1.0f, -1, 1, 1, CF(e1));
        dsp_eq_dmrs_ls(NPL, CCF(y0), NULL, CCF(rf), NULL, 1.0f, 1, 1, 1, CF(e0));
        CHECK(m == NPL / 2, "cdm output count %d", m);
        double ea = 0;
        for (int i = 0; i < m; i++) {
            ea = fmax(ea, cabs(e0[2 * i] + I * e0[2 * i + 1] - h0));
            ea = fmax(ea, cabs(e1[2 * i] + I * e1[2 * i + 1] - h1));
        }
        CHECK(ea < 1e-5, "CDM despreading error %g", ea);
        /* TD-OCC: symbol 1 carries w_t = -1 for port 1 */
        dsp_eq_dmrs_ls(NPL, CCF(y0), CCF(y1), CCF(rf), CCF(rf1), 1.0f, -1, -1, 1, CF(e1));
        dsp_eq_dmrs_ls(NPL, CCF(y0), CCF(y1), CCF(rf), CCF(rf1), 1.0f, 1, 1, 1, CF(e0));
        ea = 0;
        for (int i = 0; i < m; i++) {
            ea = fmax(ea, cabs(e0[2 * i] + I * e0[2 * i + 1] - h0));
            ea = fmax(ea, cabs(e1[2 * i] + I * e1[2 * i + 1] - h1));
        }
        CHECK(ea < 1e-5, "TD-OCC despreading error %g", ea);
    }

    /* Wiener interpolation beats linear on a noisy frequency-selective channel */
    {
        enum { NE = 100, NSC = 200 };
        static float est[2 * NE], lin[2 * NSC], wie[2 * NSC];
        static cd hk[NSC];
        double tau = 0.05, s2 = 0.05;   /* delay spread 5% of the symbol */
        cd a[6];
        double d[6];
        for (int p = 0; p < 6; p++) {
            a[p] = rng_cn(1.0 / 6);
            d[p] = tau * rng_uni();
        }
        for (int k = 0; k < NSC; k++) {
            hk[k] = 0;
            for (int p = 0; p < 6; p++)
                hk[k] += a[p] * cexp(-I * 2 * M_PI * k * d[p]);
        }
        for (int i = 0; i < NE; i++) {
            cd v = hk[2 * i] + rng_cn(s2);
            est[2 * i] = (float)creal(v); est[2 * i + 1] = (float)cimag(v);
        }
        struct dsp_eq_fi *fi = dsp_eq_fi_new(NE, 0, 4, NSC, 6, (float)tau, (float)(10 * log10(1 / s2)));
        CHECK(fi != NULL, "fi_new");
        dsp_eq_fi_run(fi, CCF(est), CF(wie));
        dsp_eq_fi_free(fi);
        dsp_eq_interp_freq(NE, CCF(est), 0, 4, NSC, CF(lin));
        double el = 0, ew = 0;
        for (int k = 0; k < NSC; k++) {
            el += pow(cabs(lin[2 * k] + I * lin[2 * k + 1] - hk[k]), 2);
            ew += pow(cabs(wie[2 * k] + I * wie[2 * k + 1] - hk[k]), 2);
        }
        printf("freq interpolation MSE: linear %.4f  Wiener(6 taps) %.4f  (noise %.3f)\n",
               el / NSC, ew / NSC, s2);
        CHECK(ew < 0.8 * el, "Wiener MSE %g not below linear %g", ew / NSC, el / NSC);
    }

    /* time weights */
    {
        int dm[2] = {2, 11}, sy[3] = {0, 5, 13};
        float w[6];
        dsp_eq_time_weights(2, dm, 3, sy, 1, w);
        CHECK(fabsf(w[0] - 11.0f / 9) < 1e-6 && fabsf(w[2] - 6.0f / 9) < 1e-6 && fabsf(w[5] - 11.0f / 9) < 1e-6,
              "time weights %g %g %g", w[0], w[2], w[5]);
        float a0[16], a1[16], o[16];
        const float *in[2] = {a0, a1};
        for (int i = 0; i < 16; i++) { a0[i] = i; a1[i] = 2 * i; }
        float ww[2] = {0.25f, 0.5f};
        dsp_eq_combine(8, 2, CCFA(in), ww, CF(o));
        CHECK(o[15] == 15 * 1.25f, "combine");
    }

    /* covariance */
    {
        enum { N = 4001 };
        static float e0[2 * N], e1[2 * N];
        const float *e[2] = {e0, e1};
        float R[8];
        for (int i = 0; i < N; i++) {
            cd a = rng_cn(1), b = 0.5 * a + rng_cn(0.25);
            e0[2 * i] = (float)creal(a); e0[2 * i + 1] = (float)cimag(a);
            e1[2 * i] = (float)creal(b); e1[2 * i + 1] = (float)cimag(b);
        }
        dsp_eq_cov(2, N, CCFA(e), CF(R));
        CHECK(fabs(R[0] - 1) < 0.08 && fabs(R[6] - 0.5) < 0.05 && fabs(R[4] - 0.5) < 0.05 &&
              fabs(R[5]) < 0.05 && R[3] == -R[5] && R[2] == R[4], "cov %g %g %g", R[0], R[4], R[6]);
    }
}

/* The generated assembly kernels and the C/NEON kernels compute the same
 * operations in the same order: results must be bit-identical. */
static void test_asm_exact(void)
{
    static const int cfgs[][2] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {2, 2}, {4, 2}, {8, 2}, {4, 3}, {4, 4}, {8, 4}};
    enum { N = 12 * 7 + 5 };
    float *y[8], *h[32], *x[2][4], *nv[2][4];
    for (int r = 0; r < 8; r++) {
        y[r] = malloc(8 * N);
        for (int i = 0; i < 2 * N; i++)
            y[r][i] = (float)rng_gauss();
    }
    for (int q = 0; q < 32; q++) {
        h[q] = malloc(8 * N);
        for (int i = 0; i < 2 * N; i++)
            h[q][i] = (float)rng_gauss();
    }
    for (int k = 0; k < 2; k++)
        for (int l = 0; l < 4; l++) {
            x[k][l] = malloc(8 * N);
            nv[k][l] = malloc(4 * N);
        }
    int ndiff = 0;
    for (unsigned c = 0; c < sizeof cfgs / sizeof cfgs[0]; c++)
        for (int algo = 0; algo < 2; algo++) {
            struct dsp_eq_cfg cfg = {cfgs[c][0], cfgs[c][1], algo, 1, 0};
            for (int k = 0; k < 2; k++) {
                eq_use_asm = k == 0;
                dsp_eq_mimo(&cfg, N, CCFA(y), CCFA(h), 0.05f, NULL,
                            CFA(x[k]), nv[k]);
            }
            eq_use_asm = 1;
            for (int l = 0; l < cfgs[c][1]; l++)
                if (memcmp(x[0][l], x[1][l], 8 * N) || memcmp(nv[0][l], nv[1][l], 4 * N)) {
                    printf("FAIL: %dx%d %s: assembly and C kernels differ (layer %d)\n", cfgs[c][0],
                           cfgs[c][1], algo ? "MMSE" : "ZF", l);
                    fails++;
                    ndiff++;
                    break;
                }
        }
    if (!ndiff)
        printf("assembly kernels bit-identical to the C kernels (%s)\n",
               strcmp(dsp_eq_impl(), "neon") ? "no assembly in this build" : "NEON build");
    for (int r = 0; r < 8; r++) free(y[r]);
    for (int q = 0; q < 32; q++) free(h[q]);
    for (int k = 0; k < 2; k++)
        for (int l = 0; l < 4; l++) { free(x[k][l]); free(nv[k][l]); }
}

int main(int argc, char **argv)
{
    int verbose = argc > 1 ? atoi(argv[1]) : 1;
    printf("dsp_eq implementation: %s\n", dsp_eq_impl());
    test_chest();
    test_asm_exact();
    test_mimo(verbose);
    printf("%s (%d failures)\n", fails ? "FAILED" : "all tests passed", fails);
    return fails != 0;
}
