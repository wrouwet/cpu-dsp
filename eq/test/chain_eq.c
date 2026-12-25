/* End-to-end receiver chain on a simulated slot: channel estimation from
 * NR DMRS (type 1, CDM groups 0/1 with FD-OCC), frequency and time
 * interpolation, noise estimation, MIMO equalization, max-log soft
 * demapping. Compares the library (float) with a double-precision
 * equalizer on the same channel estimates and with perfect channel
 * knowledge.
 *
 *   eq_chain check                      quick self-test (ctest)
 *   eq_chain run NR NL QM SNR [NPRB [SLOTS [ALGO [WIENER [DS]]]]]
 *       QM 2 (QPSK), 4 (16QAM), 6 (64QAM); SNR in dB per receive antenna;
 *       ALGO 0 ZF, 1 MMSE; WIENER 1 = Wiener frequency interpolation;
 *       DS RMS delay spread in OFDM symbols (default 0.003; 0.01 = 330 ns at
 *       30 kHz, where FD-OCC leakage between CDM ports limits LS estimation)
 *
 * The channel: per antenna pair a TDL-like profile of 6 taps with an
 * exponential power delay profile (RMS delay spread ds, in units of the
 * OFDM symbol length) and Rayleigh tap gains, constant over the slot,
 * spatially uncorrelated (the Kronecker hook takes a TS 36.101 alpha;
 * note that its formula gives adjacent elements of a 4-antenna array a
 * correlation of alpha^(1/9), 0.875 for alpha = 0.3). DMRS in symbols 2 and 11. Layer l uses port 1000 + l
 * (ports 0/1 in CDM group 0, ports 2/3 in group 1). DMRS sequences: random
 * QPSK (the ofdm library generates the real ones).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/eq.h"
/* the API takes dsp_cf32_t; these tests keep interleaved float arrays */
#define CF(p) ((dsp_cf32_t *)(p))
#define CCF(p) ((const dsp_cf32_t *)(p))
#define CFA(p) ((dsp_cf32_t *const *)(p))
#define CCFA(p) ((const dsp_cf32_t *const *)(p))
#include "eqref.h"

#define NSYM 14
static const int dmrs_sym[2] = {2, 11};

struct qam { int qm, npt; cd pt[64]; };

/* TS 38.211 5.1: Gray mapping, unit energy */
static void qam_init(struct qam *q, int qm)
{
    q->qm = qm;
    q->npt = 1 << qm;
    double nrm = qm == 2 ? sqrt(2) : qm == 4 ? sqrt(10) : sqrt(42);
    for (int v = 0; v < q->npt; v++) {
        int b[6];
        for (int i = 0; i < qm; i++)
            b[i] = (v >> (qm - 1 - i)) & 1;
        double re, im;
        if (qm == 2) {
            re = 1 - 2 * b[0];
            im = 1 - 2 * b[1];
        } else if (qm == 4) {
            re = (1 - 2 * b[0]) * (2 - (1 - 2 * b[2]));
            im = (1 - 2 * b[1]) * (2 - (1 - 2 * b[3]));
        } else {
            re = (1 - 2 * b[0]) * (4 - (1 - 2 * b[2]) * (2 - (1 - 2 * b[4])));
            im = (1 - 2 * b[1]) * (4 - (1 - 2 * b[3]) * (2 - (1 - 2 * b[5])));
        }
        q->pt[v] = (re + I * im) / nrm;
    }
}

/* max-log LLRs (positive = bit 0) of x with noise variance nv; returns
 * the number of hard-decision bit errors against symbol index v. */
static int demap_err(const struct qam *q, cd x, double nv, int v, double *llr_abs)
{
    int err = 0;
    for (int i = 0; i < q->qm; i++) {
        double m0 = 1e300, m1 = 1e300;
        for (int s = 0; s < q->npt; s++) {
            double d = creal((x - q->pt[s]) * conj(x - q->pt[s]));
            if ((s >> (q->qm - 1 - i)) & 1) {
                if (d < m1) m1 = d;
            } else if (d < m0) {
                m0 = d;
            }
        }
        double llr = (m1 - m0) / nv;
        int b = (v >> (q->qm - 1 - i)) & 1;
        err += (llr < 0) != b;
        if (llr_abs)
            *llr_abs += fabs(llr);
    }
    return err;
}

struct result {
    long bits, err_f, err_d, err_p;
    double evm_f, evm_d, evm_p, calib, nre, nest_ratio;
};

static void corr_chol(int n, double a, double *L)
{
    for (int i = 0; i < n * n; i++)
        L[i] = 0;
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
        d = sqrt(d);
        L[j * n + j] = d;
        for (int i = j + 1; i < n; i++) {
            double t = R[i * n + j];
            for (int k = 0; k < j; k++)
                t -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = t / d;
        }
    }
}

static void slot(int NR, int NL, const struct qam *q, double snr_db, int nprb, int algo, int wiener,
                 double ds, struct result *R)
{
    const int nsc = 12 * nprb, npil = 6 * nprb;
    const double s2 = pow(10, -snr_db / 10);
    /* channel H[k][r][l] */
    cd *H = malloc(sizeof(cd) * nsc * NR * NL);
    {
        double Lr[64], Lt[16];
        corr_chol(NR, 0.0, Lr);   /* uncorrelated (TS 38.901 TDL, low correlation) */
        corr_chol(NL, 0.0, Lt);
        cd a[8][4][6];
        double tau[6], p[6], ps = 0;
        for (int t = 0; t < 6; t++) {
            tau[t] = ds * 3.0 * t / 5.0;
            p[t] = exp(-tau[t] / ds);
            ps += p[t];
        }
        for (int r = 0; r < NR; r++)
            for (int l = 0; l < NL; l++)
                for (int t = 0; t < 6; t++)
                    a[r][l][t] = rng_cn(p[t] / ps);
        for (int k = 0; k < nsc; k++) {
            cd G[8][4], T[8][4];
            for (int r = 0; r < NR; r++)
                for (int l = 0; l < NL; l++) {
                    cd s = 0;
                    for (int t = 0; t < 6; t++)
                        s += a[r][l][t] * cexp(-I * 2 * M_PI * k * tau[t]);
                    G[r][l] = s;
                }
            for (int r = 0; r < NR; r++)
                for (int l = 0; l < NL; l++) {
                    cd s = 0;
                    for (int m = 0; m <= r; m++)
                        s += Lr[r * NR + m] * G[m][l];
                    T[r][l] = s;
                }
            for (int r = 0; r < NR; r++)
                for (int l = 0; l < NL; l++) {
                    cd s = 0;
                    for (int m = 0; m <= l; m++)
                        s += T[r][m] * Lt[l * NL + m];
                    H[(k * NR + r) * NL + l] = s;
                }
        }
    }
    /* transmitted symbols and DMRS */
    int *sym = malloc(sizeof(int) * NSYM * nsc * NL);
    cd *ref[2];                      /* per CDM group, per DMRS symbol: sequence */
    for (int g = 0; g < 2; g++) {
        ref[g] = malloc(sizeof(cd) * 2 * npil);
        for (int i = 0; i < 2 * npil; i++)
            ref[g][i] = (((rng_u64() & 1) ? 1 : -1) + I * ((rng_u64() & 1) ? 1 : -1)) * M_SQRT1_2;
    }
    float *y[NSYM][8];
    for (int s = 0; s < NSYM; s++)
        for (int r = 0; r < NR; r++)
            y[s][r] = malloc(8 * nsc);
    for (int s = 0; s < NSYM; s++) {
        int isd = s == dmrs_sym[0] || s == dmrs_sym[1], di = s == dmrs_sym[1];
        for (int k = 0; k < nsc; k++) {
            cd xt[4];
            for (int l = 0; l < NL; l++) {
                if (isd) {
                    int g = l >> 1, delta = g;   /* type 1: delta = CDM group */
                    xt[l] = 0;
                    if (k % 2 == delta) {
                        int idx = k / 2;   /* pilot index within the group: k = 2 idx + delta */
                        double wf = (l & 1) && (idx & 1) ? -1 : 1;
                        xt[l] = wf * ref[g][di * npil + idx];
                    }
                } else {
                    int v = (int)(rng_u64() % q->npt);
                    sym[(s * nsc + k) * NL + l] = v;
                    xt[l] = q->pt[v];
                }
            }
            for (int r = 0; r < NR; r++) {
                cd v = rng_cn(s2);
                for (int l = 0; l < NL; l++)
                    v += H[(k * NR + r) * NL + l] * xt[l];
                y[s][r][2 * k] = (float)creal(v);
                y[s][r][2 * k + 1] = (float)cimag(v);
            }
        }
    }
    /* channel estimation per DMRS symbol, rx antenna and layer */
    float *hd[2][32], *hs[32];
    float *pil = malloc(8 * npil), *rf = malloc(8 * npil), *est = malloc(8 * npil);
    double nsum = 0;
    int ncnt = 0;
    struct dsp_eq_fi *fi[2][2] = {{0}};
    for (int d = 0; d < 2; d++)
        for (int r = 0; r < NR; r++)
            for (int l = 0; l < NL; l++) {
                int g = l >> 1, cdm = NL > 2 * g + 1;   /* both ports of the group in use */
                const float *ys = y[dmrs_sym[d]][r];
                for (int i = 0; i < npil; i++) {
                    int k = 2 * i + g;
                    pil[2 * i] = ys[2 * k];
                    pil[2 * i + 1] = ys[2 * k + 1];
                    rf[2 * i] = (float)creal(ref[g][d * npil + i]);
                    rf[2 * i + 1] = (float)cimag(ref[g][d * npil + i]);
                }
                int m = dsp_eq_dmrs_ls(npil, CCF(pil), NULL, CCF(rf), NULL, 1.0f, (l & 1) ? -1 : 1, 1, cdm, CF(est));
                /* estimate positions in half subcarriers */
                int p0 = cdm ? 2 * (1 + g) : 2 * g, step = cdm ? 8 : 4;
                if (l == 0) {
                    /* noise: CDM averaging halves it */
                    nsum += dsp_eq_noise_est(m, CCF(est), NULL) * (cdm ? 2.0 : 1.0);
                    ncnt++;
                }
                float *out = hd[d][r * NL + l] = malloc(8 * nsc);
                if (wiener) {
                    if (!fi[g][cdm])
                        fi[g][cdm] = dsp_eq_fi_new(m, p0, step, nsc, 4, (float)(ds * 3), (float)snr_db + (cdm ? 3 : 0));
                    dsp_eq_fi_run(fi[g][cdm], CCF(est), CF(out));
                } else {
                    dsp_eq_interp_freq(m, CCF(est), p0, step, nsc, CF(out));
                }
            }
    for (int g = 0; g < 2; g++)
        for (int c = 0; c < 2; c++)
            dsp_eq_fi_free(fi[g][c]);
    float nvar = (float)(nsum / ncnt);
    R->nest_ratio += nvar / s2;
    /* time interpolation weights for all symbols */
    int syms[NSYM];
    float w[NSYM * 2];
    for (int s = 0; s < NSYM; s++)
        syms[s] = s;
    dsp_eq_time_weights(2, dmrs_sym, NSYM, syms, 0, w);   /* static channel: average */
    for (int q2 = 0; q2 < NR * NL; q2++)
        hs[q2] = malloc(8 * nsc);
    float *x[4], *nv[4];
    for (int l = 0; l < NL; l++) {
        x[l] = malloc(8 * nsc);
        nv[l] = malloc(4 * nsc);
    }
    struct dsp_eq_cfg cfg = {NR, NL, algo, 1, 0};
    for (int s = 0; s < NSYM; s++) {
        if (s == dmrs_sym[0] || s == dmrs_sym[1])
            continue;
        for (int q2 = 0; q2 < NR * NL; q2++) {
            const float *in[2] = {hd[0][q2], hd[1][q2]};
            dsp_eq_combine(nsc, 2, CCFA(in), w + 2 * s, CF(hs[q2]));
        }
        dsp_eq_mimo(&cfg, nsc, CCFA(y[s]), CCFA(hs), nvar, NULL, CFA(x), nv);
        for (int k = 0; k < nsc; k++) {
            cd He[32], Yd[8], xr[4], xp[4];
            double nr_[4], np_[4];
            for (int q2 = 0; q2 < NR * NL; q2++)
                He[q2] = hs[q2][2 * k] + I * hs[q2][2 * k + 1];
            for (int r = 0; r < NR; r++)
                Yd[r] = y[s][r][2 * k] + I * y[s][r][2 * k + 1];
            ref_eq(NR, NL, algo, He, Yd, nvar, NULL, xr, nr_);
            ref_eq(NR, NL, algo, H + k * NR * NL, Yd, s2, NULL, xp, np_);
            for (int l = 0; l < NL; l++) {
                int v = sym[(s * nsc + k) * NL + l];
                cd xf = x[l][2 * k] + I * x[l][2 * k + 1], st = q->pt[v];
                R->err_f += demap_err(q, xf, nv[l][k], v, NULL);
                R->err_d += demap_err(q, xr[l], nr_[l], v, NULL);
                R->err_p += demap_err(q, xp[l], np_[l], v, NULL);
                R->bits += q->qm;
                double ef = creal((xf - st) * conj(xf - st));
                R->evm_f += ef;
                R->evm_d += creal((xr[l] - st) * conj(xr[l] - st));
                R->evm_p += creal((xp[l] - st) * conj(xp[l] - st));
                R->calib += ef / nv[l][k];
                R->nre += 1;
            }
        }
    }
    for (int s = 0; s < NSYM; s++)
        for (int r = 0; r < NR; r++)
            free(y[s][r]);
    for (int d = 0; d < 2; d++)
        for (int q2 = 0; q2 < NR * NL; q2++)
            free(hd[d][q2]);
    for (int q2 = 0; q2 < NR * NL; q2++)
        free(hs[q2]);
    for (int l = 0; l < NL; l++) {
        free(x[l]);
        free(nv[l]);
    }
    free(H); free(sym); free(ref[0]); free(ref[1]); free(pil); free(rf); free(est);
}

static double g_ds = 0.003;   /* RMS delay spread, units of the OFDM symbol (0.003: 100 ns at 30 kHz) */

static struct result run(int NR, int NL, int qm, double snr, int nprb, int slots, int algo, int wiener)
{
    struct qam q;
    qam_init(&q, qm);
    struct result R;
    memset(&R, 0, sizeof R);
    for (int t = 0; t < slots; t++)
        slot(NR, NL, &q, snr, nprb, algo, wiener, g_ds, &R);
    R.nest_ratio /= slots;
    return R;
}

static void print(int NR, int NL, int qm, double snr, int algo, int wiener, const struct result *R)
{
    printf("%dx%d %s %-5s SNR %5.1f dB %s: BER float %.3e double %.3e (perfect CSI %.3e)  "
           "EVM float %6.2f dB double %6.2f dB (perfect %6.2f)  E|e|^2/nvar %.2f  noise est/true %.2f\n",
           NR, NL, algo ? "MMSE" : "ZF", qm == 2 ? "QPSK" : qm == 4 ? "16QAM" : "64QAM", snr,
           wiener ? "Wiener" : "linear",
           (double)R->err_f / R->bits, (double)R->err_d / R->bits, (double)R->err_p / R->bits,
           10 * log10(R->evm_f / R->nre), 10 * log10(R->evm_d / R->nre), 10 * log10(R->evm_p / R->nre),
           R->calib / R->nre, R->nest_ratio);
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "check")) {
        static const struct { int nr, nl, qm, wiener; double snr; } cs[] = {
            {1, 1, 4, 0, 22}, {2, 1, 4, 0, 16}, {2, 2, 4, 0, 22}, {2, 2, 4, 1, 22}, {4, 2, 4, 0, 14},
            {4, 4, 2, 0, 14}, {4, 4, 4, 1, 24}};
        int fails = 0;
        for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++) {
            struct result R = run(cs[c].nr, cs[c].nl, cs[c].qm, cs[c].snr, 24, 4, 1, cs[c].wiener);
            print(cs[c].nr, cs[c].nl, cs[c].qm, cs[c].snr, 1, cs[c].wiener, &R);
            /* float vs double on the same estimates: the same bit errors up
             * to a few flips, EVM within 0.05 dB; the chain itself: noise
             * estimate within 30%, E|x-s|^2/nvar within [0.8, 2.5] (nvar
             * excludes the channel estimation error, which at high SNR
             * dominates with linear interpolation), BER within 3x of
             * perfect channel knowledge */
            double df = fabs((double)R.err_f - R.err_d);
            double ed = fabs(10 * log10(R.evm_f / R.evm_d));
            double cal = R.calib / R.nre, bf = (double)R.err_f / R.bits, bp = (double)R.err_p / R.bits;
            if (df > 3 + 0.01 * R.err_d || ed > 0.05 || cal > 2.5 || cal < 0.8 ||
                fabs(R.nest_ratio - 1) > 0.3 || bf > 3 * bp + 0.002) {
                printf("FAIL\n");
                fails++;
            }
        }
        printf("%s\n", fails ? "FAILED" : "chain check passed");
        return fails != 0;
    }
    if (argc >= 6 && !strcmp(argv[1], "run")) {
        int NR = atoi(argv[2]), NL = atoi(argv[3]), qm = atoi(argv[4]);
        double snr = atof(argv[5]);
        int nprb = argc > 6 ? atoi(argv[6]) : 52, slots = argc > 7 ? atoi(argv[7]) : 10;
        int algo = argc > 8 ? atoi(argv[8]) : 1, wiener = argc > 9 ? atoi(argv[9]) : 0;
        if (argc > 10)
            g_ds = atof(argv[10]);
        struct result R = run(NR, NL, qm, snr, nprb, slots, algo, wiener);
        print(NR, NL, qm, snr, algo, wiener, &R);
        return 0;
    }
    fprintf(stderr, "usage: eq_chain check | run NR NL QM SNR [NPRB [SLOTS [ALGO [WIENER [DS]]]]]\n");
    return 1;
}
