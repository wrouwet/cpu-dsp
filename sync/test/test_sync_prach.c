/* PRACH: detection probability, false alarms and timing error for long
 * (L = 839) and short (L = 139) sequences, AWGN and multipath, 2 antennas. */
#include <string.h>
#include "ref.h"

struct cfg { int L, ncs, nroots, nrep; double scs; const char *name; };

static void gen(const struct cfg *c, const int *u, int pre, double delay, int mp, double snr, int nant,
                float *y)
{
    int per = c->ncs ? c->L / c->ncs : 1, r = pre / per, v = pre % per, L = c->L;
    float *X = malloc(sizeof(float) * 2 * L);
    dsp_sync_zc_dft(u[r], L, X);
    double g = 1 / sqrt((double)L);   /* unit power per RE */
    double n0 = pow(10, -snr / 10);
    for (int a = 0; a < nant; a++) {
        double tr[3], ti[3], td[3] = {0, 1.3, 3.1};
        int nt = mp ? 3 : 1;
        double p = 0;
        for (int i = 0; i < nt; i++) {
            tr[i] = mp ? rnd_gauss() * pow(0.6, i) : 1;
            ti[i] = mp ? rnd_gauss() * pow(0.6, i) : 0;
            if (!mp) { double ph = PI2 * rnd_uni(); tr[i] = cos(ph); ti[i] = sin(ph); }
            p += tr[i] * tr[i] + ti[i] * ti[i];
        }
        for (int i = 0; i < nt; i++) { tr[i] /= sqrt(p); ti[i] /= sqrt(p); }
        for (int rep = 0; rep < c->nrep; rep++)
            for (int k = 0; k < L; k++) {
                double hr = 0, hi = 0;
                for (int i = 0; i < nt; i++) {
                    double ph = PI2 * k * ((double)v * c->ncs - delay - td[i]) / L;
                    hr += tr[i] * cos(ph) - ti[i] * sin(ph);
                    hi += tr[i] * sin(ph) + ti[i] * cos(ph);
                }
                double xr = X[2 * k] * g, xi = X[2 * k + 1] * g;
                float *o = y + 2L * L * (a * c->nrep + rep) + 2 * k;
                o[0] = (float)((pre >= 0 ? xr * hr - xi * hi : 0) + sqrt(n0 / 2) * rnd_gauss());
                o[1] = (float)((pre >= 0 ? xr * hi + xi * hr : 0) + sqrt(n0 / 2) * rnd_gauss());
            }
    }
    free(X);
}

int main(int argc, char **argv)
{
    int trials = argc > 1 ? atoi(argv[1]) : 100;
    rnd_seed(99);
    static const struct cfg cfgs[] = {
        {839, 13, 1, 1, 1250, "L=839 N_CS=13 (format 0)"},
        {839, 119, 10, 1, 1250, "L=839 N_CS=119 (format 0, 10 roots)"},
        {139, 23, 11, 2, 30000, "L=139 N_CS=23 (format A2-like, 2 reps, 11 roots)"},
    };
    int u[16];
    for (int i = 0; i < 16; i++) u[i] = 1 + 7 * i;
    for (unsigned ci = 0; ci < sizeof cfgs / sizeof cfgs[0]; ci++) {
        const struct cfg *c = &cfgs[ci];
        struct dsp_sync_prach_cfg pc = {.L = c->L, .ncs = c->ncs, .nroots = c->nroots, .u = u, .npreambles = 64,
                                        .scs = c->scs};
        dsp_sync_prach *p = dsp_sync_prach_new(&pc);
        CHECK(p != NULL, "prach_new");
        if (!p) continue;
        int nant = 2, L = c->L;
        float *y = malloc(sizeof(float) * 2 * L * nant * c->nrep);
        struct dsp_sync_prach_det det[64];
        /* false alarms: noise only */
        int fa = 0, nfa = trials;
        for (int t = 0; t < nfa; t++) {
            gen(c, u, -1, 0, 0, 0, nant, y);
            fa += dsp_sync_prach_detect(p, y, nant, c->nrep, det, 64);
        }
        double pfa = (double)fa / (nfa * 64.0);
        printf("%s: threshold %.1f (Gamma(%d), pfa 1e-3/preamble): false alarms %d in %d occasions (%.1e per preamble)\n",
               c->name, dsp_sync_prach_threshold(p), nant, fa, nfa, pfa);
        CHECK(pfa < 5e-3, "false alarm rate %.2e", pfa);
        double snrs[2] = {c->L == 839 ? -16.0 : -9.0, c->L == 839 ? -13.0 : -6.0};
        for (int mp = 0; mp < 2; mp++)
            for (int si = 0; si < 2; si++) {
                int ok = 0, wrong = 0;
                double te = 0;
                for (int t = 0; t < trials; t++) {
                    int pre = (int)(rnd_u64() % 64);
                    double maxd = c->ncs - (mp ? 5.0 : 1.0);
                    double d = rnd_uni() * maxd;
                    gen(c, u, pre, d, mp, snrs[si], nant, y);
                    int nd = dsp_sync_prach_detect(p, y, nant, c->nrep, det, 64);
                    int hit = 0;
                    for (int i = 0; i < nd; i++) {
                        if (det[i].preamble == pre) {
                            hit = 1;
                            double e = det[i].delay - d;
                            te += e * e;
                        } else wrong++;
                    }
                    ok += hit;
                }
                double pd = (double)ok / trials, rms = ok ? sqrt(te / ok) : -1;
                printf("  %s SNR %5.1f dB: Pd %.2f, other preambles reported %d, delay rms %.2f samples (%.2f us)\n",
                       mp ? "3-tap" : "AWGN ", snrs[si], pd, wrong, rms, rms / (L * c->scs) * 1e6);
                if (si == 1) CHECK(pd >= 0.95, "Pd %.2f", pd);
                if (!mp && si == 1) CHECK(rms < 0.3, "delay rms %.2f", rms);
            }
        int ta = dsp_sync_nr_ta(1e-6f, 1);
        CHECK(ta == 4 || ta == 3, "TA units for 1 us at 30 kHz: %d", ta);
        free(y);
        dsp_sync_prach_free(p);
    }
    printf("%s (%d failures)\n", ref_fail ? "FAILED" : "PASSED", ref_fail);
    return ref_fail != 0;
}
