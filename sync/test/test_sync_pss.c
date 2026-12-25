/* PSS search: detection probability at a fixed false-alarm rate, timing
 * error, fine CFO error; int8 SDOT path and float FFT path against a
 * double-precision reference correlator, with AWGN, multipath and CFO.
 *
 *   test_sync_pss [trials]     (default 60 per point; sampled for qemu) */
#include <string.h>
#include "ref.h"
#include "sync_internal.h"

#define NFFT 128
#define FS 1.92e6
#define NWIN 3000   /* samples per trial (1.6 ms) */

static double rep_d[3][2 * NFFT];

static void make_rep(void)
{
    for (int h = 0; h < 3; h++) {
        int8_t d[127];
        dsp_sync_nr_pss_seq(h, d);
        double X[2 * NFFT] = {0};
        for (int n = 0; n < 127; n++) {
            int k = ((-64 + n) % NFFT + NFFT) % NFFT;
            X[2 * k] = d[n];
        }
        dft_d(X, rep_d[h], NFFT, +1);
        double e = 0;
        for (int i = 0; i < 2 * NFFT; i++) e += rep_d[h][i] * rep_d[h][i];
        for (int i = 0; i < 2 * NFFT; i++) rep_d[h][i] /= sqrt(e);
    }
}

/* double reference: same metric definition (nseg segments) */
static void ref_search(const double *x, long n, int nseg, struct dsp_sync_pss_peak *b)
{
    long nl = n - NFFT + 1;
    int ls = NFFT / nseg;
    for (int h = 0; h < 3; h++) { b[h].metric = -1; b[h].nid2 = h; }
    for (long l = 0; l < nl; l++) {
        double ex = 0;
        for (int k = 0; k < NFFT; k++) ex += x[2 * (l + k)] * x[2 * (l + k)] + x[2 * (l + k) + 1] * x[2 * (l + k) + 1];
        for (int h = 0; h < 3; h++) {
            double m = 0;
            for (int s = 0; s < nseg; s++) {
                double cr = 0, ci = 0;
                for (int k = s * ls; k < (s + 1) * ls; k++) {
                    double xr = x[2 * (l + k)], xi = x[2 * (l + k) + 1], pr = rep_d[h][2 * k], pi = rep_d[h][2 * k + 1];
                    cr += xr * pr + xi * pi;
                    ci += xi * pr - xr * pi;
                }
                m += cr * cr + ci * ci;
            }
            m = ex > 0 ? m * nseg / ex : 0;
            if (m > b[h].metric) { b[h].metric = (float)m; b[h].pos = l; }
        }
    }
}

struct trial { int ok[3]; float met[3]; double cfo_err; };

/* one trial: returns per method (0 direct, 1 fft, 2 ref) best metric and
 * whether nid2 and timing (within tol) are right */
static void run_trial(dsp_sync_pss *pd, dsp_sync_pss *pf, int nseg, double snr_db, double cfo_hz,
                      int mp, int signal, struct trial *t)
{
    static double x[2 * NWIN], y[2 * NWIN], ssb[2 * 4 * (NFFT + 16)];
    static int16_t xs[2 * NWIN];
    int cell = (int)(rnd_u64() % 1008), nid2 = cell % 3;
    memset(x, 0, sizeof x);
    int cp = nr_ssb_synth(NFFT, cell, 0, ssb, NULL);
    long ns = 4 * (NFFT + cp);
    long off = 200 + (long)(rnd_u64() % (NWIN - ns - 400));
    double ps = 0;
    for (long i = cp; i < cp + NFFT; i++) ps += ssb[2 * i] * ssb[2 * i] + ssb[2 * i + 1] * ssb[2 * i + 1];
    ps /= NFFT;   /* PSS symbol power */
    if (signal)
        for (long i = 0; i < 2 * ns; i++) x[2 * off + i] = ssb[i] / sqrt(ps);
    int delays[3] = {0, 3, 7};
    if (mp) { multipath(x, y, NWIN, 3, delays, 0.5); memcpy(x, y, sizeof x); }
    apply_cfo(x, NWIN, cfo_hz / FS, PI2 * rnd_uni());
    add_awgn(x, NWIN, pow(10, -snr_db / 10));
    d2s16(x, xs, NWIN, 1500.0);
    long truth = off + cp;
    int tol = mp ? 8 : 1;
    struct dsp_sync_pss_peak b[3][3];
    dsp_sync_pss_correlate(pd, xs, NWIN, NULL, b[0]);
    dsp_sync_pss_correlate(pf, xs, NWIN, NULL, b[1]);
    ref_search(x, NWIN, nseg, b[2]);
    for (int m = 0; m < 3; m++) {
        int bh = 0;
        for (int h = 1; h < 3; h++) if (b[m][h].metric > b[m][bh].metric) bh = h;
        t->met[m] = b[m][bh].metric;
        t->ok[m] = bh == nid2 && labs(b[m][bh].pos - truth) <= tol;
    }
    t->cfo_err = b[0][nid2].cfo_hz - cfo_hz;
}

static int cmpf(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    int trials = argc > 1 ? atoi(argv[1]) : 40;
    make_rep();
    rnd_seed(12345);
    printf("NR PSS search, nfft %d at %.2f Msps, %d-sample windows, %d trials per point\n", NFFT,
           FS / 1e6, NWIN, trials);
    for (int nseg = 1; nseg <= 4; nseg *= 4) {
        struct dsp_sync_pss_cfg c = {.rat = DSP_SYNC_NR, .nfft = NFFT, .fs = FS,
                                     .k0 = DSP_SYNC_K0_DEFAULT, .nseg = nseg, .method = DSP_SYNC_PSS_DIRECT};
        dsp_sync_pss *pd = dsp_sync_pss_new(&c);
        c.method = DSP_SYNC_PSS_FFT;
        dsp_sync_pss *pf = dsp_sync_pss_new(&c);
        CHECK(pd && pf, "pss_new");
        /* false-alarm threshold: 95th percentile of the noise-only best metric */
        int nfa = trials;
        float *fa[3];
        for (int m = 0; m < 3; m++) fa[m] = malloc(sizeof(float) * nfa);
        for (int i = 0; i < nfa; i++) {
            struct trial t;
            run_trial(pd, pf, nseg, 0, 0, 0, 0, &t);
            for (int m = 0; m < 3; m++) fa[m][i] = t.met[m];
        }
        float thr[3];
        for (int m = 0; m < 3; m++) {
            qsort(fa[m], nfa, sizeof(float), cmpf);
            thr[m] = fa[m][(int)(0.95 * nfa)];
            free(fa[m]);
        }
        printf("nseg %d: noise-only 95%% metric: int8 %.4f  fft %.4f  double %.4f\n", nseg, thr[0], thr[1], thr[2]);
        CHECK(fabsf(thr[0] - thr[2]) < 0.15f * thr[2], "int8 noise metric differs from double");
        static const struct { double snr, cfo; int mp; } pts[] = {
            {-12, 0, 0}, {-9, 0, 0}, {-6, 0, 0}, {-9, 0, 1}, {-6, 0, 1}, {-6, 5000, 0}, {-3, 7000, 1},
        };
        for (unsigned p = 0; p < sizeof pts / sizeof pts[0]; p++) {
            int det[3] = {0, 0, 0};
            double ce = 0;
            int nce = 0;
            for (int i = 0; i < trials; i++) {
                struct trial t;
                run_trial(pd, pf, nseg, pts[p].snr, pts[p].cfo, pts[p].mp, 1, &t);
                for (int m = 0; m < 3; m++) det[m] += t.ok[m] && t.met[m] > thr[m];
                if (t.ok[0]) { ce += t.cfo_err * t.cfo_err; nce++; }
            }
            double pd0 = (double)det[0] / trials, pd1 = (double)det[1] / trials, pd2 = (double)det[2] / trials;
            printf("  SNR %5.1f dB CFO %5.0f Hz %s: Pd int8 %.2f  fft %.2f  double %.2f   CFO rms %6.0f Hz\n",
                   pts[p].snr, pts[p].cfo, pts[p].mp ? "3-tap" : "AWGN ", pd0, pd1, pd2,
                   nce ? sqrt(ce / nce) : -1.0);
            /* fixed point loses nothing material: within 2 sigma of binomial noise + 0.05 */
            double tol = 0.05 + 2 * sqrt(pd2 * (1 - pd2) / trials);
            CHECK(pd0 >= pd2 - tol, "int8 Pd %.2f vs double %.2f", pd0, pd2);
            CHECK(pd1 >= pd2 - tol, "fft Pd %.2f vs double %.2f", pd1, pd2);
            if (pts[p].snr >= -6 && pts[p].cfo == 0 && !pts[p].mp && nseg == 1) CHECK(pd0 >= 0.9, "Pd at -6 dB: %.2f", pd0);
            if (pts[p].cfo >= 5000 && nseg == 4) CHECK(pd0 >= 0.8, "Pd with CFO, nseg 4: %.2f", pd0);
        }
        dsp_sync_pss_free(pd);
        dsp_sync_pss_free(pf);
    }
    /* fine CFO accuracy at moderate SNR */
    {
        struct dsp_sync_pss_cfg c = {.rat = DSP_SYNC_NR, .nfft = NFFT, .fs = FS, .k0 = DSP_SYNC_K0_DEFAULT, .nseg = 2};
        dsp_sync_pss *p = dsp_sync_pss_new(&c);
        for (int snr = 0; snr <= 20; snr += 10) {
            double e2 = 0;
            int n = 0;
            for (int i = 0; i < trials; i++) {
                struct trial t;
                double cfo = (rnd_uni() - 0.5) * 14000;
                run_trial(p, p, 2, snr, cfo, 0, 1, &t);
                if (t.ok[0]) { e2 += t.cfo_err * t.cfo_err; n++; }
            }
            double rms = n ? sqrt(e2 / n) : 1e9;
            printf("fine CFO (PSS halves), CFO uniform +-7 kHz, SNR %2d dB: rms error %.0f Hz (%.3f SCS)\n", snr,
                   rms, rms / 15000);
            CHECK(rms < (snr == 0 ? 900 : snr == 10 ? 300 : 100), "CFO rms %.0f at %d dB", rms, snr);
        }
        dsp_sync_pss_free(p);
    }
    /* LTE PSS sanity: correct nid2 and timing at 0 dB */
    {
        struct dsp_sync_pss_cfg c = {.rat = DSP_SYNC_LTE, .nfft = 128, .fs = 1.92e6, .nseg = 1};
        dsp_sync_pss *p = dsp_sync_pss_new(&c);
        int ok = 0;
        for (int i = 0; i < 20; i++) {
            static double x[2 * 2000];
            static int16_t xs[2 * 2000];
            int nid2 = (int)(rnd_u64() % 3);
            float d[124];
            dsp_sync_lte_pss_seq(nid2, d);
            double X[256] = {0}, td[256];
            for (int n = 0; n < 62; n++) {
                int k = n < 31 ? n - 31 : n - 30;
                k = (k + 128) % 128;
                X[2 * k] = d[2 * n];
                X[2 * k + 1] = d[2 * n + 1];
            }
            dft_d(X, td, 128, +1);
            filler(x, 2000);
            for (int k = 0; k < 2000 * 2; k++) x[k] *= 0.1;
            long off = 500 + (long)(rnd_u64() % 800);
            for (int k = 0; k < 256; k++) x[2 * off + k] += td[k] / sqrt(62.0);
            add_awgn(x, 2000, 1.0 * 62 / 128);
            d2s16(x, xs, 2000, 3000);
            struct dsp_sync_pss_peak b[3];
            dsp_sync_pss_correlate(p, xs, 2000, NULL, b);
            int bh = 0;
            for (int h = 1; h < 3; h++) if (b[h].metric > b[bh].metric) bh = h;
            ok += bh == nid2 && b[bh].pos == off;
        }
        printf("LTE PSS at 0 dB: %d/20 correct\n", ok);
        CHECK(ok >= 18, "LTE PSS");
        dsp_sync_pss_free(p);
    }
    printf("%s (%d failures)\n", ref_fail ? "FAILED" : "PASSED", ref_fail);
    return ref_fail != 0;
}
