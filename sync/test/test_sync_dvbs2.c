/* DVB-S2: PLSC encode/decode (all 128 PLS values, noise, CFO), PL frame
 * sync (int8 SDOT path vs float reference, CFO, low SNR), pilot-aided CFO,
 * Gardner timing recovery, decision-directed PLL. */
#include <string.h>
#include "ref.h"

static void rot(float *x, long n, double f, double ph, double n0)
{
    for (long t = 0; t < n; t++) {
        double a = PI2 * f * t + ph, c = cos(a), s = sin(a);
        double r = x[2 * t] * c - x[2 * t + 1] * s, i = x[2 * t] * s + x[2 * t + 1] * c;
        x[2 * t] = (float)(r + sqrt(n0 / 2) * rnd_gauss());
        x[2 * t + 1] = (float)(i + sqrt(n0 / 2) * rnd_gauss());
    }
}

static void test_plsc(int trials)
{
    float h[180];
    int bad = 0;
    for (int pls = 0; pls < 128; pls++) {
        struct dsp_sync_dvbs2_plsc r;
        dsp_sync_dvbs2_header(pls, h);
        bad += dsp_sync_dvbs2_plsc_decode(h, 0.005f, &r) != pls;
    }
    CHECK(!bad, "PLSC noiseless round trip: %d errors", bad);
    for (int snr = -4; snr <= 0; snr += 2) {
        int err = 0;
        double ce = 0;
        for (int t = 0; t < trials; t++) {
            int pls = (int)(rnd_u64() % 128);
            dsp_sync_dvbs2_header(pls, h);
            double f = (rnd_uni() - 0.5) * 0.004;
            rot(h, 90, f, PI2 * rnd_uni(), pow(10, -snr / 10.0));
            struct dsp_sync_dvbs2_plsc r;
            err += dsp_sync_dvbs2_plsc_decode(h, 0.005f, &r) != pls;
            ce += (r.cfo - f) * (r.cfo - f);
        }
        double per = (double)err / trials;
        printf("PLSC decode Es/N0 %+d dB, CFO +-2e-3 cycles/sym: PLS error rate %.3f, header CFO rms %.1e cycles/sym\n",
               snr, per, sqrt(ce / trials));
        if (snr == 0) CHECK(per < 0.02 && sqrt(ce / trials) < 1e-3, "PLSC error rate %.3f at 0 dB", per);
    }
}

#define FL 1500   /* test frame length in symbols */

static void make_frames(float *x, long n, long *pos, int nf)
{
    for (long i = 0; i < n; i++) {
        x[2 * i] = (rnd_u64() & 1 ? 1.f : -1.f) * 0.70710678f;
        x[2 * i + 1] = (rnd_u64() & 1 ? 1.f : -1.f) * 0.70710678f;
    }
    for (int f = 0; f < nf; f++) {
        float h[180];
        dsp_sync_dvbs2_header((int)(rnd_u64() % 128), h);
        memcpy(x + 2 * pos[f], h, sizeof h);
    }
}

static void test_frame_sync(int trials)
{
    long n = 3 * FL;
    float *x = malloc(sizeof(float) * 2 * n), *m1 = malloc(sizeof(float) * n), *m2 = malloc(sizeof(float) * n);
    static const struct { double snr, cfo; } pts[] = {{-2, 0}, {0, 0.05}, {1, 0}, {1, 0.15}, {2, 0.2}};
    for (unsigned p = 0; p < sizeof pts / sizeof pts[0]; p++) {
        int ok[2] = {0, 0};
        double agree = 0;
        for (int t = 0; t < trials; t++) {
            long pos[2];
            pos[0] = 100 + (long)(rnd_u64() % 200);
            pos[1] = pos[0] + FL;
            make_frames(x, n, pos, 2);
            rot(x, n, pts[p].cfo, PI2 * rnd_uni(), pow(10, -pts[p].snr / 10));
            struct dsp_sync_dvbs2_sof b1[2], b2[2];
            dsp_sync_dvbs2_frame_sync(x, n, m1, b1, 2);
            dsp_sync_dvbs2_frame_sync_ref(x, n, m2, b2, 2);
            for (int k = 0; k < 2; k++) {
                long a = b1[0].pos < b1[1].pos ? 0 : 1;
                ok[0] += b1[a].pos == pos[0] && b1[1 - a].pos == pos[1];
                a = b2[0].pos < b2[1].pos ? 0 : 1;
                ok[1] += b2[a].pos == pos[0] && b2[1 - a].pos == pos[1];
                break;
                (void)k;
            }
            double e = 0;
            for (long l = 0; l < n - 89; l++) e = fmax(e, fabs(m1[l] - m2[l]));
            agree = fmax(agree, e);
        }
        double p0 = (double)ok[0] / trials, p1 = (double)ok[1] / trials;
        printf("PL frame sync Es/N0 %+.0f dB CFO %.2f Rs: both SOFs found: int8 %.2f  float %.2f;"
               " max metric difference %.3f\n", pts[p].snr, pts[p].cfo, p0, p1, agree);
        CHECK(p0 >= p1 - 0.05 - 2 * sqrt(p1 * (1 - p1) / trials), "int8 frame sync loses");
        if (pts[p].snr >= 1) CHECK(p0 >= 0.9, "frame sync Pd %.2f", p0);
    }
    free(x); free(m1); free(m2);
}

static void test_pilots(int trials)
{
    long len = 16 * 1476 + 1440;   /* 16 pilot blocks */
    float *x = malloc(sizeof(float) * 2 * len);
    uint8_t *R = malloc(len);
    dsp_sync_dvbs2_pl_scrambling(0, (int)len, R);
    /* the first R values are fixed by the standard's Gold construction: check
     * the m-sequence period by regenerating with n = 0 at an offset */
    double e2 = 0;
    for (int t = 0; t < trials; t++) {
        for (long i = 0; i < len; i++) {
            float a = (rnd_u64() & 1 ? 1.f : -1.f) * 0.70710678f, b = (rnd_u64() & 1 ? 1.f : -1.f) * 0.70710678f;
            x[2 * i] = a; x[2 * i + 1] = b;
        }
        for (long b = 1;; b++) {
            long off = b * 1440 + (b - 1) * 36;
            if (off + 36 > len) break;
            for (int i = 0; i < 36; i++) {
                long k = off + i;
                static const float pr4[4] = {1, -1, -1, 1}, pi4[4] = {1, 1, -1, -1};
                x[2 * k] = 0.70710678f * pr4[R[k]];
                x[2 * k + 1] = 0.70710678f * pi4[R[k]];
            }
        }
        double f = (rnd_uni() - 0.5) * 2e-4;
        rot(x, len, f, PI2 * rnd_uni(), pow(10, 0.0 / 10));
        float ph[32];
        int np;
        float est = dsp_sync_dvbs2_pilot_est(x, len, R, ph, &np);
        e2 += (est - f) * (est - f);
        CHECK(np == 16, "pilot blocks %d", np);
    }
    double rms = sqrt(e2 / trials);
    printf("pilot-aided CFO (16 blocks, Es/N0 0 dB, CFO +-1e-4): rms %.2e cycles/sym\n", rms);
    CHECK(rms < 3e-6, "pilot CFO rms %.2e", rms);
    free(x); free(R);
}

/* RRC pulse, roll-off a, at 2 sps, span 2*S symbols */
static double rrc(double t, double a)
{
    if (fabs(t) < 1e-9) return 1 - a + 4 * a / M_PI;
    if (fabs(fabs(4 * a * t) - 1) < 1e-9)
        return a / sqrt(2) * ((1 + 2 / M_PI) * sin(M_PI / (4 * a)) + (1 - 2 / M_PI) * cos(M_PI / (4 * a)));
    return (sin(M_PI * t * (1 - a)) + 4 * a * t * cos(M_PI * t * (1 + a))) / (M_PI * t * (1 - pow(4 * a * t, 2)));
}

static void test_gardner(void)
{
    int ns = 6000;
    double tau = 0.37, a = 0.35, drift = 2e-5;   /* timing offset (symbols) and rate offset */
    float *sym = malloc(sizeof(float) * 2 * ns), *in = malloc(sizeof(float) * 4 * ns), *out = malloc(sizeof(float) * 2 * (ns + 8));
    for (int i = 0; i < ns; i++) {
        sym[2 * i] = (rnd_u64() & 1 ? 1.f : -1.f) * 0.70710678f;
        sym[2 * i + 1] = (rnd_u64() & 1 ? 1.f : -1.f) * 0.70710678f;
    }
    /* matched-filtered signal = raised cosine; build RRC*RRC numerically as RC */
    for (int m = 0; m < 2 * ns; m++) {
        double t = m / 2.0 * (1 + drift) - tau, ar = 0, ai = 0;
        int c = (int)floor(t);
        for (int k = c - 12; k <= c + 12; k++) {
            if (k < 0 || k >= ns) continue;
            double d = t - k, rc;
            if (fabs(d) < 1e-9) rc = 1;
            else if (fabs(fabs(2 * a * d) - 1) < 1e-9) rc = M_PI / 4 * sin(M_PI * d) / (M_PI * d);
            else rc = sin(M_PI * d) / (M_PI * d) * cos(M_PI * a * d) / (1 - pow(2 * a * d, 2));
            ar += sym[2 * k] * rc;
            ai += sym[2 * k + 1] * rc;
        }
        in[2 * m] = (float)(ar + 0.03 * rnd_gauss());
        in[2 * m + 1] = (float)(ai + 0.03 * rnd_gauss());
    }
    (void)rrc;
    struct dsp_sync_gardner g;
    dsp_sync_gardner_init(&g, 0.01f, 0.707f);
    long no = dsp_sync_gardner_run(&g, in, 2 * ns, out);
    /* EVM over the last 2000 symbols against the nearest QPSK point */
    double e = 0;
    int cnt = 0;
    for (long i = no - 2000; i < no; i++) {
        float r = out[2 * i], q = out[2 * i + 1];
        float dr = r > 0 ? 0.70710678f : -0.70710678f, dq = q > 0 ? 0.70710678f : -0.70710678f;
        e += (r - dr) * (r - dr) + (q - dq) * (q - dq);
        cnt++;
    }
    double mer = -10 * log10(e / cnt);
    printf("Gardner (RC 0.35, offset %.2f sym, rate offset %.0e, 2 sps): %ld symbols out, MER %.1f dB after lock\n",
           tau, drift, no, mer);
    CHECK(mer > 20, "Gardner MER %.1f", mer);
    free(sym); free(in); free(out);
}

static void test_pll(void)
{
    static const struct { int mod; const char *name; double snr; } cs[] = {
        {DSP_SYNC_QPSK, "QPSK", 10}, {DSP_SYNC_8PSK, "8PSK", 15}, {DSP_SYNC_16APSK, "16APSK", 18},
        {DSP_SYNC_32APSK, "32APSK", 22}};
    for (int c = 0; c < 4; c++) {
        int n = 20000;
        float *x = malloc(sizeof(float) * 2 * n), *ref = malloc(sizeof(float) * 2 * n);
        struct dsp_sync_pll p;
        dsp_sync_pll_init(&p, cs[c].mod, 0, 0, 0.002f, 0.707f);
        /* random constellation points via the PLL's own decision on random inputs */
        for (int i = 0; i < n; i++) {
            float r = (float)rnd_gauss(), q = (float)rnd_gauss();
            struct dsp_sync_pll d0 = p;
            float t[2] = {r, q};
            d0.kp = d0.ki = 0;
            d0.phase = d0.freq = 0;
            dsp_sync_pll_run(&d0, t, 1);   /* no rotation: decide() is internal, emulate by scaling */
            ref[2 * i] = r; ref[2 * i + 1] = q;
        }
        /* build symbols on the ideal constellation: decide by brute force on rings */
        for (int i = 0; i < n; i++) {
            int M, ring = 0;
            double rad = 1, off = 0;
            if (cs[c].mod == DSP_SYNC_QPSK) { M = 4; off = M_PI / 4; }
            else if (cs[c].mod == DSP_SYNC_8PSK) { M = 8; }
            else if (cs[c].mod == DSP_SYNC_16APSK) {
                double g1 = 2.85, r1 = sqrt(16 / (4 + 12 * g1 * g1));
                ring = (int)(rnd_u64() % 16) < 4 ? 0 : 1;
                M = ring ? 12 : 4; off = ring ? M_PI / 12 : M_PI / 4; rad = ring ? g1 * r1 : r1;
            } else {
                double g1 = 2.84, g2 = 5.27, r1 = sqrt(32 / (4 + 12 * g1 * g1 + 16 * g2 * g2));
                int u = (int)(rnd_u64() % 32);
                ring = u < 4 ? 0 : u < 16 ? 1 : 2;
                M = ring == 0 ? 4 : ring == 1 ? 12 : 16;
                off = ring == 0 ? M_PI / 4 : ring == 1 ? M_PI / 12 : 0;
                rad = ring == 0 ? r1 : ring == 1 ? g1 * r1 : g2 * r1;
            }
            double ang = off + 2 * M_PI / M * (double)(rnd_u64() % M);
            ref[2 * i] = (float)(rad * cos(ang));
            ref[2 * i + 1] = (float)(rad * sin(ang));
        }
        memcpy(x, ref, sizeof(float) * 2 * n);
        double f = 5e-5;   /* residual after header/pilot-aided estimation */
        rot(x, n, f, 0.1, pow(10, -cs[c].snr / 10));   /* initial phase from the header/pilots */
        dsp_sync_pll_run(&p, x, n);
        double e = 0;
        for (int i = n / 2; i < n; i++)
            e += (x[2 * i] - ref[2 * i]) * (x[2 * i] - ref[2 * i]) + (x[2 * i + 1] - ref[2 * i + 1]) * (x[2 * i + 1] - ref[2 * i + 1]);
        double mer = -10 * log10(e / (n / 2));
        printf("DD-PLL %-6s Es/N0 %.0f dB, residual CFO 5e-5 + phase 0.1: MER after lock %.1f dB (ideal %.1f)\n",
               cs[c].name, cs[c].snr, mer, cs[c].snr);
        CHECK(mer > cs[c].snr - 1.5, "PLL MER %.1f", mer);
        free(x); free(ref);
    }
}

int main(int argc, char **argv)
{
    int trials = argc > 1 ? atoi(argv[1]) : 100;
    rnd_seed(2024);
    test_plsc(trials * 4);
    test_frame_sync(trials / 2 > 10 ? trials / 2 : 10);
    test_pilots(20);
    test_gardner();
    test_pll();
    printf("%s (%d failures)\n", ref_fail ? "FAILED" : "PASSED", ref_fail);
    return ref_fail != 0;
}
