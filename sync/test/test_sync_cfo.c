/* CP-based CFO / timing estimation (cf32, cs16 against a double reference),
 * timing from the pilot phase slope. */
#include <string.h>
#include "ref.h"

#define NFFT 256
#define NCP 18
#define NSYM 14
#define NSC 180

static void ofdm(double *x, int nsym)
{
    double X[2 * NFFT], t[2 * NFFT];
    for (int s = 0; s < nsym; s++) {
        memset(X, 0, sizeof X);
        for (int k = -NSC / 2; k < NSC / 2; k++) {
            int b = (k + NFFT) % NFFT;
            if (!k) continue;
            X[2 * b] = (rnd_u64() & 1 ? 1 : -1) * sqrt(0.5);
            X[2 * b + 1] = (rnd_u64() & 1 ? 1 : -1) * sqrt(0.5);
        }
        dft_d(X, t, NFFT, +1);
        double *o = x + 2 * s * (NFFT + NCP);
        for (int i = 0; i < NFFT + NCP; i++) {
            int u = (i - NCP + NFFT) % NFFT;
            o[2 * i] = t[2 * u] / sqrt(NSC);
            o[2 * i + 1] = t[2 * u + 1] / sqrt(NSC);
        }
    }
}

/* double reference of the same estimator: gamma at the true CP start */
static double ref_cfo(const double *x, long start, int nsym)
{
    double gr = 0, gi = 0;
    for (int s = 0; s < nsym; s++)
        for (int k = 0; k < NCP; k++) {
            const double *a = x + 2 * (start + s * (NFFT + NCP) + k), *b = a + 2 * NFFT;
            gr += a[0] * b[0] + a[1] * b[1];
            gi += a[1] * b[0] - a[0] * b[1];
        }
    return -atan2(gi, gr) / PI2;
}

int main(int argc, char **argv)
{
    int trials = argc > 1 ? atoi(argv[1]) : 100;
    rnd_seed(4242);
    long n = (long)NSYM * (NFFT + NCP) + 100;
    double *x = malloc(sizeof(double) * 2 * n), *y = malloc(sizeof(double) * 2 * n);
    float *xf = malloc(sizeof(float) * 2 * n);
    int16_t *xs = malloc(sizeof(int16_t) * 2 * n);
    for (int mp = 0; mp < 2; mp++)
        for (int snr = 0; snr <= 20; snr += 10) {
            double e_f = 0, e_s = 0, e_r = 0, terr = 0;
            int tok = 0;
            for (int t = 0; t < trials; t++) {
                memset(x, 0, sizeof(double) * 2 * n);
                long off = 30 + (long)(rnd_u64() % 40);
                ofdm(x + 2 * off, NSYM - 1);
                if (mp) {
                    int d[3] = {0, 2, 5};
                    multipath(x, y, n, 3, d, 0.5);
                    memcpy(x, y, sizeof(double) * 2 * n);
                }
                double cfo = rnd_uni() - 0.5;   /* subcarriers */
                apply_cfo(x, n, cfo / NFFT, PI2 * rnd_uni());
                add_awgn(x, n, pow(10, -snr / 10.0));
                d2f(x, xf, n);
                d2s16(x, xs, n, 2000);
                struct dsp_sync_cp_est ef, es;
                dsp_sync_cp_cfo_cf32(xf, n, NFFT, NCP, NSYM - 2, &ef);
                dsp_sync_cp_cfo_cs16(xs, n, NFFT, NCP, NSYM - 2, &es);
                double r = ref_cfo(x, off, NSYM - 2);
                double df = remainder(ef.cfo - cfo, 1), ds = remainder(es.cfo - cfo, 1), dr = remainder(r - cfo, 1);
                e_f += df * df; e_s += ds * ds; e_r += dr * dr;
                long dt = labs(ef.pos - off);
                if (dt > (NFFT + NCP) / 2) dt = (NFFT + NCP) - dt;
                tok += dt <= (mp ? 6 : 3);
                terr += dt;
            }
            double rf = sqrt(e_f / trials), rs = sqrt(e_s / trials), rr = sqrt(e_r / trials);
            printf("CP CFO %s SNR %2d dB, %d symbols: rms error cf32 %.4f cs16 %.4f double-ref %.4f subcarriers;"
                   " CP timing within tolerance %d/%d\n", mp ? "3-tap" : "AWGN ", snr, NSYM - 2, rf, rs, rr, tok, trials);
            CHECK(rf < 1.3 * rr + 0.003 && rs < 1.3 * rr + 0.003, "CP CFO vs reference");
            CHECK(rf < (snr == 0 ? 0.03 : 0.012), "CP CFO rms %.4f", rf);
            CHECK(tok >= trials * 0.9, "CP timing");
        }
    /* timing from the pilot phase slope: DMRS every 2nd subcarrier */
    for (int snr = 0; snr <= 20; snr += 20) {
        double e2 = 0;
        for (int t = 0; t < trials; t++) {
            double d = (rnd_uni() - 0.5) * 40;   /* samples */
            int np = 136;
            float yv[2 * 136], xv[2 * 136];
            for (int i = 0; i < np; i++) {
                double a = -PI2 * (2 * i) * d / 1024, xr = rnd_u64() & 1 ? 1 : -1, xi = rnd_u64() & 1 ? 1 : -1;
                double hr = cos(a + 0.7), hi = sin(a + 0.7);
                double sg = sqrt(pow(10, -snr / 10.0));
                yv[2 * i] = (float)(hr * xr - hi * xi + sg * rnd_gauss());
                yv[2 * i + 1] = (float)(hr * xi + hi * xr + sg * rnd_gauss());
                xv[2 * i] = (float)xr;
                xv[2 * i + 1] = (float)xi;
            }
            double est = dsp_sync_delay_from_pilots(yv, xv, np, 2, 1024);
            e2 += (est - d) * (est - d);
        }
        double rms = sqrt(e2 / trials);
        printf("delay from DMRS phase slope (nfft 1024, spacing 2, 136 pilots), SNR %2d dB: rms %.3f samples\n", snr, rms);
        CHECK(rms < (snr ? 0.05 : 0.5), "delay rms");
    }
    free(x); free(y); free(xf); free(xs);
    printf("%s (%d failures)\n", ref_fail ? "FAILED" : "PASSED", ref_fail);
    return ref_fail != 0;
}
