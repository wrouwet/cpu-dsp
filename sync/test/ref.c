#include "ref.h"
#include <string.h>

int ref_fail;
static uint64_t rs = 0x9E3779B97F4A7C15ull;

void rnd_seed(uint64_t s) { rs = s ? s : 1; }
uint64_t rnd_u64(void)
{
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}
double rnd_uni(void) { return (rnd_u64() >> 11) * (1.0 / 9007199254740992.0); }
double rnd_gauss(void)
{
    double u = rnd_uni() + 1e-300, v = rnd_uni();
    return sqrt(-2 * log(u)) * cos(PI2 * v);
}

void add_awgn(double *x, long n, double n0)
{
    double s = sqrt(n0 / 2);
    for (long i = 0; i < 2 * n; i++) x[i] += s * rnd_gauss();
}

void multipath(const double *x, double *y, long n, int ntap, const int *delay, double decay)
{
    double hr[16], hi[16], p = 0;
    for (int i = 0; i < ntap; i++) {
        double a = pow(decay, i);
        hr[i] = rnd_gauss() * sqrt(a / 2);
        hi[i] = rnd_gauss() * sqrt(a / 2);
        p += hr[i] * hr[i] + hi[i] * hi[i];
    }
    p = 1 / sqrt(p);
    for (int i = 0; i < ntap; i++) { hr[i] *= p; hi[i] *= p; }
    for (long t = 0; t < n; t++) {
        double ar = 0, ai = 0;
        for (int i = 0; i < ntap; i++) {
            long s = t - delay[i];
            if (s < 0) continue;
            ar += hr[i] * x[2 * s] - hi[i] * x[2 * s + 1];
            ai += hr[i] * x[2 * s + 1] + hi[i] * x[2 * s];
        }
        y[2 * t] = ar;
        y[2 * t + 1] = ai;
    }
}

void apply_cfo(double *x, long n, double f, double phi)
{
    for (long t = 0; t < n; t++) {
        double a = PI2 * f * t + phi, c = cos(a), s = sin(a);
        double r = x[2 * t] * c - x[2 * t + 1] * s, i = x[2 * t] * s + x[2 * t + 1] * c;
        x[2 * t] = r;
        x[2 * t + 1] = i;
    }
}

void d2f(const double *x, float *y, long n)
{
    for (long i = 0; i < 2 * n; i++) y[i] = (float)x[i];
}

void d2s16(const double *x, int16_t *y, long n, double scale)
{
    for (long i = 0; i < 2 * n; i++) {
        long q = lrint(x[i] * scale);
        y[i] = (int16_t)(q > 32767 ? 32767 : q < -32768 ? -32768 : q);
    }
}

void dft_d(const double *x, double *X, int n, int sign)
{
    double *w = malloc(sizeof(double) * 2 * n);   /* e^{sign j 2 pi m / n} */
    for (int m = 0; m < n; m++) {
        w[2 * m] = cos(PI2 * m / n);
        w[2 * m + 1] = sign * sin(PI2 * m / n);
    }
    for (int k = 0; k < n; k++) {
        double ar = 0, ai = 0;
        for (int t = 0, m = 0; t < n; t++, m = (m + k) % n) {
            double c = w[2 * m], s = w[2 * m + 1];
            ar += x[2 * t] * c - x[2 * t + 1] * s;
            ai += x[2 * t] * s + x[2 * t + 1] * c;
        }
        X[2 * k] = ar;
        X[2 * k + 1] = ai;
    }
    free(w);
}

void filler(double *x, long n)
{
    for (long i = 0; i < 2 * n; i++) x[i] = rnd_gauss() * sqrt(0.5);
}

/* one OFDM symbol: grid row (240 SSB subcarriers, SSB subcarrier 120 at DC) */
static void ofdm_sym(int nfft, const double *row, double *out, int cp)
{
    double *X = calloc(2 * nfft, sizeof(double)), *x = calloc(2 * nfft, sizeof(double));
    for (int k = 0; k < 240; k++) {
        if (k - 120 < -nfft / 2 || k - 120 >= nfft / 2) continue;   /* outside the band */
        int b = ((k - 120) % nfft + nfft) % nfft;
        X[2 * b] = row[2 * k];
        X[2 * b + 1] = row[2 * k + 1];
    }
    dft_d(X, x, nfft, +1);
    double s = 1.0 / sqrt(240.0);   /* unit power per sample for a full SSB, ~ */
    for (int t = 0; t < nfft + cp; t++) {
        int u = (t - cp + nfft) % nfft;
        out[2 * t] = x[2 * u] * s;
        out[2 * t + 1] = x[2 * u + 1] * s;
    }
    free(X);
    free(x);
}

int nr_ssb_synth(int nfft, int ncellid, int issb_bar, double *out, double *grid)
{
    double g[4 * 240 * 2];
    memset(g, 0, sizeof g);
    int nid1 = ncellid / 3, nid2 = ncellid % 3, v = ncellid % 4;
    int8_t d[127];
    dsp_sync_nr_pss_seq(nid2, d);
    for (int n = 0; n < 127; n++) g[2 * (0 * 240 + 56 + n)] = d[n];
    dsp_sync_nr_sss_seq(nid1, nid2, d);
    for (int n = 0; n < 127; n++) g[2 * (2 * 240 + 56 + n)] = d[n];
    /* PBCH data: random QPSK; DMRS at 4i + v */
    uint32_t cinit = ((uint32_t)(issb_bar + 1) * (uint32_t)(ncellid / 4 + 1) << 11) +
                     ((uint32_t)(issb_bar + 1) << 6) + (uint32_t)(ncellid % 4);
    uint8_t c[288];
    dsp_sync_gold(cinit, 288, c);
    int m = 0;
    for (int l = 1; l <= 3; l++)
        for (int k = 0; k < 240; k++) {
            if (l == 2 && k >= 48 && k < 192) continue;
            double *e = g + 2 * (l * 240 + k);
            if ((k % 4) == v) {
                e[0] = (1 - 2 * c[2 * m]) / sqrt(2.0);
                e[1] = (1 - 2 * c[2 * m + 1]) / sqrt(2.0);
                m++;
            } else {
                e[0] = (rnd_u64() & 1 ? 1 : -1) / sqrt(2.0);
                e[1] = (rnd_u64() & 1 ? 1 : -1) / sqrt(2.0);
            }
        }
    if (grid) memcpy(grid, g, sizeof g);
    int cp = nfft * 9 / 128;
    for (int l = 0; l < 4; l++) ofdm_sym(nfft, g + 2 * 240 * l, out + 2 * l * (nfft + cp), cp);
    return cp;
}
