/* Resamplers and RRC: against a double-precision cascade built from the
 * designs, streaming (random block sizes) against one call, passband
 * gain, stopband/image rejection, delay/phase, cs16 against cf32. */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/filter.h"
#include "filt_int.h"
#include "ref.h"

#define NIN 4096

static void *amem(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 16))
        return NULL;
    return p;
}

/* stage list: 'D'/'I' + HB index (0 = HB1), 'R' + rational index */
struct rcase { int up, down; const char *plan; };
static const struct rcase cases[] = {
    { 1, 2, "D0" }, { 1, 4, "D1 D0" }, { 1, 8, "D2 D1 D0" }, { 1, 16, "D3 D2 D1 D0" },
    { 2, 1, "I0" }, { 4, 1, "I0 I1" }, { 8, 1, "I0 I1 I2" }, { 16, 1, "I0 I1 I2 I3" },
    { 3, 4, "R0" }, { 4, 3, "R1" }, { 2, 3, "R2" }, { 3, 2, "R3" }, { 4, 5, "R4" }, { 5, 4, "R5" },
    { 3, 8, "D0 R0" }, { 3, 32, "D2 D1 D0 R0" }, { 5, 8, "R5 D0" }, { 6, 1, "R3 I0 I1" },
    { 2304, 3072, "R0" }, { 1, 1, "" },
};

/* double reference of one stage over a whole signal */
static size_t ref_stage(char kind, int idx, const double *x, size_t nx, double *y, size_t ny_max)
{
    int L, M, nh;
    double *h;
    if (kind == 'D' || kind == 'I') {
        const struct filt_hb_design *d = &filt_hb_designs[idx];
        nh = 4 * d->K - 1;
        h = calloc((size_t)nh, sizeof(double));
        for (int j = 0; j < 2 * d->K; j++)
            h[2 * j] = d->g[j];
        h[2 * d->K - 1] = 0.5;
        L = kind == 'I' ? 2 : 1;
        M = kind == 'D' ? 2 : 1;
        if (kind == 'I')
            for (int i = 0; i < nh; i++)
                h[i] *= 2;
    } else {
        const struct filt_rat_design *d = &filt_rat_designs[idx];
        L = d->L;
        M = d->M;
        nh = d->L * d->T;
        h = malloc(sizeof(double) * nh);
        for (int i = 0; i < nh; i++)
            h[i] = d->h[i];
    }
    size_t ny = (nx * L) / M;
    if (ny > ny_max)
        ny = ny_max;
    ref_resample(x, nx, y, ny, h, nh, L, M);
    free(h);
    return ny;
}

static void test_case(const struct rcase *c, int cpu)
{
    size_t sz = dsp_filt_resamp_size(c->up, c->down, DSP_FILT_CF32);
    CHECK(sz > 0, "%d/%d unsupported", c->up, c->down);
    if (!sz)
        return;
    void *m = amem(sz);
    dsp_filt_resamp *r = dsp_filt_resamp_init(m, c->up, c->down, DSP_FILT_CF32);
    dsp_filt_resamp_set_cpu(r, (dsp_filt_cpu)cpu);
    size_t cap = dsp_filt_resamp_max_out(r, NIN);
    float *x = malloc(8 * NIN), *y = malloc(8 * cap), *y2 = malloc(8 * cap);
    for (int i = 0; i < 2 * NIN; i++)
        x[i] = (float)(grand() * 0.3);

    /* one call */
    size_t ny = dsp_filt_resamp_cf32(r, x, NIN, y);
    CHECK(ny <= cap, "%d/%d: %zu outputs > max_out %zu", c->up, c->down, ny, cap);

    /* double cascade */
    size_t nmax = (size_t)NIN * 16 * 2 + 64;
    double *a = malloc(sizeof(double) * 2 * nmax), *b = malloc(sizeof(double) * 2 * nmax);
    for (int i = 0; i < 2 * NIN; i++)
        a[i] = x[i];
    size_t na = NIN;
    for (const char *p = c->plan; *p;) {
        char kind = p[0];
        int idx = p[1] - '0';
        na = ref_stage(kind, idx, a, na, b, nmax);
        double *t = a; a = b; b = t;
        p += 2;
        while (*p == ' ')
            p++;
    }
    size_t ncmp = ny < na ? ny : na;
    CHECK(ny + 64 * (size_t)c->up > na && ny <= na + 1, "%d/%d: %zu outputs, reference %zu",
          c->up, c->down, ny, na);
    double s = snr_db(y, a, ncmp);
    CHECK(s > 110, "%d/%d cpu %d: SNR vs double cascade %.1f dB", c->up, c->down, cpu, s);

    /* streaming in random blocks */
    dsp_filt_resamp_reset(r);
    size_t n2 = 0;
    for (size_t i = 0; i < NIN;) {
        size_t bl = 1 + rnd() % ((rnd() & 1) ? 9 : 1500);
        if (bl > NIN - i)
            bl = NIN - i;
        size_t mo = dsp_filt_resamp_max_out(r, bl);
        size_t got = dsp_filt_resamp_cf32(r, x + 2 * i, bl, y2 + 2 * n2);
        CHECK(got <= mo, "%d/%d: block of %zu gave %zu > %zu", c->up, c->down, bl, got, mo);
        n2 += got;
        i += bl;
    }
    CHECK(n2 == ny, "%d/%d: streaming gave %zu outputs, one call %zu", c->up, c->down, n2, ny);
    double e = 0, p = 0;
    for (size_t i = 0; i < 2 * (n2 < ny ? n2 : ny); i++) {
        e += (y2[i] - y[i]) * (double)(y2[i] - y[i]);
        p += (double)y[i] * y[i];
    }
    CHECK(e <= p * 1e-12, "%d/%d: streaming differs from one call (%.3g)", c->up, c->down, e / p);

    /* tones: passband gain and delay, rejection */
    double ratio = (double)c->up / c->down, fmin_ = ratio < 1 ? ratio : 1;   /* in fs_in */
    double D = dsp_filt_resamp_delay(r);
    for (int t = 0; t < 2; t++) {
        double f = t == 0 ? 0.37 * fmin_ : (ratio < 1 ? 0.5 - 0.02 : 0.37);   /* cycles per input sample */
        if (ratio == 1 && t == 1)
            break;
        dsp_filt_resamp_reset(r);
        for (int i = 0; i < NIN; i++) {
            x[2 * i] = (float)cos(2 * M_PI * f * i);
            x[2 * i + 1] = (float)sin(2 * M_PI * f * i);
        }
        ny = dsp_filt_resamp_cf32(r, x, NIN, y);
        size_t o0 = (size_t)((D + 400) * ratio) + 8;
        if (t == 0) {
            double emax = 0;
            for (size_t o = o0; o < ny; o++) {
                double ph = 2 * M_PI * f * (o / ratio - D);
                double complex ex = cexp(I * ph), got = y[2 * o] + I * y[2 * o + 1];
                double d = cabs(got - ex);
                if (d > emax)
                    emax = d;
            }
            CHECK(emax < 3e-3, "%d/%d: passband tone error %.2e (delay %.3f)", c->up, c->down, emax, D);
        } else if (ratio < 1) {
            /* f near fs_in/2 aliases into the output band: must be gone */
            double pw = 0;
            for (size_t o = o0; o < ny; o++)
                pw += y[2 * o] * y[2 * o] + y[2 * o + 1] * y[2 * o + 1];
            pw /= (double)(ny - o0);
            CHECK(10 * log10(pw + 1e-30) < -78, "%d/%d: alias rejection %.1f dB", c->up, c->down, 10 * log10(pw));
        } else {
            /* interpolation: power at the first image fs_in - f (output cycles) */
            /* Blackman-Harris window: the passband tone's leakage stays far below */
            double complex acc = 0;
            double fo = (1.0 - f) / ratio, ws = 0;
            size_t L = ny - o0;
            for (size_t o = o0; o < ny; o++) {
                double a = 2 * M_PI * (double)(o - o0) / (double)(L - 1);
                double wv = 0.35875 - 0.48829 * cos(a) + 0.14128 * cos(2 * a) - 0.01168 * cos(3 * a);
                acc += wv * (y[2 * o] + I * y[2 * o + 1]) * cexp(-I * 2 * M_PI * fo * o);
                ws += wv;
            }
            double pw = pow(cabs(acc) / ws, 2);
            CHECK(10 * log10(pw + 1e-30) < -78, "%d/%d: image rejection %.1f dB", c->up, c->down, 10 * log10(pw));
        }
    }

    /* cs16 object = cf32 kernels between exact conversions */
    void *m16 = amem(dsp_filt_resamp_size(c->up, c->down, DSP_FILT_CS16));
    dsp_filt_resamp *r16 = dsp_filt_resamp_init(m16, c->up, c->down, DSP_FILT_CS16);
    dsp_filt_resamp_set_cpu(r16, (dsp_filt_cpu)cpu);
    int16_t *x16 = malloc(4 * NIN), *y16 = malloc(4 * cap), *yc = malloc(4 * cap);
    for (int i = 0; i < 2 * NIN; i++)
        x16[i] = (int16_t)lrint(fmax(-32768, fmin(32767, grand() * 6000)));
    dsp_filt_cs16_to_cf32(x16, x, NIN, 1.0f / 32768);
    dsp_filt_resamp_reset(r);
    ny = dsp_filt_resamp_cf32(r, x, NIN, y);
    dsp_filt_cf32_to_cs16(y, yc, ny, 32768.0f);
    size_t n16 = dsp_filt_resamp_cs16(r16, x16, NIN, y16);
    CHECK(n16 == ny && !memcmp(y16, yc, 4 * ny), "%d/%d: cs16 path differs from cf32 + conversion",
          c->up, c->down);
    free(m16); free(x16); free(y16); free(yc);
    free(m); free(x); free(y); free(y2); free(a); free(b);
}

static void test_rrc(float ro, int sps, int cpu)
{
    float taps[400];
    int nt = dsp_filt_rrc_taps(ro, sps, taps, 400);
    CHECK(nt > 0, "rrc %.2f sps %d", ro, sps);
    int span = (nt - 1) / sps;
    void *mt = amem(dsp_filt_rrc_size(ro, sps, DSP_FILT_RRC_TX, DSP_FILT_CF32));
    void *mr = amem(dsp_filt_rrc_size(ro, sps, DSP_FILT_RRC_RX_DECIM, DSP_FILT_CF32));
    void *mf = amem(dsp_filt_rrc_size(ro, sps, DSP_FILT_RRC_RX, DSP_FILT_CF32));
    dsp_filt_resamp *tx = dsp_filt_rrc_init(mt, ro, sps, DSP_FILT_RRC_TX, DSP_FILT_CF32);
    dsp_filt_resamp *rx = dsp_filt_rrc_init(mr, ro, sps, DSP_FILT_RRC_RX_DECIM, DSP_FILT_CF32);
    dsp_filt_resamp *rf = dsp_filt_rrc_init(mf, ro, sps, DSP_FILT_RRC_RX, DSP_FILT_CF32);
    dsp_filt_resamp_set_cpu(tx, (dsp_filt_cpu)cpu);
    dsp_filt_resamp_set_cpu(rx, (dsp_filt_cpu)cpu);
    dsp_filt_resamp_set_cpu(rf, (dsp_filt_cpu)cpu);
    int ns = 2000;
    float *s = malloc(8 * ns), *u = malloc(8 * ns * sps + 64), *v = malloc(8 * ns + 64), *w = malloc(8 * ns * sps + 64);
    for (int i = 0; i < 2 * ns; i++)
        s[i] = (rnd() & 1) ? (float)M_SQRT1_2 : (float)-M_SQRT1_2;
    size_t nu = 0;
    for (int i = 0; i < ns;) {      /* TX in random blocks */
        int b = 1 + (int)(rnd() % 100);
        if (b > ns - i)
            b = ns - i;
        nu += dsp_filt_resamp_cf32(tx, s + 2 * i, (size_t)b, u + 2 * nu);
        i += b;
    }
    CHECK(nu == (size_t)ns * sps, "rrc tx count %zu", nu);
    size_t nv = dsp_filt_resamp_cf32(rx, u, nu, v);
    CHECK(nv == (size_t)ns, "rrc rx count %zu", nv);
    double es = 0, ee = 0;
    for (int k = 2 * span; k + span < ns; k++)
        for (int c = 0; c < 2; c++) {
            double d = v[2 * (k + span) + c] - s[2 * k + c];
            ee += d * d;
            es += (double)s[2 * k + c] * s[2 * k + c];
        }
    double mer = 10 * log10(es / ee);
    CHECK(mer > 49.5, "rrc %.2f sps %d: TX->RX MER %.1f dB", ro, sps, mer);
    /* RX at sps against the double reference */
    size_t nw = dsp_filt_resamp_cf32(rf, u, nu, w);
    double *ud = malloc(sizeof(double) * 2 * nu), *wd = malloc(sizeof(double) * 2 * nu), hd[400];
    for (size_t i = 0; i < 2 * nu; i++)
        ud[i] = u[i];
    for (int i = 0; i < nt; i++)
        hd[i] = taps[i];
    ref_resample(ud, nu, wd, nw, hd, nt, 1, 1);
    double sn = snr_db(w, wd, nw);
    CHECK(sn > 115, "rrc RX FIR SNR %.1f", sn);
    if (cpu == 1)
        printf("  rrc %.2f sps %d: %3d taps, TX->RX_DECIM MER %.1f dB\n", ro, sps, nt, mer);
    free(mt); free(mr); free(mf); free(s); free(u); free(v); free(w); free(ud); free(wd);
}

int main(void)
{
    for (int cpu = 1; cpu <= 2; cpu++) {
        for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
            test_case(&cases[i], cpu);
        float ro[] = { 0.35f, 0.25f, 0.20f, 0.15f, 0.10f, 0.05f };
        for (int k = 0; k < 6; k++) {
            test_rrc(ro[k], 2, cpu);
            test_rrc(ro[k], 4, cpu);
        }
    }
    CHECK(dsp_filt_resamp_size(7, 3, DSP_FILT_CF32) == 0, "7/3 accepted");
    CHECK(dsp_filt_resamp_size(1, 32, DSP_FILT_CF32) == 0, "1/32 accepted");
    CHECK(dsp_filt_rrc_size(0.3f, 2, DSP_FILT_RRC_TX, DSP_FILT_CF32) == 0, "rolloff 0.3 accepted");
    printf("%s\n", g_fail ? "test_resamp: FAILED" : "test_resamp: OK");
    return g_fail != 0;
}
