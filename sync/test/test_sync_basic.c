/* Building blocks: FFT, sequences, FWHT, PSS kernels (bit-exact across
 * implementations), NCO accuracy, powers, implementation selection. */
#include <string.h>
#include "ref.h"
#include "sync_internal.h"

static void test_fft(void)
{
    for (int n = 2; n <= 4096; n *= 2) {
        double *x = malloc(sizeof(double) * 2 * n), *X = malloc(sizeof(double) * 2 * n);
        float *xf = malloc(sizeof(float) * 2 * n), *Y = malloc(sizeof(float) * 2 * n);
        filler(x, n);
        d2f(x, xf, n);
        for (int inv = 0; inv < 2; inv++) {
            if (n <= 1024) dft_d(x, X, n, inv ? 1 : -1);
            dsp_sync_fft(NULL, n, inv, xf, Y);
            if (n > 1024) {   /* round trip instead of an O(n^2) DFT */
                float *Z = malloc(sizeof(float) * 2 * n);
                dsp_sync_fft(NULL, n, !inv, Y, Z);
                double e = 0;
                for (int i = 0; i < 2 * n; i++) e = fmax(e, fabs(Z[i] / n - xf[i]));
                CHECK(e < 1e-5, "fft round trip n=%d err %g", n, e);
                free(Z);
                continue;
            }
            double e = 0, m = 0;
            for (int i = 0; i < 2 * n; i++) { e = fmax(e, fabs(Y[i] - X[i])); m = fmax(m, fabs(X[i])); }
            CHECK(e < 2e-6 * m * log2(n + 1) + 1e-6, "fft n=%d inv=%d err %g", n, inv, e / m);
        }
        free(x); free(X); free(xf); free(Y);
    }
}

static void test_seq(void)
{
    /* NR SSS: all 1008 sequences distinct, cross-correlation <= 1/3ish */
    int8_t a[127], b[127];
    int maxc = 0;
    for (int i = 0; i < 1008; i += 7) {
        dsp_sync_nr_sss_seq(i / 3, i % 3, a);
        for (int j = i + 1; j < 1008; j += 13) {
            dsp_sync_nr_sss_seq(j / 3, j % 3, b);
            int c = 0;
            for (int k = 0; k < 127; k++) c += a[k] * b[k];
            if (abs(c) > maxc) maxc = abs(c);
        }
    }
    CHECK(maxc < 127 && maxc <= 45, "NR SSS max cross-correlation %d", maxc);
    /* PSS: three cyclic shifts of one m-sequence with ideal autocorrelation */
    int8_t p0[127], p1[127];
    dsp_sync_nr_pss_seq(0, p0);
    dsp_sync_nr_pss_seq(1, p1);
    CHECK(p0[43] == p1[0] && p0[44] == p1[1], "PSS shift");
    int c = 0;
    for (int k = 0; k < 127; k++) c += p0[k] * p1[k];
    CHECK(c == -1, "PSS m-sequence cross-correlation %d", c);
    /* LTE PSS: d_29 = conj(d_34) */
    float l1[124], l2[124];
    dsp_sync_lte_pss_seq(1, l1);
    dsp_sync_lte_pss_seq(2, l2);
    double e = 0;
    for (int k = 0; k < 62; k++) e += fabs(l1[2 * k] - l2[2 * k]) + fabs(l1[2 * k + 1] + l2[2 * k + 1]);
    CHECK(e < 1e-4, "LTE PSS conjugate symmetry %g", e);
    /* LTE SSS: 336 distinct sequences per nid2 */
    int8_t s0[62], s1[62];
    int dup = 0;
    for (int i = 0; i < 336; i += 5)
        for (int j = i + 1; j < 336; j += 3) {
            dsp_sync_lte_sss_seq(i % 168, 1, i >= 168 ? 5 : 0, s0);
            dsp_sync_lte_sss_seq(j % 168, 1, j >= 168 ? 5 : 0, s1);
            if (!memcmp(s0, s1, 62)) dup++;
        }
    CHECK(dup == 0, "LTE SSS duplicates %d", dup);
    /* Gold: against a direct bit-array implementation */
    uint8_t g[200];
    uint32_t ci = 0x12345;
    dsp_sync_gold(ci, 200, g);
    static uint8_t x1[2000], x2[2000];
    memset(x1, 0, sizeof x1); memset(x2, 0, sizeof x2);
    x1[0] = 1;
    for (int i = 0; i < 31; i++) x2[i] = (ci >> i) & 1;
    for (int n = 0; n + 31 < 2000; n++) {
        x1[n + 31] = x1[n + 3] ^ x1[n];
        x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n];
    }
    int bad = 0;
    for (int n = 0; n < 200; n++) bad += g[n] != (x1[n + 1600] ^ x2[n + 1600]);
    CHECK(!bad, "gold mismatches %d", bad);
    /* ZC DFT closed form against a direct DFT */
    int Ls[2] = {139, 839}, us[2] = {7, 129};
    for (int t = 0; t < 2; t++) {
        int L = Ls[t];
        float *z = malloc(sizeof(float) * 2 * L), *Z = malloc(sizeof(float) * 2 * L);
        double *zd = malloc(sizeof(double) * 2 * L), *Zd = malloc(sizeof(double) * 2 * L);
        dsp_sync_zc(us[t], L, z);
        dsp_sync_zc_dft(us[t], L, Z);
        for (int i = 0; i < 2 * L; i++) zd[i] = z[i];
        dft_d(zd, Zd, L, -1);
        double err = 0;
        for (int i = 0; i < 2 * L; i++) err = fmax(err, fabs(Zd[i] - Z[i]));
        CHECK(err < 1e-3, "ZC DFT L=%d err %g", L, err);
        free(z); free(Z); free(zd); free(Zd);
    }
}

static void test_fwht(void)
{
    float x[64], y[64];
    for (int i = 0; i < 64; i++) x[i] = (float)rnd_gauss();
    memcpy(y, x, sizeof x);
    sync_fwht_cf32(y, 32);
    double e = 0;
    for (int k = 0; k < 32; k++) {
        double r = 0, im = 0;
        for (int s = 0; s < 32; s++) {
            int sg = __builtin_popcount(k & s) & 1 ? -1 : 1;
            r += sg * x[2 * s];
            im += sg * x[2 * s + 1];
        }
        e = fmax(e, fabs(r - y[2 * k]) + fabs(im - y[2 * k + 1]));
    }
    CHECK(e < 1e-4, "fwht err %g", e);
}

static void test_pss_kernels(void)
{
    /* random int8 data and replicas: every implementation gives the same
     * integer correlations, hence identical float metrics */
    int L = 128;
    long nlag = 256;
    int8_t *x = malloc(2 * (nlag + L + 64) + 64), *rep = malloc(3 * 4 * L + 128);
    for (long i = 0; i < 2 * (nlag + L + 64) + 64; i++) x[i] = (int8_t)((int)(rnd_u64() % 255) - 127);
    for (int i = 0; i < 3 * 4 * L; i++) rep[i] = (int8_t)((int)(rnd_u64() % 255) - 127);
    float *o1 = malloc(sizeof(float) * 3 * nlag), *o2 = malloc(sizeof(float) * 3 * nlag);
    for (int nseg = 1; nseg <= 8; nseg *= 2) {
        sync_pss_corr_s8_c(x, rep, L, nseg, nlag, o1, nlag);
#ifdef SYNC_NEON
        sync_pss_corr_s8_neon(x, rep, L, nseg, nlag, o2, nlag);
        double e = 0;
        for (long i = 0; i < 3 * nlag; i++) e = fmax(e, fabs(o1[i] - o2[i]) / (fabs(o1[i]) + 1));
        CHECK(e < 1e-6, "neon kernel nseg=%d rel err %g", nseg, e);
        {   /* the A55 kernel reads four aligned shifted copies; bit-identical to NEON */
            float *o3 = malloc(sizeof(float) * 3 * nlag);
            long cs = (2 * (nlag + L + 64) + 63) & ~63L;
            int8_t *xc = aligned_alloc(64, 4 * cs);
            for (int s = 0; s < 4; s++) memcpy(xc + s * cs, x + 2 * s, 2 * (nlag + L + 64) - 2 * s);
            if (((L / 8 / nseg) & 1) == 0) {
                sync_pss_corr_s8_a55(xc, cs, rep, L, nseg, nlag, o3, nlag);
                CHECK(!memcmp(o2, o3, sizeof(float) * 3 * nlag), "a55 kernel nseg=%d not bit-identical to NEON", nseg);
            }
            free(o3);
            free(xc);
        }
#endif
    }
    free(x); free(rep); free(o1); free(o2);
}

static void test_nco(void)
{
    long n = 100000;
    float *x = malloc(sizeof(float) * 2 * n), *y = malloc(sizeof(float) * 2 * n);
    int16_t *xs = malloc(sizeof(int16_t) * 2 * n), *ys = malloc(sizeof(int16_t) * 2 * n);
    for (long i = 0; i < 2 * n; i++) { x[i] = (float)rnd_gauss(); xs[i] = (int16_t)(rnd_gauss() * 4000); }
    double fs = 30.72e6, f = -7499.123;
    struct dsp_sync_nco o;
    /* Both offsets are exact in the accumulator, but disappear if added to 1. */
    dsp_sync_nco_init(&o, -0x1p-54, 1.0, -0x1p-60 * PI2);
    CHECK(o.step == -UINT64_C(1024), "nco small negative step");
    CHECK(o.phase == -UINT64_C(16), "nco small negative phase");

    dsp_sync_nco_init(&o, f, fs, 0.3);
    /* in three pieces: phase continuity */
    dsp_sync_nco_mix_cf32(&o, x, y, 1001);
    dsp_sync_nco_mix_cf32(&o, x + 2002, y + 2002, 37);
    dsp_sync_nco_mix_cf32(&o, x + 2076, y + 2076, n - 1038);
    double emax = 0;
    for (long t = 0; t < n; t++) {
        long double a = 0.3L + (long double)PI2 * (long double)f / (long double)fs * t;
        double c = cos((double)fmodl(a, PI2)), s = sin((double)fmodl(a, PI2));
        double rr = x[2 * t] * c - x[2 * t + 1] * s, ri = x[2 * t] * s + x[2 * t + 1] * c;
        double mag = sqrt((double)x[2 * t] * x[2 * t] + (double)x[2 * t + 1] * x[2 * t + 1]) + 1e-9;
        emax = fmax(emax, hypot(rr - y[2 * t], ri - y[2 * t + 1]) / mag);
    }
    CHECK(emax < 1e-6, "nco cf32 rel err %g", emax);
    printf("nco cf32: max relative error %.2e over %ld samples\n", emax, n);
    dsp_sync_nco_init(&o, f, fs, 0.3);
    dsp_sync_nco_mix_cs16(&o, xs, ys, 500);
    dsp_sync_nco_mix_cs16(&o, xs + 1000, ys + 1000, n - 500);
    emax = 0;
    double esum = 0;
    for (long t = 0; t < n; t++) {
        long double a = 0.3L + (long double)PI2 * (long double)f / (long double)fs * t;
        double c = cos((double)fmodl(a, PI2)), s = sin((double)fmodl(a, PI2));
        double rr = xs[2 * t] * c - xs[2 * t + 1] * s, ri = xs[2 * t] * s + xs[2 * t + 1] * c;
        double d = hypot(rr - ys[2 * t], ri - ys[2 * t + 1]);
        emax = fmax(emax, d);
        esum += d * d;
    }
    CHECK(emax < 4.0, "nco cs16 abs err %g LSB", emax);
    printf("nco cs16: max error %.2f LSB, rms %.2f LSB\n", emax, sqrt(esum / n));
    free(x); free(y); free(xs); free(ys);
}

static void test_power_impl(void)
{
    int16_t s[2 * 1003];
    float f[2 * 1003];
    double e = 0;
    for (int i = 0; i < 2 * 1003; i++) { s[i] = (int16_t)(rnd_u64() % 65536 - 32768); f[i] = s[i]; e += (double)s[i] * s[i]; }
    e /= 1003;
    CHECK(fabs(dsp_sync_power_cs16(s, 1003) - e) < 1e-5 * e, "power cs16");
    CHECK(fabs(dsp_sync_power_cf32(f, 1003) - e) < 1e-5 * e, "power cf32");
    enum dsp_sync_impl cur = dsp_sync_impl_current();
    printf("impl on this core: %s\n", dsp_sync_impl_name(cur));
    enum dsp_sync_impl old = dsp_sync_set_impl(DSP_SYNC_IMPL_GENERIC);
    CHECK(old == DSP_SYNC_IMPL_AUTO, "override default");
    CHECK(sync_impl() == DSP_SYNC_IMPL_GENERIC, "override");
    dsp_sync_set_impl(DSP_SYNC_IMPL_AUTO);
}

/* dsp_sync_pss_correlate end to end with each kernel variant forced: the
 * A55 and A78 variants give bit-identical metrics, the portable C ones agree
 * to rounding. */
static void test_pss_variants(void)
{
    for (int nseg = 1; nseg <= 8; nseg *= 2) {
        struct dsp_sync_pss_cfg c = {.rat = DSP_SYNC_NR, .nfft = 256, .fs = 3.84e6, .k0 = DSP_SYNC_K0_DEFAULT,
                                     .nseg = nseg, .method = DSP_SYNC_PSS_DIRECT};
        dsp_sync_pss *p = dsp_sync_pss_new(&c);
        long n = 5000, nl = n - 256 + 1;
        int16_t *x = malloc(sizeof(int16_t) * 2 * n);
        for (long i = 0; i < 2 * n; i++) x[i] = (int16_t)(rnd_gauss() * 900);
        float *m[3];
        struct dsp_sync_pss_peak b[3][3];
        enum dsp_sync_impl im[3] = {DSP_SYNC_IMPL_GENERIC, DSP_SYNC_IMPL_A78, DSP_SYNC_IMPL_A55};
        for (int k = 0; k < 3; k++) {
            m[k] = malloc(sizeof(float) * 3 * nl);
            dsp_sync_set_impl(im[k]);
            dsp_sync_pss_correlate(p, x, n, m[k], b[k]);
        }
        dsp_sync_set_impl(DSP_SYNC_IMPL_AUTO);
#ifdef SYNC_NEON
        CHECK(!memcmp(m[1], m[2], sizeof(float) * 3 * nl), "PSS A55 vs A78 variant not bit-identical, nseg %d", nseg);
#endif
        double e = 0;
        for (long i = 0; i < 3 * nl; i++) e = fmax(e, fabs(m[0][i] - m[1][i]) / (fabs(m[0][i]) + 1e-3));
        CHECK(e < 1e-4, "PSS generic vs NEON rel err %g nseg %d", e, nseg);
        for (int h = 0; h < 3; h++) CHECK(b[0][h].pos == b[2][h].pos, "PSS peak differs between variants");
        for (int k = 0; k < 3; k++) free(m[k]);
        free(x);
        dsp_sync_pss_free(p);
    }
}

int main(void)
{
    test_fft();
    test_seq();
    test_fwht();
    test_pss_kernels();
    test_pss_variants();
    test_nco();
    test_power_impl();
    printf("%s (%d failures)\n", ref_fail ? "FAILED" : "PASSED", ref_fail);
    return ref_fail != 0;
}
