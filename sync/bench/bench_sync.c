/* Sync benchmarks. Two uses:
 *
 *   bench_sync time <case> [impl]     wall-clock on real hardware (pin the
 *                                     core; never under qemu)
 *   bench_sync mark <case> [impl]     run the case once between two calls of
 *                                     sync_mark(): tools/mca_trace.py turns the
 *                                     executed basic blocks into llvm-mca
 *                                     cycle estimates (A55 / A78)
 *
 * impl: auto | generic | a55 | a78 (forces the kernel variant).
 * Cases:
 *   pss1 pss2 pss4       NR PSS search over 20 ms at 1.92 / 3.84 / 7.68 Msps,
 *                        DIRECT (int8 SDOT), nseg 1; suffix f = FFT method,
 *                        s = nseg 4 (e.g. pss1s, pss2f)
 *   sss                  NR SSS, 336 hypotheses, coherent
 *   sss1008              NR SSS, 1008 hypotheses
 *   ltesss               LTE SSS, 336 hypotheses
 *   pbch                 PBCH DMRS, 8 hypotheses
 *   prach839 / prach139  one occasion, one antenna, 64 preambles
 *                        (N_CS 13, 1 root / N_CS 23, 11 roots)
 *   dvb                  DVB-S2 PL frame sync over one normal QPSK frame with
 *                        pilots (33282 symbols) + PLSC decode
 *   nco16 / nco32        NCO mix, 30720 samples
 *   cp                   CP CFO, 14 symbols at nfft 2048
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/sync.h"

__attribute__((noinline)) void sync_mark(void) { __asm__ volatile("" ::: "memory"); }

static uint64_t rs = 88172645463325252ull;
static double gauss(void)
{
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    double u = ((rs >> 11) + 1.0) / 9007199254740993.0;
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    double v = (rs >> 11) / 9007199254740992.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

struct ctx {
    const char *name;
    dsp_sync_pss *pss;
    dsp_sync_prach *prach;
    int16_t *xs;
    float *xf, *y, *y2, *metric;
    long n;
    int nant;
};

static int setup(struct ctx *c, const char *name)
{
    memset(c, 0, sizeof *c);
    c->name = name;
    if (!strncmp(name, "pss", 3)) {
        int r = name[3] - '0', L = 128 * r;
        int method = strchr(name + 4, 'f') ? DSP_SYNC_PSS_FFT : DSP_SYNC_PSS_DIRECT;
        int nseg = strchr(name + 4, 's') ? 4 : 1;
        struct dsp_sync_pss_cfg cfg = {.rat = DSP_SYNC_NR, .nfft = L, .fs = 1.92e6 * r,
                                       .k0 = DSP_SYNC_K0_DEFAULT, .nseg = nseg, .method = method};
        c->pss = dsp_sync_pss_new(&cfg);
        c->n = (long)(0.02 * 1.92e6 * r) + L - 1;
        c->xs = malloc(sizeof(int16_t) * 2 * c->n);
        for (long i = 0; i < 2 * c->n; i++) c->xs[i] = (int16_t)(gauss() * 1000);
        return c->pss ? 0 : -1;
    }
    if (!strncmp(name, "prach", 5)) {
        static int u[16] = {1, 8, 15, 22, 29, 36, 43, 50, 57, 64, 71, 78, 85, 92, 99, 106};
        int L = atoi(name + 5);
        struct dsp_sync_prach_cfg cfg = {.L = L, .ncs = L == 839 ? 13 : 23, .nroots = L == 839 ? 1 : 11,
                                         .u = u, .npreambles = 64, .scs = L == 839 ? 1250 : 30000};
        c->prach = dsp_sync_prach_new(&cfg);
        c->n = L;
        c->y = malloc(sizeof(float) * 2 * L);
        for (long i = 0; i < 2 * L; i++) c->y[i] = (float)gauss();
        return c->prach ? 0 : -1;
    }
    if (!strcmp(name, "dvb")) {
        c->n = 33282;
        c->xf = malloc(sizeof(float) * 2 * c->n);
        for (long i = 0; i < 2 * c->n; i++) c->xf[i] = (float)(gauss() * 0.7);
        dsp_sync_dvbs2_header(0x2a, c->xf + 2 * 1000);
        return 0;
    }
    if (!strncmp(name, "nco", 3) || !strcmp(name, "cp")) {
        c->n = !strcmp(name, "cp") ? 14 * (2048 + 144) : 30720;
        c->xs = malloc(sizeof(int16_t) * 2 * c->n);
        c->xf = malloc(sizeof(float) * 2 * c->n);
        c->y = malloc(sizeof(float) * 2 * c->n);
        for (long i = 0; i < 2 * c->n; i++) { c->xs[i] = (int16_t)(gauss() * 1000); c->xf[i] = c->xs[i]; }
        return 0;
    }
    /* SSS / PBCH */
    c->y = malloc(sizeof(float) * 2 * 240);
    c->y2 = malloc(sizeof(float) * 2 * 240);
    for (int i = 0; i < 2 * 240; i++) { c->y[i] = (float)gauss(); c->y2[i] = (float)gauss(); }
    return 0;
}

static double run(struct ctx *c)
{
    const char *n = c->name;
    double sink = 0;
    if (c->pss) {
        struct dsp_sync_pss_peak b[3];
        dsp_sync_pss_correlate(c->pss, c->xs, c->n, NULL, b);
        sink = b[0].metric;
    } else if (c->prach) {
        struct dsp_sync_prach_det d[64];
        sink = dsp_sync_prach_detect(c->prach, c->y, 1, 1, d, 64);
    } else if (!strcmp(n, "dvb")) {
        struct dsp_sync_dvbs2_sof b[2];
        struct dsp_sync_dvbs2_plsc p;
        dsp_sync_dvbs2_frame_sync(c->xf, c->n, NULL, b, 2);
        sink = dsp_sync_dvbs2_plsc_decode(c->xf + 2 * 1000, 0.01f, &p);
    } else if (!strcmp(n, "nco16")) {
        struct dsp_sync_nco o;
        dsp_sync_nco_init(&o, 1234.5, 30.72e6, 0);
        dsp_sync_nco_mix_cs16(&o, c->xs, c->xs, c->n);
        sink = c->xs[0];
    } else if (!strcmp(n, "nco32")) {
        struct dsp_sync_nco o;
        dsp_sync_nco_init(&o, 1234.5, 30.72e6, 0);
        dsp_sync_nco_mix_cf32(&o, c->xf, c->y, c->n);
        sink = c->y[0];
    } else if (!strcmp(n, "cp")) {
        struct dsp_sync_cp_est e;
        dsp_sync_cp_cfo_cs16(c->xs, c->n, 2048, 144, 13, &e);
        sink = e.cfo;
    } else if (!strcmp(n, "sss")) {
        struct dsp_sync_sss_result r;
        dsp_sync_nr_sss_detect(c->y, c->y2, 1, 1, &r);
        sink = r.metric;
    } else if (!strcmp(n, "sss1008")) {
        struct dsp_sync_sss_result r;
        dsp_sync_nr_sss_detect(c->y, c->y2, -1, 1, &r);
        sink = r.metric;
    } else if (!strcmp(n, "ltesss")) {
        struct dsp_sync_sss_result r;
        dsp_sync_lte_sss_detect(c->y, c->y2, 1, 1, &r);
        sink = r.metric;
    } else if (!strcmp(n, "pbch")) {
        sink = dsp_sync_nr_pbch_dmrs_detect(c->y, 17, NULL);
    }
    return sink;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: bench_sync time|mark <case> [auto|generic|a55|a78]\n");
        return 1;
    }
    if (argc > 3) {
        enum dsp_sync_impl im = DSP_SYNC_IMPL_AUTO;
        if (!strcmp(argv[3], "generic")) im = DSP_SYNC_IMPL_GENERIC;
        else if (!strcmp(argv[3], "a55")) im = DSP_SYNC_IMPL_A55;
        else if (!strcmp(argv[3], "a78")) im = DSP_SYNC_IMPL_A78;
        dsp_sync_set_impl(im);
    }
    struct ctx c;
    if (setup(&c, argv[2])) { fprintf(stderr, "bad case\n"); return 1; }
    run(&c);   /* warm up: one-time tables, page faults */
    if (!strcmp(argv[1], "mark")) {
        sync_mark();
        double s = run(&c);
        sync_mark();
        printf("%s %g\n", argv[2], s);
        return 0;
    }
    struct timespec t0, t1;
    int it = 0;
    double el = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    do {
        run(&c);
        it++;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        el = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    } while (el < 1.0);
    printf("%-10s impl %-8s %10.1f us per call\n", argv[2],
           dsp_sync_impl_name(argc > 3 ? dsp_sync_set_impl(DSP_SYNC_IMPL_AUTO) : dsp_sync_impl_current()),
           el / it * 1e6);
    return 0;
}
