/* ArmRAL vs the cpu-dsp filter library where they overlap: FIR (cf32,
 * cs16), decimation by 2, O-RAN BFP and mu-law. AArch64 only.
 *
 *   armral_filt check                 BFP/mu-law byte streams identical (8/9/12/14 bit)
 *   armral_filt speed [seconds]       ns per call, both libraries (native Arm core)
 *   armral_filt <lib> <kernel> args   one call between two marker() calls, for
 *                                     tools/filt_mca.py; lib = armral | dsp
 *       fir T n | ctaps T n | fir16 T n | dec2 T n | dec2_16 T n
 *       bfpc w nprb | bfpd w nprb | mulawc w nprb | mulawd w nprb
 *
 * Build (cross, static; natively drop the wrapper and use gcc ... -lstdc++):
 *   aarch64-linux-gnu-gcc -O2 -mcpu=cortex-a55 -I<armral>/include -Ifilter/include \
 *     -c filter/bench/armral_filt.c
 *   <g++wrap> -static armral_filt.o <build>/libdsp_filter.a <armral>/build/libarmral.a -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "dsp/filter.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 20); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void *amem(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n + 256))
        exit(1);
    memset(p, 0, n + 256);
    return p;
}

static float *randf(size_t n)
{
    float *p = amem(4 * n);
    for (size_t i = 0; i < n; i++)
        p[i] = (float)((int)(rnd() % 2000) - 1000) / 1000.0f;
    return p;
}

static int16_t *rands(size_t n, int bits)
{
    int16_t *p = amem(2 * n);
    for (size_t i = 0; i < n; i++)
        p[i] = (int16_t)((int32_t)(rnd() << 12) >> (32 - bits));
    return p;
}

/* a PRB set with varied levels, as fronthaul data */
static int16_t *prbs(size_t nprb)
{
    int16_t *p = amem(48 * nprb);
    for (size_t k = 0; k < nprb; k++) {
        int bits = 2 + (int)(rnd() % 15);
        for (int i = 0; i < 24; i++)
            p[24 * k + i] = (int16_t)((int32_t)(rnd() << 12) >> (32 - bits));
    }
    return p;
}

typedef struct {
    int T, n, w;
    float *x, *h, *y;
    int16_t *xs, *hs, *ys, *hq;
    uint8_t *c;
    dsp_filt_fir *f;
    dsp_filt_resamp *r;
} ctx;

static int setup(ctx *c, const char *k, int a, int b)
{
    memset(c, 0, sizeof(*c));
    c->T = a;
    c->n = b;
    c->w = a;
    int Tp = (a + 7) & ~7;
    if (!strcmp(k, "fir") || !strcmp(k, "ctaps") || !strcmp(k, "dec2")) {
        c->x = randf(2 * (size_t)(2 * b + Tp + 8));
        c->h = randf(2 * (size_t)Tp);
        for (int i = 2 * a; i < 2 * Tp; i++)
            c->h[i] = 0;
        c->y = amem(8 * (size_t)b);
    } else if (!strcmp(k, "fir16") || !strcmp(k, "dec2_16")) {
        c->xs = rands(2 * (size_t)(2 * b + Tp + 8), 14);
        c->hs = rands(2 * (size_t)Tp, 10);
        for (int i = 2 * a; i < 2 * Tp; i++)
            c->hs[i] = 0;
        c->hq = amem(2 * (size_t)Tp);
        for (int i = 0; i < a; i++)
            c->hq[i] = c->hs[2 * i];
        c->ys = amem(4 * (size_t)b);
    } else {
        c->xs = prbs((size_t)b);
        c->ys = amem(48 * (size_t)b);
        c->c = amem(49 * (size_t)b);
        if (k[0] == 'b')
            dsp_fh_bfp_compress(c->xs, c->c, (size_t)b, a);
        else
            dsp_fh_mulaw_compress(c->xs, c->c, (size_t)b, a);
    }
    return 0;
}

static void run_armral(ctx *c, const char *k)
{
    int w = c->w;
    size_t n = (size_t)c->n;
    if (!strcmp(k, "fir") || !strcmp(k, "ctaps"))
        armral_fir_filter_cf32((uint32_t)n, (uint32_t)c->T, (armral_cmplx_f32_t *)c->x, (armral_cmplx_f32_t *)c->h, (armral_cmplx_f32_t *)c->y);
    else if (!strcmp(k, "dec2"))
        armral_fir_filter_cf32_decimate_2((uint32_t)(2 * n), (uint32_t)c->T, (armral_cmplx_f32_t *)c->x, (armral_cmplx_f32_t *)c->h, (armral_cmplx_f32_t *)c->y);
    else if (!strcmp(k, "fir16"))
        armral_fir_filter_cs16((uint32_t)n, (uint32_t)c->T, (armral_cmplx_int16_t *)c->xs, (armral_cmplx_int16_t *)c->hs, (armral_cmplx_int16_t *)c->ys);
    else if (!strcmp(k, "dec2_16"))
        armral_fir_filter_cs16_decimate_2((uint32_t)(2 * n), (uint32_t)c->T, (armral_cmplx_int16_t *)c->xs, (armral_cmplx_int16_t *)c->hs, (armral_cmplx_int16_t *)c->ys);
    else if (!strcmp(k, "bfpc")) {
        const armral_cmplx_int16_t *s = (const armral_cmplx_int16_t *)c->xs;
        if (w == 8) armral_block_float_compr_8bit((uint32_t)n, s, (armral_compressed_data_8bit *)c->c, NULL);
        else if (w == 9) armral_block_float_compr_9bit((uint32_t)n, s, (armral_compressed_data_9bit *)c->c, NULL);
        else if (w == 12) armral_block_float_compr_12bit((uint32_t)n, s, (armral_compressed_data_12bit *)c->c, NULL);
        else armral_block_float_compr_14bit((uint32_t)n, s, (armral_compressed_data_14bit *)c->c, NULL);
    } else if (!strcmp(k, "bfpd")) {
        armral_cmplx_int16_t *d = (armral_cmplx_int16_t *)c->ys;
        if (w == 8) armral_block_float_decompr_8bit((uint32_t)n, (armral_compressed_data_8bit *)c->c, d, NULL);
        else if (w == 9) armral_block_float_decompr_9bit((uint32_t)n, (armral_compressed_data_9bit *)c->c, d, NULL);
        else if (w == 12) armral_block_float_decompr_12bit((uint32_t)n, (armral_compressed_data_12bit *)c->c, d, NULL);
        else armral_block_float_decompr_14bit((uint32_t)n, (armral_compressed_data_14bit *)c->c, d, NULL);
    } else if (!strcmp(k, "mulawc")) {
        const armral_cmplx_int16_t *s = (const armral_cmplx_int16_t *)c->xs;
        if (w == 8) armral_mu_law_compr_8bit((uint32_t)n, s, (armral_compressed_data_8bit *)c->c, NULL);
        else if (w == 9) armral_mu_law_compr_9bit((uint32_t)n, s, (armral_compressed_data_9bit *)c->c, NULL);
        else armral_mu_law_compr_14bit((uint32_t)n, s, (armral_compressed_data_14bit *)c->c, NULL);
    } else if (!strcmp(k, "mulawd")) {
        armral_cmplx_int16_t *d = (armral_cmplx_int16_t *)c->ys;
        if (w == 8) armral_mu_law_decompr_8bit((uint32_t)n, (armral_compressed_data_8bit *)c->c, d, NULL);
        else if (w == 9) armral_mu_law_decompr_9bit((uint32_t)n, (armral_compressed_data_9bit *)c->c, d, NULL);
        else armral_mu_law_decompr_14bit((uint32_t)n, (armral_compressed_data_14bit *)c->c, d, NULL);
    }
}

static void run_dsp(ctx *c, const char *k)
{
    size_t n = (size_t)c->n;
    if (!strcmp(k, "fir") || !strcmp(k, "ctaps") || !strcmp(k, "fir16") || !strcmp(k, "dec2") || !strcmp(k, "dec2_16")) {
        if (!c->f && !c->r) {
            if (!strcmp(k, "dec2") || !strcmp(k, "dec2_16")) {
                dsp_filt_fmt fm = !strcmp(k, "dec2") ? DSP_FILT_CF32 : DSP_FILT_CS16;
                c->r = dsp_filt_resamp_init(amem(dsp_filt_resamp_size(1, 2, fm)), 1, 2, fm);
            } else {
                dsp_filt_fir_type ty = !strcmp(k, "fir") ? DSP_FILT_CF32_RTAPS : !strcmp(k, "ctaps") ? DSP_FILT_CF32_CTAPS : DSP_FILT_CS16_RTAPS;
                const void *h = ty == DSP_FILT_CS16_RTAPS ? (const void *)c->hq : (const void *)c->h;
                c->f = dsp_filt_fir_init(amem(dsp_filt_fir_size(ty, c->T)), ty, h, c->T);
            }
        }
        if (!strcmp(k, "dec2"))
            dsp_filt_resamp_cf32(c->r, c->x, 2 * n, c->y);
        else if (!strcmp(k, "dec2_16"))
            dsp_filt_resamp_cs16(c->r, c->xs, 2 * n, c->ys);
        else if (!strcmp(k, "fir16"))
            dsp_filt_fir_cs16(c->f, c->xs, c->ys, n);
        else
            dsp_filt_fir_cf32(c->f, c->x, c->y, n);
    } else if (!strcmp(k, "bfpc"))
        dsp_fh_bfp_compress(c->xs, c->c, n, c->w);
    else if (!strcmp(k, "bfpd"))
        dsp_fh_bfp_decompress(c->c, c->ys, n, c->w);
    else if (!strcmp(k, "mulawc"))
        dsp_fh_mulaw_compress(c->xs, c->c, n, c->w);
    else if (!strcmp(k, "mulawd"))
        dsp_fh_mulaw_decompress(c->c, c->ys, n, c->w);
}

static int check(void)
{
    int bad = 0;
    size_t n = 1000;
    int16_t *x = prbs(n), *ya = amem(48 * n), *yd = amem(48 * n);
    uint8_t *ca = amem(49 * n), *cd = amem(49 * n);
    for (int m = 0; m < 2; m++) {
        int ws[] = { 8, 9, 12, 14 };
        for (int i = 0; i < 4; i++) {
            int w = ws[i];
            if (m && w == 12)
                continue;     /* ArmRAL has no 12-bit mu-law */
            ctx c = { .w = w, .n = (int)n, .xs = x, .c = ca, .ys = ya };
            run_armral(&c, m ? "mulawc" : "bfpc");
            if (m) dsp_fh_mulaw_compress(x, cd, n, w); else dsp_fh_bfp_compress(x, cd, n, w);
            int dc = memcmp(ca, cd, n * (1 + 3 * (size_t)w)) != 0;
            run_armral(&c, m ? "mulawd" : "bfpd");
            if (m) dsp_fh_mulaw_decompress(cd, yd, n, w); else dsp_fh_bfp_decompress(cd, yd, n, w);
            int dd = memcmp(ya, yd, 48 * n) != 0;
            printf("%-5s %2d bit: compressed bytes %s, decompressed %s\n", m ? "mulaw" : "bfp", w,
                   dc ? "DIFFER" : "identical", dd ? "DIFFER" : "identical");
            bad += dc + dd;
        }
    }
    return bad;
}

static void speed(double secs)
{
    static const struct { const char *k; int a, b, div; const char *unit; } cs[] = {
        { "ctaps", 32, 1024, 1024 * 32, "ns/(out*tap)" }, { "fir16", 32, 1024, 1024 * 32, "ns/(out*tap)" },
        { "dec2", 48, 1024, 1024, "ns/out" }, { "dec2_16", 48, 1024, 1024, "ns/out" },
        { "bfpc", 8, 273, 273, "ns/PRB" }, { "bfpd", 8, 273, 273, "ns/PRB" },
        { "bfpc", 9, 273, 273, "ns/PRB" }, { "bfpd", 9, 273, 273, "ns/PRB" },
        { "bfpc", 12, 273, 273, "ns/PRB" }, { "bfpd", 12, 273, 273, "ns/PRB" },
        { "bfpc", 14, 273, 273, "ns/PRB" }, { "bfpd", 14, 273, 273, "ns/PRB" },
        { "mulawc", 8, 273, 273, "ns/PRB" }, { "mulawd", 8, 273, 273, "ns/PRB" },
        { "mulawc", 9, 273, 273, "ns/PRB" }, { "mulawd", 9, 273, 273, "ns/PRB" },
        { "mulawc", 14, 273, 273, "ns/PRB" }, { "mulawd", 14, 273, 273, "ns/PRB" },
    };
    printf("%-8s %4s %12s %12s  unit\n", "kernel", "arg", "ArmRAL", "cpu-dsp");
    for (size_t i = 0; i < sizeof cs / sizeof *cs; i++) {
        double t[2];
        for (int lib = 0; lib < 2; lib++) {
            ctx c;
            setup(&c, cs[i].k, cs[i].a, cs[i].b);
            long it = 0;
            double t0 = now(), t1;
            do {
                for (int j = 0; j < 16; j++)
                    lib ? run_dsp(&c, cs[i].k) : run_armral(&c, cs[i].k);
                it += 16;
                t1 = now();
            } while (t1 - t0 < secs);
            t[lib] = (t1 - t0) / it / cs[i].div * 1e9;
        }
        printf("%-8s %4d %12.3f %12.3f  %s\n", cs[i].k, cs[i].a, t[0], t[1], cs[i].unit);
    }
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "check"))
        return check() != 0;
    if (argc >= 2 && !strcmp(argv[1], "speed")) {
        speed(argc > 2 ? atof(argv[2]) : 0.2);
        return 0;
    }
    if (argc < 5)
        return 1;
    ctx c;
    setup(&c, argv[2], atoi(argv[3]), atoi(argv[4]));
    int dsp = !strcmp(argv[1], "dsp");
    dsp ? run_dsp(&c, argv[2]) : run_armral(&c, argv[2]);   /* warm-up (and object init) */
    marker();
    dsp ? run_dsp(&c, argv[2]) : run_armral(&c, argv[2]);
    marker();
    return 0;
}
