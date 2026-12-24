/* Trace driver for tools/filt_mca.py: runs one kernel call between two
 * calls of marker(), after a warm-up call (steady-state streaming).
 *
 *   filt_trace a55|a78 fir T n | ctaps T n | fir16 T n
 *              resamp up down n_in | rrc rolloff sps mode n_in
 *              bfpc w nprb | bfpd w nprb | mulawc w nprb | mulawd w nprb
 *              s2f n | f2s n | pack12 n | unpack12 n | dc n | iqcorr n | stats n
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/filter.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static void *amem(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n + 64))
        exit(1);
    memset(p, 0, n + 64);
    return p;
}

static float *randf(size_t n)
{
    float *p = amem(n * 4);
    for (size_t i = 0; i < n; i++)
        p[i] = (float)((int)(i * 2654435761u >> 20) % 2000 - 1000) / 1000.0f;
    return p;
}

static int16_t *rands(size_t n, int sh)
{
    int16_t *p = amem(n * 2);
    for (size_t i = 0; i < n; i++)
        p[i] = (int16_t)((int32_t)(i * 2654435761u) >> sh);
    return p;
}

int main(int argc, char **argv)
{
    if (argc < 3)
        return 1;
    dsp_filt_cpu cpu = !strcmp(argv[1], "a78") ? DSP_FILT_CPU_A78 : DSP_FILT_CPU_A55;
    const char *k = argv[2];
    int a = argc > 3 ? atoi(argv[3]) : 0, b = argc > 4 ? atoi(argv[4]) : 0;
    int c = argc > 5 ? atoi(argv[5]) : 0, d = argc > 6 ? atoi(argv[6]) : 0;
    if (!strcmp(k, "fir") || !strcmp(k, "ctaps") || !strcmp(k, "fir16")) {
        int T = a, n = b;
        dsp_filt_fir_type ty = !strcmp(k, "fir") ? DSP_FILT_CF32_RTAPS : !strcmp(k, "ctaps") ? DSP_FILT_CF32_CTAPS : DSP_FILT_CS16_RTAPS;
        float *h = randf(2 * (size_t)T);
        int16_t *hq = rands((size_t)T, 24);
        dsp_filt_fir *f = dsp_filt_fir_init(amem(dsp_filt_fir_size(ty, T)), ty, ty == DSP_FILT_CS16_RTAPS ? (void *)hq : (void *)h, T);
        if (!f)
            return 2;
        dsp_filt_fir_set_cpu(f, cpu);
        if (ty == DSP_FILT_CS16_RTAPS) {
            int16_t *x = rands(2 * (size_t)n, 16), *y = amem(4 * (size_t)n);
            dsp_filt_fir_cs16(f, x, y, (size_t)n);
            marker();
            dsp_filt_fir_cs16(f, x, y, (size_t)n);
            marker();
        } else {
            float *x = randf(2 * (size_t)n), *y = amem(8 * (size_t)n);
            dsp_filt_fir_cf32(f, x, y, (size_t)n);
            marker();
            dsp_filt_fir_cf32(f, x, y, (size_t)n);
            marker();
        }
    } else if (!strcmp(k, "resamp") || !strcmp(k, "rrc")) {
        dsp_filt_resamp *r;
        int n;
        if (!strcmp(k, "resamp")) {
            r = dsp_filt_resamp_init(amem(dsp_filt_resamp_size(a, b, DSP_FILT_CF32)), a, b, DSP_FILT_CF32);
            n = c;
        } else {
            float ro = (float)a / 100;
            r = dsp_filt_rrc_init(amem(dsp_filt_rrc_size(ro, b, (dsp_filt_rrc_mode)c, DSP_FILT_CF32)), ro, b,
                                  (dsp_filt_rrc_mode)c, DSP_FILT_CF32);
            n = d;
        }
        if (!r)
            return 2;
        dsp_filt_resamp_set_cpu(r, cpu);
        float *x = randf(2 * (size_t)n), *y = amem(8 * dsp_filt_resamp_max_out(r, (size_t)n));
        dsp_filt_resamp_cf32(r, x, (size_t)n, y);
        marker();
        size_t no = dsp_filt_resamp_cf32(r, x, (size_t)n, y);
        marker();
        fprintf(stderr, "outputs %zu\n", no);
    } else if (!strcmp(k, "bfpc") || !strcmp(k, "mulawc")) {
        int16_t *x = rands(24 * (size_t)b, 17);
        uint8_t *o = amem((size_t)b * 49);
        int (*fn)(const int16_t *, uint8_t *, size_t, int) = k[0] == 'b' ? dsp_fh_bfp_compress : dsp_fh_mulaw_compress;
        fn(x, o, (size_t)b, a);
        marker();
        fn(x, o, (size_t)b, a);
        marker();
    } else if (!strcmp(k, "bfpd") || !strcmp(k, "mulawd")) {
        int16_t *x = rands(24 * (size_t)b, 17), *y = amem(48 * (size_t)b);
        uint8_t *o = amem((size_t)b * 49);
        if (k[0] == 'b')
            dsp_fh_bfp_compress(x, o, (size_t)b, a);
        else
            dsp_fh_mulaw_compress(x, o, (size_t)b, a);
        int (*fn)(const uint8_t *, int16_t *, size_t, int) = k[0] == 'b' ? dsp_fh_bfp_decompress : dsp_fh_mulaw_decompress;
        fn(o, y, (size_t)b, a);
        marker();
        fn(o, y, (size_t)b, a);
        marker();
    } else {
        size_t n = (size_t)a;
        float *f = randf(2 * n), *g = amem(8 * n);
        int16_t *s = rands(2 * n, 17), *t = amem(4 * n);
        uint8_t *p = amem(3 * n);
        dsp_filt_dc dc;
        dsp_filt_dc_init(&dc, 0.01f);
        float w[2] = { 0.01f, -0.02f };
        int16_t wq[2] = { 300, -600 };
        for (int it = 0; it < 2; it++) {
            if (it)
                marker();
            if (!strcmp(k, "s2f")) dsp_filt_cs16_to_cf32(s, g, n, 1.0f / 32768);
            else if (!strcmp(k, "s2fs")) dsp_filt_cs16_to_cf32(s, g, n, 0.37f);
            else if (!strcmp(k, "f2s")) dsp_filt_cf32_to_cs16(f, t, n, 32768.0f);
            else if (!strcmp(k, "pack12")) dsp_filt_cs16_to_pack12(s, p, n, DSP_FILT_PACK12_BE);
            else if (!strcmp(k, "unpack12")) dsp_filt_pack12_to_cs16(p, t, n, DSP_FILT_PACK12_BE);
            else if (!strcmp(k, "dc")) dsp_filt_dc_cf32(&dc, f, g, n);
            else if (!strcmp(k, "dc16")) dsp_filt_dc_cs16(&dc, s, t, n);
            else if (!strcmp(k, "iqcorr")) dsp_filt_iq_corr_cf32(w, f, g, n);
            else if (!strcmp(k, "iqcorr16")) dsp_filt_iq_corr_cs16(wq, s, t, n);
            else if (!strcmp(k, "stats")) { volatile double v = dsp_filt_stats_cf32(f, n).power; (void)v; }
            else if (!strcmp(k, "stats16")) { volatile double v = dsp_filt_stats_cs16(s, n).power; (void)v; }
            else return 3;
        }
        marker();
    }
    return 0;
}
