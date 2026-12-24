/* Wall-clock throughput of the filter library on the build host (run it
 * pinned to one core: taskset -c N bench_filter [seconds] [a55|a78]).
 * Not meaningful under qemu; docs/performance.md has the llvm-mca cycle
 * counts. Prints ns per output sample (FIR also per tap) and per PRB. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/filter.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *amem(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n + 64))
        exit(1);
    memset(p, 0, n + 64);
    return p;
}

static double secs = 0.3;
static dsp_filt_cpu cpu = DSP_FILT_CPU_AUTO;

#define TIME(label, div, unit, stmt)                                             \
    do {                                                                         \
        long it = 0;                                                             \
        double t0 = now(), t1;                                                   \
        do {                                                                     \
            for (int k_ = 0; k_ < 8; k_++) { stmt; }                             \
            it += 8;                                                             \
            t1 = now();                                                          \
        } while (t1 - t0 < secs);                                                \
        printf("%-34s %9.3f %s\n", label, (t1 - t0) / it / (div) * 1e9, unit);    \
    } while (0)

int main(int argc, char **argv)
{
    if (argc > 1)
        secs = atof(argv[1]);
    if (argc > 2)
        cpu = !strcmp(argv[2], "a78") ? DSP_FILT_CPU_A78 : DSP_FILT_CPU_A55;
    size_t n = 4096;
    float *x = amem(8 * n * 16), *y = amem(8 * n * 16);
    int16_t *s = amem(4 * n * 16), *t = amem(4 * n * 16);
    uint8_t *c = amem(49 * n);
    for (size_t i = 0; i < 2 * n * 16; i++) {
        x[i] = (float)((int)(i * 2654435761u >> 20) % 2000 - 1000) / 1000.0f;
        s[i] = (int16_t)((int32_t)(i * 2654435761u) >> 18);
    }
    float h[64];
    int16_t hq[64];
    for (int k = 0; k < 64; k++) {
        h[k] = 1.0f / 64;
        hq[k] = 512;
    }
    char lab[64];
    for (int T = 16; T <= 64; T *= 2) {
        dsp_filt_fir *f = dsp_filt_fir_init(amem(dsp_filt_fir_size(DSP_FILT_CF32_RTAPS, T)), DSP_FILT_CF32_RTAPS, h, T);
        dsp_filt_fir_set_cpu(f, cpu);
        snprintf(lab, sizeof lab, "fir cf32 real taps T=%d", T);
        TIME(lab, (double)n * T, "ns/(out*tap)", dsp_filt_fir_cf32(f, x, y, n));
        dsp_filt_fir *g = dsp_filt_fir_init(amem(dsp_filt_fir_size(DSP_FILT_CS16_RTAPS, T)), DSP_FILT_CS16_RTAPS, hq, T);
        dsp_filt_fir_set_cpu(g, cpu);
        snprintf(lab, sizeof lab, "fir cs16 T=%d", T);
        TIME(lab, (double)n * T, "ns/(out*tap)", dsp_filt_fir_cs16(g, s, t, n));
    }
    static const int rr[][2] = { { 1, 2 }, { 1, 4 }, { 1, 8 }, { 2, 1 }, { 4, 1 }, { 3, 4 }, { 4, 3 },
                                 { 2, 3 }, { 3, 2 }, { 4, 5 }, { 5, 4 }, { 3, 32 } };
    for (size_t i = 0; i < sizeof rr / sizeof *rr; i++) {
        int u = rr[i][0], d = rr[i][1];
        dsp_filt_resamp *r = dsp_filt_resamp_init(amem(dsp_filt_resamp_size(u, d, DSP_FILT_CF32)), u, d, DSP_FILT_CF32);
        dsp_filt_resamp_set_cpu(r, cpu);
        size_t nin = n * (size_t)d / (size_t)u;
        snprintf(lab, sizeof lab, "resample cf32 %d/%d", u, d);
        TIME(lab, (double)n, "ns/out", dsp_filt_resamp_cf32(r, x, nin, y));
    }
    int ws[] = { 8, 9, 12, 14 };
    for (int i = 0; i < 4; i++) {
        size_t np = 273;
        snprintf(lab, sizeof lab, "bfp compress %d bit", ws[i]);
        TIME(lab, (double)np, "ns/PRB", dsp_fh_bfp_compress(s, c, np, ws[i]));
        snprintf(lab, sizeof lab, "bfp decompress %d bit", ws[i]);
        TIME(lab, (double)np, "ns/PRB", dsp_fh_bfp_decompress(c, t, np, ws[i]));
        snprintf(lab, sizeof lab, "mu-law compress %d bit", ws[i]);
        TIME(lab, (double)np, "ns/PRB", dsp_fh_mulaw_compress(s, c, np, ws[i]));
        snprintf(lab, sizeof lab, "mu-law decompress %d bit", ws[i]);
        TIME(lab, (double)np, "ns/PRB", dsp_fh_mulaw_decompress(c, t, np, ws[i]));
    }
    TIME("cs16 -> cf32", (double)n, "ns/sample", dsp_filt_cs16_to_cf32(s, x, n, 1.0f / 32768));
    TIME("cf32 -> cs16", (double)n, "ns/sample", dsp_filt_cf32_to_cs16(x, t, n, 32768.0f));
    TIME("cs16 -> 12-bit packed", (double)n, "ns/sample", dsp_filt_cs16_to_pack12(s, c, n, DSP_FILT_PACK12_BE));
    TIME("12-bit packed -> cs16", (double)n, "ns/sample", dsp_filt_pack12_to_cs16(c, t, n, DSP_FILT_PACK12_BE));
    return 0;
}
