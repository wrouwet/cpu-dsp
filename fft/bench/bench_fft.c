/* Wall-clock time per transform on the host (for native runs, e.g. a CI
 * Arm runner; the reference metric in docs/ is the llvm-mca model).
 *   bench_fft [cf32|cs16|rf32|rs16] [n ...] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/fft.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv)
{
    const char *ty = argc > 1 ? argv[1] : "cf32";
    dsp_fft_type t = !strcmp(ty, "cs16") ? DSP_FFT_CS16 : !strcmp(ty, "rf32") ? DSP_FFT_RF32
                   : !strcmp(ty, "rs16") ? DSP_FFT_RS16 : DSP_FFT_CF32;
    static const int def[] = {128, 256, 512, 1024, 2048, 4096, 8192, 12, 36, 144, 300, 1200, 3240};
    int cnt = argc > 2 ? argc - 2 : (int)(sizeof def / sizeof def[0]);
    for (int i = 0; i < cnt; i++) {
        int n = argc > 2 ? atoi(argv[i + 2]) : def[i];
        dsp_fft_plan *p = dsp_fft_plan_create(n, t, DSP_FFT_FORWARD, NULL);
        if (!p) continue;
        float *in = calloc(2 * n + 4, 4), *out = calloc(2 * n + 4, 4);
        for (int k = 0; k < 2 * n; k++) in[k] = (float)(k % 13) * 0.01f;
        if (t == DSP_FFT_CS16 || t == DSP_FFT_RS16)
            for (int k = 0; k < 2 * n; k++) ((short *)in)[k] = (short)(k * 37 % 2000 - 1000);
        int reps = 1 + 20000000 / (n * 20);
        dsp_fft_execute(p, in, out);
        double t0 = now();
        for (int r = 0; r < reps; r++) dsp_fft_execute(p, in, out);
        double dt = (now() - t0) / reps;
        printf("%s n=%5d  %9.1f ns\n", ty, n, dt * 1e9);
        free(in); free(out);
        dsp_fft_plan_destroy(p);
    }
    return 0;
}
