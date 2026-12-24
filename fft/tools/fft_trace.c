/* One transform between two calls of marker(), for instruction-trace cost
 * models (tools/fft_mca.py). The plan is created and run once before.
 *   fft_trace <cf32|cs16|rf32|rs16> <n> [fwd|inv] [auto|a55|a78] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/fft.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile(""); }

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: fft_trace type n [fwd|inv] [auto|a55|a78]\n"); return 2; }
    const char *ty = argv[1];
    int n = atoi(argv[2]);
    int dir = argc > 3 && !strcmp(argv[3], "inv") ? DSP_FFT_INVERSE : DSP_FFT_FORWARD;
    dsp_fft_opts o = {-1, DSP_FFT_CORE_AUTO};
    if (argc > 4) o.core = !strcmp(argv[4], "a55") ? DSP_FFT_CORE_A55 : !strcmp(argv[4], "a78") ? DSP_FFT_CORE_A78 : DSP_FFT_CORE_AUTO;
    dsp_fft_type t = !strcmp(ty, "cs16") ? DSP_FFT_CS16 : !strcmp(ty, "rf32") ? DSP_FFT_RF32
                   : !strcmp(ty, "rs16") ? DSP_FFT_RS16 : DSP_FFT_CF32;
    dsp_fft_plan *p = dsp_fft_plan_create(n, t, dir, &o);
    if (!p) { fprintf(stderr, "unsupported\n"); return 1; }
    float *in = calloc(2 * n + 4, sizeof(float)), *out = calloc(2 * n + 4, sizeof(float));
    for (int i = 0; i < 2 * n; i++) ((short *)in)[i] = (short)(i * 7919 % 2001 - 1000);
    if (t == DSP_FFT_CF32 || t == DSP_FFT_RF32)
        for (int i = 0; i < 2 * n; i++) in[i] = (float)(i % 17) - 8.0f;
    dsp_fft_execute(p, in, out);
    marker();
    dsp_fft_execute(p, in, out);
    marker();
    printf("%s n=%d out0=%g\n", ty, n, (double)out[0]);
    dsp_fft_plan_destroy(p);
    return 0;
}
