/* One NR uplink slot through the FFT library: DFT-s-OFDM transform
 * precoding (cs16, 25 PRB = 300 subcarriers), subcarrier mapping, OFDM
 * modulation (inverse 1024-point cf32 FFT, normal CP), then the receiver:
 * CP removal through the batch stride, 14-symbol forward FFT in one call,
 * subcarrier extraction and the inverse DFT. Prints the error vector
 * magnitude of the recovered QPSK symbols. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "dsp/fft.h"

enum { N = 1024, CP = 72, NSYM = 14, M = 300 };

int main(void)
{
    /* plans: created once, shared read-only */
    dsp_fft_opts precode = {9, DSP_FFT_CORE_AUTO};          /* output = DFT / 512 */
    dsp_fft_plan *dft = dsp_fft_plan_create(M, DSP_FFT_CS16, DSP_FFT_FORWARD, &precode);
    dsp_fft_opts unscaled = {0, DSP_FFT_CORE_AUTO};
    dsp_fft_plan *idft = dsp_fft_plan_create(M, DSP_FFT_CS16, DSP_FFT_INVERSE, &unscaled);
    dsp_fft_plan *ifft = dsp_fft_plan_create(N, DSP_FFT_CF32, DSP_FFT_INVERSE, NULL);
    dsp_fft_plan *fft = dsp_fft_plan_create(N, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL);
    if (!dft || !idft || !ifft || !fft) return 1;

    static dsp_cs16_t qpsk[NSYM][M], prec[NSYM][M], back[NSYM][M];
    static dsp_cf32_t grid[NSYM][N], td[NSYM * (N + CP)], rx[NSYM][N];
    srand(1);
    for (int s = 0; s < NSYM; s++)
        for (int k = 0; k < M; k++)
            qpsk[s][k] = (dsp_cs16_t){(int16_t)(rand() & 1 ? 8192 : -8192),
                                      (int16_t)(rand() & 1 ? 8192 : -8192)};
    /* transform precoding of all 14 symbols in one call */
    dsp_fft_execute_batch(dft, qpsk, M, prec, M, NSYM);
    /* map to subcarriers -M/2..M/2-1 around DC (FFT order) */
    for (int s = 0; s < NSYM; s++)
        for (int k = 0; k < M; k++) {
            int bin = (k - M / 2 + N) % N;
            grid[s][bin] = (dsp_cf32_t){prec[s][k].re / 32768.f, prec[s][k].im / 32768.f};
        }
    /* OFDM modulation, then cyclic prefix */
    for (int s = 0; s < NSYM; s++) {
        dsp_cf32_t *sym = td + s * (N + CP);
        dsp_fft_execute(ifft, grid[s], sym + CP);
        for (int t = 0; t < CP; t++) sym[t] = sym[N + t];
    }
    /* receiver: skip each CP through the input distance, 14 FFTs in one call */
    dsp_fft_execute_batch(fft, td + CP, N + CP, rx, N, NSYM);
    double e = 0, p = 0;
    for (int s = 0; s < NSYM; s++) {
        dsp_cs16_t sc[M];
        for (int k = 0; k < M; k++) {
            dsp_cf32_t v = rx[s][(k - M / 2 + N) % N];
            sc[k] = (dsp_cs16_t){(int16_t)lrintf(v.re / N * 32768.f), (int16_t)lrintf(v.im / N * 32768.f)};
        }
        dsp_fft_cs16(idft, sc, back[s]);
        for (int k = 0; k < M; k++) {
            double dr = back[s][k].re * 512.0 / M - qpsk[s][k].re;
            double di = back[s][k].im * 512.0 / M - qpsk[s][k].im;
            e += dr * dr + di * di;
            p += 2.0 * 8192 * 8192;
        }
    }
    printf("EVM %.2f%% (%.1f dB) over %d symbols of %d subcarriers\n", 100 * sqrt(e / p),
           10 * log10(e / p), NSYM, M);
    dsp_fft_plan_destroy(dft); dsp_fft_plan_destroy(idft);
    dsp_fft_plan_destroy(ifft); dsp_fft_plan_destroy(fft);
    return 0;
}
