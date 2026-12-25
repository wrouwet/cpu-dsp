/* Test helpers: random numbers, channels, double-precision references. */
#ifndef SYNC_TEST_REF_H
#define SYNC_TEST_REF_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "dsp/sync.h"

#define PI2 6.283185307179586

extern int ref_fail;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                    \
            printf(__VA_ARGS__);                                           \
            printf("\n");                                                  \
            ref_fail++;                                                    \
        }                                                                  \
    } while (0)

void rnd_seed(uint64_t s);
uint64_t rnd_u64(void);
double rnd_uni(void);                  /* [0,1) */
double rnd_gauss(void);                /* N(0,1) */
/* complex AWGN of variance n0 (n0/2 per component) added to x (double cf) */
void add_awgn(double *x, long n, double n0);
/* multipath: y[t] = sum taps h_i x[t - d_i]; ntap taps with exponential
 * power profile (decay per tap), random Rayleigh gains, unit total power */
void multipath(const double *x, double *y, long n, int ntap, const int *delay, double decay);
/* CFO: x[t] *= e^{j 2 pi f t + phi} (f in cycles/sample) */
void apply_cfo(double *x, long n, double f, double phi);
/* conversions */
void d2f(const double *x, float *y, long n);          /* n complex */
void d2s16(const double *x, int16_t *y, long n, double scale);
/* direct DFT in double, sign -1 forward */
void dft_d(const double *x, double *X, int n, int sign);
/* NR SSB time-domain synthesis at nfft (k0 = -120 for SSB subcarrier 0):
 * symbols 0 PSS, 1 PBCH (random QPSK), 2 SSS (+PBCH sides), 3 PBCH; with
 * CP of nfft * 9 / 128. Writes 4 * (nfft + cp) samples; returns the offset
 * of the PSS useful part. The grid (4 x 240) is returned if grid != NULL. */
int nr_ssb_synth(int nfft, int ncellid, int issb_bar, double *out, double *grid);
/* random OFDM-like filler (complex Gaussian, unit power) */
void filler(double *x, long n);
#endif
