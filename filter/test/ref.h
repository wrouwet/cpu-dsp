/* Test helpers: random numbers, double-precision references, and O-RAN
 * compression references written from the WG4 CUS Annex A formulas. */
#ifndef FILT_TEST_REF_H
#define FILT_TEST_REF_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

extern int g_fail;
#define CHECK(c, ...)                                                            \
    do {                                                                         \
        if (!(c)) {                                                              \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                          \
            printf(__VA_ARGS__);                                                 \
            printf("\n");                                                        \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

uint32_t rnd(void);
void rnd_seed(uint32_t s);
double urand(void);                     /* [0, 1) */
double grand(void);                     /* N(0, 1) */

/* y[o] = sum_n h[n] u[o*M - n], u[i*L] = x[i], u = 0 elsewhere and for
 * negative indices. nx inputs, ny outputs (complex, double). */
void ref_resample(const double *x, size_t nx, double *y, size_t ny,
                  const double *h, int nh, int L, int M);
/* SNR in dB of a (float) against reference r (double), n complex. */
double snr_db(const float *a, const double *r, size_t n);

/* O-RAN BFP and mu-law from the annex formulas (floating point exponent
 * search, explicit bit-by-bit MSB-first packing). */
void spec_bfp_compress(const int16_t *x, uint8_t *out, int w);       /* one PRB */
void spec_bfp_decompress(const uint8_t *in, int16_t *x, int w);
void spec_mulaw_compress(const int16_t *x, uint8_t *out, int w);
void spec_mulaw_decompress(const uint8_t *in, int16_t *x, int w);
#endif
