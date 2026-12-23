/* Internal declarations of the sync library. Not installed. */
#ifndef SYNC_INTERNAL_H
#define SYNC_INTERNAL_H

#include <stdint.h>
#include "dsp/sync.h"

#if defined(__aarch64__) && !defined(DSP_SYNC_NO_SIMD) && !defined(NR5G_NO_SIMD)
#define SYNC_NEON 1
#include <arm_neon.h>
#endif

#define SYNC_PI 3.14159265358979323846
#define SYNC_2PI 6.28318530717958647692

/* Resolved implementation for this call: GENERIC, A55 or A78. */
enum dsp_sync_impl sync_impl(void);

/* Internal FFT (fft.c): power-of-two n in 2..8192. */
void sync_fft(int n, int inverse, const float *in, float *out);

/* m-sequences (seq.c): x(i+7) = x(i+4) + x(i) (NR PSS/SSS x0),
 * x(i+7) = x(i+1) + x(i) (SSS x1), initial 1110110 / 0000001 per the spec. */
void sync_nr_mseq(int which, int8_t s[127]);   /* which: 0 PSS, 1 SSS x0, 2 SSS x1; +-1 values */

/* PSS correlation kernels (pss.c / pss_kern.c).
 * x: int8 I/Q, lags + L samples readable (+16 bytes slack);
 * rep: replica packed by pss_pack_s8 (3 hypotheses); L multiple of 8;
 * out: metric[h][lag] (un-normalised sum over segments of |c_s|^2), float.
 * nlag multiple of 8. */
void sync_pss_corr_s8_c(const int8_t *x, const int8_t *rep, int L, int nseg, long nlag,
                        float *out, long ostride);
#ifdef SYNC_NEON
void sync_pss_corr_s8_neon(const int8_t *x, const int8_t *rep, int L, int nseg, long nlag,
                           float *out, long ostride);
void sync_pss_corr_s8_a55(const int8_t *x, const int8_t *rep, int L, int nseg, long nlag,
                          float *out, long ostride);
#endif

/* DVB-S2 header correlation kernel (dvbs2.c). */

/* Fast Walsh-Hadamard transform of n complex floats (cf32), in place, natural order. */
void sync_fwht_cf32(float *x, int n);

static inline int sync_ilog2(unsigned n) { int l = 0; while ((1u << l) < n) l++; return l; }

#endif
