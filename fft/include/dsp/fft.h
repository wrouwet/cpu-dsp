/* dsp/fft.h: FFTs for 5G NR, LTE and DVB baseband processing on Arm CPUs.
 *
 * Complex transforms (cf32 and cs16) for
 *   - powers of two 16..8192 (OFDM: 128..4096; DVB-T/T2 2K/4K/8K), and
 *   - n = 2^a * 3^b * 5^c with a >= 2 and 12 <= n <= 8192: the LTE/NR
 *     DFT-s-OFDM (SC-FDMA) transform-precoding sizes M = 12 * 2^a 3^b 5^c
 *     up to 3300 (273 PRB), and 1536 (LTE 15 MHz), 3072, 6144;
 * real transforms (f32 and int16), powers of two 32..8192.
 *
 * Definitions (no normalisation in floating point):
 *   forward  X[k] = sum_t x[t] exp(-2 pi i k t / n)
 *   inverse  x[t] = sum_k X[k] exp(+2 pi i k t / n)
 * so inverse(forward(x)) = n x for cf32/rf32.
 *
 * Fixed point (cs16, rs16; Q15 in and out): the result is the transform
 * above multiplied by 2^-shift, with shift chosen at plan time
 * (dsp_fft_opts.shift, 0..log2 n; default ceil(log2 n), i.e. 1/n for
 * powers of two). Power-of-two transforms halve in the first `shift`
 * radix-2 levels and saturate in the others, so with the default shift
 * nothing can overflow as long as every input sample has modulus <= 1.0
 * (|x| <= 32767). Other sizes, and powers of two with
 * DSP_FFT_FLOAT_INTERNAL, compute in float internally and round once at
 * the end (saturating). docs/api.md lists the SQNR per size.
 *
 * Layouts: complex samples are interleaved (re, im). Real transforms of
 * length n take/produce n real samples and n/2+1 complex bins
 * (0..n/2; bins 0 and n/2 have zero imaginary part).
 *
 * Plans are immutable after creation and own their twiddles; one plan may
 * be shared by threads that each pass their own work buffer
 * (dsp_fft_execute_ws). dsp_fft_execute uses a buffer inside the plan and
 * must not run concurrently on the same plan.
 */
#ifndef DSP_FFT_H
#define DSP_FFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

#ifndef DSP_COMPLEX_TYPES_DEFINED   /* shared with the other cpu-dsp headers */
#define DSP_COMPLEX_TYPES_DEFINED
typedef struct { float re, im; } dsp_cf32_t;
typedef struct { int16_t re, im; } dsp_cs16_t;
#endif

typedef enum {
    DSP_FFT_CF32 = 0,   /* complex float32 -> complex float32 */
    DSP_FFT_CS16 = 1,   /* complex Q15 -> complex Q15 */
    DSP_FFT_RF32 = 2,   /* forward: n float -> n/2+1 cf32; inverse: the reverse */
    DSP_FFT_RS16 = 3    /* forward: n int16 -> n/2+1 cs16; inverse: the reverse */
} dsp_fft_type;

typedef enum { DSP_FFT_FORWARD = -1, DSP_FFT_INVERSE = 1 } dsp_fft_dir;

/* Which kernels a plan uses on AArch64 (ignored elsewhere), fixed per plan.
 * AUTO = A55: assembly scheduled for the in-order Cortex-A55, also the
 * best choice on big cores; use it for threads that migrate between A55
 * and A78 cores. A78: radix-8 passes, a few percent faster on Cortex-A78
 * class cores, slower on the A55; float results differ from AUTO in the
 * last bits (Q15 power-of-two results do not). docs/api.md has numbers. */
typedef enum {
    DSP_FFT_CORE_AUTO = 0,
    DSP_FFT_CORE_A55 = 1,   /* in-order, one 128-bit NEON pipe */
    DSP_FFT_CORE_A78 = 2    /* out-of-order, two 128-bit NEON pipes */
} dsp_fft_core;

/* dsp_fft_opts.flags */
#define DSP_FFT_FLOAT_INTERNAL 1   /* cs16/rs16 powers of two: compute in float and round
                                      once (about 80 dB SQNR at any level, the speed of
                                      cf32) instead of the Q15 engine (per-level
                                      rounding, about 1.4x faster than cf32) */

typedef struct {
    int shift;          /* cs16/rs16: total right shift 0..log2 n; -1 = default */
    dsp_fft_core core;  /* kernel selection, default AUTO */
    int flags;          /* DSP_FFT_FLOAT_INTERNAL; 0 = default */
} dsp_fft_opts;

typedef struct dsp_fft_plan dsp_fft_plan;

/* Returns NULL for an unsupported size/type or out of memory. opts may be
 * NULL (defaults). */
dsp_fft_plan *dsp_fft_plan_create(int n, dsp_fft_type type, dsp_fft_dir dir,
                                  const dsp_fft_opts *opts);
void dsp_fft_plan_destroy(dsp_fft_plan *p);

/* 1 if dsp_fft_plan_create(n, type, ...) would succeed. */
int dsp_fft_supported(int n, dsp_fft_type type);

/* One transform. in and out may be the same buffer (in place) when the
 * input and output element counts match (complex types); for real types
 * in place is allowed too (the buffer must hold n/2+1 complex). Returns 0,
 * or -1 on bad arguments. */
int dsp_fft_execute(const dsp_fft_plan *p, const void *in, void *out);

/* `count` transforms: input t at in + t*in_dist elements, output t at
 * out + t*out_dist elements (elements of the input/output sample type:
 * complex samples for cf32/cs16 and the spectrum side of real
 * transforms, real samples for the time side of real transforms). E.g.
 * 14 OFDM symbols with cyclic prefix: in = first symbol after its CP,
 * in_dist = n + cp (equal CPs), out_dist = n. In place when in == out and
 * in_dist == out_dist. */
int dsp_fft_execute_batch(const dsp_fft_plan *p, const void *in, ptrdiff_t in_dist,
                          void *out, ptrdiff_t out_dist, int count);

/* As dsp_fft_execute(_batch) with a caller-owned work buffer of
 * dsp_fft_work_size(p) bytes (16-byte aligned), so threads can share a
 * plan. */
size_t dsp_fft_work_size(const dsp_fft_plan *p);
int dsp_fft_execute_ws(const dsp_fft_plan *p, const void *in, void *out, void *work);
int dsp_fft_execute_batch_ws(const dsp_fft_plan *p, const void *in, ptrdiff_t in_dist,
                             void *out, ptrdiff_t out_dist, int count, void *work);

/* Plan properties. */
int dsp_fft_size(const dsp_fft_plan *p);
int dsp_fft_shift(const dsp_fft_plan *p);   /* cs16/rs16 shift in use, else 0 */

/* Typed wrappers. */
static inline int dsp_fft_cf32(const dsp_fft_plan *p, const dsp_cf32_t *in, dsp_cf32_t *out)
{ return dsp_fft_execute(p, in, out); }
static inline int dsp_fft_cs16(const dsp_fft_plan *p, const dsp_cs16_t *in, dsp_cs16_t *out)
{ return dsp_fft_execute(p, in, out); }

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
