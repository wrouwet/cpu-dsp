/* Internal declarations of the filter library. */
#ifndef FILT_INT_H
#define FILT_INT_H

#include <stddef.h>
#include <stdint.h>
#include "dsp/filter.h"

#if defined(__aarch64__) && !defined(DSP_FILT_NO_SIMD)
#define FILT_NEON 1
#else
#define FILT_NEON 0
#endif

#if FILT_NEON
#include <arm_neon.h>
#endif
#include <string.h>

/* Copy n floats. glibc's memcpy uses LDP Q, which the Cortex-A55 issues as
 * 6 load cycles; plain LDR/STR Q pairs run at one 16-byte load per cycle. */
static inline void filt_copy(float *d, const float *s, size_t n)
{
#if FILT_NEON
    size_t i = 0;
    if (n >= 16) {            /* software pipelined: stores never wait on their loads */
        float32x4_t a = vld1q_f32(s), b = vld1q_f32(s + 4), c = vld1q_f32(s + 8), e = vld1q_f32(s + 12);
        for (i = 16; i + 16 <= n; i += 16) {
            float32x4_t na = vld1q_f32(s + i), nb = vld1q_f32(s + i + 4);
            float32x4_t nc = vld1q_f32(s + i + 8), ne = vld1q_f32(s + i + 12);
            vst1q_f32(d + i - 16, a);
            vst1q_f32(d + i - 12, b);
            vst1q_f32(d + i - 8, c);
            vst1q_f32(d + i - 4, e);
            a = na;
            b = nb;
            c = nc;
            e = ne;
        }
        vst1q_f32(d + i - 16, a);
        vst1q_f32(d + i - 12, b);
        vst1q_f32(d + i - 8, c);
        vst1q_f32(d + i - 4, e);
    }
    for (; i < n; i++)
        d[i] = s[i];
#else
    memcpy(d, s, n * sizeof(float));
#endif
}

#define FILT_ALIGN(x) (((x) + 15) & ~(size_t)15)

/* ---- generated designs (filt_tables.c) ---- */
#define FILT_HB_N 4
#define FILT_RAT_N 6
#define FILT_RRC_N 12

struct filt_hb_design {
    int K;                    /* length 4K-1, 2K non-zero side taps */
    const float *g;           /* side taps: h[2j] = g[j] (centre h[2K-1] = 0.5) */
};
struct filt_rat_design {
    int L, M, T;              /* prototype length T*L, gain L */
    const float *h;
};
struct filt_rrc_design {
    int rolloff_pct, sps, n;
    const float *h;
};
extern const struct filt_hb_design filt_hb_designs[FILT_HB_N];
extern const struct filt_rat_design filt_rat_designs[FILT_RAT_N];
extern const struct filt_rrc_design filt_rrc_designs[FILT_RRC_N];

/* ---- kernel variants ---- */
int filt_cpu_resolve(dsp_filt_cpu cpu);       /* -> DSP_FILT_CPU_A55 or _A78 */

/* FIR block kernels: y[j] = sum_u r[u] x[j + u] for j in [0, n), u in [0, T),
 * reading x[0 .. n+T-2]; r = taps reversed. */
void filt_fir_rf32_ref(const float *x, float *y, size_t n, const float *r, int T);
void filt_fir_cf32c_ref(const float *x, float *y, size_t n, const float *rc, int T);
void filt_fir_rs16_ref(const int16_t *x, int16_t *y, size_t n, const int16_t *r, int T);
#if FILT_NEON
void filt_fir_rf32_neon(const float *x, float *y, size_t n, const float *r, int T, int cpu);
void filt_fir_cf32c_neon(const float *x, float *y, size_t n, const float *rc, int T, int cpu);
void filt_fir_rs16_neon(const int16_t *x, int16_t *y, size_t n, const int16_t *r, int T, int cpu);
#endif

/* ---- resampler stages ---- */
enum { ST_FIR, ST_HBDEC, ST_HBINT, ST_POLY };

struct filt_stage {
    int type, L, M, S, H;     /* period: L outputs per M inputs; span S; history H = S-1 */
    int T, K;                 /* taps per phase (POLY, FIR), half-band K */
    int pos, pos0;            /* window start of the next period (0..M-1); after reset */
    float *hist;              /* H history samples, then room for one chunk of input */
    const float *taps;        /* FIR: reversed taps; POLY: L phases x T, reversed;
                                 HB: reversed side taps (2K) */
    int *off;                 /* POLY: window offset of output q in the period */
    int *ph;                  /* POLY: phase of output q */
    double delay;             /* group delay in this stage's input samples */
};

/* J periods: J*L outputs from x[0 .. (J-1)M + S - 1]. */
void filt_stage_run_ref(const struct filt_stage *st, const float *x, float *y, size_t J);
#if FILT_NEON
void filt_stage_run_neon(const struct filt_stage *st, const float *x, float *y, size_t J, int cpu);
#endif

/* conversions used inside the library */
void filt_cs16_to_cf32_q15(const int16_t *in, float *out, size_t n);
void filt_cf32_to_cs16_q15(const float *in, int16_t *out, size_t n);

#endif
