/* NEON kernels for FIR filters and resampler stages (cf32 and cs16).
 *
 * FIR (real taps, by-element): 16 outputs = 8 accumulators of two complex
 * outputs each; taps four at a time from one q register (FMLA by element).
 * The loop runs tap-major: the 8 FMAs of one tap go to 8 different
 * accumulators, so on the in-order Cortex-A55 no FMA waits for the
 * previous one (4-cycle latency), and on the Cortex-A78 the 8 independent
 * chains fill both FP pipes. Per 4 taps x 16 outputs: 32 FMLA, 18 LDR Q,
 * i.e. 0.5 FMLA per output and tap (1 cycle per 2 on A55, 1 per 4 on A78).
 */
#include "filt_int.h"
#if FILT_NEON
#include <arm_neon.h>

/* ---- the 16-output by-element FIR core ---- */

#define Z4 vdupq_n_f32(0)
#define ACC_DECL float32x4_t a0 = Z4, a1 = Z4, a2 = Z4, a3 = Z4, a4 = Z4, a5 = Z4, a6 = Z4, a7 = Z4

/* acc_p += h[k] * W(2p + k + base), windows from LW(s) */
#define TAPK(k)                                                                  \
    a0 = vfmaq_laneq_f32(a0, LW(0 + k), h, k);                                   \
    a1 = vfmaq_laneq_f32(a1, LW(2 + k), h, k);                                   \
    a2 = vfmaq_laneq_f32(a2, LW(4 + k), h, k);                                   \
    a3 = vfmaq_laneq_f32(a3, LW(6 + k), h, k);                                   \
    a4 = vfmaq_laneq_f32(a4, LW(8 + k), h, k);                                   \
    a5 = vfmaq_laneq_f32(a5, LW(10 + k), h, k);                                  \
    a6 = vfmaq_laneq_f32(a6, LW(12 + k), h, k);                                  \
    a7 = vfmaq_laneq_f32(a7, LW(14 + k), h, k)

#define TAP1(hv)                                                                 \
    a0 = vfmaq_f32(a0, LW(0), hv); a1 = vfmaq_f32(a1, LW(2), hv);                \
    a2 = vfmaq_f32(a2, LW(4), hv); a3 = vfmaq_f32(a3, LW(6), hv);                \
    a4 = vfmaq_f32(a4, LW(8), hv); a5 = vfmaq_f32(a5, LW(10), hv);               \
    a6 = vfmaq_f32(a6, LW(12), hv); a7 = vfmaq_f32(a7, LW(14), hv)

/* Runs taps r[0..T) over windows LW(u + s): xb advanced per tap group. */
#define FIR16_BODY(STEP)                                                         \
    {                                                                            \
        int u = 0;                                                               \
        const float *xb = xs;                                                    \
        for (; u + 4 <= T; u += 4, xb += 4 * (STEP)) {                           \
            float32x4_t h = vld1q_f32(r + u);                                    \
            TAPK(0); TAPK(1); TAPK(2); TAPK(3);                                  \
        }                                                                        \
        for (; u < T; u++, xb += (STEP)) {                                       \
            float32x4_t hv = vdupq_n_f32(r[u]);                                  \
            TAP1(hv);                                                            \
        }                                                                        \
    }

static inline float32x4_t ld_even(const float *p)
{
    return vreinterpretq_f32_f64(vld2q_f64((const double *)p).val[0]);
}
static inline float32x4_t ld_odd(const float *p)
{
    return vreinterpretq_f32_f64(vld2q_f64((const double *)p).val[1]);
}

/* two complex outputs from one window per tap (tails) */
static inline float32x4_t fir2(const float *xs, const float *r, int T, int step_even)
{
    float32x4_t a = Z4;
    for (int u = 0; u < T; u++) {
        float32x4_t w = step_even ? ld_even(xs + 4 * u) : vld1q_f32(xs + 2 * u);
        a = vfmaq_n_f32(a, w, r[u]);
    }
    return a;
}

void filt_fir_rf32_neon(const float *x, float *y, size_t n, const float *r, int T, int cpu)
{
    (void)cpu;
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const float *xs = x + 2 * j;
        ACC_DECL;
#define LW(s) vld1q_f32(xb + 2 * (s))
        FIR16_BODY(2);
#undef LW
        float *o = y + 2 * j;
        vst1q_f32(o, a0); vst1q_f32(o + 4, a1); vst1q_f32(o + 8, a2); vst1q_f32(o + 12, a3);
        vst1q_f32(o + 16, a4); vst1q_f32(o + 20, a5); vst1q_f32(o + 24, a6); vst1q_f32(o + 28, a7);
    }
    for (; j + 2 <= n; j += 2)
        vst1q_f32(y + 2 * j, fir2(x + 2 * j, r, T, 0));
    if (j < n)
        filt_fir_rf32_ref(x + 2 * j, y + 2 * j, n - j, r, T);
}

/* Complex taps: y = sum (hr + j hi) x = acc_r + j-rotation of acc_i, where
 * acc_r = sum hr x and acc_i = sum hi x (both by element), then
 * j * acc_i = [-im, re]. 8 outputs per block (16 accumulators would not
 * fit beside the windows). */
void filt_fir_cf32c_neon(const float *x, float *y, size_t n, const float *rc, int T, int cpu)
{
    (void)cpu;
    const float *rr = rc, *ri = rc + ((T + 7) & ~7);
    const float32x4_t sg = { -1, 1, -1, 1 };
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const float *xb = x + 2 * j;
        float32x4_t r0 = Z4, r1 = Z4, r2 = Z4, r3 = Z4, i0 = Z4, i1 = Z4, i2 = Z4, i3 = Z4;
        int u = 0;
        for (; u + 4 <= T; u += 4, xb += 8) {
            float32x4_t hr = vld1q_f32(rr + u), hi = vld1q_f32(ri + u);
#define CK(k)                                                                    \
    {                                                                            \
        float32x4_t w0 = vld1q_f32(xb + 2 * (k)), w1 = vld1q_f32(xb + 2 * (k) + 4); \
        float32x4_t w2 = vld1q_f32(xb + 2 * (k) + 8), w3 = vld1q_f32(xb + 2 * (k) + 12); \
        r0 = vfmaq_laneq_f32(r0, w0, hr, k); r1 = vfmaq_laneq_f32(r1, w1, hr, k);  \
        r2 = vfmaq_laneq_f32(r2, w2, hr, k); r3 = vfmaq_laneq_f32(r3, w3, hr, k);  \
        i0 = vfmaq_laneq_f32(i0, w0, hi, k); i1 = vfmaq_laneq_f32(i1, w1, hi, k);  \
        i2 = vfmaq_laneq_f32(i2, w2, hi, k); i3 = vfmaq_laneq_f32(i3, w3, hi, k);  \
    }
            CK(0) CK(1) CK(2) CK(3)
#undef CK
        }
        for (; u < T; u++, xb += 2) {
            float32x4_t w0 = vld1q_f32(xb), w1 = vld1q_f32(xb + 4);
            float32x4_t w2 = vld1q_f32(xb + 8), w3 = vld1q_f32(xb + 12);
            r0 = vfmaq_n_f32(r0, w0, rr[u]); r1 = vfmaq_n_f32(r1, w1, rr[u]);
            r2 = vfmaq_n_f32(r2, w2, rr[u]); r3 = vfmaq_n_f32(r3, w3, rr[u]);
            i0 = vfmaq_n_f32(i0, w0, ri[u]); i1 = vfmaq_n_f32(i1, w1, ri[u]);
            i2 = vfmaq_n_f32(i2, w2, ri[u]); i3 = vfmaq_n_f32(i3, w3, ri[u]);
        }
        float *o = y + 2 * j;
        vst1q_f32(o, vfmaq_f32(r0, vrev64q_f32(i0), sg));
        vst1q_f32(o + 4, vfmaq_f32(r1, vrev64q_f32(i1), sg));
        vst1q_f32(o + 8, vfmaq_f32(r2, vrev64q_f32(i2), sg));
        vst1q_f32(o + 12, vfmaq_f32(r3, vrev64q_f32(i3), sg));
    }
    if (j < n)
        filt_fir_cf32c_ref(x + 2 * j, y + 2 * j, n - j, rc, T);
}

/* cs16, real Q15 taps: SMLAL by element into int32 (exact), 16 outputs =
 * 4 quads x 2 accumulators, taps 8 at a time; SQRSHRN #15 rounds half up
 * and saturates. Same 0.5 MAC instruction per output and tap as cf32: the
 * widening MAC handles 4 lanes, like a float FMLA. */
void filt_fir_rs16_neon(const int16_t *x, int16_t *y, size_t n, const int16_t *r, int T, int cpu)
{
    (void)cpu;
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const int16_t *xb = x + 2 * j;
        int32x4_t l0 = vdupq_n_s32(0), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
        int u = 0;
        for (; u + 8 <= T; u += 8, xb += 16) {
            int16x8_t h = vld1q_s16(r + u);
#define SK(k)                                                                    \
    {                                                                            \
        int16x8_t w0 = vld1q_s16(xb + 2 * (k)), w1 = vld1q_s16(xb + 2 * (k) + 8);  \
        int16x8_t w2 = vld1q_s16(xb + 2 * (k) + 16), w3 = vld1q_s16(xb + 2 * (k) + 24); \
        l0 = vmlal_laneq_s16(l0, vget_low_s16(w0), h, k); h0 = vmlal_high_laneq_s16(h0, w0, h, k); \
        l1 = vmlal_laneq_s16(l1, vget_low_s16(w1), h, k); h1 = vmlal_high_laneq_s16(h1, w1, h, k); \
        l2 = vmlal_laneq_s16(l2, vget_low_s16(w2), h, k); h2 = vmlal_high_laneq_s16(h2, w2, h, k); \
        l3 = vmlal_laneq_s16(l3, vget_low_s16(w3), h, k); h3 = vmlal_high_laneq_s16(h3, w3, h, k); \
    }
            SK(0) SK(1) SK(2) SK(3) SK(4) SK(5) SK(6) SK(7)
#undef SK
        }
        for (; u < T; u++, xb += 2) {
            int16_t t = r[u];
            int16x8_t w0 = vld1q_s16(xb), w1 = vld1q_s16(xb + 8), w2 = vld1q_s16(xb + 16), w3 = vld1q_s16(xb + 24);
            l0 = vmlal_n_s16(l0, vget_low_s16(w0), t); h0 = vmlal_high_n_s16(h0, w0, t);
            l1 = vmlal_n_s16(l1, vget_low_s16(w1), t); h1 = vmlal_high_n_s16(h1, w1, t);
            l2 = vmlal_n_s16(l2, vget_low_s16(w2), t); h2 = vmlal_high_n_s16(h2, w2, t);
            l3 = vmlal_n_s16(l3, vget_low_s16(w3), t); h3 = vmlal_high_n_s16(h3, w3, t);
        }
        int16_t *o = y + 2 * j;
        vst1q_s16(o, vqrshrn_high_n_s32(vqrshrn_n_s32(l0, 15), h0, 15));
        vst1q_s16(o + 8, vqrshrn_high_n_s32(vqrshrn_n_s32(l1, 15), h1, 15));
        vst1q_s16(o + 16, vqrshrn_high_n_s32(vqrshrn_n_s32(l2, 15), h2, 15));
        vst1q_s16(o + 24, vqrshrn_high_n_s32(vqrshrn_n_s32(l3, 15), h3, 15));
    }
    if (j < n)
        filt_fir_rs16_ref(x + 2 * j, y + 2 * j, n - j, r, T);
}

/* ---- resampler stages ---- */

/* Half-band decimator: y[j] = sum_u r[u] x[2j + 2u] + x[2j + 2K-1] / 2.
 * The even-sample windows come from LD2 (64-bit lanes = complex). */
static void hbdec_neon(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    const float *r = st->taps;
    int T = 2 * st->K, c = 2 * st->K - 1;
    size_t j = 0;
    for (; j + 16 <= J; j += 16) {
        const float *xs = x + 4 * j;
        ACC_DECL;
#define LW(s) ld_even(xb + 4 * (s))
        FIR16_BODY(4);
#undef LW
        const float *xc = xs + 2 * c;     /* x[2j + c]: odd stream if c is odd */
#define CT(p, a) a = vfmaq_n_f32(a, ld_even(xc + 8 * (p)), 0.5f)
        CT(0, a0); CT(1, a1); CT(2, a2); CT(3, a3); CT(4, a4); CT(5, a5); CT(6, a6); CT(7, a7);
#undef CT
        float *o = y + 2 * j;
        vst1q_f32(o, a0); vst1q_f32(o + 4, a1); vst1q_f32(o + 8, a2); vst1q_f32(o + 12, a3);
        vst1q_f32(o + 16, a4); vst1q_f32(o + 20, a5); vst1q_f32(o + 24, a6); vst1q_f32(o + 28, a7);
    }
    if (j < J) {
        struct filt_stage s2 = *st;
        filt_stage_run_ref(&s2, x + 4 * j, y + 2 * j, J - j);
    }
}

/* Half-band interpolator: ye[j] = sum_u r[u] x[j + u], yo[j] = x[j + K];
 * ST2 on 64-bit lanes interleaves them. */
static void hbint_neon(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    const float *r = st->taps;
    int T = 2 * st->K, K = st->K;
    size_t j = 0;
    for (; j + 16 <= J; j += 16) {
        const float *xs = x + 2 * j;
        ACC_DECL;
#define LW(s) vld1q_f32(xb + 2 * (s))
        FIR16_BODY(2);
#undef LW
        const float *xo = xs + 2 * K;
        double *o = (double *)(y + 4 * j);
#define ST(p, a)                                                                 \
    {                                                                            \
        float64x2x2_t v = { { vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(vld1q_f32(xo + 4 * (p))) } }; \
        vst2q_f64(o + 4 * (p), v);                                               \
    }
        ST(0, a0) ST(1, a1) ST(2, a2) ST(3, a3) ST(4, a4) ST(5, a5) ST(6, a6) ST(7, a7)
#undef ST
    }
    if (j < J)
        filt_stage_run_ref(st, x + 2 * j, y + 4 * j, J - j);
}

/* Polyphase L/M, dot-product form: output (j, q) = sum_i t_p[i] x[jM + off_q + i]
 * with duplicated taps [t0 t0 t1 t1] so one FMLA covers two taps of one
 * complex output; 8 periods of the same q share each tap load. A horizontal
 * add (ZIP1/ZIP2 + FADD) finishes two outputs. */
static inline float32x4_t hsum2(float32x4_t a, float32x4_t b)
{
    float64x2_t da = vreinterpretq_f64_f32(a), db = vreinterpretq_f64_f32(b);
    return vaddq_f32(vreinterpretq_f32_f64(vzip1q_f64(da, db)), vreinterpretq_f32_f64(vzip2q_f64(da, db)));
}

static void poly_neon(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    int L = st->L, M = st->M, T = st->T;
    const float *dup = st->taps + (size_t)L * T;      /* duplicated taps follow */
    for (int q = 0; q < L; q++) {
        const float *t = dup + (size_t)st->ph[q] * 2 * T;
        const float *xq = x + 2 * st->off[q];
        size_t j = 0;
        for (; j + 8 <= J; j += 8) {
            const float *xb = xq + 2 * j * M;
            size_t s = 2 * (size_t)M;
            ACC_DECL;
            for (int i = 0; i < T; i += 2, xb += 4) {
                float32x4_t h = vld1q_f32(t + 2 * i);
                a0 = vfmaq_f32(a0, vld1q_f32(xb), h);
                a1 = vfmaq_f32(a1, vld1q_f32(xb + s), h);
                a2 = vfmaq_f32(a2, vld1q_f32(xb + 2 * s), h);
                a3 = vfmaq_f32(a3, vld1q_f32(xb + 3 * s), h);
                a4 = vfmaq_f32(a4, vld1q_f32(xb + 4 * s), h);
                a5 = vfmaq_f32(a5, vld1q_f32(xb + 5 * s), h);
                a6 = vfmaq_f32(a6, vld1q_f32(xb + 6 * s), h);
                a7 = vfmaq_f32(a7, vld1q_f32(xb + 7 * s), h);
            }
            float32x4_t o01 = hsum2(a0, a1), o23 = hsum2(a2, a3), o45 = hsum2(a4, a5), o67 = hsum2(a6, a7);
            if (L == 1) {
                float *o = y + 2 * j;
                vst1q_f32(o, o01); vst1q_f32(o + 4, o23); vst1q_f32(o + 8, o45); vst1q_f32(o + 12, o67);
            } else {
                double *o = (double *)y + j * L + q;
                vst1q_lane_f64(o, vreinterpretq_f64_f32(o01), 0);
                vst1q_lane_f64(o + L, vreinterpretq_f64_f32(o01), 1);
                vst1q_lane_f64(o + 2 * L, vreinterpretq_f64_f32(o23), 0);
                vst1q_lane_f64(o + 3 * L, vreinterpretq_f64_f32(o23), 1);
                vst1q_lane_f64(o + 4 * L, vreinterpretq_f64_f32(o45), 0);
                vst1q_lane_f64(o + 5 * L, vreinterpretq_f64_f32(o45), 1);
                vst1q_lane_f64(o + 6 * L, vreinterpretq_f64_f32(o67), 0);
                vst1q_lane_f64(o + 7 * L, vreinterpretq_f64_f32(o67), 1);
            }
        }
        for (; j < J; j++) {
            const float *xb = xq + 2 * j * M;
            float32x4_t a = Z4;
            for (int i = 0; i < T; i += 2)
                a = vfmaq_f32(a, vld1q_f32(xb + 2 * i), vld1q_f32(t + 2 * i));
            float32x2_t s = vadd_f32(vget_low_f32(a), vget_high_f32(a));
            vst1_f32(y + 2 * (j * L + q), s);
        }
    }
}

void filt_stage_run_neon(const struct filt_stage *st, const float *x, float *y, size_t J, int cpu)
{
    (void)cpu;
    switch (st->type) {
    case ST_FIR: filt_fir_rf32_neon(x, y, J, st->taps, st->T, cpu); break;
    case ST_HBDEC: hbdec_neon(st, x, y, J); break;
    case ST_HBINT: hbint_neon(st, x, y, J); break;
    default: poly_neon(st, x, y, J); break;
    }
}
#endif
