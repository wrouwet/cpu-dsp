/* Precoding kernels, included once per tuning (precode_a55.c, precode_a78.c)
 * with PK(name) giving the suffixed name. NEON only.
 *
 * Layout: x[l] and y[p] are separate cf32 buffers (one per layer / port).
 * Four REs per step: LD2 splits re/im, then per (port, layer) four
 * multiply-accumulates by weight lanes (FMLA/FMLS by element):
 *   yr += wr xr - wi xi,   yi += wr xi + wi xr.
 * Ports are taken in pairs so that four accumulator chains are in flight
 * (FMLA latency 4 on the A55, which retires writes in order).
 */
#include "internal.h"

#if OFDM_NEON

/* W row p as weight vectors: lanes (wr0, wi0, wr1, wi1) for layers 0-1 and
 * (wr2, wi2, wr3, wi3) for layers 2-3. */
#define WLO(w, p, L) vld1q_f32((const float *)((w) + (size_t)(p) * (((L) + 1) & ~1u)))
#define WHI(w, p, L) vld1q_f32((const float *)((w) + (size_t)(p) * (((L) + 1) & ~1u) + 2))

#define MAC(yr, yi, xr, xi, wv, lr, li) do {                                   \
    yr = vfmaq_laneq_f32(yr, xr, wv, lr); yr = vfmsq_laneq_f32(yr, xi, wv, li); \
    yi = vfmaq_laneq_f32(yi, xi, wv, lr); yi = vfmaq_laneq_f32(yi, xr, wv, li); \
} while (0)

/* Interleaved form (no LD2/ST2, which both models charge to the FP pipes):
 * for x = (r0, i0, r1, i1) and w = a + jb,
 *   w x = a x + b xs,   xs = (-i0, r0, -i1, r1) = REV64(x) with lanes 0, 2
 * negated (one REV64 + one EOR per layer vector, shared by all ports).
 * Per (port, layer) and 2 REs: two FMLA by element. Up to 4 ports per pass
 * (NP), U vectors (2U REs) per step. */
static inline __attribute__((always_inline)) void
PK(group)(const float *const *x, float *const *y, const dsp_cf32_t *w, size_t n,
          const unsigned L, const unsigned NP, const unsigned U)
{
    static const uint32_t sg_[4] = {0x80000000u, 0, 0x80000000u, 0};
    const uint32x4_t sg = vld1q_u32(sg_);
    float32x4_t wl[4], wh[4];
    for (unsigned q = 0; q < NP; q++) {
        wl[q] = WLO(w, q, L);
        wh[q] = L > 2 ? WHI(w, q, L) : wl[q];
    }
    for (size_t i = 0; i < n; i += 2 * U) {
        float32x4_t xv[4][2], xs[4][2], acc[4][2];
        for (unsigned l = 0; l < L; l++)
            for (unsigned u = 0; u < U; u++) {
                xv[l][u] = vld1q_f32(x[l] + 2 * i + 4 * u);
                xs[l][u] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vrev64q_f32(xv[l][u])), sg));
            }
        for (unsigned q = 0; q < NP; q++)
            for (unsigned u = 0; u < U; u++) {
                float32x4_t t = vmulq_laneq_f32(xv[0][u], wl[q], 0);
                t = vfmaq_laneq_f32(t, xs[0][u], wl[q], 1);
                if (L > 1) { t = vfmaq_laneq_f32(t, xv[1][u], wl[q], 2); t = vfmaq_laneq_f32(t, xs[1][u], wl[q], 3); }
                if (L > 2) { t = vfmaq_laneq_f32(t, xv[2][u], wh[q], 0); t = vfmaq_laneq_f32(t, xs[2][u], wh[q], 1); }
                if (L > 3) { t = vfmaq_laneq_f32(t, xv[3][u], wh[q], 2); t = vfmaq_laneq_f32(t, xs[3][u], wh[q], 3); }
                acc[q][u] = t;
            }
        for (unsigned q = 0; q < NP; q++)
            for (unsigned u = 0; u < U; u++) vst1q_f32(y[q] + 2 * i + 4 * u, acc[q][u]);
    }
}

/* n multiple of 4 */
static inline __attribute__((always_inline)) void
PK(block)(const float *const *x, float *const *y, unsigned P, const dsp_cf32_t *w,
          size_t n, const unsigned L)
{
    const unsigned S = (L + 1) & ~1u;           /* padded row stride */
    const unsigned U = L <= 2 ? 2 : 1;
    unsigned p = 0;
    for (; p + 4 <= P; p += 4) PK(group)(x, y + p, w + p * S, n, L, 4, U);
    switch (P - p) {
    case 3: PK(group)(x, y + p, w + p * S, n, L, 3, U); break;
    case 2: PK(group)(x, y + p, w + p * S, n, L, 2, U); break;
    case 1: PK(group)(x, y + p, w + p * S, n, L, 1, U); break;
    default: break;
    }
}

/* n multiple of 4; W padded to an even number of layers by the caller for
 * L = 1 and 3 (the unused lanes are never read as weights). */
void PK(precode_cf32)(const float *const *x, unsigned L, float *const *y, unsigned P,
                      const dsp_cf32_t *w, size_t n) OFDM_HIDDEN;
void PK(precode_cf32)(const float *const *x, unsigned L, float *const *y, unsigned P,
                      const dsp_cf32_t *w, size_t n)
{
    switch (L) {
    case 1: PK(block)(x, y, P, w, n, 1); break;
    case 2: PK(block)(x, y, P, w, n, 2); break;
    case 3: PK(block)(x, y, P, w, n, 3); break;
    default: PK(block)(x, y, P, w, n, 4); break;
    }
}

/* y = w * x for one complex weight (ports with a single non-zero entry). */
void PK(scale_cf32)(const float *x, float *y, dsp_cf32_t w, size_t n) OFDM_HIDDEN;
void PK(scale_cf32)(const float *x, float *y, dsp_cf32_t w, size_t n)
{
    float32x4_t wr = vdupq_n_f32(w.re), wi = vdupq_n_f32(w.im);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4x2_t a = vld2q_f32(x + 2 * i), b = vld2q_f32(x + 2 * i + 8), o, q;
        o.val[0] = vfmsq_f32(vmulq_f32(a.val[0], wr), a.val[1], wi);
        o.val[1] = vfmaq_f32(vmulq_f32(a.val[1], wr), a.val[0], wi);
        q.val[0] = vfmsq_f32(vmulq_f32(b.val[0], wr), b.val[1], wi);
        q.val[1] = vfmaq_f32(vmulq_f32(b.val[1], wr), b.val[0], wi);
        vst2q_f32(y + 2 * i, o);
        vst2q_f32(y + 2 * i + 8, q);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t a = vld2q_f32(x + 2 * i), o;
        o.val[0] = vfmsq_f32(vmulq_f32(a.val[0], wr), a.val[1], wi);
        o.val[1] = vfmaq_f32(vmulq_f32(a.val[1], wr), a.val[0], wi);
        vst2q_f32(y + 2 * i, o);
    }
}

/* cs16, Q15 weights: rounding doubling multiply-accumulate (SQRDMLAH), eight
 * REs per step. yr = sum wr xr - wi xi, saturated, one rounding per term. */
#define MAC16(yr, yi, xr, xi, wv, lr, li) do {                                 \
    yr = vqrdmlahq_laneq_s16(yr, xr, wv, lr); yr = vqrdmlshq_laneq_s16(yr, xi, wv, li); \
    yi = vqrdmlahq_laneq_s16(yi, xi, wv, lr); yi = vqrdmlahq_laneq_s16(yi, xr, wv, li); \
} while (0)

static inline __attribute__((always_inline)) void
PK(block16)(const int16_t *const *x, int16_t *const *y, unsigned P, const int16x8_t *wv,
            size_t n, const unsigned L)
{
    const int16_t *x0 = x[0], *x1 = x[L > 1 ? 1 : 0], *x2 = x[L > 2 ? 2 : 0], *x3 = x[L > 3 ? 3 : 0];
    unsigned p = 0;
    for (; p < P; p += 2) {
        int two = p + 1 < P;
        int16x8_t wu = wv[p], ww = two ? wv[p + 1] : wv[p];
        int16_t *yu = y[p], *yv = two ? y[p + 1] : NULL;
        for (size_t i = 0; i < n; i += 8) {
            int16x8_t z = vdupq_n_s16(0), ur = z, ui = z, vr = z, vi = z;
            int16x8x2_t a0 = vld2q_s16(x0 + 2 * i);
            MAC16(ur, ui, a0.val[0], a0.val[1], wu, 0, 1);
            MAC16(vr, vi, a0.val[0], a0.val[1], ww, 0, 1);
            if (L > 1) { int16x8x2_t a = vld2q_s16(x1 + 2 * i); MAC16(ur, ui, a.val[0], a.val[1], wu, 2, 3); MAC16(vr, vi, a.val[0], a.val[1], ww, 2, 3); }
            if (L > 2) { int16x8x2_t a = vld2q_s16(x2 + 2 * i); MAC16(ur, ui, a.val[0], a.val[1], wu, 4, 5); MAC16(vr, vi, a.val[0], a.val[1], ww, 4, 5); }
            if (L > 3) { int16x8x2_t a = vld2q_s16(x3 + 2 * i); MAC16(ur, ui, a.val[0], a.val[1], wu, 6, 7); MAC16(vr, vi, a.val[0], a.val[1], ww, 6, 7); }
            int16x8x2_t ou = {{ur, ui}}, ov = {{vr, vi}};
            vst2q_s16(yu + 2 * i, ou);
            if (two) vst2q_s16(yv + 2 * i, ov);
        }
    }
}

/* n multiple of 8; wv[p] = (wr0, wi0, wr1, wi1, ..., wr3, wi3) of row p. */
void PK(precode_cs16)(const int16_t *const *x, unsigned L, int16_t *const *y, unsigned P,
                      const int16x8_t *wv, size_t n) OFDM_HIDDEN;
void PK(precode_cs16)(const int16_t *const *x, unsigned L, int16_t *const *y, unsigned P,
                      const int16x8_t *wv, size_t n)
{
    switch (L) {
    case 1: PK(block16)(x, y, P, wv, n, 1); break;
    case 2: PK(block16)(x, y, P, wv, n, 2); break;
    case 3: PK(block16)(x, y, P, wv, n, 3); break;
    default: PK(block16)(x, y, P, wv, n, 4); break;
    }
}
#endif
