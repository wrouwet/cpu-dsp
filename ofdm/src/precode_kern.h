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
    /* local pointer copies: the stores could otherwise alias x[] and y[] */
    const float *xp[4];
    float *yp[4];
    for (unsigned l = 0; l < 4; l++) xp[l] = x[l < L ? l : 0];
    for (unsigned q = 0; q < 4; q++) yp[q] = y[q < NP ? q : 0];
    for (size_t i = 0; i < n; i += 2 * U) {
        float32x4_t xv[4][2], xs[4][2], acc[4][2];
        for (unsigned l = 0; l < L; l++)
            for (unsigned u = 0; u < U; u++) {
                xv[l][u] = vld1q_f32(xp[l] + 2 * i + 4 * u);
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
            for (unsigned u = 0; u < U; u++) vst1q_f32(yp[q] + 2 * i + 4 * u, acc[q][u]);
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

/* Interleaved cs16: x = (r0, i0, r1, i1, ...) (4 REs per vector),
 *   w x = a x + b xs,  xs = (-i0, r0, -i1, r1, ...)  (-i saturated),
 * xs = REV32 then SQNEG + BSL on the re lanes, shared by all ports; then
 * two SQRDMLAH by lane per (port, layer) and 4 REs. Weights stay lanes
 * (4 registers for 4 ports), which leaves room for 4-8 accumulators. */
static inline __attribute__((always_inline)) void
PK(group16)(const int16_t *const *x, int16_t *const *y, const int16x8_t *wv, size_t n,
            const unsigned L, const unsigned NP, const unsigned U)
{
    static const uint16_t ev_[8] = {0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0};
    const uint16x8_t ev = vld1q_u16(ev_);
    int16x8_t wa[4];
    for (unsigned q = 0; q < NP; q++) wa[q] = wv[q];
    const int16_t *xp[4];
    int16_t *yp[4];
    for (unsigned l = 0; l < 4; l++) xp[l] = x[l < L ? l : 0];
    for (unsigned q = 0; q < 4; q++) yp[q] = y[q < NP ? q : 0];
    for (size_t i = 0; i < n; i += 4 * U) {
        int16x8_t xv[4][2], xs[4][2], acc[4][2];
        for (unsigned l = 0; l < L; l++)
            for (unsigned u = 0; u < U; u++) {
                xv[l][u] = vld1q_s16(xp[l] + 2 * i + 8 * u);
                int16x8_t r = vrev32q_s16(xv[l][u]);
                xs[l][u] = vbslq_s16(ev, vqnegq_s16(r), r);
            }
        for (unsigned q = 0; q < NP; q++)
            for (unsigned u = 0; u < U; u++) {
                int16x8_t t = vdupq_n_s16(0);
                t = vqrdmlahq_laneq_s16(t, xv[0][u], wa[q], 0);
                t = vqrdmlahq_laneq_s16(t, xs[0][u], wa[q], 1);
                if (L > 1) { t = vqrdmlahq_laneq_s16(t, xv[1][u], wa[q], 2); t = vqrdmlahq_laneq_s16(t, xs[1][u], wa[q], 3); }
                if (L > 2) { t = vqrdmlahq_laneq_s16(t, xv[2][u], wa[q], 4); t = vqrdmlahq_laneq_s16(t, xs[2][u], wa[q], 5); }
                if (L > 3) { t = vqrdmlahq_laneq_s16(t, xv[3][u], wa[q], 6); t = vqrdmlahq_laneq_s16(t, xs[3][u], wa[q], 7); }
                acc[q][u] = t;
            }
        for (unsigned q = 0; q < NP; q++)
            for (unsigned u = 0; u < U; u++) vst1q_s16(yp[q] + 2 * i + 8 * u, acc[q][u]);
    }
}

#ifdef PRECODE16_VECB
/* Variant for out-of-order cores: w x = a x + B rev32(x) with the sign in
 * a weight vector B = (-b, b, -b, b, ...) (-b saturated): one prep op per
 * layer instead of three, at the cost of P*L weight registers (spills
 * and in-order stalls on the A55, ~2x faster in the A78 model at 4x4).
 * Results differ from the A55 variant only when x.im or w.im is -32768. */
static inline __attribute__((always_inline)) void
PK(group16b)(const int16_t *const *x, int16_t *const *y, const int16x8_t *wv, size_t n,
             const unsigned L, const unsigned NP)
{
    int16x8_t wa[4], wb[4][4];
    for (unsigned q = 0; q < NP; q++) {
        wa[q] = wv[q];
        int16_t bl[4] = {vgetq_lane_s16(wv[q], 1), vgetq_lane_s16(wv[q], 3),
                         vgetq_lane_s16(wv[q], 5), vgetq_lane_s16(wv[q], 7)};
        for (unsigned l = 0; l < L; l++) {
            int16_t b = bl[l], nb = b == INT16_MIN ? INT16_MAX : (int16_t)-b;
            int16_t t[8] = {nb, b, nb, b, nb, b, nb, b};
            wb[q][l] = vld1q_s16(t);
        }
    }
    const int16_t *xp[4];
    int16_t *yp[4];
    for (unsigned l = 0; l < 4; l++) xp[l] = x[l < L ? l : 0];
    for (unsigned q = 0; q < 4; q++) yp[q] = y[q < NP ? q : 0];
    for (size_t i = 0; i < n; i += 4) {
        int16x8_t xv[4], xr[4];
        for (unsigned l = 0; l < L; l++) {
            xv[l] = vld1q_s16(xp[l] + 2 * i);
            xr[l] = vrev32q_s16(xv[l]);
        }
        for (unsigned q = 0; q < NP; q++) {
            int16x8_t t = vdupq_n_s16(0);
            t = vqrdmlahq_laneq_s16(t, xv[0], wa[q], 0); t = vqrdmlahq_s16(t, xr[0], wb[q][0]);
            if (L > 1) { t = vqrdmlahq_laneq_s16(t, xv[1], wa[q], 2); t = vqrdmlahq_s16(t, xr[1], wb[q][1]); }
            if (L > 2) { t = vqrdmlahq_laneq_s16(t, xv[2], wa[q], 4); t = vqrdmlahq_s16(t, xr[2], wb[q][2]); }
            if (L > 3) { t = vqrdmlahq_laneq_s16(t, xv[3], wa[q], 6); t = vqrdmlahq_s16(t, xr[3], wb[q][3]); }
            vst1q_s16(yp[q] + 2 * i, t);
        }
    }
}
#endif

/* n multiple of 4 */
static inline __attribute__((always_inline)) void
PK(block16)(const int16_t *const *x, int16_t *const *y, unsigned P, const int16x8_t *wv,
            size_t n, const unsigned L)
{
    unsigned p = 0;
    /* n is a multiple of 8 when U = 2 (the caller splits the tail) */
    const unsigned U = L <= 2 ? 2 : 1;
#ifdef PRECODE16_VECB
    if (L >= 3) {                       /* where the A78 model prefers it */
        for (; p + 4 <= P; p += 4) PK(group16b)(x, y + p, wv + p, n, L, 4);
        switch (P - p) {
        case 3: PK(group16b)(x, y + p, wv + p, n, L, 3); break;
        case 2: PK(group16b)(x, y + p, wv + p, n, L, 2); break;
        case 1: PK(group16b)(x, y + p, wv + p, n, L, 1); break;
        default: break;
        }
        return;
    }
#endif
    for (; p + 4 <= P; p += 4) PK(group16)(x, y + p, wv + p, n, L, 4, U);
    switch (P - p) {
    case 3: PK(group16)(x, y + p, wv + p, n, L, 3, U); break;
    case 2: PK(group16)(x, y + p, wv + p, n, L, 2, U); break;
    case 1: PK(group16)(x, y + p, wv + p, n, L, 1, U); break;
    default: break;
    }
}

/* n multiple of 4; wv[p] = (wr0, wi0, wr1, wi1, ..., wr3, wi3) of row p. */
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
