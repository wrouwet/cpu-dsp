/* Exact max-log soft demapper for table constellations (DVB 8PSK, APSK).
 *
 * The squared distance to point s is |x|^2 + |s|^2 - 2 Re(x s*); |x|^2
 * cancels in every LLR, so the demapper minimises the metric
 * m(s) = |s|^2 - 2 (x_re s_re + x_im s_im).
 *
 * Folding: if flipping label bit p mirrors every point about the
 * imaginary axis and bit q about the real axis (all DVB-S2X APSK, S2
 * 16APSK, and 8PSK after a rotation by -pi/8), the nearest point of any
 * label subset that does not fix p or q lies in the quadrant of x. With
 * u = |x_re|, v = |x_im| the demapper needs only the M/4 first-quadrant
 * points: metrics m_k for the other bits, m_k + 4 x_k u for the half
 * across the imaginary axis (bit p), m_k + 4 y_k v for bit q. This is
 * exact max-log, at about a quarter of the work. S2 32APSK (points on the
 * axes, no mirror bits) and 2+4+2APSK use the whole constellation.
 *
 * Per-bit minima come from a min tree over the base points (indexed by the
 * remaining label bits).
 *
 * cs16: int16 lanes (8 symbols per vector), metrics in Q5.10 computed with
 * SQRDMLAH/SQRDMLSH. cf32: float lanes. The scalar code is the model; the
 * NEON kernels are bit-identical to it.
 */
#include <math.h>
#include <string.h>
#include "modem_internal.h"

#ifdef DSP_MODEM_NEON
#include <arm_neon.h>
#endif

#define MAXB 256   /* base points */

/* ---------------------------------------------------------------- int16 model */

static inline int16_t sat16(int64_t v) { return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v); }
static inline int16_t qadd(int16_t a, int16_t b) { return sat16((int32_t)a + b); }
static inline int16_t qsub(int16_t a, int16_t b) { return sat16((int32_t)a - b); }
static inline int16_t qabs(int16_t a) { return a == -32768 ? 32767 : (int16_t)(a < 0 ? -a : a); }
static inline int16_t qrdmulh(int16_t a, int16_t b) { return sat16(((int64_t)2 * a * b + 32768) >> 16); }
static inline int16_t qshl(int16_t a, int e) { return sat16((int32_t)a * (1 << e)); }
/* SQRDMLAH / SQRDMLSH (Armv8.1): one rounding, then saturation */
static inline int16_t qrdmlah(int16_t c, int16_t a, int16_t b)
{
    return sat16((((int64_t)c << 16) + (int64_t)2 * a * b + 32768) >> 16);
}
static inline int16_t qrdmlsh(int16_t c, int16_t a, int16_t b)
{
    return sat16((((int64_t)c << 16) - (int64_t)2 * a * b + 32768) >> 16);
}
static inline int16_t min16(int16_t a, int16_t b) { return a < b ? a : b; }

static inline int8_t out8(int16_t g, struct qscale s)
{
    int16_t v = qrdmulh(qshl(g, s.e), s.M);
    v = v > 127 ? 127 : v;
    return (int8_t)(v < -127 ? -127 : v);
}

static inline int16_t out16(int16_t g, struct qscale s)
{
    int16_t v = qshl(qrdmulh(g, s.M), s.e);
    return v < -32767 ? -32767 : v;
}

/* Q15 rotation constants of a descriptor */
static inline int16_t q15(float v) { return (int16_t)lrintf(v * 32768.0f > 32767.0f ? 32767.0f : v * 32768.0f); }

/* metric scale: Q5.10; LLR = 4 Delta / n0 = Delta_q / (256 n0) */
#define FQ_APSK (1.0f / 256.0f)

/* LLRs (label order, Delta in Q5.10) of one symbol */
static void apsk_sym16(const struct dsp_mod *m, int16_t re, int16_t im, int16_t *D)
{
    const int nb = m->bits, K = m->nbase;
    const int16_t *b = m->base16;
    int16_t a = re, c = im;
    if (m->rot_s != 0.0f) {
        int16_t C = q15(m->rot_c), S = q15(m->rot_s);
        a = qsub(qrdmulh(re, C), qrdmulh(im, S));
        c = qadd(qrdmulh(re, S), qrdmulh(im, C));
    }
    const int fold = m->pbit >= 0;
    int16_t u = fold ? qabs(a) : a, v = fold ? qabs(c) : c;
    int16_t mt[MAXB], mn = 32767, mp = 32767, mq = 32767;
    for (int k = 0; k < K; k++) {
        /* x, y in Q2.13, u, v in Q2.13: u x / 2^15 = 2 u x in Q5.10 */
        int16_t X = b[3 * k], Y = b[3 * k + 1], E = b[3 * k + 2];
        int16_t t = qrdmlsh(qrdmlsh(E, u, X), v, Y);
        mt[k] = t;
        if (fold) {
            mp = min16(mp, qrdmlah(t, u, (int16_t)(2 * X)));
            mq = min16(mq, qrdmlah(t, v, (int16_t)(2 * Y)));
        }
    }
    for (int k = 0; k < K; k++)
        mn = min16(mn, mt[k]);
    const int nc = fold ? nb - 2 : nb;
    int pos = 0;
    for (int i = 0; i < nb; i++) {
        if (fold && i == m->pbit) {
            int16_t d = qsub(mp, mn);
            D[i] = ((a < 0) ^ m->p0) ? (int16_t)-d : d;
            continue;
        }
        if (fold && i == m->qbit) {
            int16_t d = qsub(mq, mn);
            D[i] = ((c < 0) ^ m->q0) ? (int16_t)-d : d;
            continue;
        }
        int sh = nc - 1 - pos++;
        int16_t m0 = 32767, m1 = 32767;
        for (int k = 0; k < K; k++) {
            if (k >> sh & 1)
                m1 = min16(m1, mt[k]);
            else
                m0 = min16(m0, mt[k]);
        }
        D[i] = qsub(m1, m0);
    }
}

/* ---------------------------------------------------------------- float model */

static void apsk_symf(const struct dsp_mod *m, float re, float im, float *D)
{
    const int nb = m->bits, K = m->nbase;
    const float *b = m->base;
    float a = re, c = im;
    if (m->rot_s != 0.0f) {
        a = fmaf(-im, m->rot_s, re * m->rot_c);
        c = fmaf(im, m->rot_c, re * m->rot_s);
    }
    const int fold = m->pbit >= 0;
    float u = fold ? fabsf(a) : a, v = fold ? fabsf(c) : c;
    float mt[MAXB], mn = INFINITY, mp = INFINITY, mq = INFINITY;
    for (int k = 0; k < K; k++) {
        float X = b[3 * k], Y = b[3 * k + 1], E = b[3 * k + 2];
        float t = fmaf(v, -2.0f * Y, fmaf(u, -2.0f * X, E));
        mt[k] = t;
        if (fold) {
            mp = fminf(mp, fmaf(u, 4.0f * X, t));
            mq = fminf(mq, fmaf(v, 4.0f * Y, t));
        }
        mn = fminf(mn, t);
    }
    const int nc = fold ? nb - 2 : nb;
    int pos = 0;
    for (int i = 0; i < nb; i++) {
        if (fold && i == m->pbit) {
            float d = mp - mn;
            D[i] = (signbit(a) != 0) ^ m->p0 ? -d : d;
            continue;
        }
        if (fold && i == m->qbit) {
            float d = mq - mn;
            D[i] = (signbit(c) != 0) ^ m->q0 ? -d : d;
            continue;
        }
        int sh = nc - 1 - pos++;
        float m0 = INFINITY, m1 = INFINITY;
        for (int k = 0; k < K; k++) {
            if (k >> sh & 1)
                m1 = fminf(m1, mt[k]);
            else
                m0 = fminf(m0, mt[k]);
        }
        D[i] = m1 - m0;
    }
}

static inline int32_t cvt_round(float v)
{
    float r = rintf(v);
    if (r >= 2147483520.0f)
        return 2147483647;
    if (r <= -2147483648.0f)
        return (-2147483647 - 1);
    return (int32_t)r;
}

static inline void store_f(void *llr, size_t idx, float v, int o16)
{
    int32_t r = cvt_round(v);
    if (o16)
        ((int16_t *)llr)[idx] = (int16_t)(r > 32767 ? 32767 : r < -32767 ? -32767 : r);
    else
        ((int8_t *)llr)[idx] = (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
}

/* ---------------------------------------------------------------- NEON */

#if defined(DSP_MODEM_NEON) && defined(__ARM_FEATURE_QRDMX)
#define APSK_NEON 1

/* Per-bit minima over K metric vectors (index bits nc, MSB first);
 * returns the global minimum. lo[j]/hi[j]: minimum where compact bit j is
 * 0/1. Level l of the tree holds minima over blocks of 2^l points; the
 * blocks with bit l = 0 are the even ones. */
#define MIN_TREE(V, MIN, K, nc, mt, lo, hi, mu)                                   \
    do {                                                                          \
        V lvl[2 * (K)];                                                           \
        V *L = lvl;                                                               \
        for (int i_ = 0; i_ < (K); i_++) L[i_] = (mt)[i_];                        \
        for (int l_ = 0, n_ = (K); l_ < (nc); l_++, L += n_, n_ /= 2) {           \
            V e_ = L[0], o_ = L[1];                                               \
            for (int i_ = 2; i_ < n_; i_ += 2) {                                  \
                e_ = MIN(e_, L[i_]);                                              \
                o_ = MIN(o_, L[i_ + 1]);                                          \
            }                                                                     \
            (lo)[(nc) - 1 - l_] = e_;                                             \
            (hi)[(nc) - 1 - l_] = o_;                                             \
            if (n_ > 2)                                                           \
                for (int i_ = 0; i_ < n_ / 2; i_++) L[n_ + i_] = MIN(L[2 * i_], L[2 * i_ + 1]); \
        }                                                                         \
        mu = MIN((lo)[0], (hi)[0]);   /* nc >= 1 for every shape */           \
    } while (0)

/* byte interleave of nb (5..8) int8x8 vectors held pairwise in q registers */
static const uint8_t ilv_idx[4][64] = {
#define IX(nb, j) (uint8_t)((((j) % (nb)) / 2) * 16 + (((j) % (nb)) % 2) * 8 + (j) / (nb))
#define ROW(nb) { IX(nb,0),IX(nb,1),IX(nb,2),IX(nb,3),IX(nb,4),IX(nb,5),IX(nb,6),IX(nb,7),IX(nb,8),IX(nb,9), \
    IX(nb,10),IX(nb,11),IX(nb,12),IX(nb,13),IX(nb,14),IX(nb,15),IX(nb,16),IX(nb,17),IX(nb,18),IX(nb,19), \
    IX(nb,20),IX(nb,21),IX(nb,22),IX(nb,23),IX(nb,24),IX(nb,25),IX(nb,26),IX(nb,27),IX(nb,28),IX(nb,29), \
    IX(nb,30),IX(nb,31),IX(nb,32),IX(nb,33),IX(nb,34),IX(nb,35),IX(nb,36),IX(nb,37),IX(nb,38),IX(nb,39), \
    IX(nb,40),IX(nb,41),IX(nb,42),IX(nb,43),IX(nb,44),IX(nb,45),IX(nb,46),IX(nb,47),IX(nb,48),IX(nb,49), \
    IX(nb,50),IX(nb,51),IX(nb,52),IX(nb,53),IX(nb,54),IX(nb,55),IX(nb,56),IX(nb,57),IX(nb,58),IX(nb,59), \
    IX(nb,60),IX(nb,61),IX(nb,62),IX(nb,63) }
    ROW(5), ROW(6), ROW(7), ROW(8)
#undef ROW
#undef IX
};

static inline void store_bits8(int8_t *o, int nb, const int8x8_t *L)
{
    switch (nb) {
    case 2: { int8x8x2_t t = {{L[0], L[1]}}; vst2_s8(o, t); return; }
    case 3: { int8x8x3_t t = {{L[0], L[1], L[2]}}; vst3_s8(o, t); return; }
    case 4: { int8x8x4_t t = {{L[0], L[1], L[2], L[3]}}; vst4_s8(o, t); return; }
    default: break;
    }
    int8x8_t z = vdup_n_s8(0);
    uint8x16x4_t t;
    t.val[0] = vreinterpretq_u8_s8(vcombine_s8(L[0], L[1]));
    t.val[1] = vreinterpretq_u8_s8(vcombine_s8(L[2], L[3]));
    t.val[2] = vreinterpretq_u8_s8(vcombine_s8(L[4], nb > 5 ? L[5] : z));
    t.val[3] = vreinterpretq_u8_s8(vcombine_s8(nb > 6 ? L[6] : z, nb > 7 ? L[7] : z));
    const uint8_t *ix = ilv_idx[nb - 5];
    int nbytes = 8 * nb, j = 0;
    for (; j + 16 <= nbytes; j += 16)
        vst1q_u8((uint8_t *)o + j, vqtbl4q_u8(t, vld1q_u8(ix + j)));
    if (j < nbytes)
        vst1_u8((uint8_t *)o + j, vget_low_u8(vqtbl4q_u8(t, vld1q_u8(ix + j))));
}

static inline void store_bits16(int16_t *o, int nb, const int16x8_t *L)
{
    switch (nb) {
    case 2: { int16x8x2_t t = {{L[0], L[1]}}; vst2q_s16(o, t); return; }
    case 3: { int16x8x3_t t = {{L[0], L[1], L[2]}}; vst3q_s16(o, t); return; }
    case 4: { int16x8x4_t t = {{L[0], L[1], L[2], L[3]}}; vst4q_s16(o, t); return; }
    default: break;
    }
    int16_t tmp[8][8];
    for (int i = 0; i < nb; i++)
        vst1q_s16(tmp[i], L[i]);
    for (int s = 0; s < 8; s++)
        for (int i = 0; i < nb; i++)
            o[s * nb + i] = tmp[i][s];
}

static inline void scale_vec8(const float *sinr, float c, int16x8_t *M, int16x8_t *E)
{
    int16x4_t m4[2], e4[2];
    for (int h = 0; h < 2; h++) {
        float32x4_t f = vmaxq_f32(vmulq_n_f32(vld1q_f32(sinr + 4 * h), c), vdupq_n_f32(0));
        int32x4_t ex = vsubq_s32(vshrq_n_s32(vreinterpretq_s32_f32(f), 23), vdupq_n_s32(126));
        ex = vminq_s32(vmaxq_s32(ex, vdupq_n_s32(0)), vdupq_n_s32(16));
        float32x4_t pw = vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(142), ex), 23));
        m4[h] = vmovn_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f, pw)), vdupq_n_s32(32767)));
        e4[h] = vmovn_s32(ex);
    }
    *M = vcombine_s16(m4[0], m4[1]);
    *E = vcombine_s16(e4[0], e4[1]);
}

/* cs16, 8 symbols per iteration */
static inline __attribute__((always_inline)) void
apsk_neon16(const struct dsp_mod *m, const dsp_cs16_t *restrict x, size_t n, struct qscale sc, const float *sinr,
            void *restrict llr, int o16, const int K, const int nb, const int fold, const int rot, const int U)
{
    const int nc = fold ? nb - 2 : nb;
    const int16_t *b = m->base16;
    const int16_t C = q15(m->rot_c), S = q15(m->rot_s);
    const int shl = sinr || sc.e;
    const int pb = m->pbit, qb = m->qbit;
    const int16x8_t p0 = vdupq_n_s16((int16_t)-m->p0), q0 = vdupq_n_s16((int16_t)-m->q0);
    KLOOP8(U, 
        int16x8x2_t in = vld2q_s16((const int16_t *)(x + k));
        int16x8_t a = in.val[0], c = in.val[1];
        if (rot) {
            int16x8_t a2 = vqsubq_s16(vqrdmulhq_n_s16(a, C), vqrdmulhq_n_s16(c, S));
            c = vqaddq_s16(vqrdmulhq_n_s16(a, S), vqrdmulhq_n_s16(c, C));
            a = a2;
        }
        int16x8_t u = fold ? vqabsq_s16(a) : a, v = fold ? vqabsq_s16(c) : c;
        int16x8_t mt[K], mp = vdupq_n_s16(32767), mq = mp;
        for (int i = 0; i < K; i++) {
            int16x8_t t = vqrdmlshq_s16(vdupq_n_s16(b[3 * i + 2]), u, vdupq_n_s16(b[3 * i]));
            t = vqrdmlshq_s16(t, v, vdupq_n_s16(b[3 * i + 1]));
            mt[i] = t;
            if (fold) {
                mp = vminq_s16(mp, vqrdmlahq_s16(t, u, vdupq_n_s16((int16_t)(2 * b[3 * i]))));
                mq = vminq_s16(mq, vqrdmlahq_s16(t, v, vdupq_n_s16((int16_t)(2 * b[3 * i + 1]))));
            }
        }
        int16x8_t lo[8], hi[8], mu;
        MIN_TREE(int16x8_t, vminq_s16, K, nc, mt, lo, hi, mu);
        int16x8_t D[8];
        for (int i = 0, pos = 0; i < nb; i++) {
            if (fold && i == pb) {
                int16x8_t msk = veorq_s16(vreinterpretq_s16_u16(vcltzq_s16(a)), p0);
                D[i] = vsubq_s16(veorq_s16(vqsubq_s16(mp, mu), msk), msk);
            } else if (fold && i == qb) {
                int16x8_t msk = veorq_s16(vreinterpretq_s16_u16(vcltzq_s16(c)), q0);
                D[i] = vsubq_s16(veorq_s16(vqsubq_s16(mq, mu), msk), msk);
            } else {
                D[i] = vqsubq_s16(hi[pos], lo[pos]);
                pos++;
            }
        }
        int16x8_t Mv = vdupq_n_s16(sc.M), Ev = vdupq_n_s16(sc.e);
        if (sinr)
            scale_vec8(sinr + k, FQ_APSK, &Mv, &Ev);
        if (o16) {
            for (int i = 0; i < nb; i++) {
                int16x8_t g = vqrdmulhq_s16(D[i], Mv);
                if (shl)
                    g = vqshlq_s16(g, Ev);
                D[i] = vmaxq_s16(g, vdupq_n_s16(-32767));
            }
            store_bits16((int16_t *)llr + k * nb, nb, D);
        } else {
            int8x8_t L[8];
            for (int i = 0; i < nb; i++) {
                int16x8_t g = D[i];
                if (shl)
                    g = vqshlq_s16(g, Ev);
                L[i] = vmax_s8(vqmovn_s16(vqrdmulhq_s16(g, Mv)), vdup_n_s8(-127));
            }
            store_bits8((int8_t *)llr + k * nb, nb, L);
        }
        );
}

/* cf32, 8 symbols per iteration (two halves of 4) */
static inline __attribute__((always_inline)) void
apsk_neonf(const struct dsp_mod *m, const dsp_cf32_t *restrict x, size_t n, float f, const float *sinr,
           void *restrict llr, int o16, const int K, const int nb, const int fold, const int rot, const int U)
{
    const int nc = fold ? nb - 2 : nb;
    const float *b = m->base;
    const int pb = m->pbit, qb = m->qbit;
    const uint32x4_t sgn = vdupq_n_u32(0x80000000u);
    const uint32x4_t p0 = vdupq_n_u32(m->p0 ? 0x80000000u : 0), q0 = vdupq_n_u32(m->q0 ? 0x80000000u : 0);
    KLOOP8(U, 
        int32x4_t R[8][2];
        for (int h = 0; h < 2; h++) {
            float32x4x2_t in = vld2q_f32((const float *)(x + k + 4 * h));
            float32x4_t a = in.val[0], c = in.val[1];
            if (rot) {
                float32x4_t a2 = vfmsq_n_f32(vmulq_n_f32(a, m->rot_c), c, m->rot_s);
                c = vfmaq_n_f32(vmulq_n_f32(a, m->rot_s), c, m->rot_c);
                a = a2;
            }
            float32x4_t u = fold ? vabsq_f32(a) : a, v = fold ? vabsq_f32(c) : c;
            float32x4_t mt[K], mp = vdupq_n_f32(INFINITY), mq = mp;
            for (int i = 0; i < K; i++) {
                float32x4_t t = vfmaq_n_f32(vdupq_n_f32(b[3 * i + 2]), u, -2.0f * b[3 * i]);
                t = vfmaq_n_f32(t, v, -2.0f * b[3 * i + 1]);
                mt[i] = t;
                if (fold) {
                    mp = vminq_f32(mp, vfmaq_n_f32(t, u, 4.0f * b[3 * i]));
                    mq = vminq_f32(mq, vfmaq_n_f32(t, v, 4.0f * b[3 * i + 1]));
                }
            }
            float32x4_t lo[8], hi[8], mu;
            MIN_TREE(float32x4_t, vminq_f32, K, nc, mt, lo, hi, mu);
            float32x4_t F = vdupq_n_f32(f);
            if (sinr)
                F = vmulq_n_f32(vld1q_f32(sinr + k + 4 * h), 4.0f);
            for (int i = 0, pos = 0; i < nb; i++) {
                float32x4_t d;
                if (fold && i == pb) {
                    d = vsubq_f32(mp, mu);
                    d = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(d),
                                                        veorq_u32(vandq_u32(vreinterpretq_u32_f32(a), sgn), p0)));
                } else if (fold && i == qb) {
                    d = vsubq_f32(mq, mu);
                    d = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(d),
                                                        veorq_u32(vandq_u32(vreinterpretq_u32_f32(c), sgn), q0)));
                } else {
                    d = vsubq_f32(hi[pos], lo[pos]);
                    pos++;
                }
                R[i][h] = vcvtnq_s32_f32(vmulq_f32(d, F));
            }
        }
        if (o16) {
            int16x8_t D[8];
            for (int i = 0; i < nb; i++)
                D[i] = vmaxq_s16(vqmovn_high_s32(vqmovn_s32(R[i][0]), R[i][1]), vdupq_n_s16(-32767));
            store_bits16((int16_t *)llr + k * nb, nb, D);
        } else {
            int8x8_t L[8];
            for (int i = 0; i < nb; i++)
                L[i] = vmax_s8(vqmovn_s16(vqmovn_high_s32(vqmovn_s32(R[i][0]), R[i][1])), vdup_n_s8(-127));
            store_bits8((int8_t *)llr + k * nb, nb, L);
        }
        );
}

/* shapes: (base points, bits, folded, rotated) */
#define APSK_SHAPES(F, ...)                                                               \
    if (fold && rot && K == 2 && nb == 3) F(__VA_ARGS__, 2, 3, 1, 1, 2);                     \
    else if (fold && !rot && K == 4 && nb == 4) F(__VA_ARGS__, 4, 4, 1, 0, 2);               \
    else if (fold && !rot && K == 8 && nb == 5) F(__VA_ARGS__, 8, 5, 1, 0, 1);               \
    else if (fold && !rot && K == 16 && nb == 6) F(__VA_ARGS__, 16, 6, 1, 0, 1);             \
    else if (fold && !rot && K == 32 && nb == 7) F(__VA_ARGS__, 32, 7, 1, 0, 1);             \
    else if (fold && !rot && K == 64 && nb == 8) F(__VA_ARGS__, 64, 8, 1, 0, 1);             \
    else if (!fold && !rot && K == 8 && nb == 3) F(__VA_ARGS__, 8, 3, 0, 0, 1);              \
    else if (!fold && !rot && K == 32 && nb == 5) F(__VA_ARGS__, 32, 5, 0, 0, 1);            \
    else done = 0;
#endif

/* ---------------------------------------------------------------- entry points */

void dsp_apsk_llr_cs16(const struct dsp_mod *m, const dsp_cs16_t *x, size_t n, float n0,
                       const float *sinr, void *llr, int o16)
{
    const int nb = m->bits;
    struct qscale sc = dsp_qscale(sinr ? 0 : FQ_APSK / n0);
    size_t k = 0;
#ifdef APSK_NEON
    {
        const int K = m->nbase, fold = m->pbit >= 0, rot = m->rot_s != 0.0f;
        int done = 1;
        APSK_SHAPES(apsk_neon16, m, x, n, sc, sinr, llr, o16)
        if (done)
            k = n & ~(size_t)7;
    }
#endif
    for (; k < n; k++) {
        int16_t D[8];
        apsk_sym16(m, x[k].re, x[k].im, D);
        if (sinr)
            sc = dsp_qscale(FQ_APSK * sinr[k]);
        for (int i = 0; i < nb; i++) {
            if (o16)
                ((int16_t *)llr)[k * nb + i] = out16(D[i], sc);
            else
                ((int8_t *)llr)[k * nb + i] = out8(D[i], sc);
        }
    }
}

static void apsk_neonf_call(const struct dsp_mod *m, const dsp_cf32_t *x, size_t n, float f,
                            const float *sinr, void *llr, int o16, int *ok)
{
#ifdef APSK_NEON
    const int K = m->nbase, nb = m->bits, fold = m->pbit >= 0, rot = m->rot_s != 0.0f;
    int done = 1;
    APSK_SHAPES(apsk_neonf, m, x, n, f, sinr, llr, o16)
    *ok = done;
#else
    (void)m; (void)x; (void)n; (void)f; (void)sinr; (void)llr; (void)o16;
    *ok = 0;
#endif
}

void dsp_apsk_llr_cf32(const struct dsp_mod *m, const dsp_cf32_t *x, size_t n, float n0,
                       const float *sinr, void *llr, int o16)
{
    const int nb = m->bits;
    const float f = sinr ? 0 : 4.0f / n0;
    size_t k = 0;
    int ok;
    apsk_neonf_call(m, x, n, f, sinr, llr, o16, &ok);
    if (ok)
        k = n & ~(size_t)7;
    for (; k < n; k++) {
        float D[8];
        apsk_symf(m, x[k].re, x[k].im, D);
        float fk = sinr ? 4.0f * sinr[k] : f;
        for (int i = 0; i < nb; i++)
            store_f(llr, k * nb + i, D[i] * fk, o16);
    }
}
