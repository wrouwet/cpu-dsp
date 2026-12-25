/* Exact max-log soft demapper for Gray square QAM (TS 38.211 5.1 / TS
 * 36.211 7.1), BPSK and pi/2-BPSK.
 *
 * Per dimension (I lanes and Q lanes are processed alike), a QAM with m
 * bits per dimension has m bit planes. Plane 0 sees z0 = y, plane k >= 1
 * sees z_k = |z_{k-1}| - 2^(m-k) d (d = half the level spacing). Plane k
 * splits a 2^(m-k)-level PAM centred on 0 into its lower and upper half,
 * and the exact max-log metric difference of that split is
 *
 *   Delta = 4 d G,  G = sign(z) (J+1) (|z| - d J),  J = min(T, floor(|z| / 2d))
 *
 * with T = 2^(m-k-1) - 1 slope changes. (Each nearest point in the two
 * halves is known: the far half's nearest point is its innermost level,
 * the near half's is the level next to z.) The LLR of plane 0 is +Delta
 * (z > 0 means bit 0), of the other planes -Delta (z > 0: outer half,
 * bit 1). Special cases: T = 0 gives G = z, T = 1 gives
 * G = 2z - clamp(z, -2d, 2d), which needs no sign handling.
 *
 * int8/int16 LLR = 4 Delta / n0 = G * 16 d / n0.
 *
 * cs16 input is processed in int16 lanes with saturating arithmetic, at
 * half scale (Q3.12: y >> 1, so 2z cannot overflow; QPSK at full scale).
 * G is limited to 32767 by clamping |z| - dJ to 32767 / (T+1) on planes
 * with T >= 3 (64QAM and up). For 64 and 256QAM the clamp only acts far
 * outside the constellation, where G > 0.99 * 32767; for the 1024QAM sign
 * plane (T = 15) it can act from the 13th level on, where G > 0.75 *
 * 32767. So int8 LLRs are exact whenever such a G saturates them:
 * n0 <= d (64, 256QAM; SNR >= 8.1, 11.2 dB) and n0 <= 0.75 d (1024QAM,
 * SNR >= 15.4 dB). Below that only the largest LLRs are capped; 16QAM and
 * QPSK have no clamp. int16 LLRs saturate at a natural LLR of 32 d / n0
 * (24 d / n0 on the 1024QAM sign plane). cf32 input is processed in float. The scalar
 * code below is the reference model: the NEON kernels are bit-identical.
 */
#include <math.h>
#include <string.h>
#include "modem_internal.h"

#ifdef DSP_MODEM_NEON
#include <arm_neon.h>
#endif

/* ---------------------------------------------------------------- int16 lane model */

static inline int16_t sat16(int32_t v) { return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v); }
static inline int16_t qadd(int16_t a, int16_t b) { return sat16((int32_t)a + b); }
static inline int16_t qsub(int16_t a, int16_t b) { return sat16((int32_t)a - b); }
static inline int16_t qabs(int16_t a) { return a == -32768 ? 32767 : (int16_t)(a < 0 ? -a : a); }
static inline int16_t qdmulh(int16_t a, int16_t b) { return sat16((int32_t)(((int64_t)2 * a * b) >> 16)); }
static inline int16_t qrdmulh(int16_t a, int16_t b) { return sat16((int32_t)(((int64_t)2 * a * b + 32768) >> 16)); }
static inline int16_t qshl(int16_t a, int e) { return sat16((int32_t)a * (1 << e)); }
static inline int16_t smin16(int16_t a, int16_t b) { return a < b ? a : b; }
static inline int16_t smax16(int16_t a, int16_t b) { return a > b ? a : b; }

/* f = M * 2^e / 32768, M <= 32767, e >= 0 minimal (f < 2^e). Computed the
 * same way as the NEON per-symbol code (float exponent field). */
struct qscale dsp_qscale(float f)
{
    if (!(f > 0))
        f = 0;
    uint32_t b;
    memcpy(&b, &f, 4);
    int e = (int)(b >> 23) - 126;
    e = e < 0 ? 0 : e > 16 ? 16 : e;
    uint32_t pb = (uint32_t)(142 - e) << 23;
    float p;
    memcpy(&p, &pb, 4);
    float v = rintf(f * p);
    struct qscale s = {(int16_t)(v > 32767 ? 32767 : v), (int8_t)e};
    return s;
}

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



static inline void qam_par_init(struct qam_par *p, int m) { *p = dsp_qam_par[m]; }

/* G of plane k for one int16 lane; z is the plane input, returns G with
 * the LLR's sign (positive = bit 0). */
static inline int16_t plane_g16(const struct qam_par *p, int k, int16_t z, int *neg)
{
    *neg = 0;
    const int T = p->T[k];
    if (T == 0)
        return z;                       /* k >= 1: already C - |z|, see qam_sym16 */
    if (T == 1) {
        int16_t c = smin16(smax16(z, (int16_t)-p->C2), p->C2);
        return k ? qsub(c, qadd(z, z)) : qsub(qadd(z, z), c);
    }
    int16_t u = qabs(z);
    int16_t J = (int16_t)(qdmulh(u, p->R) >> p->s);
    J = smin16(J, (int16_t)T);
    int16_t w = (int16_t)(u - J * p->D);
    w = smin16(w, p->W[k]);
    int16_t g = (int16_t)(w + w * J);
    *neg = k ? z > 0 : z < 0;   /* applied as a negated scale (BSL in the kernel) */
    return g;
}

/* One symbol (both dimensions), scalar model. */
static void qam_sym16(const struct qam_par *p, const dsp_cs16_t *x, struct qscale sc, void *llr,
                      size_t k, int o16)
{
    int16_t z[2] = {(int16_t)(x->re >> p->sh), (int16_t)(x->im >> p->sh)};
    const int m = p->m;
    _Pragma("GCC unroll 64")
    for (int pl = 0; pl < m; pl++) {
        for (int c = 0; c < 2; c++) {
            int neg;
            int16_t g = plane_g16(p, pl, z[c], &neg);
            struct qscale s = sc;
            if (neg)
                s.M = (int16_t)-s.M;
            size_t idx = k * 2 * m + 2 * pl + c;
            if (o16)
                ((int16_t *)llr)[idx] = out16(g, s);
            else
                ((int8_t *)llr)[idx] = out8(g, s);
        }
        /* fold; the last plane (T = 0) takes C - |z|, its LLR directly */
        if (pl + 1 < m && pl < 5)
            for (int c = 0; c < 2; c++)
                z[c] = pl + 2 == m ? qsub(p->C[pl + 1], qabs(z[c])) : qsub(qabs(z[c]), p->C[pl + 1]);
    }
}

/* BPSK / pi/2-BPSK: G = (re + im) / 2 (or (im - re) / 2 on rotated
 * symbols), halving add/subtract as SHADD / SHSUB. */
static inline int16_t bpsk_g16(const struct dsp_mod *m, const dsp_cs16_t *x, size_t k)
{
    int rot = (m->kind == MODK_PI2BPSK && (k & 1)) || (m->kind == MODK_PI2BPSK_ODD && !(k & 1));
    return (int16_t)(rot ? ((int32_t)x->im - x->re) >> 1 : ((int32_t)x->re + x->im) >> 1);
}

static inline float bpsk_gf(const struct dsp_mod *m, const dsp_cf32_t *x, size_t k)
{
    int rot = (m->kind == MODK_PI2BPSK && (k & 1)) || (m->kind == MODK_PI2BPSK_ODD && !(k & 1));
    return rot ? x->im - x->re : x->re + x->im;
}

/* ---------------------------------------------------------------- float model */

static inline float plane_gf(const struct qam_par *p, int k, float z)
{
    const int T = p->T[k];
    if (T == 0)
        return z;
    if (T == 1) {
        float c = fminf(fmaxf(z, -p->f2d), p->f2d);
        return fmaf(z, -2.0f, c);                 /* c - 2z: sign fixed by the scale */
    }
    float u = fabsf(z);
    float J = fminf(floorf(u * p->finv2d), (float)T);
    float w = fmaf(-J, p->fd, u);
    float g = fmaf(w, J, w);
    return copysignf(g, z);
}

/* Scale sign per plane so that LLR = G * f * plane_sign. */
static inline float plane_sign(const struct qam_par *p, int k)
{
    float s = k ? -1.0f : 1.0f;
    return p->T[k] == 1 ? -s : s;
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

static void qam_symf(const struct qam_par *p, const dsp_cf32_t *x, float f, void *llr, size_t k, int o16)
{
    float z[2] = {x->re, x->im};
    const int m = p->m;
    _Pragma("GCC unroll 64")
    for (int pl = 0; pl < m; pl++) {
        float fs = f * plane_sign(p, pl);
        for (int c = 0; c < 2; c++)
            store_f(llr, k * 2 * m + 2 * pl + c, plane_gf(p, pl, z[c]) * fs, o16);
        if (pl + 1 < m)
            for (int c = 0; c < 2; c++)
                z[c] = fabsf(z[c]) - (float)(1 << (m - pl - 1)) * p->fd;
    }
}

/* ---------------------------------------------------------------- NEON */

#ifdef DSP_MODEM_NEON

static inline void scale_vec(const float *sinr, float c, int16x8_t *M, int16x8_t *E)
{
    /* 4 symbols -> lanes (s0 s0 s1 s1 s2 s2 s3 s3), same arithmetic as dsp_qscale */
    float32x4_t f = vmaxq_f32(vmulq_n_f32(vld1q_f32(sinr), c), vdupq_n_f32(0));
    int32x4_t ex = vsubq_s32(vshrq_n_s32(vreinterpretq_s32_f32(f), 23), vdupq_n_s32(126));
    ex = vminq_s32(vmaxq_s32(ex, vdupq_n_s32(0)), vdupq_n_s32(16));
    float32x4_t pw = vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(142), ex), 23));
    int32x4_t mm = vminq_s32(vcvtnq_s32_f32(vmulq_f32(f, pw)), vdupq_n_s32(32767));
    int16x4_t m4 = vmovn_s32(mm), e4 = vmovn_s32(ex);
    *M = vcombine_s16(vzip1_s16(m4, m4), vzip2_s16(m4, m4));
    *E = vcombine_s16(vzip1_s16(e4, e4), vzip2_s16(e4, e4));
}

static inline int16x8_t plane_v16(const struct qam_par *p, int m, int k, int16x8_t z, int16x8_t *u_out,
                                  uint16x8_t *neg)
{
    const int T = (1 << (m - k - 1)) - 1;   /* compile-time in the kernels */
    if (T == 0) {             /* k >= 1: the fold delivered C - |z| */
        *u_out = z;
        return z;
    }
    if (T == 1) {
        int16x8_t c = vminq_s16(vmaxq_s16(z, vdupq_n_s16((int16_t)-p->C2)), vdupq_n_s16(p->C2));
        *u_out = z;
        int16x8_t z2 = vqaddq_s16(z, z);
        return k ? vqsubq_s16(c, z2) : vqsubq_s16(z2, c);
    }
    int16x8_t u = vqabsq_s16(z);
    *u_out = u;
    int16x8_t J = vshlq_s16(vqdmulhq_n_s16(u, p->R), vdupq_n_s16((int16_t)-p->s));
    J = vminq_s16(J, vdupq_n_s16((int16_t)T));
    int16x8_t w = vmlsq_n_s16(u, J, p->D);
    w = vminq_s16(w, vdupq_n_s16((int16_t)(32767 / (T + 1))));
    int16x8_t g = vmlaq_s16(w, w, J);
    *neg = k ? vcgtzq_s16(z) : vcltzq_s16(z);
    return g;
}

/* 5-way interleave of 16-byte vectors in units of 2 or 4 bytes (tbl
 * indices: output byte b of vector j comes from plane (b mod 5u)/u). */
static const uint8_t st5_a[2][5][16] = {
    {{0,1,16,17,32,33,48,49,255,255,2,3,18,19,34,35}, {50,51,255,255,4,5,20,21,36,37,52,53,255,255,6,7},
     {22,23,38,39,54,55,255,255,8,9,24,25,40,41,56,57}, {255,255,10,11,26,27,42,43,58,59,255,255,12,13,28,29},
     {44,45,60,61,255,255,14,15,30,31,46,47,62,63,255,255}},
    {{0,1,2,3,16,17,18,19,32,33,34,35,48,49,50,51}, {255,255,255,255,4,5,6,7,20,21,22,23,36,37,38,39},
     {52,53,54,55,255,255,255,255,8,9,10,11,24,25,26,27}, {40,41,42,43,56,57,58,59,255,255,255,255,12,13,14,15},
     {28,29,30,31,44,45,46,47,60,61,62,63,255,255,255,255}}};
static const uint8_t st5_b[2][5][16] = {
    {{255,255,255,255,255,255,255,255,0,1,255,255,255,255,255,255}, {255,255,2,3,255,255,255,255,255,255,255,255,4,5,255,255},
     {255,255,255,255,255,255,6,7,255,255,255,255,255,255,255,255}, {8,9,255,255,255,255,255,255,255,255,10,11,255,255,255,255},
     {255,255,255,255,12,13,255,255,255,255,255,255,255,255,14,15}},
    {{255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255}, {0,1,2,3,255,255,255,255,255,255,255,255,255,255,255,255},
     {255,255,255,255,4,5,6,7,255,255,255,255,255,255,255,255}, {255,255,255,255,255,255,255,255,8,9,10,11,255,255,255,255},
     {255,255,255,255,255,255,255,255,255,255,255,255,12,13,14,15}}};

static inline void st5(uint8_t *o, const uint8x16_t v[5], int unit)
{
    const int u = unit == 4;
    uint8x16x4_t t4 = {{v[0], v[1], v[2], v[3]}};
    _Pragma("GCC unroll 64")
    for (int j = 0; j < 5; j++) {
        uint8x16_t a = vqtbl4q_u8(t4, vld1q_u8(st5_a[u][j]));
        vst1q_u8(o + 16 * j, vqtbx1q_u8(a, v[4], vld1q_u8(st5_b[u][j])));
    }
}

/* Store m planes; each P[pl] holds 8 symbols x 2 LLRs (int8: 16 bytes,
 * int16: two vectors). */
static inline void store_planes8(int8_t *o, int m, const int8x16_t *P)
{
    switch (m) {
    case 1: vst1q_s8(o, P[0]); break;
    case 2: { uint16x8x2_t t = {{vreinterpretq_u16_s8(P[0]), vreinterpretq_u16_s8(P[1])}};
              vst2q_u16((uint16_t *)o, t); break; }
    case 3: { uint16x8x3_t t = {{vreinterpretq_u16_s8(P[0]), vreinterpretq_u16_s8(P[1]),
                                 vreinterpretq_u16_s8(P[2])}};
              vst3q_u16((uint16_t *)o, t); break; }
    case 4: { uint16x8x4_t t = {{vreinterpretq_u16_s8(P[0]), vreinterpretq_u16_s8(P[1]),
                                 vreinterpretq_u16_s8(P[2]), vreinterpretq_u16_s8(P[3])}};
              vst4q_u16((uint16_t *)o, t); break; }
    default: { uint8x16_t v[5];
               _Pragma("GCC unroll 64")
               for (int i = 0; i < 5; i++) v[i] = vreinterpretq_u8_s8(P[i]);
               st5((uint8_t *)o, v, 2); }
    }
}

static inline void store_planes16(int16_t *o, int m, const int16x8_t *P /* [m][2] */)
{
    _Pragma("GCC unroll 64")
    for (int h = 0; h < 2; h++, o += 8 * m) {
        switch (m) {
        case 1: vst1q_s16(o, P[h]); break;
        case 2: { uint32x4x2_t t = {{vreinterpretq_u32_s16(P[h]), vreinterpretq_u32_s16(P[2 + h])}};
                  vst2q_u32((uint32_t *)o, t); break; }
        case 3: { uint32x4x3_t t = {{vreinterpretq_u32_s16(P[h]), vreinterpretq_u32_s16(P[2 + h]),
                                     vreinterpretq_u32_s16(P[4 + h])}};
                  vst3q_u32((uint32_t *)o, t); break; }
        case 4: { uint32x4x4_t t = {{vreinterpretq_u32_s16(P[h]), vreinterpretq_u32_s16(P[2 + h]),
                                     vreinterpretq_u32_s16(P[4 + h]), vreinterpretq_u32_s16(P[6 + h])}};
                  vst4q_u32((uint32_t *)o, t); break; }
        default: { uint8x16_t v[5];
                   _Pragma("GCC unroll 64")
                   for (int i = 0; i < 5; i++) v[i] = vreinterpretq_u8_s16(P[2 * i + h]);
                   st5((uint8_t *)o, v, 4); }
        }
    }
}

/* 8 symbols per iteration. M, E: scale (per lane); shl: apply E. */
static inline __attribute__((always_inline)) void
qam_neon16(const struct qam_par *p, const dsp_cs16_t *restrict x, size_t n, struct qscale sc, const float *sinr,
           float fq, void *restrict llr, int o16, int m, int persym, const int U)
{
    int16x8_t Mv = vdupq_n_s16(sc.M), Ev = vdupq_n_s16(sc.e);
    const int shl = persym || sc.e;
    KLOOP8(U, 
        int16x8_t M2[2] = {Mv, Mv}, E2[2] = {Ev, Ev};
        if (persym) {
            scale_vec(sinr + k, fq, &M2[0], &E2[0]);
            scale_vec(sinr + k + 4, fq, &M2[1], &E2[1]);
        }
        int16x8_t z[2] = {vld1q_s16((const int16_t *)(x + k)), vld1q_s16((const int16_t *)(x + k + 4))};
        if (m > 1) {
            z[0] = vshlq_s16(z[0], vdupq_n_s16((int16_t)-p->sh));
            z[1] = vshlq_s16(z[1], vdupq_n_s16((int16_t)-p->sh));
        }
        int8x16_t P8[5];
        int16x8_t P16[10];
        _Pragma("GCC unroll 64")
        for (int pl = 0; pl < m; pl++) {
            int16x8_t r[2], u[2];
            const int T = (1 << (m - pl - 1)) - 1;
            _Pragma("GCC unroll 64")
            for (int h = 0; h < 2; h++) {
                uint16x8_t ng;
                int16x8_t g = plane_v16(p, m, pl, z[h], &u[h], &ng);
                int16x8_t Mh = T >= 3 ? vbslq_s16(ng, vnegq_s16(M2[h]), M2[h]) : M2[h];
                if (o16) {
                    g = vqrdmulhq_s16(g, Mh);
                    if (shl)
                        g = vqshlq_s16(g, E2[h]);
                    r[h] = vmaxq_s16(g, vdupq_n_s16(-32767));
                } else {
                    if (shl)
                        g = vqshlq_s16(g, E2[h]);
                    r[h] = vqrdmulhq_s16(g, Mh);
                }
            }
            if (o16) {
                P16[2 * pl] = r[0];
                P16[2 * pl + 1] = r[1];
            } else {
                P8[pl] = vmaxq_s8(vqmovn_high_s16(vqmovn_s16(r[0]), r[1]), vdupq_n_s8(-127));
            }
            /* fold: z' = |z| - C, or C - |z| into the last plane (its LLR) */
            if (pl + 1 < m)
                _Pragma("GCC unroll 64")
                for (int h = 0; h < 2; h++) {
                    int16x8_t a = T >= 3 ? u[h] : vqabsq_s16(z[h]);
                    z[h] = pl + 2 == m ? vqsubq_s16(vdupq_n_s16(p->C[pl + 1]), a)
                                       : vqsubq_s16(a, vdupq_n_s16(p->C[pl + 1]));
                }
        }
        if (o16)
            store_planes16((int16_t *)llr + k * 2 * m, m, P16);
        else
            store_planes8((int8_t *)llr + k * 2 * m, m, P8);
        );
}

/* Blocks of 8 symbols per loop iteration (see KLOOP8), the best of
 * U = 1, 2, 4 in llvm-mca for Cortex-A55; the A78 prefers the same. */
#ifndef QU16_1
#define QU16_1 4
#define QU16_2 4
#define QU16_3 2
#define QU16_4 2
#define QU16_5 1
#define QUF_1 2
#define QUF_2 2
#define QUF_3 2
#define QUF_4 2
#define QUF_5 1
#endif
#define QAM16_CASES(O16, PS)                                                     \
    switch (p.m) {                                                               \
    case 1: qam_neon16(&p, x, n, sc, sinr, fq, llr, O16, 1, PS, QU16_1); break;          \
    case 2: qam_neon16(&p, x, n, sc, sinr, fq, llr, O16, 2, PS, QU16_2); break;          \
    case 3: qam_neon16(&p, x, n, sc, sinr, fq, llr, O16, 3, PS, QU16_3); break;          \
    case 4: qam_neon16(&p, x, n, sc, sinr, fq, llr, O16, 4, PS, QU16_4); break;          \
    default: qam_neon16(&p, x, n, sc, sinr, fq, llr, O16, 5, PS, QU16_5); break;         \
    }

/* float: 8 symbols per iteration, 4 float32x4 per plane */
static inline float32x4_t plane_vf(const struct qam_par *p, int m, int k, float32x4_t z)
{
    const int T = (1 << (m - k - 1)) - 1;
    if (T == 0)
        return z;
    if (T == 1) {
        float32x4_t c = vminq_f32(vmaxq_f32(z, vdupq_n_f32(-p->f2d)), vdupq_n_f32(p->f2d));
        return vfmsq_n_f32(c, z, 2.0f);
    }
    float32x4_t u = vabsq_f32(z);
    float32x4_t J = vminq_f32(vrndmq_f32(vmulq_n_f32(u, p->finv2d)), vdupq_n_f32((float)T));
    float32x4_t w = vfmsq_n_f32(u, J, p->fd);
    float32x4_t g = vfmaq_f32(w, w, J);
    return vbslq_f32(vdupq_n_u32(0x80000000u), z, g);
}

static inline __attribute__((always_inline)) void
qam_neonf(const struct qam_par *p, const dsp_cf32_t *restrict x, size_t n, float f, const float *sinr, float fc,
          void *restrict llr, int o16, int m, int persym, const int U)
{
    KLOOP8(U, 
        float32x4_t F[4];
        if (persym) {
            float32x4_t s0 = vmulq_n_f32(vld1q_f32(sinr + k), fc), s1 = vmulq_n_f32(vld1q_f32(sinr + k + 4), fc);
            F[0] = vzip1q_f32(s0, s0); F[1] = vzip2q_f32(s0, s0);
            F[2] = vzip1q_f32(s1, s1); F[3] = vzip2q_f32(s1, s1);
        } else {
            F[0] = F[1] = F[2] = F[3] = vdupq_n_f32(f);
        }
        float32x4_t Fn[4];
        _Pragma("GCC unroll 64")
        for (int h = 0; h < 4; h++)
            Fn[h] = vnegq_f32(F[h]);
        float32x4_t z[4];
        _Pragma("GCC unroll 64")
        for (int h = 0; h < 4; h++)
            z[h] = vld1q_f32((const float *)(x + k + 2 * h));
        int8x16_t P8[5];
        int16x8_t P16[10];
        _Pragma("GCC unroll 64")
        for (int pl = 0; pl < m; pl++) {
            int32x4_t r[4];
            _Pragma("GCC unroll 64")
            for (int h = 0; h < 4; h++) {
                float32x4_t g = plane_vf(p, m, pl, z[h]);
                /* plane_sign(): negative on planes k >= 1, flipped where T = 1 */
                int neg = (pl != 0) != (((1 << (m - pl - 1)) - 1) == 1);
                float32x4_t v = vmulq_f32(g, neg ? Fn[h] : F[h]);
                r[h] = vcvtnq_s32_f32(v);
            }
            int16x8_t a = vqmovn_high_s32(vqmovn_s32(r[0]), r[1]);
            int16x8_t b = vqmovn_high_s32(vqmovn_s32(r[2]), r[3]);
            if (o16) {
                P16[2 * pl] = vmaxq_s16(a, vdupq_n_s16(-32767));
                P16[2 * pl + 1] = vmaxq_s16(b, vdupq_n_s16(-32767));
            } else {
                P8[pl] = vmaxq_s8(vqmovn_high_s16(vqmovn_s16(a), b), vdupq_n_s8(-127));
            }
            if (pl + 1 < m)
                _Pragma("GCC unroll 64")
                for (int h = 0; h < 4; h++)
                    z[h] = vsubq_f32(vabsq_f32(z[h]), vdupq_n_f32((float)(1 << (m - pl - 1)) * p->fd));
        }
        if (o16)
            store_planes16((int16_t *)llr + k * 2 * m, m, P16);
        else
            store_planes8((int8_t *)llr + k * 2 * m, m, P8);
        );
}

#define QAMF_CASES(O16, PS)                                                      \
    switch (p.m) {                                                               \
    case 1: qam_neonf(&p, x, n, f, sinr, fc, llr, O16, 1, PS, QUF_1); break;            \
    case 2: qam_neonf(&p, x, n, f, sinr, fc, llr, O16, 2, PS, QUF_2); break;            \
    case 3: qam_neonf(&p, x, n, f, sinr, fc, llr, O16, 3, PS, QUF_3); break;            \
    case 4: qam_neonf(&p, x, n, f, sinr, fc, llr, O16, 4, PS, QUF_4); break;            \
    default: qam_neonf(&p, x, n, f, sinr, fc, llr, O16, 5, PS, QUF_5); break;           \
    }
#endif

/* ---------------------------------------------------------------- entry points */

void dsp_qam_llr_cs16(const struct dsp_mod *m, const dsp_cs16_t *x, size_t n, float n0,
                      const float *sinr, void *llr, int o16)
{
    size_t k = 0;
    if (m->kind != MODK_QAM) {   /* BPSK, pi/2-BPSK: d = 1/sqrt(2), G at half scale */
        const float fq = dsp_qam_d[1] / 256.0f;
        struct qscale sc = dsp_qscale(fq / n0);
#ifdef DSP_MODEM_NEON
        /* lanes = symbols; rotated (pi/2) symbols take (im - re) / 2 */
        const uint16x8_t rot = m->kind == MODK_BPSK ? vdupq_n_u16(0)
                             : vreinterpretq_u16_u32(vdupq_n_u32(m->kind == MODK_PI2BPSK ? 0xffff0000u : 0x0000ffffu));
        for (; k + 8 <= n; k += 8) {
            int16x8x2_t v = vld2q_s16((const int16_t *)(x + k));
            int16x8_t g = vbslq_s16(rot, vhsubq_s16(v.val[1], v.val[0]), vhaddq_s16(v.val[0], v.val[1]));
            int16x8_t M = vdupq_n_s16(sc.M), E = vdupq_n_s16(sc.e);
            if (sinr) {
                int16x8_t t;
                scale_vec(sinr + k, fq, &M, &t);       /* lanes s0 s0 s1 s1 ...: take every other */
                int16x8_t M2, E2;
                scale_vec(sinr + k + 4, fq, &M2, &E2);
                M = vuzp1q_s16(M, M2);
                E = vuzp1q_s16(t, E2);
            }
            if (o16) {
                vst1q_s16((int16_t *)llr + k, vmaxq_s16(vqshlq_s16(vqrdmulhq_s16(g, M), E), vdupq_n_s16(-32767)));
            } else {
                int16x8_t r = vqrdmulhq_s16(vqshlq_s16(g, E), M);
                vst1_s8((int8_t *)llr + k, vmax_s8(vqmovn_s16(r), vdup_n_s8(-127)));
            }
        }
#endif
        for (; k < n; k++) {
            if (sinr)
                sc = dsp_qscale(fq * sinr[k]);
            int16_t g = bpsk_g16(m, x + k, k);
            if (o16)
                ((int16_t *)llr)[k] = out16(g, sc);
            else
                ((int8_t *)llr)[k] = out8(g, sc);
        }
        return;
    }
    struct qam_par p;
    qam_par_init(&p, m->m);
    const float fq = p.fd / (float)(512 >> p.sh);   /* G in Q(2+sh).(13-sh) */
    struct qscale sc = dsp_qscale(sinr ? 0 : fq / n0);
#ifdef DSP_MODEM_NEON
    if (sinr) {
        if (o16) { QAM16_CASES(1, 1) } else { QAM16_CASES(0, 1) }
    } else {
        if (o16) { QAM16_CASES(1, 0) } else { QAM16_CASES(0, 0) }
    }
    k = n & ~(size_t)7;
#endif
    for (; k < n; k++) {
        if (sinr)
            sc = dsp_qscale(fq * sinr[k]);
        qam_sym16(&p, x + k, sc, llr, k, o16);
    }
}

void dsp_qam_llr_cf32(const struct dsp_mod *m, const dsp_cf32_t *x, size_t n, float n0,
                      const float *sinr, void *llr, int o16)
{
    size_t k = 0;
    if (m->kind != MODK_QAM) {
        const float fc = 16.0f * dsp_qam_d[1];
#ifdef DSP_MODEM_NEON
        const uint32x4_t rot = m->kind == MODK_BPSK ? vdupq_n_u32(0)
                             : vreinterpretq_u32_u64(vdupq_n_u64(m->kind == MODK_PI2BPSK ? 0xffffffff00000000ull
                                                                                         : 0x00000000ffffffffull));
        for (; k + 8 <= n; k += 8) {
            int32x4_t r[2];
            for (int h = 0; h < 2; h++) {
                float32x4x2_t v = vld2q_f32((const float *)(x + k + 4 * h));
                float32x4_t g = vbslq_f32(rot, vsubq_f32(v.val[1], v.val[0]), vaddq_f32(v.val[0], v.val[1]));
                float32x4_t F = sinr ? vmulq_n_f32(vld1q_f32(sinr + k + 4 * h), fc) : vdupq_n_f32(fc / n0);
                r[h] = vcvtnq_s32_f32(vmulq_f32(g, F));
            }
            int16x8_t a = vqmovn_high_s32(vqmovn_s32(r[0]), r[1]);
            if (o16)
                vst1q_s16((int16_t *)llr + k, vmaxq_s16(a, vdupq_n_s16(-32767)));
            else
                vst1_s8((int8_t *)llr + k, vmax_s8(vqmovn_s16(a), vdup_n_s8(-127)));
        }
#endif
        for (; k < n; k++) {
            float f = sinr ? fc * sinr[k] : fc / n0;
            store_f(llr, k, bpsk_gf(m, x + k, k) * f, o16);
        }
        return;
    }
    struct qam_par p;
    qam_par_init(&p, m->m);
    const float fc = 16.0f * p.fd;
    const float f = sinr ? 0 : fc / n0;
#ifdef DSP_MODEM_NEON
    if (sinr) {
        if (o16) { QAMF_CASES(1, 1) } else { QAMF_CASES(0, 1) }
    } else {
        if (o16) { QAMF_CASES(1, 0) } else { QAMF_CASES(0, 0) }
    }
    k = n & ~(size_t)7;
#endif
    for (; k < n; k++)
        qam_symf(&p, x + k, sinr ? fc * sinr[k] : f, llr, k, o16);
}
