/* Layer mapping (TS 38.211 7.3.1.3 / 6.3.1.3, TS 36.211 6.3.3.2):
 * x_l(i) = d(L i + l) for one codeword on L = 1..4 layers. Two codewords
 * (5..8 layers) map as two calls: codeword 0 on floor(L/2) layers, codeword
 * 1 on the rest. The NEON code uses the structure loads/stores LD2/3/4 on
 * 64-bit (cf32) or 32-bit (cs16) elements: one instruction de-interleaves
 * two (cf32) or four (cs16) symbols per layer. */
#include <string.h>
#include "internal.h"

#define GEN_MAP(NAME, T, VT, LD2, LD3, LD4, ST1, LANES)                          \
void NAME(const T *d, unsigned L, size_t n, T *const *x)                          \
{                                                                                 \
    size_t i = 0;                                                                 \
    if (L == 1) { memcpy(x[0], d, n * sizeof(T)); return; }                       \
    {                                                                             \
        if (L == 2) for (; i + LANES <= n; i += LANES) {                          \
            VT##x2_t v = LD2(d + 2 * i);                                          \
            ST1(x[0] + i, v.val[0]); ST1(x[1] + i, v.val[1]);                     \
        }                                                                         \
        if (L == 3) for (; i + LANES <= n; i += LANES) {                          \
            VT##x3_t v = LD3(d + 3 * i);                                          \
            ST1(x[0] + i, v.val[0]); ST1(x[1] + i, v.val[1]); ST1(x[2] + i, v.val[2]); \
        }                                                                         \
        if (L == 4) for (; i + LANES <= n; i += LANES) {                          \
            VT##x4_t v = LD4(d + 4 * i);                                          \
            ST1(x[0] + i, v.val[0]); ST1(x[1] + i, v.val[1]);                     \
            ST1(x[2] + i, v.val[2]); ST1(x[3] + i, v.val[3]);                     \
        }                                                                         \
    }                                                                             \
    for (; i < n; i++)                                                            \
        for (unsigned l = 0; l < L; l++) x[l][i] = d[L * i + l];                  \
}

#define GEN_DEMAP(NAME, T, VT, ST2, ST3, ST4, LD1, LANES)                         \
void NAME(const T *const *x, unsigned L, size_t n, T *d)                          \
{                                                                                 \
    size_t i = 0;                                                                 \
    if (L == 1) { memcpy(d, x[0], n * sizeof(T)); return; }                       \
    {                                                                             \
        if (L == 2) for (; i + LANES <= n; i += LANES) {                          \
            VT##x2_t v = {{LD1(x[0] + i), LD1(x[1] + i)}};                        \
            ST2(d + 2 * i, v);                                                    \
        }                                                                         \
        if (L == 3) for (; i + LANES <= n; i += LANES) {                          \
            VT##x3_t v = {{LD1(x[0] + i), LD1(x[1] + i), LD1(x[2] + i)}};         \
            ST3(d + 3 * i, v);                                                    \
        }                                                                         \
        if (L == 4) for (; i + LANES <= n; i += LANES) {                          \
            VT##x4_t v = {{LD1(x[0] + i), LD1(x[1] + i), LD1(x[2] + i), LD1(x[3] + i)}}; \
            ST4(d + 4 * i, v);                                                    \
        }                                                                         \
    }                                                                             \
    for (; i < n; i++)                                                            \
        for (unsigned l = 0; l < L; l++) d[L * i + l] = x[l][i];                  \
}

#if OFDM_NEON
/* cf32 as 64-bit lanes, cs16 as 32-bit lanes */
#define LD2_64(p) vld2q_u64((const uint64_t *)(p))
#define LD3_64(p) vld3q_u64((const uint64_t *)(p))
#define LD4_64(p) vld4q_u64((const uint64_t *)(p))
#define ST1_64(p, v) vst1q_u64((uint64_t *)(p), v)
#define LD1_64(p) vld1q_u64((const uint64_t *)(p))
#define ST2_64(p, v) vst2q_u64((uint64_t *)(p), v)
#define ST3_64(p, v) vst3q_u64((uint64_t *)(p), v)
#define ST4_64(p, v) vst4q_u64((uint64_t *)(p), v)
#define LD2_32(p) vld2q_u32((const uint32_t *)(p))
#define LD3_32(p) vld3q_u32((const uint32_t *)(p))
#define LD4_32(p) vld4q_u32((const uint32_t *)(p))
#define ST1_32(p, v) vst1q_u32((uint32_t *)(p), v)
#define LD1_32(p) vld1q_u32((const uint32_t *)(p))
#define ST2_32(p, v) vst2q_u32((uint32_t *)(p), v)
#define ST3_32(p, v) vst3q_u32((uint32_t *)(p), v)
#define ST4_32(p, v) vst4q_u32((uint32_t *)(p), v)
#define LD2_16(p) vld2q_u16((const uint16_t *)(p))
#define LD3_16(p) vld3q_u16((const uint16_t *)(p))
#define LD4_16(p) vld4q_u16((const uint16_t *)(p))
#define LD1_16(p) vld1q_u16((const uint16_t *)(p))
#define ST1_16(p, v) vst1q_u16((uint16_t *)(p), v)
#define ST2_16(p, v) vst2q_u16((uint16_t *)(p), v)
#define ST3_16(p, v) vst3q_u16((uint16_t *)(p), v)
#define ST4_16(p, v) vst4q_u16((uint16_t *)(p), v)
#define LD2_8(p) vld2q_u8((const uint8_t *)(p))
#define LD3_8(p) vld3q_u8((const uint8_t *)(p))
#define LD4_8(p) vld4q_u8((const uint8_t *)(p))
#define LD1_8(p) vld1q_u8((const uint8_t *)(p))
#define ST1_8(p, v) vst1q_u8((uint8_t *)(p), v)
#define ST2_8(p, v) vst2q_u8((uint8_t *)(p), v)
#define ST3_8(p, v) vst3q_u8((uint8_t *)(p), v)
#define ST4_8(p, v) vst4q_u8((uint8_t *)(p), v)
/* cf32: ZIP1/ZIP2 on 64-bit lanes instead of LD2/LD3/LD4 (both llvm-mca
 * models charge structure loads to the FP pipes): 4 symbols per layer and
 * step, one permute per output vector. */
void dsp_ofdm_layer_map_cf32(const dsp_cf32_t *d, unsigned L, size_t n, dsp_cf32_t *const *x)
{
    size_t i = 0;
    const uint64_t *s = (const uint64_t *)d;
    if (L == 1) { ofdm_copy((uint8_t *)x[0], (const uint8_t *)d, n * 8); return; }
    if (L == 2) {
        uint64_t *a = (uint64_t *)x[0], *b = (uint64_t *)x[1];
        for (; i + 4 <= n; i += 4) {
            uint64x2_t q0 = vld1q_u64(s + 2 * i), q1 = vld1q_u64(s + 2 * i + 2);
            uint64x2_t q2 = vld1q_u64(s + 2 * i + 4), q3 = vld1q_u64(s + 2 * i + 6);
            vst1q_u64(a + i, vzip1q_u64(q0, q1)); vst1q_u64(b + i, vzip2q_u64(q0, q1));
            vst1q_u64(a + i + 2, vzip1q_u64(q2, q3)); vst1q_u64(b + i + 2, vzip2q_u64(q2, q3));
        }
    } else if (L == 3) {
        uint64_t *a = (uint64_t *)x[0], *b = (uint64_t *)x[1], *c = (uint64_t *)x[2];
        for (; i + 2 <= n; i += 2) {
            uint64x2_t q0 = vld1q_u64(s + 3 * i), q1 = vld1q_u64(s + 3 * i + 2), q2 = vld1q_u64(s + 3 * i + 4);
            vst1q_u64(a + i, vcombine_u64(vget_low_u64(q0), vget_high_u64(q1)));   /* d0 d3 */
            vst1q_u64(b + i, vextq_u64(q0, q2, 1));                                 /* d1 d4 */
            vst1q_u64(c + i, vcombine_u64(vget_low_u64(q1), vget_high_u64(q2)));   /* d2 d5 */
        }
    } else if (L == 4) {
        uint64_t *a = (uint64_t *)x[0], *b = (uint64_t *)x[1], *c = (uint64_t *)x[2], *e = (uint64_t *)x[3];
        /* two steps per iteration: the loads of the second hide the
         * load-to-use latency of the first on the in-order A55 */
        for (; i + 4 <= n; i += 4) {
            uint64x2_t q0 = vld1q_u64(s + 4 * i), q1 = vld1q_u64(s + 4 * i + 2);
            uint64x2_t q2 = vld1q_u64(s + 4 * i + 4), q3 = vld1q_u64(s + 4 * i + 6);
            uint64x2_t r0 = vld1q_u64(s + 4 * i + 8), r1 = vld1q_u64(s + 4 * i + 10);
            uint64x2_t r2 = vld1q_u64(s + 4 * i + 12), r3 = vld1q_u64(s + 4 * i + 14);
            vst1q_u64(a + i, vzip1q_u64(q0, q2)); vst1q_u64(b + i, vzip2q_u64(q0, q2));
            vst1q_u64(c + i, vzip1q_u64(q1, q3)); vst1q_u64(e + i, vzip2q_u64(q1, q3));
            vst1q_u64(a + i + 2, vzip1q_u64(r0, r2)); vst1q_u64(b + i + 2, vzip2q_u64(r0, r2));
            vst1q_u64(c + i + 2, vzip1q_u64(r1, r3)); vst1q_u64(e + i + 2, vzip2q_u64(r1, r3));
        }
    }
    for (; i < n; i++)
        for (unsigned l = 0; l < L; l++) x[l][i] = d[L * i + l];
}
GEN_MAP(dsp_ofdm_layer_map_cs16, dsp_cs16_t, uint32x4, LD2_32, LD3_32, LD4_32, ST1_32, 4)
void dsp_ofdm_layer_demap_cf32(const dsp_cf32_t *const *x, unsigned L, size_t n, dsp_cf32_t *d)
{
    size_t i = 0;
    uint64_t *o = (uint64_t *)d;
    if (L == 1) { ofdm_copy((uint8_t *)d, (const uint8_t *)x[0], n * 8); return; }
    if (L == 2) {
        const uint64_t *a = (const uint64_t *)x[0], *b = (const uint64_t *)x[1];
        for (; i + 2 <= n; i += 2) {
            uint64x2_t p = vld1q_u64(a + i), q = vld1q_u64(b + i);
            vst1q_u64(o + 2 * i, vzip1q_u64(p, q)); vst1q_u64(o + 2 * i + 2, vzip2q_u64(p, q));
        }
    } else if (L == 3) {
        const uint64_t *a = (const uint64_t *)x[0], *b = (const uint64_t *)x[1], *c = (const uint64_t *)x[2];
        for (; i + 2 <= n; i += 2) {
            uint64x2_t p = vld1q_u64(a + i), q = vld1q_u64(b + i), r = vld1q_u64(c + i);
            vst1q_u64(o + 3 * i, vzip1q_u64(p, q));                                 /* a0 b0 */
            vst1q_u64(o + 3 * i + 2, vcombine_u64(vget_low_u64(r), vget_high_u64(p))); /* c0 a1 */
            vst1q_u64(o + 3 * i + 4, vzip2q_u64(q, r));                             /* b1 c1 */
        }
    } else if (L == 4) {
        const uint64_t *a = (const uint64_t *)x[0], *b = (const uint64_t *)x[1];
        const uint64_t *c = (const uint64_t *)x[2], *e = (const uint64_t *)x[3];
        for (; i + 2 <= n; i += 2) {
            uint64x2_t p = vld1q_u64(a + i), q = vld1q_u64(b + i), r = vld1q_u64(c + i), t = vld1q_u64(e + i);
            vst1q_u64(o + 4 * i, vzip1q_u64(p, q)); vst1q_u64(o + 4 * i + 2, vzip1q_u64(r, t));
            vst1q_u64(o + 4 * i + 4, vzip2q_u64(p, q)); vst1q_u64(o + 4 * i + 6, vzip2q_u64(r, t));
        }
    }
    for (; i < n; i++)
        for (unsigned l = 0; l < L; l++) d[L * i + l] = x[l][i];
}
GEN_DEMAP(dsp_ofdm_layer_demap_cs16, dsp_cs16_t, uint32x4, ST2_32, ST3_32, ST4_32, LD1_32, 4)
/* LLR groups of qm bytes as one element: qm = 2 (16 bit), 4 (32), 8 (64) */
typedef struct { uint8_t b[2]; } g2_t;
typedef struct { uint8_t b[4]; } g4_t;
typedef struct { uint8_t b[8]; } g8_t;
typedef struct { uint8_t b[1]; } g1_t;
static GEN_DEMAP(demap_g1, g1_t, uint8x16, ST2_8, ST3_8, ST4_8, LD1_8, 16)
static GEN_DEMAP(demap_g2, g2_t, uint16x8, ST2_16, ST3_16, ST4_16, LD1_16, 8)
static GEN_DEMAP(demap_g4, g4_t, uint32x4, ST2_32, ST3_32, ST4_32, LD1_32, 4)
static GEN_DEMAP(demap_g8, g8_t, uint64x2, ST2_64, ST3_64, ST4_64, LD1_64, 2)
#else
#undef GEN_MAP
#undef GEN_DEMAP
#define GEN_MAP(NAME, T, ...)                                                     \
void NAME(const T *d, unsigned L, size_t n, T *const *x)                          \
{ for (size_t i = 0; i < n; i++) for (unsigned l = 0; l < L; l++) x[l][i] = d[L * i + l]; }
#define GEN_DEMAP(NAME, T, ...)                                                   \
void NAME(const T *const *x, unsigned L, size_t n, T *d)                          \
{ for (size_t i = 0; i < n; i++) for (unsigned l = 0; l < L; l++) d[L * i + l] = x[l][i]; }
GEN_MAP(dsp_ofdm_layer_map_cf32, dsp_cf32_t)
GEN_MAP(dsp_ofdm_layer_map_cs16, dsp_cs16_t)
GEN_DEMAP(dsp_ofdm_layer_demap_cf32, dsp_cf32_t)
GEN_DEMAP(dsp_ofdm_layer_demap_cs16, dsp_cs16_t)
typedef struct { uint8_t b[2]; } g2_t;
typedef struct { uint8_t b[4]; } g4_t;
typedef struct { uint8_t b[8]; } g8_t;
typedef struct { uint8_t b[1]; } g1_t;
static GEN_DEMAP(demap_g1, g1_t)
static GEN_DEMAP(demap_g2, g2_t)
static GEN_DEMAP(demap_g4, g4_t)
static GEN_DEMAP(demap_g8, g8_t)
#endif

/* RX: per-layer LLRs (qm per symbol) back to codeword order. */
void dsp_ofdm_layer_demap_llr(const int8_t *const *llr, unsigned L, unsigned qm,
                              size_t n_sym, int8_t *out)
{
    switch (qm) {
    case 1: demap_g1((const g1_t *const *)llr, L, n_sym, (g1_t *)out); return;
    case 2: demap_g2((const g2_t *const *)llr, L, n_sym, (g2_t *)out); return;
    case 4: demap_g4((const g4_t *const *)llr, L, n_sym, (g4_t *)out); return;
    case 8: demap_g8((const g8_t *const *)llr, L, n_sym, (g8_t *)out); return;
    default:
        for (size_t i = 0; i < n_sym; i++)
            for (unsigned l = 0; l < L; l++)
                memcpy(out + (L * i + l) * qm, llr[l] + i * qm, qm);
    }
}
