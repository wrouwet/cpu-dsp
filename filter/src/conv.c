/* Sample format conversion. The NEON and portable paths are bit-identical:
 * float products are single IEEE multiplies, float -> int rounds to nearest
 * with ties to even (FCVTNS / rintf in the default rounding mode) and
 * saturates; NaN converts to 0. */
#include <math.h>
#include <string.h>
#include "filt_int.h"
#if FILT_NEON
#include <arm_neon.h>
#endif

static inline int32_t f2i_sat(float v, int32_t lo, int32_t hi)
{
    if (!(v == v))
        return 0;
    float r = rintf(v);
    if (r >= (float)hi)
        return hi;
    if (r <= (float)lo)
        return lo;
    return (int32_t)r;
}

void dsp_filt_cs16_to_cf32(const int16_t *in, float *out, size_t n, float scale)
{
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    float32x4_t s = vdupq_n_f32(scale);
    if (scale == 1.0f / 32768.0f)
        for (; i + 8 <= n; i += 8) {
            int16x8_t v = vld1q_s16(in + i);
            vst1q_f32(out + i, vcvtq_n_f32_s32(vmovl_s16(vget_low_s16(v)), 15));
            vst1q_f32(out + i + 4, vcvtq_n_f32_s32(vmovl_high_s16(v), 15));
        }
    for (; i + 8 <= n; i += 8) {
        int16x8_t v = vld1q_s16(in + i);
        vst1q_f32(out + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), s));
        vst1q_f32(out + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), s));
    }
#endif
    for (; i < n; i++)
        out[i] = (float)in[i] * scale;
}

void dsp_filt_cf32_to_cs16(const float *in, int16_t *out, size_t n, float scale)
{
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    float32x4_t s = vdupq_n_f32(scale);
    for (; i + 8 <= n; i += 8) {
        int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i), s));
        int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i + 4), s));
        vst1q_s16(out + i, vqmovn_high_s32(vqmovn_s32(a), b));
    }
#endif
    for (; i < n; i++)
        out[i] = (int16_t)f2i_sat(in[i] * scale, -32768, 32767);
}

void dsp_filt_cs8_to_cf32(const int8_t *in, float *out, size_t n, float scale)
{
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    float32x4_t s = vdupq_n_f32(scale);
    for (; i + 16 <= n; i += 16) {
        int8x16_t v = vld1q_s8(in + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
        vst1q_f32(out + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), s));
        vst1q_f32(out + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo)), s));
        vst1q_f32(out + i + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), s));
        vst1q_f32(out + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi)), s));
    }
#endif
    for (; i < n; i++)
        out[i] = (float)in[i] * scale;
}

void dsp_filt_cf32_to_cs8(const float *in, int8_t *out, size_t n, float scale)
{
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    float32x4_t s = vdupq_n_f32(scale);
    for (; i + 16 <= n; i += 16) {
        int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i), s));
        int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i + 4), s));
        int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i + 8), s));
        int32x4_t d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i + 12), s));
        int16x8_t ab = vqmovn_high_s32(vqmovn_s32(a), b), cd = vqmovn_high_s32(vqmovn_s32(c), d);
        vst1q_s8(out + i, vqmovn_high_s16(vqmovn_s16(ab), cd));
    }
#endif
    for (; i < n; i++)
        out[i] = (int8_t)f2i_sat(in[i] * scale, -128, 127);
}

void dsp_filt_cs8_to_cs16(const int8_t *in, int16_t *out, size_t n)
{
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    for (; i + 16 <= n; i += 16) {
        int8x16_t v = vld1q_s8(in + i);
        vst1q_s16(out + i, vshll_n_s8(vget_low_s8(v), 8));
        vst1q_s16(out + i + 8, vshll_high_n_s8(v, 8));
    }
#endif
    for (; i < n; i++)
        out[i] = (int16_t)(in[i] * 256);
}

void dsp_filt_cs16_to_cs8(const int16_t *in, int8_t *out, size_t n)
{
    size_t i = 0;
    n *= 2;
#if FILT_NEON
    for (; i + 16 <= n; i += 16)
        vst1q_s8(out + i, vqrshrn_high_n_s16(vqrshrn_n_s16(vld1q_s16(in + i), 8),
                                             vld1q_s16(in + i + 8), 8));
#endif
    for (; i < n; i++) {
        int v = (in[i] + 128) >> 8;
        out[i] = (int8_t)(v > 127 ? 127 : v);
    }
}

void filt_cs16_to_cf32_q15(const int16_t *in, float *out, size_t n)
{
    dsp_filt_cs16_to_cf32(in, out, n, 1.0f / 32768.0f);
}

void filt_cf32_to_cs16_q15(const float *in, int16_t *out, size_t n)
{
    dsp_filt_cf32_to_cs16(in, out, n, 32768.0f);
}

/* ---- 12-bit packing ---- */

static inline int sat12r(int16_t x)
{
    int v = (x + 8) >> 4;
    return v > 2047 ? 2047 : v;
}

#if FILT_NEON
/* 4 complex per 32-bit lane: w = (I << 12) | Q (BE) or I | (Q << 12) (LE),
 * 12-bit fields; bytes picked per lane by tbl. */
static const uint8_t pk_be[48] = {
    2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 18, 17, 16, 22,
    21, 20, 26, 25, 24, 30, 29, 28, 34, 33, 32, 38, 37, 36, 42, 41,
    40, 46, 45, 44, 50, 49, 48, 54, 53, 52, 58, 57, 56, 62, 61, 60 };
static const uint8_t pk_le[48] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20,
    21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41,
    42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62 };

static inline uint8x16_t pack_lane(int16x8_t v, int le)
{
    int16x8_t r = vminq_s16(vrshrq_n_s16(v, 4), vdupq_n_s16(2047));
    uint32x4_t l = vreinterpretq_u32_s16(r);
    uint32x4_t t = vshrq_n_u32(l, 16);
    return vreinterpretq_u8_u32(le ? vsliq_n_u32(l, t, 12) : vsliq_n_u32(t, l, 12));
}
#endif

void dsp_filt_cs16_to_pack12(const int16_t *in, uint8_t *out, size_t n, dsp_filt_pack12 order)
{
    size_t i = 0;
    int le = order == DSP_FILT_PACK12_LE;
#if FILT_NEON
    const uint8_t *ix = le ? pk_le : pk_be;
    uint8x16_t i0 = vld1q_u8(ix), i1 = vld1q_u8(ix + 16), i2 = vld1q_u8(ix + 32);
    for (; i + 16 <= n; i += 16) {
        uint8x16x4_t w;
        w.val[0] = pack_lane(vld1q_s16(in + 2 * i), le);
        w.val[1] = pack_lane(vld1q_s16(in + 2 * i + 8), le);
        w.val[2] = pack_lane(vld1q_s16(in + 2 * i + 16), le);
        w.val[3] = pack_lane(vld1q_s16(in + 2 * i + 24), le);
        vst1q_u8(out + 3 * i, vqtbl4q_u8(w, i0));
        vst1q_u8(out + 3 * i + 16, vqtbl4q_u8(w, i1));
        vst1q_u8(out + 3 * i + 32, vqtbl4q_u8(w, i2));
    }
#endif
    for (; i < n; i++) {
        unsigned I = (unsigned)sat12r(in[2 * i]) & 0xfff, Q = (unsigned)sat12r(in[2 * i + 1]) & 0xfff;
        uint8_t *o = out + 3 * i;
        if (le) {
            o[0] = (uint8_t)I;
            o[1] = (uint8_t)((Q << 4) | (I >> 8));
            o[2] = (uint8_t)(Q >> 4);
        } else {
            o[0] = (uint8_t)(I >> 4);
            o[1] = (uint8_t)((I << 4) | (Q >> 8));
            o[2] = (uint8_t)Q;
        }
    }
}

void dsp_filt_pack12_to_cs16(const uint8_t *in, int16_t *out, size_t n, dsp_filt_pack12 order)
{
    size_t i = 0;
    int le = order == DSP_FILT_PACK12_LE;
#if FILT_NEON
    /* per complex: BE bytes [b1 b0 b2 b1] -> I = (b0<<8|b1) & 0xfff0,
     * Q = (b1<<8|b2) << 4; LE [b0 b1 b1 b2] -> I = (b1<<8|b0) << 4,
     * Q = (b2<<8|b1) & 0xfff0. 16 complex (48 bytes) per iteration. */
    static const uint8_t ub[16] = { 1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10 };
    static const uint8_t ul[16] = { 0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11 };
    uint8x16_t ix = vld1q_u8(le ? ul : ub);
    int16x8_t sh = le ? (int16x8_t){ 4, 0, 4, 0, 4, 0, 4, 0 } : (int16x8_t){ 0, 4, 0, 4, 0, 4, 0, 4 };
    uint16x8_t m = vdupq_n_u16(0xfff0);
    for (; i + 16 <= n; i += 16) {
        const uint8_t *p = in + 3 * i;
        uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16), c = vld1q_u8(p + 32);
        uint8x16_t s0 = a, s1 = vextq_u8(a, b, 12), s2 = vextq_u8(b, c, 8), s3 = vextq_u8(c, c, 4);
        for (int k = 0; k < 4; k++) {
            uint8x16_t s = k == 0 ? s0 : k == 1 ? s1 : k == 2 ? s2 : s3;
            uint16x8_t v = vreinterpretq_u16_u8(vqtbl1q_u8(s, ix));
            v = vandq_u16(vshlq_u16(v, sh), m);
            vst1q_s16(out + 2 * i + 8 * k, vreinterpretq_s16_u16(v));
        }
    }
#endif
    for (; i < n; i++) {
        const uint8_t *p = in + 3 * i;
        unsigned I, Q;
        if (le) {
            I = p[0] | ((p[1] & 15u) << 8);
            Q = (p[1] >> 4) | ((unsigned)p[2] << 4);
        } else {
            I = ((unsigned)p[0] << 4) | (p[1] >> 4);
            Q = ((p[1] & 15u) << 8) | p[2];
        }
        out[2 * i] = (int16_t)(uint16_t)(I << 4);
        out[2 * i + 1] = (int16_t)(uint16_t)(Q << 4);
    }
}
