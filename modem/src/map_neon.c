/* NEON mapping for packed input (MSB first).
 *
 * Labels of 8 symbols at a time: one TBL brings the two bytes holding each
 * symbol's bits into its 16-bit lane, USHL by a per-lane amount aligns
 * them, AND masks: three instructions for 8 labels, any Qm <= 10.
 * Points: QPSK and 16QAM (cs16) by TBL on the 64-byte point table;
 * everything else by a table load per symbol (one load and one store, no
 * bit arithmetic left on the integer side). pi/2-BPSK stays scalar.
 */
#include "modem_internal.h"

#ifdef DSP_MODEM_NEON
#include <arm_neon.h>

struct lbl { uint8x16_t ix; int16x8_t sh; uint16x8_t mask; };

static void lbl_init(int q, struct lbl *L)
{
    uint8_t ix[16];
    int16_t sh[8];
    for (int j = 0; j < 8; j++) {
        int bit = j * q, i = bit >> 3;
        ix[2 * j] = (uint8_t)(i + 1);   /* little-endian lane: low byte = second byte */
        ix[2 * j + 1] = (uint8_t)i;
        sh[j] = (int16_t)-(16 - (bit & 7) - q);
    }
    L->ix = vld1q_u8(ix);
    L->sh = vld1q_s16(sh);
    L->mask = vdupq_n_u16((uint16_t)((1u << q) - 1));
}

/* labels of symbols k .. k+7; reads 16 bytes from b + k*q/8 */
static inline uint16x8_t labels8(const uint8_t *b, size_t k, int q, const struct lbl *L)
{
    uint8x16_t v = vld1q_u8(b + k * q / 8);
    uint16x8_t w = vreinterpretq_u16_u8(vqtbl1q_u8(v, L->ix));
    return vandq_u16(vshlq_u16(w, L->sh), L->mask);
}

/* symbols that can be done with 16-byte loads inside the input */
static inline size_t nsafe(size_t nsym, int q)
{
    size_t nbytes = (nsym * q + 7) / 8;
    if (nbytes < 16)
        return 0;
    size_t k = ((nbytes - 16) * 8 / q) & ~(size_t)7;   /* 8 | k: k*q/8 is a whole byte */
    return k + 8 <= nsym ? k + 8 : k;
}

/* QPSK: every bit is one coordinate, +a for 0 and -a for 1, in stream
 * order: CMTST against the bit masks, sign-extend, BSL. */
static const uint8x16_t qbit = {0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1};

static size_t qpsk_cs16(const uint8_t *bits, size_t nsym, dsp_cs16_t *x)
{
    const int16x8_t pa = vdupq_n_s16(5793), na = vdupq_n_s16(-5793);   /* round(8192 / sqrt 2) */
    const uint8x16_t sel[4] = {{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
                               {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
                               {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
                               {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7}};
    size_t k = 0;
    for (; k + 32 <= nsym; k += 32) {   /* 8 bytes -> 32 symbols, four independent chains */
        uint8x16_t b8 = vcombine_u8(vld1_u8(bits + k / 4), vdup_n_u8(0));
        for (int j = 0; j < 4; j++) {
            int8x16_t msk = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(b8, sel[j]), qbit));
            vst1q_s16((int16_t *)(x + k + 8 * j), vbslq_s16(vreinterpretq_u16_s16(vmovl_s8(vget_low_s8(msk))), na, pa));
            vst1q_s16((int16_t *)(x + k + 8 * j + 4), vbslq_s16(vreinterpretq_u16_s16(vmovl_high_s8(msk)), na, pa));
        }
    }
    for (; k + 8 <= nsym; k += 8) {   /* 2 bytes -> 8 symbols */
        uint8x8_t b2 = vreinterpret_u8_u16(vld1_dup_u16((const uint16_t *)(bits + k / 4)));
        uint8x16_t bb = vcombine_u8(vdup_lane_u8(b2, 0), vdup_lane_u8(b2, 1));
        int8x16_t msk = vreinterpretq_s8_u8(vtstq_u8(bb, qbit));
        vst1q_s16((int16_t *)(x + k), vbslq_s16(vreinterpretq_u16_s16(vmovl_s8(vget_low_s8(msk))), na, pa));
        vst1q_s16((int16_t *)(x + k + 4), vbslq_s16(vreinterpretq_u16_s16(vmovl_high_s8(msk)), na, pa));
    }
    return k;
}

static size_t qpsk_cf32(const uint8_t *bits, size_t nsym, dsp_cf32_t *x)
{
    const float32x4_t pa = vdupq_n_f32(0.707106781f), na = vdupq_n_f32(-0.707106781f);
    size_t k = 0;
    for (; k + 8 <= nsym; k += 8) {
        uint8x8_t b2 = vreinterpret_u8_u16(vld1_dup_u16((const uint16_t *)(bits + k / 4)));
        uint8x16_t bb = vcombine_u8(vdup_lane_u8(b2, 0), vdup_lane_u8(b2, 1));
        int8x16_t msk = vreinterpretq_s8_u8(vtstq_u8(bb, qbit));
        int16x8_t m0 = vmovl_s8(vget_low_s8(msk)), m1 = vmovl_high_s8(msk);
        float *o = (float *)(x + k);
        vst1q_f32(o, vbslq_f32(vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(m0))), na, pa));
        vst1q_f32(o + 4, vbslq_f32(vreinterpretq_u32_s32(vmovl_high_s16(m0)), na, pa));
        vst1q_f32(o + 8, vbslq_f32(vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(m1))), na, pa));
        vst1q_f32(o + 12, vbslq_f32(vreinterpretq_u32_s32(vmovl_high_s16(m1)), na, pa));
    }
    return k;
}

int dsp_map_packed_neon_cs16(const struct dsp_mod *m, const uint8_t *restrict bits, size_t nsym, dsp_cs16_t *restrict x)
{
    if (m->kind == MODK_PI2BPSK || m->kind == MODK_PI2BPSK_ODD)
        return 0;
    const int q = m->bits;
    const uint32_t *pt = (const uint32_t *)m->pts16;
    size_t ns = nsafe(nsym, q), k = 0;
    if (m->kind == MODK_QAM && q == 2)
        k = ns = qpsk_cs16(bits, nsym, x);
    struct lbl L;
    lbl_init(q, &L);
    if (q <= 4) {
        /* point table (<= 16 points x 4 bytes) in TBL registers */
        uint8x16x4_t T;
        uint8_t tb[64] = {0};
        for (int i = 0; i < 1 << q; i++)
            for (int c = 0; c < 4; c++)
                tb[4 * i + c] = ((const uint8_t *)pt)[4 * i + c];
        T.val[0] = vld1q_u8(tb);
        T.val[1] = vld1q_u8(tb + 16);
        T.val[2] = vld1q_u8(tb + 32);
        T.val[3] = vld1q_u8(tb + 48);
        const uint8x16_t rep = {0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6};
        const uint8x16_t off = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
        _Pragma("GCC unroll 4")
        for (; k + 8 <= ns; k += 8) {
            uint8x16_t l4 = vreinterpretq_u8_u16(vshlq_n_u16(labels8(bits, k, q, &L), 2));
            uint8x16_t i0 = vaddq_u8(vqtbl1q_u8(l4, rep), off);
            uint8x16_t i1 = vaddq_u8(vqtbl1q_u8(l4, vaddq_u8(rep, vdupq_n_u8(8))), off);
            vst1q_u8((uint8_t *)(x + k), vqtbl4q_u8(T, i0));
            vst1q_u8((uint8_t *)(x + k + 4), vqtbl4q_u8(T, i1));
        }
    } else {
        uint32_t *o = (uint32_t *)x;
        _Pragma("GCC unroll 2")
        for (; k + 8 <= ns; k += 8) {
            uint16_t l[8];
            vst1q_u16(l, labels8(bits, k, q, &L));
            for (int j = 0; j < 8; j++)
                o[k + j] = pt[l[j]];
        }
    }
    for (; k < nsym; k++) {   /* tail: scalar */
        size_t pos = k * q, i = pos >> 3;
        unsigned w = (unsigned)bits[i] << 16;
        if ((pos & 7) + q > 8) w |= (unsigned)bits[i + 1] << 8;
        if ((pos & 7) + q > 16) w |= bits[i + 2];
        ((uint32_t *)x)[k] = pt[(w >> (24 - (pos & 7) - q)) & ((1u << q) - 1)];
    }
    return 1;
}

int dsp_map_packed_neon_cf32(const struct dsp_mod *m, const uint8_t *restrict bits, size_t nsym, dsp_cf32_t *restrict x)
{
    if (m->kind == MODK_PI2BPSK || m->kind == MODK_PI2BPSK_ODD)
        return 0;
    const int q = m->bits;
    const uint64_t *pt = (const uint64_t *)m->pts;
    size_t ns = nsafe(nsym, q), k = 0;
    if (m->kind == MODK_QAM && q == 2)
        k = ns = qpsk_cf32(bits, nsym, x);
    struct lbl L;
    lbl_init(q, &L);
    uint64_t *o = (uint64_t *)x;
    _Pragma("GCC unroll 2")
    for (; k + 8 <= ns; k += 8) {
        uint16_t l[8];
        vst1q_u16(l, labels8(bits, k, q, &L));
        for (int j = 0; j < 8; j++)
            o[k + j] = pt[l[j]];
    }
    for (; k < nsym; k++) {
        size_t pos = k * q, i = pos >> 3;
        unsigned w = (unsigned)bits[i] << 16;
        if ((pos & 7) + q > 8) w |= (unsigned)bits[i + 1] << 8;
        if ((pos & 7) + q > 16) w |= bits[i + 2];
        o[k] = pt[(w >> (24 - (pos & 7) - q)) & ((1u << q) - 1)];
    }
    return 1;
}
#endif
