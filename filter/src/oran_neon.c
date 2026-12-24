/* NEON O-RAN BFP and mu-law kernels; byte-identical to oran.c.
 *
 * A PRB (24 int16) is three q registers. Packing to w bits, MSB first:
 *   w = 8   XTN;  w = 16  REV16
 *   w = 12  32-bit lanes: (v0 << 12) | v1 with USHR+SLI, 3 bytes per lane by TBL
 *   w = 14  then 64-bit lanes: (P0 << 28) | P1, 7 bytes per lane
 *   w = 9   64-bit lanes hold 36 bits; the second lane's top nibble is
 *           moved into the first (40 + 32 bits = 9 bytes per register)
 * Unpacking reverses this with TBL (bytes into 64- or 32-bit lanes,
 * big-endian), USHR + TRN1 to split lanes, and leaves each field at the top
 * of its 16-bit lane so one SSHL applies sign extension and the exponent.
 */
#include <string.h>
#include "filt_int.h"
#include "oran_int.h"
#if FILT_NEON
#include <arm_neon.h>

/* ---- packing tables (built for the stream byte order) ---- */

/* w=12: stream byte b -> lane b/3 (32-bit), byte 2 - b%3 */
static const uint8_t ix12[48] = {
    2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 18, 17, 16, 22,
    21, 20, 26, 25, 24, 30, 29, 28, 34, 33, 32, 38, 37, 36, 42, 41,
    24, 30, 29, 28, 34, 33, 32, 38, 37, 36, 42, 41, 40, 46, 45, 44 };
/* w=14: stream byte b -> lane b/7 (64-bit), byte 6 - b%7 */
static const uint8_t ix14[48] = {
    6, 5, 4, 3, 2, 1, 0, 14, 13, 12, 11, 10, 9, 8, 22, 21,
    20, 19, 18, 17, 16, 30, 29, 28, 27, 26, 25, 24, 38, 37, 36, 35,
    25, 24, 38, 37, 36, 35, 34, 33, 32, 46, 45, 44, 43, 42, 41, 40 };
/* w=9: stream byte b -> register b/9: r = b%9 < 5: byte 4-r, else 16-r */
static const uint8_t ix9[32] = {
    4, 3, 2, 1, 0, 11, 10, 9, 8, 20, 19, 18, 17, 16, 27, 26,
    18, 17, 16, 27, 26, 25, 24, 36, 35, 34, 33, 32, 43, 42, 41, 40 };

/* unpacking: w=12, out register k: [b1 b0 b2 b1] per pair from stream 12k */
static const uint8_t ux12[48] = {
    1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
    13, 12, 14, 13, 16, 15, 17, 16, 19, 18, 20, 19, 22, 21, 23, 22,
    25, 24, 26, 25, 28, 27, 29, 28, 31, 30, 32, 31, 34, 33, 35, 34 };
/* w=14: register k, lane l: stream bytes 14k + 7l + 6 .. + 0, then 0 */
static const uint8_t ux14[48] = {
    6, 5, 4, 3, 2, 1, 0, 255, 13, 12, 11, 10, 9, 8, 7, 255,
    20, 19, 18, 17, 16, 15, 14, 255, 27, 26, 25, 24, 23, 22, 21, 255,
    34, 33, 32, 31, 30, 29, 28, 255, 41, 40, 39, 38, 37, 36, 35, 255 };
/* w=9: register k: lane 0 = stream 9k+4 .. 9k (40 bits), lane 1 = 9k+8 .. 9k+4 */
static const uint8_t ux9[48] = {
    4, 3, 2, 1, 0, 255, 255, 255, 8, 7, 6, 5, 4, 255, 255, 255,
    13, 12, 11, 10, 9, 255, 255, 255, 17, 16, 15, 14, 13, 255, 255, 255,
    22, 21, 20, 19, 18, 255, 255, 255, 26, 25, 24, 23, 22, 255, 255, 255 };

static inline uint8x16x3_t u8x3(int16x8_t a, int16x8_t b, int16x8_t c)
{
    uint8x16x3_t t = { { vreinterpretq_u8_s16(a), vreinterpretq_u8_s16(b), vreinterpretq_u8_s16(c) } };
    return t;
}

static inline int16x8_t lane12(int16x8_t v)
{
    uint32x4_t l = vreinterpretq_u32_s16(v);
    return vreinterpretq_s16_u32(vsliq_n_u32(vshrq_n_u32(l, 16), l, 12));
}

static inline int16x8_t lane14(int16x8_t v)
{
    uint32x4_t l = vreinterpretq_u32_s16(vandq_s16(v, vdupq_n_s16(0x3fff)));
    uint64x2_t p = vreinterpretq_u64_u32(vsliq_n_u32(vshrq_n_u32(l, 16), l, 14));
    return vreinterpretq_s16_u64(vsliq_n_u64(vshrq_n_u64(p, 32), p, 28));
}

static inline int16x8_t lane9(int16x8_t v)
{
    uint32x4_t l = vreinterpretq_u32_s16(vandq_s16(v, vdupq_n_s16(0x1ff)));
    uint64x2_t p = vreinterpretq_u64_u32(vsliq_n_u32(vshrq_n_u32(l, 16), l, 9));
    uint64x2_t q = vsliq_n_u64(vshrq_n_u64(p, 32), p, 18);
    uint64x2_t t = vshrq_n_u64(vextq_u64(q, q, 1), 32);
    uint64x2_t r = vsliq_n_u64(t, q, 4);
    return vreinterpretq_s16_u64(vcopyq_laneq_u64(r, 1, q, 1));
}

/* Store 24 w-bit values (three registers) to o[0 .. 3w). */
static inline void pack_store(uint8_t *o, int16x8_t a, int16x8_t b, int16x8_t c, int w)
{
    switch (w) {
    case 8:
        vst1q_s8((int8_t *)o, vmovn_high_s16(vmovn_s16(a), b));
        vst1_s8((int8_t *)o + 16, vmovn_s16(c));
        break;
    case 16:
        vst1q_u8(o, vrev16q_u8(vreinterpretq_u8_s16(a)));
        vst1q_u8(o + 16, vrev16q_u8(vreinterpretq_u8_s16(b)));
        vst1q_u8(o + 32, vrev16q_u8(vreinterpretq_u8_s16(c)));
        break;
    case 12: {
        uint8x16x3_t t = u8x3(lane12(a), lane12(b), lane12(c));
        vst1q_u8(o, vqtbl3q_u8(t, vld1q_u8(ix12)));
        vst1q_u8(o + 16, vqtbl3q_u8(t, vld1q_u8(ix12 + 16)));
        vst1q_u8(o + 20, vqtbl3q_u8(t, vld1q_u8(ix12 + 32)));
        break;
    }
    case 14: {
        uint8x16x3_t t = u8x3(lane14(a), lane14(b), lane14(c));
        vst1q_u8(o, vqtbl3q_u8(t, vld1q_u8(ix14)));
        vst1q_u8(o + 16, vqtbl3q_u8(t, vld1q_u8(ix14 + 16)));
        vst1q_u8(o + 26, vqtbl3q_u8(t, vld1q_u8(ix14 + 32)));
        break;
    }
    default: {                /* 9 */
        uint8x16x3_t t = u8x3(lane9(a), lane9(b), lane9(c));
        vst1q_u8(o, vqtbl3q_u8(t, vld1q_u8(ix9)));
        vst1q_u8(o + 11, vqtbl3q_u8(t, vld1q_u8(ix9 + 16)));
        break;
    }
    }
}

/* Load 3w bytes (p must allow reading 48) -> 24 fields, each at the top of
 * its 16-bit lane (value << (16 - w), low bits zero). */
static inline void unpack_top(const uint8_t *p, int16x8_t *a, int16x8_t *b, int16x8_t *c, int w)
{
    if (w == 8) {
        int8x16_t u = vld1q_s8((const int8_t *)p);
        int8x8_t v = vld1_s8((const int8_t *)p + 16);
        *a = vshll_n_s8(vget_low_s8(u), 8);
        *b = vshll_high_n_s8(u, 8);
        *c = vshll_n_s8(v, 8);
        return;
    }
    if (w == 16) {
        *a = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8(p)));
        *b = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8(p + 16)));
        *c = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8(p + 32)));
        return;
    }
    uint8x16x3_t s = { { vld1q_u8(p), vld1q_u8(p + 16), vld1q_u8(p + 32) } };
    int16x8_t r[3];
    if (w == 12) {
        const int16x8_t sh = { 0, 4, 0, 4, 0, 4, 0, 4 };
        for (int k = 0; k < 3; k++) {
            uint16x8_t v = vreinterpretq_u16_u8(vqtbl3q_u8(s, vld1q_u8(ux12 + 16 * k)));
            r[k] = vreinterpretq_s16_u16(vandq_u16(vshlq_u16(v, sh), vdupq_n_u16(0xfff0)));
        }
    } else if (w == 14) {
        for (int k = 0; k < 3; k++) {
            uint64x2_t q = vreinterpretq_u64_u8(vqtbl3q_u8(s, vld1q_u8(ux14 + 16 * k)));
            uint32x4_t l = vtrn1q_u32(vreinterpretq_u32_u64(vshrq_n_u64(q, 28)), vreinterpretq_u32_u64(q));
            uint16x8_t h = vtrn1q_u16(vreinterpretq_u16_u32(vshrq_n_u32(l, 14)), vreinterpretq_u16_u32(l));
            r[k] = vreinterpretq_s16_u16(vshlq_n_u16(h, 2));
        }
    } else {                  /* 9 */
        const int64x2_t f = { -4, 0 };
        for (int k = 0; k < 3; k++) {
            uint64x2_t q = vreinterpretq_u64_u8(vqtbl3q_u8(s, vld1q_u8(ux9 + 16 * k)));
            q = vshlq_u64(q, f);
            uint32x4_t l = vtrn1q_u32(vreinterpretq_u32_u64(vshrq_n_u64(q, 18)), vreinterpretq_u32_u64(q));
            uint16x8_t h = vtrn1q_u16(vreinterpretq_u16_u32(vshrq_n_u32(l, 9)), vreinterpretq_u16_u32(l));
            r[k] = vreinterpretq_s16_u16(vshlq_n_u16(h, 7));
        }
    }
    *a = r[0];
    *b = r[1];
    *c = r[2];
}

static int width_ok(int w)
{
    return w == 8 || w == 9 || w == 12 || w == 14 || w == 16;
}

/* ---- BFP ---- */

int fh_bfp_c_neon(const int16_t *in, uint8_t *out, size_t n, int w)
{
    if (!width_ok(w))
        return 0;
    const int16x8_t base = vdupq_n_s16((int16_t)(w - 16)), zero = vdupq_n_s16(0);
    size_t pb = (size_t)(1 + 3 * w);
    for (size_t p = 0; p < n; p++, in += 24, out += pb) {
        int16x8_t a = vld1q_s16(in), b = vld1q_s16(in + 8), c = vld1q_s16(in + 16);
        int16x8_t m = vminq_s16(vminq_s16(vclsq_s16(a), vclsq_s16(b)), vclsq_s16(c));
        /* -e = min(0, cls + w - 16) */
        int16x8_t ne = vminq_s16(vaddq_s16(vdupq_n_s16(vminvq_s16(m)), base), zero);
        out[0] = (uint8_t)-vgetq_lane_s16(ne, 0);
        a = vshlq_s16(a, ne);
        b = vshlq_s16(b, ne);
        c = vshlq_s16(c, ne);
        pack_store(out + 1, a, b, c, w);
    }
    return 1;
}

int fh_bfp_d_neon(const uint8_t *in, int16_t *out, size_t n, int w)
{
    if (!width_ok(w))
        return 0;
    size_t pb = (size_t)(1 + 3 * w);
    uint8_t tmp[64];
    for (size_t p = 0; p < n; p++, in += pb, out += 24) {
        const uint8_t *src = in + 1;
        if ((n - p) * pb < 49) {   /* fewer than 48 readable bytes after src */
            memset(tmp, 0, sizeof(tmp));
            memcpy(tmp, src, pb - 1);
            src = tmp;
        }
        int16x8_t a, b, c;
        unpack_top(src, &a, &b, &c, w);
        int16x8_t sh = vdupq_n_s16((int16_t)((in[0] & 15) - (16 - w)));
        vst1q_s16(out, vshlq_s16(a, sh));
        vst1q_s16(out + 8, vshlq_s16(b, sh));
        vst1q_s16(out + 16, vshlq_s16(c, sh));
    }
    return 1;
}

/* ---- mu-law ---- */

int fh_mulaw_c_neon(const int16_t *in, uint8_t *out, size_t n, int w)
{
    if (w != 8 && w != 9 && w != 12 && w != 14)
        return 0;
    size_t pb = (size_t)(1 + 3 * w);
    const int16x8_t r1 = vdupq_n_s16((int16_t)-(15 - w)), r2 = vdupq_n_s16((int16_t)-(16 - w)),
                    r3 = vdupq_n_s16((int16_t)-(17 - w));
    const uint16x8_t o2 = vdupq_n_u16((uint16_t)(1 << (w - 3))), o3 = vdupq_n_u16((uint16_t)(1 << (w - 2)));
    const uint16x8_t t1 = vdupq_n_u16(1 << 13), t2 = vdupq_n_u16(1 << 14);
    const uint16x8_t sat = vdupq_n_u16((uint16_t)((1 << (w - 1)) - 1));
    for (size_t p = 0; p < n; p++, in += 24, out += pb) {
        int16x8_t x[3] = { vld1q_s16(in), vld1q_s16(in + 8), vld1q_s16(in + 16) };
        uint16x8_t a[3];
        for (int k = 0; k < 3; k++)
            a[k] = vreinterpretq_u16_s16(vqabsq_s16(x[k]));
        uint16_t mx = vmaxvq_u16(vmaxq_u16(vmaxq_u16(a[0], a[1]), a[2]));
        int s = mx ? __builtin_clz(mx) - 17 : 15;     /* clz16 - 1 */
        if (s > w - 1)
            s = w - 1;
        out[0] = (uint8_t)s;
        int16x8_t vs = vdupq_n_s16((int16_t)s);
        int16x8_t y[3];
        for (int k = 0; k < 3; k++) {
            uint16x8_t v = vshlq_u16(a[k], vs);
            uint16x8_t c1 = vrshlq_u16(v, r1);
            uint16x8_t c2 = vaddq_u16(vrshlq_u16(v, r2), o2);
            uint16x8_t c3 = vaddq_u16(vrshlq_u16(v, r3), o3);
            uint16x8_t r = vbslq_u16(vcleq_u16(v, t1), c1, vbslq_u16(vcleq_u16(v, t2), c2, c3));
            int16x8_t rs = vreinterpretq_s16_u16(vminq_u16(r, sat));
            int16x8_t sg = vshrq_n_s16(x[k], 15);
            y[k] = vsubq_s16(veorq_s16(rs, sg), sg);
        }
        pack_store(out + 1, y[0], y[1], y[2], w);
    }
    return 1;
}

int fh_mulaw_d_neon(const uint8_t *in, int16_t *out, size_t n, int w)
{
    if (w != 8 && w != 9 && w != 12 && w != 14)
        return 0;
    size_t pb = (size_t)(1 + 3 * w);
    uint8_t tmp[64];
    const int16x8_t down = vdupq_n_s16((int16_t)-(16 - w));
    const int16x8_t l1 = vdupq_n_s16((int16_t)(15 - w)), l2 = vdupq_n_s16((int16_t)(16 - w)),
                    l3 = vdupq_n_s16((int16_t)(17 - w));
    const uint16x8_t sat = vdupq_n_u16((uint16_t)((1 << (w - 1)) - 1));
    const uint16x8_t t1 = vdupq_n_u16((uint16_t)(1 << (w - 2)));
    const uint16x8_t t2 = vdupq_n_u16((uint16_t)((1 << (w - 2)) + (1 << (w - 3))));
    const uint16x8_t k13 = vdupq_n_u16(1 << 13), k15 = vdupq_n_u16(1 << 15);
    for (size_t p = 0; p < n; p++, in += pb, out += 24) {
        const uint8_t *src = in + 1;
        if ((n - p) * pb < 49) {
            memset(tmp, 0, sizeof(tmp));
            memcpy(tmp, src, pb - 1);
            src = tmp;
        }
        int16x8_t t[3];
        unpack_top(src, &t[0], &t[1], &t[2], w);
        int16x8_t rs = vdupq_n_s16((int16_t)-(in[0] & 15));
        for (int k = 0; k < 3; k++) {
            int16x8_t c = vshlq_s16(t[k], down);              /* sign-extended field */
            uint16x8_t v = vminq_u16(vreinterpretq_u16_s16(vabsq_s16(c)), sat);
            uint16x8_t d1 = vshlq_u16(v, l1);
            uint16x8_t d2 = vsubq_u16(vshlq_u16(v, l2), k13);
            uint16x8_t d3 = vsubq_u16(vshlq_u16(v, l3), k15);
            uint16x8_t r = vbslq_u16(vcleq_u16(v, t1), d1, vbslq_u16(vcleq_u16(v, t2), d2, d3));
            int16x8_t sg = vshrq_n_s16(c, 15);
            int16x8_t y = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(r), sg), sg);
            vst1q_s16(out + 8 * k, vshlq_s16(y, rs));
        }
    }
    return 1;
}
#endif
