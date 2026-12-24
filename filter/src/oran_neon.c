/* NEON O-RAN BFP and mu-law kernels; byte-identical to oran.c.
 *
 * A PRB (24 int16) is three q registers. Packing to w bits, MSB first:
 *   w = 8   XTN;  w = 16  REV16
 *   w = 12  32-bit lanes: (v0 << 12) | v1 with USHR+SLI, 3 bytes per lane by TBL
 *   w = 14  then 64-bit lanes: (P0 << 28) | P1, 7 bytes per lane
 *   w = 9   byte-wise: byte b of 8 values = v_b >> (b+1) | v_(b-1) << (8-b),
 *           with 64-bit (D-form) shifts, which the A55 dual-issues
 * Unpacking: w = 9/12 each field lies in two bytes, so TBL builds the
 * 16-bit window (big-endian), a per-lane USHL moves the field to the top
 * and AND clears what follows it; w = 14 builds 64-bit lanes and splits
 * them with USHR + TRN1. Every field ends at the top of its 16-bit lane,
 * so one SSHL applies sign extension and the exponent.
 * Two PRBs per iteration hide the exponent's reduction latency (CLS, SMIN,
 * SMINV, DUP) on the in-order A55; index tables are loaded once per call.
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

static const uint8_t ux9[16] = { 1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7 };

struct tabs {
    uint8x16_t p0, p1, p2;    /* pack TBL indices */
    uint8x16_t u0, u1, u2;    /* unpack TBL indices */
};

static inline struct tabs load_tabs(int w)
{
    struct tabs t;
    const uint8_t *p = w == 12 ? ix12 : ix14, *u = w == 12 ? ux12 : ux14;
    if (w == 9) {
        t.u0 = vld1q_u8(ux9);
        t.p0 = t.p1 = t.p2 = t.u1 = t.u2 = t.u0;
        return t;
    }
    t.p0 = vld1q_u8(p);
    t.p1 = vld1q_u8(p + 16);
    t.p2 = vld1q_u8(p + 32);
    t.u0 = vld1q_u8(u);
    t.u1 = vld1q_u8(u + 16);
    t.u2 = vld1q_u8(u + 32);
    return t;
}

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

/* 8 nine-bit values -> 9 bytes at o */
static inline void pack9(uint8_t *o, int16x8_t v)
{
    const int8x8_t sr = { 0, -1, -2, -3, -4, -5, -6, -7 }, sl = { 7, 6, 5, 4, 3, 2, 1, 0 };
    uint16x8_t u = vreinterpretq_u16_s16(v);
    uint8x8_t hi = vshl_u8(vmovn_u16(vshrq_n_u16(u, 1)), sr);
    uint8x8_t lo = vshl_u8(vmovn_u16(u), sl);
    vst1_u8(o, vorr_u8(hi, vext_u8(vdup_n_u8(0), lo, 7)));
    vst1_lane_u8(o + 8, lo, 7);
}

/* pack9 for 4 PRBs (12 registers, PRB stride pb), phase by phase */
static inline void pack9_12(uint8_t *o, const int16x8_t *v, size_t pb)
{
    const int8x8_t sr = { 0, -1, -2, -3, -4, -5, -6, -7 }, sl = { 7, 6, 5, 4, 3, 2, 1, 0 };
    uint8x8_t hi[12], lo[12];
    for (int i = 0; i < 12; i++) {
        uint16x8_t u = vreinterpretq_u16_s16(v[i]);
        hi[i] = vmovn_u16(vshrq_n_u16(u, 1));
        lo[i] = vmovn_u16(u);
    }
    for (int i = 0; i < 12; i++) {
        hi[i] = vshl_u8(hi[i], sr);
        lo[i] = vshl_u8(lo[i], sl);
    }
    for (int i = 0; i < 12; i++) {
        uint8_t *d = o + pb * (size_t)(i / 3) + 9 * (i % 3);
        vst1_u8(d, vorr_u8(hi[i], vext_u8(vdup_n_u8(0), lo[i], 7)));
        vst1_lane_u8(d + 8, lo[i], 7);
    }
}

/* Store 24 w-bit values (three registers) to o[0 .. 3w). */
static inline void pack_store(uint8_t *o, int16x8_t a, int16x8_t b, int16x8_t c, int w, const struct tabs *t)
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
        uint8x16x3_t x = u8x3(lane12(a), lane12(b), lane12(c));
        vst1q_u8(o, vqtbl3q_u8(x, t->p0));
        vst1q_u8(o + 16, vqtbl3q_u8(x, t->p1));
        vst1q_u8(o + 20, vqtbl3q_u8(x, t->p2));
        break;
    }
    case 14: {
        uint8x16x3_t x = u8x3(lane14(a), lane14(b), lane14(c));
        vst1q_u8(o, vqtbl3q_u8(x, t->p0));
        vst1q_u8(o + 16, vqtbl3q_u8(x, t->p1));
        vst1q_u8(o + 26, vqtbl3q_u8(x, t->p2));
        break;
    }
    default:                  /* 9 */
        pack9(o, a);
        pack9(o + 9, b);
        pack9(o + 18, c);
        break;
    }
}

static inline int16x8_t unpack9(const uint8_t *p, uint8x16_t ix)
{
    const int16x8_t sh = { 0, 1, 2, 3, 4, 5, 6, 7 };
    uint16x8_t v = vreinterpretq_u16_u8(vqtbl1q_u8(vld1q_u8(p), ix));
    return vreinterpretq_s16_u16(vandq_u16(vshlq_u16(v, sh), vdupq_n_u16(0xff80)));
}

/* Load 3w bytes (p must allow reading 48) -> 24 fields, each at the top of
 * its 16-bit lane (value << (16 - w), low bits zero). */
static inline void unpack_top(const uint8_t *p, int16x8_t *a, int16x8_t *b, int16x8_t *c, int w,
                              const struct tabs *t)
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
    if (w == 9) {
        *a = unpack9(p, t->u0);
        *b = unpack9(p + 9, t->u0);
        *c = unpack9(p + 18, t->u0);
        return;
    }
    uint8x16x3_t s = { { vld1q_u8(p), vld1q_u8(p + 16), vld1q_u8(p + 32) } };
    uint8x16_t ix[3] = { t->u0, t->u1, t->u2 };
    int16x8_t r[3];
    if (w == 12) {
        const int16x8_t sh = { 0, 4, 0, 4, 0, 4, 0, 4 };
        for (int k = 0; k < 3; k++) {
            uint16x8_t v = vreinterpretq_u16_u8(vqtbl3q_u8(s, ix[k]));
            r[k] = vreinterpretq_s16_u16(vandq_u16(vshlq_u16(v, sh), vdupq_n_u16(0xfff0)));
        }
    } else {                  /* 14 */
        for (int k = 0; k < 3; k++) {
            uint64x2_t q = vreinterpretq_u64_u8(vqtbl3q_u8(s, ix[k]));
            uint32x4_t l = vtrn1q_u32(vreinterpretq_u32_u64(vshrq_n_u64(q, 28)), vreinterpretq_u32_u64(q));
            uint16x8_t h = vtrn1q_u16(vreinterpretq_u16_u32(vshrq_n_u32(l, 14)), vreinterpretq_u16_u32(l));
            r[k] = vreinterpretq_s16_u16(vshlq_n_u16(h, 2));
        }
    }
    *a = r[0];
    *b = r[1];
    *c = r[2];
}

/* ---- BFP ---- */

static inline void bfp_c1(const int16_t *in, uint8_t *out, int w, const struct tabs *t)
{
    int16x8_t a = vld1q_s16(in), b = vld1q_s16(in + 8), c = vld1q_s16(in + 16);
    int16x8_t m = vminq_s16(vminq_s16(vclsq_s16(a), vclsq_s16(b)), vclsq_s16(c));
    /* -e = min(0, cls + w - 16) */
    int16x8_t ne = vminq_s16(vaddq_s16(vdupq_n_s16(vminvq_s16(m)), vdupq_n_s16((int16_t)(w - 16))),
                             vdupq_n_s16(0));
    vst1q_lane_u8(out, vreinterpretq_u8_s16(vnegq_s16(ne)), 0);
    pack_store(out + 1, vshlq_s16(a, ne), vshlq_s16(b, ne), vshlq_s16(c, ne), w, t);
}

/* Four PRBs per iteration, written phase by phase (loads, CLS, reductions,
 * shifts, packing) so the in-order A55 overlaps the four dependency chains. */
static inline __attribute__((always_inline)) void bfp_c_w(const int16_t *in, uint8_t *out, size_t n, int w)
{
    struct tabs t = load_tabs(w);
    size_t pb = (size_t)(1 + 3 * w), p = 0;
    const int16x8_t base = vdupq_n_s16((int16_t)(w - 16)), zero = vdupq_n_s16(0);
    for (; p + 4 <= n; p += 4) {
        int16x8_t a[4], b[4], c[4], m[4], ne[4];
        for (int i = 0; i < 4; i++) {
            a[i] = vld1q_s16(in + 24 * (p + i));
            b[i] = vld1q_s16(in + 24 * (p + i) + 8);
            c[i] = vld1q_s16(in + 24 * (p + i) + 16);
        }
        for (int i = 0; i < 4; i++)
            m[i] = vminq_s16(vminq_s16(vclsq_s16(a[i]), vclsq_s16(b[i])), vclsq_s16(c[i]));
        for (int i = 0; i < 4; i++)
            ne[i] = vminq_s16(vaddq_s16(vdupq_n_s16(vminvq_s16(m[i])), base), zero);
        for (int i = 0; i < 4; i++) {
            a[i] = vshlq_s16(a[i], ne[i]);
            b[i] = vshlq_s16(b[i], ne[i]);
            c[i] = vshlq_s16(c[i], ne[i]);
        }
        for (int i = 0; i < 4; i++)
            vst1q_lane_u8(out + pb * (p + i), vreinterpretq_u8_s16(vnegq_s16(ne[i])), 0);
        if (w == 9) {
            int16x8_t v[12] = { a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2], a[3], b[3], c[3] };
            pack9_12(out + pb * p + 1, v, pb);
        } else if (w == 12 || w == 14) {
            for (int i = 0; i < 4; i++) {      /* all lane merges first, then the TBLs */
                a[i] = w == 12 ? lane12(a[i]) : lane14(a[i]);
                b[i] = w == 12 ? lane12(b[i]) : lane14(b[i]);
                c[i] = w == 12 ? lane12(c[i]) : lane14(c[i]);
            }
            int o2 = w == 12 ? 20 : 26;
            for (int i = 0; i < 4; i++) {
                uint8_t *o = out + pb * (p + i) + 1;
                uint8x16x3_t x = u8x3(a[i], b[i], c[i]);
                vst1q_u8(o, vqtbl3q_u8(x, t.p0));
                vst1q_u8(o + 16, vqtbl3q_u8(x, t.p1));
                vst1q_u8(o + o2, vqtbl3q_u8(x, t.p2));
            }
        } else
            for (int i = 0; i < 4; i++)
                pack_store(out + pb * (p + i) + 1, a[i], b[i], c[i], w, &t);
    }
    for (; p < n; p++)
        bfp_c1(in + 24 * p, out + pb * p, w, &t);
}

int fh_bfp_c_neon(const int16_t *in, uint8_t *out, size_t n, int w)
{
    switch (w) {
    case 8: bfp_c_w(in, out, n, 8); return 1;
    case 9: bfp_c_w(in, out, n, 9); return 1;
    case 12: bfp_c_w(in, out, n, 12); return 1;
    case 14: bfp_c_w(in, out, n, 14); return 1;
    case 16: bfp_c_w(in, out, n, 16); return 1;
    default: return 0;
    }
}

static inline void bfp_d1(const uint8_t *in, int16_t *out, int w, const struct tabs *t, int safe)
{
    uint8_t tmp[64];
    const uint8_t *src = in + 1;
    if (!safe) {
        memset(tmp, 0, sizeof(tmp));
        memcpy(tmp, src, (size_t)(3 * w));
        src = tmp;
    }
    int16x8_t a, b, c;
    unpack_top(src, &a, &b, &c, w, t);
    int16x8_t sh = vdupq_n_s16((int16_t)((in[0] & 15) - (16 - w)));
    vst1q_s16(out, vshlq_s16(a, sh));
    vst1q_s16(out + 8, vshlq_s16(b, sh));
    vst1q_s16(out + 16, vshlq_s16(c, sh));
}

/* PRBs from index `safe_end` on have fewer than 48 readable bytes after
 * their udCompParam byte and go through a padded copy. */
static size_t safe_prbs(size_t n, size_t pb)
{
    size_t k = (48 + pb) / pb;      /* PRBs that must be followed by enough bytes */
    return n > k ? n - k : 0;
}

static inline __attribute__((always_inline)) void bfp_d_w(const uint8_t *in, int16_t *out, size_t n, int w)
{
    struct tabs t = load_tabs(w);
    size_t pb = (size_t)(1 + 3 * w), se = safe_prbs(n, pb), p = 0;
    for (; p + 2 <= se; p += 2) {
        bfp_d1(in + pb * p, out + 24 * p, w, &t, 1);
        bfp_d1(in + pb * (p + 1), out + 24 * (p + 1), w, &t, 1);
    }
    for (; p < n; p++)
        bfp_d1(in + pb * p, out + 24 * p, w, &t, p < se);
}

int fh_bfp_d_neon(const uint8_t *in, int16_t *out, size_t n, int w)
{
    switch (w) {
    case 8: bfp_d_w(in, out, n, 8); return 1;
    case 9: bfp_d_w(in, out, n, 9); return 1;
    case 12: bfp_d_w(in, out, n, 12); return 1;
    case 14: bfp_d_w(in, out, n, 14); return 1;
    case 16: bfp_d_w(in, out, n, 16); return 1;
    default: return 0;
    }
}

/* ---- mu-law ---- */

static inline void mulaw_c1(const int16_t *in, uint8_t *out, int w, const struct tabs *t)
{
    const int16x8_t r1 = vdupq_n_s16((int16_t)-(15 - w)), r2 = vdupq_n_s16((int16_t)-(16 - w)),
                    r3 = vdupq_n_s16((int16_t)-(17 - w));
    const uint16x8_t o2 = vdupq_n_u16((uint16_t)(1 << (w - 3))), o3 = vdupq_n_u16((uint16_t)(1 << (w - 2)));
    const uint16x8_t t1 = vdupq_n_u16(1 << 13), t2 = vdupq_n_u16(1 << 14);
    const uint16x8_t sat = vdupq_n_u16((uint16_t)((1 << (w - 1)) - 1));
    int16x8_t x[3] = { vld1q_s16(in), vld1q_s16(in + 8), vld1q_s16(in + 16) };
    uint16x8_t a[3];
    for (int k = 0; k < 3; k++)
        a[k] = vreinterpretq_u16_s16(vqabsq_s16(x[k]));
    /* compShift = min(w - 1, clz16(max) - 1), in the vector unit */
    uint16x8_t mx = vdupq_n_u16(vmaxvq_u16(vmaxq_u16(vmaxq_u16(a[0], a[1]), a[2])));
    int16x8_t vs = vminq_s16(vsubq_s16(vreinterpretq_s16_u16(vclzq_u16(mx)), vdupq_n_s16(1)),
                             vdupq_n_s16((int16_t)(w - 1)));
    vst1q_lane_u8(out, vreinterpretq_u8_s16(vs), 0);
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
    pack_store(out + 1, y[0], y[1], y[2], w, t);
}

/* Two PRBs per iteration, phase by phase (six registers in flight). */
static inline __attribute__((always_inline)) void mulaw_c_w(const int16_t *in, uint8_t *out, size_t n, int w)
{
    struct tabs t = load_tabs(w);
    size_t pb = (size_t)(1 + 3 * w), p = 0;
    const int16x8_t r1 = vdupq_n_s16((int16_t)-(15 - w));
    const uint16x8_t t1 = vdupq_n_u16(1 << 13), t2 = vdupq_n_u16(1 << 14);
    const uint16x8_t sat = vdupq_n_u16((uint16_t)((1 << (w - 1)) - 1));
    const int16x8_t one = vdupq_n_s16(1), cap = vdupq_n_s16((int16_t)(w - 1));
    const uint16x8_t no2 = vdupq_n_u16((uint16_t)-(1 << (w - 3)));
    for (; p + 2 <= n; p += 2) {
        int16x8_t x[6], y[6], vs[2];
        uint16x8_t a[6], v[6], c1[6], c2[6], c3[6];
        for (int i = 0; i < 6; i++)
            x[i] = vld1q_s16(in + 24 * p + 8 * i);
        for (int i = 0; i < 6; i++)
            a[i] = vreinterpretq_u16_s16(vqabsq_s16(x[i]));
        for (int k = 0; k < 2; k++) {
            uint16x8_t mx = vdupq_n_u16(vmaxvq_u16(vmaxq_u16(vmaxq_u16(a[3 * k], a[3 * k + 1]), a[3 * k + 2])));
            vs[k] = vminq_s16(vsubq_s16(vreinterpretq_s16_u16(vclzq_u16(mx)), one), cap);
            vst1q_lane_u8(out + pb * (p + k), vreinterpretq_u8_s16(vs[k]), 0);
        }
        for (int i = 0; i < 6; i++)
            v[i] = vshlq_u16(a[i], vs[i / 3]);
        /* segment s = -(v > 2^13) - (v > 2^14) in {0,-1,-2}: rounding shift
         * by r1 + s, offset -s * 2^(w-3) (the segment offsets 0, 2^(w-3),
         * 2^(w-2)) with one MLA */
        for (int i = 0; i < 6; i++) {
            c2[i] = vcgtq_u16(v[i], t1);
            c3[i] = vcgtq_u16(v[i], t2);
        }
        for (int i = 0; i < 6; i++)
            c2[i] = vaddq_u16(c2[i], c3[i]);
        for (int i = 0; i < 6; i++)
            c1[i] = vrshlq_u16(v[i], vaddq_s16(r1, vreinterpretq_s16_u16(c2[i])));
        for (int i = 0; i < 6; i++)
            c1[i] = vminq_u16(vmlaq_u16(c1[i], c2[i], no2), sat);
        for (int i = 0; i < 6; i++) {
            int16x8_t sg = vshrq_n_s16(x[i], 15);
            y[i] = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(c1[i]), sg), sg);
        }
        pack_store(out + pb * p + 1, y[0], y[1], y[2], w, &t);
        pack_store(out + pb * (p + 1) + 1, y[3], y[4], y[5], w, &t);
    }
    for (; p < n; p++)
        mulaw_c1(in + 24 * p, out + pb * p, w, &t);
}

int fh_mulaw_c_neon(const int16_t *in, uint8_t *out, size_t n, int w)
{
    switch (w) {
    case 8: mulaw_c_w(in, out, n, 8); return 1;
    case 9: mulaw_c_w(in, out, n, 9); return 1;
    case 12: mulaw_c_w(in, out, n, 12); return 1;
    case 14: mulaw_c_w(in, out, n, 14); return 1;
    default: return 0;
    }
}

static inline void mulaw_d1(const uint8_t *in, int16_t *out, int w, const struct tabs *t, int safe)
{
    uint8_t tmp[64];
    const uint8_t *src = in + 1;
    if (!safe) {
        memset(tmp, 0, sizeof(tmp));
        memcpy(tmp, src, (size_t)(3 * w));
        src = tmp;
    }
    const int16x8_t down = vdupq_n_s16((int16_t)-(16 - w));
    const int16x8_t l1 = vdupq_n_s16((int16_t)(15 - w)), l2 = vdupq_n_s16((int16_t)(16 - w)),
                    l3 = vdupq_n_s16((int16_t)(17 - w));
    const uint16x8_t sat = vdupq_n_u16((uint16_t)((1 << (w - 1)) - 1));
    const uint16x8_t t1 = vdupq_n_u16((uint16_t)(1 << (w - 2)));
    const uint16x8_t t2 = vdupq_n_u16((uint16_t)((1 << (w - 2)) + (1 << (w - 3))));
    const uint16x8_t k13 = vdupq_n_u16(1 << 13), k15 = vdupq_n_u16(1 << 15);
    int16x8_t tv[3];
    unpack_top(src, &tv[0], &tv[1], &tv[2], w, t);
    int16x8_t rs = vdupq_n_s16((int16_t)-(in[0] & 15));
    for (int k = 0; k < 3; k++) {
        int16x8_t c = vshlq_s16(tv[k], down);              /* sign-extended field */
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

static inline __attribute__((always_inline)) void mulaw_d_w(const uint8_t *in, int16_t *out, size_t n, int w)
{
    struct tabs t = load_tabs(w);
    size_t pb = (size_t)(1 + 3 * w), se = safe_prbs(n, pb), p = 0;
    for (; p + 2 <= se; p += 2) {
        mulaw_d1(in + pb * p, out + 24 * p, w, &t, 1);
        mulaw_d1(in + pb * (p + 1), out + 24 * (p + 1), w, &t, 1);
    }
    for (; p < n; p++)
        mulaw_d1(in + pb * p, out + 24 * p, w, &t, p < se);
}

int fh_mulaw_d_neon(const uint8_t *in, int16_t *out, size_t n, int w)
{
    switch (w) {
    case 8: mulaw_d_w(in, out, n, 8); return 1;
    case 9: mulaw_d_w(in, out, n, 9); return 1;
    case 12: mulaw_d_w(in, out, n, 12); return 1;
    case 14: mulaw_d_w(in, out, n, 14); return 1;
    default: return 0;
    }
}
#endif
