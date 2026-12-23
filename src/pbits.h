/* Internal: packed-bit vector helpers (bits MSB first, 8 per byte) shared
 * by the LDPC encoders (5G and DVB). pwin(p, k) is the 128-bit window that
 * starts r = shift bits into byte p[0]: byte j = p[j] << r | p[j + 1] >> (8 - r). */
#ifndef NR5G_PBITS_H
#define NR5G_PBITS_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "simd.h"

#if NR5G_NEON
typedef uint8x16_t pvec;
#define PV_ZERO vdupq_n_u8(0)
#define pv_xor veorq_u8
#define pv_ld vld1q_u8
#define pv_st vst1q_u8
struct pshift { int8x16_t l, r; };
static inline struct pshift pshift_of(int r)
{
    return (struct pshift){vdupq_n_s8((int8_t)r), vdupq_n_s8((int8_t)(r - 8))};
}
static inline pvec pwin(const uint8_t *p, struct pshift k)
{
    return vorrq_u8(vshlq_u8(vld1q_u8(p), k.l), vshlq_u8(vld1q_u8(p + 1), k.r));
}
#elif NR5G_SSE
typedef __m128i pvec;
#define PV_ZERO _mm_setzero_si128()
#define pv_xor _mm_xor_si128
#define pv_ld(p) _mm_loadu_si128((const __m128i *)(p))
#define pv_st(p, v) _mm_storeu_si128((__m128i *)(p), v)
struct pshift { __m128i cl, cr, ml, mr; };
static inline struct pshift pshift_of(int r)
{
    return (struct pshift){_mm_cvtsi32_si128(r), _mm_cvtsi32_si128(8 - r),
                           _mm_set1_epi8((char)(0xff << r)), _mm_set1_epi8((char)(0xff >> (8 - r)))};
}
static inline pvec pwin(const uint8_t *p, struct pshift k)
{
    return _mm_or_si128(_mm_and_si128(_mm_sll_epi16(pv_ld(p), k.cl), k.ml),
                        _mm_and_si128(_mm_srl_epi16(pv_ld(p + 1), k.cr), k.mr));
}
#endif

/* Hide a pointer's provenance from the compiler so that loads off different
 * bases are not merged into ldp q (6 load cycles on Cortex-A55 against 2
 * for two ldr q). */
static inline const uint8_t *pv_base(const uint8_t *p)
{
#if NR5G_NEON
    __asm__("" : "+r"(p));
#endif
    return p;
}

#if NR5G_NEON && defined(__aarch64__)
#define PV_EDGES_A55 1
/* src/enc_a55.S (tools/gen_enc_a55.py) */
void pack_a55(const uint8_t *in, long nblk, uint8_t *out);
void pack_a55_copy(const uint8_t *in, long nblk, uint8_t *out, uint8_t *cp);
void unpack_a55(const uint8_t *in, long nblk, uint8_t *out);
void enc_a55_nv1(const uint8_t *ext, const uint32_t *e, long n, uint8_t *out, const int8_t *sh);
void enc_a55_nv2(const uint8_t *ext, const uint32_t *e, long n, uint8_t *out, const int8_t *sh);
void enc_a55_nv3(const uint8_t *ext, const uint32_t *e, long n, uint8_t *out, const int8_t *sh);
static const int8_t pv_shtab[8][2][16] NR5G_ALIGN(16) = {
#define PV_SH(r) {{r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r},                                 \
                  {r - 8, r - 8, r - 8, r - 8, r - 8, r - 8, r - 8, r - 8,                         \
                   r - 8, r - 8, r - 8, r - 8, r - 8, r - 8, r - 8, r - 8}}
    PV_SH(0), PV_SH(1), PV_SH(2), PV_SH(3), PV_SH(4), PV_SH(5), PV_SH(6), PV_SH(7)
#undef PV_SH
};
#endif

/* 8n bits, one per byte (0/1) -> n bytes MSB first; also copies the bits to
 * cp (cp may be NULL). */
static inline void pack_bits(const uint8_t *in, size_t n, uint8_t *out, uint8_t *cp)
{
    size_t i = 0;
#if PV_EDGES_A55
    if (n >= 16) {
        if (cp)
            pack_a55_copy(in, (long)(n / 16), out, cp);
        else
            pack_a55(in, (long)(n / 16), out);
        i = n & ~(size_t)15;
    }
#elif NR5G_NEON
    static const int8_t shv[16] = {7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0};
    const int8x16_t sh = vld1q_s8(shv);
    for (; i + 16 <= n; i += 16) {
        const uint8_t *p = in + 8 * i;
        uint8x16_t v[8];
        for (int k = 0; k < 8; k++)
            v[k] = vld1q_u8(pv_base(p + 16 * k));          /* ldr q, not ldp q */
        if (cp)
            for (int k = 0; k < 8; k++)
                vst1q_u8(cp + 8 * i + 16 * k, v[k]);
        for (int k = 0; k < 8; k++)
            v[k] = vshlq_u8(v[k], sh);
        uint8x16_t b0 = vpaddq_u8(v[0], v[1]), b1 = vpaddq_u8(v[2], v[3]);
        uint8x16_t b2 = vpaddq_u8(v[4], v[5]), b3 = vpaddq_u8(v[6], v[7]);
        vst1q_u8(out + i, vpaddq_u8(vpaddq_u8(b0, b1), vpaddq_u8(b2, b3)));
    }
#elif NR5G_SSE
    const __m128i rev = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        for (int k = 0; k < 4; k++) {
            __m128i v = _mm_loadu_si128((const __m128i *)(in + 8 * i + 16 * k));
            if (cp)
                _mm_storeu_si128((__m128i *)(cp + 8 * i + 16 * k), v);
            v = _mm_slli_epi16(_mm_shuffle_epi8(v, rev), 7);
            w |= (uint64_t)(uint16_t)_mm_movemask_epi8(v) << 16 * k;
        }
        memcpy(out + i, &w, 8);
    }
#endif
    for (; i < n; i++) {
        uint64_t w;
        memcpy(&w, in + 8 * i, 8);
        if (cp)
            memcpy(cp + 8 * i, &w, 8);
        out[i] = (uint8_t)((w * 0x8040201008040201ull) >> 56);
    }
}

/* n bits MSB first -> n bytes (0/1). */
static inline void unpack_bits(const uint8_t *in, size_t n, uint8_t *out)
{
    size_t i = 0;
#if PV_EDGES_A55
    if (n >= 128) {
        unpack_a55(in, (long)(n / 128), out);
        i = n & ~(size_t)127;
    }
#endif
#if NR5G_NEON
    static const uint8_t rep[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t bit[16] = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
    const uint8x16_t r0 = vld1q_u8(rep), m = vld1q_u8(bit), two = vdupq_n_u8(2);
    for (; i + 128 <= n; i += 128) {
        uint8x16_t s = vld1q_u8(in + i / 8), r = r0;
        for (int k = 0; k < 8; k++) {
            vst1q_u8(out + i + 16 * k, vshrq_n_u8(vtstq_u8(vqtbl1q_u8(s, r), m), 7));
            r = vaddq_u8(r, two);
        }
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16_t s = vreinterpretq_u8_u16(vdupq_n_u16((uint16_t)(in[i / 8] | in[i / 8 + 1] << 8)));
        vst1q_u8(out + i, vshrq_n_u8(vtstq_u8(vqtbl1q_u8(s, r0), m), 7));
    }
#elif NR5G_SSE
    const __m128i r0 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i m = _mm_setr_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
    const __m128i one = _mm_set1_epi8(1);
    for (; i + 16 <= n; i += 16) {
        __m128i s = _mm_cvtsi32_si128(in[i / 8] | in[i / 8 + 1] << 8);
        __m128i b = _mm_and_si128(_mm_shuffle_epi8(s, r0), m);
        _mm_storeu_si128((__m128i *)(out + i), _mm_and_si128(_mm_cmpeq_epi8(b, m), one));
    }
#endif
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    for (; i + 8 <= n; i += 8) {                /* 8 bits -> 8 bytes by a multiply spread */
        uint64_t w = ((in[i / 8] * 0x8040201008040201ull) >> 7) & 0x0101010101010101ull;
        memcpy(out + i, &w, 8);
    }
#endif
    for (; i < n; i++)
        out[i] = in[i >> 3] >> (7 - (i & 7)) & 1;
}

/* Circulant accumulation with a running sum (see tools/gen_enc_a55.py):
 * for the n >= 1 edges e[i] = rowoff << 18 | off << 3 | r, A ^= the nv x 16
 * byte window of ext + off shifted left by r bits, then out + rowoff = A.
 * Edges come in row order; a row's slot ends up holding the XOR of all rows
 * up to it. e[n] and e[n + 1] must be readable. */

static inline void pv_edges(const uint8_t *ext, const uint32_t *e, long n, uint8_t *out, int nv)
{
#if PV_EDGES_A55
    switch (nv) {
    case 1: enc_a55_nv1(ext, e, n, out, &pv_shtab[0][0][0]); return;
    case 2: enc_a55_nv2(ext, e, n, out, &pv_shtab[0][0][0]); return;
    default: enc_a55_nv3(ext, e, n, out, &pv_shtab[0][0][0]); return;
    }
#elif NR5G_SIMD
    pvec a0 = PV_ZERO, a1 = PV_ZERO, a2 = PV_ZERO;
    for (long i = 0; i < n; i++) {
        uint32_t x = e[i];
        const uint8_t *w = ext + (x >> 3 & 0x7fff);
        uint8_t *o = out + (x >> 18);
        struct pshift k = pshift_of(x & 7);
        a0 = pv_xor(a0, pwin(w, k));
        pv_st(o, a0);
        if (nv > 1) {
            a1 = pv_xor(a1, pwin(w + 16, k));
            pv_st(o + 16, a1);
        }
        if (nv > 2) {
            a2 = pv_xor(a2, pwin(w + 32, k));
            pv_st(o + 32, a2);
        }
    }
#else
    uint8_t a[48] = {0};
    for (long i = 0; i < n; i++) {
        uint32_t x = e[i];
        const uint8_t *w = ext + (x >> 3 & 0x7fff);
        int r = x & 7;
        for (int j = 0; j < 16 * nv; j++)
            a[j] ^= (uint8_t)(w[j] << r | w[j + 1] >> (8 - r));
        memcpy(out + (x >> 18), a, 16 * nv);
    }
#endif
}


#endif
