/* Internal: packed-bit vector helpers (bits MSB first, 8 per byte) shared
 * by the LDPC encoders (5G and DVB). pwin(p, k) is the 128-bit window that
 * starts r = shift bits into byte p[0]: byte j = p[j] << r | p[j + 1] >> (8 - r). */
#ifndef NR5G_PBITS_H
#define NR5G_PBITS_H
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

#endif
