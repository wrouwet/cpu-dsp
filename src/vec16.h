/* Internal: 16 x int8 vector ops shared by the NEON and SSE4.1 kernels.
 * Semantics follow NEON; the x86 mappings are exact (bit-exact kernels). */
#ifndef NR5G_VEC16_H
#define NR5G_VEC16_H
#include <stdint.h>
#include "simd.h"

#if NR5G_NEON
typedef int8x16_t v16;
#define v_ld(p)        vld1q_s8((const int8_t *)(p))
#define v_st(p, x)     vst1q_s8((int8_t *)(p), x)
#define v_dup(n)       vdupq_n_s8(n)
#define v_qsub(a, b)   vqsubq_s8(a, b)
#define v_qadd(a, b)   vqaddq_s8(a, b)
#define v_sub(a, b)    vsubq_s8(a, b)
#define v_qabs(a)      vqabsq_s8(a)
#define v_mag(a)       vqabsq_s8(a)                                   /* |a| in 0..128 */
#define v_magfix(m)    (m)                                            /* min(m, 127) */
#define v_umin(a, b)   vreinterpretq_s8_u8(vminq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)))
#define v_umax(a, b)   vreinterpretq_s8_u8(vmaxq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)))
#define v_min(a, b)    vminq_s8(a, b)
#define v_max(a, b)    vmaxq_s8(a, b)
#define v_xor(a, b)    veorq_s8(a, b)
#define v_and(a, b)    vandq_s8(a, b)
#define v_or(a, b)     vorrq_s8(a, b)
#define v_uqsub(a, b)  vreinterpretq_s8_u8(vqsubq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)))
#define v_sel(m, a, b) vbslq_s8(vreinterpretq_u8_s8(m), a, b)          /* m ? a : b */
#define v_eq(a, b)     vreinterpretq_s8_u8(vceqq_s8(a, b))
#define v_signmask(a)  vshrq_n_s8(a, 7)
static inline v16 v_cneg(v16 a, v16 s)          /* s < 0 ? -a : a  (a != -128) */
{
    v16 m = vshrq_n_s8(s, 7);
    return vsubq_s8(veorq_s8(a, m), m);
}
#define v_anyneg(a)    (vminvq_s8(a) < 0)
#define v_hard(a)      vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(a), 7))
#define v_opaque(a)    __asm__("" : "+w"(a))                     /* hide from CSE */
#define v_tbl(a, idx)  vqtbl1q_s8(a, vreinterpretq_u8_s8(idx))             /* a[idx[i]], idx < 16 */
static inline v16 v_lanes_below(int n)
{
    static const int8_t iota[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    return vreinterpretq_s8_u8(vcltq_s8(vld1q_s8(iota), vdupq_n_s8(n)));
}
#elif NR5G_SSE
typedef __m128i v16;
#define v_ld(p)        _mm_loadu_si128((const __m128i *)(p))
#define v_st(p, x)     _mm_storeu_si128((__m128i *)(p), x)
#define v_dup(n)       _mm_set1_epi8(n)
#define v_qsub(a, b)   _mm_subs_epi8(a, b)
#define v_qadd(a, b)   _mm_adds_epi8(a, b)
#define v_sub(a, b)    _mm_sub_epi8(a, b)
#define v_qabs(a)      _mm_min_epu8(_mm_abs_epi8(a), _mm_set1_epi8(127))
#define v_mag(a)       _mm_abs_epi8(a)
#define v_magfix(m)    _mm_min_epu8(m, _mm_set1_epi8(127))
#define v_umin(a, b)   _mm_min_epu8(a, b)
#define v_umax(a, b)   _mm_max_epu8(a, b)
#define v_min(a, b)    _mm_min_epi8(a, b)
#define v_max(a, b)    _mm_max_epi8(a, b)
#define v_xor(a, b)    _mm_xor_si128(a, b)
#define v_and(a, b)    _mm_and_si128(a, b)
#define v_or(a, b)     _mm_or_si128(a, b)
#define v_uqsub(a, b)  _mm_subs_epu8(a, b)
#define v_sel(m, a, b) _mm_blendv_epi8(b, a, m)
#define v_eq(a, b)     _mm_cmpeq_epi8(a, b)
#define v_signmask(a)  _mm_cmpgt_epi8(_mm_setzero_si128(), a)
#define v_cneg(a, s)   _mm_sign_epi8(a, _mm_or_si128(s, _mm_set1_epi8(1)))
#define v_anyneg(a)    (_mm_movemask_epi8(a) != 0)
#define v_hard(a)      _mm_and_si128(_mm_cmpgt_epi8(_mm_setzero_si128(), a), _mm_set1_epi8(1))
#define v_opaque(a)    __asm__("" : "+x"(a))
#define v_tbl(a, idx)  _mm_shuffle_epi8(a, idx)
static inline v16 v_lanes_below(int n)
{
    return _mm_cmpgt_epi8(_mm_set1_epi8(n),
                          _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
}
#endif
#endif
