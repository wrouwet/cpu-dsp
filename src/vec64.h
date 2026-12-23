/* Internal: 64 x int8 AVX-512BW vector ops, same names and semantics as
 * vec16.h. Lane masks are kept as byte vectors (all ones / zero) so the
 * kernel template is unchanged; select is one ternary-logic op. */
#ifndef NR5G_VEC64_H
#define NR5G_VEC64_H
#include <stdint.h>
#include <immintrin.h>
typedef __m512i v64;
#define v_ld(p)        _mm512_loadu_si512((const void *)(p))
#define v_st(p, x)     _mm512_storeu_si512((void *)(p), x)
#define v_dup(n)       _mm512_set1_epi8(n)
#define v_qsub(a, b)   _mm512_subs_epi8(a, b)
#define v_qadd(a, b)   _mm512_adds_epi8(a, b)
#define v_sub(a, b)    _mm512_sub_epi8(a, b)
#define v_qabs(a)      _mm512_min_epu8(_mm512_abs_epi8(a), _mm512_set1_epi8(127))
#define v_mag(a)       _mm512_abs_epi8(a)
#define v_magfix(m)    _mm512_min_epu8(m, _mm512_set1_epi8(127))
#define v_umin(a, b)   _mm512_min_epu8(a, b)
#define v_umax(a, b)   _mm512_max_epu8(a, b)
#define v_min(a, b)    _mm512_min_epi8(a, b)
#define v_max(a, b)    _mm512_max_epi8(a, b)
#define v_xor(a, b)    _mm512_xor_si512(a, b)
#define v_and(a, b)    _mm512_and_si512(a, b)
#define v_or(a, b)     _mm512_or_si512(a, b)
#define v_uqsub(a, b)  _mm512_subs_epu8(a, b)
#define v_sel(m, a, b) _mm512_ternarylogic_epi32(m, a, b, 0xca)        /* m ? a : b */
#define v_eq(a, b)     _mm512_movm_epi8(_mm512_cmpeq_epi8_mask(a, b))
#define v_signmask(a)  _mm512_movm_epi8(_mm512_movepi8_mask(a))
#define v_cneg(a, s)   _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(s), _mm512_setzero_si512(), a)
#define v_anyneg(a)    (_mm512_movepi8_mask(a) != 0)
#define v_opaque(a)    __asm__("" : "+v"(a))
#define v_hard(a)      _mm512_maskz_mov_epi8(_mm512_movepi8_mask(a), _mm512_set1_epi8(1))
static inline v64 v_lanes_below(int n)
{
    return _mm512_movm_epi8(n >= 64 ? ~0ull : (1ull << n) - 1);
}
#endif
