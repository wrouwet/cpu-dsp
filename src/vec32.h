/* Internal: 32 x int8 AVX2 vector ops, same names and semantics as vec16.h. */
#ifndef NR5G_VEC32_H
#define NR5G_VEC32_H
#include <stdint.h>
#include <immintrin.h>
typedef __m256i v32;
#define v_ld(p)        _mm256_loadu_si256((const __m256i *)(p))
#define v_st(p, x)     _mm256_storeu_si256((__m256i *)(p), x)
#define v_dup(n)       _mm256_set1_epi8(n)
#define v_qsub(a, b)   _mm256_subs_epi8(a, b)
#define v_qadd(a, b)   _mm256_adds_epi8(a, b)
#define v_sub(a, b)    _mm256_sub_epi8(a, b)
#define v_qabs(a)      _mm256_min_epu8(_mm256_abs_epi8(a), _mm256_set1_epi8(127))
#define v_mag(a)       _mm256_abs_epi8(a)
#define v_magfix(m)    _mm256_min_epu8(m, _mm256_set1_epi8(127))
#define v_umin(a, b)   _mm256_min_epu8(a, b)
#define v_umax(a, b)   _mm256_max_epu8(a, b)
#define v_min(a, b)    _mm256_min_epi8(a, b)
#define v_max(a, b)    _mm256_max_epi8(a, b)
#define v_xor(a, b)    _mm256_xor_si256(a, b)
#define v_and(a, b)    _mm256_and_si256(a, b)
#define v_or(a, b)     _mm256_or_si256(a, b)
#define v_uqsub(a, b)  _mm256_subs_epu8(a, b)
#define v_sel(m, a, b) _mm256_blendv_epi8(b, a, m)
#define v_eq(a, b)     _mm256_cmpeq_epi8(a, b)
#define v_signmask(a)  _mm256_cmpgt_epi8(_mm256_setzero_si256(), a)
#define v_cneg(a, s)   _mm256_sign_epi8(a, _mm256_or_si256(s, _mm256_set1_epi8(1)))
#define v_anyneg(a)    (_mm256_movemask_epi8(a) != 0)
#define v_opaque(a)    __asm__("" : "+x"(a))
#define v_hard(a)      _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_setzero_si256(), a), _mm256_set1_epi8(1))
static inline v32 v_lanes_below(int n)
{
    return _mm256_cmpgt_epi8(_mm256_set1_epi8(n),
                             _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                              16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                              29, 30, 31));
}
#endif
