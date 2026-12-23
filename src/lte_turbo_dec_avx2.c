/* AVX2 instances of the LTE turbo SISO kernel: int16 x 16 windows and
 * int8 x 32 windows. Built with -mavx2. */
#include <immintrin.h>
#include "lte_turbo_int.h"

#define TW 16
#define TT int16_t
#define T_MINV -32767
#define T_LE LTE_LE_MAX
#define TNORM 8
#define T_NARROW 0
#define tv __m256i
#define t_ld(p) _mm256_loadu_si256((const __m256i *)(p))
#define t_st(p, a) _mm256_storeu_si256((__m256i *)(p), a)
#define t_dup _mm256_set1_epi16
#define t_qadd _mm256_adds_epi16
#define t_qsub _mm256_subs_epi16
#define t_max _mm256_max_epi16
#define t_min _mm256_min_epi16
#define t_sra1(a) _mm256_srai_epi16(a, 1)
#define t_sra2(a) _mm256_srai_epi16(a, 2)
#define TN(x) x##_v16_impl
#include "lte_turbo_kernel.inc"
void lte_siso_v16(const int16_t *L, const int16_t *La, const int16_t *B, int M, int16_t *ai,
                  int16_t *bi, int16_t *al, int16_t *Le) { siso_v16_impl(L, La, B, M, ai, bi, al, Le); }
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#undef TN

/* int8 arithmetic shift right via 16-bit shifts of high and low bytes. */
static inline __m256i avx_sra8(__m256i a, int n)
{
    __m256i hi = _mm256_srai_epi16(a, n);
    __m256i lo = _mm256_srai_epi16(_mm256_slli_epi16(a, 8), n);
    return _mm256_blendv_epi8(_mm256_srli_epi16(lo, 8), hi, _mm256_set1_epi16((short)0xff00));
}
#define TW 32
#define TT int8_t
#define T_MINV -127
#define T_LE LTE_LE8_MAX
#define TNORM 1
#define T_NARROW 1
#define t_dup _mm256_set1_epi8
#define t_qadd _mm256_adds_epi8
#define t_qsub _mm256_subs_epi8
#define t_max _mm256_max_epi8
#define t_min _mm256_min_epi8
#define t_sra1(a) avx_sra8(a, 1)
#define t_sra2(a) avx_sra8(a, 2)
#define TN(x) x##_v8x32_impl
#include "lte_turbo_kernel.inc"
void lte_siso8_v32(const int8_t *L, const int8_t *La, const int8_t *B, int M, int8_t *ai,
                   int8_t *bi, int8_t *al, int8_t *Le) { siso_v8x32_impl(L, La, B, M, ai, bi, al, Le); }

/* 32-byte shuffle across both 128-bit halves: pick from the low or high
 * half by bit 4 of the index. */
void lte_rowperm_32(void *dst, const void *src, const uint8_t *idx, int bytes)
{
    (void)bytes;
    __m256i v = _mm256_loadu_si256(src), i = _mm256_loadu_si256((const __m256i *)idx);
    __m256i lo = _mm256_permute2x128_si256(v, v, 0x00), hi = _mm256_permute2x128_si256(v, v, 0x11);
    __m256i sel = _mm256_slli_epi16(i, 3);              /* bit 4 -> bit 7 */
    _mm256_storeu_si256(dst, _mm256_blendv_epi8(_mm256_shuffle_epi8(lo, i), _mm256_shuffle_epi8(hi, i), sel));
}
