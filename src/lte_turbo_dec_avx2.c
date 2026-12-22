/* 16-lane AVX2 instance of the LTE turbo SISO kernel. Built with -mavx2. */
#include <immintrin.h>
#include "lte_turbo_int.h"

#define TW 16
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
void lte_siso_v16(const int16_t *A, const int16_t *B, int M, int16_t *ai, int16_t *bi,
                  int16_t *al, int16_t *Le) { siso_v16_impl(A, B, M, ai, bi, al, Le); }
