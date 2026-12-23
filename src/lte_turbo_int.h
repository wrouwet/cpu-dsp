/* Internal: LTE turbo decoder kernels. */
#ifndef LTE_TURBO_INT_H
#define LTE_TURBO_INT_H
#include <stdint.h>

#define LTE_LE_MAX 2047                  /* extrinsic clamp, int16 */
#define LTE_MINF (-8192)                 /* "minus infinity" state metric, int16 */
#define LTE_LE8_MAX 63                   /* extrinsic clamp, int8 */
#define LTE_MINF8 (-64)                  /* "minus infinity" state metric, int8 */

/* AVX2 instances (lte_turbo_dec_avx2.c): int16 x 16 windows, int8 x 32. */
void lte_siso_v16(const int16_t *, const int16_t *, const int16_t *, int, int16_t *, int16_t *,
                  int16_t *, int16_t *);
void lte_siso8_v32(const int8_t *, const int8_t *, const int8_t *, int, int8_t *, int8_t *, int8_t *,
                   int8_t *);
/* 32-byte row shuffle (AVX2): dst[b] = src[idx[b]]. */
void lte_rowperm_32(void *dst, const void *src, const uint8_t *idx, int bytes);
/* Test hook, flags: LTE_MODE_REF = scalar reference kernels, LTE_MODE_W8 =
 * at most 8 windows. 0 = fastest available. */
#define LTE_MODE_REF 1
#define LTE_MODE_W8 2
extern int lte_turbo_mode;
#endif
