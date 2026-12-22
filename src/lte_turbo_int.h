/* Internal: LTE turbo decoder kernels. */
#ifndef LTE_TURBO_INT_H
#define LTE_TURBO_INT_H
#include <stdint.h>

#define LTE_LE_MAX 2047                  /* extrinsic clamp */
#define LTE_MINF (-8192)                 /* "minus infinity" state metric */

typedef void (*lte_siso_fn)(const int16_t *A, const int16_t *B, int M, int16_t *ainit,
                            int16_t *binit, int16_t *alpha, int16_t *Le);
void lte_siso_v8(const int16_t *, const int16_t *, int, int16_t *, int16_t *, int16_t *, int16_t *);
void lte_siso_ref8(const int16_t *, const int16_t *, int, int16_t *, int16_t *, int16_t *, int16_t *);
void lte_siso_ref16(const int16_t *, const int16_t *, int, int16_t *, int16_t *, int16_t *, int16_t *);
void lte_siso_v16(const int16_t *, const int16_t *, int, int16_t *, int16_t *, int16_t *, int16_t *);
/* Test hook, flags: LTE_MODE_REF = scalar reference kernels, LTE_MODE_W8 =
 * at most 8 windows. 0 = fastest available. */
#define LTE_MODE_REF 1
#define LTE_MODE_W8 2
extern int lte_turbo_mode;
#endif
