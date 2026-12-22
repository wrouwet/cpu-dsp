/* Internal: NEON availability. Every NEON kernel has a scalar twin that is
 * bit-exact, used on non-Arm hosts and as the test reference. */
#ifndef NR5G_SIMD_H
#define NR5G_SIMD_H
#if defined(__ARM_NEON) && !defined(NR5G_NO_NEON)
#include <arm_neon.h>
#define NR5G_NEON 1
#else
#define NR5G_NEON 0
#endif
#define NR5G_ALIGN(n) __attribute__((aligned(n)))
#endif
