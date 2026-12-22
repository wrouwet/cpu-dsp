/* Internal: SIMD availability (NEON on Arm, SSE4.1 on x86). Every SIMD
 * kernel has a scalar twin that is bit-exact and serves as test reference. */
#ifndef NR5G_SIMD_H
#define NR5G_SIMD_H
#if defined(__ARM_NEON) && !defined(NR5G_NO_SIMD)
#include <arm_neon.h>
#define NR5G_NEON 1
#else
#define NR5G_NEON 0
#endif
#if !NR5G_NEON && defined(__SSE4_1__) && !defined(NR5G_NO_SIMD)
#include <immintrin.h>
#define NR5G_SSE 1
#else
#define NR5G_SSE 0
#endif
#define NR5G_SIMD (NR5G_NEON || NR5G_SSE)
#define NR5G_ALIGN(n) __attribute__((aligned(n)))
#endif
