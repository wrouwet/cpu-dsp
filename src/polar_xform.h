/* Internal: polar transform u = x G_N on bytes holding 0/1, shared by the
 * encoder and the decoder (static inline: no exported symbols). */
#ifndef NR5G_POLAR_XFORM_H
#define NR5G_POLAR_XFORM_H
#include <stdint.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "simd.h"

#if NR5G_NEON
static inline __attribute__((always_inline)) void encode_chains(uint8_t *u, int q)
{
    for (int j = 0; j < 4; j++) {
        uint8x16_t x[16];
        for (int k = 0; k < q; k++)
            x[k] = vld1q_u8(u + 16 * (j + 4 * k));
#pragma GCC unroll 4
        for (int len = 1; len < q; len <<= 1)
#pragma GCC unroll 8
            for (int b = 0; b < q; b += 2 * len)
#pragma GCC unroll 8
                for (int k = b; k < b + len; k++)
                    x[k] = veorq_u8(x[k], x[k + len]);
        for (int k = 0; k < q; k++)
            vst1q_u8(u + 16 * (j + 4 * k), x[k]);
    }
}
#endif

/* u = x G_N (N >= 32, a power of two), bytes holding 0/1: butterflies of
 * 1, 2 and 4 bytes as shifts within 64-bit lanes, then whole lanes and
 * vectors. */
static inline void encode_bytes(uint8_t *u, int N)
{
#if NR5G_NEON
    /* Pass 1: 64-byte groups (within-vector stages, then vectors 1, 2
     * apart). Pass 2: the stages 4 vectors apart and more, on the vectors
     * j, j + 4, j + 8, ... held in registers. */
    const int nv = N / 16;
    const uint64x2_t m1 = vdupq_n_u64(0x00ff00ff00ff00ffull), m2 = vdupq_n_u64(0x0000ffff0000ffffull);
    const uint64x2_t m4 = vdupq_n_u64(0x00000000ffffffffull);
    for (int i = 0; i < nv; i += 2) {
        uint64x2_t x[4];
        int g = nv - i >= 4 ? 4 : 2;
        for (int k = 0; k < g; k++) {
            uint64x2_t v = vreinterpretq_u64_u8(vld1q_u8(u + 16 * (i + k)));
            v = veorq_u64(v, vandq_u64(vshrq_n_u64(v, 8), m1));
            v = veorq_u64(v, vandq_u64(vshrq_n_u64(v, 16), m2));
            v = veorq_u64(v, vandq_u64(vshrq_n_u64(v, 32), m4));
            x[k] = veorq_u64(v, vextq_u64(v, vdupq_n_u64(0), 1));
        }
        x[0] = veorq_u64(x[0], x[1]);
        if (g == 4) {
            x[2] = veorq_u64(x[2], x[3]);
            x[0] = veorq_u64(x[0], x[2]);
            x[1] = veorq_u64(x[1], x[3]);
        }
        for (int k = 0; k < g; k++)
            vst1q_u8(u + 16 * (i + k), vreinterpretq_u8_u64(x[k]));
        i += g - 2;
    }
    switch (nv) {                        /* 2..16 vectors per chain */
    case 8: encode_chains(u, 2); break;
    case 16: encode_chains(u, 4); break;
    case 32: encode_chains(u, 8); break;
    case 64: encode_chains(u, 16); break;
    }
#elif NR5G_SSE
    const int nv = N / 16;
    __m128i w[NR5G_POLAR_NMAX / 16];
    const __m128i m1 = _mm_set1_epi64x(0x00ff00ff00ff00ffll), m2 = _mm_set1_epi64x(0x0000ffff0000ffffll);
    const __m128i m4 = _mm_set1_epi64x(0x00000000ffffffffll);
    for (int i = 0; i < nv; i++) {
        __m128i x = _mm_loadu_si128((const __m128i *)(u + 16 * i));
        x = _mm_xor_si128(x, _mm_and_si128(_mm_srli_epi64(x, 8), m1));
        x = _mm_xor_si128(x, _mm_and_si128(_mm_srli_epi64(x, 16), m2));
        x = _mm_xor_si128(x, _mm_and_si128(_mm_srli_epi64(x, 32), m4));
        w[i] = _mm_xor_si128(x, _mm_srli_si128(x, 8));
    }
    for (int len = 1; len < nv; len <<= 1)
        for (int b = 0; b < nv; b += 2 * len)
            for (int j = b; j < b + len; j++)
                w[j] = _mm_xor_si128(w[j], w[j + len]);
    for (int i = 0; i < nv; i++)
        _mm_storeu_si128((__m128i *)(u + 16 * i), w[i]);
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t w[NR5G_POLAR_NMAX / 8];
    int nw = N / 8;
    memcpy(w, u, N);
    for (int i = 0; i < nw; i++) {
        uint64_t x = w[i];
        x ^= (x >> 8) & 0x00ff00ff00ff00ffull;
        x ^= (x >> 16) & 0x0000ffff0000ffffull;
        x ^= (x >> 32) & 0x00000000ffffffffull;
        w[i] = x;
    }
    for (int len = 1; len < nw; len <<= 1)
        for (int b = 0; b < nw; b += 2 * len)
            for (int j = b; j < b + len; j++)
                w[j] ^= w[j + len];
    memcpy(u, w, N);
#else
    for (int len = 1; len < N; len <<= 1)
        for (int b = 0; b < N; b += 2 * len)
            for (int j = b; j < b + len; j++)
                u[j] ^= u[j + len];
#endif
}

#endif
