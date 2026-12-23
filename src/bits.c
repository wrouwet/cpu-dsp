/* Bit-per-byte <-> packed (MSB first). Input bits must be 0/1 on the SIMD
 * paths; the last partial byte is zero-padded.
 *
 * NEON pack: 128 bits per step, each byte shifted to its bit position, then
 * a 3-level pairwise-add tree (8 + 7 ops for 16 bytes). NEON unpack: TBL
 * broadcasts 2 bytes over 16 lanes, USHL moves bit 7-k of lane k to the
 * top, USHR #7 brings it down (3 ops per 16 bits). The 128-bit loops are
 * inline assembly ordered for the in-order Cortex-A55 (llvm-mca model:
 * pack 17, unpack 28 cycles per 128 bits; 33 and 36 as compiled).
 * SSE: shuffle + movemask / shuffle + compare. Scalar: one 64-bit multiply
 * per byte. */
#include <string.h>
#include "nr5g/nr5g.h"
#include "simd.h"

/* 8 bits (0/1 bytes, first at the lowest address) -> one MSB-first byte. */
static inline uint8_t pack8(const uint8_t *b)
{
    uint64_t v;
    memcpy(&v, b, 8);
    return (uint8_t)(((v & 0x0101010101010101ull) * 0x8040201008040201ull) >> 56);
}

static inline void unpack8(uint8_t byte, uint8_t *b)
{
    uint64_t v = (byte * 0x0101010101010101ull) & 0x0102040810204080ull;
    v = ((v + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
    memcpy(b, &v, 8);
}

void nr5g_pack(const uint8_t *bits, uint8_t *bytes, size_t nbits)
{
    size_t i = 0;
#if NR5G_NEON
    static const int8_t shv[16] = {7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0};
    int8x16_t sh = vld1q_s8(shv);
    size_t nb = nbits / 128;
    if (nb) {
        const uint8_t *p = bits;
        uint8_t *o = bytes;
        uint8x16_t s0 = vshlq_u8(vld1q_u8(p), sh), s1 = vshlq_u8(vld1q_u8(p + 16), sh);
        uint8x16_t s2 = vshlq_u8(vld1q_u8(p + 32), sh), s3 = vshlq_u8(vld1q_u8(p + 48), sh);
        uint8x16_t s4 = vshlq_u8(vld1q_u8(p + 64), sh), s5 = vshlq_u8(vld1q_u8(p + 80), sh);
        uint8x16_t s6 = vshlq_u8(vld1q_u8(p + 96), sh), s7 = vshlq_u8(vld1q_u8(p + 112), sh);
        if (nb > 1) {
            /* Store this block, load and shift the next: scheduled for the
             * in-order A55 (17 cycles per 128 bits under llvm-mca, 33 as
             * compiled from intrinsics). */
            uint64_t n = nb - 1;
            uint8x16_t a0, a1, a2, a3;
            __asm__("1:\n\t"
                "addp  %[a0].16b, %[s0].16b, %[s1].16b\n\t"
                "ldr   %q[s0], [%[p], #128]\n\t"
                "addp  %[a3].16b, %[s6].16b, %[s7].16b\n\t"
                "ldr   %q[s1], [%[p], #144]\n\t"
                "addp  %[a2].16b, %[s4].16b, %[s5].16b\n\t"
                "subs  %[n], %[n], #1\n\t"
                "addp  %[a1].16b, %[s2].16b, %[s3].16b\n\t"
                "ldr   %q[s7], [%[p], #240]\n\t"
                "ushl  %[s0].16b, %[s0].16b, %[sh].16b\n\t"
                "ldr   %q[s4], [%[p], #192]\n\t"
                "addp  %[a2].16b, %[a2].16b, %[a3].16b\n\t"
                "ldr   %q[s5], [%[p], #208]\n\t"
                "addp  %[a0].16b, %[a0].16b, %[a1].16b\n\t"
                "ldr   %q[s6], [%[p], #224]\n\t"
                "ushl  %[s7].16b, %[s7].16b, %[sh].16b\n\t"
                "ldr   %q[s2], [%[p], #160]\n\t"
                "ushl  %[s4].16b, %[s4].16b, %[sh].16b\n\t"
                "ushl  %[s6].16b, %[s6].16b, %[sh].16b\n\t"
                "addp  %[a0].16b, %[a0].16b, %[a2].16b\n\t"
                "ldr   %q[s3], [%[p], #176]\n\t"
                "ushl  %[s1].16b, %[s1].16b, %[sh].16b\n\t"
                "ushl  %[s5].16b, %[s5].16b, %[sh].16b\n\t"
                "add   %[p], %[p], #128\n\t"
                "ushl  %[s2].16b, %[s2].16b, %[sh].16b\n\t"
                "ushl  %[s3].16b, %[s3].16b, %[sh].16b\n\t"
                "str   %q[a0], [%[o]], #16\n\t"
                "b.ne  1b"
                : [s0] "+w"(s0), [s1] "+w"(s1), [s2] "+w"(s2), [s3] "+w"(s3), [s4] "+w"(s4),
                  [s5] "+w"(s5), [s6] "+w"(s6), [s7] "+w"(s7), [p] "+r"(p), [o] "+r"(o),
                  [n] "+r"(n), [a0] "=&w"(a0), [a1] "=&w"(a1), [a2] "=&w"(a2), [a3] "=&w"(a3)
                : [sh] "w"(sh)
                : "memory", "cc");
        }
        uint8x16_t a0 = vpaddq_u8(s0, s1), a1 = vpaddq_u8(s2, s3);
        uint8x16_t a2 = vpaddq_u8(s4, s5), a3 = vpaddq_u8(s6, s7);
        vst1q_u8(o, vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(a2, a3)));
        i = nb * 128;
    }
    for (; i + 16 <= nbits; i += 16) {
        uint8x16_t b = vshlq_u8(vld1q_u8(bits + i), sh);
        uint8x8_t s = vpadd_u8(vget_low_u8(b), vget_high_u8(b));
        s = vpadd_u8(s, s);
        s = vpadd_u8(s, s);
        vst1_lane_u16((uint16_t *)(bytes + i / 8), vreinterpret_u16_u8(s), 0);
    }
#elif NR5G_SSE
    /* Reverse each 8-byte group so movemask bit order is MSB first. */
#ifdef __AVX2__
    const __m256i r32 = _mm256_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                         7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    for (; i + 32 <= nbits; i += 32) {
        __m256i v = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i *)(bits + i)), 7);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_shuffle_epi8(v, r32));
        memcpy(bytes + i / 8, &m, 4);
    }
#endif
    const __m128i r16 = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    for (; i + 16 <= nbits; i += 16) {
        __m128i v = _mm_slli_epi16(_mm_loadu_si128((const __m128i *)(bits + i)), 7);
        uint16_t m = (uint16_t)_mm_movemask_epi8(_mm_shuffle_epi8(v, r16));
        memcpy(bytes + i / 8, &m, 2);
    }
#endif
    for (; i + 8 <= nbits; i += 8)
        bytes[i / 8] = pack8(bits + i);
    if (i < nbits) {
        uint8_t v = 0;
        for (int k = 0; i + k < nbits; k++)
            v |= (bits[i + k] & 1) << (7 - k);
        bytes[i / 8] = v;
    }
}

void nr5g_unpack(const uint8_t *bytes, uint8_t *bits, size_t nbits)
{
    size_t i = 0;
#if NR5G_NEON
    static const int8_t shv[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    int8x16_t sh = vld1q_s8(shv);
    uint8x16_t idx0 = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1)), two = vdupq_n_u8(2);
    uint8x16_t idx1 = vaddq_u8(idx0, two), idx2 = vaddq_u8(idx1, two), idx3 = vaddq_u8(idx2, two);
    uint8x16_t idx4 = vaddq_u8(idx3, two), idx5 = vaddq_u8(idx4, two), idx6 = vaddq_u8(idx5, two);
    uint8x16_t idx7 = vaddq_u8(idx6, two);
    size_t nb = nbits / 128;
    if (nb) {
        const uint8_t *p = bytes;
        uint8_t *o = bits;
        uint8x16_t x = vld1q_u8(p);
        if (nb > 1) {
            /* 128 bits per pass, next 16 bytes loaded in the shadow of the
             * stores (28 cycles under llvm-mca, 36 as compiled). */
            uint64_t n = nb - 1;
            uint8x16_t t0, t1, t2, t3, t4, t5, t6, t7;
            __asm__("1:\n\t"
                "tbl   %[t1].16b, {%[x].16b}, %[i1].16b\n\t"
                "tbl   %[t2].16b, {%[x].16b}, %[i2].16b\n\t"
                "tbl   %[t4].16b, {%[x].16b}, %[i4].16b\n\t"
                "tbl   %[t6].16b, {%[x].16b}, %[i6].16b\n\t"
                "tbl   %[t5].16b, {%[x].16b}, %[i5].16b\n\t"
                "tbl   %[t3].16b, {%[x].16b}, %[i3].16b\n\t"
                "tbl   %[t7].16b, {%[x].16b}, %[i7].16b\n\t"
                "tbl   %[t0].16b, {%[x].16b}, %[i0].16b\n\t"
                "ushl  %[t2].16b, %[t2].16b, %[sh].16b\n\t"
                "ushl  %[t1].16b, %[t1].16b, %[sh].16b\n\t"
                "ushl  %[t4].16b, %[t4].16b, %[sh].16b\n\t"
                "ushl  %[t7].16b, %[t7].16b, %[sh].16b\n\t"
                "ushl  %[t0].16b, %[t0].16b, %[sh].16b\n\t"
                "subs  %[n], %[n], #1\n\t"
                "ushr  %[t1].16b, %[t1].16b, #7\n\t"
                "add   %[p], %[p], #16\n\t"
                "ushl  %[t6].16b, %[t6].16b, %[sh].16b\n\t"
                "ushr  %[t0].16b, %[t0].16b, #7\n\t"
                "str   %q[t1], [%[o], #16]\n\t"
                "ushr  %[t4].16b, %[t4].16b, #7\n\t"
                "ushl  %[t3].16b, %[t3].16b, %[sh].16b\n\t"
                "ldr   %q[x], [%[p]]\n\t"
                "ushr  %[t6].16b, %[t6].16b, #7\n\t"
                "str   %q[t0], [%[o]]\n\t"
                "ushl  %[t5].16b, %[t5].16b, %[sh].16b\n\t"
                "ushr  %[t2].16b, %[t2].16b, #7\n\t"
                "ushr  %[t3].16b, %[t3].16b, #7\n\t"
                "str   %q[t4], [%[o], #64]\n\t"
                "ushr  %[t5].16b, %[t5].16b, #7\n\t"
                "str   %q[t6], [%[o], #96]\n\t"
                "ushr  %[t7].16b, %[t7].16b, #7\n\t"
                "str   %q[t3], [%[o], #48]\n\t"
                "str   %q[t2], [%[o], #32]\n\t"
                "str   %q[t5], [%[o], #80]\n\t"
                "str   %q[t7], [%[o], #112]\n\t"
                "add   %[o], %[o], #128\n\t"
                "b.ne  1b"
                : [x] "+w"(x), [p] "+r"(p), [o] "+r"(o), [n] "+r"(n), [t0] "=&w"(t0),
                  [t1] "=&w"(t1), [t2] "=&w"(t2), [t3] "=&w"(t3), [t4] "=&w"(t4),
                  [t5] "=&w"(t5), [t6] "=&w"(t6), [t7] "=&w"(t7)
                : [i0] "w"(idx0), [i1] "w"(idx1), [i2] "w"(idx2), [i3] "w"(idx3),
                  [i4] "w"(idx4), [i5] "w"(idx5), [i6] "w"(idx6), [i7] "w"(idx7), [sh] "w"(sh)
                : "memory", "cc");
        }
#define UNPACK16(j) vst1q_u8(o + 16 * j, vshrq_n_u8(vshlq_u8(vqtbl1q_u8(x, idx##j), sh), 7))
        UNPACK16(0); UNPACK16(1); UNPACK16(2); UNPACK16(3);
        UNPACK16(4); UNPACK16(5); UNPACK16(6); UNPACK16(7);
#undef UNPACK16
        i = nb * 128;
    }
#elif NR5G_SSE
    const __m128i w = _mm_setr_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
    const __m128i one = _mm_set1_epi8(1);
    for (; i + 128 <= nbits; i += 128) {
        __m128i x = _mm_loadu_si128((const __m128i *)(bytes + i / 8));
        __m128i idx = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        const __m128i two = _mm_set1_epi8(2);
        for (int j = 0; j < 8; j++, idx = _mm_add_epi8(idx, two)) {
            __m128i t = _mm_and_si128(_mm_shuffle_epi8(x, idx), w);
            t = _mm_and_si128(_mm_cmpeq_epi8(t, w), one);
            _mm_storeu_si128((__m128i *)(bits + i + 16 * j), t);
        }
    }
#endif
    for (; i + 8 <= nbits; i += 8)
        unpack8(bytes[i / 8], bits + i);
    for (; i < nbits; i++)
        bits[i] = (bytes[i / 8] >> (7 - (i & 7))) & 1;
}
