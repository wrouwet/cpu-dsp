#include "nr5g/nr5g.h"
#include "simd.h"

void nr5g_pack(const uint8_t *bits, uint8_t *bytes, size_t nbits)
{
    size_t i = 0;
#if NR5G_NEON
    static const uint8_t w[16] = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
    uint8x16_t vw = vld1q_u8(w);
    for (; i + 16 <= nbits; i += 16) {
        uint8x16_t b = vmulq_u8(vld1q_u8(bits + i), vw);
        uint8x8_t s = vpadd_u8(vget_low_u8(b), vget_high_u8(b));
        s = vpadd_u8(s, s);
        s = vpadd_u8(s, s);
        vst1_lane_u16((uint16_t *)(bytes + i / 8), vreinterpret_u16_u8(s), 0);
    }
#endif
    for (; i < nbits; i += 8) {
        uint8_t v = 0;
        for (int k = 0; k < 8; k++)
            v |= (i + k < nbits ? bits[i + k] & 1 : 0) << (7 - k);
        bytes[i / 8] = v;
    }
}

void nr5g_unpack(const uint8_t *bytes, uint8_t *bits, size_t nbits)
{
    for (size_t i = 0; i < nbits; i++)
        bits[i] = (bytes[i / 8] >> (7 - (i & 7))) & 1;
}
