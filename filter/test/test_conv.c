/* Format conversions: bit-exact against straightforward references,
 * including rounding ties, saturation, NaN and every 12-bit code. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/filter.h"
#include "ref.h"

#define N 1037   /* odd, not a multiple of any vector width */

static long rne(double v) { return lrint(v); }   /* default mode: ties to even */
static long clampl(long v, long lo, long hi) { return v < lo ? lo : v > hi ? hi : v; }

static float special(void)
{
    static const float sp[] = { 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, 32767.5f, 32766.5f, -32768.5f,
                                -32769.f, 40000.f, -1e30f, 1e30f, 127.5f, 128.5f, -128.5f, -129.f };
    return sp[rnd() % (sizeof sp / sizeof *sp)];
}

int main(void)
{
    float *f = malloc(8 * N), *g = malloc(8 * N);
    int16_t *s = malloc(4 * 2048), *t = malloc(4 * 2048);
    int8_t *b = malloc(2 * N), *c = malloc(2 * N);
    uint8_t *p = malloc(3 * 2048 + 16);
    int bad = 0;
    for (int it = 0; it < 20; it++) {
        float scale = it < 10 ? 1.0f : (float)(urand() * 3);
        for (int i = 0; i < 2 * N; i++)
            f[i] = (rnd() % 4 == 0) ? special() : (float)(grand() * 20000);
        f[5] = NAN;
        dsp_filt_cf32_to_cs16(f, s, N, scale);
        for (int i = 0; i < 2 * N; i++) {
            float v = f[i] * scale;
            long e = v != v ? 0 : fabsf(v) > 1e9f ? (v > 0 ? 32767 : -32768) : clampl(rne(v), -32768, 32767);
            bad += s[i] != e;
        }
        dsp_filt_cf32_to_cs8(f, b, N, scale / 256);
        for (int i = 0; i < 2 * N; i++) {
            float v = f[i] * (scale / 256);
            long e = v != v ? 0 : fabsf(v) > 1e9f ? (v > 0 ? 127 : -128) : clampl(rne(v), -128, 127);
            bad += b[i] != e;
        }
        for (int i = 0; i < 2 * N; i++)
            s[i] = (int16_t)(rnd() & 0xffff);
        dsp_filt_cs16_to_cf32(s, g, N, scale);
        for (int i = 0; i < 2 * N; i++)
            bad += g[i] != (float)s[i] * scale;
        dsp_filt_cs16_to_cf32(s, g, N, 1.0f / 32768);
        for (int i = 0; i < 2 * N; i++)
            bad += g[i] != (float)s[i] / 32768.0f;
        dsp_filt_cs16_to_cs8(s, b, N);
        for (int i = 0; i < 2 * N; i++)
            bad += b[i] != clampl((s[i] + 128) >> 8, -128, 127);
        for (int i = 0; i < 2 * N; i++)
            b[i] = (int8_t)rnd();
        dsp_filt_cs8_to_cs16(b, t, N);
        dsp_filt_cs8_to_cf32(b, g, N, scale);
        for (int i = 0; i < 2 * N; i++)
            bad += t[i] != b[i] * 256 || g[i] != (float)b[i] * scale;
        /* 12-bit packing, both orders */
        for (int o = 0; o < 2; o++) {
            dsp_filt_cs16_to_pack12(s, p, N, (dsp_filt_pack12)o);
            for (int i = 0; i < N; i++) {
                unsigned I = (unsigned)clampl((s[2 * i] + 8) >> 4, -2048, 2047) & 0xfff;
                unsigned Q = (unsigned)clampl((s[2 * i + 1] + 8) >> 4, -2048, 2047) & 0xfff;
                uint32_t wv = o == 0 ? (I << 12 | Q) : (Q << 12 | I);
                uint8_t e0 = o == 0 ? wv >> 16 : wv & 255, e1 = (wv >> 8) & 255, e2 = o == 0 ? wv & 255 : wv >> 16;
                bad += p[3 * i] != e0 || p[3 * i + 1] != e1 || p[3 * i + 2] != e2;
            }
            dsp_filt_pack12_to_cs16(p, t, N, (dsp_filt_pack12)o);
            for (int i = 0; i < 2 * N; i++)
                bad += t[i] != (int16_t)(clampl((s[i] + 8) >> 4, -2048, 2047) * 16);
        }
    }
    /* every 12-bit code round-trips through unpack/pack */
    for (int o = 0; o < 2; o++) {
        for (int i = 0; i < 4096 / 2; i++) {
            t[2 * i] = (int16_t)((2 * i - 2048) * 16);
            t[2 * i + 1] = (int16_t)((2 * i + 1 - 2048) * 16);
        }
        dsp_filt_cs16_to_pack12(t, p, 2048, (dsp_filt_pack12)o);
        dsp_filt_pack12_to_cs16(p, s, 2048, (dsp_filt_pack12)o);
        bad += memcmp(s, t, 4 * 2048) != 0;
    }
    CHECK(bad == 0, "%d conversion mismatches", bad);
    printf("%s\n", g_fail ? "test_conv: FAILED" : "test_conv: OK");
    return g_fail != 0;
}
