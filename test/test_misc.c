/* CRC, pack/unpack and small-block UCI codes against plain reference
 * implementations: CRC at every length 0..1100 and random longer ones
 * (bit-per-byte and packed, carry-less multiply and table paths), pack and
 * unpack at every length and misalignment, the (32,K) ML decoder against
 * exhaustive correlation on random and tie-prone LLRs. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"
#include "crc_int.h"
#include "core.h"

static int fails, runs;
#define CHECK(c, ...) do { runs++; if (!(c)) { fails++; if (fails < 20) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint32_t rs = 12345;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static const uint32_t polys[6] = {0x864CFB, 0x800063, 0xB2B117, 0x1021, 0x621, 0x21};
static const int lens[6] = {24, 24, 24, 16, 11, 6};

static uint32_t ref_crc(int t, const uint8_t *b, size_t n)
{
    uint32_t r = 0, top = 1u << (lens[t] - 1), mask = (top << 1) - 1;
    for (size_t i = 0; i < n; i++) {
        uint32_t fb = ((r & top) != 0) ^ (b[i] & 1);
        r = (r << 1) & mask;
        if (fb)
            r ^= polys[t];
    }
    return r;
}

static void ref_unpack(const uint8_t *by, uint8_t *bi, size_t n)
{
    for (size_t i = 0; i < n; i++)
        bi[i] = by[i / 8] >> (7 - i % 8) & 1;
}

/* Exhaustive correlation, the original (32,K) decoder. */
static void ref_rm_decode(const int8_t *llr, int A, int E, uint8_t *a)
{
    int16_t L[32] = {0};
    for (int k = 0; k < E; k++)
        L[k % 32] += llr[k];
    int best = 0, bs = -(1 << 30);
    for (int m = 0; m < 1 << A; m++) {
        int s = 0;
        for (int i = 0; i < 32; i++)
            s += __builtin_popcount(m & nr5g_rm32_basis[i]) & 1 ? -L[i] : L[i];
        if (s > bs) {
            bs = s;
            best = m;
        }
    }
    for (int k = 0; k < A; k++)
        a[k] = best >> k & 1;
}

static void crc_tests(const char *path)
{
    static uint8_t bits[20000 + 256], bytes[2600 + 16], ub[20800];
    for (size_t i = 0; i < sizeof bits; i++)
        bits[i] = rnd() & 1;
    for (int t = 0; t < 6; t++) {
        for (size_t n = 0; n <= 1100; n++)
            CHECK(nr5g_crc(t, bits, n) == ref_crc(t, bits, n), "%s crc t=%d n=%zu", path, t, n);
        for (int r = 0; r < 40; r++) {
            size_t n = rnd() % 20000, off = rnd() % 64;
            CHECK(nr5g_crc(t, bits + off, n) == ref_crc(t, bits + off, n), "%s crc t=%d n=%zu", path, t, n);
        }
        for (size_t nb = 0; nb <= 2600; nb += nb < 300 ? 1 : 37) {
            size_t off = rnd() % 8;
            for (size_t i = 0; i < nb; i++)
                bytes[i] = rnd();
            ref_unpack(bytes + 0, ub, nb * 8);
            memmove(bytes + off, bytes, nb);
            CHECK(nr5g_crc_packed(t, bytes + off, nb) == ref_crc(t, ub, nb * 8),
                  "%s crc_packed t=%d nb=%zu", path, t, nb);
        }
        /* All ones and attach-then-check. */
        memset(ub, 1, 9000);
        CHECK(nr5g_crc(t, ub, 9000) == ref_crc(t, ub, 9000), "%s crc ones t=%d", path, t);
        memcpy(ub, bits, 8448);
        int L = nr5g_crc_attach(t, ub, 8448);
        CHECK(L == lens[t] && nr5g_crc(t, ub, 8448 + L) == 0, "%s attach t=%d", path, t);
    }
}

int main(void)
{
    /* Kernel family: MIDR classification and the per-thread hint. */
    CHECK(!fec_core_midr_big(0x412fd050) && !fec_core_midr_big(0x410fd034) &&
          !fec_core_midr_big(0x410fd461) && fec_core_midr_big(0x411fd410) &&
          fec_core_midr_big(0x413fd0c1) && fec_core_midr_big(0x610f0220) &&
          !fec_core_midr_big(0x51df805e), "midr classification");
    {
        int f = fec_core_force;
        fec_core_force = -1;
        int old = nr5g_set_core(NR5G_CORE_BIG);
#if defined(__aarch64__) && defined(__linux__) && !defined(NR5G_NO_SIMD)
        CHECK(fec_core_big() == 1, "hint big");
#endif
        nr5g_set_core(NR5G_CORE_LITTLE);
        CHECK(fec_core_big() == 0, "hint little");
        CHECK(nr5g_set_core((enum nr5g_core)old) == NR5G_CORE_LITTLE, "hint restore");
        fec_core_force = f;
    }
    nr5g_crc(NR5G_CRC24A, (const uint8_t[]){1}, 1);
    int clmul = nr5g_crc_clmul;
    crc_tests(clmul ? "clmul" : "table");
    if (clmul) {
        nr5g_crc_clmul = 0;
        crc_tests("table");
        nr5g_crc_clmul = 1;
    }

    /* Pack / unpack: every length, misaligned buffers, no overrun. */
    static uint8_t in[26000], out[3300], back[26000 + 64], ref[3300];
    for (size_t i = 0; i < sizeof in; i++)
        in[i] = rnd() & 1;
    for (size_t n = 0; n <= 25344; n += n < 1100 ? 1 : 1 + rnd() % 2000) {
        size_t off = rnd() % 16, ob = (n + 7) / 8;
        memset(ref, 0, sizeof ref);
        for (size_t i = 0; i < n; i++)
            ref[i / 8] |= in[off + i] << (7 - i % 8);
        memset(out, 0xA5, sizeof out);
        nr5g_pack(in + off, out + 1, n);
        CHECK(!memcmp(out + 1, ref, ob) && out[0] == 0xA5 && out[1 + ob] == 0xA5, "pack n=%zu", n);
        memset(back, 0xA5, sizeof back);
        nr5g_unpack(ref, back + off, n);
        CHECK(!memcmp(back + off, in + off, n) && (off == 0 || back[off - 1] == 0xA5) &&
              back[off + n] == 0xA5, "unpack n=%zu", n);
    }
    /* Last partial byte comes out with zero padding whatever the input. */
    {
        uint8_t b[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, o[2];
        nr5g_pack(b, o, 11);
        CHECK(o[0] == 0xFF && o[1] == 0xE0, "pack tail %02x %02x", o[0], o[1]);
    }

    /* Small-block codes: encoder against the basis, ML decoder against
     * exhaustive correlation; LLRs drawn from {-1,0,1} make ties common,
     * long E makes the int16 accumulators wrap. */
    static int8_t llr[40000];
    static uint8_t f[40000];
    for (int A = 3; A <= 11; A++)
        for (int it = 0; it < 400; it++) {
            int E = it < 100 ? 32 + it : it < 200 ? 1 + (int)(rnd() % 31) : it < 390 ? 32 + (int)(rnd() % 3000)
                    : 20000 + (int)(rnd() % 20000);
            uint8_t a[11], b[11], c[11];
            for (int k = 0; k < A; k++)
                a[k] = rnd() & 1;
            nr5g_uci_small_encode(a, A, 2, E, f);
            int ok = 1;
            for (int k = 0; k < E; k++) {
                int bit = 0;
                for (int j = 0; j < A; j++)
                    bit ^= a[j] & nr5g_rm32_basis[k % 32] >> j;
                ok &= f[k] == (bit & 1);
            }
            CHECK(ok, "rm encode A=%d E=%d", A, E);
            int mode = it % 4;
            for (int k = 0; k < E; k++) {
                int v = mode == 0 ? (int)(rnd() % 3) - 1 : mode == 1 ? (int)(rnd() % 255) - 127
                        : mode == 2 ? (f[k] ? -127 : 127) : (f[k] ? -8 : 8) + (int)(rnd() % 41) - 20;
                llr[k] = (int8_t)v;
            }
            nr5g_uci_small_decode(llr, A, 2, E, b);
            ref_rm_decode(llr, A, E, c);
            CHECK(!memcmp(b, c, A), "rm decode A=%d E=%d mode=%d", A, E, mode);
        }
    printf("misc: %d checks (crc path %s), %s\n", runs, clmul ? "clmul+table" : "table",
           fails ? "FAILED" : "all passed");
    return fails != 0;
}
