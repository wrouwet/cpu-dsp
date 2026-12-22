/* LTE turbo tests: segmentation, noiseless round trip for every K through
 * rate matching (all rv), SIMD == scalar reference on noisy blocks. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lte/lte.h"
#include "lte/tables.h"
#include "nr5g/nr5g.h"

extern int lte_turbo_mode;   /* 1: reference kernels, 2: at most 8 windows */
static int fails, runs;
#define CHECK(cond, ...) do { runs++; if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs >> 32; }
static double gauss(void)
{
    double u = (rnd() + 1.0) / 4294967297.0, v = (rnd() + 1.0) / 4294967297.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

static int crc_ok(const uint8_t *c, int K, void *ctx) { (void)ctx; return nr5g_crc(NR5G_CRC24B, c, K) == 0; }

int main(void)
{
    static uint8_t c[6144], d[3 * 6148], e[20000], out[6144];
    static int8_t el[20000], w[3 * 6148];
    struct lte_turbo_dec *dec = lte_turbo_dec_new();

    /* Segmentation: sizes add up, F < smallest step. */
    for (uint32_t B = 40; B < 80000; B += 997) {
        struct lte_seg s;
        CHECK(!lte_turbo_segment(B, &s), "segment B=%u", B);
        uint32_t tot = s.Cplus * s.Kplus + s.Cminus * s.Kminus;
        CHECK(tot == B + s.C * s.L + s.F && s.F < 64, "segment B=%u C=%u F=%u", B, s.C, s.F);
    }

    /* Noiseless: every K, rv cycling. */
    int nk = 0;
    for (int i = 0; i < LTE_TURBO_NK; i++) {
        int K = lte_qpp_tab[i].K;
        for (int k = 0; k < K - 24; k++)
            c[k] = rnd() & 1;
        nr5g_crc_attach(NR5G_CRC24B, c, K - 24);
        lte_turbo_encode(K, c, d);
        struct lte_rm rm;
        uint32_t E = (3 * K) * (2 + i % 3) / 4 + 12;   /* rate ~2/3 .. 1/3 */
        lte_turbo_rm_params(K, 0, i % 4, E, 0, &rm);
        lte_turbo_rate_match(&rm, d, e);
        for (uint32_t j = 0; j < E; j++)
            el[j] = e[j] ? -20 : 20;
        memset(w, 0, 3 * (K + 4));
        lte_turbo_rate_recover(&rm, el, w);
        if (i % 4) {     /* add an rv0 transmission so systematic bits are present */
            lte_turbo_rm_params(K, 0, 0, E, 0, &rm);
            lte_turbo_rate_match(&rm, d, e);
            for (uint32_t j = 0; j < E; j++)
                el[j] = e[j] ? -20 : 20;
            lte_turbo_rate_recover(&rm, el, w);
        }
        for (int bits = 16; bits >= 8; bits -= 8) {
            lte_turbo_dec_set_bits(dec, bits);
            int it = lte_turbo_decode(dec, K, w, 8, crc_ok, NULL, out);
            CHECK(it > 0 && !memcmp(out, c, K), "noiseless K=%d bits=%d it=%d", K, bits, it);
        }
        lte_turbo_dec_set_bits(dec, 16);
        nk++;
    }

    /* Noisy: SIMD (widest and 8 lanes) == scalar reference. */
    int nex = 0;
    static const int Ks[] = {40, 104, 256, 512, 1024, 2048, 3072, 6144};
    for (unsigned ki = 0; ki < sizeof Ks / sizeof Ks[0]; ki++)
        for (int rep = 0; rep < 3; rep++) {
            int K = Ks[ki];
            for (int k = 0; k < K; k++)
                c[k] = rnd() & 1;
            lte_turbo_encode(K, c, d);
            double sigma = 0.75 + 0.1 * rep;
            for (int j = 0; j < 3 * (K + 4); j++) {
                double y = (d[j] ? -1 : 1) + sigma * gauss();
                long q = lrint(2 * y / (sigma * sigma) * 4);
                w[j] = q > 127 ? 127 : q < -127 ? -127 : q;
            }
            static uint8_t o_ref[6144], o_simd[6144];
            for (int bits = 16; bits >= 8; bits -= 8)
                for (int w8 = 0; w8 <= 2; w8 += 2) {
                    lte_turbo_dec_set_bits(dec, bits);
                    lte_turbo_mode = 1 | w8;
                    int r1 = lte_turbo_decode(dec, K, w, 6, NULL, NULL, o_ref);
                    lte_turbo_mode = w8;
                    int r2 = lte_turbo_decode(dec, K, w, 6, NULL, NULL, o_simd);
                    CHECK(r1 == r2 && !memcmp(o_ref, o_simd, K), "simd==ref K=%d rep=%d bits=%d narrow=%d",
                          K, rep, bits, w8);
                }
            lte_turbo_dec_set_bits(dec, 16);
            nex++;
        }
    lte_turbo_mode = 0;
    printf("turbo: %d checks (%d K noiseless, %d noisy), %s\n", runs, nk, nex, fails ? "FAILED" : "all passed");
    lte_turbo_dec_free(dec);
    return fails != 0;
}
