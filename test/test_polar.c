/* Polar unit tests: noiseless and noisy round trips through DCI, PBCH and
 * UCI (with PC bits and segmentation), RNTI rejection. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"

static int fails, runs;
#define CHECK(cond, ...) do { runs++; if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rs = 0xfeedfacecafebeefull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs >> 32; }
static double gauss(void)
{
    double u = (rnd() + 1.0) / 4294967297.0, v = (rnd() + 1.0) / 4294967297.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

/* BPSK over AWGN at Es/N0 snr (dB), LLR scale 4; snr > 50 means noiseless. */
static void channel(const uint8_t *f, int E, double snr, int8_t *llr)
{
    if (snr > 50) {
        for (int i = 0; i < E; i++)
            llr[i] = f[i] ? -20 : 20;
        return;
    }
    double sigma = sqrt(1.0 / (2 * pow(10, snr / 10)));
    for (int i = 0; i < E; i++) {
        double y = (f[i] ? -1 : 1) + sigma * gauss();
        long q = lrint(2 * y / (sigma * sigma) * 4);
        llr[i] = q > 127 ? 127 : q < -127 ? -127 : q;
    }
}

int main(void)
{
    struct nr5g_polar_dec *d8 = nr5g_polar_dec_new(8), *d1 = nr5g_polar_dec_new(1);
    static uint8_t a[1706], b[1706], f[8192];
    static int8_t llr[8192];

    /* DCI: sizes and aggregation levels, noiseless and 3 dB. */
    static const int dci_A[] = {12, 20, 39, 57, 100, 140};
    static const int dci_E[] = {108, 216, 432, 864, 1728};
    for (unsigned i = 0; i < 6; i++)
        for (unsigned j = 0; j < 5; j++) {
            int A = dci_A[i], E = dci_E[j];
            if (A + 24 > E)
                continue;
            uint16_t rnti = rnd() & 0xffff;
            for (int k = 0; k < A; k++)
                a[k] = rnd() & 1;
            CHECK(!nr5g_dci_encode(a, A, rnti, E, f), "dci encode A=%d E=%d", A, E);
            channel(f, E, 99, llr);
            int r = nr5g_dci_decode(d8, llr, A, rnti, E, b);
            CHECK(!r && !memcmp(a, b, A), "dci noiseless A=%d E=%d", A, E);
            CHECK(nr5g_dci_decode(d8, llr, A, rnti ^ 1, E, b) != 0, "dci wrong RNTI accepted A=%d E=%d", A, E);
            channel(f, E, 3.0, llr);
            r = nr5g_dci_decode(d8, llr, A, rnti, E, b);
            CHECK(!r && !memcmp(a, b, A), "dci 3dB A=%d E=%d", A, E);
        }

    /* PBCH. */
    for (int t = 0; t < 4; t++) {
        for (int k = 0; k < 32; k++)
            a[k] = rnd() & 1;
        nr5g_pbch_encode(a, f);
        channel(f, 864, t ? -2.0 : 99, llr);
        int r = nr5g_pbch_decode(d8, llr, b);
        CHECK(!r && !memcmp(a, b, 32), "pbch t=%d", t);
    }

    /* UCI: PC bits (12..19), CRC11, segmentation, repetition/puncture/shorten. */
    static const int uci[][2] = {{12, 24}, {12, 60}, {15, 48}, {19, 400}, {19, 300}, {20, 40},
                                 {33, 100}, {64, 1000}, {100, 140}, {200, 600}, {359, 1200},
                                 {360, 1088}, {500, 1200}, {501, 1501}, {1013, 2000}, {1706, 4000},
                                 {300, 8192}};
    for (unsigned i = 0; i < sizeof uci / sizeof uci[0]; i++) {
        int A = uci[i][0], E = uci[i][1];
        for (int k = 0; k < A; k++)
            a[k] = rnd() & 1;
        int r = nr5g_uci_polar_encode(a, A, E, f);
        CHECK(!r, "uci encode A=%d E=%d", A, E);
        if (r)
            continue;
        channel(f, E, 99, llr);
        r = nr5g_uci_polar_decode(d8, llr, A, E, b);
        CHECK(!r && !memcmp(a, b, A), "uci noiseless A=%d E=%d", A, E);
        r = nr5g_uci_polar_decode(d1, llr, A, E, b);
        CHECK(!r && !memcmp(a, b, A), "uci noiseless SC A=%d E=%d", A, E);
    }

    printf("polar: %d checks, %s\n", runs, fails ? "FAILED" : "all passed");
    nr5g_polar_dec_free(d8);
    nr5g_polar_dec_free(d1);
    return fails != 0;
}
