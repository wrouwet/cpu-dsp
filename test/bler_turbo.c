/* LTE turbo BLER, rate 1/3 (all 3K+12 bits), BPSK/AWGN, LLR scale 4.
 * bler_turbo <K> <snr_lo> <snr_hi> <step> <frames> [iterations] [bits] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lte/lte.h"

static uint64_t rs = 0xd1b54a32d192ed03ull;
static uint64_t xs(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double gauss(void)
{
    double u = ((xs() >> 11) + 1.0) / 9007199254740993.0, v = ((xs() >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: %s K snr_lo snr_hi step frames [iterations]\n", argv[0]);
        return 1;
    }
    int K = atoi(argv[1]), frames = atoi(argv[5]), iters = argc > 6 ? atoi(argv[6]) : 6;
    int bits = argc > 7 ? atoi(argv[7]) : 16;
    double lo = atof(argv[2]), hi = atof(argv[3]), step = atof(argv[4]);
    struct lte_turbo_dec *dec = lte_turbo_dec_new();
    lte_turbo_dec_set_bits(dec, bits);
    static uint8_t c[6144], d[3 * 6148], o[6144];
    static int8_t w[3 * 6148];
    printf("# K=%d rate 1/3 iterations=%d bits=%d frames=%d\n# EsN0_dB  BLER\n", K, iters, bits, frames);
    for (double snr = lo; snr <= hi + 1e-9; snr += step) {
        double sigma = sqrt(1.0 / (2 * pow(10, snr / 10)));
        int err = 0;
        for (int f = 0; f < frames; f++) {
            for (int k = 0; k < K; k++)
                c[k] = xs() & 1;
            lte_turbo_encode(K, c, d);
            for (int j = 0; j < 3 * (K + 4); j++) {
                double y = (d[j] ? -1 : 1) + sigma * gauss();
                long q = lrint(2 * y / (sigma * sigma) * 4);
                w[j] = q > 127 ? 127 : q < -127 ? -127 : q;
            }
            lte_turbo_decode(dec, K, w, iters, NULL, NULL, o);
            err += memcmp(o, c, K) != 0;
        }
        printf("%7.2f  %.5f\n", snr, (double)err / frames);
        fflush(stdout);
    }
    lte_turbo_dec_free(dec);
    return 0;
}
