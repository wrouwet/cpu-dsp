/* Polar BLER (CA-SCL) over BPSK/AWGN for UCI, DCI and PBCH configurations.
 * bler_polar <ul|dl|pbch> <A> <E> <snr_lo> <snr_hi> <step> <frames> [L]
 * SNR is Es/N0 (dB) per coded bit; LLR scale 4. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"

static uint64_t rs = 0x2545F4914F6CDD1Dull;
static uint64_t xs(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double gauss(void)
{
    double u = ((xs() >> 11) + 1.0) / 9007199254740993.0, v = ((xs() >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: %s ul|dl|pbch A E snr_lo snr_hi step frames [L]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    int A = atoi(argv[2]), E = atoi(argv[3]), frames = atoi(argv[7]);
    double lo = atof(argv[4]), hi = atof(argv[5]), step = atof(argv[6]);
    int L = argc > 8 ? atoi(argv[8]) : 8;
    struct nr5g_polar_dec *d = nr5g_polar_dec_new(L);
    static uint8_t a[1706], b[1706], f[8192];
    static int8_t llr[8192];
    printf("# %s A=%d E=%d L=%d frames=%d\n# EsN0_dB  BLER\n", mode, A, E, L, frames);
    for (double snr = lo; snr <= hi + 1e-9; snr += step) {
        double sigma = sqrt(1.0 / (2 * pow(10, snr / 10)));
        int err = 0;
        for (int t = 0; t < frames; t++) {
            for (int k = 0; k < A; k++)
                a[k] = xs() & 1;
            if (!strcmp(mode, "ul"))
                nr5g_uci_polar_encode(a, A, E, f);
            else if (!strcmp(mode, "dl"))
                nr5g_dci_encode(a, A, 0x1234, E, f);
            else
                nr5g_pbch_encode(a, f);
            for (int i = 0; i < E; i++) {
                double y = (f[i] ? -1 : 1) + sigma * gauss();
                long q = lrint(2 * y / (sigma * sigma) * 4);
                llr[i] = q > 127 ? 127 : q < -127 ? -127 : q;
            }
            int r;
            if (!strcmp(mode, "ul"))
                r = nr5g_uci_polar_decode(d, llr, A, E, b);
            else if (!strcmp(mode, "dl"))
                r = nr5g_dci_decode(d, llr, A, 0x1234, E, b);
            else
                r = nr5g_pbch_decode(d, llr, b);
            err += r != 0 || memcmp(a, b, A) != 0;
        }
        printf("%7.2f  %.5f\n", snr, (double)err / frames);
        fflush(stdout);
    }
    nr5g_polar_dec_free(d);
    return 0;
}
