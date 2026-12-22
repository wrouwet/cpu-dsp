/* LTE turbo decode throughput on one core, fixed iterations.
 * bench_turbo [seconds_per_case] [iterations] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "lte/lte.h"

extern int lte_turbo_mode;   /* CPUFEC_TURBO_W8=1 caps at 8 windows (128-bit path) */

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    double secs = argc > 1 ? atof(argv[1]) : 1.0;
    int iters = argc > 2 ? atoi(argv[2]) : 6;
    if (getenv("CPUFEC_TURBO_W8") && atoi(getenv("CPUFEC_TURBO_W8")))
        lte_turbo_mode = 2;
    int bits = getenv("CPUFEC_TURBO_BITS") ? atoi(getenv("CPUFEC_TURBO_BITS")) : 16;
    static const int Ks[] = {40, 512, 1024, 2048, 4096, 6144};
    struct lte_turbo_dec *dec = lte_turbo_dec_new();
    lte_turbo_dec_set_bits(dec, bits);
    static uint8_t c[6144], d[3 * 6148], o[6144];
    static int8_t w[3 * 6148];
    printf("%d full iterations, %d-bit metrics\n%-8s %10s %10s\n", iters, bits, "K", "us/CB", "Mbps");
    for (unsigned i = 0; i < sizeof Ks / sizeof Ks[0]; i++) {
        int K = Ks[i];
        for (int k = 0; k < K; k++)
            c[k] = rand() & 1;
        lte_turbo_encode(K, c, d);
        for (int j = 0; j < 3 * (K + 4); j++)
            w[j] = (d[j] ? -10 : 10) + (rand() % 21 - 10);
        long n = 0;
        double t0 = now(), t;
        do {
            for (int r = 0; r < 8; r++, n++)
                lte_turbo_decode(dec, K, w, iters, NULL, NULL, o);
            t = now() - t0;
        } while (t < secs);
        double us = t / n * 1e6;
        printf("%-8d %10.1f %10.1f\n", K, us, K / us);
    }
    lte_turbo_dec_free(dec);
    return 0;
}
