/* Polar CA-SCL decode time on one core for typical control channels.
 * bench_polar [seconds_per_case] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nr5g/nr5g.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    double secs = argc > 1 ? atof(argv[1]) : 1.0;
    static const struct { const char *name; int type, A, E; } cases[] = {
        {"PBCH (A=32, E=864)", 2, 32, 864},
        {"DCI A=40, AL2 (E=216)", 1, 40, 216},
        {"DCI A=60, AL8 (E=864)", 1, 60, 864},
        {"UCI A=20, E=100", 0, 20, 100},
        {"UCI A=100, E=300", 0, 100, 300},
        {"UCI A=500, E=1200 (2 seg)", 0, 500, 1200},
    };
    static uint8_t a[1706], b[1706], f[8192];
    static int8_t llr[8192];
    printf("%-28s %4s %10s %10s\n", "case", "L", "us/block", "Mbps");
    for (int L = 1; L <= 8; L *= 8) {
        struct nr5g_polar_dec *d = nr5g_polar_dec_new(L);
        for (unsigned c = 0; c < sizeof cases / sizeof cases[0]; c++) {
            int A = cases[c].A, E = cases[c].E;
            for (int k = 0; k < A; k++)
                a[k] = rand() & 1;
            if (cases[c].type == 0) nr5g_uci_polar_encode(a, A, E, f);
            else if (cases[c].type == 1) nr5g_dci_encode(a, A, 0x4321, E, f);
            else nr5g_pbch_encode(a, f);
            for (int i = 0; i < E; i++)
                llr[i] = (f[i] ? -12 : 12) + (rand() % 17 - 8);
            long n = 0;
            double t0 = now(), t;
            do {
                for (int r = 0; r < 64; r++, n++) {
                    if (cases[c].type == 0) nr5g_uci_polar_decode(d, llr, A, E, b);
                    else if (cases[c].type == 1) nr5g_dci_decode(d, llr, A, 0x4321, E, b);
                    else nr5g_pbch_decode(d, llr, b);
                }
                t = now() - t0;
            } while (t < secs);
            double us = t / n * 1e6;
            printf("%-28s %4d %10.2f %10.2f\n", cases[c].name, L, us, A / us);
        }
        nr5g_polar_dec_free(d);
    }
    return 0;
}
