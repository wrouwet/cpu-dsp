/* DVB-S2 LDPC decode throughput on one core, fixed iterations, noisy frames
 * near the QEF point. bench_dvb [seconds_per_case] [iterations] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dvb/dvb.h"

extern int ldpc_simd_width_cap;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    double secs = argc > 1 ? atof(argv[1]) : 1.0;
    int iters = argc > 2 ? atoi(argv[2]) : 10;
    if (getenv("CPUFEC_LANES"))
        ldpc_simd_width_cap = atoi(getenv("CPUFEC_LANES"));
    static const struct { int std, frame, num, den; double snr; } cs[] = {
        {1, 0, 1, 2, 1.1}, {1, 0, 3, 4, 4.1}, {1, 0, 9, 10, 6.5},
        {1, 1, 1, 2, 1.5}, {2, 0, 13, 45, -1.4}, {2, 0, 154, 180, 6.0},
    };
    struct dvb_ldpc_dec *d = dvb_ldpc_dec_new();
    static uint8_t info[64800], cw[64800], o[64800];
    static int8_t llr[64800];
    printf("%d fixed iterations\n%-22s %10s %10s\n", iters, "code", "us/frame", "Mbps");
    for (unsigned i = 0; i < sizeof cs / sizeof cs[0]; i++) {
        const struct dvb_code *c = dvb_code_find(cs[i].std, cs[i].frame, cs[i].num, cs[i].den);
        for (uint32_t k = 0; k < c->K; k++)
            info[k] = rand() & 1;
        dvb_ldpc_encode(c, info, cw);
        double sigma = sqrt(1.0 / pow(10, cs[i].snr / 10));
        for (uint32_t k = 0; k < c->N; k++) {
            double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
            double y = (cw[k] ? -1 : 1) + sigma * sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
            long q = lrint(2 * y / (sigma * sigma) * 4);
            llr[k] = q > 127 ? 127 : q < -127 ? -127 : q;
        }
        struct nr5g_ldpc_dec_cfg cfg = {.max_iter = iters, .offset = 2, .fixed_iter = 1};
        long n = 0;
        double t0 = now(), t;
        do {
            dvb_ldpc_decode(d, c, &cfg, llr, o);
            n++;
            t = now() - t0;
        } while (t < secs);
        double us = t / n * 1e6;
        char name[32];
        snprintf(name, sizeof name, "S2%s %d/%d N=%u", c->std == 2 ? "X" : "", c->num, c->den, c->N);
        printf("%-22s %10.1f %10.1f\n", name, us, c->K / us);
    }
    dvb_ldpc_dec_free(d);
    return 0;
}
