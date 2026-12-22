/* LDPC decoder throughput on one core.
 *
 * bench_ldpc [seconds_per_case]
 * For each case: decode time per code block and information throughput,
 * (a) at a fixed iteration count, (b) with early termination at an SNR
 * where BLER is low. Throughput counts K' information bits.
 */
#include <math.h>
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

static uint64_t rs = 88172645463325252ull;
static double gauss(void)
{
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    double u = ((rs >> 11) + 1.0) / 9007199254740993.0;
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    double v = ((rs >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

struct bcase { const char *name; int bg; uint32_t Kp, E; double snr; };

int main(int argc, char **argv)
{
    double secs = argc > 1 ? atof(argv[1]) : 1.0;
    static const struct bcase cases[] = {
        {"BG1 Z=384 R=1/3", 1, 8448, 25344, -0.5},
        {"BG1 Z=384 R=1/2", 1, 8448, 16896, 1.5},
        {"BG1 Z=384 R=8/9", 1, 8448, 9504, 7.5},
        {"BG2 Z=384 R=1/5", 2, 3840, 19200, -3.5},
        {"BG2 Z=384 R=2/3", 2, 3840, 5760, 4.5},
        {"BG2 Z=52  R=1/3", 2, 500, 1500, 0.5},
    };
    enum { NF = 64 };
    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
    static uint8_t c[8448], d[68 * 384], e[30000], out[8448];
    static int8_t el[30000];
    int8_t *w = malloc((size_t)NF * 68 * 384);
    printf("%-18s %6s | %12s %10s | %12s %10s %8s\n", "case", "iter", "us/CB fixed", "Mbps",
           "us/CB ET", "Mbps", "avg it");
    for (unsigned ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        const struct bcase *b = &cases[ci];
        struct nr5g_ldpc_seg s;
        struct nr5g_ldpc_rm rm;
        nr5g_ldpc_segment(b->Kp, b->bg, &s);
        nr5g_ldpc_rm_params(&s, 0, b->E, 2, 0, &rm);
        double sigma = sqrt(1.0 / pow(10, b->snr / 10));
        for (int f = 0; f < NF; f++) {
            for (int i = 0; i < s.K; i++)
                c[i] = i < s.K_prime ? rand() & 1 : 0;
            nr5g_ldpc_encode(&s, c, d);
            nr5g_ldpc_rate_match(&s, &rm, d, e);
            for (uint32_t i = 0; i < rm.E; i++) {
                double y = (e[i] ? -1 : 1) + sigma * gauss();
                long q = lrint(2 * y / (sigma * sigma) * 4);
                el[i] = q > 127 ? 127 : q < -127 ? -127 : q;
            }
            int8_t *wf = w + (size_t)f * 68 * 384;
            memset(wf, 0, s.N);
            nr5g_ldpc_rate_recover(&s, &rm, el, wf);
        }
        uint32_t n_rx = rm.E + s.F < s.N ? rm.E + s.F : s.N;
        double us[2], its = 0;
        for (int mode = 0; mode < 2; mode++) {
            struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 10, .offset = 2, .n_rx = n_rx,
                                            .fixed_iter = mode == 0};
            long n = 0, itsum = 0;
            double t0 = now(), t;
            do {
                for (int f = 0; f < NF; f++, n++)
                    itsum += abs(nr5g_ldpc_decode(dec, &s, &cfg, w + (size_t)f * 68 * 384, out));
                t = now() - t0;
            } while (t < secs);
            us[mode] = t / n * 1e6;
            if (mode)
                its = (double)itsum / n;
        }
        printf("%-18s %6d | %12.1f %10.1f | %12.1f %10.1f %8.2f\n", b->name, 10, us[0],
               s.K_prime / us[0], us[1], s.K_prime / us[1], its);
    }
    free(w);
    nr5g_ldpc_dec_free(dec);
    return 0;
}
