/* LDPC decoder throughput on one core.
 *
 * bench_ldpc [seconds_per_case] [ocudu_iterations]
 * Table 1, for each case: decode time per code block and information
 * throughput, (a) at 10 fixed iterations, (b) with early termination at an
 * SNR where BLER is low. Throughput counts K' information bits.
 * Table 2 mirrors OCUDU's ldpc_decoder_benchmark (ex-srsRAN): Z=384, code
 * block lengths 24Z/66Z (BG1) and 12Z/50Z (BG2), random +-10 LLRs, fixed
 * iterations (default 6), throughput counted on K = 22Z / 10Z.
 * Table 3: encoder, bit-per-byte and packed, throughput counted on K.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nr5g/nr5g.h"

extern int ldpc_simd_width_cap;   /* internal hook: CPUFEC_LANES=16 forces 16 lanes */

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
    if (getenv("CPUFEC_LANES"))
        ldpc_simd_width_cap = atoi(getenv("CPUFEC_LANES"));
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

    int oit = argc > 2 ? atoi(argv[2]) : 6;
    printf("\nOCUDU-style, %d fixed iterations\n%-28s %12s %10s\n", oit, "case", "us/CB", "Mbps");
    for (int bg = 1; bg <= 2; bg++)
        for (int big = 0; big < 2; big++) {
            struct nr5g_ldpc_seg s;
            nr5g_ldpc_segment(bg == 1 ? 8448 : 3840, bg, &s);
            uint32_t cb = (bg == 1 ? (big ? 66 : 24) : (big ? 50 : 12)) * 384;
            for (uint32_t i = 0; i < s.N; i++)
                w[i] = i < cb ? ((rand() & 1) * 20 - 10) : 0;
            struct nr5g_ldpc_dec_cfg cfg = {.max_iter = oit, .offset = 2, .n_rx = cb,
                                            .fixed_iter = 1};
            long n = 0;
            double t0 = now(), t;
            do {
                for (int f = 0; f < 16; f++, n++)
                    nr5g_ldpc_decode(dec, &s, &cfg, w, out);
                t = now() - t0;
            } while (t < secs);
            double us = t / n * 1e6;
            char name[64];
            snprintf(name, sizeof name, "BG%d LS=384 cb_len=%u R=%.3f", bg, cb, (double)s.K / cb);
            printf("%-28s %12.1f %10.1f\n", name, us, s.K / us);
        }

    printf("\nEncoder\n%-18s %12s %10s | %12s %10s\n", "case", "us/CB bytes", "Mbps",
           "us/CB packed", "Mbps");
    static const int ez[][2] = {{1, 384}, {1, 104}, {1, 15}, {2, 384}, {2, 52}};
    for (unsigned k = 0; k < sizeof ez / sizeof ez[0]; k++) {
        struct nr5g_ldpc_seg s;
        nr5g_ldpc_segment(ez[k][0] == 1 ? 22 * ez[k][1] : 10 * ez[k][1], ez[k][0], &s);
        static uint8_t cp[8448 / 8], dp[68 * 384 / 8 + 1];
        for (int i = 0; i < s.K; i++)
            c[i] = rand() & 1;
        nr5g_pack(c, cp, s.K);
        double us[2];
        for (int packed = 0; packed < 2; packed++) {
            long n = 0;
            double t0 = now(), t;
            do {
                for (int f = 0; f < 64; f++, n++) {
                    if (packed)
                        nr5g_ldpc_encode_packed(&s, cp, dp);
                    else
                        nr5g_ldpc_encode(&s, c, d);
                }
                t = now() - t0;
            } while (t < secs);
            us[packed] = t / n * 1e6;
        }
        char name[32];
        snprintf(name, sizeof name, "BG%d Z=%d", s.bg, s.Z);
        printf("%-18s %12.2f %10.0f | %12.2f %10.0f\n", name, us[0], s.K / us[0], us[1],
               s.K / us[1]);
    }
    free(w);
    nr5g_ldpc_dec_free(dec);
    return 0;
}
