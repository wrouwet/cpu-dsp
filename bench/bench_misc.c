/* CRC, bit packing and small-block UCI code timing on one core.
 * bench_misc [seconds_per_case] */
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

static volatile uint32_t sink;
static double secs;

#define TIME(label, units, unit_name, stmt)                                      \
    do {                                                                         \
        long n_ = 0;                                                             \
        double t0_ = now(), t_;                                                  \
        do {                                                                     \
            for (int r_ = 0; r_ < 64; r_++, n_++) { stmt; }                      \
            t_ = now() - t0_;                                                    \
        } while (t_ < secs);                                                     \
        double ns_ = t_ / n_ * 1e9;                                              \
        printf("%-34s %10.1f %10.3f ns/%s\n", label, ns_, ns_ / (units), unit_name); \
    } while (0)

int main(int argc, char **argv)
{
    secs = argc > 1 ? atof(argv[1]) : 0.5;
    static uint8_t bits[25344 + 64], bytes[25344 / 8 + 8], f[1024];
    static int8_t llr[1024];
    char name[64];
    srand(1);
    for (int i = 0; i < (int)sizeof bits; i++)
        bits[i] = rand() & 1;
    for (int i = 0; i < (int)sizeof bytes; i++)
        bytes[i] = rand();
    printf("%-34s %10s %10s\n", "case", "ns/call", "per unit");

    static const struct { const char *n; enum nr5g_crc_type t; int len; } cc[] = {
        {"crc24a bits 8448", NR5G_CRC24A, 8448}, {"crc24b bits 8448", NR5G_CRC24B, 8448},
        {"crc24a bits 1000", NR5G_CRC24A, 1000}, {"crc24b bits 6144", NR5G_CRC24B, 6144},
        {"crc24c bits 64", NR5G_CRC24C, 64},     {"crc24c bits 164", NR5G_CRC24C, 164},
        {"crc16 bits 3824", NR5G_CRC16, 3824},   {"crc11 bits 100", NR5G_CRC11, 100},
        {"crc6 bits 20", NR5G_CRC6, 20},
    };
    for (unsigned c = 0; c < sizeof cc / sizeof cc[0]; c++)
        TIME(cc[c].n, cc[c].len, "bit", sink += nr5g_crc(cc[c].t, bits, cc[c].len));
    TIME("crc24a packed 1056 B", 1056 * 8, "bit", sink += nr5g_crc_packed(NR5G_CRC24A, bytes, 1056));
    TIME("crc24a packed 3168 B", 3168 * 8, "bit", sink += nr5g_crc_packed(NR5G_CRC24A, bytes, 3168));
    TIME("crc24b packed 125 B", 125 * 8, "bit", sink += nr5g_crc_packed(NR5G_CRC24B, bytes, 125));
    TIME("crc_attach crc24b 8424", 8424, "bit", nr5g_crc_attach(NR5G_CRC24B, bits, 8424));

    TIME("pack 25344", 25344, "bit", nr5g_pack(bits, bytes, 25344));
    TIME("unpack 25344", 25344, "bit", nr5g_unpack(bytes, bits, 25344));
    TIME("pack 1000", 1000, "bit", nr5g_pack(bits, bytes, 1000));
    TIME("unpack 1000", 1000, "bit", nr5g_unpack(bytes, bits, 1000));
    for (int i = 0; i < (int)sizeof bits; i++)
        bits[i] &= 1;

    for (int A = 1; A <= 11; A++) {
        int E = A <= 2 ? 24 : 64, Qm = 2;
        uint8_t a[11], b[11];
        for (int k = 0; k < A; k++)
            a[k] = rand() & 1;
        nr5g_uci_small_encode(a, A, Qm, E, f);
        for (int i = 0; i < E; i++)
            llr[i] = f[i] == NR5G_UCI_X ? 0 : f[i] == NR5G_UCI_Y ? llr[i - 1]
                     : (f[i] ? -10 : 10) + (rand() % 31 - 15);
        snprintf(name, sizeof name, "uci_small encode A=%d E=%d", A, E);
        TIME(name, 1, "block", nr5g_uci_small_encode(a, A, Qm, E, f));
        snprintf(name, sizeof name, "uci_small decode A=%d E=%d", A, E);
        TIME(name, 1, "block", nr5g_uci_small_decode(llr, A, Qm, E, b); sink += b[0]);
    }
    return 0;
}
