/* Throughput of the mapper and demapper (cycles per symbol at the given
 * clock). Run pinned on an idle core: taskset -c N bench_modem [GHz]
 *
 * With ArmRAL (AArch64, e.g. GitHub's Arm runner):
 *   gcc -O2 -DWITH_ARMRAL modem/bench/bench_modem.c -Imodem/include -Imodem/src \
 *       -Iarmral/include build/modem/libdsp_modem_internal.a armral/build/libarmral.a -lstdc++ -lm
 * adds ArmRAL's modulation (packed bits -> Q2.13) and demodulation (Q2.13
 * -> int8) for QPSK..256QAM on the same data. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/modem.h"
#include "modem_internal.h"
#ifdef WITH_ARMRAL
#include "armral.h"
#endif

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

#define N 4096

int main(int argc, char **argv)
{
    double ghz = argc > 1 ? atof(argv[1]) : 1.0;
    static dsp_cf32_t x[N];
    static dsp_cs16_t y[N];
    static uint8_t bits[N * 8], pk[N];
    static int8_t l8[N * 8];
    static int16_t l16[N * 8];
    const char *dvb[] = {"8PSK 3/5", "16APSK 2/3", "32APSK 3/4", "4+12+16rbAPSK 2/3", "8+16+20+20APSK 7/9",
                         "128APSK 135/180", "256APSK 116/180", "2+4+2APSK 100/180", NULL};
    const dsp_mod_t *mods[16];
    int nm = 0;
    for (int s = DSP_MOD_BPSK; s <= DSP_MOD_1024QAM; s++)
        mods[nm++] = dsp_mod_nr(s);
    for (int i = 0; dvb[i]; i++)
        mods[nm++] = dsp_mod_dvb(0, dvb[i]);
    for (int i = 0; i < N * 8; i++)
        bits[i] = (uint8_t)(rand() & 1);
    for (int i = 0; i < N; i++)
        pk[i] = (uint8_t)rand();
    printf("cycles/symbol at %.2f GHz\n%-20s %8s %8s %8s %8s %8s %8s\n", ghz, "", "map_f32", "map_s16",
           "f32>i8", "f32>i16", "s16>i8", "s16>i16");
    for (int t = 0; t < nm; t++) {
        const dsp_mod_t *m = mods[t];
        dsp_mod_map_cf32(m, bits, N, x);
        for (int i = 0; i < N; i++) {
            x[i].re += (rand() % 2001 - 1000) * 1e-4f;
            x[i].im += (rand() % 2001 - 1000) * 1e-4f;
            y[i].re = (int16_t)(x[i].re * 8192);
            y[i].im = (int16_t)(x[i].im * 8192);
        }
        double r[6];
        for (int v = 0; v < 6; v++) {
            int reps = 0;
            double t0 = now(), t1;
            do {
                for (int i = 0; i < 16; i++) {
                    switch (v) {
                    case 0: dsp_mod_map_packed_cf32(m, pk, N * 8 / 10 / m->bits * 10 / 8, x); break;
                    case 1: dsp_mod_map_packed_cs16(m, pk, N * 8 / 10 / m->bits * 10 / 8, y); break;
                    case 2: dsp_demod_llr_cf32_i8(m, x, N, 0.05f, NULL, l8); break;
                    case 3: dsp_demod_llr_cf32_i16(m, x, N, 0.05f, NULL, l16); break;
                    case 4: dsp_demod_llr_cs16_i8(m, y, N, 0.05f, NULL, l8); break;
                    default: dsp_demod_llr_cs16_i16(m, y, N, 0.05f, NULL, l16); break;
                    }
                }
                reps += 16;
                t1 = now();
            } while (t1 - t0 < 0.05);
            size_t ns = v < 2 ? (size_t)(N * 8 / 10 / m->bits * 10 / 8) : N;
            r[v] = (t1 - t0) / reps / ns * 1e9 * ghz;
        }
        printf("%-20s %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f\n", m->name, r[0], r[1], r[2], r[3], r[4], r[5]);
#ifdef WITH_ARMRAL
        if (m->kind == MODK_QAM && m->bits >= 2 && m->bits <= 8) {
            armral_modulation_type at = m->bits == 2 ? ARMRAL_MOD_QPSK : m->bits == 4 ? ARMRAL_MOD_16QAM
                                      : m->bits == 6 ? ARMRAL_MOD_64QAM : ARMRAL_MOD_256QAM;
            double ra[2];
            for (int v = 0; v < 2; v++) {
                int reps = 0;
                double t0 = now(), t1;
                size_t ns = v ? N : (size_t)(N * 8 / 10 / m->bits * 10 / 8);
                do {
                    for (int i = 0; i < 16; i++) {
                        if (v)
                            armral_demodulation(N, 128, at, (const armral_cmplx_int16_t *)y, l8);
                        else
                            armral_modulation((uint32_t)(ns * m->bits), at, pk, (armral_cmplx_int16_t *)y);
                    }
                    reps += 16;
                    t1 = now();
                } while (t1 - t0 < 0.05);
                ra[v] = (t1 - t0) / reps / ns * 1e9 * ghz;
            }
            printf("%-20s %8s %8.2f %8s %8s %8.2f %8s   (ArmRAL)\n", "", "", ra[0], "", "", ra[1], "");
        }
#endif
    }
    return 0;
}
