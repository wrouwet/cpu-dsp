/* One library call between two marker() calls, for tools/trace_mca.py
 * (qemu instruction trace -> llvm-mca). AArch64, static.
 *
 *   trace_modem <op> <scheme> <nsym>
 *   op: map_cf32 map_cs16 cf32_i8 cf32_i16 cs16_i8 cs16_i16 cs16_i8_sinr
 *       hard_cs16 descr_cs16_i8, and with -DWITH_ARMRAL armral_mod armral_demod
 *   scheme: qpsk 16qam 64qam 256qam 1024qam bpsk pi2bpsk, or a DVB MODCOD
 *       name such as "32APSK 3/4" (normal frame).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/modem.h"
#ifdef WITH_ARMRAL
#include "armral.h"
#endif

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static const dsp_mod_t *find(const char *s)
{
    const char *n[] = {"pi2bpsk", "bpsk", "qpsk", "16qam", "64qam", "256qam", "1024qam"};
    for (int i = 0; i < 7; i++)
        if (!strcmp(s, n[i]))
            return dsp_mod_nr(i);
    return dsp_mod_dvb(0, s);
}

int main(int argc, char **argv)
{
    if (argc != 4)
        return 2;
    const char *op = argv[1];
    const dsp_mod_t *m = find(argv[2]);
    const size_t n = (size_t)atoi(argv[3]);
    if (!m)
        return 2;
    const int q = dsp_mod_bits(m);
    uint8_t *bits = malloc(n * q), *pk = calloc(n * q / 8 + 8, 1), *hb = malloc(n * q), *c = malloc(n * q / 8 + 8);
    dsp_cf32_t *x = malloc(n * sizeof *x);
    dsp_cs16_t *y = malloc(n * sizeof *y);
    int8_t *l8 = malloc(n * q);
    int16_t *l16 = malloc(n * q * 2);
    float *sinr = malloc(n * sizeof *sinr);
    srand(1);
    for (size_t i = 0; i < n * q; i++) {
        bits[i] = (uint8_t)(rand() & 1);
        pk[i / 8] |= (uint8_t)(bits[i] << (7 - i % 8));
    }
    for (size_t i = 0; i < n * q / 8 + 8; i++)
        c[i] = (uint8_t)rand();
    dsp_mod_map_cf32(m, bits, n, x);
    for (size_t i = 0; i < n; i++) {
        x[i].re += (rand() % 2001 - 1000) * 5e-5f;
        x[i].im += (rand() % 2001 - 1000) * 5e-5f;
        y[i].re = (int16_t)(x[i].re * 8192);
        y[i].im = (int16_t)(x[i].im * 8192);
        sinr[i] = 50.0f + (float)(rand() % 100);
    }
    const float n0 = 0.02f;
#ifdef WITH_ARMRAL
    armral_modulation_type at = q == 2 ? ARMRAL_MOD_QPSK : q == 4 ? ARMRAL_MOD_16QAM : q == 6 ? ARMRAL_MOD_64QAM
                                                                                              : ARMRAL_MOD_256QAM;
    armral_cmplx_int16_t *ay = (armral_cmplx_int16_t *)y;
#endif
    for (int rep = 0; rep < 2; rep++) {   /* warm up, then the traced call */
        if (rep)
            marker();
        if (!strcmp(op, "map_cf32")) dsp_mod_map_packed_cf32(m, pk, n, x);
        else if (!strcmp(op, "map_cs16")) dsp_mod_map_packed_cs16(m, pk, n, y);
        else if (!strcmp(op, "cf32_i8")) dsp_demod_llr_cf32_i8(m, x, n, n0, NULL, l8);
        else if (!strcmp(op, "cf32_i16")) dsp_demod_llr_cf32_i16(m, x, n, n0, NULL, l16);
        else if (!strcmp(op, "cs16_i8")) dsp_demod_llr_cs16_i8(m, y, n, n0, NULL, l8);
        else if (!strcmp(op, "cs16_i16")) dsp_demod_llr_cs16_i16(m, y, n, n0, NULL, l16);
        else if (!strcmp(op, "cs16_i8_sinr")) dsp_demod_llr_cs16_i8(m, y, n, 0, sinr, l8);
        else if (!strcmp(op, "cf32_i8_sinr")) dsp_demod_llr_cf32_i8(m, x, n, 0, sinr, l8);
        else if (!strcmp(op, "descr_cs16_i8")) dsp_demod_llr_cs16_i8_descr(m, y, n, n0, NULL, c, l8);
        else if (!strcmp(op, "hard_cs16")) dsp_demod_hard_cs16(m, y, n, hb);
#ifdef WITH_ARMRAL
        else if (!strcmp(op, "armral_mod")) armral_modulation((uint32_t)(n * q), at, pk, ay);
        else if (!strcmp(op, "armral_demod")) armral_demodulation((uint32_t)n, 128, at, ay, l8);
#endif
        else return 2;
        if (rep)
            marker();
    }
    return 0;
}
