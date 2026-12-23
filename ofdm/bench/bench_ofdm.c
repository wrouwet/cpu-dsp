/* Benchmarks for libdsp_ofdm.
 *
 *   ofdm_bench <case> [n]           one call between two marker() calls
 *                                   (for ofdm/tools/mca_trace.py under qemu)
 *   ofdm_bench --time <case> [n]    wall-clock timing on real hardware
 *   ofdm_bench --list
 *
 * Pin to one core (taskset -c N) and state CPU, clock and compiler when
 * reporting times. Never time under qemu.
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/ofdm.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static size_t N;
static uint8_t *u8a, *u8b;
static dsp_cf32_t *cfa[16], *cfb[16];
static dsp_cs16_t *csa[16], *csb[16];

static void k_gold_words(void) { dsp_seq_gold_words(0x12345678, 0, (uint64_t *)u8a, N / 64); }
static void k_gold_packed(void) { dsp_seq_gold_packed(0x12345678, 0, u8a, N); }
static void k_gold_bits(void) { dsp_seq_gold_bits(0x12345678, 0, u8a, N); }
static void k_gold_init(void) { dsp_seq_gold_state g; dsp_seq_gold_init(&g, 0x12345678, 0); __asm__ volatile("" :: "r"(&g) : "memory"); }
static void k_gold_init_off(void) { dsp_seq_gold_state g; dsp_seq_gold_init(&g, 0x12345678, 100003); __asm__ volatile("" :: "r"(&g) : "memory"); }
static void k_scramble_bits(void) { dsp_seq_scramble_bits(0x12345678, 0, u8a, u8b, N); }
static void k_scramble_packed(void) { dsp_seq_scramble_packed(0x12345678, 0, u8a, u8b, N); }
static void k_descramble_llr(void) { dsp_seq_descramble_llr(0x12345678, 0, (int8_t *)u8a, (int8_t *)u8b, N); }
static void k_qpsk_cf32(void) { dsp_seq_qpsk_cf32(0x12345678, 0, 0.7071f, cfa[0], N / 2); }
static void k_qpsk_cs16(void) { dsp_seq_qpsk_cs16(0x12345678, 0, 23170, csa[0], N / 2); }

struct bcase { const char *name; void (*fn)(void); size_t n_default; const char *unit; int cplx; };
static const struct bcase cases[] = {
    {"gold_words", k_gold_words, 10240, "bit", 0},
    {"gold_packed", k_gold_packed, 10240, "bit", 0},
    {"gold_bits", k_gold_bits, 10240, "bit", 0},
    {"gold_init", k_gold_init, 1, "call", 0},
    {"gold_init_offset", k_gold_init_off, 1, "call", 0},
    {"scramble_bits", k_scramble_bits, 10240, "bit", 0},
    {"scramble_packed", k_scramble_packed, 10240, "bit", 0},
    {"descramble_llr", k_descramble_llr, 10240, "LLR", 0},
    {"qpsk_cf32", k_qpsk_cf32, 10240, "bit", 0},
    {"qpsk_cs16", k_qpsk_cs16, 10240, "bit", 0},
};
#define NCASES (sizeof cases / sizeof cases[0])

/* Small buffers with cheap integer fills: the qemu trace logs every
 * instruction before the marker too. */
static void alloc_buffers(int cplx)
{
    size_t bytes = N + 4096;
    u8a = aligned_alloc(64, bytes); u8b = aligned_alloc(64, bytes);
    uint32_t x = 1;
    for (size_t i = 0; i < bytes; i++) { x = x * 1103515245u + 12345u; u8a[i] = (uint8_t)(x >> 24) & 1; u8b[i] = 0; }
    if (!cplx) return;
    size_t ns = N + 64;
    for (int i = 0; i < 16; i++) {
        cfa[i] = aligned_alloc(64, ns * 8); cfb[i] = aligned_alloc(64, ns * 8);
        csa[i] = aligned_alloc(64, ns * 4); csb[i] = aligned_alloc(64, ns * 4);
        for (size_t k = 0; k < ns; k++) {
            x = x * 1103515245u + 12345u;
            cfa[i][k].re = (float)((int)(x >> 20) - 2048) * (1.0f / 2048);
            cfa[i][k].im = (float)((int)((x >> 8) & 4095) - 2048) * (1.0f / 2048);
            csa[i][k].re = (int16_t)((x >> 16) & 0x3fff); csa[i][k].im = (int16_t)(x & 0x3fff);
        }
        memset(cfb[i], 0, ns * 8); memset(csb[i], 0, ns * 4);
    }
}

int main(int argc, char **argv)
{
    int timing = 0;
    if (argc > 1 && !strcmp(argv[1], "--list")) {
        for (size_t i = 0; i < NCASES; i++) printf("%-24s n=%zu per %s\n", cases[i].name, cases[i].n_default, cases[i].unit);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--time")) { timing = 1; argv++; argc--; }
    if (argc < 2) { fprintf(stderr, "usage: ofdm_bench [--time] <case> [n] | --list\n"); return 2; }
    const struct bcase *c = NULL;
    for (size_t i = 0; i < NCASES; i++) if (!strcmp(cases[i].name, argv[1])) c = &cases[i];
    if (!c) { fprintf(stderr, "unknown case %s\n", argv[1]); return 2; }
    N = argc > 2 ? (size_t)strtoul(argv[2], 0, 0) : c->n_default;
    alloc_buffers(c->cplx);
    c->fn();                       /* warm-up (and table build) */
    if (!timing) {
        marker();
        c->fn();
        marker();
        return 0;
    }
    struct timespec t0, t1;
    long reps = 1;
    double dt;
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (long r = 0; r < reps; r++) c->fn();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        dt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
        if (dt > 0.2) break;
        reps *= 2;
    }
    double per = dt / reps;
    printf("%-24s n=%zu  %.3f us/call  %.4f ns/%s\n", c->name, N, per * 1e6, per * 1e9 / N, c->unit);
    return 0;
}
