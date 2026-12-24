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

static dsp_cf32_t W[64];
static dsp_cs16_t W16[64];
static void setw(void)
{
    for (int k = 0; k < 64; k++) {
        W[k].re = 0.1f * (k % 7) - 0.3f; W[k].im = 0.05f * (k % 5) - 0.1f;
        W16[k].re = (int16_t)(3000 * (k % 7) - 9000); W16[k].im = (int16_t)(1500 * (k % 5) - 3000);
    }
}
#define PC(L, P) static void k_pc_##L##x##P(void) { \
    dsp_ofdm_precode_cf32((const dsp_cf32_t *const *)cfa, L, cfb, P, W, N, 0); }
#define PC16(L, P) static void k_pc16_##L##x##P(void) { \
    dsp_ofdm_precode_cs16((const dsp_cs16_t *const *)csa, L, csb, P, W16, N, 0); }

PC(1, 2) PC(2, 2) PC(2, 4) PC(4, 4) PC(4, 8) PC(1, 4)
PC16(1, 2) PC16(2, 2) PC16(2, 4) PC16(4, 4) PC16(4, 8)
static void k_pc_cb4(void) { dsp_ofdm_pusch_codebook(4, 1, 13, W); dsp_ofdm_precode_cf32((const dsp_cf32_t *const *)cfa, 1, cfb, 4, W, N, 0); }
static void k_lmap4(void) { dsp_ofdm_layer_map_cf32(cfa[0], 4, N / 4, cfb); }
static void k_lmap2(void) { dsp_ofdm_layer_map_cf32(cfa[0], 2, N / 2, cfb); }

/* 273 PRB, 4 layers, DM-RS type 1 at symbols 2 and 11, 2 CDM groups
 * without data (DM-RS symbols carry no data) or 1 (data on odd REs). */
static dsp_ofdm_map_plan *PL;
static dsp_cf32_t *G[4], *D[4], *M[4];
static dsp_cs16_t *G16[4], *D16[4], *M16[4];
static void setup_grid(unsigned type, unsigned ncdm)
{
    dsp_ofdm_pxsch_cfg c;
    memset(&c, 0, sizeof c);
    c.n_prb = 273; c.n_sym = 14; c.dmrs_symbols = (1 << 2) | (1 << 11);
    c.dmrs_type = type; c.n_cdm_no_data = ncdm; c.n_layers = 4;
    for (int l = 0; l < 4; l++) c.dmrs_ports[l] = (uint8_t)(type == 1 ? l : (l < 2 ? l : l + 0));
    if (ncdm == 1) for (int l = 0; l < 4; l++) c.dmrs_ports[l] = (uint8_t)(l & 1);
    PL = dsp_ofdm_map_plan_create(&c);
    for (int l = 0; l < 4; l++) {
        G[l] = calloc(14 * 3276, 8); D[l] = calloc(14 * 3276, 8); M[l] = calloc(2 * 3276, 8);
        G16[l] = calloc(14 * 3276, 4); D16[l] = calloc(14 * 3276, 4); M16[l] = calloc(2 * 3276, 4);
    }
}
static void k_map_t1(void) { for (unsigned l = 0; l < 4; l++) dsp_ofdm_map_cf32(PL, l, D[l], M[l], NULL, G[l], 3276); }
static void k_map16_t1(void) { for (unsigned l = 0; l < 4; l++) dsp_ofdm_map_cs16(PL, l, D16[l], M16[l], NULL, G16[l], 3276); }
static void k_extract(void) { dsp_ofdm_extract_cf32(PL, G[0], 3276, D[0], M, NULL); }
static void k_extract16(void) { dsp_ofdm_extract_cs16(PL, G16[0], 3276, D16[0], M16, NULL); }
static void s_t1c2(void) { setup_grid(1, 2); }
static void s_t1c1(void) { setup_grid(1, 1); }
static void s_t2c1(void) { setup_grid(2, 1); }
static void k_g2f(void) { dsp_cf32_t w = {0.6f, 0.8f}; dsp_ofdm_grid_to_fft_cf32(cfa[0], 3276, 4096, 0, 0, w, cfb[0]); }
static void k_f2g(void) { dsp_cf32_t w = {0.6f, 0.8f}; dsp_ofdm_fft_to_grid_cf32(cfa[0], 3276, 4096, 0, 0, w, cfb[0]); }
static void k_g2f16(void) { dsp_cs16_t w = {19661, 26214}; dsp_ofdm_grid_to_fft_cs16(csa[0], 3276, 4096, 0, 0, w, csb[0]); }
static void k_cp(void) { dsp_ofdm_cp_insert_cf32(cfa[0], 4096, 288, cfb[0]); }
static void k_cp16(void) { dsp_ofdm_cp_insert_cs16(csa[0], 4096, 288, csb[0]); }

struct bcase { const char *name; void (*fn)(void); size_t n_default; const char *unit; int cplx; void (*setup)(void); };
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
    {"precode_cf32_1x2", k_pc_1x2, 3276, "RE", 1},
    {"precode_cf32_2x2", k_pc_2x2, 3276, "RE", 1},
    {"precode_cf32_2x4", k_pc_2x4, 3276, "RE", 1},
    {"precode_cf32_4x4", k_pc_4x4, 3276, "RE", 1},
    {"precode_cf32_4x8", k_pc_4x8, 3276, "RE", 1},
    {"precode_cf32_1x4", k_pc_1x4, 3276, "RE", 1},
    {"precode_cf32_cb1x4", k_pc_cb4, 3276, "RE", 1},
    {"precode_cs16_1x2", k_pc16_1x2, 3276, "RE", 1},
    {"precode_cs16_2x2", k_pc16_2x2, 3276, "RE", 1},
    {"precode_cs16_2x4", k_pc16_2x4, 3276, "RE", 1},
    {"precode_cs16_4x4", k_pc16_4x4, 3276, "RE", 1},
    {"precode_cs16_4x8", k_pc16_4x8, 3276, "RE", 1},
    {"layer_map_cf32_4", k_lmap4, 13104, "symbol", 1},
    {"layer_map_cf32_2", k_lmap2, 13104, "symbol", 1},
    {"map_slot_t1c2_cf32", k_map_t1, 4 * 14 * 3276, "RE", 0, s_t1c2},
    {"map_slot_t1c1_cf32", k_map_t1, 4 * 14 * 3276, "RE", 0, s_t1c1},
    {"map_slot_t2c1_cf32", k_map_t1, 4 * 14 * 3276, "RE", 0, s_t2c1},
    {"map_slot_t1c2_cs16", k_map16_t1, 4 * 14 * 3276, "RE", 0, s_t1c2},
    {"extract_slot_t1c1_cf32", k_extract, 14 * 3276, "RE", 0, s_t1c1},
    {"extract_slot_t2c1_cf32", k_extract, 14 * 3276, "RE", 0, s_t2c1},
    {"extract_slot_t1c1_cs16", k_extract16, 14 * 3276, "RE", 0, s_t1c1},
    {"grid_to_fft_cf32", k_g2f, 4096, "bin", 1},
    {"fft_to_grid_cf32", k_f2g, 4096, "bin", 1},
    {"grid_to_fft_cs16", k_g2f16, 4096, "bin", 1},
    {"cp_insert_cf32", k_cp, 4384, "sample", 1},
    {"cp_insert_cs16", k_cp16, 4384, "sample", 1},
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
    if (c->setup) c->setup();
    setw();
    const char *tu = getenv("OFDM_TUNE");
    if (tu) dsp_ofdm_set_tuning(atoi(tu));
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
