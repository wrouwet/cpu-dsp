/* Sequences: bit-exact against references written from the spec text. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/ofdm.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; if (fails < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}

/* TS 38.211 5.2.1, literally. */
static void ref_gold(uint32_t c_init, size_t offset, size_t n, uint8_t *c)
{
    size_t len = 1600 + offset + n + 31;
    uint8_t *x1 = calloc(len, 1), *x2 = calloc(len, 1);
    x1[0] = 1;
    for (int i = 0; i < 31; i++) x2[i] = (c_init >> i) & 1;
    for (size_t k = 0; k + 31 < len; k++) {
        x1[k + 31] = (x1[k + 3] + x1[k]) % 2;
        x2[k + 31] = (x2[k + 3] + x2[k + 2] + x2[k + 1] + x2[k]) % 2;
    }
    for (size_t i = 0; i < n; i++) c[i] = (x1[i + offset + 1600] + x2[i + offset + 1600]) % 2;
    free(x1); free(x2);
}

static void test_gold(void)
{
    static const size_t offs[] = {0, 1, 7, 63, 64, 65, 127, 128, 200, 1000, 4095, 4096,
                                  4097, 6000, 12345, 100000, 1u << 20};
    static const size_t lens[] = {1, 7, 8, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 3000};
    uint8_t *ref = malloc(4000), *o = malloc(4000), *in = malloc(4000), *o2 = malloc(4000);
    uint64_t w[64];
    int tests = 0;
    for (int it = 0; it < 120; it++) {
        uint32_t ci = rnd() & 0x7fffffff;
        if (it == 0) ci = 0;
        if (it == 1) ci = 0x7fffffff;
        size_t off = offs[it % (sizeof offs / sizeof offs[0])];
        size_t n = lens[(it / 3) % (sizeof lens / sizeof lens[0])];
        if (it > 100) off = rnd() % 70000;
        ref_gold(ci, off, n, ref);
        /* words */
        size_t nw = (n + 63) / 64;
        dsp_seq_gold_words(ci, off, w, nw);
        int ok = 1;
        for (size_t i = 0; i < n; i++) ok &= ((w[i / 64] >> (i % 64)) & 1) == ref[i];
        CHECK(ok, "words c_init=%u off=%zu n=%zu", ci, off, n);
        /* streaming in odd chunks */
        dsp_seq_gold_state g;
        dsp_seq_gold_init(&g, ci, off);
        uint64_t w2[64];
        size_t done = 0;
        while (done < nw) {
            size_t k = 1 + rnd() % 5;
            if (k > nw - done) k = nw - done;
            dsp_seq_gold_next(&g, w2 + done, k);
            done += k;
        }
        CHECK(!memcmp(w, w2, nw * 8), "stream c_init=%u off=%zu", ci, off);
        /* bits / mask / pm1 */
        dsp_seq_gold_bits(ci, off, o, n);
        CHECK(!memcmp(o, ref, n), "bits c_init=%u off=%zu n=%zu", ci, off, n);
        dsp_seq_gold_mask(ci, off, o, n);
        ok = 1;
        for (size_t i = 0; i < n; i++) ok &= o[i] == (ref[i] ? 0xff : 0);
        CHECK(ok, "mask");
        dsp_seq_gold_pm1(ci, off, (int8_t *)o, n);
        ok = 1;
        for (size_t i = 0; i < n; i++) ok &= (int8_t)o[i] == (ref[i] ? -1 : 1);
        CHECK(ok, "pm1");
        /* packed */
        memset(o, 0xaa, 600);
        dsp_seq_gold_packed(ci, off, o, n);
        ok = 1;
        for (size_t i = 0; i < (n + 7) / 8 * 8; i++)
            ok &= ((o[i / 8] >> (7 - i % 8)) & 1) == (i < n ? ref[i] : 0);
        CHECK(ok, "packed c_init=%u off=%zu n=%zu", ci, off, n);
        /* scrambling */
        for (size_t i = 0; i < n; i++) in[i] = rnd() & 1;
        dsp_seq_scramble_bits(ci, off, in, o, n);
        ok = 1;
        for (size_t i = 0; i < n; i++) ok &= o[i] == (in[i] ^ ref[i]);
        CHECK(ok, "scramble bits");
        memcpy(o2, in, n);
        dsp_seq_scramble_bits(ci, off, o2, o2, n);
        CHECK(!memcmp(o, o2, n), "scramble bits in place");
        for (size_t i = 0; i < (n + 7) / 8; i++) in[i] = (uint8_t)rnd();
        dsp_seq_scramble_packed(ci, off, in, o, n);
        ok = 1;
        for (size_t i = 0; i < (n + 7) / 8 * 8; i++) {
            unsigned b = (in[i / 8] >> (7 - i % 8)) & 1, e = i < n ? b ^ ref[i] : b;
            ok &= ((o[i / 8] >> (7 - i % 8)) & 1) == e;
        }
        CHECK(ok, "scramble packed");
        int8_t *li = (int8_t *)in, *lo = (int8_t *)o;
        for (size_t i = 0; i < n; i++) li[i] = (int8_t)((int)(rnd() % 255) - 127);
        dsp_seq_descramble_llr(ci, off, li, lo, n);
        ok = 1;
        for (size_t i = 0; i < n; i++) ok &= lo[i] == (ref[i] ? -li[i] : li[i]);
        CHECK(ok, "llr c_init=%u off=%zu n=%zu", ci, off, n);
        /* QPSK */
        size_t ns = n / 2;
        dsp_cf32_t *q = (dsp_cf32_t *)malloc(ns * sizeof *q + 8);
        dsp_seq_qpsk_cf32(ci, off, 0.70710678f, q, ns);
        ok = 1;
        for (size_t m = 0; m < ns; m++)
            ok &= q[m].re == (ref[2 * m] ? -0.70710678f : 0.70710678f) &&
                  q[m].im == (ref[2 * m + 1] ? -0.70710678f : 0.70710678f);
        CHECK(ok, "qpsk cf32 n=%zu", ns);
        dsp_cs16_t *qs = (dsp_cs16_t *)q;
        dsp_seq_qpsk_cs16(ci, off, 23170, qs, ns);
        ok = 1;
        for (size_t m = 0; m < ns; m++)
            ok &= qs[m].re == (ref[2 * m] ? -23170 : 23170) && qs[m].im == (ref[2 * m + 1] ? -23170 : 23170);
        CHECK(ok, "qpsk cs16 n=%zu", ns);
        free(q);
        tests++;
    }
    printf("gold: %d configurations x 11 output forms\n", tests);
    free(ref); free(o); free(in); free(o2);
}

/* Sionna's generate_prng_seq vectors (tools/gen_seq_vectors.py). */
static void test_gold_vectors(const char *dir)
{
    char path[512];
    snprintf(path, sizeof path, "%s/gold_sionna.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { printf("gold vectors: %s missing, skipped\n", path); return; }
    unsigned ci, n, cnt = 0;
    static char line[70000];
    uint8_t *o = malloc(70000);
    while (fscanf(f, "%u %u %69999s", &ci, &n, line) == 3) {
        dsp_seq_gold_bits(ci, 0, o, n);
        int ok = strlen(line) == n;
        for (unsigned i = 0; ok && i < n; i++) ok &= o[i] == (uint8_t)(line[i] - '0');
        CHECK(ok, "sionna vector c_init=%u n=%u", ci, n);
        cnt++;
    }
    fclose(f);
    free(o);
    printf("gold: %u Sionna vectors\n", cnt);
}

void test_sequences(const char *dir);

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "ofdm/test/vectors";
    /* both kernel sets: the generated A55 assembly and the compiled loops */
    for (int tune = 0; tune <= 1; tune++) {
        dsp_ofdm_set_tuning(tune);
        printf("tuning %s:\n", tune ? "A78 (compiled NEON)" : "A55 (generated assembly on AArch64)");
        test_gold();
        test_gold_vectors(dir);
    }
    dsp_ofdm_set_tuning(DSP_OFDM_TUNE_AUTO);
    test_sequences(dir);
    printf(fails ? "test_seq: %d FAILURES\n" : "test_seq: all passed\n", fails);
    return fails != 0;
}

#include "test_seq_ref.h"
