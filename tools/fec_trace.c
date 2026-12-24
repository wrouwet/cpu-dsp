/* One call of a library kernel between trace_begin() and trace_end(), for
 * instruction-trace cost models (tools/mca_trace.py). Each case runs its
 * call twice (warm-up: graphs, tables and constructions are cached) and
 * marks the second.
 *
 *   fec_trace <case>       fec_trace list
 *
 * Build: aarch64-linux-gnu-gcc -O2 -static -Iinclude tools/fec_trace.c \
 *            build-a64/libnr5g.a -o build-a64/fec_trace
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "lte/lte.h"
#include "dvb/dvb.h"

__attribute__((noinline)) void trace_begin(void) { __asm__ volatile(""); }
__attribute__((noinline)) void trace_end(void) { __asm__ volatile(""); }

static uint32_t rs = 12345;
static uint32_t rnd(void)
{
    rs ^= rs << 13;
    rs ^= rs >> 17;
    rs ^= rs << 5;
    return rs;
}

static uint8_t bits[70000], bits2[70000], bytes[16384];
static int8_t llr[70000], w[70000];

/* noisy LLRs around +-a for bits b */
static void noisy(const uint8_t *b, int n, int a, int spread, int8_t *o)
{
    for (int i = 0; i < n; i++)
        o[i] = (int8_t)((b[i] ? -a : a) + (int)(rnd() % (2 * spread + 1)) - spread);
}

#define TWICE(expr) do { for (int it_ = 0; it_ < 2; it_++) { if (it_) trace_begin(); expr; if (it_) trace_end(); } } while (0)

static int ldpc(int bg, uint32_t Kp, uint32_t E, int iters, int mode)
{
    struct nr5g_ldpc_seg s;
    struct nr5g_ldpc_rm rm;
    static uint8_t c[8448], d[68 * 384], e[30000];
    nr5g_ldpc_segment(Kp, bg, &s);
    nr5g_ldpc_rm_params(&s, 0, E, 2, 0, &rm);
    for (int i = 0; i < s.K; i++)
        c[i] = i < s.K_prime ? rnd() & 1 : 0;
    if (mode == 1) {             /* encoder, bit per byte */
        TWICE(nr5g_ldpc_encode(&s, c, d));
        return 0;
    }
    if (mode == 2) {             /* encoder, packed */
        static uint8_t cp[1056], dp[68 * 48];
        nr5g_pack(c, cp, s.K);
        TWICE(nr5g_ldpc_encode_packed(&s, cp, dp));
        return 0;
    }
    nr5g_ldpc_encode(&s, c, d);
    if (mode == 3) {             /* rate matching, Qm = 4 */
        nr5g_ldpc_rm_params(&s, 0, E, 4, 0, &rm);
        TWICE(nr5g_ldpc_rate_match(&s, &rm, d, e));
        return 0;
    }
    nr5g_ldpc_rate_match(&s, &rm, d, e);
    noisy(e, (int)rm.E, 8, 10, llr);
    if (mode == 4) {             /* rate recovery */
        nr5g_ldpc_rm_params(&s, 0, E, 4, 0, &rm);
        TWICE((memset(w, 0, s.N), nr5g_ldpc_rate_recover(&s, &rm, llr, w)));
        return 0;
    }
    memset(w, 0, s.N);
    nr5g_ldpc_rate_recover(&s, &rm, llr, w);
    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = iters, .offset = 2, .fixed_iter = 1,
                                   .n_rx = rm.E + rm.k0};
    int r = 0;
    TWICE(r = nr5g_ldpc_decode(dec, &s, &cfg, w, bits));
    nr5g_ldpc_dec_free(dec);
    return r;
}

static int turbo(int K, int b8, int iters)
{
    static uint8_t c[6144], d[3 * 6148];
    for (int k = 0; k < K; k++)
        c[k] = rnd() & 1;
    if (iters == 0) {
        TWICE(lte_turbo_encode(K, c, d));
        return 0;
    }
    lte_turbo_encode(K, c, d);
    noisy(d, 3 * (K + 4), 10, 10, w);
    struct lte_turbo_dec *dec = lte_turbo_dec_new();
    lte_turbo_dec_set_bits(dec, b8 ? 8 : 16);
    int r = 0;
    TWICE(r = lte_turbo_decode(dec, K, w, iters, NULL, NULL, bits));
    lte_turbo_dec_free(dec);
    return r;
}

static int polar(int type, int A, int E, int L, int enc)
{
    static uint8_t a[1706], f[8192];
    for (int k = 0; k < A; k++)
        a[k] = rnd() & 1;
#define PENC() (type == 0 ? nr5g_uci_polar_encode(a, A, E, f) \
                : type == 1 ? nr5g_dci_encode(a, A, 0x4321, E, f) : nr5g_pbch_encode(a, f))
    if (enc) {
        TWICE(PENC());
        return 0;
    }
    PENC();
    noisy(f, E, 12, 8, llr);
    struct nr5g_polar_dec *d = nr5g_polar_dec_new(L);
    int r = 0;
    TWICE(r = type == 0 ? nr5g_uci_polar_decode(d, llr, A, E, bits)
              : type == 1 ? nr5g_dci_decode(d, llr, A, 0x4321, E, bits)
                          : nr5g_pbch_decode(d, llr, bits));
    nr5g_polar_dec_free(d);
    return r;
}

static int dvb(int frame, int num, int den, int what)
{
    const struct dvb_code *code = dvb_code_find(1, frame, num, den);
    static uint8_t cw[64800];
    for (uint32_t k = 0; k < code->Kbch; k++)
        bits[k] = rnd() & 1;
    if (what == 0) {
        TWICE(dvb_bch_encode(code, bits, bits2));
        return 0;
    }
    dvb_bch_encode(code, bits, bits2);
    if (what == 1) {
        TWICE((memcpy(cw, bits2, code->Nbch), dvb_bch_decode(code, cw)));
        return 0;
    }
    if (what == 2) {
        TWICE(dvb_ldpc_encode(code, bits2, cw));
        return 0;
    }
    dvb_ldpc_encode(code, bits2, cw);
    if (what == 3) {
        uint8_t pat[8];
        int cols = dvb_bil_pattern(1, frame, "8PSK 3/5", pat);
        TWICE(dvb_bit_interleave(cw, code->N, cols, pat, bits));
        noisy(cw, code->N, 8, 10, llr);
        return 0;
    }
    if (what == 4) {
        uint8_t pat[8];
        int cols = dvb_bil_pattern(1, frame, "8PSK 3/5", pat);
        noisy(cw, code->N, 8, 10, llr);
        TWICE(dvb_bit_deinterleave_llr(llr, code->N, cols, pat, w));
        return 0;
    }
    noisy(cw, code->N, 8, 10, llr);
    struct dvb_ldpc_dec *dd = dvb_ldpc_dec_new();
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 1, .offset = 2, .fixed_iter = 1};
    int r = 0;
    TWICE(r = dvb_ldpc_decode(dd, code, &cfg, llr, bits));
    dvb_ldpc_dec_free(dd);
    return r;
}

static int misc(int what)
{
    uint32_t sink = 0;
    for (int i = 0; i < 70000; i++)
        bits[i] = rnd() & 1;
    for (int i = 0; i < 16384; i++)
        bytes[i] = (uint8_t)rnd();
    switch (what) {
    case 0: TWICE(sink += nr5g_crc(NR5G_CRC24A, bits, 8448)); break;
    case 1: TWICE(sink += nr5g_crc_packed(NR5G_CRC24A, bytes, 1056)); break;
    case 2: TWICE(nr5g_pack(bits, bytes, 25344)); break;
    case 3: TWICE(nr5g_unpack(bytes, bits, 25344)); break;
    case 4: {
        static uint8_t a[16], f[64];
        for (int k = 0; k < 11; k++)
            a[k] = rnd() & 1;
        nr5g_uci_small_encode(a, 11, 2, 64, f);
        noisy(f, 64, 8, 8, llr);
        TWICE(nr5g_uci_small_decode(llr, 11, 2, 64, a));
        break;
    }
    }
    return (int)(sink & 1);
}

static const struct tcase {
    const char *name;
    int kind, a, b, c, d, e;
} cases[] = {
    {"ldpc_bg1_z384_r13", 0, 1, 8448, 25344, 1, 0},
    {"ldpc_bg1_z384_r89", 0, 1, 8448, 9504, 1, 0},
    {"ldpc_bg2_z384_r15", 0, 2, 3840, 19200, 1, 0},
    {"ldpc_bg2_z52_r13", 0, 2, 500, 1500, 1, 0},
    {"ldpc_bg2_z8_r13", 0, 2, 72, 216, 1, 0},
    {"ldpc_enc_bg1_z384", 0, 1, 8448, 25344, 0, 1},
    {"ldpc_encp_bg1_z384", 0, 1, 8448, 25344, 0, 2},
    {"ldpc_enc_bg2_z72", 0, 2, 700, 2100, 0, 1},
    {"ldpc_rm_bg1_z384", 0, 1, 8448, 25344, 0, 3},
    {"ldpc_rr_bg1_z384", 0, 1, 8448, 25344, 0, 4},
    {"turbo_k6144_16", 1, 6144, 0, 1, 0, 0},
    {"turbo_k6144_8", 1, 6144, 1, 1, 0, 0},
    {"turbo_k512_16", 1, 512, 0, 1, 0, 0},
    {"turbo_enc_k6144", 1, 6144, 0, 0, 0, 0},
    {"polar_dci40_l1", 2, 1, 40, 216, 1, 0},
    {"polar_dci40_l8", 2, 1, 40, 216, 8, 0},
    {"polar_pbch_l8", 2, 2, 32, 864, 8, 0},
    {"polar_uci100_l8", 2, 0, 100, 300, 8, 0},
    {"polar_enc_dci40", 2, 1, 40, 216, 8, 1},
    {"dvb_bch_enc_short", 3, 1, 1, 2, 0, 0},
    {"dvb_bch_dec_short", 3, 1, 1, 2, 1, 0},
    {"dvb_ldpc_enc_short", 3, 1, 1, 2, 2, 0},
    {"dvb_bil_short", 3, 1, 1, 2, 3, 0},
    {"dvb_bdil_short", 3, 1, 1, 2, 4, 0},
    {"dvb_ldpc_short_12", 3, 1, 1, 2, 5, 0},
    {"crc24a_bits_8448", 4, 0, 0, 0, 0, 0},
    {"crc24a_packed_1056", 4, 1, 0, 0, 0, 0},
    {"pack_25344", 4, 2, 0, 0, 0, 0},
    {"unpack_25344", 4, 3, 0, 0, 0, 0},
    {"uci_small_11", 4, 4, 0, 0, 0, 0},
};

int main(int argc, char **argv)
{
    const int n = sizeof cases / sizeof cases[0];
    if (argc < 2 || !strcmp(argv[1], "list")) {
        for (int i = 0; i < n; i++)
            printf("%s\n", cases[i].name);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        const struct tcase *t = &cases[i];
        if (strcmp(argv[1], t->name))
            continue;
        int r = 0;
        switch (t->kind) {
        case 0: r = ldpc(t->a, (uint32_t)t->b, (uint32_t)t->c, t->d, t->e); break;
        case 1: r = turbo(t->a, t->b, t->c); break;
        case 2: r = polar(t->a, t->b, t->c, t->d, t->e); break;
        case 3: r = dvb(t->a, t->b, t->c, t->d); break;
        case 4: r = misc(t->a); break;
        }
        printf("%s r %d\n", t->name, r);
        return 0;
    }
    fprintf(stderr, "unknown case %s\n", argv[1]);
    return 1;
}
