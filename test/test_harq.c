/* HARQ soft combining: soft-buffer extent against a brute-force walk,
 * chase combining, incremental-redundancy gain (LDPC and turbo), limited
 * buffer rate matching, and n_rx row skipping giving identical decisions. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "lte/lte.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static double gauss(void)
{
    double u = (rnd() + 1.0) / 4294967297.0, v = (rnd() + 1.0) / 4294967297.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
static int8_t sat8(long v) { return v > 127 ? 127 : v < -127 ? -127 : (int8_t)v; }
static void channel(const uint8_t *b, uint32_t n, double esn0, int8_t *llr)
{
    double sigma = sqrt(1.0 / pow(10, esn0 / 10));
    for (uint32_t i = 0; i < n; i++)
        llr[i] = sat8(lrint(8 * ((b[i] ? -1 : 1) + sigma * gauss()) / (sigma * sigma)));
}

static int8_t w[68 * 384], w2[68 * 384], el[80000];
static uint8_t c[8448], d[68 * 384], e[80000], out[8448], out2[8448];

static void check_extent(void)
{
    static const uint32_t Bs[] = {200, 1000, 3000, 3824, 5000, 8448, 20000};
    int n = 0;
    for (int it = 0; it < 600; it++) {
        uint32_t B = Bs[rnd() % 7] + rnd() % 300;
        int bg = 1 + (rnd() & 1);
        struct nr5g_ldpc_seg s;
        if (nr5g_ldpc_segment(B, bg, &s)) continue;
        int Qm = 2 << (rnd() % 4);                       /* 2, 4, 8, 16 -> clamp */
        if (Qm > 8) Qm = 6;
        uint32_t E = (s.K_prime / 4 + rnd() % (2 * s.N)) / Qm * Qm;
        if (E > sizeof el) continue;
        uint32_t Nref = (rnd() & 3) == 0 ? s.K + rnd() % (s.N - s.K) : 0;
        struct nr5g_ldpc_rm rm;
        nr5g_ldpc_rm_params(&s, rnd() & 3, E, Qm, Nref, &rm);
        memset(w, 0, s.N);
        memset(el, 1, E);
        nr5g_ldpc_rate_recover(&s, &rm, el, w);
        uint32_t flo = s.K_prime - 2 * s.Z, fhi = s.K - 2 * s.Z, ext = 0, beyond = 0;
        for (uint32_t i = 0; i < s.N; i++)
            if (w[i] && (i < flo || i >= fhi)) {
                ext = i + 1;
                beyond += i >= rm.Ncb;
            }
        uint32_t got = nr5g_ldpc_rx_extent(&s, &rm, 0);
        CHECK(got == ext, "extent bg%d Z=%d F=%d E=%u k0=%u Ncb=%u: %u, walk %u",
              bg, s.Z, s.F, E, rm.k0, rm.Ncb, got, ext);
        CHECK(!beyond, "soft buffer written beyond Ncb=%u", rm.Ncb);
        CHECK(nr5g_ldpc_rx_extent(&s, &rm, s.N) == s.N, "extent keeps prev");
        n++;
    }
    printf("extent: %d configurations\n", n);
}

static void check_chase(void)
{
    struct nr5g_ldpc_seg s;
    nr5g_ldpc_segment(4000, 1, &s);
    struct nr5g_ldpc_rm rm;
    nr5g_ldpc_rm_params(&s, 2, 7000, 4, 0, &rm);
    for (uint32_t i = 0; i < rm.E; i++) el[i] = (int8_t)(rnd() % 255 - 127);
    memset(w, 0, s.N); memset(w2, 0, s.N);
    nr5g_ldpc_rate_recover(&s, &rm, el, w);
    nr5g_ldpc_rate_recover(&s, &rm, el, w2);
    nr5g_ldpc_rate_recover(&s, &rm, el, w2);
    uint32_t flo = s.K_prime - 2 * s.Z, fhi = s.K - 2 * s.Z, bad = 0;
    for (uint32_t i = 0; i < s.N; i++)
        if ((i < flo || i >= fhi) && w2[i] != sat8(2 * w[i])) bad++;
    CHECK(!bad, "chase combining: %u positions differ from 2x", bad);
}

/* rv0 alone fails at this SNR; rv0 + rv2 (incremental redundancy) decodes.
 * Also: n_rx from nr5g_ldpc_rx_extent gives the same bits as n_rx = N. */
static void check_ir_ldpc(void)
{
    struct nr5g_ldpc_seg s;
    nr5g_ldpc_segment(8448, 1, &s);
    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
    const uint32_t E = 12672;                            /* R = 2/3, QPSK */
    int ok1 = 0, ok2 = 0, same = 0, frames = 20;
    for (int f = 0; f < frames; f++) {
        for (int i = 0; i < s.K_prime; i++) c[i] = rnd() & 1;
        memset(c + s.K_prime, 0, s.F);
        nr5g_ldpc_encode(&s, c, d);
        memset(w, 0, s.N);
        uint32_t nrx = 0;
        const int rvs[2] = {0, 2};
        for (int t = 0; t < 2; t++) {
            struct nr5g_ldpc_rm rm;
            nr5g_ldpc_rm_params(&s, rvs[t], E, 2, 0, &rm);
            nr5g_ldpc_rate_match(&s, &rm, d, e);
            channel(e, E, 1.0, el);
            nr5g_ldpc_rate_recover(&s, &rm, el, w);
            nrx = nr5g_ldpc_rx_extent(&s, &rm, nrx);
            struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 10, .offset = 2, .n_rx = nrx};
            int it = nr5g_ldpc_decode(dec, &s, &cfg, w, out);
            cfg.n_rx = 0;
            nr5g_ldpc_decode(dec, &s, &cfg, w, out2);
            same += !memcmp(out, out2, s.K_prime);
            (void)it;                    /* a stack accepts on the CRC, not the convergence flag */
            int ok = !memcmp(out, c, s.K_prime);
            if (t == 0) ok1 += ok; else ok2 += ok;
        }
    }
    nr5g_ldpc_dec_free(dec);
    printf("LDPC IR, BG1 K'=8448 E=12672 QPSK 1.0 dB: rv0 %d/%d decoded, rv0+rv2 %d/%d\n",
           ok1, frames, ok2, frames);
    CHECK(ok1 <= frames / 4 && ok2 == frames, "IR combining gain missing");
    CHECK(same == 2 * frames, "n_rx extent changed decisions (%d/%d same)", same, 2 * frames);
}

static void check_lbrm(void)
{
    CHECK(nr5g_ldpc_lbrm_nref(10000, 2) == 7500, "lbrm nref");
    struct nr5g_ldpc_seg s;
    nr5g_ldpc_segment(8448, 1, &s);
    uint32_t nref = nr5g_ldpc_lbrm_nref(8448, 1);                     /* 12672 < N */
    struct nr5g_ldpc_rm rm;
    nr5g_ldpc_rm_params(&s, 3, 9000, 2, nref, &rm);
    CHECK(rm.Ncb == nref, "Ncb %u != N_ref %u", rm.Ncb, nref);
    CHECK(nr5g_ldpc_rx_extent(&s, &rm, 0) <= rm.Ncb, "extent beyond Ncb");
}

static int8_t tw[3 * 6148], tw2[3 * 6148];
static uint8_t td[3 * 6148], tc[6144], to[6144];
static void check_turbo(void)
{
    /* N_soft 250368 (category 1), K_C 1, K_MIMO 1, M 8, C 1, K = 6144. */
    uint32_t Kw = 3 * 32 * ((6144 + 4 + 31) / 32);
    CHECK(lte_turbo_ncb(250368, 1, 1, 8, 1, Kw) == 31296 || lte_turbo_ncb(250368, 1, 1, 8, 1, Kw) == Kw,
          "lte_turbo_ncb");
    CHECK(lte_turbo_ncb(250368, 1, 2, 8, 1, Kw) == 15648, "lte_turbo_ncb limit: %u",
          lte_turbo_ncb(250368, 1, 2, 8, 1, Kw));
    const int K = 6144;
    struct lte_turbo_dec *dec = lte_turbo_dec_new();
    int ok1 = 0, ok2 = 0, frames = 6;
    for (int f = 0; f < frames; f++) {
        for (int i = 0; i < K; i++) tc[i] = rnd() & 1;
        lte_turbo_encode(K, tc, td);
        memset(tw, 0, sizeof tw);
        for (int t = 0; t < 2; t++) {
            struct lte_rm rm;
            lte_turbo_rm_params(K, 0, t ? 2 : 0, 9216, 15648, &rm);      /* R = 2/3, limited buffer */
            lte_turbo_rate_match(&rm, td, e);
            channel(e, 9216, 0.5, el);
            lte_turbo_rate_recover(&rm, el, tw);
            lte_turbo_decode(dec, K, tw, 6, NULL, NULL, to);
            int ok = !memcmp(to, tc, K);
            if (t == 0) ok1 += ok; else ok2 += ok;
            if (t == 0 && f == 0) {                                     /* chase: same rv twice = 2x */
                memset(tw2, 0, sizeof tw2);
                lte_turbo_rate_recover(&rm, el, tw2);
                lte_turbo_rate_recover(&rm, el, tw2);
                int bad = 0;
                for (int i = 0; i < 3 * (K + 4); i++)
                    if (tw[i] != 127 && tw2[i] != sat8(2 * tw[i])) bad++;
                CHECK(!bad, "turbo chase combining: %d positions", bad);
            }
        }
    }
    lte_turbo_dec_free(dec);
    printf("turbo IR, K=6144 E=9216 QPSK 0.5 dB, N_cb=15648: rv0 %d/%d decoded, rv0+rv2 %d/%d\n",
           ok1, frames, ok2, frames);
    CHECK(ok1 <= frames / 2 && ok2 == frames, "turbo IR combining gain missing");
}

int main(void)
{
    check_extent();
    check_chase();
    check_lbrm();
    check_ir_ldpc();
    check_turbo();
    printf(fails ? "harq: %d FAILED\n" : "harq: all passed\n", fails);
    return fails != 0;
}
