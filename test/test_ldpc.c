/* LDPC unit tests: parity of encoder output against the spec table for every
 * (BG, Z), noiseless decode, NEON vs scalar bit-exactness, rate matching. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"
#include "ldpc_int.h"

extern int ldpc_simd_width_cap;
int ldpc_decode_scalar(const struct ldpc_graph *g, const struct nr5g_ldpc_dec_cfg *cfg,
                       uint32_t n_rx, const int8_t *w, uint8_t *c, int8_t *a, int8_t *c2v,
                       int8_t *h1, int W);

static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rng = 0x123456789abcdefull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng >> 32; }
static double gauss(void)
{
    double u = (rnd() + 1.0) / 4294967297.0, v = (rnd() + 1.0) / 4294967297.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

static void make_seg(int bg, int Z, struct nr5g_ldpc_seg *s)
{
    memset(s, 0, sizeof *s);
    s->bg = bg;
    s->Z = Z;
    s->i_ls = ldpc_lift_index(Z);
    s->C = 1;
    s->K = (bg == 1 ? 22 : 10) * Z;
    s->K_prime = s->K;
    s->N = (bg == 1 ? 66 : 50) * Z;
}

static int parity_ok(const struct nr5g_ldpc_seg *s, const uint8_t *c, const uint8_t *d)
{
    int Z = s->Z, kb = s->bg == 1 ? 22 : 10, cols = s->bg == 1 ? 68 : 52;
    const struct nr5g_bg_edge *t = s->bg == 1 ? nr5g_bg1_edges : nr5g_bg2_edges;
    int nnz = s->bg == 1 ? NR5G_BG1_NNZ : NR5G_BG2_NNZ, rows = s->bg == 1 ? 46 : 42;
    static uint8_t cw[68 * 384], syn[46 * 384];
    memcpy(cw, c, kb * Z);
    memcpy(cw + kb * Z, d + (kb - 2) * Z, (cols - kb) * Z);
    memset(syn, 0, rows * Z);
    for (int n = 0; n < nnz; n++) {
        int sh = t[n].v[s->i_ls] % Z;
        for (int i = 0; i < Z; i++)
            syn[t[n].row * Z + i] ^= cw[t[n].col * Z + (i + sh) % Z];
    }
    for (int i = 0; i < rows * Z; i++)
        if (syn[i])
            return 0;
    return 1;
}

static const int zlist[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24,
    26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120, 128, 144,
    160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384};
#define NZ (int)(sizeof zlist / sizeof zlist[0])

int main(void)
{
    static uint8_t c[8448], d[68 * 384], out[8448];
    static int8_t w[68 * 384 + 64], a[26 * 384], c2v[316 * 384], h1[42 * 384];
    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();

    /* CRC sanity: CRC of message + its CRC is zero. */
    for (int t = NR5G_CRC24A; t <= NR5G_CRC6; t++) {
        uint8_t m[100];
        for (int i = 0; i < 70; i++)
            m[i] = rnd() & 1;
        int L = nr5g_crc_attach(t, m, 70);
        CHECK(nr5g_crc(t, m, 70 + L) == 0, "crc type %d", t);
    }

    int nenc = 0, ndec = 0, nexact = 0, npk = 0;
    for (int bg = 1; bg <= 2; bg++)
        for (int zi = 0; zi < NZ; zi++) {
            struct nr5g_ldpc_seg s;
            make_seg(bg, zlist[zi], &s);
            for (int rep = 0; rep < 2; rep++) {
                for (int i = 0; i < s.K; i++)
                    c[i] = rnd() & 1;
                nr5g_ldpc_encode(&s, c, d);
                CHECK(parity_ok(&s, c, d), "parity bg%d Z=%d", bg, s.Z);
                nenc++;
                /* Packed encoder == byte encoder, padding bits cleared. */
                static uint8_t cp[8448 / 8 + 1], dp[68 * 384 / 8 + 2], dq[68 * 384 / 8 + 2];
                nr5g_pack(c, cp, s.K);
                memset(dp, 0xa5, sizeof dp);
                nr5g_ldpc_encode_packed(&s, cp, dp);
                nr5g_pack(d, dq, s.N);
                CHECK(!memcmp(dp, dq, (s.N + 7) / 8) && dp[(s.N + 7) / 8] == 0xa5,
                      "packed bg%d Z=%d", bg, s.Z);
                npk++;
            }
            /* Noiseless: punctured columns start at 0, so up to two iterations. */
            for (uint32_t i = 0; i < s.N; i++)
                w[i] = d[i] ? -64 : 64;
            struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 10, .offset = 2};
            int it = nr5g_ldpc_decode(dec, &s, &cfg, w, out);
            CHECK(it >= 1 && it <= 2 && !memcmp(out, c, s.K), "noiseless bg%d Z=%d it=%d", bg, s.Z, it);
            ndec++;
            /* Noisy, rate ~1/3 BPSK at Eb/N0 ~ 1.5 dB, 12% of rows cut: NEON == scalar. */
            const struct ldpc_graph *g = ldpc_graph(bg, s.Z);
            for (int rep = 0; rep < 3; rep++) {
                double sigma = 0.9 + 0.1 * rep;
                for (uint32_t i = 0; i < s.N; i++) {
                    double y = (d[i] ? -1 : 1) + sigma * gauss();
                    int q = (int)lrint(y * 2 / (sigma * sigma) * 8);
                    w[i] = q > 127 ? 127 : q < -127 ? -127 : q;
                }
                uint32_t n_rx = rep == 2 ? s.N * 7 / 8 : 0;
                if (n_rx)
                    memset(w + n_rx, 0, s.N - n_rx);
                struct nr5g_ldpc_dec_cfg cf = {.max_iter = 8, .offset = 3, .n_rx = n_rx};
                static uint8_t o1[8448], o2[8448];
                int r2 = ldpc_decode_scalar(g, &cf, n_rx ? n_rx : s.N, w, o2, a, c2v, h1, 16);
                for (int cap = 16; cap >= 0; cap -= 16) {   /* 16 lanes, then widest */
                    ldpc_simd_width_cap = cap;
                    int r1 = nr5g_ldpc_decode(dec, &s, &cf, w, o1);
                    CHECK(r1 == r2 && !memcmp(o1, o2, s.K), "exact bg%d Z=%d rep%d cap%d it %d/%d",
                          bg, s.Z, rep, cap, r1, r2);
                    nexact++;
                }
            }
        }

    /* Rate matching round trip: every RV, Qm, with filler, recovered LLRs
     * carry the transmitted bits. */
    int nrm = 0;
    for (int bg = 1; bg <= 2; bg++) {
        struct nr5g_ldpc_seg s;
        nr5g_ldpc_segment(bg == 1 ? 5000 : 1000, bg, &s);
        for (int i = 0; i < s.K; i++)
            c[i] = i < s.K_prime ? rnd() & 1 : 0;
        nr5g_ldpc_encode(&s, c, d);
        for (int rv = 0; rv < 4; rv++)
            for (int qm = 1; qm <= 8; qm *= 2) {
                struct nr5g_ldpc_rm rm;
                uint32_t E = (s.N * 3 / 4) / qm * qm;
                nr5g_ldpc_rm_params(&s, rv, E, qm, 0, &rm);
                static uint8_t e[70000];
                static int8_t el[70000];
                nr5g_ldpc_rate_match(&s, &rm, d, e);
                for (uint32_t i = 0; i < E; i++)
                    el[i] = e[i] ? -10 : 10;
                memset(w, 0, s.N);
                nr5g_ldpc_rate_recover(&s, &rm, el, w);
                int bad = 0, seen = 0;
                for (uint32_t i = 0; i < s.N; i++) {
                    int filler = i >= s.K_prime - 2u * s.Z && i < s.K - 2u * s.Z;
                    if (filler)
                        bad += w[i] != 127;
                    else if (w[i]) {
                        seen++;
                        bad += (w[i] < 0) != d[i];
                    }
                }
                CHECK(!bad && seen == (int)(E < s.N - s.F ? E : s.N - s.F),
                      "rm bg%d rv%d qm%d bad %d seen %d", bg, rv, qm, bad, seen);
                nrm++;
            }
    }

    printf("encoder parity %d, packed %d, noiseless %d, simd==scalar %d, rate-match %d: %s\n",
           nenc, npk, ndec, nexact, nrm, fails ? "FAILED" : "all passed");
    nr5g_ldpc_dec_free(dec);
    return fails != 0;
}
