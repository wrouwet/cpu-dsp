/* LDPC unit tests: parity of encoder output against the spec table for every
 * (BG, Z), noiseless decode, NEON vs scalar bit-exactness, rate matching. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"
#include "ldpc_dec_int.h"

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

/* Rate matching / recovery straight from TS 38.212 5.4.2 (bit selection,
 * then the row-column interleaver), recovery accumulating in e' order with
 * saturation to +-127: the reference for every SIMD path. */
static void ref_rm(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm, const uint8_t *d,
                   uint8_t *e, const int8_t *el, int8_t *w)
{
    static uint8_t ep[300000];
    static uint32_t pos[300000];
    uint32_t flo = s->K_prime - 2 * s->Z, fhi = s->K - 2 * s->Z, k = 0, j = 0, R = rm->E / rm->Qm;
    while (k < rm->E) {
        uint32_t p = (rm->k0 + j++) % rm->Ncb;
        if (p >= flo && p < fhi)
            continue;
        pos[k++] = p;
    }
    if (e) {
        for (k = 0; k < rm->E; k++)
            ep[k] = d[pos[k]];
        for (uint32_t i = 0; i < rm->Qm; i++)
            for (uint32_t jj = 0; jj < R; jj++)
                e[jj * rm->Qm + i] = ep[i * R + jj];
    } else {
        for (uint32_t i = 0; i < rm->Qm; i++)
            for (uint32_t jj = 0; jj < R; jj++) {
                int8_t *q = &w[pos[i * R + jj]];
                int v = *q + el[jj * rm->Qm + i];
                *q = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
            }
        for (uint32_t i = flo; i < fhi; i++)
            w[i] = 127;
    }
}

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
                for (int ci = 0; ci < 3; ci++) {   /* 16, 32 lanes, then widest */
                    int cap = (const int[]){16, 32, 0}[ci];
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


    /* Stopping at high SNR: with LLRs at the recommended scale (8y/sigma^2)
     * a degree-1 parity bit can have a wrong channel sign stronger than
     * c2v_max; the decoder must still report convergence once the bits
     * are right (its c2v is clamped to int8 only). */
    int nstop = 0;
    {
        struct nr5g_ldpc_seg s;
        struct nr5g_ldpc_rm rm;
        nr5g_ldpc_segment(8448, 1, &s);
        nr5g_ldpc_rm_params(&s, 0, 25344, 2, 0, &rm);
        static uint8_t e[25344], o[8448];
        static int8_t el[25344];
        double sigma = sqrt(1.0 / pow(10, 3.0 / 10));
        for (int f = 0; f < 12; f++) {
            for (int i = 0; i < s.K; i++)
                c[i] = i < s.K_prime ? rnd() & 1 : 0;
            nr5g_ldpc_encode(&s, c, d);
            nr5g_ldpc_rate_match(&s, &rm, d, e);
            for (int i = 0; i < 25344; i++) {
                long q = lrint(8 * ((e[i] ? -1 : 1) + sigma * gauss()) / (sigma * sigma));
                el[i] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
            }
            memset(w, 0, s.N);
            nr5g_ldpc_rate_recover(&s, &rm, el, w);
            struct nr5g_ldpc_dec_cfg cf = {.max_iter = 10, .offset = 2};
            int it = nr5g_ldpc_decode(dec, &s, &cf, w, o);
            int ok = !memcmp(o, c, s.K_prime);
            CHECK(ok && it > 0, "stop at 3 dB frame %d: it %d bits %s", f, it, ok ? "ok" : "bad");
            nstop++;
        }
    }

    /* Early termination, with and without a CRC: the SIMD paths stop where
     * the scalar decoder stops, and a CRC stop has the right bits. */
    int ncrc = 0;
    {
        static const int zs[] = {7, 15, 16, 30, 64, 72, 104, 208, 384};
        static uint8_t o1[8448], o2[8448];
        static int8_t as[68 * 384], cs[320 * 384], hs[46 * 384];
        for (int bg = 1; bg <= 2; bg++)
            for (unsigned zi = 0; zi < sizeof zs / sizeof zs[0]; zi++)
                for (int f = 0; f < 12; f++) {
                    const struct ldpc_graph *g = ldpc_graph(bg, zs[zi]);
                    struct nr5g_ldpc_seg s = {.bg = bg, .Z = zs[zi], .K = g->kb * zs[zi],
                                              .N = (g->cols - 2) * zs[zi], .C = 1};
                    s.K_prime = f % 3 == 2 ? s.K - 5 : s.K;     /* filler; length not a multiple of 8 */
                    for (int i = 0; i < s.K; i++)
                        c[i] = i < s.K_prime ? rnd() & 1 : 0;
                    nr5g_crc_attach(NR5G_CRC16, c, s.K_prime - 16);
                    nr5g_ldpc_encode(&s, c, d);
                    /* about -1 dB: some blocks stop early, some late, some never */
                    double s2 = f & 1 ? 1.0 : 1.9;
                    uint32_t nrx = f & 2 ? (uint32_t)s.N : (uint32_t)((g->kb + 10) * s.Z);
                    for (int i = 0; i < (int)s.N; i++) {
                        long q = lrint(8 * ((d[i] ? -1 : 1) + sqrt(s2) * gauss()) / s2);
                        w[i] = (uint32_t)i >= nrx ? 0 : (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
                    }
                    for (int m = 0; m < 2; m++) {
                        struct nr5g_ldpc_dec_cfg cf = {.max_iter = 12, .offset = 2, .n_rx = nrx,
                                                       .crc_len = m ? s.K_prime : 0, .crc = NR5G_CRC16};
                        int r1 = ldpc_decode_scalar(g, &cf, nrx, w, o1, as, cs, hs, 16);
                        for (int cap = 16; cap <= ldpc_simd_width(s.Z); cap *= 2) {
                            ldpc_simd_width_cap = cap;
                            int r2 = nr5g_ldpc_decode(dec, &s, &cf, w, o2);
                            CHECK(r1 == r2 && !memcmp(o1, o2, s.K), "stop bg %d Z %d crc %d W %d: %d vs %d",
                                  bg, s.Z, m, cap, r2, r1);
                            ldpc_simd_width_cap = 0;
                        }
                        CHECK(!m || r1 < 0 || !memcmp(o1, c, s.K_prime), "crc stop bg %d Z %d bits", bg, s.Z);
                        ncrc += r1 > 0;
                    }
                }
    }

    /* Rate matching and recovery against the reference: every Qm, RV,
     * limited buffers, repetition (E > N), saturating HARQ combining. */
    int nrmx = 0;
    for (int t = 0; t < 120; t++) {
        static const uint32_t Bs[] = {200, 1000, 3000, 8000, 24, 500};
        struct nr5g_ldpc_seg s;
        int bg = 1 + (t & 1);
        nr5g_ldpc_segment(Bs[t / 2 % 6] > (bg == 1 ? 8424u : 3816u) ? 3000 : Bs[t / 2 % 6], bg, &s);
        static const int qms[] = {1, 2, 4, 6, 8};
        int qm = qms[t % 5], rv = t / 5 % 4;
        uint32_t nref = t % 3 == 0 ? s.N * 2 / 3 : 0;
        uint32_t E = (uint32_t)(s.N * (t % 4 == 3 ? 2.6 : 0.3 + 0.1 * (t % 7))) / qm * qm;
        struct nr5g_ldpc_rm rm;
        nr5g_ldpc_rm_params(&s, rv, E, qm, nref, &rm);
        static uint8_t d2[68 * 384], e1[300000], e2[300000];
        static int8_t el[300000], w1[68 * 384], w2[68 * 384];
        for (uint32_t i = 0; i < s.N; i++) {
            d2[i] = rnd() & 1;
            w1[i] = w2[i] = (int8_t)(rnd() % 255 - 127);
        }
        for (uint32_t i = 0; i < E; i++)
            el[i] = (int8_t)(rnd() % 3 ? (int)(rnd() % 255) - 127 : (rnd() & 1 ? 127 : -127));
        ref_rm(&s, &rm, d2, e1, NULL, NULL);
        nr5g_ldpc_rate_match(&s, &rm, d2, e2);
        CHECK(!memcmp(e1, e2, E), "rate match ref bg%d Z=%d qm%d rv%d E%u", bg, s.Z, qm, rv, E);
        ref_rm(&s, &rm, NULL, NULL, el, w1);
        nr5g_ldpc_rate_recover(&s, &rm, el, w2);
        CHECK(!memcmp(w1, w2, s.N), "rate recover ref bg%d Z=%d qm%d rv%d E%u", bg, s.Z, qm, rv, E);
        nrmx++;
    }
    printf("encoder parity %d, packed %d, noiseless %d, simd==scalar %d (widest W=%d), rate-match %d, vs ref %d, stop %d, crc/syndrome stop %d: %s\n",
           nenc, npk, ndec, nexact, ldpc_simd_width(384), nrm, nrmx, nstop, ncrc, fails ? "FAILED" : "all passed");
    nr5g_ldpc_dec_free(dec);
    return fails != 0;
}
