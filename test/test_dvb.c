/* DVB-S2/S2X tests: BCH round trips, LDPC encoder against H for all 55
 * codes, noiseless decoding, SIMD == scalar model on noisy frames. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dvb/dvb.h"
#include "dvb_int.h"
#include "ldpc_dec_int.h"

static int fails, runs;
#define CHECK(cond, ...) do { runs++; if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rs = 0x5851f42d4c957f2dull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs >> 32; }
static double gauss(void)
{
    double u = (rnd() + 1.0) / 4294967297.0, v = (rnd() + 1.0) / 4294967297.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

/* H * cw from the tables directly. */
static int parity_ok(const struct dvb_code *c, const uint8_t *cw)
{
    const int K = c->K, M = c->N - c->K, q = c->q;
    static uint8_t s[64800];
    memset(s, 0, M);
    for (int i = 0; i < K; i++)
        if (cw[i])
            for (uint32_t j = dvb_row_off[c->row0 + i / 360]; j < dvb_row_off[c->row0 + i / 360 + 1]; j++)
                s[(dvb_addr[j] + (i % 360) * q) % M] ^= 1;
    for (int k = 0; k < M; k++)
        if (s[k] ^ cw[K + k] ^ (k ? cw[K + k - 1] : 0))
            return 0;
    return 1;
}

int main(void)
{
    static uint8_t m[64800], cw[64800], info[64800], o1[64800], o2[64800];
    static int8_t llr[64800], w[64800], a[180 * 360], c2v[1024 * 360];
    struct dvb_ldpc_dec *dec = dvb_ldpc_dec_new();
    struct nr5g_ldpc_dec *ld = nr5g_ldpc_dec_new();

    /* BCH: one code per frame size and t, up to t errors corrected. */
    int nb = 0;
    for (int i = 0; i < DVB_NCODES; i++) {
        const struct dvb_code *c = &dvb_codes[i];
        if (i % 6 && i != DVB_NCODES - 1)
            continue;
        for (int k = 0; k < (int)c->Kbch; k++)
            m[k] = rnd() & 1;
        dvb_bch_encode(c, m, cw);
        CHECK(dvb_bch_decode(c, cw) == 0, "bch clean code %d", i);
        for (int e = 1; e <= c->t; e += (e < 3 ? 1 : 4)) {
            memcpy(o1, cw, c->Nbch);
            for (int k = 0; k < e; k++) {
                int pos;
                do pos = rnd() % c->Nbch; while (o1[pos] != cw[pos]);
                o1[pos] ^= 1;
            }
            int r = dvb_bch_decode(c, o1);
            CHECK(r == e && !memcmp(o1, cw, c->Nbch), "bch code %d (N=%u t=%d) %d errors -> %d",
                  i, c->Nbch, c->t, e, r);
            nb++;
        }
    }

    /* LDPC: encoder parity and noiseless decode, every code. */
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 20, .offset = 2};
    for (int i = 0; i < DVB_NCODES; i++) {
        const struct dvb_code *c = &dvb_codes[i];
        for (int k = 0; k < (int)c->K; k++)
            info[k] = rnd() & 1;
        dvb_ldpc_encode(c, info, cw);
        CHECK(parity_ok(c, cw), "ldpc parity S2%s %d/%d N=%u", c->std == 2 ? "X" : "", c->num, c->den, c->N);
        for (int k = 0; k < (int)c->N; k++)
            llr[k] = cw[k] ? -20 : 20;
        int it = dvb_ldpc_decode(dec, c, &cfg, llr, o1);
        CHECK(it > 0 && !memcmp(o1, info, c->K), "ldpc noiseless S2%s %d/%d N=%u it=%d",
              c->std == 2 ? "X" : "", c->num, c->den, c->N, it);
    }

    /* SIMD == scalar model (same chunk width), noisy, some codes with
     * weight-2 circulants (all of DVB-S2) and some without (S2X). */
    int nex = 0;
    for (int i = 0; i < DVB_NCODES; i += 5) {
        const struct dvb_code *c = &dvb_codes[i];
        for (int k = 0; k < (int)c->K; k++)
            info[k] = rnd() & 1;
        dvb_ldpc_encode(c, info, cw);
        double R = (double)c->K / c->N, sigma = sqrt(1 / (2 * R * pow(10, (R < 0.5 ? 1.0 : 3.0) / 10)));
        for (int k = 0; k < (int)c->N; k++) {
            double y = (cw[k] ? -1 : 1) + sigma * gauss();
            long qv = lrint(2 * y / (sigma * sigma) * 4);
            llr[k] = qv > 127 ? 127 : qv < -127 ? -127 : qv;
        }
        dvb_qc_llr(c, llr, w);
        const struct ldpc_graph *g = dvb_graph(c);
        struct nr5g_ldpc_dec_cfg cf = {.max_iter = 6, .offset = 2};
        for (int ci = 0; ci < 3; ci++) {           /* 16, 32 lanes, then widest */
            int cap = (const int[]){16, 32, 0}[ci];
            ldpc_simd_width_cap = cap;
            int W = ldpc_simd_width(g->Z);
            int r1 = ldpc_decode_graph(ld, g, &cf, c->N, w, o1);
            int r2 = ldpc_decode_scalar(g, &cf, c->N, w, o2, a, c2v, NULL, W);
            CHECK(r1 == r2 && !memcmp(o1, o2, c->K), "simd==scalar S2%s %d/%d N=%u W=%d it %d/%d",
                  c->std == 2 ? "X" : "", c->num, c->den, c->N, W, r1, r2);
            nex++;
        }
    }
    ldpc_simd_width_cap = 0;

    /* VL-SNR: transmitted length matches Table 19b-d, noiseless round trip. */
    static const uint32_t ntx_expect[DVB_NVLSNR] = {61560, 30780, 30780, 30780, 15390, 15390,
                                                     14976, 14976, 14976};
    for (int i = 0; i < DVB_NVLSNR; i++) {
        struct dvb_vlsnr_info vi;
        int r = dvb_vlsnr_get(dvb_vlsnr_tab[i].modcod, &vi);
        CHECK(!r && vi.Ntx == ntx_expect[i], "vlsnr %s Ntx %u", dvb_vlsnr_tab[i].modcod, r ? 0 : vi.Ntx);
        if (r)
            continue;
        for (uint32_t k = 0; k < vi.Kbch; k++)
            m[k] = rnd() & 1;
        dvb_vlsnr_encode(&vi, m, cw);
        for (uint32_t k = 0; k < vi.Ntx; k++)
            llr[k] = cw[k] ? -20 : 20;
        r = dvb_vlsnr_decode(dec, &vi, &cfg, llr, o1);
        CHECK(r == 0 && !memcmp(o1, m, vi.Kbch), "vlsnr %s round trip (%d)", dvb_vlsnr_tab[i].modcod, r);
    }

    /* Bit interleaver: inverse is exact; 8PSK 3/5 reads right to left; a
     * table pattern is used for S2X. */
    {
        uint8_t pat[8];
        int cols = dvb_bil_pattern(1, 0, "8PSK 3/5", pat);
        CHECK(cols == 3 && pat[0] == 2 && pat[2] == 0, "bil 8PSK 3/5");
        cols = dvb_bil_pattern(2, 0, "8PSK 25/36", pat);
        CHECK(cols == 3 && pat[0] == 1 && pat[1] == 0 && pat[2] == 2, "bil 8PSK 25/36");
        CHECK(dvb_bil_pattern(1, 0, "QPSK 1/2", pat) == 0, "bil QPSK");
        cols = dvb_bil_pattern(2, 0, "128APSK 135/180", pat);
        CHECK(cols == 7, "bil 128APSK");
        for (int k = 0; k < 64800; k++)
            cw[k] = rnd() & 1;
        static uint8_t il[64806];
        static int8_t ill[64806];
        dvb_bit_interleave(cw, 64800, cols, pat, il);
        for (int k = 0; k < 64806; k++)
            ill[k] = il[k] ? -1 : 1;
        dvb_bit_deinterleave_llr(ill, 64800, cols, pat, llr);
        int bad = 0;
        for (int k = 0; k < 64800; k++)
            bad += (llr[k] < 0) != cw[k];
        CHECK(!bad, "bil round trip 128APSK");
    }

    printf("dvb: %d checks (%d bch, %d codes, %d simd==scalar), %s\n", runs, nb, DVB_NCODES, nex,
           fails ? "FAILED" : "all passed");
    dvb_ldpc_dec_free(dec);
    nr5g_ldpc_dec_free(ld);
    return fails != 0;
}
