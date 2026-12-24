/* cpu-fec integration example: a PDSCH/PUSCH LDPC chain with HARQ soft
 * combining and a PDCCH (DCI) polar round trip, using only the public API.
 * Build against an installed cpu-fec:
 *     find_package(cpufec) + target_link_libraries(app cpufec::nr5g)
 * or: cc nr_chains.c $(pkg-config --cflags --libs cpufec)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"

static uint64_t rs = 12345;
static double gauss(void)
{
    rs = rs * 6364136223846793005ull + 1442695040888963407ull;
    double u = ((rs >> 11) + 1.0) / 9007199254740993.0;
    rs = rs * 6364136223846793005ull + 1442695040888963407ull;
    double v = ((rs >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

/* Bits -> QPSK/AWGN -> int8 LLRs at the recommended scale 4 * 2y/sigma^2. */
static void channel(const uint8_t *b, int n, double esn0_db, int8_t *llr)
{
    double sigma = sqrt(1.0 / pow(10, esn0_db / 10));
    for (int i = 0; i < n; i++) {
        double y = (b[i] ? -1 : 1) + sigma * gauss();
        long q = lrint(8 * y / (sigma * sigma));
        llr[i] = q > 127 ? 127 : q < -127 ? -127 : (int8_t)q;
    }
}

static int ldpc_chain(void)
{
    enum { A = 8000, Qm = 2 };              /* one code block: B = A + 24 <= 8448 */
    static uint8_t tb[A + 24], c[8448], d[68 * 384], e[30000], cdec[8448];
    static int8_t llr[30000], w[68 * 384];  /* w: this code block's HARQ buffer */
    const uint32_t E = 12000;               /* rate-matched bits per transmission */

    for (int i = 0; i < A; i++) tb[i] = rand() & 1;
    nr5g_crc_attach(NR5G_CRC24A, tb, A);     /* TB CRC (CRC16 when A <= 3824) */
    int bg = nr5g_ldpc_select_bg(A, 658);    /* code rate 658/1024 */
    struct nr5g_ldpc_seg s;
    if (nr5g_ldpc_segment(A + 24, bg, &s) || s.C != 1) return 1;
    nr5g_ldpc_cb_get(&s, tb, 0, c);
    nr5g_ldpc_encode(&s, c, d);

    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();   /* one per worker thread */
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 10, .offset = 2};
    memset(w, 0, sizeof w);                  /* new HARQ process */
    uint32_t n_rx = 0;
    const int rvs[] = {0, 2, 3, 1};
    int ok = 0;
    for (int t = 0; t < 4 && !ok; t++) {
        struct nr5g_ldpc_rm rm;
        nr5g_ldpc_rm_params(&s, rvs[t], E, Qm, 0, &rm);
        nr5g_ldpc_rate_match(&s, &rm, d, e);
        channel(e, E, -1.0, llr);            /* low SNR: needs retransmissions */
        nr5g_ldpc_rate_recover(&s, &rm, llr, w);      /* soft-combine into w */
        n_rx = nr5g_ldpc_rx_extent(&s, &rm, n_rx);   /* rows with energy so far */
        cfg.n_rx = n_rx;
        int it = nr5g_ldpc_decode(dec, &s, &cfg, w, cdec);
        ok = nr5g_crc(NR5G_CRC24A, cdec, A + 24) == 0     /* ACK on the CRC */
             && !memcmp(cdec, tb, A);
        printf("LDPC BG%d Z=%d, rv%d: %s after %d iterations\n", s.bg, s.Z, rvs[t],
               ok ? "TB CRC ok" : "failed", it < 0 ? -it : it);
    }
    nr5g_ldpc_dec_free(dec);
    return !ok;
}

static int dci_chain(void)
{
    enum { A = 40, E = 216 };               /* DCI payload, aggregation level 2 */
    uint8_t a[A], f[E], out[A];
    int8_t llr[E];
    for (int i = 0; i < A; i++) a[i] = rand() & 1;
    nr5g_dci_encode(a, A, 0x4601, E, f);
    channel(f, E, 0.0, llr);
    struct nr5g_polar_dec *pd = nr5g_polar_dec_new(8);   /* list size 8 */
    int r = nr5g_dci_decode(pd, llr, A, 0x4601, E, out);
    nr5g_polar_dec_free(pd);
    int ok = r == 0 && !memcmp(a, out, A);
    printf("DCI A=%d E=%d L=8: %s\n", A, E, ok ? "CRC ok, payload matches" : "failed");
    return !ok;
}

int main(void)
{
    int bad = ldpc_chain() + dci_chain();
    printf(bad ? "example: FAILED\n" : "example: ok\n");
    return bad;
}
