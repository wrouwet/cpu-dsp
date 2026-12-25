/* PDSCH-style chain with the installed libraries: LDPC encode, rate match,
 * 64QAM mapping, AWGN, soft demapping with descrambling, rate recovery
 * (HARQ soft combining over two transmissions), LDPC decode.
 *
 *   cmake -S modem/examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/modem.h"
#include "nr5g/nr5g.h"

static double gauss(void)
{
    double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

int main(void)
{
    enum { A = 6000, Qm = 6 };
    static uint8_t tb[A + 24], c[8448], d[68 * 384], e[12000], cdec[8448], scr[12000 / 8];
    static int8_t llr[12000], w[68 * 384];
    static dsp_cs16_t y[2000];
    static dsp_cf32_t x[2000];
    const uint32_t E = 12000;                 /* 2000 64QAM symbols */
    const dsp_mod_t *mod = dsp_mod_nr(DSP_MOD_64QAM);

    for (int i = 0; i < A; i++) tb[i] = rand() & 1;
    for (int i = 0; i < (int)E / 8; i++) scr[i] = (uint8_t)rand();   /* stands in for c(n), TS 38.211 5.2.1 */
    nr5g_crc_attach(NR5G_CRC24A, tb, A);
    struct nr5g_ldpc_seg s;
    if (nr5g_ldpc_segment(A + 24, nr5g_ldpc_select_bg(A, 512), &s) || s.C != 1) return 1;
    nr5g_ldpc_cb_get(&s, tb, 0, c);
    nr5g_ldpc_encode(&s, c, d);

    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 10, .offset = 2};
    memset(w, 0, sizeof w);
    const int rvs[2] = {0, 2};
    const double snr_db[2] = {9.0, 9.0};      /* R = 1/2: one transmission is not enough at 9 dB */
    int ok = 0;
    for (int t = 0; t < 2 && !ok; t++) {
        struct nr5g_ldpc_rm rm;
        nr5g_ldpc_rm_params(&s, rvs[t], E, Qm, 0, &rm);
        nr5g_ldpc_rate_match(&s, &rm, d, e);
        for (uint32_t i = 0; i < E; i++)      /* scramble */
            e[i] ^= scr[i / 8] >> (7 - i % 8) & 1;
        dsp_mod_map_cf32(mod, e, E / Qm, x);
        double n0 = pow(10, -snr_db[t] / 10);
        for (uint32_t k = 0; k < E / Qm; k++) {
            y[k].re = (int16_t)lrint((x[k].re + sqrt(n0 / 2) * gauss()) * DSP_CS16_ONE);
            y[k].im = (int16_t)lrint((x[k].im + sqrt(n0 / 2) * gauss()) * DSP_CS16_ONE);
        }
        /* LLRs on the absolute 4 x natural scale: transmissions add correctly */
        dsp_demod_llr_cs16_i8_descr(mod, y, E / Qm, (float)n0, NULL, scr, llr);
        nr5g_ldpc_rate_recover(&s, &rm, llr, w);
        cfg.n_rx = 0;                         /* all parity rows */
        nr5g_ldpc_decode(dec, &s, &cfg, w, cdec);
        /* accept by CRC: the parity check cannot converge on rows of
         * parity bits that were not transmitted yet */
        ok = nr5g_crc(NR5G_CRC24A, cdec, A + 24) == 0 && !memcmp(cdec, tb, A);
        printf("64QAM, rv%d at %.1f dB: %s\n", rvs[t], snr_db[t], ok ? "TB CRC ok" : "failed");
    }
    nr5g_ldpc_dec_free(dec);
    return !ok;
}
