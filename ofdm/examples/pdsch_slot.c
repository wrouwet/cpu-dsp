/* One PDSCH slot through libdsp_ofdm, TX and back (no FFT, no channel):
 * scrambling -> QPSK (stand-in for the modem library) -> layer mapping ->
 * RE mapping with DM-RS -> precoding -> FFT bins with phase compensation,
 * then the receive side: FFT bins -> grid -> data/DM-RS extraction ->
 * (identity channel) -> layer demapping -> descrambling. Checks that the
 * bits come back. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dsp/ofdm.h>

int main(void)
{
    enum { NPRB = 52, NFFT = 1024, L = 2 };
    dsp_ofdm_pxsch_cfg c;
    memset(&c, 0, sizeof c);
    c.n_prb = NPRB; c.prb_start = 0; c.crb_start = 0;
    c.sym_start = 0; c.n_sym = 14;
    c.dmrs_symbols = (1 << 2) | (1 << 11);   /* type A, l0 = 2, one additional position */
    c.dmrs_type = 1; c.n_cdm_no_data = 2; c.n_layers = L;
    c.dmrs_ports[0] = 0; c.dmrs_ports[1] = 1;
    dsp_ofdm_map_plan *plan = dsp_ofdm_map_plan_create(&c);
    size_t nre = dsp_ofdm_map_count(plan, DSP_OFDM_COUNT_DATA), nbits = 2 * L * nre;

    /* scrambled bits -> QPSK symbols in codeword order */
    uint8_t *bits = malloc(nbits), *sb = malloc(nbits);
    for (size_t i = 0; i < nbits; i++) bits[i] = (uint8_t)((i * 7 + i / 3) & 1);
    uint32_t ci = dsp_seq_cinit_pdsch(0x4601, 0, 500);
    dsp_seq_scramble_bits(ci, 0, bits, sb, nbits);
    dsp_cf32_t *d = malloc(L * nre * sizeof *d);
    for (size_t i = 0; i < L * nre; i++) {
        d[i].re = sb[2 * i] ? -0.7071f : 0.7071f;
        d[i].im = sb[2 * i + 1] ? -0.7071f : 0.7071f;
    }
    /* layers, DM-RS, RE mapping */
    size_t nsc = 12 * NPRB, gsz = 14 * nsc;
    dsp_cf32_t *x[L], *grid[L], *port[L], *dm = malloc(gsz * sizeof *dm);
    for (int l = 0; l < L; l++) {
        x[l] = malloc(nre * sizeof *x[l]);
        grid[l] = calloc(gsz, sizeof *grid[l]);
        port[l] = calloc(gsz, sizeof *port[l]);
    }
    dsp_ofdm_layer_map_cf32(d, L, nre, x);
    for (int l = 0; l < L; l++) {
        dsp_ofdm_dmrs_stream_cf32(plan, (unsigned)l, 3, 500, 0, 1.0f, dm);
        dsp_ofdm_map_cf32(plan, (unsigned)l, x[l], dm, NULL, grid[l], nsc);
    }
    /* precoding (identity here: any 2x2 W works the same way) */
    dsp_cf32_t w[4] = {{1, 0}, {0, 0}, {0, 0}, {1, 0}};
    dsp_ofdm_precode_cf32((const dsp_cf32_t *const *)grid, L, port, L, w, gsz, 0);
    /* to FFT bins with the upconversion phase of each symbol, and back */
    dsp_cf32_t *fft = malloc(NFFT * sizeof *fft), *back = malloc(gsz * sizeof *back);
    for (unsigned s = 0; s < 14; s++) {
        dsp_cf32_t tx = dsp_ofdm_phase_comp(3500000000ull, 1, 0, s, 0);
        dsp_cf32_t rx = dsp_ofdm_phase_comp(3500000000ull, 1, 0, s, 1);
        dsp_ofdm_grid_to_fft_cf32(port[0] + s * nsc, (unsigned)nsc, NFFT, 0, 0, tx, fft);
        /* ... IFFT, CP insertion, radio, CP removal, FFT ... */
        dsp_ofdm_fft_to_grid_cf32(fft, (unsigned)nsc, NFFT, 0, 0, rx, back + s * nsc);
    }
    /* RX: extract (port 0 = layer 0 with the identity precoder) */
    dsp_cf32_t *rd = malloc(nre * sizeof *rd), *rdm0 = malloc(gsz * sizeof *rdm0);
    dsp_cf32_t *dmrs[3] = {rdm0, NULL, NULL};
    dsp_ofdm_extract_cf32(plan, back, nsc, rd, dmrs, NULL);
    dsp_ofdm_extract_cf32(plan, port[1], nsc, x[1], NULL, NULL);
    memcpy(x[0], rd, nre * sizeof *rd);
    dsp_ofdm_layer_demap_cf32((const dsp_cf32_t *const *)x, L, nre, d);
    int8_t *llr = malloc(nbits);
    for (size_t i = 0; i < L * nre; i++) {
        llr[2 * i] = (int8_t)(d[i].re > 0 ? 100 : -100);
        llr[2 * i + 1] = (int8_t)(d[i].im > 0 ? 100 : -100);
    }
    dsp_seq_descramble_llr(ci, 0, llr, llr, nbits);
    size_t err = 0;
    for (size_t i = 0; i < nbits; i++) err += (llr[i] < 0) != bits[i];
    printf("PDSCH slot: %zu PRB, %d layers, %zu data REs/layer, %zu bits, %zu errors\n",
           (size_t)NPRB, L, nre, nbits, err);
    dsp_ofdm_map_plan_destroy(plan);
    return err != 0;
}
