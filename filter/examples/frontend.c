/* A receive front end with the filter library, block by block:
 *
 *   ADC samples, cs16 at 122.88 Msps (a 20 MHz LTE-like carrier with a DC
 *   offset and IQ imbalance)
 *     -> DC removal -> IQ imbalance estimate and correction
 *     -> decimate by 4 to 30.72 Msps (half-band cascade)
 *     -> O-RAN BFP compression, 9-bit mantissas (fronthaul), and back
 *
 * Prints the residual impairments, the SQNR of the fronthaul round trip
 * and the sizes. Caller-owned objects; no global state. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "dsp/filter.h"

#define BLOCK 4096             /* ADC samples per call */
#define NBLK 16

static void *amem(size_t n)
{
    void *p = NULL;
    return posix_memalign(&p, 64, n) ? NULL : p;
}

int main(void)
{
    /* objects */
    dsp_filt_dc dc;
    dsp_filt_dc_init(&dc, 0.02f);
    dsp_filt_iq_est est;
    dsp_filt_iq_est_reset(&est);
    dsp_filt_resamp *dec = dsp_filt_resamp_init(amem(dsp_filt_resamp_size(1, 4, DSP_FILT_CS16)), 1, 4,
                                                 DSP_FILT_CS16);
    if (!dec)
        return 1;

    int16_t *adc = amem(4 * BLOCK), *clean = amem(4 * BLOCK);
    int16_t *bb = amem(4 * dsp_filt_resamp_max_out(dec, BLOCK)), *back = amem(4 * BLOCK);
    uint8_t *fh = amem(dsp_fh_prb_bytes(9) * BLOCK / 12 + 64);
    unsigned seed = 1;
    double ph = 0, sig = 0, err = 0;
    size_t nbb_total = 0, nfh_total = 0;
    int16_t w[2] = { 0, 0 };

    for (int b = 0; b < NBLK; b++) {
        /* synthetic ADC block: a few tones inside +-9 MHz, 1 dB / 2 degree IQ
         * imbalance, DC offset */
        for (int i = 0; i < BLOCK; i++) {
            double re = 0, im = 0;
            for (int k = 1; k <= 5; k++) {
                double f = (k * 3.1e6 - 9.95e6) / 122.88e6;
                re += cos(2 * M_PI * f * (ph + i) + k);
                im += sin(2 * M_PI * f * (ph + i) + k);
            }
            seed = seed * 1103515245u + 12345u;
            double q = 1.122 * (im * cos(0.035) + re * sin(0.035));
            adc[2 * i] = (int16_t)lrint(1500 * re + 700 + ((seed >> 16) & 15) - 8);
            adc[2 * i + 1] = (int16_t)lrint(1500 * q - 400);
        }
        ph += BLOCK;

        dsp_filt_dc_cs16(&dc, adc, clean, BLOCK);
        dsp_filt_iq_est_cs16(&est, clean, BLOCK);
        float wf[2];
        if (dsp_filt_iq_coef(&est, wf) == 0) {
            w[0] = (int16_t)lrintf(wf[0] * 32768);
            w[1] = (int16_t)lrintf(wf[1] * 32768);
        }
        dsp_filt_iq_corr_cs16(w, clean, clean, BLOCK);
        size_t nbb = dsp_filt_resamp_cs16(dec, clean, BLOCK, bb);
        nbb_total += nbb;

        /* fronthaul: whole PRBs of 12 REs (here simply 12 samples) */
        size_t nprb = nbb / 12;
        dsp_fh_bfp_compress(bb, fh, nprb, 9);
        dsp_fh_bfp_decompress(fh, back, nprb, 9);
        nfh_total += nprb * dsp_fh_prb_bytes(9);
        for (size_t i = 0; i < 24 * nprb; i++) {
            sig += (double)bb[i] * bb[i];
            err += ((double)bb[i] - back[i]) * ((double)bb[i] - back[i]);
        }
    }
    float gdb, pdeg;
    dsp_filt_iq_imbalance(&est, &gdb, &pdeg);
    printf("DC estimate         %.1f %.1f LSB (true 700 -400)\n", dc.d_re, dc.d_im);
    printf("IQ imbalance        %.2f dB, %.2f deg (true 1.00 dB, 2.01 deg)\n", gdb, pdeg);
    printf("30.72 Msps samples  %zu from %d ADC samples (group delay %.1f ADC samples)\n",
           nbb_total, BLOCK * NBLK, dsp_filt_resamp_delay(dec));
    printf("BFP 9-bit           %zu bytes (%.2f bits per I/Q value), SQNR %.1f dB\n", nfh_total,
           8.0 * nfh_total / (2.0 * (nbb_total / 12 * 12)), 10 * log10(sig / err));
    return 0;
}
