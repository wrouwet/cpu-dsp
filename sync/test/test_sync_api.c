/* Links against the installed-style library (public symbols only). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/sync.h"

int main(void)
{
    int fail = 0;
    /* PSS: a clean NR PSS replica (via the public sequence) is found at its offset */
    struct dsp_sync_pss_cfg c = {.rat = DSP_SYNC_NR, .nfft = 128, .fs = 1.92e6, .k0 = DSP_SYNC_K0_DEFAULT};
    dsp_sync_pss *p = dsp_sync_pss_new(&c);
    int8_t d[127];
    dsp_sync_nr_pss_seq(2, d);
    float X[256] = {0}, td[256];
    for (int n = 0; n < 127; n++) X[2 * ((n - 64 + 128) % 128)] = d[n];
    dsp_sync_fft(NULL, 128, 1, X, td);
    int16_t x[2 * 1000] = {0};
    for (int t = 0; t < 128; t++) { x[2 * (300 + t)] = (int16_t)(td[2 * t] * 200); x[2 * (300 + t) + 1] = (int16_t)(td[2 * t + 1] * 200); }
    for (int i = 0; i < 2000; i++) x[i] += (int16_t)((rand() % 21) - 10);
    struct dsp_sync_pss_peak b[3];
    dsp_sync_pss_correlate(p, x, 1000, NULL, b);
    fail += b[2].pos != 300 || b[2].metric < 0.5f;
    dsp_sync_pss_free(p);
    /* SSS */
    float y[254];
    dsp_sync_nr_sss_seq(123, 2, d);
    for (int k = 0; k < 127; k++) { y[2 * k] = d[k]; y[2 * k + 1] = 0; }
    struct dsp_sync_sss_result r;
    dsp_sync_nr_sss_detect(y, NULL, 2, 1, &r);
    fail += r.nid1 != 123;
    /* DVB-S2 header */
    float h[180];
    struct dsp_sync_dvbs2_plsc pl;
    dsp_sync_dvbs2_header(0x55, h);
    fail += dsp_sync_dvbs2_plsc_decode(h, 0, &pl) != 0x55;
    printf("impl %s: %s\n", dsp_sync_impl_name(dsp_sync_impl_current()), fail ? "FAILED" : "PASSED");
    return fail;
}
