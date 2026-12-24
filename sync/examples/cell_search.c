/* NR initial cell search with the sync library's public API:
 *   PSS time-domain search (N_ID2, timing, fractional CFO)
 *   -> CFO correction with the NCO
 *   -> FFT of the SSB symbols (the FFT plug-in; fft/ provides the real one)
 *   -> SSS detection (N_ID1) with the PSS as channel reference
 *   -> PBCH DMRS detection (i_SSB)
 * on a synthetic 3.84 Msps signal (one SSB in 5 ms of noise, CFO 3 kHz).
 *
 *   cc cell_search.c $(pkg-config --cflags --libs --static cpudsp-sync)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/sync.h"

#define NFFT 256            /* 3.84 Msps, 15 kHz SCS */
#define CP 18
#define FS 3.84e6
#define N 19200             /* 5 ms */

static double gauss(void)
{
    double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = rand() / (RAND_MAX + 1.0);
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

/* transmitter side, for the demo: SSB grid (4 x 240) -> time samples */
static void synth(int cell, int issb, float *x, long at)
{
    static float grid[4][2 * 240];
    memset(grid, 0, sizeof grid);
    int8_t d[127];
    dsp_sync_nr_pss_seq(cell % 3, d);
    for (int n = 0; n < 127; n++) grid[0][2 * (56 + n)] = d[n];
    dsp_sync_nr_sss_seq(cell / 3, cell % 3, d);
    for (int n = 0; n < 127; n++) grid[2][2 * (56 + n)] = d[n];
    uint32_t ci = ((uint32_t)(issb + 1) * (uint32_t)(cell / 4 + 1) << 11) + ((uint32_t)(issb + 1) << 6) + cell % 4;
    uint8_t c[288];
    dsp_sync_gold(ci, 288, c);
    int m = 0;
    for (int l = 1; l <= 3; l++)
        for (int k = cell % 4; k < 240; k += 4) {
            if (l == 2 && k >= 48 && k < 192) continue;
            grid[l][2 * k] = (1 - 2 * c[2 * m]) * 0.7071f;
            grid[l][2 * k + 1] = (1 - 2 * c[2 * m + 1]) * 0.7071f;
            m++;
        }
    for (int l = 0; l < 4; l++) {
        float X[2 * NFFT] = {0}, t[2 * NFFT];
        for (int k = 0; k < 240; k++) {
            int b = (k - 120 + NFFT) % NFFT;
            X[2 * b] = grid[l][2 * k];
            X[2 * b + 1] = grid[l][2 * k + 1];
        }
        dsp_sync_fft(NULL, NFFT, 1, X, t);
        for (int i = 0; i < NFFT + CP; i++) {
            int u = (i - CP + NFFT) % NFFT;
            x[2 * (at + l * (NFFT + CP) + i)] += t[2 * u] * 0.06f;
            x[2 * (at + l * (NFFT + CP) + i) + 1] += t[2 * u + 1] * 0.06f;
        }
    }
}

int main(void)
{
    int cell = 731, issb = 5;
    long at = 7321;
    float *x = calloc(2 * N, sizeof(float));
    for (long i = 0; i < 2 * N; i++) x[i] = (float)(0.5 * gauss());
    synth(cell, issb, x, at);
    struct dsp_sync_nco o;   /* channel CFO of +3 kHz */
    dsp_sync_nco_init(&o, 3000, FS, 0.4);
    dsp_sync_nco_mix_cf32(&o, x, x, N);
    int16_t *xs = malloc(sizeof(int16_t) * 2 * N);
    for (long i = 0; i < 2 * N; i++) xs[i] = (int16_t)lrintf(x[i] * 4000);

    /* 1. PSS search */
    struct dsp_sync_pss_cfg pc = {.rat = DSP_SYNC_NR, .nfft = NFFT, .fs = FS, .k0 = DSP_SYNC_K0_DEFAULT, .nseg = 2};
    dsp_sync_pss *pss = dsp_sync_pss_new(&pc);
    struct dsp_sync_pss_peak b[3];
    dsp_sync_pss_correlate(pss, xs, N, NULL, b);
    int h = 0;
    for (int i = 1; i < 3; i++) if (b[i].metric > b[h].metric) h = i;
    printf("PSS: N_ID2 %d at sample %ld (true %ld), metric %.2f, CFO %.0f Hz, SNR %.1f dB\n", h, b[h].pos,
           at + CP, b[h].metric, b[h].cfo_hz, b[h].snr_db);

    /* 2. correct the CFO, 3. FFT the SSB symbols (here the internal FFT) */
    dsp_sync_nco_init(&o, -b[h].cfo_hz, FS, 0);
    float *y = malloc(sizeof(float) * 2 * N);
    dsp_sync_nco_mix_cf32(&o, x, y, N);
    long s0 = b[h].pos;   /* useful part of symbol 0 */
    float grid[4 * 240 * 2];
    for (int l = 0; l < 4; l++) {
        float F[2 * NFFT];
        dsp_sync_fft(NULL, NFFT, 0, y + 2 * (s0 + l * (NFFT + CP)), F);
        for (int k = 0; k < 240; k++) {
            int bb = (k - 120 + NFFT) % NFFT;
            grid[2 * (240 * l + k)] = F[2 * bb];
            grid[2 * (240 * l + k) + 1] = F[2 * bb + 1];
        }
    }
    /* 4. SSS with the PSS REs as channel reference */
    struct dsp_sync_sss_result r;
    dsp_sync_nr_sss_detect(grid + 2 * (2 * 240 + 56), grid + 2 * 56, h, 1, &r);
    printf("SSS: N_ID1 %d -> N_ID_cell %d (true %d), metric %.2f, ratio %.1f\n", r.nid1, r.ncellid, cell,
           r.metric, r.ratio);
    /* 5. PBCH DMRS */
    float dm[288];
    dsp_sync_nr_pbch_dmrs_extract(grid, r.ncellid, dm);
    int ib = dsp_sync_nr_pbch_dmrs_detect(dm, r.ncellid, NULL);
    printf("PBCH DMRS: i_SSB %d (true %d)\n", ib, issb);
    struct dsp_sync_meas me;
    int8_t d[127];
    float ref[254];
    dsp_sync_nr_sss_seq(r.nid1, h, d);
    for (int k = 0; k < 127; k++) { ref[2 * k] = d[k]; ref[2 * k + 1] = 0; }
    dsp_sync_meas_ref(grid + 2 * (2 * 240 + 56), ref, 127, 7, NULL, 0, &me);
    printf("SS-RSRP %.3g, noise %.3g per RE, SINR %.1f dB\n", me.rsrp, me.noise, me.sinr_db);
    int ok = h == cell % 3 && r.ncellid == cell && ib == issb;
    dsp_sync_pss_free(pss);
    free(x); free(xs); free(y);
    return !ok;
}
