/* SSS (NR, LTE) and PBCH DMRS detection: fast (FWHT) detector against the
 * brute-force reference (same decisions), detection rate vs SNR with
 * frequency-selective channels and phase offsets; measurements. */
#include <string.h>
#include "ref.h"
#include "sync_internal.h"

/* frequency response of ntap random taps at delays (in samples of an
 * nfft-point FFT) on subcarriers k0..k0+n-1 */
static void freq_channel(int n, int nfft, int ntap, double maxdelay, double *H)
{
    double hr[8], hi[8], d[8], p = 0;
    for (int i = 0; i < ntap; i++) {
        hr[i] = rnd_gauss(); hi[i] = rnd_gauss();
        d[i] = i == 0 ? 0 : rnd_uni() * maxdelay;
        double a = pow(0.6, i);
        hr[i] *= sqrt(a); hi[i] *= sqrt(a);
        p += hr[i] * hr[i] + hi[i] * hi[i];
    }
    for (int k = 0; k < n; k++) {
        double ar = 0, ai = 0;
        for (int i = 0; i < ntap; i++) {
            double a = -PI2 * k * d[i] / nfft, c = cos(a), s = sin(a);
            ar += hr[i] * c - hi[i] * s;
            ai += hr[i] * s + hi[i] * c;
        }
        H[2 * k] = ar / sqrt(p);
        H[2 * k + 1] = ai / sqrt(p);
    }
}

static void apply(const double *H, const int8_t *d, const float *dc, int n, double n0, float *y)
{
    double s = sqrt(n0 / 2);
    for (int k = 0; k < n; k++) {
        double xr = d ? d[k] : dc[2 * k], xi = d ? 0 : dc[2 * k + 1];
        y[2 * k] = (float)(H[2 * k] * xr - H[2 * k + 1] * xi + s * rnd_gauss());
        y[2 * k + 1] = (float)(H[2 * k] * xi + H[2 * k + 1] * xr + s * rnd_gauss());
    }
}

static void test_nr(int trials)
{
    static const struct { double snr; int coh, nseg, ntap, unknown2; double pmin; } pts[] = {
        {-6, 1, 1, 1, 0, 0.95}, {-9, 1, 1, 1, 0, 0.6}, {-6, 1, 1, 4, 0, 0.9}, {-3, 0, 1, 1, 0, 0.95},
        {-3, 0, 4, 4, 0, 0.8},  {-6, 1, 1, 4, 1, 0.85},
    };
    for (unsigned p = 0; p < sizeof pts / sizeof pts[0]; p++) {
        int ok = 0, same = 0;
        for (int t = 0; t < trials; t++) {
            int cell = (int)(rnd_u64() % 1008), nid1 = cell / 3, nid2 = cell % 3;
            double H[254];
            freq_channel(127, 256, pts[p].ntap, 20, H);
            int8_t ds[127], dp[127];
            dsp_sync_nr_sss_seq(nid1, nid2, ds);
            dsp_sync_nr_pss_seq(nid2, dp);
            float ys[254], yp[254];
            double n0 = pow(10, -pts[p].snr / 10);
            apply(H, ds, NULL, 127, n0, ys);
            apply(H, dp, NULL, 127, n0, yp);
            struct dsp_sync_sss_result r, rr;
            int g2 = pts[p].unknown2 ? -1 : nid2;
            dsp_sync_nr_sss_detect(ys, pts[p].coh ? yp : NULL, g2, pts[p].nseg, &r);
            dsp_sync_nr_sss_detect_ref(ys, pts[p].coh ? yp : NULL, g2, pts[p].nseg, &rr);
            ok += r.ncellid == cell;
            same += r.ncellid == rr.ncellid && fabsf(r.metric - rr.metric) < 1e-4f * (rr.metric + 1e-6f);
        }
        double pd = (double)ok / trials;
        printf("NR SSS %s nseg %d %d-tap SNR %5.1f dB%s: Pd %.2f, fast == reference %d/%d\n",
               pts[p].coh ? "coherent (PSS channel)" : "non-coherent          ", pts[p].nseg, pts[p].ntap,
               pts[p].snr, pts[p].unknown2 ? " (1008 hyp)" : " (336 hyp) ", pd, same, trials);
        CHECK(same == trials, "fast vs reference");
        CHECK(pd >= pts[p].pmin, "NR SSS Pd %.2f < %.2f", pd, pts[p].pmin);
    }
}

static void test_lte(int trials)
{
    static const struct { double snr; int coh, nseg, ntap; double pmin; } pts[] = {
        {-3, 1, 1, 1, 0.9}, {-3, 1, 1, 4, 0.85}, {0, 0, 1, 1, 0.9}, {0, 0, 2, 4, 0.75},
    };
    for (unsigned p = 0; p < sizeof pts / sizeof pts[0]; p++) {
        int ok = 0, same = 0;
        for (int t = 0; t < trials; t++) {
            int nid1 = (int)(rnd_u64() % 168), nid2 = (int)(rnd_u64() % 3), sf = rnd_u64() & 1 ? 5 : 0;
            double H[124];
            freq_channel(62, 128, pts[p].ntap, 9, H);
            int8_t ds[62];
            float dp[124];
            dsp_sync_lte_sss_seq(nid1, nid2, sf, ds);
            dsp_sync_lte_pss_seq(nid2, dp);
            float ys[124], yp[124];
            double n0 = pow(10, -pts[p].snr / 10);
            apply(H, ds, NULL, 62, n0, ys);
            apply(H, NULL, dp, 62, n0, yp);
            struct dsp_sync_sss_result r, rr;
            dsp_sync_lte_sss_detect(ys, pts[p].coh ? yp : NULL, nid2, pts[p].nseg, &r);
            dsp_sync_lte_sss_detect_ref(ys, pts[p].coh ? yp : NULL, nid2, pts[p].nseg, &rr);
            ok += r.nid1 == nid1 && r.subframe == sf;
            same += r.nid1 == rr.nid1 && r.subframe == rr.subframe &&
                    fabsf(r.metric - rr.metric) < 1e-4f * (rr.metric + 1e-6f);
        }
        double pd = (double)ok / trials;
        printf("LTE SSS %s nseg %d %d-tap SNR %5.1f dB: Pd %.2f (N_ID1 and subframe), fast == reference %d/%d\n",
               pts[p].coh ? "coherent    " : "non-coherent", pts[p].nseg, pts[p].ntap, pts[p].snr, pd, same, trials);
        CHECK(same == trials, "LTE fast vs reference");
        CHECK(pd >= pts[p].pmin, "LTE SSS Pd %.2f < %.2f", pd, pts[p].pmin);
    }
}

static void test_pbch(int trials)
{
    for (int snr = -6; snr <= 0; snr += 6) {
        int ok = 0;
        for (int t = 0; t < trials; t++) {
            int cell = (int)(rnd_u64() % 1008), issb = (int)(rnd_u64() % 8);
            static double out[2 * 4 * 300], grid[4 * 240 * 2];
            nr_ssb_synth(256, cell, issb, out, grid);
            double H[480];
            freq_channel(240, 256, 3, 4, H);   /* up to ~1 us of delay */
            double s = sqrt(pow(10, -snr / 10.0) / 2);
            float g[4 * 240 * 2];
            for (int l = 0; l < 4; l++)
                for (int k = 0; k < 240; k++) {
                    double *e = grid + 2 * (240 * l + k);
                    g[2 * (240 * l + k)] = (float)(H[2 * k] * e[0] - H[2 * k + 1] * e[1] + s * rnd_gauss());
                    g[2 * (240 * l + k) + 1] = (float)(H[2 * k] * e[1] + H[2 * k + 1] * e[0] + s * rnd_gauss());
                }
            float y[288], m[8];
            dsp_sync_nr_pbch_dmrs_extract(g, cell, y);
            ok += dsp_sync_nr_pbch_dmrs_detect(y, cell, m) == issb;
        }
        double pd = (double)ok / trials;
        printf("PBCH DMRS i_SSB (8 hyp), 3-tap, SNR %d dB: Pd %.2f\n", snr, pd);
        CHECK(pd >= (snr < 0 ? 0.9 : 0.99), "PBCH DMRS Pd %.2f", pd);
    }
}

static void test_meas(void)
{
    /* SSS-based RSRP/SINR: flat-ish channel, known SNR */
    for (int snr = 0; snr <= 20; snr += 10) {
        double es = 0, en = 0, ehp = 0, en0 = 0;
        int n = 200;
        for (int t = 0; t < n; t++) {
            double H[254];
            freq_channel(127, 2048, 2, 4, H);   /* nearly flat over 127 */
            double g = 0.5;   /* RSRP = g^2 E|H|^2 */
            for (int k = 0; k < 254; k++) H[k] *= g;
            int8_t d[127];
            dsp_sync_nr_sss_seq(5, 1, d);
            float y[254], x[254];
            double n0 = g * g * pow(10, -snr / 10.0);
            apply(H, d, NULL, 127, n0, y);
            for (int k = 0; k < 127; k++) { x[2 * k] = d[k]; x[2 * k + 1] = 0; }
            double hp = 0;
            for (int k = 0; k < 127; k++) hp += H[2 * k] * H[2 * k] + H[2 * k + 1] * H[2 * k + 1];
            hp /= 127;
            struct dsp_sync_meas m;
            dsp_sync_meas_ref(y, x, 127, 9, y, 127, &m);
            es += m.rsrp;
            ehp += hp;
            en += m.noise;
            en0 += n0;
        }
        double brsrp = 10 * log10(es / ehp), bn = 10 * log10(en / en0);
        printf("SSS measurement at SNR %2d dB (Rayleigh, 200 drops): RSRP bias %+.2f dB, noise bias %+.2f dB\n", snr,
               brsrp, bn);
        CHECK(fabs(brsrp) < 0.3 && fabs(bn) < 0.3, "measurement bias");
    }
}

int main(int argc, char **argv)
{
    int trials = argc > 1 ? atoi(argv[1]) : 100;
    rnd_seed(777);
    test_nr(trials);
    test_lte(trials);
    test_pbch(trials);
    test_meas();
    printf("%s (%d failures)\n", ref_fail ? "FAILED" : "PASSED", ref_fail);
    return ref_fail != 0;
}
