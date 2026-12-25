/* End-to-end block error rates: cpu-fec channel coding + this demapper
 * through AWGN, against a double-precision max-log demapper quantised to
 * the same int8 scale (4 x natural LLR). Same frames and noise for every
 * demapper.
 *
 *   bler_modem nr  <scheme> <A> <R*1024> <SNR dB> [<SNR2 dB>] <frames>
 *       5G NR PDSCH-style: one LDPC code block, rate matching, mapping.
 *       With SNR2: HARQ, rv0 at SNR then rv2 at SNR2 soft-combined in
 *       the rate-recovery buffer (LLRs must be on an absolute scale);
 *       reports each transmission alone and the combination.
 *   bler_modem dvb <frame> "<MODCOD>" <Es/N0 dB> <frames>
 *       DVB-S2/S2X: BCH + LDPC, bit interleaver, mapping.
 *   bler_modem acc
 *       LLR accuracy of each demapper against exact max-log.
 *
 * Built with -DWITH_ARMRAL (and libarmral), ArmRAL's demodulator is a
 * fourth demapper for QPSK..256QAM (cs16 Q2.13 input, ulp = 512 n0 / d).
 *
 * scheme: qpsk 16qam 64qam 256qam 1024qam.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/modem.h"
#include "dvb/dvb.h"
#include "nr5g/nr5g.h"
#ifdef WITH_ARMRAL
#include "armral.h"
#endif

static uint64_t rs = 88172645463325252ull;
static double urand(void)
{
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return ((rs >> 11) + 0.5) / 9007199254740992.0;
}
static double gauss(void) { return sqrt(-2 * log(urand())) * cos(6.283185307179586 * urand()); }

/* reference: exact max-log in double, rounded to the library's int8 scale */
static void ref_demod(const dsp_mod_t *m, const dsp_cf32_t *x, size_t n, double n0, int8_t *llr)
{
    const int q = dsp_mod_bits(m), M = 1 << q;
    const dsp_cf32_t *p = dsp_mod_points(m);
    for (size_t k = 0; k < n; k++) {
        double d[1024];
        for (int l = 0; l < M; l++)
            d[l] = (x[k].re - p[l].re) * (double)(x[k].re - p[l].re) + (x[k].im - p[l].im) * (double)(x[k].im - p[l].im);
        for (int i = 0; i < q; i++) {
            double a0 = 1e300, a1 = 1e300;
            for (int l = 0; l < M; l++) {
                if (l >> (q - 1 - i) & 1)
                    a1 = d[l] < a1 ? d[l] : a1;
                else
                    a0 = d[l] < a0 ? d[l] : a0;
            }
            long v = lrint(4 * (a1 - a0) / n0);
            llr[k * q + i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        }
    }
}

#ifdef WITH_ARMRAL
enum { NDEM = 4 };
static const char *dname[NDEM] = {"cs16", "cf32", "float-ref", "ArmRAL"};
#else
enum { NDEM = 3 };
static const char *dname[NDEM] = {"cs16", "cf32", "float-ref"};
#endif

static void channel(const dsp_mod_t *m, const uint8_t *bits, size_t n, double n0, dsp_cf32_t *x, dsp_cs16_t *y)
{
    dsp_mod_map_cf32(m, bits, n, x);
    double s = sqrt(n0 / 2);
    for (size_t k = 0; k < n; k++) {
        x[k].re += (float)(s * gauss());
        x[k].im += (float)(s * gauss());
        float r = x[k].re * 8192, i = x[k].im * 8192;
        y[k].re = (int16_t)lrintf(r > 32767 ? 32767 : r < -32768 ? -32768 : r);
        y[k].im = (int16_t)lrintf(i > 32767 ? 32767 : i < -32768 ? -32768 : i);
    }
}

static void demod(int dm, const dsp_mod_t *m, const dsp_cf32_t *x, const dsp_cs16_t *y, size_t n, double n0,
                  int8_t *llr)
{
    if (dm == 0)
        dsp_demod_llr_cs16_i8(m, y, n, (float)n0, NULL, llr);
    else if (dm == 1)
        dsp_demod_llr_cf32_i8(m, x, n, (float)n0, NULL, llr);
    else if (dm == 2)
        ref_demod(m, x, n, n0, llr);
#ifdef WITH_ARMRAL
    else {
        /* ArmRAL scales by 1/ulp: the same LLR scale as ours (4 x natural,
         * exact on its linear segments) is ulp = 512 n0 / d (integer). */
        const int q = dsp_mod_bits(m);
        const double d = dsp_mod_points(m)[0].re > 0 ? 1 / sqrt(q == 2 ? 2 : q == 4 ? 10 : q == 6 ? 42 : 170) : 0;
        long ulp = lrint(512 * n0 / d);
        ulp = ulp < 2 ? 2 : ulp > 32768 ? 32768 : ulp;
        armral_modulation_type at = q == 2 ? ARMRAL_MOD_QPSK : q == 4 ? ARMRAL_MOD_16QAM
                                  : q == 6 ? ARMRAL_MOD_64QAM : ARMRAL_MOD_256QAM;
        armral_demodulation((uint32_t)n, (uint16_t)ulp, at, (const armral_cmplx_int16_t *)y, llr);
    }
#endif
}

/* LLR accuracy against exact max-log (double, rounded to the same scale) */
static int run_acc(int argc, char **argv)
{
    const char *names[] = {"qpsk", "16qam", "64qam", "256qam", "1024qam"};
    printf("%-8s %5s | %-26s | mean |err|, max |err|, share |err| > 1 (int8 LSB)\n", "scheme", "SNR", "demapper");
    for (int sch = 0; sch < 4 + (NDEM == 3); sch++) {
        const dsp_mod_t *m = dsp_mod_nr(DSP_MOD_QPSK + sch);
        const int q = dsp_mod_bits(m);
        const size_t n = 4096;
        uint8_t *b = malloc(n * q);
        int8_t *ref = malloc(n * q), *l = malloc(n * q);
        dsp_cf32_t *x = malloc(n * sizeof *x);
        dsp_cs16_t *y = malloc(n * sizeof *y);
        const double snr0[5] = {0, 4, 10, 16, 22};
        for (int si = 0; si < 3; si++) {
            double snr = snr0[sch] + 6 * si, n0 = pow(10, -snr / 10);
            for (size_t i = 0; i < n * q; i++)
                b[i] = urand() < 0.5;
            channel(m, b, n, n0, x, y);
            for (size_t k = 0; k < n; k++) {   /* reference on the cs16 input */
                x[k].re = y[k].re / 8192.0f;
                x[k].im = y[k].im / 8192.0f;
            }
            ref_demod(m, x, n, n0, ref);
            for (int dm = 0; dm < NDEM; dm++) {
                if (dm == 2)
                    continue;
                demod(dm, m, x, y, n, n0, l);
                double s = 0, mx = 0;
                long big = 0;
                for (size_t i = 0; i < n * q; i++) {
                    double e = fabs((double)l[i] - ref[i]);
                    s += e;
                    mx = e > mx ? e : mx;
                    big += e > 1;
                }
                printf("%-8s %5.1f | %-26s | %6.2f %5.0f %6.2f%%\n", names[sch], snr, dname[dm], s / (n * q), mx,
                       100.0 * big / (n * q));
            }
        }
    }
    (void)argc; (void)argv;
    return 0;
}

static int run_nr(int argc, char **argv)
{
    const char *names[] = {"qpsk", "16qam", "64qam", "256qam", "1024qam"};
    int sch = -1;
    for (int i = 0; i < 5; i++)
        if (!strcmp(argv[2], names[i]))
            sch = i;
    if (sch < 0 || (argc != 7 && argc != 8))
        return 2;
    const dsp_mod_t *m = dsp_mod_nr(DSP_MOD_QPSK + sch);
    const int Qm = dsp_mod_bits(m);
    const int A = atoi(argv[3]), R = atoi(argv[4]);
    const double snr0 = atof(argv[5]), snr1 = argc == 8 ? atof(argv[6]) : 0;
    const int harq = argc == 8, frames = atoi(argv[argc - 1]);
    int bg = nr5g_ldpc_select_bg((uint32_t)A, R);
    struct nr5g_ldpc_seg s;
    const int L = A > 3824 ? 24 : 16;
    if (nr5g_ldpc_segment((uint32_t)(A + L), bg, &s) || s.C != 1) {
        fprintf(stderr, "use A with a single code block\n");
        return 2;
    }
    uint32_t E = (uint32_t)((double)(A + L) * 1024 / R / Qm + 0.5) * Qm;
    size_t ns = E / Qm;
    uint8_t *tb = malloc(A + 24), *c = malloc(8448), *d = malloc(68 * 384), *e = malloc(E), *cd = malloc(8448);
    int8_t *llr = malloc(E), (*w)[68 * 384] = malloc(sizeof *w * NDEM * 3);
    dsp_cf32_t *x = malloc(ns * sizeof *x);
    dsp_cs16_t *y = malloc(ns * sizeof *y);
    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 10, .offset = 2};
    int err[NDEM][3] = {{0}};
    for (int f = 0; f < frames; f++) {
        for (int i = 0; i < A; i++)
            tb[i] = urand() < 0.5;
        nr5g_crc_attach(L == 24 ? NR5G_CRC24A : NR5G_CRC16, tb, (uint32_t)A);
        nr5g_ldpc_cb_get(&s, tb, 0, c);
        nr5g_ldpc_encode(&s, c, d);
        memset(w, 0, sizeof *w * NDEM * 3);
        for (int t = 0; t < 1 + harq; t++) {
            struct nr5g_ldpc_rm rm;
            nr5g_ldpc_rm_params(&s, t ? 2 : 0, E, Qm, 0, &rm);
            nr5g_ldpc_rate_match(&s, &rm, d, e);
            double n0 = pow(10, -(t ? snr1 : snr0) / 10);
            channel(m, e, ns, n0, x, y);
            for (int dm = 0; dm < NDEM; dm++) {
                demod(dm, m, x, y, ns, n0, llr);
                nr5g_ldpc_rate_recover(&s, &rm, llr, w[dm * 3 + t]);   /* this transmission alone */
                nr5g_ldpc_rate_recover(&s, &rm, llr, w[dm * 3 + 2]);   /* combined */
            }
        }
        for (int dm = 0; dm < NDEM; dm++)
            for (int v = 0; v < 3; v++) {
                if (!harq && v)
                    continue;
                if (harq && v == 2) {
                    cfg.n_rx = 0;
                } else {
                    struct nr5g_ldpc_rm rm;
                    nr5g_ldpc_rm_params(&s, v ? 2 : 0, E, Qm, 0, &rm);
                    cfg.n_rx = rm.k0 + E < rm.Ncb ? rm.k0 + E : 0;
                    if (v)
                        cfg.n_rx = 0;
                }
                int it = nr5g_ldpc_decode(dec, &s, &cfg, w[dm * 3 + v], cd);
                int ok = it > 0 && nr5g_crc(L == 24 ? NR5G_CRC24A : NR5G_CRC16, cd, (uint32_t)(A + L)) == 0 &&
                         !memcmp(cd, tb, (size_t)A);
                err[dm][v] += !ok;
            }
    }
    printf("NR %s A=%d R=%d/1024 BG%d Z=%d E=%u, %d frames\n", argv[2], A, R, s.bg, s.Z, E, frames);
    for (int dm = 0; dm < NDEM; dm++) {
        if (harq)
            printf("  %-9s rv0 @%5.2f dB BLER %.4f | rv2 @%5.2f dB BLER %.4f | combined BLER %.4f\n", dname[dm], snr0,
                   err[dm][0] / (double)frames, snr1, err[dm][1] / (double)frames, err[dm][2] / (double)frames);
        else
            printf("  %-9s SNR %5.2f dB BLER %.4f\n", dname[dm], snr0, err[dm][0] / (double)frames);
    }
    nr5g_ldpc_dec_free(dec);
    return 0;
}

static int run_dvb(int argc, char **argv)
{
    if (argc != 6)
        return 2;
    const int frame = atoi(argv[2]);
    const char *mc = argv[3];
    const double esn0 = atof(argv[4]);
    const int frames = atoi(argv[5]);
    const dsp_mod_t *m = dsp_mod_dvb(frame, mc);
    const char *rate = strrchr(mc, ' ');
    if (!m || !rate)
        return 2;
    int num = atoi(rate + 1), den = atoi(strchr(rate, '/') + 1);
    int std = (!strncmp(mc, "QPSK", 4) || !strncmp(mc, "8PSK", 4) || !strncmp(mc, "16APSK", 6) ||
               !strncmp(mc, "32APSK", 6)) && den <= 10 ? 1 : 2;
    const struct dvb_code *code = dvb_code_find(std, frame, num, den);
    if (!code) {
        fprintf(stderr, "no code %d/%d\n", num, den);
        return 2;
    }
    uint8_t pat[8];
    int cols = dvb_bil_pattern(std, frame, mc, pat);
    const int q = dsp_mod_bits(m);
    const size_t N = code->N, ns = (N + q - 1) / q;
    uint8_t *mb = malloc(N), *b = malloc(N), *cw = malloc(N), *il = malloc(ns * q), *o = malloc(N);
    int8_t *llr = malloc(ns * q), *dl = malloc(N);
    dsp_cf32_t *x = malloc(ns * sizeof *x);
    dsp_cs16_t *y = malloc(ns * sizeof *y);
    struct dvb_ldpc_dec *dd = dvb_ldpc_dec_new();
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = 50, .offset = 2};
    double n0 = pow(10, -esn0 / 10);
    int err[NDEM] = {0};
    for (int f = 0; f < frames; f++) {
        for (uint32_t k = 0; k < code->Kbch; k++)
            mb[k] = urand() < 0.5;
        memset(b, 0, code->K - code->Nbch);
        dvb_bch_encode(code, mb, b + code->K - code->Nbch);
        dvb_ldpc_encode(code, b, cw);
        memset(il, 0, ns * q);
        if (cols > 0)
            dvb_bit_interleave(cw, (int)N, cols, pat, il);
        else
            memcpy(il, cw, N);
        channel(m, il, ns, n0, x, y);
        for (int dm = 0; dm < NDEM; dm++) {
            demod(dm, m, x, y, ns, n0, llr);
            if (cols > 0)
                dvb_bit_deinterleave_llr(llr, (int)N, cols, pat, dl);
            else
                memcpy(dl, llr, N);
            dvb_ldpc_decode(dd, code, &cfg, dl, o);
            uint8_t *ob = o + code->K - code->Nbch;
            err[dm] += dvb_bch_decode(code, ob) < 0 || memcmp(ob, mb, code->Kbch) != 0;
        }
    }
    printf("DVB %s frame %d (LDPC %d/%d, N=%zu), Es/N0 %.2f dB, %d frames\n", mc, frame, num, den, N, esn0, frames);
    for (int dm = 0; dm < NDEM; dm++)
        printf("  %-9s FER %.4f\n", dname[dm], err[dm] / (double)frames);
    dvb_ldpc_dec_free(dd);
    return 0;
}

int main(int argc, char **argv)
{
    int r = 2;
    if (argc > 1 && !strcmp(argv[1], "nr"))
        r = run_nr(argc, argv);
    else if (argc > 1 && !strcmp(argv[1], "dvb"))
        r = run_dvb(argc, argv);
    else if (argc > 1 && !strcmp(argv[1], "acc"))
        r = run_acc(argc, argv);
    if (r == 2)
        fprintf(stderr, "usage: see the comment at the top of bler_modem.c\n");
    return r;
}
