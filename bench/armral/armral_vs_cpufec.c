/* Arm RAN Acceleration Library (ArmRAL) vs cpu-fec on identical code blocks
 * and noise, one core. AArch64 only (ArmRAL does not build elsewhere).
 *
 *   armral_vs_cpufec check                      encoders agree, noiseless decode
 *   armral_vs_cpufec fer <frames> [iters]       FER vs Es/N0, LDPC/polar/turbo
 *   armral_vs_cpufec speed [seconds] [iters]    us per block, both libraries
 *
 * Both decoders get the same int8 LLRs, 8y/sigma^2 (QPSK, Es/N0 per symbol),
 * which is also ArmRAL's own demodulator scaling (ulp = 2^10 sigma^2 sqrt2
 * on Q2.13 symbols) and cpu-fec's recommended scale. SCALE_ARMRAL multiplies
 * ArmRAL's LLRs, to check its error rate is not limited by the scale. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "nr5g/nr5g.h"
#include "lte/lte.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double gauss(void)
{
    double u = ((rnd() >> 11) + 1.0) / 9007199254740993.0, v = ((rnd() >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
static int8_t sat(double x) { long q = lrint(x); return q > 127 ? 127 : q < -127 ? -127 : (int8_t)q; }
static double scale_armral = 1.0;
/* Channel: bits b[0..n) -> LLRs for cpu-fec (lc) and ArmRAL (la). snr = Es/N0 dB. */
static void channel(const uint8_t *b, int n, double snr, int8_t *lc, int8_t *la)
{
    double sigma = sqrt(1.0 / pow(10, snr / 10));         /* QPSK Es/N0: +-1 per bit, sigma per dimension */
    for (int i = 0; i < n; i++) {
        double y = (b[i] ? -1 : 1) + (snr < 99 ? sigma * gauss() : 0), s = snr < 99 ? sigma : 0.5;
        lc[i] = sat(2 * y / (s * s) * 4);
        la[i] = sat(2 * y / (s * s) * 4 * scale_armral);
    }
}
static void pack(const uint8_t *b, uint8_t *p, int n) { nr5g_pack(b, p, n); }

/* ---- LDPC ---------------------------------------------------------------- */
struct lcase { const char *name; int bg; uint32_t Kp, E; double snr; };
static const struct lcase lcases[] = {
    {"LDPC BG1 Z=384 R=1/3", 1, 8448, 25344, -0.5},
    {"LDPC BG1 Z=384 R=8/9", 1, 8448, 9504, 7.5},
    {"LDPC BG2 Z=384 R=1/5", 2, 3840, 19200, -3.5},
    {"LDPC BG2 Z=384 R=2/3", 2, 3840, 5760, 4.5},
};
struct ldpc_ctx {
    struct nr5g_ldpc_seg s; struct nr5g_ldpc_dec *dec; uint32_t na;
    uint8_t c[8448], cp[1056], d[68 * 384], out[8448], ao[1056 + 8];
    int8_t wc[68 * 384], wa[68 * 384];
};
static void ldpc_frame(struct ldpc_ctx *x, const struct lcase *lc, double snr)
{
    for (int i = 0; i < x->s.K; i++) x->c[i] = rnd() & 1;
    nr5g_ldpc_encode(&x->s, x->c, x->d);
    pack(x->c, x->cp, x->s.K);
    memset(x->wc, 0, sizeof x->wc); memset(x->wa, 0, sizeof x->wa);
    channel(x->d, lc->E, snr, x->wc, x->wa);
    x->na = (lc->E + x->s.Z - 1) / x->s.Z * x->s.Z;              /* ArmRAL: whole columns */
}
/* Returns iterations (negative on failure) and sets *err. */
static int ldpc_dec(struct ldpc_ctx *x, const struct lcase *lc, int m, int iters, int fixed, int *err)
{
    if (m == 0) {
        struct nr5g_ldpc_dec_cfg cfg = {.max_iter = iters, .offset = 2, .n_rx = lc->E, .fixed_iter = fixed};
        int it = nr5g_ldpc_decode(x->dec, &x->s, &cfg, x->wc, x->out);
        uint8_t pk[1056]; pack(x->out, pk, x->s.K);
        *err = memcmp(pk, x->cp, x->s.K / 8) != 0;
        return it;
    }
    uint32_t its = 0;
    uint32_t opt = ARMRAL_LDPC_CRC_NO | (fixed ? ARMRAL_LDPC_PARITY_CHECK_DISABLE : ARMRAL_LDPC_PARITY_CHECK_ENABLE);
    armral_ldpc_decode_block(x->na, x->wa, lc->bg == 1 ? LDPC_BASE_GRAPH_1 : LDPC_BASE_GRAPH_2, x->s.Z, 0,
                             x->ao, iters, &its, opt);
    *err = memcmp(x->ao, x->cp, x->s.K / 8) != 0;
    return (int)its;
}

/* ---- Polar (UCI on PUCCH/PUSCH style: CRC11, i_il = 0, i_bil = 1) ------- */
struct pcase { const char *name; int A, E, L; double snr; };
static const struct pcase pcases[] = {
    {"Polar A=40 E=180 L=8", 40, 180, 8, -3.0},
    {"Polar A=200 E=864 L=8", 200, 864, 8, -3.5},
    {"Polar A=40 E=180 L=1", 40, 180, 1, -1.5},
};
struct polar_ctx {
    struct nr5g_polar_dec *dec; const struct nr5g_polar *p; int K;
    uint8_t frozen[1024], c[1024], f[8192], out[1024], u[8 * 128], cc[128], cb[1024];
    int8_t lc[8192], la[8192], ra[1024]; int16_t d16[1024];
};
static int crc_ok(const uint8_t *c, int K, void *ctx) { (void)ctx; return nr5g_crc(NR5G_CRC11, c, K) == 0; }
static int polar_setup(struct polar_ctx *x, const struct pcase *pc)
{
    x->K = pc->A + 11;
    x->dec = nr5g_polar_dec_new(pc->L);
    x->p = nr5g_polar_dec_code(x->dec, x->K, pc->E, 10, 0, 1, 0, 0);
    if (!x->p) return -1;
    armral_polar_frozen_mask(x->p->N, pc->E, x->K, 0, 0, x->frozen);
    int diff = 0;                                    /* same code construction? */
    for (int i = 0; i < x->p->N; i++)
        diff += (x->frozen[i] == 0xFF) != (x->p->kind[i] == 0);
    return diff;
}
static void polar_frame(struct polar_ctx *x, const struct pcase *pc, double snr)
{
    for (int i = 0; i < pc->A; i++) x->c[i] = rnd() & 1;
    nr5g_crc_attach(NR5G_CRC11, x->c, pc->A);
    nr5g_polar_encode(x->p, x->c, x->f);
    channel(x->f, pc->E, snr, x->lc, x->la);
}
static int polar_dec(struct polar_ctx *x, const struct pcase *pc, int m)
{
    int N = x->p->N;
    if (m == 0) {
        nr5g_polar_rate_recover(x->p, x->lc, x->d16);
        nr5g_polar_decode(x->dec, x->p, x->d16, crc_ok, NULL, x->out);
        return memcmp(x->out, x->c, x->K) != 0;
    }
    armral_polar_rate_recovery(N, pc->E, x->K, ARMRAL_POLAR_IBIL_ENABLE, x->la, x->ra);
    armral_polar_decode_block(N, x->frozen, pc->L, x->ra, x->u);
    int pick = 0;                                    /* CRC-aided selection */
    for (int l = 0; l < pc->L; l++) {
        armral_polar_subchannel_deinterleave(x->K, x->frozen, x->u + l * N / 8, x->cc);
        nr5g_unpack(x->cc, x->cb, x->K);
        if (crc_ok(x->cb, x->K, NULL)) { pick = l; break; }
    }
    armral_polar_subchannel_deinterleave(x->K, x->frozen, x->u + pick * N / 8, x->cc);
    nr5g_unpack(x->cc, x->cb, x->K);
    return memcmp(x->cb, x->c, x->K) != 0;
}

/* ---- Turbo (rate 1/3, all 3K+12 bits) ------------------------------------ */
struct tcase { const char *name; int K; double snr; };
static const struct tcase tcases[] = {
    {"Turbo K=6144 R=1/3", 6144, -1.4},
    {"Turbo K=1024 R=1/3", 1024, -1.0},
};
struct turbo_ctx {
    struct lte_turbo_dec *dec; uint16_t *perm;
    uint8_t c[6144], cp[768], d[3 * 6148], out[6144], ao[768];
    int8_t wc[3 * 6148], wa[3 * 6148];
};
static void turbo_frame(struct turbo_ctx *x, const struct tcase *tc, double snr)
{
    int K = tc->K;
    for (int i = 0; i < K; i++) x->c[i] = rnd() & 1;
    lte_turbo_encode(K, x->c, x->d);
    pack(x->c, x->cp, K);
    channel(x->d, 3 * (K + 4), snr, x->wc, x->wa);
}
static int turbo_dec(struct turbo_ctx *x, const struct tcase *tc, int m, int iters)
{
    int K = tc->K;
    if (m == 0) {
        lte_turbo_decode(x->dec, K, x->wc, iters, NULL, NULL, x->out);
        uint8_t pk[768]; pack(x->out, pk, K);
        return memcmp(pk, x->cp, K / 8) != 0;
    }
    armral_turbo_decode_block(x->wa, x->wa + K + 4, x->wa + 2 * (K + 4), K, x->ao, iters, x->perm);
    return memcmp(x->ao, x->cp, K / 8) != 0;
}

/* ---- main ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "check";
    if (getenv("SCALE_ARMRAL")) scale_armral = atof(getenv("SCALE_ARMRAL"));
    static struct ldpc_ctx lx; static struct polar_ctx px; static struct turbo_ctx tx;
    lx.dec = nr5g_ldpc_dec_new();
    tx.dec = lte_turbo_dec_new();
    tx.perm = malloc(sizeof(uint16_t) * 2 * 188 * 6144 + 4096);   /* generous; see armral_turbo_perm_idx_init */
    armral_turbo_perm_idx_init(tx.perm);
    const int nl = sizeof lcases / sizeof *lcases, np = sizeof pcases / sizeof *pcases,
              nt = sizeof tcases / sizeof *tcases;

    if (!strcmp(mode, "check")) {
        int bad = 0;
        for (int i = 0; i < nl; i++) {           /* encoders agree; noiseless decode */
            const struct lcase *lc = &lcases[i];
            nr5g_ldpc_segment(lc->Kp, lc->bg, &lx.s);
            ldpc_frame(&lx, lc, 100);
            static uint8_t ae[68 * 384 / 8], dp[68 * 384 / 8];
            armral_ldpc_encode_block(lx.cp, lc->bg == 1 ? LDPC_BASE_GRAPH_1 : LDPC_BASE_GRAPH_2, lx.s.Z, 0, ae);
            pack(lx.d, dp, lx.s.N);
            int enc = memcmp(ae, dp, lx.s.N / 8) != 0, e0, e1;
            ldpc_dec(&lx, lc, 0, 10, 0, &e0); ldpc_dec(&lx, lc, 1, 10, 0, &e1);
            printf("%-22s encoder %s, noiseless decode cpu-fec %s ArmRAL %s\n", lc->name, enc ? "DIFFERS" : "same",
                   e0 ? "FAIL" : "ok", e1 ? "FAIL" : "ok");
            bad += enc + e0 + e1;
        }
        for (int i = 0; i < np; i++) {
            const struct pcase *pc = &pcases[i];
            int diff = polar_setup(&px, pc);
            polar_frame(&px, pc, 100);
            int e0 = polar_dec(&px, pc, 0), e1 = polar_dec(&px, pc, 1);
            printf("%-22s frozen sets %s, noiseless decode cpu-fec %s ArmRAL %s\n", pc->name,
                   diff ? "DIFFER" : "same", e0 ? "FAIL" : "ok", e1 ? "FAIL" : "ok");
            bad += (diff != 0) + e0 + e1;
            nr5g_polar_dec_free(px.dec);
        }
        for (int i = 0; i < nt; i++) {
            const struct tcase *tc = &tcases[i];
            int K = tc->K;
            turbo_frame(&tx, tc, 100);
            static uint8_t a0[6148 / 8 + 1], a1[6148 / 8 + 1], a2[6148 / 8 + 1], dp[6148 / 8 + 1];
            armral_turbo_encode_block(tx.cp, K, a0, a1, a2);
            int enc = 0;
            const uint8_t *as[3] = {a0, a1, a2};
            for (int s = 0; s < 3; s++) { pack(tx.d + s * (K + 4), dp, K + 4); enc += memcmp(as[s], dp, (K + 4) / 8) != 0; }
            int e0 = turbo_dec(&tx, tc, 0, 6), e1 = turbo_dec(&tx, tc, 1, 6);
            printf("%-22s encoder %s, noiseless decode cpu-fec %s ArmRAL %s\n", tc->name, enc ? "DIFFERS" : "same",
                   e0 ? "FAIL" : "ok", e1 ? "FAIL" : "ok");
            bad += enc + e0 + e1;
        }
        {   /* CRC24A over a packed transport block */
            static uint8_t tb[1056]; for (int i = 0; i < 1056; i++) tb[i] = rnd();
            uint64_t a = 0; armral_crc_compute(ARMRAL_CRC_24A, 8448, tb, &a);
            uint32_t c = nr5g_crc_packed(NR5G_CRC24A, tb, 1056);
            printf("%-22s %s\n", "CRC24A 8448 bits", a == c ? "same" : "DIFFERS"); bad += a != c;
        }
        printf(bad ? "check: %d problems\n" : "check: all agree\n", bad);
        return bad != 0;
    }

    if (!strcmp(mode, "fer")) {
        int nfr = argc > 2 ? atoi(argv[2]) : 200, iters = argc > 3 ? atoi(argv[3]) : 10;
        printf("FER, %d frames per point, LDPC max %d iterations, turbo 6 iterations, polar CA-SCL\n", nfr, iters);
        printf("%-22s %6s %10s %10s\n", "case", "Es/N0", "cpu-fec", "ArmRAL");
        for (int i = 0; i < nl; i++) {
            const struct lcase *lc = &lcases[i];
            nr5g_ldpc_segment(lc->Kp, lc->bg, &lx.s);
            for (double snr = lc->snr - 0.6; snr <= lc->snr + 1.01; snr += 0.2) {
                int f[2] = {0, 0}, e;
                for (int n = 0; n < nfr; n++) {
                    ldpc_frame(&lx, lc, snr);
                    for (int m = 0; m < 2; m++) { ldpc_dec(&lx, lc, m, iters, 0, &e); f[m] += e; }
                }
                printf("%-22s %6.1f %10.3f %10.3f\n", lc->name, snr, (double)f[0] / nfr, (double)f[1] / nfr);
            }
        }
        for (int i = 0; i < np; i++) {
            const struct pcase *pc = &pcases[i];
            polar_setup(&px, pc);
            for (double snr = pc->snr - 2.0; snr <= pc->snr + 1.51; snr += 0.25) {
                int f[2] = {0, 0};
                for (int n = 0; n < nfr; n++) {
                    polar_frame(&px, pc, snr);
                    for (int m = 0; m < 2; m++) f[m] += polar_dec(&px, pc, m);
                }
                printf("%-22s %6.2f %10.3f %10.3f\n", pc->name, snr, (double)f[0] / nfr, (double)f[1] / nfr);
            }
            nr5g_polar_dec_free(px.dec);
        }
        for (int i = 0; i < nt; i++) {
            const struct tcase *tc = &tcases[i];
            for (double snr = tc->snr - 0.6; snr <= tc->snr + 0.61; snr += 0.2) {
                int f[2] = {0, 0};
                for (int n = 0; n < nfr; n++) {
                    turbo_frame(&tx, tc, snr);
                    for (int m = 0; m < 2; m++) f[m] += turbo_dec(&tx, tc, m, 6);
                }
                printf("%-22s %6.1f %10.3f %10.3f\n", tc->name, snr, (double)f[0] / nfr, (double)f[1] / nfr);
            }
        }
        return 0;
    }

    /* speed: us per block at the case's Es/N0 (early termination where the
     * library has it) and with fixed iterations (LDPC on random LLRs). */
    double secs = argc > 2 ? atof(argv[2]) : 1.0;
    int iters = argc > 3 ? atoi(argv[3]) : 10;
    enum { NF = 16 };
    printf("%-22s | %-30s | %-30s | %s\n", "case", "cpu-fec us/blk Mbps (avg it)", "ArmRAL us/blk Mbps (avg it)",
           "ratio");
    for (int i = 0; i < nl; i++) {
        const struct lcase *lc = &lcases[i];
        nr5g_ldpc_segment(lc->Kp, lc->bg, &lx.s);
        for (int fx = 0; fx < 2; fx++) {
            static struct ldpc_ctx fr[NF];
            for (int f = 0; f < NF; f++) {
                fr[f].s = lx.s; fr[f].dec = lx.dec;
                ldpc_frame(&fr[f], lc, fx ? -20 : lc->snr);
            }
            double us[2], it[2];
            for (int m = 0; m < 2; m++) {
                long n = 0, its = 0; int e; double t0 = now(), t;
                do { for (int f = 0; f < NF; f++, n++) its += abs(ldpc_dec(&fr[f], lc, m, iters, fx, &e)); t = now() - t0; } while (t < secs);
                us[m] = t / n * 1e6; it[m] = (double)its / n;
            }
            printf("%-22s | %-6s %9.1f %7.1f (%5.2f) | %9.1f %7.1f (%5.2f) | %.2fx\n", lc->name, fx ? "fixed" : "ET",
                   us[0], lc->Kp / us[0], it[0], us[1], lc->Kp / us[1], it[1], us[1] / us[0]);
        }
    }
    for (int i = 0; i < np; i++) {
        const struct pcase *pc = &pcases[i];
        polar_setup(&px, pc);
        polar_frame(&px, pc, pc->snr + 1);
        double us[2];
        for (int m = 0; m < 2; m++) {
            long n = 0; double t0 = now(), t;
            do { for (int f = 0; f < 64; f++, n++) polar_dec(&px, pc, m); t = now() - t0; } while (t < secs);
            us[m] = t / n * 1e6;
        }
        printf("%-22s | %-6s %9.2f %7.1f         | %9.2f %7.1f         | %.2fx\n", pc->name, "",
               us[0], pc->A / us[0], us[1], pc->A / us[1], us[1] / us[0]);
        nr5g_polar_dec_free(px.dec);
    }
    for (int i = 0; i < nt; i++) {
        const struct tcase *tc = &tcases[i];
        turbo_frame(&tx, tc, tc->snr + 1);
        double us[2];
        for (int m = 0; m < 2; m++) {
            long n = 0; double t0 = now(), t;
            do { for (int f = 0; f < 4; f++, n++) turbo_dec(&tx, tc, m, 6); t = now() - t0; } while (t < secs);
            us[m] = t / n * 1e6;
        }
        printf("%-22s | %-6s %9.1f %7.1f         | %9.1f %7.1f         | %.2fx\n", tc->name, "6 it",
               us[0], tc->K / us[0], us[1], tc->K / us[1], us[1] / us[0]);
    }
    {
        static uint8_t tb[1056]; for (int i = 0; i < 1056; i++) tb[i] = rnd();
        double us[2]; volatile uint64_t sink = 0;
        for (int m = 0; m < 2; m++) {
            long n = 0; double t0 = now(), t;
            do {
                for (int f = 0; f < 256; f++, n++) {
                    if (m == 0) sink += nr5g_crc_packed(NR5G_CRC24A, tb, 1056);
                    else { uint64_t a; armral_crc_compute(ARMRAL_CRC_24A, 8448, tb, &a); sink += a; }
                }
                t = now() - t0;
            } while (t < secs);
            us[m] = t / n * 1e6;
        }
        printf("%-22s | %-6s %9.3f %7.0f         | %9.3f %7.0f         | %.2fx\n", "CRC24A 8448 bits", "",
               us[0], 8448 / us[0], us[1], 8448 / us[1], us[1] / us[0]);
    }
    return 0;
}
