/* Zadoff-Chu, low-PAPR, synchronisation and reference-signal sequences
 * (TS 38.211 5.2.2, 6.3.3.1, 7.4.1, 7.4.2; TS 36.211 5.5.1, 6.10, 6.11).
 *
 * These are generated once per configuration, so the code favours
 * exactness over speed: every phase is reduced modulo the sequence length
 * in integers before one double-precision sin/cos, so long sequences carry
 * no accumulated phase error.
 */
#include <math.h>
#include "internal.h"

extern const int8_t ofdm_lowpapr_phi6[30][6] OFDM_HIDDEN;
extern const int8_t ofdm_lowpapr_phi12[30][12] OFDM_HIDDEN;
extern const int8_t ofdm_lowpapr_phi18[30][18] OFDM_HIDDEN;
extern const int8_t ofdm_lowpapr_phi24[30][24] OFDM_HIDDEN;
extern const int8_t ofdm_lte_phi12[30][12] OFDM_HIDDEN;
extern const int8_t ofdm_lte_phi24[30][24] OFDM_HIDDEN;
extern const uint16_t ofdm_prach_root839[838] OFDM_HIDDEN;
extern const uint16_t ofdm_prach_root139[138] OFDM_HIDDEN;
extern const uint16_t ofdm_prach_root1151[1150] OFDM_HIDDEN;
extern const uint16_t ofdm_prach_root571[570] OFDM_HIDDEN;

static const double PI = 3.14159265358979323846;

/* exp(-j 2 pi num / den) */
static inline void cexpm(uint64_t num, uint64_t den, double *re, double *im)
{
    double a = 2.0 * PI * (double)(num % den) / (double)den;
    *re = cos(a);
    *im = -sin(a);
}

/* ---- Zadoff-Chu ---------------------------------------------------------- */
/* Phase index of x_u(m) = exp(-j pi u m (m+1) / N) as exp(-j 2 pi P / N),
 * P = u * m (m+1) / 2 mod N. */
static inline uint64_t zc_phase(uint64_t u, uint64_t m, uint64_t n)
{
    return (u % n) * ((m * (m + 1) / 2) % n) % n;
}

void dsp_seq_zc_cf32(unsigned n_zc, unsigned u, unsigned cs, dsp_cf32_t *out)
{
    for (unsigned n = 0; n < n_zc; n++) {
        double re, im;
        cexpm(zc_phase(u, (n + (uint64_t)cs) % n_zc, n_zc), n_zc, &re, &im);
        out[n].re = (float)re;
        out[n].im = (float)im;
    }
}

static inline int16_t sat16(double v)
{
    long r = lround(v);
    return (int16_t)(r > 32767 ? 32767 : r < -32768 ? -32768 : r);
}

void dsp_seq_zc_cs16(unsigned n_zc, unsigned u, unsigned cs, int16_t amp, dsp_cs16_t *out)
{
    for (unsigned n = 0; n < n_zc; n++) {
        double re, im;
        cexpm(zc_phase(u, (n + (uint64_t)cs) % n_zc, n_zc), n_zc, &re, &im);
        out[n].re = sat16(amp * re);
        out[n].im = sat16(amp * im);
    }
}

static unsigned modinv(unsigned a, unsigned n)   /* n prime, a != 0 mod n */
{
    long t = 0, nt = 1, r = n, nr = a % n;
    while (nr) {
        long q = r / nr, x;
        x = t - q * nt; t = nt; nt = x;
        x = r - q * nr; r = nr; nr = x;
    }
    return (unsigned)(t < 0 ? t + n : t);
}

/* DFT of the cyclically shifted ZC sequence in closed form:
 * X(k) = sum_n x_u((n+cs) mod N) e^{-j2pi nk/N}
 *      = e^{+j2pi cs k/N} * X0 * conj(x_u(w k mod N)),  w = u^{-1} mod N,
 * X0 = sum_n x_u(n) (computed directly in double). */
void dsp_seq_zc_dft_cf32(unsigned n_zc, unsigned u, unsigned cs, dsp_cf32_t *out)
{
    double s_re = 0, s_im = 0;
    for (unsigned n = 0; n < n_zc; n++) {
        double re, im;
        cexpm(zc_phase(u, n, n_zc), n_zc, &re, &im);
        s_re += re; s_im += im;
    }
    unsigned w = modinv(u % n_zc, n_zc);
    for (unsigned k = 0; k < n_zc; k++) {
        /* conj(x_u(m)) * e^{+j2pi cs k/N} = exp(+j 2pi (P(m) + cs k) / N) */
        uint64_t m = (uint64_t)w * k % n_zc;
        uint64_t p = (zc_phase(u, m, n_zc) + (uint64_t)cs * k) % n_zc;
        double re, im;
        cexpm(p, n_zc, &re, &im);
        im = -im;                                /* exp(+j ...) */
        out[k].re = (float)(s_re * re - s_im * im);
        out[k].im = (float)(s_re * im + s_im * re);
    }
}

unsigned dsp_seq_prach_root(unsigned l_ra, unsigned i)
{
    switch (l_ra) {
    case 839: return ofdm_prach_root839[i % 838];
    case 139: return ofdm_prach_root139[i % 138];
    case 1151: return ofdm_prach_root1151[i % 1150];
    case 571: return ofdm_prach_root571[i % 570];
    default: return 0;
    }
}

extern const int16_t ofdm_prach_ncs[3][16][3] OFDM_HIDDEN;

int dsp_seq_prach_ncs(unsigned l_ra, unsigned scs_hz, unsigned zcz_config, unsigned restricted_set)
{
    if (zcz_config > 15) return -1;
    if (l_ra == 839) {
        if (restricted_set > 2) return -1;
        int t = scs_hz == 1250 ? 0 : scs_hz == 5000 ? 1 : -1;
        return t < 0 ? -1 : ofdm_prach_ncs[t][zcz_config][restricted_set];
    }
    if (restricted_set) return -1;
    int c = l_ra == 139 ? 0 : l_ra == 571 ? 1 : l_ra == 1151 ? 2 : -1;
    return c < 0 ? -1 : ofdm_prach_ncs[2][zcz_config][c];
}

/* Unrestricted set (38.211 6.3.3.1): preambles in increasing cyclic shift
 * C_v = v N_CS, v < floor(L / N_CS) (one per root for N_CS = 0), then in
 * increasing logical root index from root_seq_index (cyclic). */
int dsp_seq_prach_roots(unsigned l_ra, unsigned root_seq_index, unsigned ncs,
                        unsigned n_preambles, int *u, unsigned *per_root)
{
    if (!dsp_seq_prach_root(l_ra, 0) || n_preambles == 0) return -1;
    unsigned pr = ncs ? l_ra / ncs : 1;
    if (pr == 0) return -1;
    unsigned nroots = (n_preambles + pr - 1) / pr;
    for (unsigned r = 0; r < nroots; r++) u[r] = (int)dsp_seq_prach_root(l_ra, root_seq_index + r);
    if (per_root) *per_root = pr;
    return (int)nroots;
}

/* ---- low-PAPR sequences, type 1 ------------------------------------------ */
static int is_prime(unsigned n)
{
    if (n < 2) return 0;
    for (unsigned d = 2; d * d <= n; d++) if (n % d == 0) return 0;
    return 1;
}

/* Base sequence r_{u,v}(n) for M >= 36 (38.211 5.2.2.1 / 36.211 5.5.1.1):
 * x_q(m) = exp(-j pi q m (m+1) / N_ZC), r(n) = x_q(n mod N_ZC). */
static void zc_base(unsigned m_zc, unsigned u, unsigned v, double *re, double *im)
{
    unsigned nz = m_zc - 1;
    while (!is_prime(nz)) nz--;
    /* qbar = N (u+1) / 31; q = floor(qbar + 1/2) + v (-1)^floor(2 qbar) */
    uint64_t num = (uint64_t)nz * (u + 1);
    long q = (long)((2 * num + 31) / 62);
    if (v) q += ((2 * num / 31) & 1) ? -1 : 1;
    uint64_t qq = (uint64_t)((q % (long)nz + (long)nz) % (long)nz);
    for (unsigned n = 0; n < m_zc; n++) cexpm(zc_phase(qq, n % nz, nz), nz, &re[n], &im[n]);
}

static int base_seq(unsigned m_zc, unsigned u, unsigned v, int lte, double *re, double *im)
{
    if (u > 29 || v > 1) return -1;
    const int8_t *phi = NULL;
    if (lte) {
        if (m_zc == 12) phi = ofdm_lte_phi12[u];
        else if (m_zc == 24) phi = ofdm_lte_phi24[u];
        else if (m_zc < 36) return -1;
    } else {
        switch (m_zc) {
        case 6: phi = ofdm_lowpapr_phi6[u]; break;
        case 12: phi = ofdm_lowpapr_phi12[u]; break;
        case 18: phi = ofdm_lowpapr_phi18[u]; break;
        case 24: phi = ofdm_lowpapr_phi24[u]; break;
        case 30:
            /* exp(-j pi (u+1)(n+1)(n+2) / 31) = exp(-j 2 pi P / 31) */
            for (unsigned n = 0; n < 30; n++)
                cexpm((uint64_t)(u + 1) * ((n + 1) * (n + 2) / 2), 31, &re[n], &im[n]);
            return v ? -1 : 0;
        default:
            if (m_zc < 36) return -1;
        }
    }
    if (phi) {
        if (v) return -1;                        /* one sequence per group below 72 */
        for (unsigned n = 0; n < m_zc; n++) {
            /* exp(j phi pi / 4), phi in {-3,-1,1,3}: (+-1 +- j) / sqrt(2) */
            double c = 0.70710678118654752440;
            int p = phi[n];
            re[n] = (p == 1 || p == -1) ? c : -c;
            im[n] = p > 0 ? c : -c;
        }
        return 0;
    }
    if (v && m_zc < 72) return -1;
    zc_base(m_zc, u, v, re, im);
    return 0;
}

static int low_papr(unsigned m_zc, unsigned u, unsigned v, unsigned n_cs, unsigned n_cs_max,
                    int lte, dsp_cf32_t *out)
{
    if (m_zc == 0 || m_zc > 4096 || (n_cs_max == 0 && n_cs)) return -1;
    double re[4096], im[4096];
    if (base_seq(m_zc, u, v, lte, re, im)) return -1;
    for (unsigned n = 0; n < m_zc; n++) {
        double cr = 1, ci = 0;
        if (n_cs) {                            /* e^{j alpha n}, alpha = 2 pi n_cs / n_cs_max */
            cexpm((uint64_t)n_cs * n % n_cs_max, n_cs_max, &cr, &ci);
            ci = -ci;
        }
        out[n].re = (float)(re[n] * cr - im[n] * ci);
        out[n].im = (float)(re[n] * ci + im[n] * cr);
    }
    return 0;
}

int dsp_seq_low_papr_cf32(unsigned m_zc, unsigned u, unsigned v, unsigned n_cs,
                          unsigned n_cs_max, dsp_cf32_t *out)
{
    return low_papr(m_zc, u, v, n_cs, n_cs_max, 0, out);
}

int dsp_seq_lte_base_cf32(unsigned m_sc, unsigned u, unsigned v, unsigned n_cs,
                          unsigned n_cs_max, dsp_cf32_t *out)
{
    return low_papr(m_sc, u, v, n_cs, n_cs_max, 1, out);
}

/* ---- synchronisation signals --------------------------------------------- */
/* m-sequence of length 127: x(i+7) = x(i+a) + x(i) mod 2 */
static void mseq127(unsigned init, unsigned a, uint8_t *x)
{
    for (int i = 0; i < 7; i++) x[i] = (init >> i) & 1;
    for (int i = 0; i + 7 < 127; i++) x[i + 7] = x[i + a] ^ x[i];
}

void dsp_seq_nr_pss(unsigned n_id2, int8_t d[127])
{
    uint8_t x[127];
    mseq127(0x76 >> 0, 4, x);  /* [x6..x0] = [1 1 1 0 1 1 0] -> x0=0,x1=1,x2=1,x3=0,x4=1,x5=1,x6=1 */
    for (unsigned n = 0; n < 127; n++) d[n] = (int8_t)(1 - 2 * x[(n + 43 * n_id2) % 127]);
}

void dsp_seq_nr_sss(unsigned n_id1, unsigned n_id2, int8_t d[127])
{
    uint8_t x0[127], x1[127];
    mseq127(1, 4, x0);
    mseq127(1, 1, x1);
    unsigned m0 = 15 * (n_id1 / 112) + 5 * n_id2, m1 = n_id1 % 112;
    for (unsigned n = 0; n < 127; n++)
        d[n] = (int8_t)((1 - 2 * x0[(n + m0) % 127]) * (1 - 2 * x1[(n + m1) % 127]));
}

void dsp_seq_lte_pss_cf32(unsigned n_id2, dsp_cf32_t d[62])
{
    static const unsigned root[3] = {25, 29, 34};
    unsigned u = root[n_id2 % 3];
    for (unsigned n = 0; n < 62; n++) {
        /* n <= 30: exp(-j pi u n (n+1) / 63); n >= 31: exp(-j pi u (n+1)(n+2) / 63) */
        unsigned m = n <= 30 ? n : n + 1;
        double re, im;
        cexpm(zc_phase(u, m, 63), 63, &re, &im);
        d[n].re = (float)re;
        d[n].im = (float)im;
    }
}

/* length-31 m-sequence, x(i+5) = sum of taps, x(0..4) = 0 0 0 0 1 */
static void mseq31(unsigned taps, int8_t *s)
{
    uint8_t x[31] = {0, 0, 0, 0, 1};
    for (int i = 0; i + 5 < 31; i++) {
        unsigned v = 0;
        for (int t = 0; t < 5; t++) if ((taps >> t) & 1) v ^= x[i + t];
        x[i + 5] = (uint8_t)v;
    }
    for (int i = 0; i < 31; i++) s[i] = (int8_t)(1 - 2 * x[i]);
}

void dsp_seq_lte_sss(unsigned n_id1, unsigned n_id2, unsigned subframe, int8_t d[62])
{
    int8_t st[31], ct[31], zt[31];
    mseq31((1u << 2) | 1u, st);                       /* x(i+5) = x(i+2) + x(i) */
    mseq31((1u << 3) | 1u, ct);                       /* x(i+5) = x(i+3) + x(i) */
    mseq31((1u << 4) | (1u << 2) | (1u << 1) | 1u, zt);  /* x(i+5) = x(i+4)+x(i+2)+x(i+1)+x(i) */
    unsigned qp = n_id1 / 30, q = (n_id1 + qp * (qp + 1) / 2) / 30;
    unsigned mp = n_id1 + q * (q + 1) / 2, m0 = mp % 31, m1 = (m0 + mp / 31 + 1) % 31;
    int second = subframe >= 5;
    for (unsigned n = 0; n < 31; n++) {
        int s0 = st[(n + m0) % 31], s1 = st[(n + m1) % 31];
        int c0 = ct[(n + n_id2) % 31], c1 = ct[(n + n_id2 + 3) % 31];
        int z0 = zt[(n + (m0 % 8)) % 31], z1 = zt[(n + (m1 % 8)) % 31];
        if (!second) {
            d[2 * n] = (int8_t)(s0 * c0);
            d[2 * n + 1] = (int8_t)(s1 * c1 * z0);
        } else {
            d[2 * n] = (int8_t)(s1 * c0);
            d[2 * n + 1] = (int8_t)(s0 * c1 * z1);
        }
    }
}

/* ---- reference signals of an allocation ------------------------------------ */
void dsp_seq_dmrs_cf32(uint32_t c_init, int type, unsigned crb_start, unsigned n_prb,
                       float amp, dsp_cf32_t *out)
{
    unsigned per = type == 2 ? 4 : 6;          /* DM-RS REs per PRB */
    dsp_seq_qpsk_cf32(c_init, 2ull * per * crb_start, amp, out, (size_t)per * n_prb);
}

void dsp_seq_dmrs_cs16(uint32_t c_init, int type, unsigned crb_start, unsigned n_prb,
                       int16_t amp, dsp_cs16_t *out)
{
    unsigned per = type == 2 ? 4 : 6;
    dsp_seq_qpsk_cs16(c_init, 2ull * per * crb_start, amp, out, (size_t)per * n_prb);
}

void dsp_seq_pdcch_dmrs_cf32(uint32_t c_init, unsigned crb_start, unsigned n_rb,
                             float amp, dsp_cf32_t *out)
{
    dsp_seq_qpsk_cf32(c_init, 6ull * crb_start, amp, out, 3ull * n_rb);
}

void dsp_seq_lte_crs_cf32(uint32_t c_init, unsigned n_rb_dl, dsp_cf32_t *out)
{
    /* r(m'), m' = m + N_RB^max,DL - N_RB^DL, N_RB^max,DL = 110 */
    dsp_seq_qpsk_cf32(c_init, 2ull * (110 - n_rb_dl), 0.70710678118654752440f, out, 2ull * n_rb_dl);
}
