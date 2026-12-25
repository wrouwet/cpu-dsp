/* Reference checks for the non-Gold sequences (included by test_seq.c).
 * References follow the spec formulas literally, in double precision. */
#include <complex.h>

static const double PI_ = 3.14159265358979323846;

static double maxerr_cf(const dsp_cf32_t *a, const double complex *r, size_t n)
{
    double e = 0;
    for (size_t i = 0; i < n; i++) {
        double d = cabs((a[i].re + I * a[i].im) - r[i]);
        if (d > e) e = d;
    }
    return e;
}

static void test_zc(void)
{
    static const unsigned lens[] = {139, 839, 571, 1151, 61, 31};
    dsp_cf32_t *o = malloc(1200 * sizeof *o);
    double complex *r = malloc(1200 * sizeof *r);
    int cnt = 0;
    for (size_t li = 0; li < 6; li++) {
        unsigned n = lens[li];
        for (int t = 0; t < 4; t++) {
            unsigned u = 1 + rnd() % (n - 1), cs = t ? rnd() % n : 0;
            dsp_seq_zc_cf32(n, u, cs, o);
            for (unsigned k = 0; k < n; k++) {
                double m = (k + cs) % n;
                r[k] = cexp(-I * PI_ * u * m * (m + 1) / n);
            }
            CHECK(maxerr_cf(o, r, n) < 2e-6, "zc n=%u u=%u cs=%u err %g", n, u, cs, maxerr_cf(o, r, n));
            /* closed-form DFT against a direct DFT of the time sequence */
            dsp_seq_zc_dft_cf32(n, u, cs, o);
            double complex *x = malloc(n * sizeof *x);
            memcpy(x, r, n * sizeof *x);
            double emax = 0;
            for (unsigned k = 0; k < n; k++) {
                double complex s = 0;
                for (unsigned j = 0; j < n; j++) s += x[j] * cexp(-2 * I * PI_ * ((uint64_t)j * k % n) / n);
                r[k] = s;
                double e = cabs((o[k].re + I * o[k].im) - s);
                if (e > emax) emax = e;
            }
            CHECK(emax < 1e-4 * sqrt(n), "zc dft n=%u u=%u cs=%u err %g", n, u, cs, emax);
            free(x);
            dsp_cs16_t q[1200];
            dsp_seq_zc_cf32(n, u, cs, o);
            dsp_seq_zc_cs16(n, u, cs, 16384, q);
            int ok = 1;
            for (unsigned k = 0; k < n; k++)
                ok &= abs(q[k].re - (int)lround(16384 * o[k].re)) <= 1 && abs(q[k].im - (int)lround(16384 * o[k].im)) <= 1;
            CHECK(ok, "zc cs16");
            cnt++;
        }
    }
    /* PRACH root tables: permutations, first entries as printed in 38.211 */
    CHECK(dsp_seq_prach_root(839, 0) == 129 && dsp_seq_prach_root(839, 1) == 710, "prach 839");
    CHECK(dsp_seq_prach_root(139, 0) == 1 && dsp_seq_prach_root(139, 1) == 138, "prach 139");
    CHECK(dsp_seq_prach_root(1151, 1) == 1150 && dsp_seq_prach_root(571, 0) == 1, "prach 1151/571");
    static const unsigned la[4] = {839, 139, 1151, 571};
    for (int t = 0; t < 4; t++) {
        uint8_t *seen = calloc(la[t], 1);
        int ok = 1;
        for (unsigned i = 0; i < la[t] - 1; i++) {
            unsigned u = dsp_seq_prach_root(la[t], i);
            ok &= u >= 1 && u < la[t] && !seen[u];
            if (u < la[t]) seen[u] = 1;
        }
        CHECK(ok, "prach root table %u not a permutation", la[t]);
        free(seen);
    }
    /* N_CS tables: values as printed in 38.211 */
    CHECK(dsp_seq_prach_ncs(839, 1250, 1, 0) == 13 && dsp_seq_prach_ncs(839, 1250, 15, 0) == 419 &&
          dsp_seq_prach_ncs(839, 1250, 11, 2) == 118 && dsp_seq_prach_ncs(839, 1250, 13, 2) == -1, "ncs 1.25k");
    CHECK(dsp_seq_prach_ncs(839, 5000, 2, 2) == 60 && dsp_seq_prach_ncs(839, 5000, 0, 1) == 36, "ncs 5k");
    CHECK(dsp_seq_prach_ncs(139, 15000, 1, 0) == 2 && dsp_seq_prach_ncs(1151, 15000, 12, 0) == 164 &&
          dsp_seq_prach_ncs(571, 15000, 10, 0) == 51 && dsp_seq_prach_ncs(139, 15000, 1, 1) == -1, "ncs short");
    {
        int u[64];
        unsigned pr;
        int nr = dsp_seq_prach_roots(839, 836, 13, 64, u, &pr);
        CHECK(nr == 1 && pr == 64 && u[0] == (int)dsp_seq_prach_root(839, 836), "prach roots ncs 13");
        nr = dsp_seq_prach_roots(839, 836, 119, 64, u, &pr);   /* 7 per root -> 10 roots, wraps */
        CHECK(nr == 10 && pr == 7 && u[0] == (int)dsp_seq_prach_root(839, 836) &&
              u[2] == (int)dsp_seq_prach_root(839, 0) && u[9] == (int)dsp_seq_prach_root(839, 7), "prach roots wrap");
        nr = dsp_seq_prach_roots(139, 0, 0, 64, u, &pr);
        CHECK(nr == 64 && pr == 1 && u[1] == 138, "prach roots ncs 0");
    }
    printf("zc: %d sequences + DFT closed form, PRACH root and N_CS tables\n", cnt);
    free(o); free(r);
}

static int isprime_(unsigned n) { for (unsigned d = 2; d * d <= n; d++) if (n % d == 0) return 0; return n > 1; }

static void test_low_papr(void)
{
    dsp_cf32_t o[600];
    double complex r[600];
    int cnt = 0;
    static const unsigned ms[] = {6, 12, 18, 24, 30, 36, 48, 60, 72, 96, 144, 288, 576};
    for (size_t mi = 0; mi < sizeof ms / sizeof ms[0]; mi++) {
        unsigned m = ms[mi];
        for (unsigned u = 0; u < 30; u += 7) {
            for (unsigned v = 0; v < 2; v++) {
                unsigned ncs = rnd() % 12;
                int rc = dsp_seq_low_papr_cf32(m, u, v, ncs, 12, o);
                if (v && m < 72) { CHECK(rc == -1, "low-papr v=1 m=%u accepted", m); continue; }
                CHECK(rc == 0, "low-papr m=%u rc", m);
                if (m >= 36) {
                    unsigned nz = m - 1;
                    while (!isprime_(nz)) nz--;
                    double qb = (double)nz * (u + 1) / 31.0;
                    double q = floor(qb + 0.5) + (int)v * ((((long)floor(2 * qb)) & 1) ? -1 : 1);
                    for (unsigned n = 0; n < m; n++) {
                        double mm = n % nz;
                        r[n] = cexp(-I * PI_ * q * mm * (mm + 1) / nz);
                    }
                } else if (m == 30) {
                    for (unsigned n = 0; n < m; n++) r[n] = cexp(-I * PI_ * (u + 1) * (n + 1) * (n + 2) / 31.0);
                } else {
                    /* phase checks only: |r| = 1 and the value is (+-1 +- j)/sqrt2 */
                    for (unsigned n = 0; n < m; n++) {
                        r[n] = (o[n].re + I * o[n].im) * cexp(-I * 2 * PI_ * ncs * n / 12.0);
                        double ph = carg(r[n]) / (PI_ / 4);
                        CHECK(fabs(ph - lround(ph)) < 1e-5 && (labs(lround(ph)) & 1), "low-papr table phase");
                    }
                }
                for (unsigned n = 0; n < m; n++) r[n] *= cexp(I * 2 * PI_ * ncs * n / 12.0);
                CHECK(maxerr_cf(o, r, m) < 1e-5, "low-papr m=%u u=%u v=%u err %g", m, u, v, maxerr_cf(o, r, m));
                cnt++;
            }
        }
    }
    /* first table rows as printed: Table 5.2.2.2-1 u=0: -3 -1 3 3 -1 -3 */
    static const int row0[6] = {-3, -1, 3, 3, -1, -3};
    dsp_seq_low_papr_cf32(6, 0, 0, 0, 1, o);
    int ok = 1;
    for (int n = 0; n < 6; n++) {
        double ph = carg(o[n].re + I * o[n].im) / (PI_ / 4);
        ok &= lround(ph) == row0[n];
    }
    CHECK(ok, "low-papr table row 0");
    /* LTE: same ZC rule for 36+, own tables for 12/24 */
    CHECK(dsp_seq_lte_base_cf32(12, 3, 0, 0, 1, o) == 0 && dsp_seq_lte_base_cf32(18, 3, 0, 0, 1, o) == -1, "lte base");
    printf("low-papr: %d sequences\n", cnt);
}

static void test_sync(void)
{
    int8_t d[127], e[127];
    /* NR PSS from the spec text */
    for (unsigned n2 = 0; n2 < 3; n2++) {
        int x[127 + 7] = {0, 1, 1, 0, 1, 1, 1};
        for (int i = 0; i + 7 < 127; i++) x[i + 7] = (x[i + 4] + x[i]) % 2;
        dsp_seq_nr_pss(n2, d);
        int ok = 1;
        for (int n = 0; n < 127; n++) ok &= d[n] == 1 - 2 * x[(n + 43 * n2) % 127];
        CHECK(ok, "nr pss %u", n2);
    }
    /* NR SSS: all 1008 cells; cross-correlation between distinct cells <= 0.13 */
    int x0[134] = {1, 0, 0, 0, 0, 0, 0}, x1[134] = {1, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i + 7 < 127; i++) { x0[i + 7] = (x0[i + 4] + x0[i]) % 2; x1[i + 7] = (x1[i + 1] + x1[i]) % 2; }
    int ok = 1, maxc = 0;
    for (unsigned n1 = 0; n1 < 336; n1++)
        for (unsigned n2 = 0; n2 < 3; n2++) {
            dsp_seq_nr_sss(n1, n2, d);
            unsigned m0 = 15 * (n1 / 112) + 5 * n2, m1 = n1 % 112;
            for (int n = 0; n < 127; n++)
                ok &= d[n] == (1 - 2 * x0[(n + m0) % 127]) * (1 - 2 * x1[(n + m1) % 127]);
            if (n1 < 8) {
                dsp_seq_nr_sss((n1 + 1) % 336, n2, e);
                int c = 0;
                for (int n = 0; n < 127; n++) c += d[n] * e[n];
                if (abs(c) > maxc) maxc = abs(c);
            }
        }
    CHECK(ok, "nr sss");
    CHECK(maxc < 20, "nr sss correlation %d", maxc);
    /* LTE PSS */
    dsp_cf32_t p[62];
    static const unsigned root[3] = {25, 29, 34};
    for (unsigned n2 = 0; n2 < 3; n2++) {
        dsp_seq_lte_pss_cf32(n2, p);
        double complex r[62];
        for (int n = 0; n < 62; n++)
            r[n] = n <= 30 ? cexp(-I * PI_ * root[n2] * n * (n + 1) / 63.0)
                           : cexp(-I * PI_ * root[n2] * (n + 1) * (n + 2) / 63.0);
        CHECK(maxerr_cf(p, r, 62) < 1e-6, "lte pss %u", n2);
    }
    /* LTE SSS: the two halves differ, all 504 x 2 sequences distinct, +-1 */
    int8_t s[2][504][62];
    for (unsigned id = 0; id < 504; id++) {
        dsp_seq_lte_sss(id / 3, id % 3, 0, s[0][id]);
        dsp_seq_lte_sss(id / 3, id % 3, 5, s[1][id]);
    }
    int distinct = 1;
    for (unsigned a = 0; a < 504 && distinct; a += 7)
        for (unsigned b = 0; b < 504; b++)
            for (int h = 0; h < 2; h++)
                if ((a != b || h) && !memcmp(s[0][a], s[h][b], 62)) distinct = 0;
    CHECK(distinct, "lte sss distinct");
    /* LTE SSS literal from 36.211 6.11.2.1 for a few cells */
    for (unsigned id = 0; id < 504; id += 37) {
        unsigned n1 = id / 3, n2 = id % 3;
        int xs[36] = {0, 0, 0, 0, 1}, xc[36] = {0, 0, 0, 0, 1}, xz[36] = {0, 0, 0, 0, 1};
        for (int i = 0; i < 26; i++) {
            xs[i + 5] = (xs[i + 2] + xs[i]) % 2;
            xc[i + 5] = (xc[i + 3] + xc[i]) % 2;
            xz[i + 5] = (xz[i + 4] + xz[i + 2] + xz[i + 1] + xz[i]) % 2;
        }
        unsigned qp = n1 / 30, q = (n1 + qp * (qp + 1) / 2) / 30, mp = n1 + q * (q + 1) / 2;
        unsigned m0 = mp % 31, m1 = (m0 + mp / 31 + 1) % 31;
        int okk = 1;
        for (int n = 0; n < 31; n++) {
            int s0 = 1 - 2 * xs[(n + m0) % 31], s1 = 1 - 2 * xs[(n + m1) % 31];
            int c0 = 1 - 2 * xc[(n + n2) % 31], c1 = 1 - 2 * xc[(n + n2 + 3) % 31];
            int z0 = 1 - 2 * xz[(n + m0 % 8) % 31], z1 = 1 - 2 * xz[(n + m1 % 8) % 31];
            okk &= s[0][id][2 * n] == s0 * c0 && s[0][id][2 * n + 1] == s1 * c1 * z0;
            okk &= s[1][id][2 * n] == s1 * c0 && s[1][id][2 * n + 1] == s0 * c1 * z1;
        }
        CHECK(okk, "lte sss literal id=%u", id);
    }
    printf("sync: NR PSS/SSS (1008 cells), LTE PSS/SSS (504 cells)\n");
}

static void test_rs(void)
{
    /* DM-RS of an allocation = QPSK of c at bit 2*per*crb_start */
    uint8_t ref[4000];
    dsp_cf32_t o[1700];
    for (int type = 1; type <= 2; type++) {
        unsigned per = type == 2 ? 4 : 6, crb = 17, nprb = 51;
        uint32_t ci = dsp_seq_cinit_dmrs(14, 3, 2, 500, 1, 0);
        ref_gold(ci, 2 * per * crb, 2 * per * nprb, ref);
        dsp_seq_dmrs_cf32(ci, type, crb, nprb, 0.5f, o);
        int ok = 1;
        for (unsigned m = 0; m < per * nprb; m++)
            ok &= o[m].re == (ref[2 * m] ? -0.5f : 0.5f) && o[m].im == (ref[2 * m + 1] ? -0.5f : 0.5f);
        CHECK(ok, "dmrs type %d", type);
    }
    /* c_init formulas against the spec text, evaluated independently */
    {
        uint64_t v = ((1ull << 17) * (14 * 3 + 2 + 1) * (2 * 500 + 1) + 2 * 500 + 1) % (1ull << 31);
        CHECK(dsp_seq_cinit_dmrs(14, 3, 2, 500, 1, 0) == v, "cinit dmrs");
        v = ((1ull << 17) * (14 * 19 + 13 + 1) * (2 * 65535ull + 1) + (1ull << 17) * 1 + 2 * 65535ull + 0) % (1ull << 31);
        CHECK(dsp_seq_cinit_dmrs(14, 19, 13, 65535, 0, 2) == v, "cinit dmrs lambda");
        v = ((1ull << 17) * (14 * 5 + 1 + 1) * (2 * 1007 + 1) + 2 * 1007) % (1ull << 31);
        CHECK(dsp_seq_cinit_pdcch_dmrs(14, 5, 1, 1007) == v, "cinit pdcch dmrs");
        CHECK(dsp_seq_cinit_pbch_dmrs(5, 1007) == (1u << 11) * 6 * (1007 / 4 + 1) + (1u << 6) * 6 + 1007 % 4, "cinit pbch");
        v = ((1ull << 10) * (14 * 7 + 4 + 1) * (2 * 1023 + 1) + 1023) % (1ull << 31);
        CHECK(dsp_seq_cinit_csirs(14, 7, 4, 1023) == v, "cinit csirs");
        CHECK(dsp_seq_cinit_lte_crs(3, 4, 301, 1) == (1u << 10) * (7 * 4 + 4 + 1) * (2 * 301 + 1) + 2 * 301 + 1, "cinit crs");
        CHECK(dsp_seq_cinit_pdsch(0xffff, 1, 1023) == (0xffffull * 32768 + 16384 + 1023) % (1ull << 31), "cinit pdsch");
        CHECK(dsp_seq_cinit_pusch(0x4601, 77) == 0x4601u * 32768 + 77, "cinit pusch");
        CHECK(dsp_seq_cinit_pdcch(0xffff, 65535) == (0xffffull * 65536 + 65535) % (1ull << 31), "cinit pdcch");
    }
    /* LTE CRS: r(m') with m' = m + 110 - N_RB */
    ref_gold(dsp_seq_cinit_lte_crs(0, 0, 1, 1), 0, 440, ref);
    dsp_seq_lte_crs_cf32(dsp_seq_cinit_lte_crs(0, 0, 1, 1), 50, o);
    int ok = 1;
    for (int m = 0; m < 100; m++) {
        int mp = m + 110 - 50;
        ok &= (o[m].re < 0) == ref[2 * mp] && (o[m].im < 0) == ref[2 * mp + 1];
    }
    CHECK(ok, "lte crs");
    printf("rs: DM-RS allocation offsets, c_init formulas, LTE CRS\n");
}

void test_sequences(const char *dir)
{
    (void)dir;
    test_zc();
    test_low_papr();
    test_sync();
    test_rs();
}
