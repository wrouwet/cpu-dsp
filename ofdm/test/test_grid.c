/* Resource-grid mapping against a per-RE reference written from 38.211
 * 7.3.1.5, 7.4.1.1.2 and 7.4.1.2.2, and mapping/extraction round trips. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/ofdm.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; if (fails < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t rng = 0x2545f4914f6cdd1dull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }

static void ref_gold(uint32_t c_init, size_t offset, size_t n, uint8_t *c)
{
    size_t len = 1600 + offset + n + 31;
    uint8_t *x1 = calloc(len, 1), *x2 = calloc(len, 1);
    x1[0] = 1;
    for (int i = 0; i < 31; i++) x2[i] = (c_init >> i) & 1;
    for (size_t k = 0; k + 31 < len; k++) {
        x1[k + 31] = (x1[k + 3] + x1[k]) % 2;
        x2[k + 31] = (x2[k + 3] + x2[k + 2] + x2[k + 1] + x2[k]) % 2;
    }
    for (size_t i = 0; i < n; i++) c[i] = (x1[i + offset + 1600] + x2[i + offset + 1600]) % 2;
    free(x1); free(x2);
}

/* 38.211 7.4.1.2.2 step by step */
static uint16_t ref_ptrs_time(uint16_t dm, int n, int L, int dbl)
{
    uint16_t out = 0;
    int i = 0, lref = 0;
step2:;
    int lo = lref + (i - 1) * L + 1 > lref ? lref + (i - 1) * L + 1 : lref, hit = -1;
    for (int l = lo; l <= lref + i * L && l < n; l++) if ((dm >> l) & 1) hit = l;
    if (hit >= 0) {
        if (dbl && hit + 1 < n && ((dm >> (hit + 1)) & 1)) hit++;
        i = 1; lref = hit;
        if (lref + i * L >= n) return out;
        goto step2;
    }
    out |= (uint16_t)(1 << (lref + i * L));
    i++;
    if (lref + i * L < n) goto step2;
    return out;
}

typedef struct { float re, im; } c32;

/* Expected grid of one layer, RE by RE. */
static void ref_layer(const dsp_ofdm_pxsch_cfg *c, unsigned layer, const dsp_cf32_t *data,
                      unsigned slot, unsigned n_id, unsigned n_scid, float amp, dsp_cf32_t *g,
                      size_t stride)
{
    unsigned n = 12 * c->n_prb, port = c->dmrs_ports[layer];
    unsigned lam = c->dmrs_type == 2 ? (port / 2) % 3 : (port / 2) % 2;
    unsigned delta = c->dmrs_type == 2 ? 2 * lam : lam;
    int wfneg = port & 1, wtneg = c->dmrs_type == 2 ? port >= 6 : port >= 4;
    uint16_t pt = c->ptrs_enabled ? ref_ptrs_time((uint16_t)(c->dmrs_symbols >> c->sym_start), (int)c->n_sym,
                                                  (int)c->ptrs_time_density, (int)c->dmrs_double) : 0;
    unsigned K = c->ptrs_freq_density;
    unsigned krb = c->ptrs_enabled ? ((c->n_prb % K == 0) ? c->n_rnti % K : c->n_rnti % (c->n_prb % K)) : 0;
    static const int kref1[4][4] = {{0, 2, 6, 8}, {2, 4, 8, 10}, {1, 3, 7, 9}, {3, 5, 9, 11}};
    static const int kref2[6][4] = {{0, 1, 6, 7}, {1, 6, 7, 0}, {2, 3, 8, 9}, {3, 8, 9, 2}, {4, 5, 10, 11}, {5, 10, 11, 4}};
    unsigned pp = c->dmrs_ports[c->ptrs_layer];
    int kre = c->dmrs_type == 1 ? kref1[pp & 3][c->ptrs_re_offset] : kref2[pp % 6][c->ptrs_re_offset];
    unsigned pport = c->dmrs_ports[c->ptrs_layer];
    unsigned plam = c->dmrs_type == 2 ? (pport / 2) % 3 : (pport / 2) % 2;
    unsigned pdelta = c->dmrs_type == 2 ? 2 * plam : plam;
    uint8_t *cb = malloc(2 * 12 * (c->crb_start + c->n_prb) + 64);
    size_t di = 0;
    int second = 0;
    unsigned l0 = (unsigned)__builtin_ctz(c->dmrs_symbols);
    for (unsigned l = c->sym_start; l < c->sym_start + c->n_sym; l++) {
        int isd = (c->dmrs_symbols >> l) & 1;
        unsigned lp = 0;
        if (isd) { lp = c->dmrs_double ? (unsigned)second : 0; second = !second; } else second = 0;
        uint32_t ci = dsp_seq_cinit_dmrs(14, slot, l, n_id, n_scid, c->dmrs_lambda_cinit ? lam : 0);
        if (isd) ref_gold(ci, 0, 2 * 12 * (c->crb_start + c->n_prb), cb);
        for (unsigned k = 0; k < n; k++) {
            dsp_cf32_t v = {0, 0};
            unsigned ka = k + 12 * c->crb_start;    /* from the reference point */
            int res = c->reserved && c->reserved[(size_t)(l - c->sym_start) * n + k];
            if (isd) {
                unsigned grp = c->dmrs_type == 1 ? ka % 2 : (ka % 6) / 2;
                if (grp == lam) {
                    unsigned m = c->dmrs_type == 1 ? (ka - delta) / 2 : 2 * ((ka - delta) / 6) + (ka - delta) % 6;
                    unsigned kp = m & 1;
                    float s = ((kp && wfneg) ^ (lp && wtneg)) ? -1.0f : 1.0f;
                    v.re = s * (cb[2 * m] ? -amp : amp);
                    v.im = s * (cb[2 * m + 1] ? -amp : amp);
                } else if (grp >= c->n_cdm_no_data) {
                    if (!res) v = data[di++];
                }
            } else if (c->ptrs_enabled && ((pt >> (l - c->sym_start)) & 1) && k % 12 == (unsigned)kre &&
                       (k / 12) % K == krb && !res) {
                if (layer == c->ptrs_layer) {
                    uint8_t b[2];
                    unsigned kk = ka - pdelta;
                    unsigned m = c->dmrs_type == 1 ? kk / 2 : 2 * (kk / 6) + kk % 6;
                    ref_gold(dsp_seq_cinit_dmrs(14, slot, l0, n_id, n_scid, c->dmrs_lambda_cinit ? plam : 0), 2 * m, 2, b);
                    v.re = b[0] ? -amp : amp;
                    v.im = b[1] ? -amp : amp;
                }
            } else if (!res) {
                v = data[di++];
            }
            g[(size_t)l * stride + 12 * c->prb_start + k] = v;
        }
    }
    free(cb);
}

static int test_one(const dsp_ofdm_pxsch_cfg *c, int cs16)
{
    dsp_ofdm_map_plan *p = dsp_ofdm_map_plan_create(c);
    if (!p) { CHECK(0, "plan rejected"); return 0; }
    size_t stride = 12 * (c->prb_start + c->n_prb + 3), gsz = 14 * stride;
    size_t nd = dsp_ofdm_map_count(p, DSP_OFDM_COUNT_DATA);
    dsp_cf32_t *data = malloc((nd + 1) * sizeof *data), *g = malloc(gsz * sizeof *g), *r = malloc(gsz * sizeof *r);
    dsp_cf32_t *dm = malloc(14 * 12 * c->n_prb * sizeof *dm), *pt = malloc(14 * 12 * c->n_prb * sizeof *pt);
    dsp_cf32_t *xd = malloc((nd + 1) * sizeof *xd), *xg[3], *xp = malloc(14 * 12 * c->n_prb * sizeof *xp);
    for (int k = 0; k < 3; k++) xg[k] = malloc(14 * 12 * c->n_prb * sizeof *xg[k]);
    float amp = 0.70710678f;
    unsigned slot = rnd() % 20, nid = rnd() % 65536, scid = rnd() & 1;
    size_t nptrs = dsp_ofdm_ptrs_stream_cf32(p, slot, nid, scid, amp, pt);
    CHECK(nptrs == dsp_ofdm_map_count(p, DSP_OFDM_COUNT_PTRS) || !c->ptrs_enabled, "ptrs count %zu vs %zu", nptrs, dsp_ofdm_map_count(p, DSP_OFDM_COUNT_PTRS));
    int ok_all = 1;
    for (unsigned layer = 0; layer < c->n_layers; layer++) {
        for (size_t i = 0; i < nd; i++) { data[i].re = (float)(2 + rnd() % 1000); data[i].im = (float)(2 + layer); }
        for (size_t i = 0; i < gsz; i++) { g[i].re = 12345; g[i].im = 0; r[i] = g[i]; }
        dsp_ofdm_dmrs_stream_cf32(p, layer, slot, nid, scid, amp, dm);
        ref_layer(c, layer, data, slot, nid, scid, amp, r, stride);
        if (!cs16) {
            dsp_ofdm_map_cf32(p, layer, data, dm, pt, g, stride);
        } else {
            /* cs16 path: integers survive the conversion exactly */
            dsp_cs16_t *d16 = malloc((nd + 1) * 4), *g16 = malloc(gsz * 4), *m16 = malloc(14 * 12 * c->n_prb * 4), *p16 = malloc(14 * 12 * c->n_prb * 4);
            for (size_t i = 0; i < nd; i++) { d16[i].re = (int16_t)data[i].re; d16[i].im = (int16_t)data[i].im; }
            size_t ndm = dsp_ofdm_map_count(p, DSP_OFDM_COUNT_DMRS0 + (c->dmrs_type == 2 ? (c->dmrs_ports[layer] / 2) % 3 : (c->dmrs_ports[layer] / 2) % 2));
            dsp_ofdm_dmrs_stream_cs16(p, layer, slot, nid, scid, 23170, m16);
            for (size_t i = 0; i < ndm; i++) { dm[i].re = m16[i].re > 0 ? amp : -amp; dm[i].im = m16[i].im > 0 ? amp : -amp; }
            for (size_t i = 0; i < nptrs; i++) { p16[i].re = pt[i].re > 0 ? 1 : -1; p16[i].im = pt[i].im > 0 ? 1 : -1; }
            for (size_t i = 0; i < gsz; i++) { g16[i].re = 12345; g16[i].im = 0; }
            dsp_ofdm_map_cs16(p, layer, d16, m16, p16, g16, stride);
            for (size_t i = 0; i < gsz; i++) {
                int dm_ = abs(g16[i].re) == 23170, pt_ = abs(g16[i].re) == 1;
                g[i].re = dm_ || pt_ ? (g16[i].re > 0 ? amp : -amp) : g16[i].re;
                g[i].im = dm_ || pt_ ? (g16[i].im > 0 ? amp : -amp) : g16[i].im;
            }
            free(d16); free(g16); free(m16); free(p16);
        }
        int ok = !memcmp(g, r, gsz * sizeof *g);
        if (!ok && fails < 5) {
            for (size_t i = 0; i < gsz; i++)
                if (memcmp(&g[i], &r[i], 8)) {
                    printf("  first diff at l=%zu k=%zu: got (%g,%g) want (%g,%g)\n", i / stride, i % stride,
                           g[i].re, g[i].im, r[i].re, r[i].im);
                    break;
                }
        }
        ok_all &= ok;
        /* round trip: extraction from this layer's grid */
        if (!cs16) {
            dsp_ofdm_extract_cf32(p, g, stride, xd, xg, xp);
            CHECK(!memcmp(xd, data, nd * sizeof *xd), "extract data");
            unsigned lam = c->dmrs_type == 2 ? (c->dmrs_ports[layer] / 2) % 3 : (c->dmrs_ports[layer] / 2) % 2;
            size_t ndm = dsp_ofdm_map_count(p, DSP_OFDM_COUNT_DMRS0 + lam);
            CHECK(!memcmp(xg[lam], dm, ndm * sizeof *dm), "extract dmrs own group");
            for (unsigned gg = 0; gg < c->n_cdm_no_data; gg++) {
                if (gg == lam) continue;
                size_t m = dsp_ofdm_map_count(p, DSP_OFDM_COUNT_DMRS0 + gg);
                int z = 1;
                for (size_t i = 0; i < m; i++) z &= xg[gg][i].re == 0 && xg[gg][i].im == 0;
                CHECK(z, "extract dmrs other group not zero");
            }
            if (c->ptrs_enabled && layer == c->ptrs_layer)
                CHECK(!memcmp(xp, pt, nptrs * sizeof *pt), "extract ptrs");
        }
    }
    CHECK(ok_all, "map type %u cdm %u ports %u,%u,%u,%u L=%u dmrs %#x dbl %u ptrs %u(L%u K%u) res %d cs16 %d",
          c->dmrs_type, c->n_cdm_no_data, c->dmrs_ports[0], c->dmrs_ports[1], c->dmrs_ports[2], c->dmrs_ports[3],
          c->n_layers, c->dmrs_symbols, c->dmrs_double, c->ptrs_enabled, c->ptrs_time_density, c->ptrs_freq_density,
          c->reserved != NULL, cs16);
    dsp_ofdm_map_plan_destroy(p);
    free(data); free(g); free(r); free(dm); free(pt); free(xd); free(xp);
    for (int k = 0; k < 3; k++) free(xg[k]);
    return 1;
}

/* Sionna PUSCHConfig.dmrs_grid (tools/gen_grid_vectors.py): DM-RS positions,
 * values, CDM groups and OCC signs of every port. */
static void test_sionna(const char *dir)
{
    char path[512];
    snprintf(path, sizeof path, "%s/dmrs_sionna.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { printf("grid: %s missing, Sionna check skipped\n", path); return; }
    unsigned type, ncdm, len, nprb, nid, scid, slot, mask, np, ports[8];
    double beta;
    int cases = 0;
    static char line[40000];
    while (fscanf(f, "%u %u %u %u %u %u %u %u %lf %u", &type, &ncdm, &len, &nprb, &nid, &scid, &slot,
                  &mask, &beta, &np) == 10) {
        for (unsigned j = 0; j < np; j++) if (fscanf(f, "%u", &ports[j]) != 1) return;
        dsp_ofdm_pxsch_cfg c;
        memset(&c, 0, sizeof c);
        c.n_prb = nprb; c.n_sym = 14; c.dmrs_symbols = (uint16_t)mask; c.dmrs_double = len == 2;
        c.dmrs_type = type; c.n_cdm_no_data = ncdm; c.n_layers = np;
        for (unsigned j = 0; j < np; j++) c.dmrs_ports[j] = (uint8_t)ports[j];
        dsp_ofdm_map_plan *p = dsp_ofdm_map_plan_create(&c);
        size_t stride = 12 * nprb, nd = dsp_ofdm_map_count(p, DSP_OFDM_COUNT_DATA);
        dsp_cf32_t *z = calloc(nd + 1, sizeof *z), *dm = malloc(14 * stride * sizeof *dm), *g = malloc(14 * stride * sizeof *g);
        int ok = 1;
        for (unsigned j = 0; j < np; j++) {
            if (fscanf(f, "%39999s", line) != 1) { ok = 0; break; }
            dsp_ofdm_dmrs_stream_cf32(p, j, slot, nid, scid, (float)(beta * 0.70710678118654752), dm);
            dsp_ofdm_map_cf32(p, j, z, dm, NULL, g, stride);
            size_t pos = 0;
            for (unsigned l = 0; l < 14; l++) {
                if (!((mask >> l) & 1)) continue;
                for (size_t k = 0; k < stride; k++, pos++) {
                    dsp_cf32_t v = g[l * stride + k];
                    char e = (v.re == 0 && v.im == 0) ? '.' : "abcd"[(v.re < 0) * 2 + (v.im < 0)];
                    if (e != line[pos]) ok = 0;
                    if (e != '.' && fabs(hypot(v.re, v.im) - beta) > 1e-5) ok = 0;
                }
            }
            if (pos != strlen(line)) ok = 0;
        }
        CHECK(ok, "Sionna DM-RS type %u cdm %u len %u nprb %u ports %u", type, ncdm, len, nprb, np);
        free(z); free(dm); free(g);
        dsp_ofdm_map_plan_destroy(p);
        cases++;
    }
    fclose(f);
    printf("grid: %d Sionna PUSCH DM-RS grids (all ports) match\n", cases);
}

int main(int argc, char **argv)
{
    test_sionna(argc > 1 ? argv[1] : "ofdm/test/vectors");
    /* PT-RS time pattern examples worked by hand from 7.4.1.2.2 */
    CHECK(ref_ptrs_time((1 << 2) | (1 << 11), 14, 4, 0) == ((1 << 0) | (1 << 6) | (1 << 10)), "ptrs example L=4");
    CHECK(ref_ptrs_time(1 << 2, 14, 2, 0) == ((1 << 0) | (1 << 4) | (1 << 6) | (1 << 8) | (1 << 10) | (1 << 12)), "ptrs example L=2");
    int cnt = 0;
    static const uint16_t dmrs_sets[] = {1 << 2, (1 << 2) | (1 << 11), (1 << 2) | (1 << 7) | (1 << 11),
                                         (1 << 3) | (1 << 8), (1 << 2) | (1 << 3), (1 << 2) | (1 << 3) | (1 << 10) | (1 << 11)};
    uint8_t *res = malloc(14 * 12 * 300);
    for (int it = 0; it < 400; it++) {
        dsp_ofdm_pxsch_cfg c;
        memset(&c, 0, sizeof c);
        c.dmrs_type = 1 + (rnd() & 1);
        c.n_cdm_no_data = 1 + rnd() % (c.dmrs_type == 2 ? 3 : 2);
        int set = (int)(rnd() % 6);
        c.dmrs_symbols = dmrs_sets[set];
        c.dmrs_double = set >= 4;
        c.n_prb = 1 + rnd() % (it < 10 ? 273 : 40);
        c.prb_start = rnd() % 10;
        c.crb_start = c.prb_start + rnd() % 30;
        c.sym_start = (set == 3) ? 0 : 0;
        c.n_sym = 14;
        if (it % 7 == 3) { c.sym_start = 2; c.n_sym = 10 + rnd() % 3; }
        c.n_layers = 1 + rnd() % 4;
        unsigned nports = c.dmrs_type == 2 ? 6 : 4;
        if (c.dmrs_double) nports *= 2;
        /* ports in the configured CDM groups, distinct */
        unsigned used = 0;
        for (unsigned l = 0; l < c.n_layers; l++) {
            unsigned pt;
            do {
                pt = rnd() % nports;
            } while ((used >> pt) & 1 ||
                     (c.dmrs_type == 2 ? (pt / 2) % 3 : (pt / 2) % 2) >= c.n_cdm_no_data);
            used |= 1u << pt;
            c.dmrs_ports[l] = (uint8_t)pt;
            if (__builtin_popcount(used) >= (int)(2 * c.n_cdm_no_data * (c.dmrs_double ? 2 : 1))) { c.n_layers = l + 1; break; }
        }
        c.dmrs_lambda_cinit = rnd() & 1;
        if (rnd() % 3 == 0) {
            c.ptrs_enabled = 1;
            c.ptrs_time_density = 1u << (rnd() % 3);
            c.ptrs_freq_density = 2 + 2 * (rnd() & 1);
            c.ptrs_re_offset = rnd() & 3;
            c.n_rnti = rnd() & 0xffff;
            c.ptrs_layer = rnd() % c.n_layers;
            if (c.dmrs_ports[c.ptrs_layer] >= (c.dmrs_type == 1 ? 4 : 6)) c.ptrs_enabled = 0;  /* Table 7.4.1.2.2-1 */
        }
        if (rnd() % 4 == 0) {
            for (size_t i = 0; i < 14 * 12 * c.n_prb; i++) res[i] = (rnd() % 23) == 0;
            c.reserved = res;
        }
        if (test_one(&c, it % 5 == 4)) cnt++;
    }
    free(res);
    printf("grid: %d configurations (type 1/2, 1-3 CDM groups without data, 1-4 layers, single/double DM-RS, PT-RS, reserved REs; map vs per-RE reference, extract round trip)\n", cnt);
    printf(fails ? "test_grid: %d FAILURES\n" : "test_grid: all passed\n", fails);
    return fails != 0;
}
