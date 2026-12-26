/* Layered offset-min-sum LDPC decoder, int8, 16 or 32 checks per vector.
 *
 * Arithmetic model (identical in the NEON and scalar paths, so they are
 * bit-exact): for check i of row r,
 *   v_e   = sat(a[col_e][(i + s_e) mod Z] - c2v_e)     columns of degree > 1
 *   v_d   = ch[deg1_col][i]                            the degree-1 column
 *   min1, min2 = two smallest |v_e| (|-128| = 127),  S = XOR of all v_e
 *   m1 = min(max(min1 - offset, 0), cmax), m2 likewise from min2
 *   c2v_e = sign(v_e ^ S) * (|v_e| == min1 ? m2 : m1)
 *   a_new = sat(v_e + c2v_e)
 *
 * Edges that repeat a column within a row (weight-2 circulants, DVB-S2)
 * update by delta instead: a_new = sat(a_current + (c2v_new - c2v_old)),
 * reading the APP after the row's earlier edges in the same chunk of W
 * checks were stored. Results then depend on W, so the scalar model takes
 * W too; without such edges (5G) they do not. A row may lack check 0 on one
 * edge (DVB staircase): that edge contributes v = +127 there and leaves the
 * APP and c2v untouched.
 *
 * cmax keeps a saturated APP (127) from collapsing towards 0 when its own
 * c2v is subtracted. With early termination the decoder stops after the
 * first iteration whose final hard decisions satisfy every check, or with
 * cfg.crc_len at the first test point (ldpc_stop_point) where they satisfy
 * the core rows' checks and the CRC.
 *
 * Kernels: one template (ldpc_kernel.inc), instantiated with W = 16 lanes
 * (NEON, SSE4.1; Z >= 16), W = 32 (AVX2; Z >= 32) and W = 64 (AVX-512BW;
 * Z >= 64), on Arm SVE with 256- or 512-bit vectors W = 32 / 64; the wider
 * ones are chosen at run time,
 * plus a one-vector-per-column kernel for Z < 16 (decode_small).
 *
 * Layout: each degree>1 column is stored at app + col*AST + APP_OFF with 32
 * bytes of scratch on either side. The rotated view of check chunk k is one
 * unaligned load/store at q = (s + Wk) mod Z, except in the one chunk per
 * edge where the window crosses Z ("straddle"): there lanes below Z - q
 * load from q and the rest from q - Z, and the vector is stored at both
 * (the parts that land in scratch are don't-care). Degree-1 columns stay
 * as read-only channel LLRs and never get an APP. Lanes past Z in the last
 * chunk carry c2v = 0 and write back what they read.
 */
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__) && defined(NR5G_SVE)
#include <sys/auxv.h>
#endif
#include "core.h"
#include "ldpc_dec_int.h"
#include "vec16.h"

struct nr5g_ldpc_dec *nr5g_ldpc_dec_new(void)
{
    struct nr5g_ldpc_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    d->app = aligned_alloc(64, LDPC_MAX_COLS * AST(384));
    d->ch1 = aligned_alloc(64, 42 * ZPADW(384, LDPC_MAX_VW) + 64);
    d->h1 = aligned_alloc(64, 42 * ZPADW(384, LDPC_MAX_VW) + 64);
    d->c2v_size = (size_t)LDPC_MAX_EDGES * ZPADW(384, LDPC_MAX_VW);
    d->c2v = aligned_alloc(64, d->c2v_size);
    if (!d->app || !d->ch1 || !d->h1 || !d->c2v) {
        nr5g_ldpc_dec_free(d);
        return NULL;
    }
    memset(d->ch1, 0, 42 * ZPADW(384, LDPC_MAX_VW) + 64);
    return d;
}

void nr5g_ldpc_dec_free(struct nr5g_ldpc_dec *d)
{
    if (!d)
        return;
    free(d->app);
    free(d->ch1);
    free(d->h1);
    free(d->c2v);
    free(d);
}

static inline int8_t sat8(int v) { return v > 127 ? 127 : v < -128 ? -128 : v; }
static inline uint8_t abs8(int8_t v) { return v == -128 ? 127 : v < 0 ? -v : v; }

/* CRC over the first crc_len hard decisions; columns of Z values, stride st. */
static int crc_ok(const int8_t *a, int Z, int st, const struct nr5g_ldpc_dec_cfg *cfg)
{
    uint8_t b[22 * 384 + 16];
    for (int col = 0, n = 0; n < cfg->crc_len; col++, n += Z) {
        const int8_t *p = a + (size_t)col * st;
        for (int i = 0; i < Z; i++)
            b[n + i] = (uint8_t)p[i] >> 7;
    }
    return nr5g_crc(cfg->crc, b, cfg->crc_len) == 0;
}

int ldpc_crc_ok(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                const struct nr5g_ldpc_dec_cfg *cfg)
{
    return crc_ok(d->app + APP_OFF, g->Z, AST(g->Z), cfg);
}

/* ---- scalar path --------------------------------------------------------- */

/* Full syndrome over rows [0, nrows) from APP (Z-strided columns) and the
 * degree-1 values h1. */
static int syndrome_ok_scalar(const struct ldpc_graph *g, int n,
                              const int8_t *a, const int8_t *h1)
{
    int Z = g->Z;
    for (int r = 0; r < n; r++) {
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        for (int i = 0; i < Z; i++) {
            int p = rw->deg1_col >= 0 ? h1[(rw->deg1_col - g->ncore) * Z + i] < 0 : 0;
            for (int e = 0; e < rw->d; e++)
                if (!(r == g->fix_row && e == g->fix_edge && i == 0))
                    p ^= a[ed[e].col * Z + (i + ed[e].shift) % Z] < 0;
            if (p)
                return 0;
        }
    }
    return 1;
}

int ldpc_decode_scalar(const struct ldpc_graph *g, const struct nr5g_ldpc_dec_cfg *cfg,
                       uint32_t n_rx, const int8_t *w, uint8_t *c, int8_t *a, int8_t *c2v,
                       int8_t *h1, int W)
{
    const int cmax = cmax_of(cfg);
    int Z = g->Z, nrows = rows_used(g, n_rx), it;
    memset(a, 0, (size_t)g->npunct * Z);
    memcpy(a + g->npunct * Z, w, (size_t)(g->ncore - g->npunct) * Z);
    size_t nc2v = 0;
    for (int r = 0; r < nrows; r++)
        nc2v += g->row[r].d;
    memset(c2v, 0, nc2v * Z);
    for (it = 1; it <= cfg->max_iter; it++) {
        int8_t *cv = c2v;
        for (int r = 0; r < nrows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            const struct ldpc_edge *ed = &g->edge[rw->first];
            const int8_t *ch = rw->deg1_col >= 0 ? w + (rw->deg1_col - g->npunct) * Z : NULL;
            const int fixe = r == g->fix_row ? g->fix_edge : -1;
            for (int i0 = 0; i0 < Z; i0 += W) {
                const int nl = Z - i0 < W ? Z - i0 : W;
                int8_t v[LDPC_MAX_VW][LDPC_MAX_ROWDEG + 1];
                int m1[LDPC_MAX_VW], m2[LDPC_MAX_VW], S[LDPC_MAX_VW];
                for (int l = 0; l < nl; l++) {
                    const int i = i0 + l;
                    int n = rw->d;
                    m1[l] = m2[l] = 127;
                    S[l] = 0;
                    for (int e = 0; e < n; e++)
                        v[l][e] = e == fixe && i == 0 ? 127
                                : sat8(a[ed[e].col * Z + (i + ed[e].shift) % Z] - cv[e * Z + i]);
                    if (ch)
                        v[l][n++] = ch[i];
                    for (int e = 0; e < n; e++) {
                        int m = abs8(v[l][e]);
                        m2[l] = m < m2[l] ? (m < m1[l] ? m1[l] : m) : m2[l];
                        m1[l] = m < m1[l] ? m : m1[l];
                        S[l] ^= v[l][e];
                    }
                }
                for (int e = 0; e < rw->d + (ch != NULL); e++)
                    for (int l = 0; l < nl; l++) {
                        const int i = i0 + l;
                        int o1 = m1[l] > cfg->offset ? m1[l] - cfg->offset : 0;
                        int o2 = m2[l] > cfg->offset ? m2[l] - cfg->offset : 0;
                        o1 = o1 < cmax ? o1 : cmax;
                        o2 = o2 < cmax ? o2 : cmax;
                        int mag = abs8(v[l][e]) == m1[l] ? o2 : o1;
                        int cvn = ((v[l][e] ^ S[l]) & 0x80) ? -mag : mag;
                        if (e >= rw->d) {
                            /* Degree-1 column: its value feeds nothing but
                             * the syndrome, so its c2v is clamped to int8
                             * only (with c2v_max a wrong channel sign
                             * stronger than c2v_max could never flip and
                             * the syndrome never pass). */
                            int u1 = m1[l] > cfg->offset ? m1[l] - cfg->offset : 0;
                            int u2 = m2[l] > cfg->offset ? m2[l] - cfg->offset : 0;
                            int mu = abs8(v[l][e]) == m1[l] ? u2 : u1;
                            int8_t an = sat8(v[l][e] + (((v[l][e] ^ S[l]) & 0x80) ? -mu : mu));
                            h1[(rw->deg1_col - g->ncore) * Z + i] = an;
                            continue;
                        }
                        int8_t *ap = &a[ed[e].col * Z + (i + ed[e].shift) % Z];
                        int8_t an = rw->dup >> e & 1 ? sat8(*ap + sat8(cvn - cv[e * Z + i]))
                                                     : sat8(v[l][e] + cvn);
                        if (e == fixe && i == 0)
                            continue;   /* APP and c2v untouched */
                        *ap = an;
                        cv[e * Z + i] = cvn;
                    }
            }
            cv += rw->d * Z;
            if (!ldpc_stop_point(cfg, r, nrows))
                continue;
            if (cfg->crc_len
                    ? syndrome_ok_scalar(g, nrows < 4 ? nrows : 4, a, h1) &&
                      crc_ok(a, Z, Z, cfg)
                    : syndrome_ok_scalar(g, nrows, a, h1))
                goto done;
        }
    }
done:;
    int conv = it <= cfg->max_iter;
    if (!conv)
        it = cfg->max_iter;
    for (int j = 0; j < g->kb * Z; j++)
        c[j] = a[j] < 0;
    return conv ? it : -it;
}

/* ---- SIMD paths ----------------------------------------------------------- */
#if NR5G_SIMD
#define VW 16
#define vec v16
#define KN(x) x##_v16
#define STRADDLE(g) ((g)->straddle16)
#if NR5G_NEON && defined(__aarch64__)
/* Row kernels scheduled for the Cortex-A55 (ldpc_dec_a55.S, generated by
 * tools/gen_ldpc_a55.py), rows without repeated columns. */
typedef void a55_layer(int8_t **p, const uint32_t *st, int8_t *cv, const int8_t *ch, int8_t *h,
                       long n, long negz, int8x16_t off, int8x16_t cmax, int8x16_t live);
#define A0(D) extern a55_layer ldpc_a55_##D##_0;
#define A1(D) extern a55_layer ldpc_a55_##D##_1;
A0(2) A0(3) A0(4) A0(5) A0(6) A0(7) A0(8) A0(9) A0(10) A0(11) A0(12) A0(13) A0(14) A0(15)
A0(16) A0(17) A0(18) A0(19)
A1(1) A1(2) A1(3) A1(4) A1(5) A1(6) A1(7) A1(8) A1(9) A1(10)
#undef A0
#undef A1
/* The same kernels scheduled for out-of-order cores (ldpc_dec_a78.S,
 * GEN_TARGET=a78), chosen per decode by fec_core_big(). */
#define A0(D) extern a55_layer ldpc_a78_##D##_0;
#define A1(D) extern a55_layer ldpc_a78_##D##_1;
A0(2) A0(3) A0(4) A0(5) A0(6) A0(7) A0(8) A0(9) A0(10) A0(11) A0(12) A0(13) A0(14) A0(15)
A0(16) A0(17) A0(18) A0(19)
A1(1) A1(2) A1(3) A1(4) A1(5) A1(6) A1(7) A1(8) A1(9) A1(10)
#undef A0
#undef A1
#define A0(C, D) [D] = ldpc_##C##_##D##_0
#define A1(C, D) [D] = ldpc_##C##_##D##_1
#define ATAB(C) \
    {{A0(C, 2), A0(C, 3), A0(C, 4), A0(C, 5), A0(C, 6), A0(C, 7), A0(C, 8), A0(C, 9), A0(C, 10), \
      A0(C, 11), A0(C, 12), A0(C, 13), A0(C, 14), A0(C, 15), A0(C, 16), A0(C, 17), A0(C, 18), \
      A0(C, 19)}, \
     {A1(C, 1), A1(C, 2), A1(C, 3), A1(C, 4), A1(C, 5), A1(C, 6), A1(C, 7), A1(C, 8), A1(C, 9), \
      A1(C, 10)}}
typedef a55_layer *const asm_tab_t[2][20];
static asm_tab_t asm_tabs[2] = {ATAB(a55), ATAB(a78)};
#undef ATAB
#undef A0
#undef A1
#define LAYER_ASM_OK(D, G) ((G) ? (D) <= 10 : (D) >= 2 && (D) <= 19)
#define LAYER_ASM(D, G) (*x->asm_tab)[G][(D) < 20 ? (D) : 0]
#define LAYER_ASM_SELECT(x) ((x).asm_tab = &asm_tabs[fec_core_big()])
#endif
#include "ldpc_kernel.inc"
#undef LAYER_ASM_SELECT
int ldpc_decode_v16(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c)
{
    return decode_v16(d, g, cfg, n_rx, w, c);
}

/* ---- Z < 16: the whole column in one vector ------------------------------
 * Column c lives in lanes 0..Z-1 of the vector at app + c*AST + APP_OFF.
 * The rotated view of an edge with shift s is one byte shuffle,
 * lane i = col[(i + s) mod Z]; the update is stored back through the
 * inverse shuffle (shift Z - s). Lanes Z..15 are dead: their c2v is 0 and
 * what they write lands in the column's padding. With one chunk per row
 * this is the scalar model with W >= Z. */
struct small_row {
    int8_t *col[LDPC_MAX_ROWDEG];
    const int8_t *fwd[LDPC_MAX_ROWDEG], *inv[LDPC_MAX_ROWDEG];
    const int8_t *ch;
    int8_t *h, *c2v;
    v16 off, cmax, live;
};

static inline __attribute__((always_inline)) void
small_layer(const struct small_row *x, const int D, const int DEG1)
{
    v16 v[LDPC_MAX_ROWDEG + 1], mag[LDPC_MAX_ROWDEG + 1];
    v16 m1 = v_dup(127), m2 = v_dup(127), S = v_dup(0);
    int8_t *cv = x->c2v;
#pragma GCC unroll 20
    for (int e = 0; e < D + DEG1; e++) {
        v[e] = e < D ? v_qsub(v_tbl(v_ld(x->col[e]), v_ld(x->fwd[e])), v_ld(cv + 16 * e))
                     : v_ld(x->ch);
        mag[e] = v_qabs(v[e]);
        if (e == 0) {
            m1 = mag[0];
            S = v[0];
        } else {
            m2 = v_min(m2, v_max(m1, mag[e]));
            m1 = v_min(m1, mag[e]);
            S = v_xor(S, v[e]);
        }
    }
    v16 o1 = v_and(v_min(v_uqsub(m1, x->off), x->cmax), x->live);
    v16 o2 = v_and(v_min(v_uqsub(m2, x->off), x->cmax), x->live);
#pragma GCC unroll 20
    for (int e = 0; e < D + DEG1; e++) {
        v16 mag_e = D > 10 ? v_qabs(v[e]) : mag[e];
        /* degree-1 edge: c2v clamped to int8 only (see ldpc_decode_scalar) */
        v16 mg = e < D ? v_sel(v_eq(mag_e, m1), o2, o1)
                       : v_sel(v_eq(mag_e, m1), v_and(v_uqsub(m2, x->off), x->live),
                               v_and(v_uqsub(m1, x->off), x->live));
        v16 sm = v_signmask(v_xor(v[e], S));
        v16 cvn = v_sub(v_xor(mg, sm), sm);
        v16 an = v_qadd(v[e], cvn);
        if (e < D) {
            v_st(x->col[e], v_tbl(an, v_ld(x->inv[e])));
            v_st(cv + 16 * e, cvn);
        } else {
            v_st(x->h, an);
        }
    }
}

typedef void (*small_fn)(const struct small_row *);
#define SF(D, G) static void small_##D##_##G(const struct small_row *x) { small_layer(x, D, G); }
SF(1, 0) SF(2, 0) SF(3, 0) SF(4, 0) SF(5, 0) SF(6, 0) SF(7, 0) SF(8, 0) SF(9, 0) SF(10, 0)
SF(11, 0) SF(12, 0) SF(13, 0) SF(14, 0) SF(15, 0) SF(16, 0) SF(17, 0) SF(18, 0) SF(19, 0)
SF(20, 0) SF(1, 1) SF(2, 1) SF(3, 1) SF(4, 1) SF(5, 1) SF(6, 1) SF(7, 1) SF(8, 1) SF(9, 1)
SF(10, 1)
#define S0(D) [D] = small_##D##_0
#define S1(D) [D] = small_##D##_1
static const small_fn small_tab[2][21] = {
    {S0(1), S0(2), S0(3), S0(4), S0(5), S0(6), S0(7), S0(8), S0(9), S0(10), S0(11), S0(12),
     S0(13), S0(14), S0(15), S0(16), S0(17), S0(18), S0(19), S0(20)},
    {S1(1), S1(2), S1(3), S1(4), S1(5), S1(6), S1(7), S1(8), S1(9), S1(10)},
};
#undef S0
#undef S1
#undef SF

static int small_ok(const struct ldpc_graph *g)
{
    if (g->Z >= 16 || g->fix_row >= 0)
        return 0;
    for (int r = 0; r < g->rows; r++)
        if (g->row[r].dup || g->row[r].d > 20 || (g->row[r].deg1_col >= 0 && g->row[r].d > 10))
            return 0;
    return 1;
}

static int small_syndrome_ok(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g, int n,
                             const int8_t rot[16][16], v16 live)
{
    const int ast = AST(g->Z);
    for (int r = 0; r < n; r++) {
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        v16 p = rw->deg1_col >= 0 ? v_ld(d->h1 + (rw->deg1_col - g->ncore) * 16) : v_dup(0);
        for (int e = 0; e < rw->d; e++)
            p = v_xor(p, v_tbl(v_ld(d->app + ed[e].col * ast + APP_OFF), v_ld(rot[ed[e].shift])));
        if (v_anyneg(v_and(p, live)))
            return 0;
    }
    return 1;
}

static int decode_small(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                        const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                        const int8_t *w, uint8_t *c)
{
    const int Z = g->Z, ast = AST(Z), nrows = rows_used(g, n_rx);
    int8_t rot[16][16] NR5G_ALIGN(16);           /* rot[s][i] = (i + s) mod Z */
    for (int s = 0; s < Z; s++)
        for (int i = 0; i < 16; i++)
            rot[s][i] = (int8_t)(i < Z ? (i + s) % Z : i);
    for (int col = 0; col < g->ncore; col++) {
        int8_t *b = d->app + col * ast + APP_OFF;
        if (col < g->npunct)
            memset(b, 0, Z);
        else
            memcpy(b, w + (col - g->npunct) * Z, Z);
    }
    for (int r = 0; r < nrows; r++) {
        int col = g->row[r].deg1_col;
        if (col >= 0)
            memcpy(d->ch1 + (col - g->ncore) * 16, w + (col - g->npunct) * Z, Z);
    }
    size_t nc2v = 0;
    for (int r = 0; r < nrows; r++)
        nc2v += g->row[r].d;
    memset(d->c2v, 0, nc2v * 16);

    struct small_row x;
    x.off = v_dup(cfg->offset);
    x.cmax = v_dup(cmax_of(cfg));
    x.live = v_lanes_below(Z);
    int it;
    for (it = 1; it <= cfg->max_iter; it++) {
        int8_t *cv = d->c2v;
        for (int r = 0; r < nrows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            const struct ldpc_edge *ed = &g->edge[rw->first];
            for (int e = 0; e < rw->d; e++) {
                x.col[e] = d->app + ed[e].col * ast + APP_OFF;
                x.fwd[e] = rot[ed[e].shift];
                x.inv[e] = rot[ed[e].shift ? Z - ed[e].shift : 0];
            }
            x.ch = rw->deg1_col >= 0 ? d->ch1 + (rw->deg1_col - g->ncore) * 16 : NULL;
            x.h = rw->deg1_col >= 0 ? d->h1 + (rw->deg1_col - g->ncore) * 16 : NULL;
            x.c2v = cv;
            small_tab[rw->deg1_col >= 0][rw->d](&x);
            cv += rw->d * 16;
            if (!ldpc_stop_point(cfg, r, nrows))
                continue;
            if (cfg->crc_len
                    ? small_syndrome_ok(d, g, 4, rot, x.live) && ldpc_crc_ok(d, g, cfg)
                    : small_syndrome_ok(d, g, nrows, rot, x.live))
                goto done;
        }
    }
done:;
    int conv = it <= cfg->max_iter;
    if (!conv)
        it = cfg->max_iter;
    for (int col = 0; col < g->kb; col++) {
        const int8_t *b = d->app + col * ast + APP_OFF;
        for (int i = 0; i < Z; i++)
            c[col * Z + i] = b[i] < 0;
    }
    return conv ? it : -it;
}
#endif

int ldpc_simd_width_cap;

int ldpc_simd_width(int Z)
{
    int lim = ldpc_simd_width_cap > 0 ? ldpc_simd_width_cap : LDPC_MAX_VW;
#if defined(__x86_64__) && NR5G_SSE
    if (Z >= 64 && lim >= 64 && __builtin_cpu_supports("avx512bw"))
        return 64;
    if (Z >= 32 && lim >= 32 && __builtin_cpu_supports("avx2"))
        return 32;
#endif
#if defined(__aarch64__) && defined(NR5G_SVE) && NR5G_NEON
    static int vl = -1;          /* SVE vector length in bytes, 0 = none */
    if (vl < 0) {
        long b = 0;
        if (getauxval(AT_HWCAP) & HWCAP_SVE)   /* not svcntb(): the SVE files fix the length */
            __asm__ volatile(".arch_extension sve\n\trdvl %0, #1" : "=r"(b));
        vl = (int)b;
    }
    if (vl == 64 && Z >= 64 && lim >= 64)
        return 64;
    if (vl == 32 && Z >= 32 && lim >= 32)
        return 32;
#endif
    (void)Z;
    (void)lim;
    return 16;      /* 16-lane SIMD, or the scalar model with W = 16 */
}

int ldpc_decode_graph(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c)
{
#if defined(__x86_64__) && NR5G_SSE
    switch (ldpc_simd_width(g->Z)) {
    case 64: return ldpc_decode_v64(d, g, cfg, n_rx, w, c);
    case 32: return ldpc_decode_v32(d, g, cfg, n_rx, w, c);
    }
#endif
#if defined(__aarch64__) && defined(NR5G_SVE) && NR5G_NEON
    switch (ldpc_simd_width(g->Z)) {
    case 64: return ldpc_decode_sve64(d, g, cfg, n_rx, w, c);
    case 32: return ldpc_decode_sve32(d, g, cfg, n_rx, w, c);
    }
#endif
#if NR5G_SIMD
    if (g->Z >= 16)
        return ldpc_decode_v16(d, g, cfg, n_rx, w, c);
    if (small_ok(g))
        return decode_small(d, g, cfg, n_rx, w, c);
#endif
    return ldpc_decode_scalar(g, cfg, n_rx, w, c, d->app, d->c2v, d->h1, 16);
}

int nr5g_ldpc_decode(struct nr5g_ldpc_dec *d, const struct nr5g_ldpc_seg *s,
                     const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *w, uint8_t *c)
{
    const struct ldpc_graph *g = ldpc_graph(s->bg, s->Z);
    return ldpc_decode_graph(d, g, cfg, cfg->n_rx ? cfg->n_rx : s->N, w, c);
}
