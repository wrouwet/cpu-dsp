/* Layered offset-min-sum LDPC decoder, int8, 16 checks per NEON vector.
 *
 * Arithmetic model (identical in the NEON and scalar paths, so they are
 * bit-exact): for check i of row r,
 *   v_e   = sat(a[col_e][(i + s_e) mod Z] - c2v_e)     columns of degree > 1
 *   v_d   = ch[deg1_col][i]                            the degree-1 column
 *   min1, min2 = two smallest |v_e| (|-128| = 127),  S = XOR of all v_e
 *   m1 = min(max(min1 - offset, 0), cmax), m2 likewise from min2
 *   c2v_e = sign(v_e ^ S) * (|v_e| == min1 ? m2 : m1)
 *   a_new = sat(v_e + c2v_e);   check fails if XOR of new hard bits is 1
 *
 * cmax keeps a saturated APP (127) from collapsing towards 0 when its own
 * c2v is subtracted. The per-row check is only a pre-filter for stopping:
 * a bit can flip after its row passed, so a full syndrome pass over the
 * final hard decisions confirms before the decoder stops.
 *
 * Layout: each degree>1 column is stored at app + col*AST + 16 with 16
 * bytes of scratch on either side. The rotated view of check chunk k is one
 * unaligned load/store at q = (s + 16k) mod Z, except in the one chunk per
 * edge where the window crosses Z ("straddle"): there lanes below Z - q
 * load from q and the rest from q - Z, and the vector is stored at both
 * (the parts that land in scratch are don't-care). Degree-1 columns stay
 * as read-only channel LLRs and never get an APP. Lanes past Z in the last
 * chunk carry c2v = 0 and write back what they read.
 */
#include <stdlib.h>
#include <string.h>
#include "ldpc_int.h"
#include "simd.h"

#define ZPAD(Z) (((Z) + 15) & ~15)
#define AST(Z) (16 + ZPAD(Z) + 16)

struct nr5g_ldpc_dec {
    int8_t *app;     /* LDPC_MAX ncore columns */
    int8_t *ch1;     /* degree-1 channel LLRs */
    int8_t *h1;      /* degree-1 a posteriori values (for the syndrome) */
    int8_t *c2v;
    size_t c2v_size;
};

struct nr5g_ldpc_dec *nr5g_ldpc_dec_new(void)
{
    struct nr5g_ldpc_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    d->app = aligned_alloc(64, 26 * AST(384));
    d->ch1 = aligned_alloc(64, 42 * ZPAD(384) + 64);
    d->h1 = aligned_alloc(64, 42 * ZPAD(384) + 64);
    d->c2v_size = (size_t)LDPC_MAX_EDGES * ZPAD(384);
    d->c2v = aligned_alloc(64, d->c2v_size);
    if (!d->app || !d->ch1 || !d->h1 || !d->c2v) {
        nr5g_ldpc_dec_free(d);
        return NULL;
    }
    memset(d->ch1, 0, 42 * ZPAD(384) + 64);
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

/* Rows whose degree-1 column starts at or past n_rx carry no information. */
static int rows_used(const struct ldpc_graph *g, uint32_t n_rx)
{
    int r = 4;
    while (r < g->rows && (uint32_t)(g->row[r].deg1_col - 2) * g->Z < n_rx)
        r++;
    return r;
}

/* ---- scalar path --------------------------------------------------------- */

static int cmax_of(const struct nr5g_ldpc_dec_cfg *cfg)
{
    return cfg->c2v_max > 0 && cfg->c2v_max < 127 ? cfg->c2v_max : NR5G_LDPC_C2V_MAX_DEFAULT;
}

/* Full syndrome over rows [0, nrows) from APP (Z-strided columns) and the
 * degree-1 values h1. */
static int syndrome_ok_scalar(const struct ldpc_graph *g, int nrows, const int8_t *a,
                              const int8_t *h1)
{
    int Z = g->Z;
    for (int r = 0; r < nrows; r++) {
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        for (int i = 0; i < Z; i++) {
            int p = rw->deg1_col >= 0 ? h1[(rw->deg1_col - g->ncore) * Z + i] < 0 : 0;
            for (int e = 0; e < rw->d; e++)
                p ^= a[ed[e].col * Z + (i + ed[e].shift) % Z] < 0;
            if (p)
                return 0;
        }
    }
    return 1;
}

int ldpc_decode_scalar(const struct ldpc_graph *g, const struct nr5g_ldpc_dec_cfg *cfg,
                       uint32_t n_rx, const int8_t *w, uint8_t *c, int8_t *a, int8_t *c2v,
                       int8_t *h1)
{
    const int cmax = cmax_of(cfg);
    int Z = g->Z, nrows = rows_used(g, n_rx), it;
    memset(a, 0, 2 * Z);
    memcpy(a + 2 * Z, w, (size_t)(g->ncore - 2) * Z);
    size_t nc2v = 0;
    for (int r = 0; r < nrows; r++)
        nc2v += g->row[r].d;
    memset(c2v, 0, nc2v * Z);
    for (it = 1; it <= cfg->max_iter; it++) {
        int fail = 0;
        int8_t *cv = c2v;
        for (int r = 0; r < nrows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            const struct ldpc_edge *ed = &g->edge[rw->first];
            const int8_t *ch = rw->deg1_col >= 0 ? w + (rw->deg1_col - 2) * Z : NULL;
            for (int i = 0; i < Z; i++) {
                int8_t v[LDPC_MAX_ROWDEG + 1];
                int n = rw->d, m1 = 127, m2 = 127, S = 0;
                for (int e = 0; e < n; e++)
                    v[e] = sat8(a[ed[e].col * Z + (i + ed[e].shift) % Z] - cv[e * Z + i]);
                if (ch)
                    v[n++] = ch[i];
                for (int e = 0; e < n; e++) {
                    int m = abs8(v[e]);
                    m2 = m < m2 ? (m < m1 ? m1 : m) : m2;
                    m1 = m < m1 ? m : m1;
                    S ^= v[e];
                }
                int o1 = m1 > cfg->offset ? m1 - cfg->offset : 0;
                int o2 = m2 > cfg->offset ? m2 - cfg->offset : 0;
                o1 = o1 < cmax ? o1 : cmax;
                o2 = o2 < cmax ? o2 : cmax;
                int hard = 0;
                for (int e = 0; e < n; e++) {
                    int mag = abs8(v[e]) == m1 ? o2 : o1;
                    int cvn = ((v[e] ^ S) & 0x80) ? -mag : mag;
                    int8_t an = sat8(v[e] + cvn);
                    hard ^= an < 0;
                    if (e < rw->d) {
                        a[ed[e].col * Z + (i + ed[e].shift) % Z] = an;
                        cv[e * Z + i] = cvn;
                    } else {
                        h1[(rw->deg1_col - g->ncore) * Z + i] = an;
                    }
                }
                fail |= hard;
            }
            cv += rw->d * Z;
        }
        if (!fail && syndrome_ok_scalar(g, nrows, a, h1))
            break;
    }
    int conv = it <= cfg->max_iter;
    if (!conv)
        it = cfg->max_iter;
    for (int j = 0; j < g->kb * Z; j++)
        c[j] = a[j] < 0;
    return conv ? it : -it;
}

/* ---- NEON path ----------------------------------------------------------- */
#if NR5G_NEON

struct row_ctx {
    int8_t *ptr[LDPC_MAX_ROWDEG];    /* column data + shift */
    const int8_t *ch;                /* degree-1 column or NULL */
    int8_t *h;                       /* degree-1 a posteriori out */
    int8_t *c2v;                     /* [k][e][16] */
    const uint32_t *straddle;        /* per chunk, bit per edge */
    int Z, nchunks;
    int8x16_t off, cmax, last_mask;
};

static const uint8_t iota16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

/* One chunk of 16 checks; p[] advanced to the next chunk. In a straddle
 * chunk the lanes still inside the column number end[e] - p[e]. */
static inline __attribute__((always_inline)) int8x16_t
chunk(int8_t **p, int8_t *const *end, uint32_t st, const int8_t *ch, int8_t *h,
      int8_t *restrict cv, int Z, int8x16_t off, int8x16_t cmax, int8x16_t live,
      const int D, const int DEG1, const int LAST)
{
    int8x16_t v[LDPC_MAX_ROWDEG + 1], mag[LDPC_MAX_ROWDEG + 1];
    int8x16_t m1 = vdupq_n_s8(127), m2 = vdupq_n_s8(127), S = vdupq_n_s8(0);
#pragma GCC unroll 20
    for (int e = 0; e < D + DEG1; e++) {
        int8x16_t a;
        if (e < D) {
            a = vld1q_s8(p[e]);
            if (__builtin_expect(st >> e & 1, 0)) {
                uint8x16_t lo = vcltq_u8(vld1q_u8(iota16), vdupq_n_u8(end[e] - p[e]));
                a = vbslq_s8(lo, a, vld1q_s8(p[e] - Z));
            }
            v[e] = vqsubq_s8(a, vld1q_s8(cv + 16 * e));
        } else {
            v[e] = vld1q_s8(ch);
        }
        mag[e] = vqabsq_s8(v[e]);
        if (e == 0) {
            m1 = mag[0];
            S = v[0];
        } else {
            m2 = vminq_s8(m2, vmaxq_s8(m1, mag[e]));
            m1 = vminq_s8(m1, mag[e]);
            S = veorq_s8(S, v[e]);
        }
    }
    int8x16_t o1 = vreinterpretq_s8_u8(vqsubq_u8(vreinterpretq_u8_s8(m1), vreinterpretq_u8_s8(off)));
    int8x16_t o2 = vreinterpretq_s8_u8(vqsubq_u8(vreinterpretq_u8_s8(m2), vreinterpretq_u8_s8(off)));
    o1 = vminq_s8(o1, cmax);
    o2 = vminq_s8(o2, cmax);
    if (LAST) {
        o1 = vandq_s8(o1, live);
        o2 = vandq_s8(o2, live);
    }
    int8x16_t hard = vdupq_n_s8(0);
#pragma GCC unroll 20
    for (int e = 0; e < D + DEG1; e++) {
        /* High-degree rows recompute |v| rather than hold D more registers. */
        int8x16_t mag_e = D > 10 ? vqabsq_s8(v[e]) : mag[e];
        int8x16_t mg = vbslq_s8(vceqq_s8(mag_e, m1), o2, o1);
        int8x16_t sm = vshrq_n_s8(veorq_s8(v[e], S), 7);
        int8x16_t cvn = vsubq_s8(veorq_s8(mg, sm), sm);
        int8x16_t an = vqaddq_s8(v[e], cvn);
        hard = veorq_s8(hard, an);
        if (e < D) {
            vst1q_s8(p[e], an);
            vst1q_s8(cv + 16 * e, cvn);
            if (__builtin_expect(st >> e & 1, 0)) {
                vst1q_s8(p[e] - Z, an);
                p[e] += 16 - Z;
            } else {
                p[e] += 16;
            }
        } else {
            vst1q_s8(h, an);
        }
    }
    return LAST ? vandq_s8(hard, live) : hard;
}

/* One layer, D degree>1 edges, optional degree-1 edge. Returns OR of failing
 * check lanes (sign bit). end[e] = column data + Z. */
static inline __attribute__((always_inline)) int8x16_t
layer(const struct row_ctx *x, int8_t *const *end, const int D, const int DEG1)
{
    int8_t *p[LDPC_MAX_ROWDEG];
#pragma GCC unroll 20
    for (int e = 0; e < D; e++)
        p[e] = x->ptr[e];
    const int Z = x->Z, nk = x->nchunks;
    const int8x16_t off = x->off, cmax = x->cmax;
    const int8_t *ch = x->ch;
    int8_t *h = x->h;
    const uint32_t *st = x->straddle;
    int8_t *restrict cv = x->c2v;
    int8x16_t fail = vdupq_n_s8(0);
    for (int k = 0; k < nk - 1; k++) {
        fail = vorrq_s8(fail, chunk(p, end, st[k], ch, h, cv, Z, off, cmax, off, D, DEG1, 0));
        cv += 16 * D;
        ch += 16;
        h += 16;
    }
    return vorrq_s8(fail, chunk(p, end, st[nk - 1], ch, h, cv, Z, off, cmax, x->last_mask,
                               D, DEG1, 1));
}

typedef int8x16_t (*layer_fn)(const struct row_ctx *, int8_t *const *);
#define LF(D, G) static int8x16_t layer_##D##_##G(const struct row_ctx *x, int8_t *const *end) \
    { return layer(x, end, D, G); }
LF(8, 0) LF(10, 0) LF(19, 0)
LF(1, 1) LF(2, 1) LF(3, 1) LF(4, 1) LF(5, 1) LF(6, 1) LF(7, 1) LF(8, 1) LF(9, 1) LF(10, 1)
static const layer_fn layer_tab[2][LDPC_MAX_ROWDEG + 1] = {
    [0] = {[8] = layer_8_0, [10] = layer_10_0, [19] = layer_19_0},
    [1] = {[1] = layer_1_1, [2] = layer_2_1, [3] = layer_3_1, [4] = layer_4_1, [5] = layer_5_1,
           [6] = layer_6_1, [7] = layer_7_1, [8] = layer_8_1, [9] = layer_9_1, [10] = layer_10_1},
};

/* Full syndrome from the stored APP and degree-1 values. */
static int syndrome_ok_neon(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                            int nrows, int8x16_t last_mask)
{
    const int Z = g->Z, zp = ZPAD(Z), ast = AST(Z), nk = zp / 16;
    const uint8x16_t iota = vld1q_u8(iota16);
    for (int r = 0; r < nrows; r++) {
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        const int8_t *h = rw->deg1_col >= 0 ? d->h1 + (rw->deg1_col - g->ncore) * zp : NULL;
        int8x16_t bad = vdupq_n_s8(0);
        for (int k = 0; k < nk; k++) {
            int8x16_t p = h ? vld1q_s8(h + 16 * k) : vdupq_n_s8(0);
            for (int e = 0; e < rw->d; e++) {
                const int8_t *b = d->app + ed[e].col * ast + 16;
                int q = (ed[e].shift + 16 * k) % Z;
                int8x16_t a = vld1q_s8(b + q);
                if (q > Z - 16)
                    a = vbslq_s8(vcltq_u8(iota, vdupq_n_u8(Z - q)), a, vld1q_s8(b + q - Z));
                p = veorq_s8(p, a);
            }
            bad = vorrq_s8(bad, k == nk - 1 ? vandq_s8(p, last_mask) : p);
        }
        if (vminvq_s8(bad) < 0)
            return 0;
    }
    return 1;
}

static int decode_neon(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                       const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                       const int8_t *w, uint8_t *c)
{
    const int Z = g->Z, zp = ZPAD(Z), ast = AST(Z), nchunks = zp / 16;
    const int nrows = rows_used(g, n_rx);
    /* APP init; degree-1 channel copy padded to ZPAD. */
    for (int col = 0; col < g->ncore; col++) {
        int8_t *b = d->app + col * ast + 16;
        if (col < 2)
            memset(b, 0, Z);
        else
            memcpy(b, w + (col - 2) * Z, Z);
    }
    for (int r = 4; r < nrows; r++) {
        int col = g->row[r].deg1_col;
        memcpy(d->ch1 + (col - g->ncore) * zp, w + (col - 2) * Z, Z);
    }
    size_t nc2v = 0;
    for (int r = 0; r < nrows; r++)
        nc2v += g->row[r].d;
    memset(d->c2v, 0, nc2v * zp);

    struct row_ctx x;
    x.Z = Z;
    x.nchunks = nchunks;
    x.off = vdupq_n_s8(cfg->offset);
    x.cmax = vdupq_n_s8(cmax_of(cfg));
    int8_t lm[16];
    for (int i = 0; i < 16; i++)
        lm[i] = (nchunks - 1) * 16 + i < Z ? -1 : 0;
    x.last_mask = vld1q_s8(lm);

    int it;
    for (it = 1; it <= cfg->max_iter; it++) {
        int8x16_t fail = vdupq_n_s8(0);
        int8_t *cv = d->c2v;
        for (int r = 0; r < nrows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            const struct ldpc_edge *ed = &g->edge[rw->first];
            int8_t *end[LDPC_MAX_ROWDEG];
            for (int e = 0; e < rw->d; e++) {
                int8_t *b = d->app + ed[e].col * ast + 16;
                x.ptr[e] = b + ed[e].shift;
                end[e] = b + Z;
            }
            x.ch = rw->deg1_col >= 0 ? d->ch1 + (rw->deg1_col - g->ncore) * zp : NULL;
            x.h = rw->deg1_col >= 0 ? d->h1 + (rw->deg1_col - g->ncore) * zp : NULL;
            x.c2v = cv;
            x.straddle = g->straddle[r];
            fail = vorrq_s8(fail, layer_tab[rw->deg1_col >= 0][rw->d](&x, end));
            cv += rw->d * zp;
        }
        if (vminvq_s8(fail) >= 0 && syndrome_ok_neon(d, g, nrows, x.last_mask))
            break;
    }
    int conv = it <= cfg->max_iter;
    if (!conv)
        it = cfg->max_iter;
    for (int col = 0; col < g->kb; col++) {
        const int8_t *b = d->app + col * ast + 16;
        uint8_t *o = c + col * Z;
        int i = 0;
        for (; i + 16 <= Z; i += 16)
            vst1q_u8(o + i, vshrq_n_u8(vreinterpretq_u8_s8(vld1q_s8(b + i)), 7));
        for (; i < Z; i++)
            o[i] = b[i] < 0;
    }
    return conv ? it : -it;
}
#endif

int nr5g_ldpc_decode(struct nr5g_ldpc_dec *d, const struct nr5g_ldpc_seg *s,
                     const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *w, uint8_t *c)
{
    const struct ldpc_graph *g = ldpc_graph(s->bg, s->Z);
    uint32_t n_rx = cfg->n_rx ? cfg->n_rx : s->N;
#if NR5G_NEON
    if (g->Z >= 16)
        return decode_neon(d, g, cfg, n_rx, w, c);
#endif
    return ldpc_decode_scalar(g, cfg, n_rx, w, c, d->app, d->c2v, d->h1);
}
