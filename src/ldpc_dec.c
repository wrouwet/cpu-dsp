/* Layered offset-min-sum LDPC decoder, int8, 16 or 32 checks per vector.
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
 * Edges that repeat a column within a row (weight-2 circulants, DVB-S2)
 * update by delta instead: a_new = sat(a_current + (c2v_new - c2v_old)),
 * reading the APP after the row's earlier edges in the same chunk of W
 * checks were stored. Results then depend on W, so the scalar model takes
 * W too; without such edges (5G) they do not. A row may lack check 0 on one
 * edge (DVB staircase): that edge contributes v = +127 there and leaves the
 * APP and c2v untouched.
 *
 * cmax keeps a saturated APP (127) from collapsing towards 0 when its own
 * c2v is subtracted. The per-row check is only a pre-filter for stopping:
 * a bit can flip after its row passed, so a full syndrome pass over the
 * final hard decisions confirms before the decoder stops.
 *
 * Kernels: one template (ldpc_kernel.inc), instantiated with W = 16 lanes
 * (NEON, SSE4.1; Z >= 16) and W = 32 (AVX2, chosen at run time; Z >= 32).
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
#include "ldpc_dec_int.h"
#include "vec16.h"

struct nr5g_ldpc_dec *nr5g_ldpc_dec_new(void)
{
    struct nr5g_ldpc_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    d->app = aligned_alloc(64, LDPC_MAX_COLS * AST(384));
    d->ch1 = aligned_alloc(64, 42 * ZPADW(384, 32) + 64);
    d->h1 = aligned_alloc(64, 42 * ZPADW(384, 32) + 64);
    d->c2v_size = (size_t)LDPC_MAX_EDGES * ZPADW(384, 32);
    d->c2v = aligned_alloc(64, d->c2v_size);
    if (!d->app || !d->ch1 || !d->h1 || !d->c2v) {
        nr5g_ldpc_dec_free(d);
        return NULL;
    }
    memset(d->ch1, 0, 42 * ZPADW(384, 32) + 64);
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

/* ---- scalar path --------------------------------------------------------- */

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
        int fail = 0;
        int8_t *cv = c2v;
        for (int r = 0; r < nrows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            const struct ldpc_edge *ed = &g->edge[rw->first];
            const int8_t *ch = rw->deg1_col >= 0 ? w + (rw->deg1_col - g->npunct) * Z : NULL;
            const int fixe = r == g->fix_row ? g->fix_edge : -1;
            for (int i0 = 0; i0 < Z; i0 += W) {
                const int nl = Z - i0 < W ? Z - i0 : W;
                int8_t v[32][LDPC_MAX_ROWDEG + 1];
                int m1[32], m2[32], S[32];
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
                int hard[32] = {0};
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
                            int8_t an = sat8(v[l][e] + cvn);
                            hard[l] ^= an < 0;
                            h1[(rw->deg1_col - g->ncore) * Z + i] = an;
                            continue;
                        }
                        int8_t *ap = &a[ed[e].col * Z + (i + ed[e].shift) % Z];
                        int8_t an = rw->dup >> e & 1 ? sat8(*ap + sat8(cvn - cv[e * Z + i]))
                                                     : sat8(v[l][e] + cvn);
                        if (e == fixe && i == 0) {
                            hard[l] ^= sat8(127 + cvn) < 0;
                            continue;   /* APP and c2v untouched */
                        }
                        hard[l] ^= an < 0;
                        *ap = an;
                        cv[e * Z + i] = cvn;
                    }
                for (int l = 0; l < nl; l++)
                    fail |= hard[l];
            }
            cv += rw->d * Z;
        }
        if (!cfg->fixed_iter && !fail && syndrome_ok_scalar(g, nrows, a, h1))
            break;
    }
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
#include "ldpc_kernel.inc"
int ldpc_decode_v16(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c)
{
    return decode_v16(d, g, cfg, n_rx, w, c);
}
#endif

int ldpc_simd_width_cap;

int ldpc_simd_width(int Z)
{
#if defined(__x86_64__) && NR5G_SSE
    if (Z >= 32 && ldpc_simd_width_cap != 16 && __builtin_cpu_supports("avx2"))
        return 32;
#endif
    (void)Z;
    return 16;      /* 16-lane SIMD, or the scalar model with W = 16 */
}

int ldpc_decode_graph(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c)
{
#if defined(__x86_64__) && NR5G_SSE
    if (ldpc_simd_width(g->Z) == 32)
        return ldpc_decode_v32(d, g, cfg, n_rx, w, c);
#endif
#if NR5G_SIMD
    if (g->Z >= 16)
        return ldpc_decode_v16(d, g, cfg, n_rx, w, c);
#endif
    return ldpc_decode_scalar(g, cfg, n_rx, w, c, d->app, d->c2v, d->h1, 16);
}

int nr5g_ldpc_decode(struct nr5g_ldpc_dec *d, const struct nr5g_ldpc_seg *s,
                     const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *w, uint8_t *c)
{
    const struct ldpc_graph *g = ldpc_graph(s->bg, s->Z);
    return ldpc_decode_graph(d, g, cfg, cfg->n_rx ? cfg->n_rx : s->N, w, c);
}
