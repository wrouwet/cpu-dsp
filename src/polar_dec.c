/* CRC-aided successive-cancellation list decoder, int16 LLRs.
 *
 * Paths share per-stage LLR (alpha) and partial-sum (beta) buffers with
 * copy-on-write: cloning a path only bumps reference counts, alpha buffers
 * are taken fresh when written (they are always fully overwritten) and
 * beta buffers are copied only when a shared one is updated.
 * Stage s holds 2^s values; stage n alpha is the channel.
 */
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"

#define LMAX 32
#define SMAX 10

struct nr5g_polar_dec {
    int L;
    int16_t *abuf[SMAX + 1];             /* [slot][2^s] */
    uint8_t *bbuf[SMAX + 1];
    uint8_t aslot[SMAX + 1][LMAX], bslot[SMAX + 1][LMAX];
    uint8_t aref[SMAX + 1][LMAX], bref[SMAX + 1][LMAX];
    int32_t pm[LMAX];
    uint8_t y[LMAX];                     /* PC shift register */
    uint8_t *bits;                       /* [path][K] decoded info bits */
    int act[LMAX], nact;                 /* active path ids */
    int freeid[LMAX], nfree;
    /* per decode */
    const struct nr5g_polar *p;
    const int16_t *ch;
    int n, kpos;
};

struct nr5g_polar_dec *nr5g_polar_dec_new(int L)
{
    if (L < 1 || L > LMAX)
        return NULL;
    struct nr5g_polar_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    d->L = L;
    for (int s = 0; s <= SMAX; s++) {
        d->abuf[s] = malloc(sizeof(int16_t) * L << s);
        d->bbuf[s] = malloc((size_t)L << s);
    }
    d->bits = malloc((size_t)L * 1024);
    return d;
}

void nr5g_polar_dec_free(struct nr5g_polar_dec *d)
{
    if (!d)
        return;
    for (int s = 0; s <= SMAX; s++) {
        free(d->abuf[s]);
        free(d->bbuf[s]);
    }
    free(d->bits);
    free(d);
}

static int take_slot(uint8_t *ref, int L)
{
    for (int i = 0; i < L; i++)
        if (!ref[i]) {
            ref[i] = 1;
            return i;
        }
    abort();
}

static const int16_t *alpha_r(struct nr5g_polar_dec *d, int s, int p)
{
    return s == d->n ? d->ch : d->abuf[s] + ((size_t)d->aslot[s][p] << s);
}

static int16_t *alpha_w(struct nr5g_polar_dec *d, int s, int p)
{
    int sl = d->aslot[s][p];
    if (d->aref[s][sl] > 1) {
        d->aref[s][sl]--;
        sl = d->aslot[s][p] = take_slot(d->aref[s], d->L);
    }
    return d->abuf[s] + ((size_t)sl << s);
}

static const uint8_t *beta_r(struct nr5g_polar_dec *d, int s, int p)
{
    return d->bbuf[s] + ((size_t)d->bslot[s][p] << s);
}

static uint8_t *beta_w(struct nr5g_polar_dec *d, int s, int p, int keep)
{
    int sl = d->bslot[s][p];
    if (d->bref[s][sl] > 1) {
        d->bref[s][sl]--;
        int ns = take_slot(d->bref[s], d->L);
        if (keep)
            memcpy(d->bbuf[s] + ((size_t)ns << s), d->bbuf[s] + ((size_t)sl << s), (size_t)1 << s);
        sl = d->bslot[s][p] = ns;
    }
    return d->bbuf[s] + ((size_t)sl << s);
}

static void kill_path(struct nr5g_polar_dec *d, int p)
{
    for (int s = 0; s <= d->n; s++) {
        d->aref[s][d->aslot[s][p]]--;
        d->bref[s][d->bslot[s][p]]--;
    }
    d->freeid[d->nfree++] = p;
}

static int clone_path(struct nr5g_polar_dec *d, int p)
{
    int q = d->freeid[--d->nfree];
    for (int s = 0; s <= d->n; s++) {
        d->aslot[s][q] = d->aslot[s][p];
        d->aref[s][d->aslot[s][p]]++;
        d->bslot[s][q] = d->bslot[s][p];
        d->bref[s][d->bslot[s][p]]++;
    }
    d->pm[q] = d->pm[p];
    d->y[q] = d->y[p];
    memcpy(d->bits + q * 1024, d->bits + p * 1024, d->kpos);
    return q;
}

static inline int16_t f_op(int16_t a, int16_t b)
{
    int aa = a < 0 ? -a : a, bb = b < 0 ? -b : b;
    int m = aa < bb ? aa : bb;
    return (a ^ b) < 0 ? -m : m;
}

static inline int16_t g_op(int16_t a, int16_t b, uint8_t u)
{
    int v = u ? b - a : b + a;
    return v > 32767 ? 32767 : v < -32767 ? -32767 : v;
}

static inline int32_t penalty(int16_t llr, int u)
{
    return (llr < 0) != u ? (llr < 0 ? -llr : llr) : 0;
}

static void leaf(struct nr5g_polar_dec *d, int i)
{
    int kind = d->p->kind[i];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        d->y[p] = (d->y[p] >> 1) | ((d->y[p] & 1) << 4);
    }
    if (kind != 1) {
        for (int a = 0; a < d->nact; a++) {
            int p = d->act[a];
            int u = kind == 2 ? d->y[p] & 1 : 0;
            d->pm[p] += penalty(alpha_r(d, 0, p)[0], u);
            beta_w(d, 0, p, 0)[0] = u;
        }
        return;
    }
    /* Information bit: 2 * nact candidates, keep the best L. */
    int na = d->nact;
    int32_t cand[2 * LMAX];
    int16_t llr[LMAX];
    for (int a = 0; a < na; a++) {
        int p = d->act[a];
        llr[a] = alpha_r(d, 0, p)[0];
        cand[2 * a] = d->pm[p] + penalty(llr[a], 0);
        cand[2 * a + 1] = d->pm[p] + penalty(llr[a], 1);
    }
    uint8_t keep[2 * LMAX];
    if (2 * na <= d->L) {
        memset(keep, 1, 2 * na);
    } else {
        /* Threshold = L-th smallest metric; ties broken by index. */
        memset(keep, 0, 2 * na);
        for (int t = 0; t < d->L; t++) {
            int best = -1;
            for (int j = 0; j < 2 * na; j++)
                if (!keep[j] && (best < 0 || cand[j] < cand[best]))
                    best = j;
            keep[best] = 1;
        }
    }
    int old[LMAX];
    memcpy(old, d->act, sizeof(int) * na);
    for (int a = 0; a < na; a++)
        if (!keep[2 * a] && !keep[2 * a + 1])
            kill_path(d, old[a]);
    int nn = 0, newact[LMAX];
    for (int a = 0; a < na; a++) {
        int p = old[a], k0 = keep[2 * a], k1 = keep[2 * a + 1];
        if (!k0 && !k1)
            continue;
        int q = -1;
        if (k0 && k1)
            q = clone_path(d, p);
        int u_p = k0 ? 0 : 1;
        d->pm[p] = cand[2 * a + u_p];
        d->bits[p * 1024 + d->kpos] = u_p;
        d->y[p] ^= u_p;
        beta_w(d, 0, p, 0)[0] = u_p;
        newact[nn++] = p;
        if (q >= 0) {
            d->pm[q] = cand[2 * a + 1];
            d->bits[q * 1024 + d->kpos] = 1;
            d->y[q] ^= 1;
            beta_w(d, 0, q, 0)[0] = 1;
            newact[nn++] = q;
        }
    }
    memcpy(d->act, newact, sizeof(int) * nn);
    d->nact = nn;
    d->kpos++;
}

static void node(struct nr5g_polar_dec *d, int s, int off)
{
    if (s == 0) {
        leaf(d, off);
        return;
    }
    const int h = 1 << (s - 1);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *in = alpha_r(d, s, p);
        int16_t *o = alpha_w(d, s - 1, p);
        for (int j = 0; j < h; j++)
            o[j] = f_op(in[j], in[j + h]);
    }
    node(d, s - 1, off);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const uint8_t *bl = beta_r(d, s - 1, p);
        uint8_t *bs = beta_w(d, s, p, 0);
        memcpy(bs, bl, h);
        const int16_t *in = alpha_r(d, s, p);
        int16_t *o = alpha_w(d, s - 1, p);
        for (int j = 0; j < h; j++)
            o[j] = g_op(in[j], in[j + h], bs[j]);
    }
    node(d, s - 1, off + h);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const uint8_t *br = beta_r(d, s - 1, p);
        uint8_t *bs = beta_w(d, s, p, 1);
        for (int j = 0; j < h; j++) {
            bs[j] ^= br[j];
            bs[j + h] = br[j];
        }
    }
}

int nr5g_polar_decode(struct nr5g_polar_dec *d, const struct nr5g_polar *p, const int16_t *llr,
                      nr5g_polar_check_fn check, void *ctx, uint8_t *c)
{
    d->p = p;
    d->ch = llr;
    d->n = p->n;
    d->kpos = 0;
    memset(d->aref, 0, sizeof d->aref);
    memset(d->bref, 0, sizeof d->bref);
    d->nfree = 0;
    for (int i = d->L - 1; i > 0; i--)
        d->freeid[d->nfree++] = i;
    d->act[0] = 0;
    d->nact = 1;
    d->pm[0] = 0;
    d->y[0] = 0;
    for (int s = 0; s <= p->n; s++) {
        d->aslot[s][0] = 0;
        d->aref[s][0] = 1;
        d->bslot[s][0] = 0;
        d->bref[s][0] = 1;
    }
    node(d, p->n, 0);

    /* Paths in order of metric; first that passes the check wins. */
    int order[LMAX], na = d->nact;
    memcpy(order, d->act, sizeof(int) * na);
    for (int i = 1; i < na; i++)
        for (int j = i; j > 0 && d->pm[order[j]] < d->pm[order[j - 1]]; j--) {
            int t = order[j];
            order[j] = order[j - 1];
            order[j - 1] = t;
        }
    const int K = p->K;
    for (int i = 0; i < na; i++) {
        const uint8_t *b = d->bits + order[i] * 1024;
        for (int k = 0; k < K; k++)
            c[p->i_il ? p->pi[k] : k] = b[k];
        if (!check || check(c, K, ctx))
            return 0;
    }
    const uint8_t *b = d->bits + order[0] * 1024;
    for (int k = 0; k < K; k++)
        c[p->i_il ? p->pi[k] : k] = b[k];
    return -1;
}
