/* CRC-aided successive-cancellation list decoder, int16 LLRs, with
 * fast-SSCL special nodes: an all-frozen subtree costs one metric update,
 * a repetition subtree one two-way decision, an all-information subtree
 * hard decisions plus up to L-1 single-bit flips of its least reliable
 * positions. Subtrees holding parity-check bits are decoded bit by bit.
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
#include "simd.h"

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
    /* node types per stage, index off >> s */
    uint8_t ntype[SMAX + 1][NR5G_POLAR_NMAX];
    uint8_t flipidx[LMAX][LMAX];         /* rate-1 / SPC flip order per path */
    uint8_t diff0[LMAX];                 /* SPC: least reliable bit differs from HD */
    /* cached construction */
    struct nr5g_polar cache;
    int cache_key[7];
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
    memcpy(d->flipidx[q], d->flipidx[p], LMAX);
    d->diff0[q] = d->diff0[p];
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

/* o[j] = f(in[j], in[j+h]) and o[j] = g(in[j], in[j+h], u[j]) for j < h;
 * 8 int16 lanes per step where available (same arithmetic as f_op/g_op:
 * |-32767..32767| inputs, saturating g). */
static void f_vec(const int16_t *in, int16_t *o, int h)
{
    int j = 0;
#if NR5G_NEON
    for (; j + 8 <= h; j += 8) {
        int16x8_t a = vld1q_s16(in + j), b = vld1q_s16(in + j + h);
        int16x8_t m = vminq_s16(vabsq_s16(a), vabsq_s16(b));
        int16x8_t sm = vshrq_n_s16(veorq_s16(a, b), 15);
        vst1q_s16(o + j, vsubq_s16(veorq_s16(m, sm), sm));
    }
#elif NR5G_SSE
    for (; j + 8 <= h; j += 8) {
        __m128i a = _mm_loadu_si128((const __m128i *)(in + j)), b = _mm_loadu_si128((const __m128i *)(in + j + h));
        __m128i m = _mm_min_epi16(_mm_abs_epi16(a), _mm_abs_epi16(b));
        __m128i sm = _mm_srai_epi16(_mm_xor_si128(a, b), 15);
        _mm_storeu_si128((__m128i *)(o + j), _mm_sub_epi16(_mm_xor_si128(m, sm), sm));
    }
#endif
    for (; j < h; j++)
        o[j] = f_op(in[j], in[j + h]);
}

static void g_vec(const int16_t *in, const uint8_t *u, int16_t *o, int h)
{
    int j = 0;
#if NR5G_NEON
    for (; j + 8 <= h; j += 8) {
        int16x8_t a = vld1q_s16(in + j), b = vld1q_s16(in + j + h);
        int16x8_t mu = vnegq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(u + j))));
        int16x8_t r = vqaddq_s16(b, vsubq_s16(veorq_s16(a, mu), mu));
        vst1q_s16(o + j, vmaxq_s16(r, vdupq_n_s16(-32767)));
    }
#elif NR5G_SSE
    for (; j + 8 <= h; j += 8) {
        __m128i a = _mm_loadu_si128((const __m128i *)(in + j)), b = _mm_loadu_si128((const __m128i *)(in + j + h));
        __m128i mu = _mm_sub_epi16(_mm_setzero_si128(), _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(u + j))));
        __m128i r = _mm_adds_epi16(b, _mm_sub_epi16(_mm_xor_si128(a, mu), mu));
        _mm_storeu_si128((__m128i *)(o + j), _mm_max_epi16(r, _mm_set1_epi16(-32767)));
    }
#endif
    for (; j < h; j++)
        o[j] = g_op(in[j], in[j + h], u[j]);
}

static inline int32_t penalty(int16_t llr, int u)
{
    return (llr < 0) != u ? (llr < 0 ? -llr : llr) : 0;
}

enum { T_GEN, T_R0, T_R1, T_REP, T_SPC };

/* List step: cand[2a + u] is the metric of active path a taking value u.
 * Keeps the best L, kills/clones paths, sets metrics. On return path[i]
 * took value u[i], for i < returned count. */
static int branch(struct nr5g_polar_dec *d, const int32_t *cand, int *path, uint8_t *uv)
{
    int na = d->nact;
    uint8_t keep[2 * LMAX];
    if (2 * na <= d->L) {
        memset(keep, 1, 2 * na);
    } else {
        /* Partial insertion sort: indices of the L smallest metrics. */
        int top[LMAX + 1], nt = 0;
        for (int j = 0; j < 2 * na; j++) {
            if (nt == d->L && cand[j] >= cand[top[nt - 1]])
                continue;
            int k = nt < d->L ? nt++ : nt - 1;
            while (k > 0 && cand[top[k - 1]] > cand[j]) {
                top[k] = top[k - 1];
                k--;
            }
            top[k] = j;
        }
        memset(keep, 0, 2 * na);
        for (int t = 0; t < nt; t++)
            keep[top[t]] = 1;
    }
    int old[LMAX];
    memcpy(old, d->act, sizeof(int) * na);
    for (int a = 0; a < na; a++)
        if (!keep[2 * a] && !keep[2 * a + 1])
            kill_path(d, old[a]);
    int nn = 0;
    for (int a = 0; a < na; a++) {
        int p = old[a], k0 = keep[2 * a], k1 = keep[2 * a + 1];
        if (!k0 && !k1)
            continue;
        int q = k0 && k1 ? clone_path(d, p) : -1;
        int up = k0 ? 0 : 1;
        d->pm[p] = cand[2 * a + up];
        path[nn] = p;
        uv[nn++] = up;
        if (q >= 0) {
            d->pm[q] = cand[2 * a + 1];
            path[nn] = q;
            uv[nn++] = 1;
        }
    }
    memcpy(d->act, path, sizeof(int) * nn);
    d->nact = nn;
    return nn;
}

static inline unsigned rot5(unsigned y, int times)
{
    for (times %= 5; times > 0; times--)
        y = (y >> 1) | ((y & 1) << 4);
    return y;
}

/* Single leaf holding a parity-check bit (or any leaf in a mixed subtree). */
static void leaf(struct nr5g_polar_dec *d, int i)
{
    int kind = d->p->kind[i];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        d->y[p] = rot5(d->y[p], 1);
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
    int32_t cand[2 * LMAX];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        int16_t l = alpha_r(d, 0, p)[0];
        cand[2 * a] = d->pm[p] + penalty(l, 0);
        cand[2 * a + 1] = d->pm[p] + penalty(l, 1);
    }
    int path[LMAX];
    uint8_t uv[LMAX];
    int nn = branch(d, cand, path, uv);
    for (int i2 = 0; i2 < nn; i2++) {
        int p = path[i2];
        d->bits[p * 1024 + d->kpos] = uv[i2];
        d->y[p] ^= uv[i2];
        beta_w(d, 0, p, 0)[0] = uv[i2];
    }
    d->kpos++;
}

/* All frozen: x = 0. */
static void rate0(struct nr5g_polar_dec *d, int s)
{
    const int m = 1 << s;
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *al = alpha_r(d, s, p);
        int32_t pen = 0;
        for (int j = 0; j < m; j++)
            pen += al[j] < 0 ? -al[j] : 0;
        d->pm[p] += pen;
        memset(beta_w(d, s, p, 0), 0, m);
        if (d->p->n_pc)
            d->y[p] = rot5(d->y[p], m);
    }
}

/* Frozen except the last bit: x = u repeated. */
static void rep(struct nr5g_polar_dec *d, int s)
{
    const int m = 1 << s;
    int32_t cand[2 * LMAX];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *al = alpha_r(d, s, p);
        int32_t neg = 0, pos = 0;
        for (int j = 0; j < m; j++) {
            if (al[j] < 0)
                neg -= al[j];
            else
                pos += al[j];
        }
        cand[2 * a] = d->pm[p] + neg;
        cand[2 * a + 1] = d->pm[p] + pos;
    }
    int path[LMAX];
    uint8_t uv[LMAX];
    int nn = branch(d, cand, path, uv);
    for (int i = 0; i < nn; i++) {
        int p = path[i];
        memset(beta_w(d, s, p, 0), uv[i], m);
        d->bits[p * 1024 + d->kpos] = uv[i];
        if (d->p->n_pc)
            d->y[p] = rot5(d->y[p], m) ^ uv[i];
    }
    d->kpos++;
}

/* idx[0..T-1] = indices of the T smallest |al[j]|, ascending. */
static void least_reliable(const int16_t *al, int m, int T, uint8_t *idx)
{
    int16_t mv[LMAX + 1];
    int nt = 0;
    for (int j = 0; j < m && T; j++) {
        int16_t v = al[j] < 0 ? -al[j] : al[j];
        if (nt == T && v >= mv[nt - 1])
            continue;
        int k = nt < T ? nt++ : nt - 1;
        while (k > 0 && mv[k - 1] > v) {
            mv[k] = mv[k - 1];
            idx[k] = idx[k - 1];
            k--;
        }
        mv[k] = v;
        idx[k] = j;
    }
}

/* u = x G_m in place. */
static void transform(uint8_t *u, int m)
{
    for (int len = 1; len < m; len <<= 1)
        for (int b = 0; b < m; b += 2 * len)
            for (int j = b; j < b + len; j++)
                u[j] ^= u[j + len];
}

/* Single parity check (first bit frozen, rest information): even-parity
 * hard decision (least reliable bit flipped if needed), then flip that bit
 * together with the next least reliable ones, pruning after each. */
static void spc(struct nr5g_polar_dec *d, int s)
{
    const int m = 1 << s;
    int T = d->L < m ? d->L : m;
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *al = alpha_r(d, s, p);
        uint8_t *x = beta_w(d, s, p, 0);
        int par = 0;
        for (int j = 0; j < m; j++)
            par ^= x[j] = al[j] < 0;
        least_reliable(al, m, T, d->flipidx[p]);
        int i0 = d->flipidx[p][0];
        d->diff0[p] = par;
        if (par) {
            x[i0] ^= 1;
            d->pm[p] += al[i0] < 0 ? -al[i0] : al[i0];
        }
    }
    for (int t = 1; t < T; t++) {
        int32_t cand[2 * LMAX];
        for (int a = 0; a < d->nact; a++) {
            int p = d->act[a];
            const int16_t *al = alpha_r(d, s, p);
            int it = d->flipidx[p][t], i0 = d->flipidx[p][0];
            int at = al[it] < 0 ? -al[it] : al[it], a0 = al[i0] < 0 ? -al[i0] : al[i0];
            cand[2 * a] = d->pm[p];
            cand[2 * a + 1] = d->pm[p] + at + (d->diff0[p] ? -a0 : a0);
        }
        int path[LMAX];
        uint8_t uv[LMAX];
        int nn = branch(d, cand, path, uv);
        for (int i = 0; i < nn; i++)
            if (uv[i]) {
                int p = path[i];
                uint8_t *x = beta_w(d, s, p, 1);
                x[d->flipidx[p][t]] ^= 1;
                x[d->flipidx[p][0]] ^= 1;
                d->diff0[p] ^= 1;
            }
    }
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        uint8_t u[NR5G_POLAR_NMAX];
        memcpy(u, beta_r(d, s, p), m);
        transform(u, m);
        memcpy(d->bits + p * 1024 + d->kpos, u + 1, m - 1);
        if (d->p->n_pc) {
            d->y[p] = rot5(d->y[p], 1);
            for (int j = 1; j < m; j++)
                d->y[p] = rot5(d->y[p], 1) ^ u[j];
        }
    }
    d->kpos += m - 1;
}

/* All information: hard decisions, then flip the least reliable positions
 * one at a time (up to L-1), pruning after each. */
static void rate1(struct nr5g_polar_dec *d, int s)
{
    const int m = 1 << s;
    int T = d->L - 1 < m ? d->L - 1 : m;
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *al = alpha_r(d, s, p);
        uint8_t *x = beta_w(d, s, p, 0);
        for (int j = 0; j < m; j++)
            x[j] = al[j] < 0;
        least_reliable(al, m, T, d->flipidx[p]);
    }
    for (int t = 0; t < T; t++) {
        int32_t cand[2 * LMAX];
        for (int a = 0; a < d->nact; a++) {
            int p = d->act[a];
            int16_t l = alpha_r(d, s, p)[d->flipidx[p][t]];
            cand[2 * a] = d->pm[p];
            cand[2 * a + 1] = d->pm[p] + (l < 0 ? -l : l);
        }
        int path[LMAX];
        uint8_t uv[LMAX];
        int nn = branch(d, cand, path, uv);
        for (int i = 0; i < nn; i++)
            if (uv[i])
                beta_w(d, s, path[i], 1)[d->flipidx[path[i]][t]] ^= 1;
    }
    /* u = x G_m, appended in leaf order. */
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        uint8_t *u = d->bits + p * 1024 + d->kpos;
        memcpy(u, beta_r(d, s, p), m);
        transform(u, m);
        if (d->p->n_pc)
            for (int j = 0; j < m; j++)
                d->y[p] = rot5(d->y[p], 1) ^ u[j];
    }
    d->kpos += m;
}

static void node(struct nr5g_polar_dec *d, int s, int off)
{
    switch (d->ntype[s][off >> s]) {
    case T_R0:
        rate0(d, s);
        return;
    case T_REP:
        rep(d, s);
        return;
    case T_SPC:
        spc(d, s);
        return;
    case T_R1:
        if (s == 0)
            rep(d, 0);
        else
            rate1(d, s);
        return;
    }
    if (s == 0) {
        leaf(d, off);
        return;
    }
    const int h = 1 << (s - 1);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        f_vec(alpha_r(d, s, p), alpha_w(d, s - 1, p), h);
    }
    node(d, s - 1, off);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const uint8_t *bl = beta_r(d, s - 1, p);
        uint8_t *bs = beta_w(d, s, p, 0);
        memcpy(bs, bl, h);
        g_vec(alpha_r(d, s, p), bs, alpha_w(d, s - 1, p), h);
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

const struct nr5g_polar *nr5g_polar_dec_code(struct nr5g_polar_dec *d, int K, int E, int nmax,
                                             int i_il, int i_bil, int n_pc, int n_pc_wm)
{
    int key[7] = {K, E, nmax, i_il, i_bil, n_pc, n_pc_wm};
    if (memcmp(key, d->cache_key, sizeof key)) {
        if (nr5g_polar_setup(&d->cache, K, E, nmax, i_il, i_bil, n_pc, n_pc_wm)) {
            memset(d->cache_key, 0, sizeof d->cache_key);
            return NULL;
        }
        memcpy(d->cache_key, key, sizeof key);
    }
    return &d->cache;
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
    for (int i = 0; i < p->N; i++)
        d->ntype[0][i] = p->kind[i] == 0 ? T_R0 : p->kind[i] == 1 ? T_R1 : T_GEN;
    for (int st = 1; st <= p->n; st++)
        for (int i = 0; i < p->N >> st; i++) {
            int l = d->ntype[st - 1][2 * i], r = d->ntype[st - 1][2 * i + 1];
            d->ntype[st][i] = l == T_R0 && r == T_R0 ? T_R0
                            : l == T_R1 && r == T_R1 ? T_R1
                            : l == T_R0 && (r == T_REP || (st == 1 && r == T_R1)) ? T_REP
                            : r == T_R1 && (l == T_SPC || (st == 2 && l == T_REP)) ? T_SPC
                            : T_GEN;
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
