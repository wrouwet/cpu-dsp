/* CRC-aided successive-cancellation list decoder, int16 LLRs, with
 * fast-SSCL special nodes: an all-frozen subtree costs one metric update,
 * a repetition subtree one two-way decision, an all-information subtree
 * hard decisions plus up to L-1 single-bit flips of its least reliable
 * positions, a single-parity-check subtree an even-parity hard decision
 * plus up to L-1 double flips. Other subtrees holding parity-check bits
 * are decoded bit by bit.
 *
 * The node tree is flattened once per code into an op list (cached with
 * the construction). All active paths walk it in lock step, so a stage is
 * always rewritten by every path at once: each path writes its own buffer
 * (indexed by path id) and keeps, per stage, the id of the buffer it reads
 * (alpha: LLRs; bl: left-child partial sums). Cloning a path copies those
 * two small rows; nothing is reference counted and no buffer is copied.
 * A node's partial sums go straight to the parent's left-child buffer (left
 * child) or to a per-stage output buffer read by the parent's combine
 * (right child). Decoded bits are not tracked per path: the codeword
 * estimate of a surviving path is re-encoded (u = x G_N) when its CRC is
 * checked. Rate-1 and SPC flip rounds run on (path, flip set, metric)
 * triples and touch path state only once at the end; they stop early
 * when a round accepts no flip, since later candidates are never better.
 * Stage s holds 2^s values; stage n alpha is the channel.
 */
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "simd.h"

#define LMAX 32
#define SMAX 10
#define OPMAX (4 * NR5G_POLAR_NMAX)

enum { OP_F, OP_G, OP_C, OP_R0, OP_REP, OP_R1, OP_SPC, OP_LEAF };
enum { T_GEN, T_R0, T_R1, T_REP, T_SPC };

struct op {
    uint8_t type, s;
    uint8_t left;                        /* output to the parent's left-child buffer */
    uint8_t kind;                        /* OP_LEAF: 0 frozen, 2 parity check */
};

struct nr5g_polar_dec {
    int L;
    int16_t *alpha[SMAX + 1];            /* [id][2^s] */
    uint8_t *bl[SMAX + 1];               /* [id][2^(s-1)] left child of a stage-s node */
    uint8_t *out[SMAX + 1];              /* [id][2^s] right child output */
    uint8_t row[LMAX][32];               /* per id: [s] alpha buffer, [16 + s] bl buffer */
    int32_t pm[LMAX];
    uint8_t y[LMAX];                     /* PC shift register */
    int act[LMAX], nact;                 /* active path ids, in list order */
    int freeid[LMAX], nfree;
    /* flattened tree, cached with the construction */
    struct op ops[OPMAX], spine[SMAX + 1];
    int nops, nspine;
    uint16_t info[NR5G_POLAR_NMAX];      /* info bit u indices, ascending */
    uint8_t ntype[SMAX + 1][NR5G_POLAR_NMAX];
    const struct nr5g_polar *sched_for;
    struct nr5g_polar cache;
    int cache_key[7];
    /* per decode */
    const struct nr5g_polar *p;
    const int16_t *ch;
    int n, n_pc;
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
        d->alpha[s] = malloc(sizeof(int16_t) * L << s);
        d->bl[s] = malloc(((size_t)L << s) / 2 + 1);
        d->out[s] = malloc((size_t)L << s);
    }
    return d;
}

void nr5g_polar_dec_free(struct nr5g_polar_dec *d)
{
    if (!d)
        return;
    for (int s = 0; s <= SMAX; s++) {
        free(d->alpha[s]);
        free(d->bl[s]);
        free(d->out[s]);
    }
    free(d);
}

/* ---- schedule ---- */

static void build(struct nr5g_polar_dec *d, uint8_t (*nt)[NR5G_POLAR_NMAX], int s, int off,
                  int left, int spine)
{
    struct op o = {0, (uint8_t)s, (uint8_t)left, 0};
    switch (nt[s][off >> s]) {
    case T_R0: o.type = OP_R0; break;
    case T_REP: o.type = OP_REP; break;
    case T_SPC: o.type = OP_SPC; break;
    case T_R1: o.type = s ? OP_R1 : OP_REP; break;
    default:
        if (s == 0) {
            o.type = OP_LEAF;
            o.kind = d->p->kind[off];
            break;
        }
        const int h = 1 << (s - 1);
        d->ops[d->nops++] = (struct op){OP_F, (uint8_t)s, 0, 0};
        build(d, nt, s - 1, off, 1, 0);
        d->ops[d->nops++] = (struct op){OP_G, (uint8_t)s, 0, 0};
        build(d, nt, s - 1, off + h, 0, spine);
        o.type = OP_C;
        if (spine) {
            d->spine[d->nspine++] = o;   /* only needed for the paths we check */
            return;
        }
        break;
    }
    d->ops[d->nops++] = o;
}

static void schedule(struct nr5g_polar_dec *d, const struct nr5g_polar *p)
{
    uint8_t (*t)[NR5G_POLAR_NMAX] = d->ntype;
    for (int i = 0; i < p->N; i++)
        t[0][i] = p->kind[i] == 0 ? T_R0 : p->kind[i] == 1 ? T_R1 : T_GEN;
    for (int st = 1; st <= p->n; st++)
        for (int i = 0; i < p->N >> st; i++) {
            int l = t[st - 1][2 * i], r = t[st - 1][2 * i + 1];
            t[st][i] = l == T_R0 && r == T_R0 ? T_R0
                     : l == T_R1 && r == T_R1 ? T_R1
                     : l == T_R0 && (r == T_REP || (st == 1 && r == T_R1)) ? T_REP
                     : r == T_R1 && (l == T_SPC || (st == 2 && l == T_REP)) ? T_SPC
                     : T_GEN;
        }
    d->p = p;
    d->nops = d->nspine = 0;
    build(d, t, p->n, 0, 0, 1);
    for (int i = 0, k = 0; i < p->N; i++)
        if (p->kind[i] == 1)
            d->info[k++] = i;
}

/* ---- kernels ---- */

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

/* o[j] = l[j] ^ r[j], o[j + h] = r[j]. */
static void combine(const uint8_t *l, const uint8_t *r, uint8_t *o, int h)
{
    for (int j = 0; j < h; j++) {
        o[j] = l[j] ^ r[j];
        o[j + h] = r[j];
    }
}

/* x[j] = al[j] < 0 */
static void hard(const int16_t *al, uint8_t *x, int m)
{
    for (int j = 0; j < m; j++)
        x[j] = al[j] < 0;
}

/* Sum of max(-al[j], 0). */
static int32_t sum_neg(const int16_t *al, int m)
{
    int32_t s = 0;
    for (int j = 0; j < m; j++)
        s += al[j] < 0 ? -al[j] : 0;
    return s;
}

/* Sums of max(-al, 0) and max(al, 0). */
static void sum_np(const int16_t *al, int m, int32_t *neg, int32_t *pos)
{
    int32_t n = 0, p = 0;
    for (int j = 0; j < m; j++) {
        if (al[j] < 0)
            n -= al[j];
        else
            p += al[j];
    }
    *neg = n;
    *pos = p;
}

/* Index of the smallest key (|al[j]| << 10 | j) above *last; updates *last.
 * Successive calls give the positions in ascending reliability, ties by
 * index. */
static int next_least(const int16_t *al, int m, int32_t *last)
{
    uint32_t lim = (uint32_t)(*last + 1), best = ~0u;
    for (int j = 0; j < m; j++) {
        uint32_t k = ((uint32_t)(al[j] < 0 ? -al[j] : al[j]) << 10 | j) - lim;
        best = k < best ? k : best;
    }
    best += lim;
    *last = (int32_t)best;
    return best & 1023;
}

static inline int32_t absv(int16_t v) { return v < 0 ? -v : v; }

static inline unsigned rot5(unsigned y, int times)
{
    for (times %= 5; times > 0; times--)
        y = (y >> 1) | ((y & 1) << 4);
    return y;
}

/* u = x G_m in place. */
static void transform(uint8_t *u, int m)
{
    for (int len = 1; len < m; len <<= 1)
        for (int b = 0; b < m; b += 2 * len)
            for (int j = b; j < b + len; j++)
                u[j] ^= u[j + len];
}

/* ---- list management ---- */

/* keep[j] = 1 for the L smallest cand[0..nc-1], ties to the lower index. */
static void select_keep(const int32_t *cand, int nc, int L, uint8_t *keep)
{
    if (nc <= L) {
        for (int j = 0; j < nc; j++)
            keep[j] = 1;
        return;
    }
    int top[LMAX + 1], nt = 0;
    for (int j = 0; j < nc; j++) {
        if (nt == L && cand[j] >= cand[top[nt - 1]])
            continue;
        int k = nt < L ? nt++ : nt - 1;
        while (k > 0 && cand[top[k - 1]] > cand[j]) {
            top[k] = top[k - 1];
            k--;
        }
        top[k] = j;
    }
    for (int j = 0; j < nc; j++)
        keep[j] = 0;
    for (int t = 0; t < nt; t++)
        keep[top[t]] = 1;
}

static inline int clone_path(struct nr5g_polar_dec *d, int p)
{
    int q = d->freeid[--d->nfree];
    memcpy(d->row[q], d->row[p], 32);
    d->y[q] = d->y[p];
    return q;
}

/* One list step: cand[2a + u] is the metric of active path a taking u.
 * Keeps the best L; on return path[i] took uv[i], i < returned count, in
 * the new list order (each survivor, then its clone). */
static int branch(struct nr5g_polar_dec *d, const int32_t *cand, int *path, uint8_t *uv)
{
    int na = d->nact;
    uint8_t keep[2 * LMAX];
    select_keep(cand, 2 * na, d->L, keep);
    for (int a = 0; a < na; a++)
        if (!keep[2 * a] && !keep[2 * a + 1])
            d->freeid[d->nfree++] = d->act[a];
    int nn = 0;
    for (int a = 0; a < na; a++) {
        int p = d->act[a], k0 = keep[2 * a], k1 = keep[2 * a + 1];
        if (!k0 && !k1)
            continue;
        int up = k0 ? 0 : 1;
        d->pm[p] = cand[2 * a + up];
        path[nn] = p;
        uv[nn++] = up;
        if (k0 && k1) {
            int q = clone_path(d, p);
            d->pm[q] = cand[2 * a + 1];
            path[nn] = q;
            uv[nn++] = 1;
        }
    }
    memcpy(d->act, path, sizeof(int) * nn);
    d->nact = nn;
    return nn;
}

/* ---- nodes ---- */

static inline const int16_t *alpha_r(const struct nr5g_polar_dec *d, int s, int p)
{
    return s == d->n ? d->ch : d->alpha[s] + ((size_t)d->row[p][s] << s);
}

/* Output buffer of a stage-s node for path p. */
static inline uint8_t *node_out(struct nr5g_polar_dec *d, const struct op *o, int p)
{
    int s = o->s;
    if (o->left) {
        d->row[p][17 + s] = (uint8_t)p;
        return d->bl[s + 1] + ((size_t)p << s);
    }
    return d->out[s] + ((size_t)p << s);
}

static void op_f(struct nr5g_polar_dec *d, int s)
{
    const int h = 1 << (s - 1);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        f_vec(alpha_r(d, s, p), d->alpha[s - 1] + ((size_t)p << (s - 1)), h);
        d->row[p][s - 1] = (uint8_t)p;
    }
}

static void op_g(struct nr5g_polar_dec *d, int s)
{
    const int h = 1 << (s - 1);
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const uint8_t *u = d->bl[s] + ((size_t)d->row[p][16 + s] << (s - 1));
        g_vec(alpha_r(d, s, p), u, d->alpha[s - 1] + ((size_t)p << (s - 1)), h);
        d->row[p][s - 1] = (uint8_t)p;
    }
}

static void op_c(struct nr5g_polar_dec *d, const struct op *o, int p)
{
    int s = o->s;
    const int h = 1 << (s - 1);
    const uint8_t *l = d->bl[s] + ((size_t)d->row[p][16 + s] << (s - 1));
    const uint8_t *r = d->out[s - 1] + ((size_t)p << (s - 1));
    combine(l, r, node_out(d, o, p), h);
}

/* Parity-check (or frozen) leaf inside a general subtree. */
static void op_leaf(struct nr5g_polar_dec *d, const struct op *o)
{
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        d->y[p] = rot5(d->y[p], 1);
        int u = o->kind == 2 ? d->y[p] & 1 : 0;
        int16_t l = alpha_r(d, 0, p)[0];
        d->pm[p] += (l < 0) != u ? absv(l) : 0;
        node_out(d, o, p)[0] = (uint8_t)u;
    }
}

/* All frozen: x = 0. */
static void op_r0(struct nr5g_polar_dec *d, const struct op *o)
{
    const int s = o->s, m = 1 << s;
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        d->pm[p] += sum_neg(alpha_r(d, s, p), m);
        memset(node_out(d, o, p), 0, m);
        if (d->n_pc)
            d->y[p] = rot5(d->y[p], m);
    }
}

/* Frozen except the last bit: x = u repeated. */
static void op_rep(struct nr5g_polar_dec *d, const struct op *o)
{
    const int s = o->s, m = 1 << s;
    int32_t cand[2 * LMAX];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        int32_t neg, pos;
        sum_np(alpha_r(d, s, p), m, &neg, &pos);
        cand[2 * a] = d->pm[p] + neg;
        cand[2 * a + 1] = d->pm[p] + pos;
    }
    int path[LMAX];
    uint8_t uv[LMAX];
    int nn = branch(d, cand, path, uv);
    for (int i = 0; i < nn; i++) {
        int p = path[i];
        memset(node_out(d, o, p), uv[i], m);
        if (d->n_pc)
            d->y[p] = rot5(d->y[p], m) ^ uv[i];
    }
}

/* Flip rounds of a rate-1 (spc = 0) or SPC (spc = 1) node over (origin,
 * flip set, metric) triples, then the surviving paths' partial sums. For
 * SPC, flip t also flips the least reliable bit, and the parity fix of
 * that bit (par[a]) is already in the metrics. */
static void flips(struct nr5g_polar_dec *d, const struct op *o, int spc, int T,
                  uint8_t (*fidx)[LMAX], const uint8_t *par)
{
    const int s = o->s, m = 1 << s, na = d->nact;
    const int16_t *al[LMAX];
    int32_t last[LMAX];
    int nf[LMAX];
    int vo[LMAX], nv = na;               /* origin (index into act) */
    int32_t vpm[LMAX];
    uint32_t vmask[LMAX];
    for (int a = 0; a < na; a++) {
        al[a] = alpha_r(d, s, d->act[a]);
        nf[a] = spc;
        last[a] = spc ? (int32_t)(absv(al[a][fidx[a][0]]) << 10 | fidx[a][0]) : -1;
        vo[a] = a;
        vpm[a] = d->pm[d->act[a]];
        vmask[a] = 0;
    }
    for (int t = spc; t < T; t++) {
        int32_t cand[2 * LMAX];
        for (int v = 0; v < nv; v++) {
            int a = vo[v];
            if (nf[a] == t) {
                fidx[a][t] = (uint8_t)next_least(al[a], m, &last[a]);
                nf[a]++;
            }
            int32_t delta = absv(al[a][fidx[a][t]]);
            if (spc) {
                int32_t a0 = absv(al[a][fidx[a][0]]);
                delta += (par[a] ^ __builtin_popcount(vmask[v])) & 1 ? -a0 : a0;
            }
            cand[2 * v] = vpm[v];
            cand[2 * v + 1] = vpm[v] + delta;
        }
        uint8_t keep[2 * LMAX];
        select_keep(cand, 2 * nv, d->L, keep);
        int vo2[LMAX], n2 = 0, flipped = 0;
        int32_t vpm2[LMAX];
        uint32_t vmask2[LMAX];
        for (int v = 0; v < nv; v++) {
            if (keep[2 * v]) {
                vo2[n2] = vo[v];
                vpm2[n2] = cand[2 * v];
                vmask2[n2++] = vmask[v];
            }
            if (keep[2 * v + 1]) {
                vo2[n2] = vo[v];
                vpm2[n2] = cand[2 * v + 1];
                vmask2[n2++] = vmask[v] | 1u << t;
                flipped = 1;
            }
        }
        nv = n2;
        memcpy(vo, vo2, sizeof(int) * nv);
        memcpy(vpm, vpm2, sizeof(int32_t) * nv);
        memcpy(vmask, vmask2, sizeof(uint32_t) * nv);
        if (!flipped)
            break;                       /* no later round can accept a flip */
    }
    /* Materialize: survivors keep their id, extra copies are clones. */
    int used[LMAX] = {0}, ids[LMAX];
    for (int v = 0; v < nv; v++)
        used[vo[v]]++;
    for (int a = 0; a < na; a++)
        if (!used[a])
            d->freeid[d->nfree++] = d->act[a];
    int first[LMAX] = {0};
    for (int v = 0; v < nv; v++) {
        int a = vo[v], p = d->act[a];
        ids[v] = first[a]++ ? clone_path(d, p) : p;
        d->pm[ids[v]] = vpm[v];
    }
    for (int v = 0; v < nv; v++) {
        int a = vo[v], p = ids[v];
        uint8_t *x = node_out(d, o, p);
        hard(al[a], x, m);
        if (spc)
            x[fidx[a][0]] ^= (par[a] ^ __builtin_popcount(vmask[v])) & 1;
        for (uint32_t mk = vmask[v]; mk; mk &= mk - 1)
            x[fidx[a][__builtin_ctz(mk)]] ^= 1;
        if (d->n_pc) {
            uint8_t u[NR5G_POLAR_NMAX];
            memcpy(u, x, m);
            transform(u, m);
            unsigned y = d->y[p];
            if (spc)
                y = rot5(y, 1);
            for (int j = spc; j < m; j++)
                y = rot5(y, 1) ^ u[j];
            d->y[p] = (uint8_t)y;
        }
    }
    memcpy(d->act, ids, sizeof(int) * nv);
    d->nact = nv;
}

/* All information: hard decisions, then flip the least reliable positions
 * one at a time (up to L-1), pruning after each. */
static void op_r1(struct nr5g_polar_dec *d, const struct op *o)
{
    const int m = 1 << o->s;
    int T = d->L - 1 < m ? d->L - 1 : m;
    uint8_t fidx[LMAX][LMAX];
    flips(d, o, 0, T, fidx, NULL);
}

/* Single parity check (first bit frozen, rest information): even-parity
 * hard decision (least reliable bit flipped if needed), then flip that bit
 * together with the next least reliable ones, pruning after each. */
static void op_spc(struct nr5g_polar_dec *d, const struct op *o)
{
    const int s = o->s, m = 1 << s;
    int T = d->L < m ? d->L : m;
    uint8_t fidx[LMAX][LMAX], par[LMAX];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *al = alpha_r(d, s, p);
        int pa = 0;
        for (int j = 0; j < m; j++)
            pa ^= al[j] < 0;
        int32_t last = -1;
        int i0 = next_least(al, m, &last);
        fidx[a][0] = (uint8_t)i0;
        par[a] = (uint8_t)pa;
        if (pa)
            d->pm[p] += absv(al[i0]);
    }
    flips(d, o, 1, T, fidx, par);
}

/* ---- decoder ---- */

const struct nr5g_polar *nr5g_polar_dec_code(struct nr5g_polar_dec *d, int K, int E, int nmax,
                                             int i_il, int i_bil, int n_pc, int n_pc_wm)
{
    int key[7] = {K, E, nmax, i_il, i_bil, n_pc, n_pc_wm};
    if (memcmp(key, d->cache_key, sizeof key)) {
        d->sched_for = NULL;
        if (nr5g_polar_setup(&d->cache, K, E, nmax, i_il, i_bil, n_pc, n_pc_wm)) {
            memset(d->cache_key, 0, sizeof d->cache_key);
            return NULL;
        }
        memcpy(d->cache_key, key, sizeof key);
    }
    return &d->cache;
}

/* u = x G_N (N >= 32, a power of two), bytes holding 0/1. */
static void encode_bytes(uint8_t *u, int N)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t w[NR5G_POLAR_NMAX / 8];
    int nw = N / 8;
    memcpy(w, u, N);
    for (int i = 0; i < nw; i++) {
        uint64_t x = w[i];
        x ^= (x >> 8) & 0x00ff00ff00ff00ffull;
        x ^= (x >> 16) & 0x0000ffff0000ffffull;
        x ^= (x >> 32) & 0x00000000ffffffffull;
        w[i] = x;
    }
    for (int len = 1; len < nw; len <<= 1)
        for (int b = 0; b < nw; b += 2 * len)
            for (int j = b; j < b + len; j++)
                w[j] ^= w[j + len];
    memcpy(u, w, N);
#else
    transform(u, N);
#endif
}

int nr5g_polar_decode(struct nr5g_polar_dec *d, const struct nr5g_polar *p, const int16_t *llr,
                      nr5g_polar_check_fn check, void *ctx, uint8_t *c)
{
    if (d->sched_for != p || p != &d->cache) {
        schedule(d, p);
        d->sched_for = p == &d->cache ? p : NULL;
    }
    d->p = p;
    d->ch = llr;
    d->n = p->n;
    d->n_pc = p->n_pc;
    d->nfree = 0;
    for (int i = d->L - 1; i > 0; i--)
        d->freeid[d->nfree++] = i;
    d->act[0] = 0;
    d->nact = 1;
    d->pm[0] = 0;
    d->y[0] = 0;
    for (int i = 0; i < d->nops; i++) {
        const struct op *o = &d->ops[i];
        switch (o->type) {
        case OP_F: op_f(d, o->s); break;
        case OP_G: op_g(d, o->s); break;
        case OP_C:
            for (int a = 0; a < d->nact; a++)
                op_c(d, o, d->act[a]);
            break;
        case OP_R0: op_r0(d, o); break;
        case OP_REP: op_rep(d, o); break;
        case OP_R1: op_r1(d, o); break;
        case OP_SPC: op_spc(d, o); break;
        default: op_leaf(d, o); break;
        }
    }

    /* Paths in order of metric; first that passes the check wins. */
    int order[LMAX], na = d->nact;
    memcpy(order, d->act, sizeof(int) * na);
    for (int i = 1; i < na; i++)
        for (int j = i; j > 0 && d->pm[order[j]] < d->pm[order[j - 1]]; j--) {
            int t = order[j];
            order[j] = order[j - 1];
            order[j - 1] = t;
        }
    const int K = p->K, N = p->N;
    for (int i = 0; i < na; i++) {
        int q = order[i];
        for (int k = 0; k < d->nspine; k++)
            op_c(d, &d->spine[k], q);
        uint8_t u[NR5G_POLAR_NMAX];
        memcpy(u, d->out[d->n] + ((size_t)q << d->n), N);
        encode_bytes(u, N);
        for (int k = 0; k < K; k++)
            c[p->i_il ? p->pi[k] : k] = u[d->info[k]];
        if (!check || check(c, K, ctx))
            return 0;
    }
    uint8_t u[NR5G_POLAR_NMAX];          /* spine already combined for order[0] */
    memcpy(u, d->out[d->n] + ((size_t)order[0] << d->n), N);
    encode_bytes(u, N);
    for (int k = 0; k < K; k++)
        c[p->i_il ? p->pi[k] : k] = u[d->info[k]];
    return -1;
}
