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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "simd.h"

#define LMAX 32
#define SMAX 10
#define OPMAX (4 * NR5G_POLAR_NMAX)

enum { OP_F, OP_G, OP_C, OP_R0, OP_REP, OP_R1, OP_SPC, OP_LEAF, OP_G0 };
enum { T_GEN, T_R0, T_R1, T_REP, T_SPC };

struct op {
    uint8_t type, s;
    uint8_t left;                        /* output to the parent's left-child buffer */
    uint8_t kind;                        /* OP_LEAF: 0 frozen, 2 parity check */
};

/* L = 1 op with resolved buffers (everything lives in buffer 0). */
struct sc_op {
    uint8_t code, kind;                  /* code: type * 8 + stage class */
    uint16_t m;                          /* node size, or half size for f/g/c */
    const int16_t *a;                    /* LLRs in */
    int16_t *ao;                         /* LLRs out (f/g) */
    const uint8_t *u;                    /* left partial sums (g/c) */
    uint8_t *x;                          /* partial sums out */
};

struct nr5g_polar_dec {
    int L;
    struct sc_op *sc;                    /* L = 1 only */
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
    const int16_t *ar[SMAX + 1];         /* alpha[s], channel at s = n */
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
    int ok = 1;
    for (int s = 0; s <= SMAX; s++) {
        d->alpha[s] = malloc(sizeof(int16_t) * L << s);
        d->bl[s] = malloc(((size_t)L << s) / 2 + 1);
        d->out[s] = malloc((size_t)L << s);
        ok &= d->alpha[s] && d->bl[s] && d->out[s];
    }
    if (L == 1)
        ok &= (d->sc = malloc(sizeof(struct sc_op) * OPMAX)) != NULL;
    if (!ok) {
        nr5g_polar_dec_free(d);
        return NULL;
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
    free(d->sc);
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
        if (d->L == 1 && nt[s - 1][off >> (s - 1)] == T_R0) {
            /* SC: a frozen left child needs no LLRs (no metric), and g
             * with u = 0 is a saturating add. */
            d->ops[d->nops++] = (struct op){OP_R0, (uint8_t)(s - 1), 1, 0};
            d->ops[d->nops++] = (struct op){OP_G0, (uint8_t)s, 0, 0};
        } else {
            d->ops[d->nops++] = (struct op){OP_F, (uint8_t)s, 0, 0};
            build(d, nt, s - 1, off, 1, 0);
            d->ops[d->nops++] = (struct op){OP_G, (uint8_t)s, 0, 0};
        }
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
    if (d->sc)
        for (int i = 0; i < d->nops; i++) {
            const struct op *o = &d->ops[i];
            struct sc_op *c = &d->sc[i];
            int s = o->s, half = o->type == OP_F || o->type == OP_G || o->type == OP_G0 || o->type == OP_C;
            c->code = (uint8_t)(o->type * 8 + (half && s <= 4 ? s : 0));
            c->kind = o->kind;
            c->m = (uint16_t)(half ? 1 << (s - 1) : 1 << s);
            c->a = d->alpha[s];                       /* stage n: channel copied in */
            c->ao = half ? d->alpha[s - 1] : NULL;
            c->u = half ? d->bl[s] : NULL;
            c->x = o->type == OP_C ? (o->left ? d->bl[s + 1] : d->out[s])
                 : o->type == OP_F || o->type == OP_G || o->type == OP_G0 ? NULL
                 : o->left ? d->bl[s + 1] : d->out[s];
            if (o->type == OP_C)
                c->a = (const int16_t *)(const void *)d->out[s - 1];  /* right child */
        }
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
#define INLINE static inline __attribute__((always_inline))

INLINE void f_vec(const int16_t *in, int16_t *o, int h)
{
    int j = 0;
#if NR5G_NEON
    for (; j + 8 <= h; j += 8) {
        int16x8_t a = vld1q_s16(in + j), b = vld1q_s16(in + j + h);
        int16x8_t m = vminq_s16(vabsq_s16(a), vabsq_s16(b));
        int16x8_t sm = vshrq_n_s16(veorq_s16(a, b), 15);
        vst1q_s16(o + j, vsubq_s16(veorq_s16(m, sm), sm));
    }
    if (h == 4) {
        int16x4_t a = vld1_s16(in), b = vld1_s16(in + 4);
        int16x4_t m = vmin_s16(vabs_s16(a), vabs_s16(b));
        int16x4_t sm = vshr_n_s16(veor_s16(a, b), 15);
        vst1_s16(o, vsub_s16(veor_s16(m, sm), sm));
        return;
    }
    if (h == 2) {
        uint32_t a2, b2;
        memcpy(&a2, in, 4);
        memcpy(&b2, in + 2, 4);
        int16x4_t a = vcreate_s16(a2), b = vcreate_s16(b2);
        int16x4_t m = vmin_s16(vabs_s16(a), vabs_s16(b));
        int16x4_t sm = vshr_n_s16(veor_s16(a, b), 15);
        a2 = vget_lane_u32(vreinterpret_u32_s16(vsub_s16(veor_s16(m, sm), sm)), 0);
        memcpy(o, &a2, 4);
        return;
    }
#elif NR5G_SSE
    for (; j + 8 <= h; j += 8) {
        __m128i a = _mm_loadu_si128((const __m128i *)(in + j)), b = _mm_loadu_si128((const __m128i *)(in + j + h));
        __m128i m = _mm_min_epi16(_mm_abs_epi16(a), _mm_abs_epi16(b));
        __m128i sm = _mm_srai_epi16(_mm_xor_si128(a, b), 15);
        _mm_storeu_si128((__m128i *)(o + j), _mm_sub_epi16(_mm_xor_si128(m, sm), sm));
    }
    if (h == 4) {
        __m128i a = _mm_loadl_epi64((const __m128i *)in), b = _mm_loadl_epi64((const __m128i *)(in + 4));
        __m128i m = _mm_min_epi16(_mm_abs_epi16(a), _mm_abs_epi16(b));
        __m128i sm = _mm_srai_epi16(_mm_xor_si128(a, b), 15);
        _mm_storel_epi64((__m128i *)o, _mm_sub_epi16(_mm_xor_si128(m, sm), sm));
        return;
    }
    if (h == 2) {
        int a2, b2;
        memcpy(&a2, in, 4);
        memcpy(&b2, in + 2, 4);
        __m128i a = _mm_cvtsi32_si128(a2), b = _mm_cvtsi32_si128(b2);
        __m128i m = _mm_min_epi16(_mm_abs_epi16(a), _mm_abs_epi16(b));
        __m128i sm = _mm_srai_epi16(_mm_xor_si128(a, b), 15);
        a2 = _mm_cvtsi128_si32(_mm_sub_epi16(_mm_xor_si128(m, sm), sm));
        memcpy(o, &a2, 4);
        return;
    }
#endif
    for (; j < h; j++)
        o[j] = f_op(in[j], in[j + h]);
}

INLINE void g_vec(const int16_t *in, const uint8_t *u, int16_t *o, int h)
{
    int j = 0;
#if NR5G_NEON
    for (; j + 8 <= h; j += 8) {
        int16x8_t a = vld1q_s16(in + j), b = vld1q_s16(in + j + h);
        int16x8_t mu = vnegq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(u + j))));
        int16x8_t r = vqaddq_s16(b, vsubq_s16(veorq_s16(a, mu), mu));
        vst1q_s16(o + j, vmaxq_s16(r, vdupq_n_s16(-32767)));
    }
    if (h == 4) {
        uint32_t u4;
        memcpy(&u4, u, 4);
        int16x4_t a = vld1_s16(in), b = vld1_s16(in + 4);
        int16x4_t mu = vneg_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vcreate_u8(u4)))));
        int16x4_t r = vqadd_s16(b, vsub_s16(veor_s16(a, mu), mu));
        vst1_s16(o, vmax_s16(r, vdup_n_s16(-32767)));
        return;
    }
    if (h == 2) {
        uint32_t a2, b2;
        uint16_t u2;
        memcpy(&a2, in, 4);
        memcpy(&b2, in + 2, 4);
        memcpy(&u2, u, 2);
        int16x4_t a = vcreate_s16(a2), b = vcreate_s16(b2);
        int16x4_t mu = vneg_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vcreate_u8(u2)))));
        int16x4_t r = vmax_s16(vqadd_s16(b, vsub_s16(veor_s16(a, mu), mu)), vdup_n_s16(-32767));
        a2 = vget_lane_u32(vreinterpret_u32_s16(r), 0);
        memcpy(o, &a2, 4);
        return;
    }
#elif NR5G_SSE
    for (; j + 8 <= h; j += 8) {
        __m128i a = _mm_loadu_si128((const __m128i *)(in + j)), b = _mm_loadu_si128((const __m128i *)(in + j + h));
        __m128i mu = _mm_sub_epi16(_mm_setzero_si128(), _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(u + j))));
        __m128i r = _mm_adds_epi16(b, _mm_sub_epi16(_mm_xor_si128(a, mu), mu));
        _mm_storeu_si128((__m128i *)(o + j), _mm_max_epi16(r, _mm_set1_epi16(-32767)));
    }
    if (h == 4) {
        int u4;
        memcpy(&u4, u, 4);
        __m128i a = _mm_loadl_epi64((const __m128i *)in), b = _mm_loadl_epi64((const __m128i *)(in + 4));
        __m128i mu = _mm_sub_epi16(_mm_setzero_si128(), _mm_cvtepu8_epi16(_mm_cvtsi32_si128(u4)));
        __m128i r = _mm_adds_epi16(b, _mm_sub_epi16(_mm_xor_si128(a, mu), mu));
        _mm_storel_epi64((__m128i *)o, _mm_max_epi16(r, _mm_set1_epi16(-32767)));
        return;
    }
    if (h == 2) {
        int a2, b2;
        uint16_t u2;
        memcpy(&a2, in, 4);
        memcpy(&b2, in + 2, 4);
        memcpy(&u2, u, 2);
        __m128i a = _mm_cvtsi32_si128(a2), b = _mm_cvtsi32_si128(b2);
        __m128i mu = _mm_sub_epi16(_mm_setzero_si128(), _mm_cvtepu8_epi16(_mm_cvtsi32_si128(u2)));
        __m128i r = _mm_adds_epi16(b, _mm_sub_epi16(_mm_xor_si128(a, mu), mu));
        a2 = _mm_cvtsi128_si32(_mm_max_epi16(r, _mm_set1_epi16(-32767)));
        memcpy(o, &a2, 4);
        return;
    }
#endif
    for (; j < h; j++)
        o[j] = g_op(in[j], in[j + h], u[j]);
}

/* g with u = 0: o[j] = sat(in[j] + in[j+h]), clamped to -32767. */
static void g0_vec(const int16_t *in, int16_t *o, int h)
{
    int j = 0;
#if NR5G_NEON
    for (; j + 8 <= h; j += 8) {
        int16x8_t r = vqaddq_s16(vld1q_s16(in + j + h), vld1q_s16(in + j));
        vst1q_s16(o + j, vmaxq_s16(r, vdupq_n_s16(-32767)));
    }
#elif NR5G_SSE
    for (; j + 8 <= h; j += 8) {
        __m128i r = _mm_adds_epi16(_mm_loadu_si128((const __m128i *)(in + j + h)),
                                   _mm_loadu_si128((const __m128i *)(in + j)));
        _mm_storeu_si128((__m128i *)(o + j), _mm_max_epi16(r, _mm_set1_epi16(-32767)));
    }
#endif
    for (; j < h; j++)
        o[j] = g_op(in[j], in[j + h], 0);
}

/* o[j] = l[j] ^ r[j], o[j + h] = r[j]. */
INLINE void combine(const uint8_t *l, const uint8_t *r, uint8_t *o, int h)
{
    int j0 = 0;
#if NR5G_NEON
    for (; j0 + 16 <= h; j0 += 16) {
        uint8x16_t rv = vld1q_u8(r + j0);
        vst1q_u8(o + j0, veorq_u8(vld1q_u8(l + j0), rv));
        vst1q_u8(o + h + j0, rv);
    }
#elif NR5G_SSE
    for (; j0 + 16 <= h; j0 += 16) {
        __m128i rv = _mm_loadu_si128((const __m128i *)(r + j0));
        _mm_storeu_si128((__m128i *)(o + j0), _mm_xor_si128(_mm_loadu_si128((const __m128i *)(l + j0)), rv));
        _mm_storeu_si128((__m128i *)(o + h + j0), rv);
    }
#endif
    if (h == 8) {
        uint64_t lv, rv;
        memcpy(&lv, l, 8);
        memcpy(&rv, r, 8);
        lv ^= rv;
        memcpy(o, &lv, 8);
        memcpy(o + 8, &rv, 8);
        return;
    }
    if (h == 4) {
        uint32_t lv, rv;
        memcpy(&lv, l, 4);
        memcpy(&rv, r, 4);
        lv ^= rv;
        memcpy(o, &lv, 4);
        memcpy(o + 4, &rv, 4);
        return;
    }
    for (int j = j0; j < h; j++) {
        o[j] = l[j] ^ r[j];
        o[j + h] = r[j];
    }
}

/* x[j] = al[j] < 0 */
static void hard(const int16_t *al, uint8_t *x, int m)
{
    int j = 0;
#if NR5G_NEON
    for (; j + 16 <= m; j += 16) {
        uint8x16_t lo = vreinterpretq_u8_s16(vld1q_s16(al + j));
        uint8x16_t hi = vreinterpretq_u8_s16(vld1q_s16(al + j + 8));
        vst1q_u8(x + j, vshrq_n_u8(vuzp2q_u8(lo, hi), 7));
    }
    if (m == 8) {
        vst1_u8(x, vshr_n_u8(vshrn_n_u16(vreinterpretq_u16_s16(vld1q_s16(al)), 8), 7));
        return;
    }
    if (m == 4) {
        uint8x8_t v = vreinterpret_u8_s16(vld1_s16(al));
        uint32_t x4 = vget_lane_u32(vreinterpret_u32_u8(vshr_n_u8(vuzp2_u8(v, v), 7)), 0);
        memcpy(x, &x4, 4);
        return;
    }
#elif NR5G_SSE
    for (; j + 16 <= m; j += 16) {
        __m128i lo = _mm_srli_epi16(_mm_loadu_si128((const __m128i *)(al + j)), 15);
        __m128i hi = _mm_srli_epi16(_mm_loadu_si128((const __m128i *)(al + j + 8)), 15);
        _mm_storeu_si128((__m128i *)(x + j), _mm_packus_epi16(lo, hi));
    }
    if (m == 8) {
        __m128i lo = _mm_srli_epi16(_mm_loadu_si128((const __m128i *)al), 15);
        _mm_storel_epi64((__m128i *)x, _mm_packus_epi16(lo, lo));
        return;
    }
    if (m == 4) {
        __m128i lo = _mm_srli_epi16(_mm_loadl_epi64((const __m128i *)al), 15);
        int x4 = _mm_cvtsi128_si32(_mm_packus_epi16(lo, lo));
        memcpy(x, &x4, 4);
        return;
    }
#endif
    for (; j < m; j++)
        x[j] = al[j] < 0;
}

/* Parity of the hard decisions. */
static int parity(const int16_t *al, int m)
{
    int j = 0, pa = 0;
#if NR5G_NEON
    if (m >= 8) {
        uint16x8_t acc = vdupq_n_u16(0);
        for (; j + 8 <= m; j += 8)
            acc = vsraq_n_u16(acc, vreinterpretq_u16_s16(vld1q_s16(al + j)), 15);
        return vaddvq_u16(acc) & 1;
    }
    if (m == 4)
        return vaddv_u16(vshr_n_u16(vreinterpret_u16_s16(vld1_s16(al)), 15)) & 1;
#elif NR5G_SSE
    if (m >= 8) {
        unsigned x = 0;
        for (; j + 8 <= m; j += 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)(al + j));
            x ^= (unsigned)_mm_movemask_epi8(_mm_packs_epi16(v, v)) & 0xff;
        }
        return __builtin_popcount(x) & 1;
    }
    if (m == 4) {
        __m128i v = _mm_loadl_epi64((const __m128i *)al);
        return __builtin_popcount((unsigned)_mm_movemask_epi8(_mm_packs_epi16(v, v)) & 0xf) & 1;
    }
#endif
    for (; j < m; j++)
        pa ^= al[j] < 0;
    return pa;
}

/* x[0..m-1] = v */
static inline void fill(uint8_t *x, uint8_t v, int m)
{
    if (m >= 16) {
#if NR5G_NEON
        for (int j = 0; j < m; j += 16)
            vst1q_u8(x + j, vdupq_n_u8(v));
#elif NR5G_SSE
        for (int j = 0; j < m; j += 16)
            _mm_storeu_si128((__m128i *)(x + j), _mm_set1_epi8((char)v));
#else
        memset(x, v, m);
#endif
    } else if (m == 8) {
        uint64_t w = v * 0x0101010101010101ull;
        memcpy(x, &w, 8);
    } else if (m == 4) {
        uint32_t w = v * 0x01010101u;
        memcpy(x, &w, 4);
    } else {
        for (int j = 0; j < m; j++)
            x[j] = v;
    }
}

/* Sum of al[j]. */
static int32_t sum_s(const int16_t *al, int m)
{
    int32_t s = 0;
    int j = 0;
#if NR5G_NEON
    if (m >= 8) {
        int32x4_t acc = vdupq_n_s32(0);
        for (; j + 8 <= m; j += 8)
            acc = vpadalq_s16(acc, vld1q_s16(al + j));
        s = vaddvq_s32(acc);
    }
#elif NR5G_SSE
    if (m >= 8) {
        __m128i acc = _mm_setzero_si128();
        for (; j + 8 <= m; j += 8)
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(al + j)), _mm_set1_epi16(1)));
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0x4e));
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0xb1));
        s = _mm_cvtsi128_si32(acc);
    }
#endif
    for (; j < m; j++)
        s += al[j];
    return s;
}

/* Sum of max(-al[j], 0). */
static int32_t sum_neg(const int16_t *al, int m)
{
    int32_t s = 0;
    int j = 0;
#if NR5G_NEON
    if (m >= 8) {
        int32x4_t acc = vdupq_n_s32(0);
        for (; j + 8 <= m; j += 8)
            acc = vpadalq_s16(acc, vminq_s16(vld1q_s16(al + j), vdupq_n_s16(0)));
        s = -vaddvq_s32(acc);
    }
#elif NR5G_SSE
    if (m >= 8) {
        __m128i acc = _mm_setzero_si128();
        for (; j + 8 <= m; j += 8) {
            __m128i v = _mm_min_epi16(_mm_loadu_si128((const __m128i *)(al + j)), _mm_setzero_si128());
            acc = _mm_add_epi32(acc, _mm_madd_epi16(v, _mm_set1_epi16(1)));
        }
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0x4e));
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0xb1));
        s = -_mm_cvtsi128_si32(acc);
    }
#endif
    for (; j < m; j++)
        s += al[j] < 0 ? -al[j] : 0;
    return s;
}

/* Sums of max(-al, 0) and max(al, 0). */
static void sum_np(const int16_t *al, int m, int32_t *neg, int32_t *pos)
{
    int32_t n = 0, p = 0;
    int j = 0;
#if NR5G_NEON
    if (m >= 8) {
        int32x4_t sa = vdupq_n_s32(0), ss = vdupq_n_s32(0);
        for (; j + 8 <= m; j += 8) {
            int16x8_t v = vld1q_s16(al + j);
            ss = vpadalq_s16(ss, v);
            sa = vpadalq_s16(sa, vabsq_s16(v));
        }
        int32_t A = vaddvq_s32(sa), S = vaddvq_s32(ss);
        n = (A - S) / 2;
        p = (A + S) / 2;
    }
#elif NR5G_SSE
    if (m >= 8) {
        __m128i sa = _mm_setzero_si128(), ss = _mm_setzero_si128(), one = _mm_set1_epi16(1);
        for (; j + 8 <= m; j += 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)(al + j));
            ss = _mm_add_epi32(ss, _mm_madd_epi16(v, one));
            sa = _mm_add_epi32(sa, _mm_madd_epi16(_mm_abs_epi16(v), one));
        }
        __m128i t = _mm_hadd_epi32(sa, ss);
        t = _mm_hadd_epi32(t, t);
        int32_t A = _mm_cvtsi128_si32(t), S = _mm_extract_epi32(t, 1);
        n = (A - S) / 2;
        p = (A + S) / 2;
    }
#endif
    for (; j < m; j++) {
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
    int j = 0;
#if NR5G_NEON
    if (m >= 8) {
        static const uint32_t i0[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        uint32x4_t il = vld1q_u32(i0), ih = vld1q_u32(i0 + 4), l4 = vdupq_n_u32(lim);
        uint32x4_t b0 = vdupq_n_u32(~0u), b1 = b0;
        for (; j + 8 <= m; j += 8) {
            uint16x8_t v = vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(al + j)));
            uint32x4_t kl = vorrq_u32(vshll_n_u16(vget_low_u16(v), 10), il);
            uint32x4_t kh = vorrq_u32(vshll_high_n_u16(v, 10), ih);
            b0 = vminq_u32(b0, vsubq_u32(kl, l4));
            b1 = vminq_u32(b1, vsubq_u32(kh, l4));
            il = vaddq_u32(il, vdupq_n_u32(8));
            ih = vaddq_u32(ih, vdupq_n_u32(8));
        }
        best = vminvq_u32(vminq_u32(b0, b1));
    }
#elif NR5G_SSE
    if (m >= 8) {
        __m128i il = _mm_setr_epi32(0, 1, 2, 3), ih = _mm_setr_epi32(4, 5, 6, 7);
        __m128i l4 = _mm_set1_epi32((int)lim), b0 = _mm_set1_epi32(-1), b1 = b0;
        for (; j + 8 <= m; j += 8) {
            __m128i v = _mm_abs_epi16(_mm_loadu_si128((const __m128i *)(al + j)));
            __m128i kl = _mm_or_si128(_mm_slli_epi32(_mm_cvtepu16_epi32(v), 10), il);
            __m128i kh = _mm_or_si128(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(v, 8)), 10), ih);
            b0 = _mm_min_epu32(b0, _mm_sub_epi32(kl, l4));
            b1 = _mm_min_epu32(b1, _mm_sub_epi32(kh, l4));
            il = _mm_add_epi32(il, _mm_set1_epi32(8));
            ih = _mm_add_epi32(ih, _mm_set1_epi32(8));
        }
        b0 = _mm_min_epu32(b0, b1);
        b0 = _mm_min_epu32(b0, _mm_shuffle_epi32(b0, 0x4e));
        b0 = _mm_min_epu32(b0, _mm_shuffle_epi32(b0, 0xb1));
        best = (uint32_t)_mm_cvtsi128_si32(b0);
    }
#endif
    for (; j < m; j++) {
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

#if NR5G_NEON
static inline void cx(int32x4_t *a, int32x4_t *b)
{
    int32x4_t t = vminq_s32(*a, *b);
    *b = vmaxq_s32(*a, *b);
    *a = t;
}

static inline int32x4_t rev4(int32x4_t v)
{
    v = vrev64q_s32(v);
    return vextq_s32(v, v, 2);
}

/* Two ascending 4-lane vectors -> ascending 8 in (*lo, *hi). */
static inline void merge44(int32x4_t x, int32x4_t y, int32x4_t *lo, int32x4_t *hi)
{
    int32x4_t yr = rev4(y);
    int32x4_t l = vminq_s32(x, yr), h = vmaxq_s32(x, yr);
    int64x2_t l6 = vreinterpretq_s64_s32(l), h6 = vreinterpretq_s64_s32(h);
    int32x4_t p = vreinterpretq_s32_s64(vzip1q_s64(l6, h6)), q = vreinterpretq_s32_s64(vzip2q_s64(l6, h6));
    int32x4_t mn = vminq_s32(p, q), mx = vmaxq_s32(p, q);
    int32x4_t p2 = vtrn1q_s32(mn, mx), q2 = vtrn2q_s32(mn, mx);
    int32x4_t a = vminq_s32(p2, q2), b = vmaxq_s32(p2, q2);
    *lo = vzip1q_s32(a, b);
    *hi = vzip2q_s32(a, b);
}

/* keep[j] = key[j] is among the L (4 or 8) smallest of 16 distinct keys:
 * sort columns, transpose, merge rows to two sorted 8s A and B; the L
 * smallest are min(A[i], B[L-1-i]) (bitonic split), the threshold their
 * maximum. */
static void keep8(const int32_t *cand, uint8_t *keep, int L)
{
    static const int32_t ix[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    int32x4_t k0 = vsliq_n_s32(vld1q_s32(ix), vld1q_s32(cand), 6);
    int32x4_t k1 = vsliq_n_s32(vld1q_s32(ix + 4), vld1q_s32(cand + 4), 6);
    int32x4_t k2 = vsliq_n_s32(vld1q_s32(ix + 8), vld1q_s32(cand + 8), 6);
    int32x4_t k3 = vsliq_n_s32(vld1q_s32(ix + 12), vld1q_s32(cand + 12), 6);
    int32x4_t v0 = k0, v1 = k1, v2 = k2, v3 = k3;
    cx(&v0, &v1);
    cx(&v2, &v3);
    cx(&v0, &v2);
    cx(&v1, &v3);
    cx(&v1, &v2);
    int32x4_t t0 = vtrn1q_s32(v0, v1), t1 = vtrn2q_s32(v0, v1), t2 = vtrn1q_s32(v2, v3), t3 = vtrn2q_s32(v2, v3);
#define TRN64(f, a, b) vreinterpretq_s32_s64(f(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
    int32x4_t r0 = TRN64(vtrn1q_s64, t0, t2), r1 = TRN64(vtrn1q_s64, t1, t3);
    int32x4_t r2 = TRN64(vtrn2q_s64, t0, t2), r3 = TRN64(vtrn2q_s64, t1, t3);
#undef TRN64
    int32x4_t alo, ahi, blo, bhi;
    merge44(r0, r1, &alo, &ahi);
    merge44(r2, r3, &blo, &bhi);
    int32x4_t m = L == 8 ? vmaxq_s32(vminq_s32(alo, rev4(bhi)), vminq_s32(ahi, rev4(blo)))
                         : vminq_s32(alo, rev4(blo));
    int32x4_t thr = vdupq_n_s32(vmaxvq_s32(m));
    uint16x8_t c01 = vcombine_u16(vmovn_u32(vcleq_s32(k0, thr)), vmovn_u32(vcleq_s32(k1, thr)));
    uint16x8_t c23 = vcombine_u16(vmovn_u32(vcleq_s32(k2, thr)), vmovn_u32(vcleq_s32(k3, thr)));
    vst1q_u8(keep, vandq_u8(vcombine_u8(vmovn_u16(c01), vmovn_u16(c23)), vdupq_n_u8(1)));
}
#elif NR5G_SSE
static inline void cx(__m128i *a, __m128i *b)
{
    __m128i t = _mm_min_epi32(*a, *b);
    *b = _mm_max_epi32(*a, *b);
    *a = t;
}

static inline void merge44(__m128i x, __m128i y, __m128i *lo, __m128i *hi)
{
    __m128i yr = _mm_shuffle_epi32(y, 0x1b);
    __m128i l = _mm_min_epi32(x, yr), h = _mm_max_epi32(x, yr);
    __m128i p = _mm_unpacklo_epi64(l, h), q = _mm_unpackhi_epi64(l, h);
    __m128i mn = _mm_min_epi32(p, q), mx = _mm_max_epi32(p, q);
    __m128i p2 = _mm_blend_epi16(mn, _mm_slli_si128(mx, 4), 0xcc);
    __m128i q2 = _mm_blend_epi16(_mm_srli_si128(mn, 4), mx, 0xcc);
    __m128i a = _mm_min_epi32(p2, q2), b = _mm_max_epi32(p2, q2);
    *lo = _mm_unpacklo_epi32(a, b);
    *hi = _mm_unpackhi_epi32(a, b);
}

static void keep8(const int32_t *cand, uint8_t *keep, int L)
{
#define KEY(j) _mm_or_si128(_mm_slli_epi32(_mm_loadu_si128((const __m128i *)(cand + j)), 6), \
                            _mm_setr_epi32(j, j + 1, j + 2, j + 3))
    __m128i k0 = KEY(0), k1 = KEY(4), k2 = KEY(8), k3 = KEY(12);
#undef KEY
    __m128i v0 = k0, v1 = k1, v2 = k2, v3 = k3;
    cx(&v0, &v1);
    cx(&v2, &v3);
    cx(&v0, &v2);
    cx(&v1, &v3);
    cx(&v1, &v2);
    __m128i t0 = _mm_unpacklo_epi32(v0, v1), t1 = _mm_unpackhi_epi32(v0, v1);
    __m128i t2 = _mm_unpacklo_epi32(v2, v3), t3 = _mm_unpackhi_epi32(v2, v3);
    __m128i r0 = _mm_unpacklo_epi64(t0, t2), r1 = _mm_unpackhi_epi64(t0, t2);
    __m128i r2 = _mm_unpacklo_epi64(t1, t3), r3 = _mm_unpackhi_epi64(t1, t3);
    __m128i alo, ahi, blo, bhi;
    merge44(r0, r1, &alo, &ahi);
    merge44(r2, r3, &blo, &bhi);
    __m128i m = L == 8 ? _mm_max_epi32(_mm_min_epi32(alo, _mm_shuffle_epi32(bhi, 0x1b)),
                                       _mm_min_epi32(ahi, _mm_shuffle_epi32(blo, 0x1b)))
                       : _mm_min_epi32(alo, _mm_shuffle_epi32(blo, 0x1b));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4e));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xb1));
    __m128i g = _mm_packs_epi16(_mm_packs_epi32(_mm_cmpgt_epi32(k0, m), _mm_cmpgt_epi32(k1, m)),
                                _mm_packs_epi32(_mm_cmpgt_epi32(k2, m), _mm_cmpgt_epi32(k3, m)));
    _mm_storeu_si128((__m128i *)keep, _mm_add_epi8(g, _mm_set1_epi8(1)));
}
#endif

/* keep[j] = 1 for the L smallest cand[0..nc-1], ties to the lower index.
 * Metrics are below 2^25 (at most N |LLR| <= 1024 * 32767), so value and
 * index pack into one distinct int32 key; 2^25 - 1 marks "never kept".
 * cand[nc..15] may be overwritten. */
static void select_keep(int32_t *cand, int nc, int L, uint8_t *keep)
{
    if (nc <= L) {
        for (int j = 0; j < nc; j++)
            keep[j] = 1;
        return;
    }
    if (L == 2) {                        /* nc is 3 or 4: ranks by compares */
        int32_t k[4];
        for (int j = 0; j < 4; j++)
            k[j] = j < nc ? cand[j] << 6 | j : INT32_MAX;
        int c01 = k[1] < k[0], c02 = k[2] < k[0], c03 = k[3] < k[0];
        int c12 = k[2] < k[1], c13 = k[3] < k[1], c23 = k[3] < k[2];
        keep[0] = c01 + c02 + c03 < 2;
        keep[1] = 1 - c01 + c12 + c13 < 2;
        keep[2] = 2 - c02 - c12 + c23 < 2;
        keep[3] = 3 - c03 - c13 - c23 < 2;
        return;
    }
#if NR5G_SIMD
    if (L == 8 || L == 4) {
        for (int j = nc; j < 16; j++)    /* cand has room for 2 * LMAX */
            cand[j] = (1 << 25) - 1;
        keep8(cand, keep, L);
        return;
    }
#endif
    int32_t tv[LMAX + 1];
    int top[LMAX + 1], nt = 0;
    for (int j = 0; j < nc; j++) {
        int32_t c = cand[j];
        if (nt == L && c >= tv[nt - 1])
            continue;
        int k = nt < L ? nt++ : nt - 1;
        while (k > 0 && tv[k - 1] > c) {
            top[k] = top[k - 1];
            tv[k] = tv[k - 1];
            k--;
        }
        top[k] = j;
        tv[k] = c;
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
static int branch(struct nr5g_polar_dec *d, int32_t *cand, int *path, uint8_t *uv)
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
    return d->ar[s] + ((size_t)d->row[p][s] << s);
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

/* Per-stage path loops, two paths per iteration so that an in-order core
 * can overlap their load-to-use chains. */
INLINE void f_paths(struct nr5g_polar_dec *d, int s, int h)
{
    const int na = d->nact;
    const int16_t *ib = d->ar[s];
    int16_t *ob = d->alpha[s - 1];
    int a = 0;
    for (; a + 2 <= na; a += 2) {
        int p = d->act[a], q = d->act[a + 1];
        const int16_t *sp = ib + ((size_t)d->row[p][s] << s), *sq = ib + ((size_t)d->row[q][s] << s);
        f_vec(sp, ob + (size_t)p * h, h);
        f_vec(sq, ob + (size_t)q * h, h);
        d->row[p][s - 1] = (uint8_t)p;
        d->row[q][s - 1] = (uint8_t)q;
    }
    if (a < na) {
        int p = d->act[a];
        f_vec(ib + ((size_t)d->row[p][s] << s), ob + (size_t)p * h, h);
        d->row[p][s - 1] = (uint8_t)p;
    }
}

INLINE void g_paths(struct nr5g_polar_dec *d, int s, int h)
{
    const int na = d->nact;
    const int16_t *ib = d->ar[s];
    const uint8_t *ub = d->bl[s];
    int16_t *ob = d->alpha[s - 1];
    int a = 0;
    for (; a + 2 <= na; a += 2) {
        int p = d->act[a], q = d->act[a + 1];
        const int16_t *sp = ib + ((size_t)d->row[p][s] << s), *sq = ib + ((size_t)d->row[q][s] << s);
        const uint8_t *up = ub + (size_t)d->row[p][16 + s] * h, *uq = ub + (size_t)d->row[q][16 + s] * h;
        g_vec(sp, up, ob + (size_t)p * h, h);
        g_vec(sq, uq, ob + (size_t)q * h, h);
        d->row[p][s - 1] = (uint8_t)p;
        d->row[q][s - 1] = (uint8_t)q;
    }
    if (a < na) {
        int p = d->act[a];
        g_vec(ib + ((size_t)d->row[p][s] << s), ub + (size_t)d->row[p][16 + s] * h, ob + (size_t)p * h, h);
        d->row[p][s - 1] = (uint8_t)p;
    }
}

/* Combine for path p; to the parent's left buffer or this stage's output. */
INLINE void c_path(struct nr5g_polar_dec *d, int s, int left, int p, int h)
{
    const uint8_t *l = d->bl[s] + (size_t)d->row[p][16 + s] * h;
    const uint8_t *r = d->out[s - 1] + (size_t)p * h;
    uint8_t *o;
    if (left) {
        d->row[p][17 + s] = (uint8_t)p;
        o = d->bl[s + 1] + (size_t)p * 2 * h;
    } else {
        o = d->out[s] + (size_t)p * 2 * h;
    }
    combine(l, r, o, h);
}

INLINE void c_paths(struct nr5g_polar_dec *d, int s, int left, int h)
{
    for (int a = 0; a < d->nact; a++)
        c_path(d, s, left, d->act[a], h);
}

static void op_f(struct nr5g_polar_dec *d, int s)
{
    switch (s) {
    case 1: f_paths(d, 1, 1); break;
    case 2: f_paths(d, 2, 2); break;
    case 3: f_paths(d, 3, 4); break;
    case 4: f_paths(d, 4, 8); break;
    default: f_paths(d, s, 1 << (s - 1)); break;
    }
}

static void op_g(struct nr5g_polar_dec *d, int s)
{
    switch (s) {
    case 1: g_paths(d, 1, 1); break;
    case 2: g_paths(d, 2, 2); break;
    case 3: g_paths(d, 3, 4); break;
    case 4: g_paths(d, 4, 8); break;
    default: g_paths(d, s, 1 << (s - 1)); break;
    }
}

static void op_c(struct nr5g_polar_dec *d, const struct op *o)
{
    int left = o->left;
    switch (o->s) {
    case 1: c_paths(d, 1, left, 1); break;
    case 2: c_paths(d, 2, left, 2); break;
    case 3: c_paths(d, 3, left, 4); break;
    case 4: c_paths(d, 4, left, 8); break;
    case 5: c_paths(d, 5, left, 16); break;
    default: c_paths(d, o->s, left, 1 << (o->s - 1)); break;
    }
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
        fill(node_out(d, o, p), 0, m);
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
        fill(node_out(d, o, p), uv[i], m);
        if (d->n_pc)
            d->y[p] = rot5(d->y[p], m) ^ uv[i];
    }
}

/* y after the bits u[from..m-1] of x G_m enter the PC register (preceded
 * by the frozen ones before them). */
static unsigned pc_update(unsigned y, const uint8_t *x, int m, int from)
{
    uint8_t u[NR5G_POLAR_NMAX];
    for (int j = 0; j < m; j++)
        u[j] = x[j];
    transform(u, m);
    y = rot5(y, from);
    for (int j = from; j < m; j++)
        y = rot5(y, 1) ^ u[j];
    return y;
}

/* Ascending (|al|, index) order of all m <= 4 positions. */
static void order_small(const int16_t *al, int m, uint8_t *idx, int32_t *dl)
{
    int32_t k[4];
    for (int j = 0; j < m; j++)
        k[j] = absv(al[j]) << 10 | j;
    if (m == 4) {                        /* ranks from 6 independent compares */
        int c01 = k[1] < k[0], c02 = k[2] < k[0], c03 = k[3] < k[0];
        int c12 = k[2] < k[1], c13 = k[3] < k[1], c23 = k[3] < k[2];
        int r0 = c01 + c02 + c03, r1 = 1 - c01 + c12 + c13;
        int r2 = 2 - c02 - c12 + c23, r3 = 3 - c03 - c13 - c23;
        idx[r0] = 0;
        idx[r1] = 1;
        idx[r2] = 2;
        idx[r3] = 3;
        dl[r0] = k[0] >> 10;
        dl[r1] = k[1] >> 10;
        dl[r2] = k[2] >> 10;
        dl[r3] = k[3] >> 10;
        return;
    }
#define CX(i, j) do { int32_t lo = k[i] < k[j] ? k[i] : k[j]; k[j] ^= k[i] ^ lo; k[i] = lo; } while (0)
    if (m == 2) {
        CX(0, 1);
    }
#undef CX
    for (int j = 0; j < m; j++) {
        idx[j] = (uint8_t)(k[j] & 1023);
        dl[j] = k[j] >> 10;
    }
}

/* Per-origin state of a rate-1 / SPC node: positions in ascending
 * reliability, found lazily (nf known so far). */
struct flipset {
    const int16_t *al[LMAX];
    int32_t last[LMAX];
    int nf[LMAX];
    uint8_t idx[LMAX][LMAX];
    int32_t dl[LMAX][LMAX];              /* |al[idx[t]]| */
};

/* Flip rounds t0..T-1 of a rate-1 (t0 = 0) or SPC (t0 = 1) node over
 * (origin, flip set, metric) triples, then the surviving paths' partial
 * sums. Flip set bit t stands for position idx[t]; an SPC flip also
 * toggles bit 0, the parity fix of the least reliable bit, whose metric
 * contribution sgn (+-|al[idx[0]]|) changes sign with it. */
static void flips(struct nr5g_polar_dec *d, const struct op *o, int t0, int T, struct flipset *fs,
                  const uint32_t *mask0, const int32_t *sgn0)
{
    const int s = o->s, m = 1 << s, na = d->nact, L = d->L;
    struct vpath { int32_t pm, sgn; uint32_t mask; int32_t o; } vb[2][LMAX + 1], *vp = vb[0];
    int nv = na, minnf = 99;
    int32_t maxpm = -1;
    for (int a = 0; a < na; a++) {
        vp[a] = (struct vpath){d->pm[d->act[a]], sgn0[a], mask0[a], a};
        maxpm = vp[a].pm > maxpm ? vp[a].pm : maxpm;
        minnf = fs->nf[a] < minnf ? fs->nf[a] : minnf;
    }
    for (int t = t0, cur = 0; t < T; t++) {
        /* With a full list a flip above every unflipped metric is rejected
         * for sure; a lower bound (the last position found) is enough to
         * skip finding its position, and a round without a possible flip
         * ends the node (later candidates are never smaller). */
        const int32_t lim = nv == L ? maxpm : INT32_MAX;
        int32_t cand[2 * LMAX];
        int live = 0;
        if (minnf > t) {                 /* all positions known */
            for (int v = 0; v < nv; v++) {
                int32_t c1 = vp[v].pm + vp[v].sgn + fs->dl[vp[v].o][t];
                cand[2 * v] = vp[v].pm;
                cand[2 * v + 1] = c1;
                live |= c1 <= lim;
            }
        } else {
            for (int v = 0; v < nv; v++) {
                int a = vp[v].o;
                int32_t base = vp[v].pm + vp[v].sgn, c1;
                cand[2 * v] = vp[v].pm;
                if (fs->nf[a] <= t) {
                    int32_t lb = fs->nf[a] ? fs->dl[a][fs->nf[a] - 1] : 0;
                    if (base + lb > lim) {
                        cand[2 * v + 1] = (1 << 25) - 1;
                        continue;
                    }
                    while (fs->nf[a] <= t) {
                        fs->idx[a][fs->nf[a]] = (uint8_t)next_least(fs->al[a], m, &fs->last[a]);
                        fs->dl[a][fs->nf[a]++] = fs->last[a] >> 10;
                    }
                }
                c1 = base + fs->dl[a][t];
                live |= c1 <= lim;
                cand[2 * v + 1] = c1;
            }
        }
        if (!live)
            break;
        uint8_t keep[2 * LMAX];
        select_keep(cand, 2 * nv, L, keep);
        struct vpath *v2 = vb[cur ^ 1];
        int n2 = 0, flipped = 0;
        const uint32_t fl = 1u << t | (t0 ? 1u : 0u);
        maxpm = -1;
        for (int v = 0; v < nv; v++) {
            if (keep[2 * v]) {
                v2[n2++] = vp[v];
                maxpm = vp[v].pm > maxpm ? vp[v].pm : maxpm;
            }
            if (keep[2 * v + 1]) {
                int32_t c1 = cand[2 * v + 1];
                v2[n2++] = (struct vpath){c1, -vp[v].sgn, vp[v].mask ^ fl, vp[v].o};
                maxpm = c1 > maxpm ? c1 : maxpm;
                flipped = 1;
            }
        }
        nv = n2;
        cur ^= 1;
        vp = v2;
        if (!flipped)
            break;                       /* no later round can accept a flip */
        if (minnf <= t + 1) {
            minnf = 99;
            for (int v = 0; v < nv; v++)
                minnf = fs->nf[vp[v].o] < minnf ? fs->nf[vp[v].o] : minnf;
        }
    }
    /* Materialize: survivors keep their id, extra copies are clones. */
    int used[LMAX] = {0}, ids[LMAX];
    for (int v = 0; v < nv; v++)
        used[vp[v].o]++;
    for (int a = 0; a < na; a++)
        if (!used[a])
            d->freeid[d->nfree++] = d->act[a];
    int first[LMAX] = {0};
    for (int v = 0; v < nv; v++) {
        int a = vp[v].o, p = d->act[a];
        ids[v] = first[a]++ ? clone_path(d, p) : p;
        d->pm[ids[v]] = vp[v].pm;
    }
    for (int v = 0; v < nv; v++) {
        int a = vp[v].o, p = ids[v];
        uint8_t *x = node_out(d, o, p);
        hard(fs->al[a], x, m);
        for (uint32_t mk = vp[v].mask; mk; mk &= mk - 1)
            x[fs->idx[a][__builtin_ctz(mk)]] ^= 1;
        if (d->n_pc)
            d->y[p] = (uint8_t)pc_update(d->y[p], x, m, t0);
    }
    memcpy(d->act, ids, sizeof(int) * nv);
    d->nact = nv;
}

/* All information: hard decisions, then flip the least reliable positions
 * one at a time (up to L-1), pruning after each. */
static void op_r1(struct nr5g_polar_dec *d, const struct op *o)
{
    const int s = o->s, m = 1 << s;
    int T = d->L - 1 < m ? d->L - 1 : m;
    struct flipset fs;
    uint32_t mask0[LMAX];
    int32_t sgn0[LMAX];
    for (int a = 0; a < d->nact; a++) {
        fs.al[a] = alpha_r(d, s, d->act[a]);
        fs.nf[a] = 0;
        fs.last[a] = -1;
        if (m <= 4 && T) {
            order_small(fs.al[a], m, fs.idx[a], fs.dl[a]);
            fs.nf[a] = m;
        }
        mask0[a] = 0;
        sgn0[a] = 0;
    }
    flips(d, o, 0, T, &fs, mask0, sgn0);
}

/* Single parity check (first bit frozen, rest information): even-parity
 * hard decision (least reliable bit flipped if needed), then flip that bit
 * together with the next least reliable ones, pruning after each. */
static void op_spc(struct nr5g_polar_dec *d, const struct op *o)
{
    const int s = o->s, m = 1 << s;
    int T = d->L < m ? d->L : m;
    struct flipset fs;
    uint32_t mask0[LMAX];
    int32_t sgn0[LMAX];
    for (int a = 0; a < d->nact; a++) {
        int p = d->act[a];
        const int16_t *al = fs.al[a] = alpha_r(d, s, p);
        int pa = parity(al, m);
        if (m <= 4 && T > 1) {
            order_small(al, m, fs.idx[a], fs.dl[a]);
            fs.nf[a] = m;
        } else {
            fs.last[a] = -1;
            fs.idx[a][0] = (uint8_t)next_least(al, m, &fs.last[a]);
            fs.dl[a][0] = fs.last[a] >> 10;
            fs.nf[a] = 1;
        }
        int32_t a0 = fs.dl[a][0];
        if (pa)
            d->pm[p] += a0;
        mask0[a] = (uint32_t)pa;
        sgn0[a] = pa ? -a0 : a0;
    }
    flips(d, o, 1, T, &fs, mask0, sgn0);
}

/* ---- L = 1: plain fast-SSC, one path in buffer 0, no metric ---- */

#define SC_HALF(T, s) case T * 8 + s
static void decode_sc(struct nr5g_polar_dec *d)
{
    unsigned y = 0;
    const int n_pc = d->n_pc;
    const struct sc_op *c = d->sc, *end = c + d->nops;
    for (; c < end; c++) {
        const int m = c->m;
        switch (c->code) {
        SC_HALF(OP_F, 1): f_vec(c->a, c->ao, 1); break;
        SC_HALF(OP_F, 2): f_vec(c->a, c->ao, 2); break;
        SC_HALF(OP_F, 3): f_vec(c->a, c->ao, 4); break;
        SC_HALF(OP_F, 4): f_vec(c->a, c->ao, 8); break;
        SC_HALF(OP_F, 0): f_vec(c->a, c->ao, m); break;
        SC_HALF(OP_G, 1): g_vec(c->a, c->u, c->ao, 1); break;
        SC_HALF(OP_G, 2): g_vec(c->a, c->u, c->ao, 2); break;
        SC_HALF(OP_G, 3): g_vec(c->a, c->u, c->ao, 4); break;
        SC_HALF(OP_G, 4): g_vec(c->a, c->u, c->ao, 8); break;
        SC_HALF(OP_G, 0): g_vec(c->a, c->u, c->ao, m); break;
        SC_HALF(OP_G0, 1):
        SC_HALF(OP_G0, 2):
        SC_HALF(OP_G0, 3):
        SC_HALF(OP_G0, 4):
        SC_HALF(OP_G0, 0): g0_vec(c->a, c->ao, m); break;
        SC_HALF(OP_C, 1): combine(c->u, (const uint8_t *)c->a, c->x, 1); break;
        SC_HALF(OP_C, 2): combine(c->u, (const uint8_t *)c->a, c->x, 2); break;
        SC_HALF(OP_C, 3): combine(c->u, (const uint8_t *)c->a, c->x, 4); break;
        SC_HALF(OP_C, 4): combine(c->u, (const uint8_t *)c->a, c->x, 8); break;
        SC_HALF(OP_C, 0): combine(c->u, (const uint8_t *)c->a, c->x, m); break;
        case OP_R0 * 8:
            fill(c->x, 0, m);
            if (n_pc)
                y = rot5(y, m);
            break;
        case OP_REP * 8: {
            uint8_t u = sum_s(c->a, m) < 0;  /* metric neg > pos */
            fill(c->x, u, m);
            if (n_pc)
                y = rot5(y, m) ^ u;
            break;
        }
        case OP_R1 * 8:
            hard(c->a, c->x, m);
            if (n_pc)
                y = pc_update(y, c->x, m, 0);
            break;
        case OP_SPC * 8:
            hard(c->a, c->x, m);
            if (parity(c->a, m)) {
                int32_t last = -1;
                c->x[next_least(c->a, m, &last)] ^= 1;
            }
            if (n_pc)
                y = pc_update(y, c->x, m, 1);
            break;
        default:                         /* parity-check / frozen leaf */
            y = rot5(y, 1);
            c->x[0] = c->kind == 2 ? y & 1 : 0;
            break;
        }
    }
}
#undef SC_HALF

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

#if NR5G_NEON
INLINE void encode_chains(uint8_t *u, int q)
{
    for (int j = 0; j < 4; j++) {
        uint8x16_t x[16];
        for (int k = 0; k < q; k++)
            x[k] = vld1q_u8(u + 16 * (j + 4 * k));
#pragma GCC unroll 4
        for (int len = 1; len < q; len <<= 1)
#pragma GCC unroll 8
            for (int b = 0; b < q; b += 2 * len)
#pragma GCC unroll 8
                for (int k = b; k < b + len; k++)
                    x[k] = veorq_u8(x[k], x[k + len]);
        for (int k = 0; k < q; k++)
            vst1q_u8(u + 16 * (j + 4 * k), x[k]);
    }
}
#endif

/* u = x G_N (N >= 32, a power of two), bytes holding 0/1: butterflies of
 * 1, 2 and 4 bytes as shifts within 64-bit lanes, then whole lanes and
 * vectors. */
static void encode_bytes(uint8_t *u, int N)
{
#if NR5G_NEON
    /* Pass 1: 64-byte groups (within-vector stages, then vectors 1, 2
     * apart). Pass 2: the stages 4 vectors apart and more, on the vectors
     * j, j + 4, j + 8, ... held in registers. */
    const int nv = N / 16;
    const uint64x2_t m1 = vdupq_n_u64(0x00ff00ff00ff00ffull), m2 = vdupq_n_u64(0x0000ffff0000ffffull);
    const uint64x2_t m4 = vdupq_n_u64(0x00000000ffffffffull);
    for (int i = 0; i < nv; i += 2) {
        uint64x2_t x[4];
        int g = nv - i >= 4 ? 4 : 2;
        for (int k = 0; k < g; k++) {
            uint64x2_t v = vreinterpretq_u64_u8(vld1q_u8(u + 16 * (i + k)));
            v = veorq_u64(v, vandq_u64(vshrq_n_u64(v, 8), m1));
            v = veorq_u64(v, vandq_u64(vshrq_n_u64(v, 16), m2));
            v = veorq_u64(v, vandq_u64(vshrq_n_u64(v, 32), m4));
            x[k] = veorq_u64(v, vextq_u64(v, vdupq_n_u64(0), 1));
        }
        x[0] = veorq_u64(x[0], x[1]);
        if (g == 4) {
            x[2] = veorq_u64(x[2], x[3]);
            x[0] = veorq_u64(x[0], x[2]);
            x[1] = veorq_u64(x[1], x[3]);
        }
        for (int k = 0; k < g; k++)
            vst1q_u8(u + 16 * (i + k), vreinterpretq_u8_u64(x[k]));
        i += g - 2;
    }
    switch (nv) {                        /* 2..16 vectors per chain */
    case 8: encode_chains(u, 2); break;
    case 16: encode_chains(u, 4); break;
    case 32: encode_chains(u, 8); break;
    case 64: encode_chains(u, 16); break;
    }
#elif NR5G_SSE
    const int nv = N / 16;
    __m128i w[NR5G_POLAR_NMAX / 16];
    const __m128i m1 = _mm_set1_epi64x(0x00ff00ff00ff00ffll), m2 = _mm_set1_epi64x(0x0000ffff0000ffffll);
    const __m128i m4 = _mm_set1_epi64x(0x00000000ffffffffll);
    for (int i = 0; i < nv; i++) {
        __m128i x = _mm_loadu_si128((const __m128i *)(u + 16 * i));
        x = _mm_xor_si128(x, _mm_and_si128(_mm_srli_epi64(x, 8), m1));
        x = _mm_xor_si128(x, _mm_and_si128(_mm_srli_epi64(x, 16), m2));
        x = _mm_xor_si128(x, _mm_and_si128(_mm_srli_epi64(x, 32), m4));
        w[i] = _mm_xor_si128(x, _mm_srli_si128(x, 8));
    }
    for (int len = 1; len < nv; len <<= 1)
        for (int b = 0; b < nv; b += 2 * len)
            for (int j = b; j < b + len; j++)
                w[j] = _mm_xor_si128(w[j], w[j + len]);
    for (int i = 0; i < nv; i++)
        _mm_storeu_si128((__m128i *)(u + 16 * i), w[i]);
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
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
    d->n = p->n;
    memcpy(d->ar, d->alpha, sizeof d->ar);
    d->ar[p->n] = llr;
    d->row[0][p->n] = 0;
    d->n_pc = p->n_pc;
    d->nfree = 0;
    for (int i = d->L - 1; i > 0; i--)
        d->freeid[d->nfree++] = i;
    d->act[0] = 0;
    d->nact = 1;
    d->pm[0] = 0;
    d->y[0] = 0;
    if (d->L == 1) {
        memset(d->row[0], 0, sizeof d->row[0]);
        memcpy(d->alpha[p->n], llr, sizeof(int16_t) * p->N);
        decode_sc(d);
    }
    for (int i = 0; d->L > 1 && i < d->nops; i++) {
        const struct op *o = &d->ops[i];
        switch (o->type) {
        case OP_F: op_f(d, o->s); break;
        case OP_G: op_g(d, o->s); break;
        case OP_C: op_c(d, o); break;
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
            c_path(d, d->spine[k].s, 0, q, 1 << (d->spine[k].s - 1));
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
