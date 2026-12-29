/* Selection: top-k, nth_element, partial sort, medians, streaming top-k,
 * SCL L-best. */
#include "internal.h"
#include <math.h>
#include <stdlib.h>

/* ---- top-k ----
 * Candidates are kept as int64 (rank key << 32 | index), where the rank
 * key is the key mapped so that "best" is "smallest" (desc: NOT). Equal
 * keys then order by index, which gives the first-occurrence tie rule.
 * After the first `cap` elements the k-th best key is a threshold; a
 * vector scan skips everything not strictly better (an element equal to
 * the threshold has a higher index than the k-th best, so it loses). */

static int64_t pack(int32_t rk, size_t i) { return (int64_t)((uint64_t)(int64_t)rk << 32 | (uint32_t)i); }

struct cand {
    int64_t *p;
    size_t cnt, cap, k;
};

/* Reduce to the k best; returns the k-th best rank key. */
static int32_t reduce(const struct dsp_kern *K, struct cand *c)
{
    if (c->cnt > c->k) {
        K->nth64(c->p, c->cnt, c->k - 1);
        c->cnt = c->k;
    }
    int64_t mx = c->p[0];
    for (size_t i = 1; i < c->cnt; i++)
        mx = c->p[i] > mx ? c->p[i] : mx;
    return (int32_t)(mx >> 32);
}

/* kind: 0 int32, 1 uint32, 2 float, 3 int16 */
static inline int32_t rank_of(const void *x, size_t i, int kind, int desc)
{
    int32_t v;
    switch (kind) {
    case 0: v = ((const int32_t *)x)[i]; break;
    case 1: v = (int32_t)(((const uint32_t *)x)[i] ^ 0x80000000u); break;
    case 2: { int32_t b; memcpy(&b, (const float *)x + i, 4); v = dsp_f2k(b); break; }
    default: v = ((const int16_t *)x)[i]; break;
    }
    return desc ? ~v : v;
}

/* Finds the next position >= pos that may beat the threshold rank key t. */
static size_t next_cand(const struct dsp_kern *K, const void *x, size_t n, size_t pos, int32_t t, int kind, int desc)
{
    int32_t thr = desc ? ~t : t;           /* threshold in the signed key domain */
    switch (kind) {
    case 0:
        return pos + K->scan32((const int32_t *)x + pos, n - pos, thr, desc);
    case 3:
        if (thr > INT16_MAX)
            return desc ? n : pos;
        if (thr < INT16_MIN)
            return desc ? pos : n;
        return pos + K->scan16((const int16_t *)x + pos, n - pos, (int16_t)thr, desc);
    case 2: {
        int32_t b = dsp_f2k(thr);           /* back to float bits */
        float f;
        memcpy(&f, &b, 4);
        return pos + K->scanflt((const float *)x + pos, n - pos, f, desc);
    }
    default:
        return pos;                         /* uint32: exact check per element */
    }
}

/* Next 32-key block at or after pos with possible candidates; returns its
 * start (or n) and the candidate mask. */
static size_t next_block(const struct dsp_kern *K, const void *x, size_t n, size_t pos, int32_t t, int kind,
                         int desc, uint32_t *m)
{
    int32_t thr = desc ? ~t : t;
    switch (kind) {
    case 0:
        return pos + K->scanm32((const int32_t *)x + pos, n - pos, thr, desc, m);
    case 3:
        if (desc ? thr < INT16_MIN : thr > INT16_MAX)
            break;                          /* every key passes */
        if (desc ? thr > INT16_MAX : thr < INT16_MIN)
            return n;
        return pos + K->scanm16((const int16_t *)x + pos, n - pos, (int16_t)thr, desc, m);
    case 2: {
        int32_t b = dsp_f2k(thr);
        float f;
        memcpy(&f, &b, 4);
        return pos + K->scanmf((const float *)x + pos, n - pos, f, desc, m);
    }
    default:
        break;
    }
    size_t c = n - pos < 32 ? n - pos : 32;  /* no filter: examine all */
    *m = c == 32 ? 0xffffffffu : (1u << c) - 1;
    return pos;
}

static size_t topk(const void *x, size_t n, size_t k, int kind, unsigned flags, void *val, size_t vb, uint32_t *idx)
{
    if (k > n)
        k = n;
    if (k == 0)
        return 0;
    int desc = flags & DSP_SORT_DESC;
    const struct dsp_kern *K = dsp_kern_get();
    if (k <= 64) {
        /* small k: the k best stay sorted; a candidate (rare once the
         * threshold settles: about k ln(n/k) on random data) is inserted */
        int64_t b[64];
        for (size_t i = 0; i < k; i++)
            b[i] = pack(rank_of(x, i, kind, desc), i);
        K->sort64(b, k);
        size_t pos = k;
        int32_t t = (int32_t)(b[k - 1] >> 32);
        uint32_t m;
        while (pos < n && (pos = next_block(K, x, n, pos, t, kind, desc, &m)) < n) {
            while (m) {
                size_t e = pos + (unsigned)__builtin_ctz(m);
                m &= m - 1;
                int32_t r = rank_of(x, e, kind, desc);
                if (r < t) {
                    int64_t v = pack(r, e);
                    size_t j = k - 1;
                    while (j > 0 && b[j - 1] > v) {
                        b[j] = b[j - 1];
                        j--;
                    }
                    b[j] = v;
                    t = (int32_t)(b[k - 1] >> 32);
                }
            }
            pos += 32;
        }
        for (size_t j = 0; j < k; j++) {
            size_t i = (uint32_t)b[j];
            if (idx)
                idx[j] = (uint32_t)i;
            if (val)
                memcpy((char *)val + j * vb, (const char *)x + i * vb, vb);
        }
        return k;
    }
    size_t cap = 2 * k;
    if (cap > n)
        cap = n;
    int64_t *p, *own = NULL;
    {
        own = malloc(cap * sizeof *p);
        if (!own)
            return 0;                        /* k > 64 needs memory */
        p = own;
    }
    struct cand c = {p, 0, cap, k};
    size_t pos = 0;
    for (; pos < cap; pos++)
        p[pos] = pack(rank_of(x, pos, kind, desc), pos);
    c.cnt = cap;
    if (pos < n) {
        int32_t t = reduce(K, &c);
        while ((pos = next_cand(K, x, n, pos, t, kind, desc)) < n) {
            int32_t r = rank_of(x, pos, kind, desc);
            if (r < t) {
                p[c.cnt++] = pack(r, pos);
                if (c.cnt == c.cap)
                    t = reduce(K, &c);
            }
            pos++;
        }
    }
    if (c.cnt > k)
        K->nth64(p, c.cnt, k - 1);
    K->sort64(p, k);
    for (size_t j = 0; j < k; j++) {
        size_t i = (uint32_t)p[j];
        if (idx)
            idx[j] = (uint32_t)i;
        if (val)
            memcpy((char *)val + j * vb, (const char *)x + i * vb, vb);
    }
    free(own);
    return k;
}

size_t dsp_sort_topk_i16(const int16_t *x, size_t n, size_t k, unsigned flags, int16_t *val, uint32_t *idx)
{ return topk(x, n, k, 3, flags, val, 2, idx); }
size_t dsp_sort_topk_i32(const int32_t *x, size_t n, size_t k, unsigned flags, int32_t *val, uint32_t *idx)
{ return topk(x, n, k, 0, flags, val, 4, idx); }
size_t dsp_sort_topk_u32(const uint32_t *x, size_t n, size_t k, unsigned flags, uint32_t *val, uint32_t *idx)
{ return topk(x, n, k, 1, flags, val, 4, idx); }
size_t dsp_sort_topk_f32(const float *x, size_t n, size_t k, unsigned flags, float *val, uint32_t *idx)
{ return topk(x, n, k, 2, flags, val, 4, idx); }

/* ---- nth_element, partial sort ---- */
int32_t dsp_sort_nth_i32(int32_t *a, size_t n, size_t k, unsigned flags)
{
    int desc = flags & DSP_SORT_DESC;
    dsp_xform32(a, n, 0, desc, 0);
    dsp_kern_get()->nth32(a, n, k);
    dsp_xform32(a, n, 0, desc, 1);
    return a[k];
}

float dsp_sort_nth_f32(float *a, size_t n, size_t k, unsigned flags)
{
    int desc = flags & DSP_SORT_DESC;
    dsp_xform32((int32_t *)(void *)a, n, 2, desc, 0);
    dsp_kern_get()->nth32((int32_t *)(void *)a, n, k);
    dsp_xform32((int32_t *)(void *)a, n, 2, desc, 1);
    return a[k];
}

int64_t dsp_sort_nth_i64(int64_t *a, size_t n, size_t k, unsigned flags)
{
    int desc = flags & DSP_SORT_DESC;
    dsp_xform64(a, n, 0, desc, 0);
    dsp_kern_get()->nth64(a, n, k);
    dsp_xform64(a, n, 0, desc, 1);
    return a[k];
}

static void partial32(int32_t *a, size_t n, size_t k, int kind, unsigned flags)
{
    if (k == 0 || n < 2)
        return;
    int desc = flags & DSP_SORT_DESC;
    const struct dsp_kern *K = dsp_kern_get();
    dsp_xform32(a, n, kind, desc, 0);
    if (k < n)
        K->nth32(a, n, k);
    else
        k = n;
    K->sort32(a, k);
    dsp_xform32(a, n, kind, desc, 1);
}

void dsp_sort_partial_i32(int32_t *a, size_t n, size_t k, unsigned flags) { partial32(a, n, k, 0, flags); }
void dsp_sort_partial_f32(float *a, size_t n, size_t k, unsigned flags) { partial32((int32_t *)(void *)a, n, k, 2, flags); }

/* ---- medians and quantiles ---- */
static int32_t *copy_keys(const void *x, size_t n, int kind, void *tmp, void **own)
{
    int32_t *b = dsp_tmp_get(tmp, n * 4, own);
    if (!b)
        return NULL;
    if (kind == 3)
        for (size_t i = 0; i < n; i++)
            b[i] = ((const int16_t *)x)[i];
    else
        memcpy(b, x, n * 4);
    if (kind == 2)
        dsp_xform32(b, n, 2, 0, 0);
    return b;
}

/* order statistics lo and lo+1 (if hi) of the copied keys */
static int stats(const void *x, size_t n, int kind, size_t lo, int hi, void *tmp, int32_t *s0, int32_t *s1)
{
    void *own;
    int32_t *b = copy_keys(x, n, kind, tmp, &own);
    if (!b)
        return 0;
    dsp_kern_get()->nth32(b, n, lo);
    *s0 = b[lo];
    if (hi && lo + 1 < n) {
        int32_t m = b[lo + 1];
        for (size_t i = lo + 2; i < n; i++)
            m = b[i] < m ? b[i] : m;
        *s1 = m;
    } else {
        *s1 = *s0;
    }
    dsp_tmp_put(own);
    return 1;
}

static float k2f(int32_t k)
{
    int32_t b = dsp_f2k(k);
    float f;
    memcpy(&f, &b, 4);
    return f;
}

int16_t dsp_sort_median_i16(const int16_t *x, size_t n, void *tmp)
{
    int32_t a = 0, b;
    if (n == 0 || !stats(x, n, 3, (n - 1) / 2, 0, tmp, &a, &b))
        return 0;
    return (int16_t)a;
}

int32_t dsp_sort_median_i32(const int32_t *x, size_t n, void *tmp)
{
    int32_t a = 0, b;
    if (n == 0 || !stats(x, n, 0, (n - 1) / 2, 0, tmp, &a, &b))
        return 0;
    return a;
}

float dsp_sort_median_f32(const float *x, size_t n, void *tmp)
{
    int32_t a, b;
    if (n == 0 || !stats(x, n, 2, (n - 1) / 2, !(n & 1), tmp, &a, &b))
        return 0.0f;
    if (n & 1)
        return k2f(a);
    return (float)(((double)k2f(a) + (double)k2f(b)) * 0.5);
}

float dsp_sort_quantile_f32(const float *x, size_t n, float q, void *tmp)
{
    if (n == 0)
        return 0.0f;
    q = q < 0 ? 0 : q > 1 ? 1 : q;
    double pos = (double)q * (double)(n - 1);
    size_t lo = (size_t)pos;
    if (lo >= n - 1)
        lo = n - 1;
    double fr = pos - (double)lo;
    int32_t a, b;
    if (!stats(x, n, 2, lo, fr > 0, tmp, &a, &b))
        return 0.0f;
    double va = k2f(a);
    if (!(fr > 0))
        return (float)va;
    double vb = k2f(b);
    /* Both weights are positive. Avoid inf - inf in the difference or
     * cancellation with -inf in the sum. Opposite infinities still give NaN. */
    if (isinf(va))
        return (float)(va + vb);
    return (float)(va + fr * (vb - va));
}

/* ---- streaming top-k ----
 * Buffer entries keep (rank key, global index) in global-index order, so a
 * packed (rank key, buffer position) int64 breaks ties correctly; after a
 * reduction the survivors are compacted in their original order. */
struct dsp_sort_stream {
    size_t k, cap, cnt;
    uint64_t seen;
    int desc, kind, has_thr;
    int32_t thr;              /* rank key of the k-th best */
    int32_t *key;
    uint64_t *idx;
    int64_t *p;
    uint32_t *sel;
};

static size_t stream_cap(size_t k) { return 2 * k < 256 ? 256 : 2 * k; }

size_t dsp_sort_stream_bytes(size_t k)
{
    size_t c = stream_cap(k);
    return sizeof(struct dsp_sort_stream) + 16 + c * (4 + 8 + 8 + 4);
}

dsp_sort_stream *dsp_sort_stream_init(void *mem, size_t k, unsigned flags)
{
    struct dsp_sort_stream *s = mem;
    if (!s || k == 0)
        return NULL;
    s->k = k;
    s->cap = stream_cap(k);
    s->desc = flags & DSP_SORT_DESC;
    char *q = (char *)mem + ((sizeof *s + 15) & ~(size_t)15);
    s->p = (int64_t *)(void *)q;
    s->idx = (uint64_t *)(void *)(q + 8 * s->cap);
    s->key = (int32_t *)(void *)(q + 16 * s->cap);
    s->sel = (uint32_t *)(void *)(q + 20 * s->cap);
    dsp_sort_stream_reset(s);
    return s;
}

void dsp_sort_stream_reset(dsp_sort_stream *s)
{
    s->cnt = 0;
    s->seen = 0;
    s->has_thr = 0;
    s->kind = -1;
}

static void stream_reduce(struct dsp_sort_stream *s)
{
    const struct dsp_kern *K = dsp_kern_get();
    size_t n = s->cnt, k = s->k;
    if (n <= k) {
        s->has_thr = 0;
        return;
    }
    for (size_t j = 0; j < n; j++)
        s->p[j] = pack(s->key[j], j);
    K->nth64(s->p, n, k - 1);
    int64_t mx = s->p[0];
    for (size_t j = 0; j < k; j++) {
        s->sel[j] = (uint32_t)s->p[j];
        mx = s->p[j] > mx ? s->p[j] : mx;
    }
    K->sort32((int32_t *)s->sel, k);      /* positions < 2^31 */
    for (size_t j = 0; j < k; j++) {
        s->key[j] = s->key[s->sel[j]];
        s->idx[j] = s->idx[s->sel[j]];
    }
    s->cnt = k;
    s->thr = (int32_t)(mx >> 32);
    s->has_thr = 1;
}

static void stream_push(struct dsp_sort_stream *s, const void *x, size_t n, int kind)
{
    const struct dsp_kern *K = dsp_kern_get();
    int desc = s->desc;
    size_t pos = 0;
    while (pos < n) {
        if (!s->has_thr) {
            int32_t r = rank_of(x, pos, kind, desc);
            s->key[s->cnt] = r;
            s->idx[s->cnt++] = s->seen + pos;
            pos++;
            if (s->cnt == s->cap)
                stream_reduce(s);
            continue;
        }
        uint32_t m;
        pos = next_block(K, x, n, pos, s->thr, kind, desc, &m);
        if (pos >= n)
            break;
        size_t end = pos + 32;
        while (m && s->has_thr) {
            size_t e = pos + (unsigned)__builtin_ctz(m);
            m &= m - 1;
            int32_t r = rank_of(x, e, kind, desc);
            if (r < s->thr) {
                s->key[s->cnt] = r;
                s->idx[s->cnt++] = s->seen + e;
                if (s->cnt == s->cap)
                    stream_reduce(s);
            }
        }
        pos = end;
    }
    s->seen += n;
}

void dsp_sort_stream_push_i16(dsp_sort_stream *s, const int16_t *x, size_t n) { stream_push(s, x, n, 3); }
void dsp_sort_stream_push_i32(dsp_sort_stream *s, const int32_t *x, size_t n) { stream_push(s, x, n, 0); }
void dsp_sort_stream_push_f32(dsp_sort_stream *s, const float *x, size_t n) { stream_push(s, x, n, 2); }

static size_t stream_get(dsp_sort_stream *s, void *val, int isf, uint64_t *idx)
{
    if (s->cnt > s->k)
        stream_reduce(s);
    size_t n = s->cnt;
    for (size_t j = 0; j < n; j++)
        s->p[j] = pack(s->key[j], j);
    dsp_kern_get()->sort64(s->p, n);
    for (size_t j = 0; j < n; j++) {
        uint32_t q = (uint32_t)s->p[j];
        int32_t r = s->key[q];
        int32_t v = s->desc ? ~r : r;
        if (idx)
            idx[j] = s->idx[q];
        if (val) {
            if (isf) {
                int32_t b = dsp_f2k(v);
                memcpy((float *)val + j, &b, 4);
            } else {
                ((int32_t *)val)[j] = v;
            }
        }
    }
    return n;
}

size_t dsp_sort_stream_get_i32(dsp_sort_stream *s, int32_t *val, uint64_t *idx) { return stream_get(s, val, 0, idx); }
size_t dsp_sort_stream_get_f32(dsp_sort_stream *s, float *val, uint64_t *idx) { return stream_get(s, val, 1, idx); }

/* ---- SCL ---- */
unsigned dsp_sort_lbest_i32(const int32_t *metric, unsigned n, unsigned L, uint8_t *keep, uint8_t *order)
{
    return dsp_kern_get()->lbest(metric, n, L, keep, order);
}
