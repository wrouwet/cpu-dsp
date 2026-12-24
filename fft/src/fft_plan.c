/* Plan creation, twiddle tables and the execute entry points. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "fft_internal.h"

static int ilog2(int n) { int l = 0; while ((1 << l) < n) l++; return l; }
static int is_pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

/* n = 2^a 3^b 5^c with a >= 2? Returns a, or -1. */
static int smooth(int n, int *e3, int *e5)
{
    int a = 0, b = 0, c = 0;
    if (n <= 0) return -1;
    while (n % 2 == 0) { n /= 2; a++; }
    while (n % 3 == 0) { n /= 3; b++; }
    while (n % 5 == 0) { n /= 5; c++; }
    if (n != 1) return -1;
    if (e3) *e3 = b;
    if (e5) *e5 = c;
    return a;
}

int dsp_fft_supported(int n, dsp_fft_type type)
{
    switch (type) {
    case DSP_FFT_CF32:
    case DSP_FFT_CS16:
        return n >= 12 && n <= 8192 && smooth(n, NULL, NULL) >= 2 && (n != 8);
    case DSP_FFT_RF32:
    case DSP_FFT_RS16:
        return is_pow2(n) && n >= 32 && n <= 8192;
    }
    return 0;
}

/* Radices: a radix-4 first pass, then 4s, 3s, 5s and the largest radix
 * last (the last pass has no twiddles). */
static int factor(int n, int *r, int prefer8)
{
    int e3 = 0, e5 = 0, e2 = smooth(n, &e3, &e5), k = 0;
    r[k++] = 4;
    e2 -= 2;
    int last = 0;
    if (prefer8) {          /* fewer passes: radix 8 wherever possible */
        for (; e2 >= 3; e2 -= 3) r[k++] = 8;
        if (e2) r[k++] = e2 == 2 ? 4 : 2;
        e2 = 0;
    }
    if (e2 & 1) { last = e2 >= 3 ? 8 : 2; e2 -= last == 8 ? 3 : 1; }
    for (; e2 > 0; e2 -= 2) r[k++] = 4;
    for (; e3 > 0; e3--) r[k++] = 3;
    for (; e5 > 0; e5--) r[k++] = 5;
    if (last) r[k++] = last;
    /* move the largest radix after the first pass to the end */
    int big = 1;
    for (int i = 2; i < k; i++)
        if (r[i] > r[big]) big = i;
    if (k > 2) { int t = r[big]; memmove(r + big, r + big + 1, (k - 1 - big) * sizeof *r); r[k - 1] = t; }
    return k;
}

/* exp(-2 pi i num / den), accurately for large num. */
static void w(long num, long den, double *c, double *s)
{
    num %= den;
    if (num < 0) num += den;
    double a = 2.0 * M_PI * (double)num / (double)den;
    /* fold into [0, pi/4] for accuracy */
    long n8 = 8 * num;
    if (n8 == den) { *c = M_SQRT1_2; *s = -M_SQRT1_2; return; }
    *c = cos(a);
    *s = -sin(a);
    if (4 * num == den) { *c = 0; *s = -1; }
    else if (2 * num == den) { *c = -1; *s = 0; }
    else if (4 * num == 3 * den) { *c = 0; *s = 1; }
    else if (num == 0) { *c = 1; *s = 0; }
}

static int16_t q15(double x)
{
    long v = lround(x * 32768.0);
    if (v > 32767) v = 32767;
    if (v < -32768) v = -32768;
    return (int16_t)v;
}

/* Bump allocator over one block. */
struct arena { char *base; size_t off, size; };
static void *take(struct arena *a, size_t bytes)
{
    size_t o = (a->off + 63) & ~(size_t)63;
    a->off = o + bytes;
    return a->base ? a->base + o : NULL;
}

/* Builds the tables; with a->base == NULL only sizes them. */
static void build(dsp_fft_plan *p, struct arena *a)
{
    int nc = p->nc;
    for (int k = 0; k < p->ns; k++) {
        struct fft_stage *st = &p->st[k];
        int r = st->r, m = st->m, nk = r * m;
        if (p->engine == ENG_SCALAR) {
            float *t = take(a, sizeof(float) * 2 * (r - 1) * m);
            if (t)
                for (int q = 0; q < m; q++)
                    for (int j = 1; j < r; j++) {
                        double c, s;
                        w((long)q * j, nk, &c, &s);
                        t[2 * (q * (r - 1) + j - 1)] = (float)c;
                        t[2 * (q * (r - 1) + j - 1) + 1] = (float)s;
                    }
            st->tw = t;
        } else if (p->engine == ENG_F32) {
            if (k == 0) {          /* vectors over p: w1r[m] w1i[m] w2r[m] ... */
                float *t = take(a, sizeof(float) * 2 * (r - 1) * m);
                if (t)
                    for (int q = 0; q < m; q++)
                        for (int j = 1; j < r; j++) {
                            double c, s;
                            w((long)q * j, nk, &c, &s);
                            t[(2 * (j - 1)) * m + q] = (float)c;
                            t[(2 * (j - 1) + 1) * m + q] = (float)s;
                        }
                st->tw = t;
            } else if (k < p->ns - 1) { /* per p: (wr, wi) j = 1..r-1, padded to 4 */
                int str = (2 * (r - 1) + 3) & ~3;
                float *t = take(a, sizeof(float) * str * m);
                if (t)
                    for (int q = 0; q < m; q++) {
                        memset(t + q * str, 0, sizeof(float) * str);
                        for (int j = 1; j < r; j++) {
                            double c, s;
                            w((long)q * j, nk, &c, &s);
                            t[q * str + 2 * (j - 1)] = (float)c;
                            t[q * str + 2 * (j - 1) + 1] = (float)s;
                        }
                    }
                st->tw = t;
            }
        } else {                   /* ENG_S16 */
            if (k == 0) {
                int16_t *t = take(a, sizeof(int16_t) * 2 * (r - 1) * m);
                if (t)
                    for (int q = 0; q < m; q++)
                        for (int j = 1; j < r; j++) {
                            double c, s;
                            w((long)q * j, nk, &c, &s);
                            t[(2 * (j - 1)) * m + q] = q15(c);
                            t[(2 * (j - 1) + 1) * m + q] = q15(s);
                        }
                st->tw16 = t;
            } else if (st->s == 4 && k < p->ns - 1) {
                /* pairs (p, p+1): 2(r-1) vectors of 8, lanes 0-3 for p, 4-7 for p+1 */
                int16_t *t = take(a, sizeof(int16_t) * 2 * (r - 1) * 4 * m);
                if (t)
                    for (int q = 0; q < m; q += 2)
                        for (int j = 1; j < r; j++)
                            for (int h = 0; h < 2; h++) {
                                double c, s;
                                w((long)(q + h) * j, nk, &c, &s);
                                int16_t *v = t + (q / 2) * 16 * (r - 1) + 16 * (j - 1);
                                for (int l = 0; l < 4; l++) {
                                    v[4 * h + l] = q15(c);
                                    v[8 + 4 * h + l] = q15(s);
                                }
                            }
                st->tw16 = t;
            } else if (k < p->ns - 1) {
                int16_t *t = take(a, sizeof(int16_t) * 8 * m);
                if (t)
                    for (int q = 0; q < m; q++) {
                        memset(t + 8 * q, 0, 16);
                        for (int j = 1; j < r; j++) {
                            double c, s;
                            w((long)q * j, nk, &c, &s);
                            t[8 * q + 2 * (j - 1)] = q15(c);
                            t[8 * q + 2 * (j - 1) + 1] = q15(s);
                        }
                    }
                st->tw16 = t;
            }
        }
    }
    if (p->type == DSP_FFT_RF32 || p->type == DSP_FFT_RS16) {
        float *t = take(a, sizeof(float) * 4 * nc);      /* W^k re, im, then halved */
        int16_t *t16 = take(a, sizeof(int16_t) * 2 * nc);
        if (t)
            for (int k = 0; k < nc; k++) {
                double c, s;
                w(k, 2 * nc, &c, &s);
                t[k] = (float)c;
                t[nc + k] = (float)s;
                t[2 * nc + k] = (float)(0.5 * c);
                t[3 * nc + k] = (float)(0.5 * s);
                t16[k] = q15(c);
                t16[nc + k] = q15(s);
            }
        p->rtw = t;
        p->rtw16 = t16;
    }
    /* work: two ping-pong buffers of nc complex floats, plus a float
     * spectrum (nc+1 complex) for fixed-point real transforms through
     * the float engines */
    p->work_bytes = 2 * (size_t)(8 * nc + 64) + (size_t)(8 * (nc + 1) + 64);
    p->work = take(a, p->work_bytes);
}

dsp_fft_plan *dsp_fft_plan_create(int n, dsp_fft_type type, dsp_fft_dir dir,
                                  const dsp_fft_opts *opts)
{
    if (!dsp_fft_supported(n, type) || (dir != DSP_FFT_FORWARD && dir != DSP_FFT_INVERSE))
        return NULL;
    dsp_fft_plan *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->n = n;
    p->type = type;
    p->dir = dir;
    p->core = opts ? opts->core : DSP_FFT_CORE_AUTO;
    int real = type == DSP_FFT_RF32 || type == DSP_FFT_RS16;
    int fixed = type == DSP_FFT_CS16 || type == DSP_FFT_RS16;
    p->nc = real ? n / 2 : n;
    int lg = ilog2(n);
    p->shift = 0;
    if (fixed) {
        p->shift = opts && opts->shift >= 0 ? opts->shift : lg;
        if (p->shift > lg) { free(p); return NULL; }
    }
    p->scale = ldexpf(1.0f, -p->shift);
    int r[FFT_MAXST];
    p->ns = factor(p->nc, r, p->core == DSP_FFT_CORE_A78);
    p->engine = ENG_SCALAR;
#ifdef DSP_FFT_NEON
    p->engine = ENG_F32;
    if (fixed && is_pow2(p->nc) && p->nc >= 32 && !(opts && (opts->flags & DSP_FFT_FLOAT_INTERNAL)))
        p->engine = ENG_S16;
#endif
    if (p->engine == ENG_S16) {
        /* radix-4 passes and a final radix-2 for odd log2 */
        int e = ilog2(p->nc), k = 0;
        for (; e >= 2; e -= 2) r[k++] = 4;
        if (e) r[k++] = 2;
        p->ns = k;
    }
    int s = 1, lvl = 0, off = 0;
    if (type == DSP_FFT_RS16 && dir == DSP_FFT_INVERSE) off = 1;   /* pre-processing level first */
    for (int k = 0; k < p->ns; k++) {
        p->st[k].r = r[k];
        p->st[k].s = s;
        p->st[k].m = p->nc / (s * r[k]);
        int lr = r[k] == 2 ? 1 : r[k] == 4 ? 2 : 3;
        for (int l = 0; l < lr; l++)
            if (lvl + l + off < p->shift) p->st[k].halve |= 1 << l;
        lvl += lr;
        s *= r[k];
    }
    if (type == DSP_FFT_RS16)
        p->rhalve = dir == DSP_FFT_FORWARD ? p->shift > lvl : p->shift >= 1;
    struct arena a = {NULL, 0, 0};
    build(p, &a);
    a.size = a.off;
    p->mem = aligned_alloc(64, (a.size + 63) & ~(size_t)63);
    if (!p->mem) { free(p); return NULL; }
    a.base = p->mem;
    a.off = 0;
    build(p, &a);
    return p;
}

void dsp_fft_plan_destroy(dsp_fft_plan *p)
{
    if (!p) return;
    free(p->mem);
    free(p);
}

size_t dsp_fft_work_size(const dsp_fft_plan *p) { return p ? p->work_bytes : 0; }
int dsp_fft_size(const dsp_fft_plan *p) { return p ? p->n : 0; }
int dsp_fft_shift(const dsp_fft_plan *p) { return p ? p->shift : 0; }

/* ---- real-FFT pre/post-processing, portable versions ---- */

/* forward: z holds Z = FFT_nc(x as complex) in [0, nc); writes X[0..nc]. */
static void real_post_f32(const float *tw, float *z, int nc)
{
    float r0 = z[0], i0 = z[1];
    z[0] = r0 + i0; z[1] = 0;
    z[2 * nc] = r0 - i0; z[2 * nc + 1] = 0;
    for (int k = 1; k <= nc / 2; k++) {
        int j = nc - k;
        float ar = z[2 * k], ai = z[2 * k + 1], br = z[2 * j], bi = -z[2 * j + 1];
        float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        /* O = (A - B) / 2j */
        float or_ = 0.5f * (ai - bi), oi = -0.5f * (ar - br);
        float wr = tw[k], wi = tw[nc + k];
        float tr = wr * or_ - wi * oi, ti = wr * oi + wi * or_;
        z[2 * k] = er + tr; z[2 * k + 1] = ei + ti;
        z[2 * j] = er - tr; z[2 * j + 1] = -(ei - ti);
    }
}

/* inverse: X[0..nc] in x -> Z[0..nc) in z (x == z allowed). */
static void real_pre_f32(const float *tw, const float *x, float *z, int nc)
{
    float x0 = x[0], xn = x[2 * nc];
    for (int k = 1; k <= nc / 2; k++) {
        int j = nc - k;
        float ar = x[2 * k], ai = x[2 * k + 1], br = x[2 * j], bi = -x[2 * j + 1];
        float er = ar + br, ei = ai + bi, dr = ar - br, di = ai - bi;
        float wr = tw[k], wi = -tw[nc + k];            /* W^-k */
        float or_ = dr * wr - di * wi, oi = dr * wi + di * wr;
        /* Z[k] = E + jO, Z[j] = conj(E) + j conj(O) */
        z[2 * k] = er - oi; z[2 * k + 1] = ei + or_;
        z[2 * j] = er + oi; z[2 * j + 1] = -ei + or_;
    }
    z[0] = x0 + xn; z[1] = x0 - xn;
}

static void cvt_s16_f32(const int16_t *in, float *out, int n)
{
    for (int i = 0; i < n; i++) out[i] = in[i];
}

static void cvt_f32_s16(const float *in, int16_t *out, int n, float scale)
{
    for (int i = 0; i < n; i++) {
        float v = nearbyintf(in[i] * scale);
        out[i] = v > 32767.f ? 32767 : v < -32768.f ? -32768 : (int16_t)v;
    }
}

static void run_complex(const dsp_fft_plan *p, const void *in, int itype, void *out, int otype,
                        int inverse, float scale, void *work)
{
#ifdef DSP_FFT_NEON
    if (p->engine == ENG_F32) { fft_f32_run(p, in, itype, out, otype, inverse, scale, work); return; }
#endif
    fft_scalar_run(p, in, itype, out, otype, inverse, scale, work);
}

static int exec_one(const dsp_fft_plan *p, const void *in, void *out, void *work)
{
    int inv = p->dir == DSP_FFT_INVERSE, nc = p->nc;
    float *spec = (float *)((char *)work + 2 * (size_t)(8 * nc + 64));
    switch (p->type) {
    case DSP_FFT_CF32:
        run_complex(p, in, 0, out, 0, inv, 1.0f, work);
        break;
    case DSP_FFT_CS16:
#ifdef DSP_FFT_NEON
        if (p->engine == ENG_S16) { fft_s16_run(p, in, out, inv, work); break; }
#endif
        run_complex(p, in, 1, out, 1, inv, p->scale, work);
        break;
    case DSP_FFT_RF32:
        if (!inv) {
            run_complex(p, in, 0, out, 0, 0, 1.0f, work);
#ifdef DSP_FFT_NEON
            fft_real_f32_neon(p->rtw, out, out, nc, 0);
#else
            real_post_f32(p->rtw, out, nc);
#endif
        } else {
#ifdef DSP_FFT_NEON
            fft_real_f32_neon(p->rtw, in, out, nc, 1);
            run_complex(p, out, 0, out, 0, 1, 1.0f, work);
#else
            real_pre_f32(p->rtw, in, out, nc);
            run_complex(p, out, 0, out, 0, 1, 1.0f, work);
#endif
        }
        break;
    case DSP_FFT_RS16:
#ifdef DSP_FFT_NEON
        if (p->engine == ENG_S16) {
            if (!inv) {
                fft_s16_run(p, in, out, 0, work);
                fft_real_s16_neon(p->rtw16, out, out, nc, 0, p->rhalve);
            } else {
                fft_real_s16_neon(p->rtw16, in, out, nc, 1, p->rhalve);
                fft_s16_run(p, out, out, 1, work);
            }
            break;
        }
#endif
        if (!inv) {
            run_complex(p, in, 1, spec, 0, 0, 1.0f, work);
            real_post_f32(p->rtw, spec, nc);
            cvt_f32_s16(spec, out, 2 * nc + 2, p->scale);
        } else {
            cvt_s16_f32(in, spec, 2 * nc + 2);
            real_pre_f32(p->rtw, spec, spec, nc);
            run_complex(p, spec, 0, out, 1, 1, p->scale, work);
        }
        break;
    default:
        return -1;
    }
    return 0;
}

int dsp_fft_execute_ws(const dsp_fft_plan *p, const void *in, void *out, void *work)
{
    if (!p || !in || !out || !work) return -1;
    return exec_one(p, in, out, work);
}

int dsp_fft_execute(const dsp_fft_plan *p, const void *in, void *out)
{
    return p ? dsp_fft_execute_ws(p, in, out, p->work) : -1;
}

int dsp_fft_execute_batch_ws(const dsp_fft_plan *p, const void *in, ptrdiff_t in_dist,
                             void *out, ptrdiff_t out_dist, int count, void *work)
{
    if (!p || !in || !out || !work || count < 0) return -1;
    size_t isz, osz;
    int real = p->type == DSP_FFT_RF32 || p->type == DSP_FFT_RS16;
    size_t es = p->type == DSP_FFT_CS16 || p->type == DSP_FFT_RS16 ? 2 : 4; /* scalar size */
    size_t csz = 2 * es, rsz = es;
    if (!real) isz = osz = csz;
    else if (p->dir == DSP_FFT_FORWARD) { isz = rsz; osz = csz; }
    else { isz = csz; osz = rsz; }
    for (int t = 0; t < count; t++)
        exec_one(p, (const char *)in + t * in_dist * (ptrdiff_t)isz,
                 (char *)out + t * out_dist * (ptrdiff_t)osz, work);
    return 0;
}

int dsp_fft_execute_batch(const dsp_fft_plan *p, const void *in, ptrdiff_t in_dist,
                          void *out, ptrdiff_t out_dist, int count)
{
    return p ? dsp_fft_execute_batch_ws(p, in, in_dist, out, out_dist, count, p->work) : -1;
}
