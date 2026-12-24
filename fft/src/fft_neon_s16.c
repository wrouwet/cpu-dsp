/* NEON Q15 engine for power-of-two sizes (n >= 32): Stockham radix-4
 * passes (and a final radix-2 for odd log2 n) on split int16 planes,
 * eight complex points per vector.
 *
 * Scaling: every radix-2 level of a pass either halves (SHADD/SHSUB) or
 * saturates (SQADD/SQSUB), as fixed by the plan (fft_stage.halve); with
 * all levels halving nothing can overflow for |x| <= 1. Twiddles are Q15
 * (SQRDMULH + SQRDMLAH/SQRDMLSH).
 *
 *  - first pass: radix 4 over p (eight p per vector), LD2 from the
 *    interleaved input, vector twiddles, ST4 into the planes;
 *  - s = 4 pass: lanes 0-3 hold p, lanes 4-7 hold p+1 (contiguous input),
 *    per-lane twiddles, outputs regrouped with ZIP1/ZIP2 on 64-bit halves;
 *  - s >= 8 passes: over q with twiddles by element;
 *  - last pass (m = 1): radix 4 or 2, ST2 to the interleaved output.
 * The inverse swaps re and im on input and output.
 */
#include <arm_neon.h>
#include "fft_internal.h"
#include "fft_a55.h"

typedef int16x8_t V;

#define AI static inline __attribute__((always_inline))

/* halving sums round (SRHADD), halving differences truncate (SHSUB): the
 * two biases partly cancel, 2 dB better SQNR than SHADD at 1024 points */
AI V add_(V a, V b, int h) { return h ? vrhaddq_s16(a, b) : vqaddq_s16(a, b); }
AI V sub_(V a, V b, int h) { return h ? vhsubq_s16(a, b) : vqsubq_s16(a, b); }

/* forward radix 4; h0/h1: halve in level 0/1 */
AI void dft4(V *r, V *i, int h0, int h1)
{
    V t0r = add_(r[0], r[2], h0), t0i = add_(i[0], i[2], h0);
    V t1r = sub_(r[0], r[2], h0), t1i = sub_(i[0], i[2], h0);
    V t2r = add_(r[1], r[3], h0), t2i = add_(i[1], i[3], h0);
    V t3r = sub_(r[1], r[3], h0), t3i = sub_(i[1], i[3], h0);
    r[0] = add_(t0r, t2r, h1); i[0] = add_(t0i, t2i, h1);
    r[2] = sub_(t0r, t2r, h1); i[2] = sub_(t0i, t2i, h1);
    r[1] = add_(t1r, t3i, h1); i[1] = sub_(t1i, t3r, h1);
    r[3] = sub_(t1r, t3i, h1); i[3] = add_(t1i, t3r, h1);
}

AI void dft2(V *r, V *i, int h0)
{
    V ar = r[0], ai = i[0];
    r[0] = add_(ar, r[1], h0); i[0] = add_(ai, i[1], h0);
    r[1] = sub_(ar, r[1], h0); i[1] = sub_(ai, i[1], h0);
}

#if defined(__ARM_FEATURE_QRDMX)
#define CMULV(r, i, wr, wi) do { \
        V _r = vqrdmlshq_s16(vqrdmulhq_s16(r, wr), i, wi); \
        i = vqrdmlahq_s16(vqrdmulhq_s16(r, wi), i, wr); \
        r = _r; } while (0)
#define CMULL(r, i, t, L) do { \
        V _r = vqrdmlshq_laneq_s16(vqrdmulhq_laneq_s16(r, t, L), i, t, (L) + 1); \
        i = vqrdmlahq_laneq_s16(vqrdmulhq_laneq_s16(r, t, (L) + 1), i, t, L); \
        r = _r; } while (0)
#else
#define CMULV(r, i, wr, wi) do { \
        V _r = vqsubq_s16(vqrdmulhq_s16(r, wr), vqrdmulhq_s16(i, wi)); \
        i = vqaddq_s16(vqrdmulhq_s16(r, wi), vqrdmulhq_s16(i, wr)); \
        r = _r; } while (0)
#define CMULL(r, i, t, L) do { \
        V _r = vqsubq_s16(vqrdmulhq_laneq_s16(r, t, L), vqrdmulhq_laneq_s16(i, t, (L) + 1)); \
        i = vqaddq_s16(vqrdmulhq_laneq_s16(r, t, (L) + 1), vqrdmulhq_laneq_s16(i, t, L)); \
        r = _r; } while (0)
#endif

/* ---- first pass ---- */
AI void first4_t(const int16_t *in, int inv, int16_t *yr, int16_t *yi, int m, const int16_t *T,
                 int h0, int h1, int pstart)
{
    for (int p0 = pstart; p0 < m; p0 += 8) {
        int p = p0 + 8 <= m ? p0 : m - 8;
        V r[4], i[4];
        for (int k = 0; k < 4; k++) {
            int16x8x2_t v = vld2q_s16(in + 2 * ((size_t)p + (size_t)m * k));
            r[k] = inv ? v.val[1] : v.val[0];
            i[k] = inv ? v.val[0] : v.val[1];
        }
        dft4(r, i, h0, h1);
        CMULV(r[1], i[1], vld1q_s16(T + p), vld1q_s16(T + m + p));
        CMULV(r[2], i[2], vld1q_s16(T + 2 * m + p), vld1q_s16(T + 3 * m + p));
        CMULV(r[3], i[3], vld1q_s16(T + 4 * m + p), vld1q_s16(T + 5 * m + p));
        int16x8x4_t o;
        o.val[0] = r[0]; o.val[1] = r[1]; o.val[2] = r[2]; o.val[3] = r[3];
        vst4q_s16(yr + 4 * p, o);
        o.val[0] = i[0]; o.val[1] = i[1]; o.val[2] = i[2]; o.val[3] = i[3];
        vst4q_s16(yi + 4 * p, o);
    }
}

/* ---- s = 4 pass: pairs (p, p+1) ---- */
AI V zlo(V a, V b) { return vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))); }
AI V zhi(V a, V b) { return vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))); }

AI void mid4s4_t(const int16_t *xr, const int16_t *xi, int16_t *yr, int16_t *yi, int m,
                 const int16_t *T, int h0, int h1)
{
    size_t sm = 4 * (size_t)m;
    for (int p = 0; p < m; p += 2) {
        const int16_t *t = T + (p / 2) * 48;
        V r[4], i[4];
        for (int k = 0; k < 4; k++) {
            r[k] = vld1q_s16(xr + 4 * p + sm * k);
            i[k] = vld1q_s16(xi + 4 * p + sm * k);
        }
        dft4(r, i, h0, h1);
        CMULV(r[1], i[1], vld1q_s16(t), vld1q_s16(t + 8));
        CMULV(r[2], i[2], vld1q_s16(t + 16), vld1q_s16(t + 24));
        CMULV(r[3], i[3], vld1q_s16(t + 32), vld1q_s16(t + 40));
        int16_t *br = yr + 16 * p, *bi = yi + 16 * p;
        vst1q_s16(br, zlo(r[0], r[1])); vst1q_s16(br + 8, zlo(r[2], r[3]));
        vst1q_s16(br + 16, zhi(r[0], r[1])); vst1q_s16(br + 24, zhi(r[2], r[3]));
        vst1q_s16(bi, zlo(i[0], i[1])); vst1q_s16(bi + 8, zlo(i[2], i[3]));
        vst1q_s16(bi + 16, zhi(i[0], i[1])); vst1q_s16(bi + 24, zhi(i[2], i[3]));
    }
}

/* ---- s >= 8 middle passes ---- */
AI void mid4q_t(const int16_t *xr, const int16_t *xi, int16_t *yr, int16_t *yi, int m, int s,
                const int16_t *T, int h0, int h1)
{
    size_t sm = (size_t)s * m;
    for (int p = 0; p < m; p++) {
        V t = vld1q_s16(T + 8 * p);
        const int16_t *ar = xr + (size_t)s * p, *ai = xi + (size_t)s * p;
        int16_t *br = yr + (size_t)s * 4 * p, *bi = yi + (size_t)s * 4 * p;
        for (int q = 0; q < s; q += 8) {
            V r[4], i[4];
            for (int k = 0; k < 4; k++) {
                r[k] = vld1q_s16(ar + q + sm * k);
                i[k] = vld1q_s16(ai + q + sm * k);
            }
            dft4(r, i, h0, h1);
            CMULL(r[1], i[1], t, 0);
            CMULL(r[2], i[2], t, 2);
            CMULL(r[3], i[3], t, 4);
            for (int j = 0; j < 4; j++) {
                vst1q_s16(br + q + (size_t)s * j, r[j]);
                vst1q_s16(bi + q + (size_t)s * j, i[j]);
            }
        }
    }
}

/* ---- last pass ---- */
AI void last_t(int R, const int16_t *xr, const int16_t *xi, int16_t *out, int inv, int s,
               int h0, int h1)
{
    for (int q = 0; q < s; q += 8) {
        V r[4], i[4];
        for (int k = 0; k < R; k++) {
            r[k] = vld1q_s16(xr + q + (size_t)s * k);
            i[k] = vld1q_s16(xi + q + (size_t)s * k);
        }
        if (R == 4) dft4(r, i, h0, h1);
        else dft2(r, i, h0);
        for (int j = 0; j < R; j++) {
            int16x8x2_t v;
            v.val[0] = inv ? i[j] : r[j];
            v.val[1] = inv ? r[j] : i[j];
            vst2q_s16(out + 2 * ((size_t)q + (size_t)s * j), v);
        }
    }
}

/* instantiations over the halving pattern (h0, h1) */
#define H4(name, call) \
    static void name##_00 call(0, 0) static void name##_01 call(0, 1) \
    static void name##_10 call(1, 0) static void name##_11 call(1, 1)

#define FIRST(inv) \
    static void first4_##inv(const int16_t *in, int16_t *yr, int16_t *yi, int m, \
                             const int16_t *T, int h, int p0) \
    { switch (h) { case 0: first4_t(in, inv, yr, yi, m, T, 0, 0, p0); break; \
                   case 1: first4_t(in, inv, yr, yi, m, T, 1, 0, p0); break; \
                   case 2: first4_t(in, inv, yr, yi, m, T, 0, 1, p0); break; \
                   default: first4_t(in, inv, yr, yi, m, T, 1, 1, p0); } }
FIRST(0) FIRST(1)

static void mid4s4(const int16_t *xr, const int16_t *xi, int16_t *yr, int16_t *yi, int m,
                   const int16_t *T, int h)
{
    switch (h) {
    case 0: mid4s4_t(xr, xi, yr, yi, m, T, 0, 0); break;
    case 1: mid4s4_t(xr, xi, yr, yi, m, T, 1, 0); break;
    case 2: mid4s4_t(xr, xi, yr, yi, m, T, 0, 1); break;
    default: mid4s4_t(xr, xi, yr, yi, m, T, 1, 1);
    }
}

static void mid4q(const int16_t *xr, const int16_t *xi, int16_t *yr, int16_t *yi, int m, int s,
                  const int16_t *T, int h)
{
    switch (h) {
    case 0: mid4q_t(xr, xi, yr, yi, m, s, T, 0, 0); break;
    case 1: mid4q_t(xr, xi, yr, yi, m, s, T, 1, 0); break;
    case 2: mid4q_t(xr, xi, yr, yi, m, s, T, 0, 1); break;
    default: mid4q_t(xr, xi, yr, yi, m, s, T, 1, 1);
    }
}

#define LASTF(inv) \
    static void last_##inv(int R, const int16_t *xr, const int16_t *xi, int16_t *out, int s, int h) \
    { \
        if (R == 2) { \
            if (h & 1) last_t(2, xr, xi, out, inv, s, 1, 0); \
            else last_t(2, xr, xi, out, inv, s, 0, 0); \
            return; \
        } \
        switch (h) { case 0: last_t(4, xr, xi, out, inv, s, 0, 0); break; \
                     case 1: last_t(4, xr, xi, out, inv, s, 1, 0); break; \
                     case 2: last_t(4, xr, xi, out, inv, s, 0, 1); break; \
                     default: last_t(4, xr, xi, out, inv, s, 1, 1); } \
    }
LASTF(0) LASTF(1)

typedef void (*first_fn)(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
typedef void (*mids4_fn)(const int16_t *, int16_t *, long, const int16_t *, long, long);
typedef void (*midq_fn)(const int16_t *, int16_t *, long, const int16_t *, long, long, long);
typedef void (*last_fn)(const int16_t *, int16_t *, long, long, long);
/* generated A55 kernels exist for all-halving (index 1) and all-saturating
 * (index 0) passes */
static const first_fn a55_first[2][2] = {{fft_a55_s16_first4_0, fft_a55_s16_first4_1},
                                         {fft_a55_s16_first4i_0, fft_a55_s16_first4i_1}};
static const mids4_fn a55_mids4[2] = {fft_a55_s16_mid4s4_0, fft_a55_s16_mid4s4_1};
static const midq_fn a55_midq[2] = {fft_a55_s16_mid4q_0, fft_a55_s16_mid4q_1};
static const last_fn a55_last[2][2] = {{fft_a55_s16_last4_0, fft_a55_s16_last4_1},
                                       {fft_a55_s16_last4i_0, fft_a55_s16_last4i_1}};

static int hidx(int halve) { return halve == 3 ? 1 : halve == 0 ? 0 : -1; }

void fft_s16_run(const dsp_fft_plan *p, const int16_t *in, int16_t *out, int inverse, void *work)
{
    int nc = p->nc, ns = p->ns;
    int16_t *w[2] = {(int16_t *)work, (int16_t *)((char *)work + 8 * (size_t)nc + 64)};
    const struct fft_stage *st = p->st;
    int a55 = p->core != DSP_FFT_CORE_A78;
    int h = hidx(st[0].halve), p0 = 0;
    if (a55 && h >= 0 && st[0].m / 8 >= FFT_A55_S16_FIRST4_0_MIN) {
        a55_first[inverse][h](in, w[0], w[0] + nc, st[0].m / 8, st[0].tw16, st[0].m);
        p0 = st[0].m & ~7;
    }
    if (p0 < st[0].m)
        (inverse ? first4_1 : first4_0)(in, w[0], w[0] + nc, st[0].m, st[0].tw16, st[0].halve, p0);
    int cur = 0;
    for (int k = 1; k < ns - 1; k++) {
        int16_t *x = w[cur], *y = w[cur ^ 1];
        h = hidx(st[k].halve);
        if (st[k].s == 4) {
            if (a55 && h >= 0 && st[k].m / 2 >= FFT_A55_S16_MID4S4_0_MIN)
                a55_mids4[h](x, y, st[k].m / 2, st[k].tw16, 8L * st[k].m, 2L * nc);
            else
                mid4s4(x, x + nc, y, y + nc, st[k].m, st[k].tw16, st[k].halve);
        } else if (a55 && h >= 0 && st[k].s % 16 == 0 && st[k].s / 16 >= FFT_A55_S16_MID4Q_0_MIN) {
            long s_ = st[k].s;
            for (int pp = 0; pp < st[k].m; pp++)
                a55_midq[h](x + s_ * pp, y + 4 * s_ * pp, s_ / 16, st[k].tw16 + 8 * pp,
                            2L * s_ * st[k].m, 2L * nc, 2L * s_);
        } else
            mid4q(x, x + nc, y, y + nc, st[k].m, st[k].s, st[k].tw16, st[k].halve);
        cur ^= 1;
    }
    const struct fft_stage *l = &st[ns - 1];
    h = hidx(l->halve);
    if (a55 && l->r == 4 && h >= 0 && l->s / 8 >= FFT_A55_S16_LAST4_0_MIN) {
        a55_last[inverse][h](w[cur], out, l->s / 8, 2L * l->s, 2L * nc);
        return;
    }
    (inverse ? last_1 : last_0)(l->r, w[cur], w[cur] + nc, out, l->s, l->halve);
}
