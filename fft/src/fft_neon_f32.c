/* NEON float engine: Stockham passes over split planes (re[], im[]),
 * four complex points per vector.
 *
 *  - first pass: radix 4, vectorised over p (four consecutive p per
 *    vector) straight from the interleaved user input (LD2), twiddles as
 *    vectors over p, results transposed for free by ST4 into the planes;
 *  - middle passes: radix 2/3/4/5, vectorised over q (s >= 4), one
 *    twiddle per p used by element;
 *  - last pass (m = 1): radix 2/3/4/5/8 without twiddles, written to the
 *    user output with ST2 (or converted to Q15).
 * The inverse transform swaps re and im on input and output, so all
 * kernels are forward DFTs.
 */
#include <arm_neon.h>
#include "fft_internal.h"
#include "fft_a55.h"

typedef float32x4_t V;

#define C3  (-0.5f)
#define S3  0.86602540378443865f
#define C51 0.30901699437494742f
#define C52 (-0.80901699437494742f)
#define S51 0.95105651629515357f
#define S52 0.58778525229247313f
#define R2  0.70710678118654752f

/* ---- in-register DFTs on (re[], im[]) ---- */

static inline __attribute__((always_inline)) void dft2(V *r, V *i)
{
    V ar = r[0], ai = i[0];
    r[0] = vaddq_f32(ar, r[1]); i[0] = vaddq_f32(ai, i[1]);
    r[1] = vsubq_f32(ar, r[1]); i[1] = vsubq_f32(ai, i[1]);
}

static inline __attribute__((always_inline)) void dft4(V *r, V *i)
{
    V t0r = vaddq_f32(r[0], r[2]), t0i = vaddq_f32(i[0], i[2]);
    V t1r = vsubq_f32(r[0], r[2]), t1i = vsubq_f32(i[0], i[2]);
    V t2r = vaddq_f32(r[1], r[3]), t2i = vaddq_f32(i[1], i[3]);
    V t3r = vsubq_f32(r[1], r[3]), t3i = vsubq_f32(i[1], i[3]);
    r[0] = vaddq_f32(t0r, t2r); i[0] = vaddq_f32(t0i, t2i);
    r[2] = vsubq_f32(t0r, t2r); i[2] = vsubq_f32(t0i, t2i);
    r[1] = vaddq_f32(t1r, t3i); i[1] = vsubq_f32(t1i, t3r);
    r[3] = vsubq_f32(t1r, t3i); i[3] = vaddq_f32(t1i, t3r);
}

static inline __attribute__((always_inline)) void dft3(V *r, V *i)
{
    V t1r = vaddq_f32(r[1], r[2]), t1i = vaddq_f32(i[1], i[2]);
    V t2r = vsubq_f32(r[1], r[2]), t2i = vsubq_f32(i[1], i[2]);
    V mr = vfmaq_n_f32(r[0], t1r, C3), mi = vfmaq_n_f32(i[0], t1i, C3);
    r[0] = vaddq_f32(r[0], t1r); i[0] = vaddq_f32(i[0], t1i);
    r[1] = vfmaq_n_f32(mr, t2i, S3); i[1] = vfmsq_n_f32(mi, t2r, S3);
    r[2] = vfmsq_n_f32(mr, t2i, S3); i[2] = vfmaq_n_f32(mi, t2r, S3);
}

static inline __attribute__((always_inline)) void dft5(V *r, V *i)
{
    V b1r = vaddq_f32(r[1], r[4]), b1i = vaddq_f32(i[1], i[4]);
    V d1r = vsubq_f32(r[1], r[4]), d1i = vsubq_f32(i[1], i[4]);
    V b2r = vaddq_f32(r[2], r[3]), b2i = vaddq_f32(i[2], i[3]);
    V d2r = vsubq_f32(r[2], r[3]), d2i = vsubq_f32(i[2], i[3]);
    V m1r = vfmaq_n_f32(vfmaq_n_f32(r[0], b1r, C51), b2r, C52);
    V m1i = vfmaq_n_f32(vfmaq_n_f32(i[0], b1i, C51), b2i, C52);
    V m2r = vfmaq_n_f32(vfmaq_n_f32(r[0], b1r, C52), b2r, C51);
    V m2i = vfmaq_n_f32(vfmaq_n_f32(i[0], b1i, C52), b2i, C51);
    V n1r = vfmaq_n_f32(vmulq_n_f32(d1r, S51), d2r, S52);
    V n1i = vfmaq_n_f32(vmulq_n_f32(d1i, S51), d2i, S52);
    V n2r = vfmsq_n_f32(vmulq_n_f32(d1r, S52), d2r, S51);
    V n2i = vfmsq_n_f32(vmulq_n_f32(d1i, S52), d2i, S51);
    r[0] = vaddq_f32(r[0], vaddq_f32(b1r, b2r)); i[0] = vaddq_f32(i[0], vaddq_f32(b1i, b2i));
    r[1] = vaddq_f32(m1r, n1i); i[1] = vsubq_f32(m1i, n1r);
    r[4] = vsubq_f32(m1r, n1i); i[4] = vaddq_f32(m1i, n1r);
    r[2] = vaddq_f32(m2r, n2i); i[2] = vsubq_f32(m2i, n2r);
    r[3] = vsubq_f32(m2r, n2i); i[3] = vaddq_f32(m2i, n2r);
}

static inline __attribute__((always_inline)) void dft8(V *r, V *i)
{
    V er[4] = {r[0], r[2], r[4], r[6]}, ei[4] = {i[0], i[2], i[4], i[6]};
    V or_[4] = {r[1], r[3], r[5], r[7]}, oi[4] = {i[1], i[3], i[5], i[7]};
    dft4(er, ei);
    dft4(or_, oi);
    V t;
    t = vmulq_n_f32(vaddq_f32(or_[1], oi[1]), R2);
    oi[1] = vmulq_n_f32(vsubq_f32(oi[1], or_[1]), R2); or_[1] = t;
    t = or_[2]; or_[2] = oi[2]; oi[2] = vnegq_f32(t);
    t = vmulq_n_f32(vsubq_f32(oi[3], or_[3]), R2);
    oi[3] = vmulq_n_f32(vaddq_f32(or_[3], oi[3]), -R2); or_[3] = t;
    for (int k = 0; k < 4; k++) {
        r[k] = vaddq_f32(er[k], or_[k]); i[k] = vaddq_f32(ei[k], oi[k]);
        r[k + 4] = vsubq_f32(er[k], or_[k]); i[k + 4] = vsubq_f32(ei[k], oi[k]);
    }
}

static inline __attribute__((always_inline)) void dft(int R, V *r, V *i)
{
    switch (R) {
    case 2: dft2(r, i); break;
    case 3: dft3(r, i); break;
    case 4: dft4(r, i); break;
    case 5: dft5(r, i); break;
    case 8: dft8(r, i); break;
    }
}

/* (r, i) *= (t[L], t[L+1]) */
#define CMULL(r, i, t, L) do { \
        V _r = vfmsq_laneq_f32(vmulq_laneq_f32(r, t, L), i, t, (L) + 1); \
        i = vfmaq_laneq_f32(vmulq_laneq_f32(r, t, (L) + 1), i, t, L); \
        r = _r; } while (0)
#define CMULV(r, i, wr, wi) do { \
        V _r = vfmsq_f32(vmulq_f32(r, wr), i, wi); \
        i = vfmaq_f32(vmulq_f32(r, wi), i, wr); \
        r = _r; } while (0)

/* ---- first pass: radix 4 over p, user input -> planes ---- */

static inline __attribute__((always_inline)) void load4(const void *in, int itype, size_t idx,
                                                        int inv, V *r, V *i)
{
    V a, b;
    if (itype == 0) {
        float32x4x2_t v = vld2q_f32((const float *)in + 2 * idx);
        a = v.val[0]; b = v.val[1];
    } else {
        int16x4x2_t v = vld2_s16((const int16_t *)in + 2 * idx);
        a = vcvtq_f32_s32(vmovl_s16(v.val[0]));
        b = vcvtq_f32_s32(vmovl_s16(v.val[1]));
    }
    if (inv) { *r = b; *i = a; } else { *r = a; *i = b; }
}

static inline __attribute__((always_inline)) void first4_t(const void *in, int itype, int inv,
                                                           float *yr, float *yi, int m,
                                                           const float *T, int pstart)
{
    for (int p0 = pstart; p0 < m; p0 += 4) {
        int p = p0 + 4 <= m ? p0 : m - 4;     /* overlap the last group */
        V r[4], i[4];
        for (int k = 0; k < 4; k++)
            load4(in, itype, (size_t)p + (size_t)m * k, inv, &r[k], &i[k]);
        dft4(r, i);
        CMULV(r[1], i[1], vld1q_f32(T + p), vld1q_f32(T + m + p));
        CMULV(r[2], i[2], vld1q_f32(T + 2 * m + p), vld1q_f32(T + 3 * m + p));
        CMULV(r[3], i[3], vld1q_f32(T + 4 * m + p), vld1q_f32(T + 5 * m + p));
        float32x4x4_t o;
        o.val[0] = r[0]; o.val[1] = r[1]; o.val[2] = r[2]; o.val[3] = r[3];
        vst4q_f32(yr + 4 * p, o);
        o.val[0] = i[0]; o.val[1] = i[1]; o.val[2] = i[2]; o.val[3] = i[3];
        vst4q_f32(yi + 4 * p, o);
    }
}

/* m < 4 (n = 12): plain C */
static void first4_small(const void *in, int itype, int inv, float *yr, float *yi, int m,
                         const float *T)
{
    for (int p = 0; p < m; p++) {
        float ar[4], ai[4];
        for (int k = 0; k < 4; k++) {
            size_t x = 2 * ((size_t)p + (size_t)m * k);
            float a = itype ? ((const int16_t *)in)[x] : ((const float *)in)[x];
            float b = itype ? ((const int16_t *)in)[x + 1] : ((const float *)in)[x + 1];
            ar[k] = inv ? b : a; ai[k] = inv ? a : b;
        }
        float t0r = ar[0] + ar[2], t0i = ai[0] + ai[2], t1r = ar[0] - ar[2], t1i = ai[0] - ai[2];
        float t2r = ar[1] + ar[3], t2i = ai[1] + ai[3], t3r = ar[1] - ar[3], t3i = ai[1] - ai[3];
        float yr_[4] = {t0r + t2r, t1r + t3i, t0r - t2r, t1r - t3i};
        float yi_[4] = {t0i + t2i, t1i - t3r, t0i - t2i, t1i + t3r};
        for (int j = 0; j < 4; j++) {
            float wr = j ? T[(2 * j - 2) * m + p] : 1, wi = j ? T[(2 * j - 1) * m + p] : 0;
            yr[4 * p + j] = yr_[j] * wr - yi_[j] * wi;
            yi[4 * p + j] = yr_[j] * wi + yi_[j] * wr;
        }
    }
}

/* ---- middle passes: over q, twiddles by element ---- */

static inline __attribute__((always_inline)) void twid(int R, V *r, V *i, const V *t)
{
    CMULL(r[1], i[1], t[0], 0);
    if (R >= 3) CMULL(r[2], i[2], t[0], 2);
    if (R >= 4) CMULL(r[3], i[3], t[1], 0);
    if (R >= 5) CMULL(r[4], i[4], t[1], 2);
    if (R >= 8) {
        CMULL(r[5], i[5], t[2], 0);
        CMULL(r[6], i[6], t[2], 2);
        CMULL(r[7], i[7], t[3], 0);
    }
}

/* one group of four q at offset o (elements) */
static inline __attribute__((always_inline)) void mid_group(int R, const float *ar, const float *ai,
                                                            float *br, float *bi, size_t sm,
                                                            size_t s, const V *t)
{
    V r[8], i[8];
    for (int k = 0; k < R; k++) {
        r[k] = vld1q_f32(ar + sm * k);
        i[k] = vld1q_f32(ai + sm * k);
    }
    dft(R, r, i);
    twid(R, r, i, t);
    for (int j = 0; j < R; j++) {
        vst1q_f32(br + s * j, r[j]);
        vst1q_f32(bi + s * j, i[j]);
    }
}

static inline __attribute__((always_inline)) void ldtw(int R, const float *t, V *v)
{
    int nv = R <= 3 ? 1 : R <= 5 ? 2 : 4;
    for (int k = 0; k < nv; k++) v[k] = vld1q_f32(t + 4 * k);
}

static inline __attribute__((always_inline)) void mid_t(int R, const float *xr, const float *xi,
                                                        float *yr, float *yi, int m, int s,
                                                        const float *T)
{
    const int ts = R <= 3 ? 4 : R <= 5 ? 8 : 16;
    size_t sm = (size_t)s * m;
    V t[4], u[4];
    if (s == 4) {
        /* one group per p: walk p two at a time */
        int p = 0;
        for (; p + 2 <= m; p += 2) {
            ldtw(R, T + ts * p, t);
            ldtw(R, T + ts * (p + 1), u);
            mid_group(R, xr + 4 * p, xi + 4 * p, yr + 4 * R * p, yi + 4 * R * p, sm, 4, t);
            mid_group(R, xr + 4 * p + 4, xi + 4 * p + 4, yr + 4 * R * p + 4 * R,
                      yi + 4 * R * p + 4 * R, sm, 4, u);
        }
        if (p < m) {
            ldtw(R, T + ts * p, t);
            mid_group(R, xr + 4 * p, xi + 4 * p, yr + 4 * R * p, yi + 4 * R * p, sm, 4, t);
        }
        return;
    }
    for (int p = 0; p < m; p++) {
        ldtw(R, T + ts * p, t);
        const float *ar = xr + (size_t)s * p, *ai = xi + (size_t)s * p;
        float *br = yr + (size_t)s * R * p, *bi = yi + (size_t)s * R * p;
        int q = 0;
        for (; q + 8 <= s; q += 8) {
            mid_group(R, ar + q, ai + q, br + q, bi + q, sm, s, t);
            mid_group(R, ar + q + 4, ai + q + 4, br + q + 4, bi + q + 4, sm, s, t);
        }
        if (q < s)
            mid_group(R, ar + q, ai + q, br + q, bi + q, sm, s, t);
    }
}

/* ---- last pass: m = 1, planes -> user output ---- */

static inline __attribute__((always_inline)) void store4(void *out, int otype, size_t idx,
                                                         int inv, V r, V i, float scale)
{
    V a = inv ? i : r, b = inv ? r : i;
    if (otype == 0) {
        float32x4x2_t v = {{a, b}};
        vst2q_f32((float *)out + 2 * idx, v);
    } else {
        int16x4x2_t v;
        v.val[0] = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a, scale)));
        v.val[1] = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(b, scale)));
        vst2_s16((int16_t *)out + 2 * idx, v);
    }
}

static inline __attribute__((always_inline)) void last_t(int R, const float *xr, const float *xi,
                                                         void *out, int otype, int inv, int s,
                                                         float scale)
{
    for (int q = 0; q < s; q += 4) {
        V r[8], i[8];
        for (int k = 0; k < R; k++) {
            r[k] = vld1q_f32(xr + q + (size_t)s * k);
            i[k] = vld1q_f32(xi + q + (size_t)s * k);
        }
        dft(R, r, i);
        for (int j = 0; j < R; j++)
            store4(out, otype, (size_t)q + (size_t)s * j, inv, r[j], i[j], scale);
    }
}

/* ---- instantiations ---- */

#define FIRST(it, inv) \
    static void first4_##it##inv(const void *in, float *yr, float *yi, int m, const float *T, \
                                 int p0) \
    { first4_t(in, it, inv, yr, yi, m, T, p0); }
FIRST(0, 0) FIRST(0, 1) FIRST(1, 0) FIRST(1, 1)

#define MID(R) \
    static void mid##R(const float *xr, const float *xi, float *yr, float *yi, int m, int s, \
                       const float *T) { mid_t(R, xr, xi, yr, yi, m, s, T); }
MID(2) MID(3) MID(4) MID(5) MID(8)

#define LAST(R, ot, inv) \
    static void last##R##_##ot##inv(const float *xr, const float *xi, void *out, int s, float sc) \
    { last_t(R, xr, xi, out, ot, inv, s, sc); }
#define LASTS(R) LAST(R, 0, 0) LAST(R, 0, 1) LAST(R, 1, 0) LAST(R, 1, 1)
LASTS(2) LASTS(3) LASTS(4) LASTS(5) LASTS(8)

typedef void (*last_fn)(const float *, const float *, void *, int, float);
#define LROW(R) {last##R##_00, last##R##_01, last##R##_10, last##R##_11}

/* n = 12 (one PRB of DFT-s-OFDM) in registers: radix 4 over p = 0..2 in
 * lanes, a 4x4 transpose (TRN/ZIP), radix 3 over q = 0..3. */
static inline __attribute__((always_inline)) void fft12_t(const void *in, int itype, void *out,
                                                          int otype, int inv, float scale)
{
    static const float W[3][2][4] = {      /* W12^(p j), p = lane (lane 3 unused) */
        {{1, 0.86602540378443865f, 0.5f, 0}, {0, -0.5f, -0.86602540378443865f, 0}},
        {{1, 0.5f, -0.5f, 0}, {0, -0.86602540378443865f, -0.86602540378443865f, 0}},
        {{1, 0, -1, 0}, {0, -1, 0, 0}}};
    V r[4], i[4];
    load4(in, itype, 0, inv, &r[0], &i[0]);
    load4(in, itype, 3, inv, &r[1], &i[1]);
    load4(in, itype, 6, inv, &r[2], &i[2]);
    load4(in, itype, 8, inv, &r[3], &i[3]);            /* x8..x11 -> lanes x9 x10 x11 x8 */
    r[3] = vextq_f32(r[3], r[3], 1);
    i[3] = vextq_f32(i[3], i[3], 1);
    dft4(r, i);
    for (int j = 1; j < 4; j++)
        CMULV(r[j], i[j], vld1q_f32(W[j - 1][0]), vld1q_f32(W[j - 1][1]));
    V z[3][2];
    for (int c = 0; c < 2; c++) {
        V *y = c ? i : r;
        V t0 = vtrn1q_f32(y[0], y[1]), t1 = vtrn2q_f32(y[0], y[1]);
        V t2 = vtrn1q_f32(y[2], y[3]), t3 = vtrn2q_f32(y[2], y[3]);
        z[0][c] = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        z[1][c] = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
        z[2][c] = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    }
    V qr[3] = {z[0][0], z[1][0], z[2][0]}, qi[3] = {z[0][1], z[1][1], z[2][1]};
    dft3(qr, qi);
    for (int j = 0; j < 3; j++)
        store4(out, otype, 4 * j, inv, qr[j], qi[j], scale);
}

static void fft12(const void *in, int itype, void *out, int otype, int inv, float scale)
{
    if (itype == 0 && otype == 0) {
        if (inv) fft12_t(in, 0, out, 0, 1, scale);
        else fft12_t(in, 0, out, 0, 0, scale);
    } else if (inv) fft12_t(in, itype, out, otype, 1, scale);
    else fft12_t(in, itype, out, otype, 0, scale);
}

void fft_f32_run(const dsp_fft_plan *p, const void *in, int itype, void *out, int otype,
                 int inverse, float scale, void *work)
{
    int nc = p->nc, ns = p->ns;
    if (nc == 12) {
        fft12(in, itype, out, otype, inverse, scale);
        return;
    }
    float *w[2] = {(float *)work, (float *)((char *)work + 8 * (size_t)nc + 64)};
    const struct fft_stage *st = p->st;
    int a55 = p->core != DSP_FFT_CORE_A78;
    /* first pass */
    int m0 = st[0].m;
    if (m0 < 4) first4_small(in, itype, inverse, w[0], w[0] + nc, m0, st[0].tw);
    else if (itype == 0) {
        int p0 = 0;
        if (a55 && m0 / 4 >= FFT_A55_F32_FIRST4_MIN) {
            (inverse ? fft_a55_f32_first4i : fft_a55_f32_first4)(in, w[0], w[0] + nc, m0 / 4,
                                                                 st[0].tw, m0);
            p0 = m0 & ~3;
        }
        (inverse ? first4_01 : first4_00)(in, w[0], w[0] + nc, m0, st[0].tw, p0);
    } else (inverse ? first4_11 : first4_10)(in, w[0], w[0] + nc, m0, st[0].tw, 0);
    int cur = 0;
    for (int k = 1; k < ns - 1; k++) {
        float *x = w[cur], *y = w[cur ^ 1];
        if (a55 && st[k].r == 4 && st[k].s == 4 && st[k].m >= FFT_A55_F32_MID4S4_MIN) {
            fft_a55_f32_mid4s4(x, y, st[k].m, st[k].tw, 16L * st[k].m, 4L * nc);
            cur ^= 1;
            continue;
        }
        if (a55 && st[k].r == 4 && st[k].s % 8 == 0 && st[k].s / 8 >= FFT_A55_F32_MID4Q_MIN) {
            long s_ = st[k].s, sm = 4L * s_ * st[k].m;
            for (int pp = 0; pp < st[k].m; pp++)
                fft_a55_f32_mid4q(x + s_ * pp, y + 4 * s_ * pp, s_ / 8, st[k].tw + 8 * pp, sm,
                                  4L * nc, 4L * s_);
            cur ^= 1;
            continue;
        }
        if (a55 && (st[k].r == 3 || st[k].r == 5)) {
            int R = st[k].r;
            long s_ = st[k].s, sm = 4L * s_ * st[k].m;
            if (s_ == 4 && st[k].m >= FFT_A55_F32_MID5S4_MIN && st[k].m >= FFT_A55_F32_MID3S4_MIN) {
                (R == 3 ? fft_a55_f32_mid3s4 : fft_a55_f32_mid5s4)(x, y, st[k].m, st[k].tw, sm, 4L * nc);
                cur ^= 1;
                continue;
            }
            if (s_ >= 8 && s_ / 4 >= FFT_A55_F32_MID3Q_MIN && s_ / 4 >= FFT_A55_F32_MID5Q_MIN) {
                int ts = R == 3 ? 4 : 8;
                for (int pp = 0; pp < st[k].m; pp++)
                    (R == 3 ? fft_a55_f32_mid3q : fft_a55_f32_mid5q)(x + s_ * pp, y + R * s_ * pp, s_ / 4,
                                                                     st[k].tw + ts * pp, sm, 4L * nc, 4L * s_);
                cur ^= 1;
                continue;
            }
        }
        switch (st[k].r) {
        case 2: mid2(x, x + nc, y, y + nc, st[k].m, st[k].s, st[k].tw); break;
        case 3: mid3(x, x + nc, y, y + nc, st[k].m, st[k].s, st[k].tw); break;
        case 4: mid4(x, x + nc, y, y + nc, st[k].m, st[k].s, st[k].tw); break;
        case 5: mid5(x, x + nc, y, y + nc, st[k].m, st[k].s, st[k].tw); break;
        case 8: mid8(x, x + nc, y, y + nc, st[k].m, st[k].s, st[k].tw); break;
        }
        cur ^= 1;
    }
    static const last_fn tab[9][4] = {
        [2] = LROW(2), [3] = LROW(3), [4] = LROW(4), [5] = LROW(5), [8] = LROW(8)};
    const struct fft_stage *l = &st[ns - 1];
    if (a55 && otype == 0 && l->r == 4 && l->s / 4 >= FFT_A55_F32_LAST4_MIN) {
        (inverse ? fft_a55_f32_last4i : fft_a55_f32_last4)(w[cur], out, l->s / 4, 4L * l->s, 4L * nc);
        return;
    }
    if (a55 && otype == 0 && l->r == 8 && l->s / 4 >= FFT_A55_F32_LAST8_MIN) {
        (inverse ? fft_a55_f32_last8i : fft_a55_f32_last8)(w[cur], out, l->s / 4, 4L * l->s, 4L * nc);
        return;
    }
    if (a55 && otype == 0 && (l->r == 3 || l->r == 5) && l->s / 4 >= FFT_A55_F32_LAST3_MIN &&
        l->s / 4 >= FFT_A55_F32_LAST5_MIN) {
        if (l->r == 3) (inverse ? fft_a55_f32_last3i : fft_a55_f32_last3)(w[cur], out, l->s / 4, 4L * l->s, 4L * nc);
        else (inverse ? fft_a55_f32_last5i : fft_a55_f32_last5)(w[cur], out, l->s / 4, 4L * l->s, 4L * nc);
        return;
    }
    tab[l->r][2 * otype + inverse](w[cur], w[cur] + nc, out, l->s, scale);
}
