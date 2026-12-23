/* Portable engine: Stockham autosort passes on interleaved complex float,
 * radices 2, 3, 4, 5, 8. Used where NEON is not available (x86 CI, the
 * scalar build) and as the readable statement of the algorithm. */
#include <math.h>
#include "fft_internal.h"

typedef struct { float r, i; } cpx;

static const float C3 = -0.5f, S3 = 0.86602540378443865f;           /* exp(-2pi i/3) */
static const float C51 = 0.30901699437494742f, C52 = -0.80901699437494742f;
static const float S51 = 0.95105651629515357f, S52 = 0.58778525229247313f;
static const float R2 = 0.70710678118654752f;

/* In-place forward DFT of a[0..r). */
static void dft(int r, cpx *a)
{
    switch (r) {
    case 2: {
        cpx x = a[0], y = a[1];
        a[0] = (cpx){x.r + y.r, x.i + y.i};
        a[1] = (cpx){x.r - y.r, x.i - y.i};
        break;
    }
    case 3: {
        cpx t1 = {a[1].r + a[2].r, a[1].i + a[2].i}, t2 = {a[1].r - a[2].r, a[1].i - a[2].i};
        cpx m = {a[0].r + C3 * t1.r, a[0].i + C3 * t1.i};
        a[0] = (cpx){a[0].r + t1.r, a[0].i + t1.i};
        /* -j S3 t2 */
        a[1] = (cpx){m.r + S3 * t2.i, m.i - S3 * t2.r};
        a[2] = (cpx){m.r - S3 * t2.i, m.i + S3 * t2.r};
        break;
    }
    case 4: {
        cpx t0 = {a[0].r + a[2].r, a[0].i + a[2].i}, t1 = {a[0].r - a[2].r, a[0].i - a[2].i};
        cpx t2 = {a[1].r + a[3].r, a[1].i + a[3].i}, t3 = {a[1].r - a[3].r, a[1].i - a[3].i};
        a[0] = (cpx){t0.r + t2.r, t0.i + t2.i};
        a[2] = (cpx){t0.r - t2.r, t0.i - t2.i};
        a[1] = (cpx){t1.r + t3.i, t1.i - t3.r};
        a[3] = (cpx){t1.r - t3.i, t1.i + t3.r};
        break;
    }
    case 5: {
        cpx b1 = {a[1].r + a[4].r, a[1].i + a[4].i}, d1 = {a[1].r - a[4].r, a[1].i - a[4].i};
        cpx b2 = {a[2].r + a[3].r, a[2].i + a[3].i}, d2 = {a[2].r - a[3].r, a[2].i - a[3].i};
        cpx x0 = a[0];
        cpx m1 = {x0.r + C51 * b1.r + C52 * b2.r, x0.i + C51 * b1.i + C52 * b2.i};
        cpx m2 = {x0.r + C52 * b1.r + C51 * b2.r, x0.i + C52 * b1.i + C51 * b2.i};
        cpx n1 = {S51 * d1.r + S52 * d2.r, S51 * d1.i + S52 * d2.i};   /* times -j below */
        cpx n2 = {S52 * d1.r - S51 * d2.r, S52 * d1.i - S51 * d2.i};
        a[0] = (cpx){x0.r + b1.r + b2.r, x0.i + b1.i + b2.i};
        a[1] = (cpx){m1.r + n1.i, m1.i - n1.r};
        a[4] = (cpx){m1.r - n1.i, m1.i + n1.r};
        a[2] = (cpx){m2.r + n2.i, m2.i - n2.r};
        a[3] = (cpx){m2.r - n2.i, m2.i + n2.r};
        break;
    }
    case 8: {
        cpx e[4] = {a[0], a[2], a[4], a[6]}, o[4] = {a[1], a[3], a[5], a[7]};
        dft(4, e);
        dft(4, o);
        /* o[k] *= W8^k */
        o[1] = (cpx){R2 * (o[1].r + o[1].i), R2 * (o[1].i - o[1].r)};
        o[2] = (cpx){o[2].i, -o[2].r};
        o[3] = (cpx){R2 * (o[3].i - o[3].r), -R2 * (o[3].r + o[3].i)};
        for (int k = 0; k < 4; k++) {
            a[k] = (cpx){e[k].r + o[k].r, e[k].i + o[k].i};
            a[k + 4] = (cpx){e[k].r - o[k].r, e[k].i - o[k].i};
        }
        break;
    }
    }
}

static void pass(const struct fft_stage *st, const cpx *x, cpx *y, int cin, int cout)
{
    int r = st->r, m = st->m, s = st->s;
    const cpx *tw = (const cpx *)st->tw;
    for (int p = 0; p < m; p++)
        for (int q = 0; q < s; q++) {
            cpx a[8];
            for (int k = 0; k < r; k++) {
                a[k] = x[q + s * (p + m * k)];
                if (cin) a[k].i = -a[k].i;
            }
            dft(r, a);
            for (int j = 0; j < r; j++) {
                cpx v = a[j];
                if (j && m > 1) {
                    cpx t = tw[p * (r - 1) + j - 1];
                    v = (cpx){v.r * t.r - v.i * t.i, v.r * t.i + v.i * t.r};
                }
                if (cout) v.i = -v.i;
                y[q + s * (r * p + j)] = v;
            }
        }
}

void fft_scalar_run(const dsp_fft_plan *p, const void *in, int itype, void *out, int otype,
                    int inverse, float scale, void *work)
{
    int nc = p->nc;
    cpx *w[2] = {(cpx *)work, (cpx *)((char *)work + 8 * (size_t)nc + 64)};
    const cpx *src = in;
    if (itype == 1) {
        const int16_t *s16 = in;
        for (int i = 0; i < nc; i++)
            w[1][i] = (cpx){s16[2 * i], s16[2 * i + 1]};
        src = w[1];
    }
    int cur = 0;
    for (int k = 0; k < p->ns; k++) {
        int last = k == p->ns - 1;
        cpx *dst = last && otype == 0 ? (cpx *)out : w[cur];
        pass(&p->st[k], src, dst, inverse && k == 0, inverse && last);
        src = dst;
        cur ^= 1;
    }
    if (otype == 1) {
        int16_t *o = out;
        const float *f = (const float *)src;
        for (int i = 0; i < 2 * nc; i++) {
            float v = nearbyintf(f[i] * scale);
            o[i] = v > 32767.f ? 32767 : v < -32768.f ? -32768 : (int16_t)v;
        }
    }
}
