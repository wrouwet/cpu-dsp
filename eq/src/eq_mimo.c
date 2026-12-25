/* MIMO equalization per resource element: ZF, MMSE and their IRC
 * variants for n_rx in {1,2,4,8} and 1..4 layers.
 *
 * All arithmetic runs across REs: lane i of every vector is RE i (per-RE
 * channel) or group i (shared channel), so the per-RE linear algebra is
 * written as for scalars and compiles to q-form NEON ops with no shuffles.
 * The kernels are instantiated per (n_rx, n_layers, algorithm, IRC) so that
 * every loop over antennas and layers unrolls and all matrices live in
 * registers.
 *
 * Per RE (sc_per_h = 1): A = H^H H (+ s2 I), z = H^H y, A = L D L^H
 * (unit lower L, no square roots), x = A^-1 z by forward/back substitution,
 * q = diag(A^-1) from M = L^-1 (q_i = sum_k |M_ki|^2 / d_k). One layer is
 * maximum ratio combining.
 * Shared channel (sc_per_h = 4m): W = diag(1/mu) A^-1 H^H for four groups
 * at a time, then x = W y for each RE of the group with by-element FMAs.
 * IRC: the noise covariance R = C C^H is whitened, y' = C^-1 y,
 * H' = C^-1 H, then the white-noise algorithm runs with s2 = 1.
 */
#include <math.h>
#include <stddef.h>
#include <string.h>
#include "dsp/eq.h"
#include "eq_vec.h"
#include "eq_internal.h"

#if EQ_NEON
#define UNR _Pragma("GCC unroll 16")   /* every matrix in registers */
#else
#define UNR                            /* portable build: compile time first */
#endif
#define MAXR 8
#define MAXL 4
#define MAXU 4   /* max RE vectors interleaved per step */

#define D_REL 9.5367431640625e-7f   /* 2^-20: LDL pivot floor relative to a_jj
                                       (caps ZF noise enhancement at 60 dB) */
#define D_ABS 1e-30f
#define MU_FLOOR 9.5367431640625e-7f /* MMSE: nvar <= 2^20 */

struct kargs {
    const float *y[MAXR];
    const float *h[MAXR * MAXL];
    float *x[MAXL];
    float *nv[MAXL];
    float s2;
    int S;               /* sc_per_h (grouped kernels) */
    /* IRC: whitening matrices C^-1, NR*NR floats per covariance group:
     * real diagonal [0..NR), then (re, im) of (i, j), i > j, row by row */
    const float *lw;
    int spr;             /* sc_per_rnn */
    int re0;             /* RE offset of y[.][0] from the start of lw's group 0 */
    /* 3-4 layers: generated solve phase (eq_a55_l<L>_<algo>_b) or NULL,
     * and its RE vectors per iteration */
    void (*phase_b)(const struct kargs *, int, float *);
    int phase_bu;
};

/* ---- building blocks (constant NR/NL after inlining) ---------------- */

/* u = C^-1 v in place; C^-1 lower triangular with real diagonal; the
 * coefficients come from lane pointers p[0..3], or p[0] for all lanes. */
AI vf coef(const float *const p[4], int same, int off)
{
    if (same)
        return vf_ld1r(p[0] + off);
    return vf_set(p[0][off], p[1][off], p[2][off], p[3][off]);
}

AI void whiten(const int NR, const float *const p[4], const int same, vf *vr, vf *vi, int stride)
{
    UNR for (int i = NR - 1; i >= 0; i--) {
        vf d = coef(p, same, i);
        vf ur = vf_mul(vr[i * stride], d), ui = vf_mul(vi[i * stride], d);
        UNR for (int j = 0; j < i; j++) {
            int o = NR + 2 * (i * (i - 1) / 2 + j);
            vf cr = coef(p, same, o), ci = coef(p, same, o + 1);
            ur = vf_fma(ur, cr, vr[j * stride]);
            ur = vf_fms(ur, ci, vi[j * stride]);
            ui = vf_fma(ui, cr, vi[j * stride]);
            ui = vf_fma(ui, ci, vr[j * stride]);
        }
        vr[i * stride] = ur;
        vi[i * stride] = ui;
    }
}

/* LDL^H of A (diag ad, strictly lower ar/ai), A = H^H H [+ s2 I]. */
AI void ldl(const int NL, vf ad[MAXL], vf ar[MAXL][MAXL], vf ai[MAXL][MAXL],
            vf lr[MAXL][MAXL], vf li[MAXL][MAXL], vf rd[MAXL])
{
    vf tr[MAXL][MAXL], ti[MAXL][MAXL];
    const vf drel = vf_dup(D_REL), dabs = vf_dup(D_ABS);
    UNR for (int j = 0; j < NL; j++) {
        vf dj = ad[j];
        UNR for (int k = 0; k < j; k++) {
            dj = vf_fms(dj, lr[j][k], tr[j][k]);
            dj = vf_fms(dj, li[j][k], ti[j][k]);
        }
        dj = vf_max(dj, vf_max(vf_mul(ad[j], drel), dabs));
        rd[j] = vf_recip2(dj);
        UNR for (int i = j + 1; i < NL; i++) {
            vf t_r = ar[i][j], t_i = ai[i][j];
            UNR for (int k = 0; k < j; k++) {
                t_r = vf_fms(t_r, tr[i][k], lr[j][k]);
                t_r = vf_fms(t_r, ti[i][k], li[j][k]);
                t_i = vf_fms(t_i, ti[i][k], lr[j][k]);
                t_i = vf_fma(t_i, tr[i][k], li[j][k]);
            }
            tr[i][j] = t_r;
            ti[i][j] = t_i;
            lr[i][j] = vf_mul(t_r, rd[j]);
            li[i][j] = vf_mul(t_i, rd[j]);
        }
    }
}

/* x = A^-1 b in place (b in wr/wi). */
AI void ldl_solve(const int NL, vf lr[MAXL][MAXL], vf li[MAXL][MAXL], const vf rd[MAXL],
                  vf wr[MAXL], vf wi[MAXL])
{
    UNR for (int i = 1; i < NL; i++)
        UNR for (int k = 0; k < i; k++) {   /* w_i -= l_ik w_k */
            wr[i] = vf_fms(wr[i], lr[i][k], wr[k]);
            wr[i] = vf_fma(wr[i], li[i][k], wi[k]);
            wi[i] = vf_fms(wi[i], lr[i][k], wi[k]);
            wi[i] = vf_fms(wi[i], li[i][k], wr[k]);
        }
    UNR for (int i = 0; i < NL; i++) {
        wr[i] = vf_mul(wr[i], rd[i]);
        wi[i] = vf_mul(wi[i], rd[i]);
    }
    UNR for (int i = NL - 2; i >= 0; i--)
        UNR for (int k = i + 1; k < NL; k++) {   /* w_i -= conj(l_ki) w_k */
            wr[i] = vf_fms(wr[i], lr[k][i], wr[k]);
            wr[i] = vf_fms(wr[i], li[k][i], wi[k]);
            wi[i] = vf_fms(wi[i], lr[k][i], wi[k]);
            wi[i] = vf_fma(wi[i], li[k][i], wr[k]);
        }
}

/* q_i = [A^-1]_ii = sum_{k>=i} |M_ki|^2 / d_k, M = L^-1. */
AI void ldl_diag(const int NL, vf lr[MAXL][MAXL], vf li[MAXL][MAXL], const vf rd[MAXL], vf q[MAXL])
{
    vf nr[MAXL][MAXL], ni[MAXL][MAXL];   /* N = -M below the diagonal */
    UNR for (int j = 0; j < NL; j++)
        UNR for (int i = j + 1; i < NL; i++) {
            vf mr = lr[i][j], mi = li[i][j];
            UNR for (int k = j + 1; k < i; k++) {   /* N_ij = l_ij - sum l_ik N_kj */
                mr = vf_fms(mr, lr[i][k], nr[k][j]);
                mr = vf_fma(mr, li[i][k], ni[k][j]);
                mi = vf_fms(mi, lr[i][k], ni[k][j]);
                mi = vf_fms(mi, li[i][k], nr[k][j]);
            }
            nr[i][j] = mr;
            ni[i][j] = mi;
        }
    UNR for (int i = 0; i < NL; i++) {
        if (i == NL - 1) {
            q[i] = rd[i];
            break;
        }
        vf acc = vf_dup(0);
        UNR for (int k = i + 1; k < NL; k++) {
            vf m2 = vf_fma(vf_mul(nr[k][i], nr[k][i]), ni[k][i], ni[k][i]);
            acc = k == i + 1 ? vf_mul(m2, rd[k]) : vf_fma(acc, m2, rd[k]);
        }
        q[i] = vf_add(acc, rd[i]);
    }
}

/* Gram matrix of H (NR x NL, hr[r*NL+l]); diagonal real. */
AI void gram(const int NR, const int NL, const vf *hr, const vf *hi,
             vf ad[MAXL], vf ar[MAXL][MAXL], vf ai[MAXL][MAXL])
{
    UNR for (int i = 0; i < NL; i++) {
        vf d = vf_mul(hr[i], hr[i]);
        d = vf_fma(d, hi[i], hi[i]);
        UNR for (int r = 1; r < NR; r++) {
            d = vf_fma(d, hr[r * NL + i], hr[r * NL + i]);
            d = vf_fma(d, hi[r * NL + i], hi[r * NL + i]);
        }
        ad[i] = d;
        UNR for (int j = 0; j < i; j++) {   /* A_ij = sum conj(h_ri) h_rj */
            vf sr = vf_mul(hr[i], hr[j]), si = vf_mul(hr[i], hi[j]);
            sr = vf_fma(sr, hi[i], hi[j]);
            si = vf_fms(si, hi[i], hr[j]);
            UNR for (int r = 1; r < NR; r++) {
                const vf air = hr[r * NL + i], aii = hi[r * NL + i];
                const vf ajr = hr[r * NL + j], aji = hi[r * NL + j];
                sr = vf_fma(sr, air, ajr);
                sr = vf_fma(sr, aii, aji);
                si = vf_fma(si, air, aji);
                si = vf_fms(si, aii, ajr);
            }
            ar[i][j] = sr;
            ai[i][j] = si;
        }
    }
}

/* z = H^H y */
AI void matched(const int NR, const int NL, const vf *hr, const vf *hi, const vf *yr, const vf *yi,
                vf zr[MAXL], vf zi[MAXL])
{
    UNR for (int l = 0; l < NL; l++) {
        vf sr = vf_mul(hr[l], yr[0]), si = vf_mul(hr[l], yi[0]);
        sr = vf_fma(sr, hi[l], yi[0]);
        si = vf_fms(si, hi[l], yr[0]);
        UNR for (int r = 1; r < NR; r++) {
            sr = vf_fma(sr, hr[r * NL + l], yr[r]);
            sr = vf_fma(sr, hi[r * NL + l], yi[r]);
            si = vf_fma(si, hr[r * NL + l], yi[r]);
            si = vf_fms(si, hi[r * NL + l], yr[r]);
        }
        zr[l] = sr;
        zi[l] = si;
    }
}

/* Unbiasing and noise variance from q = diag(A^-1); scales (xr, xi) by
 * 1/mu for MMSE. */
AI void finish(const int MMSE, vf s2, vf q, vf *xr, vf *xi, vf *nv)
{
    if (MMSE) {
        vf mu = vf_max(vf_sub(vf_dup(1.0f), vf_mul(s2, q)), vf_dup(MU_FLOOR));
        vf inv = vf_recip(mu);
        *xr = vf_mul(*xr, inv);
        *xi = vf_mul(*xi, inv);
        *nv = vf_sub(inv, vf_dup(1.0f));
    } else {
        *nv = vf_mul(s2, q);
    }
}

/* ---- per-RE kernel ---------------------------------------------------- */

/* One RE vector: (yr, yi, hr, hi) -> (xr, xi, nv). */
AI void re_core(const int NR, const int NL, const int MMSE, vf s2,
                vf *yr, vf *yi, vf *hr, vf *hi, vf *xr, vf *xi, vf *nv)
{
    if (NL == 1) {
        vf zr[MAXL], zi[MAXL];
        matched(NR, 1, hr, hi, yr, yi, zr, zi);
        vf g = vf_mul(hr[0], hr[0]);
        g = vf_fma(g, hi[0], hi[0]);
        UNR for (int r = 1; r < NR; r++) {
            g = vf_fma(g, hr[r], hr[r]);
            g = vf_fma(g, hi[r], hi[r]);
        }
        vf rd = vf_recip(vf_max(g, vf_dup(D_ABS)));
        xr[0] = vf_mul(zr[0], rd);
        xi[0] = vf_mul(zi[0], rd);
        nv[0] = vf_mul(s2, rd);
        return;
    }
    vf ad[MAXL], ar[MAXL][MAXL], ai[MAXL][MAXL];
    vf lr[MAXL][MAXL], li[MAXL][MAXL], rd[MAXL], q[MAXL];
    gram(NR, NL, hr, hi, ad, ar, ai);
    matched(NR, NL, hr, hi, yr, yi, xr, xi);
    if (MMSE)
        UNR for (int l = 0; l < NL; l++)
            ad[l] = vf_add(ad[l], s2);
    ldl(NL, ad, ar, ai, lr, li, rd);
    ldl_solve(NL, lr, li, rd, xr, xi);
    ldl_diag(NL, lr, li, rd, q);
    UNR for (int l = 0; l < NL; l++)
        finish(MMSE, s2, q[l], &xr[l], &xi[l], &nv[l]);
}

/* U RE vectors per step: all loads, then the U independent computations
 * (which the compiler interleaves to hide latency on in-order cores), then
 * all stores. */
AI void kern_re(const int NR, const int NL, const int MMSE, const int IRC, const int U,
                const struct kargs *a, int nvec)
{
    const vf s2 = vf_dup(IRC ? 1.0f : a->s2);
    const float *yp[MAXR], *hp[MAXR * MAXL];
    float *xp[MAXL], *np[MAXL];
    UNR for (int r = 0; r < NR; r++)
        yp[r] = a->y[r];
    UNR for (int k = 0; k < NR * NL; k++)
        hp[k] = a->h[k];
    UNR for (int l = 0; l < NL; l++) {
        xp[l] = a->x[l];
        np[l] = a->nv[l];
    }
    const float *lw = a->lw;
    int rem = 0;
    if (IRC) {
        lw += (size_t)(a->re0 / a->spr) * NR * NR;
        rem = a->spr - a->re0 % a->spr;
    }
    int v = 0;
    if (NL >= 3 && !IRC) {
        /* Two phases per chunk of RE vectors, through a stack buffer: (1)
         * loads, Gram matrix and matched filter, (2) LDL^H, solve, noise
         * (generated assembly where available: a->phase_b). Each phase fits
         * the 32 vector registers; fused, the compiler spilled heavily.
         * Buffer layout per RE vector (q registers): diagonal, strictly lower
         * real parts row by row, imaginary parts, z real, z imaginary. */
        enum { CHV = 8, NA = MAXL + MAXL * (MAXL - 1) + 2 * MAXL };
        const int P = NL * (NL - 1) / 2, na = NL + 2 * P + 2 * NL;
        vf buf[CHV * NA];
        for (; v < nvec; v += CHV) {
            const int m = nvec - v < CHV ? nvec - v : CHV;
            for (int u = 0; u < m; u++) {
                const size_t o = 8 * (size_t)(v + u);
                vf yr[MAXR], yi[MAXR], hr[MAXR * MAXL], hi[MAXR * MAXL];
                UNR for (int r = 0; r < NR; r++) {
                    vf_ld2(yp[r] + o, &yr[r], &yi[r]);
                    UNR for (int l = 0; l < NL; l++)
                        vf_ld2(hp[r * NL + l] + o, &hr[r * NL + l], &hi[r * NL + l]);
                }
                vf ad[MAXL], ar[MAXL][MAXL], ai[MAXL][MAXL], zr[MAXL], zi[MAXL];
                gram(NR, NL, hr, hi, ad, ar, ai);
                matched(NR, NL, hr, hi, yr, yi, zr, zi);
                vf *bq = buf + u * na;
                int p = 0;
                UNR for (int l = 0; l < NL; l++) {
                    bq[l] = MMSE ? vf_add(ad[l], s2) : ad[l];
                    bq[NL + 2 * P + l] = zr[l];
                    bq[NL + 2 * P + NL + l] = zi[l];
                    UNR for (int j = 0; j < l; j++, p++) {
                        bq[NL + p] = ar[l][j];
                        bq[NL + P + p] = ai[l][j];
                    }
                }
            }
            int done = 0;
            if (a->phase_b && a->phase_bu <= m) {
                struct kargs b = *a;
                UNR for (int l = 0; l < NL; l++) {
                    b.x[l] = xp[l] + 8 * (size_t)v;
                    b.nv[l] = np[l] + 4 * (size_t)v;
                }
                done = m - m % a->phase_bu;
                a->phase_b(&b, done, (float *)buf);
            }
            for (int u = done; u < m; u++) {
                const vf *bq = buf + u * na;
                vf ad[MAXL], ar[MAXL][MAXL], ai[MAXL][MAXL], xr[MAXL], xi[MAXL], nv[MAXL];
                vf lr[MAXL][MAXL], li[MAXL][MAXL], rd[MAXL], q[MAXL];
                int p = 0;
                UNR for (int l = 0; l < NL; l++) {
                    ad[l] = bq[l];
                    xr[l] = bq[NL + 2 * P + l];
                    xi[l] = bq[NL + 2 * P + NL + l];
                    UNR for (int j = 0; j < l; j++, p++) {
                        ar[l][j] = bq[NL + p];
                        ai[l][j] = bq[NL + P + p];
                    }
                }
                ldl(NL, ad, ar, ai, lr, li, rd);
                ldl_solve(NL, lr, li, rd, xr, xi);
                ldl_diag(NL, lr, li, rd, q);
                UNR for (int l = 0; l < NL; l++) {
                    finish(MMSE, s2, q[l], &xr[l], &xi[l], &nv[l]);
                    vf_st2(xp[l] + 8 * (size_t)(v + u), xr[l], xi[l]);
                    vf_st(np[l] + 4 * (size_t)(v + u), nv[l]);
                }
            }
        }
        return;
    }
    for (; v + U <= nvec; v += U) {
        vf yr[MAXU][MAXR], yi[MAXU][MAXR], hr[MAXU][MAXR * MAXL], hi[MAXU][MAXR * MAXL];
        vf xr[MAXU][MAXL], xi[MAXU][MAXL], nv[MAXU][MAXL];
        UNR for (int u = 0; u < U; u++) {
            const size_t o = 8 * (size_t)(v + u);
            UNR for (int r = 0; r < NR; r++) {
                vf_ld2(yp[r] + o, &yr[u][r], &yi[u][r]);
                UNR for (int l = 0; l < NL; l++)
                    vf_ld2(hp[r * NL + l] + o, &hr[u][r * NL + l], &hi[u][r * NL + l]);
            }
            if (IRC) {
                if (rem == 0) {
                    lw += NR * NR;
                    rem = a->spr;
                }
                rem -= 4;
                const float *p[4] = {lw, lw, lw, lw};
                whiten(NR, p, 1, yr[u], yi[u], 1);
                UNR for (int l = 0; l < NL; l++)
                    whiten(NR, p, 1, hr[u] + l, hi[u] + l, NL);
            }
            re_core(NR, NL, MMSE, s2, yr[u], yi[u], hr[u], hi[u], xr[u], xi[u], nv[u]);
        }
        UNR for (int u = 0; u < U; u++)
            UNR for (int l = 0; l < NL; l++) {
                vf_st2(xp[l] + 8 * (size_t)(v + u), xr[u][l], xi[u][l]);
                vf_st(np[l] + 4 * (size_t)(v + u), nv[u][l]);
            }
    }
    for (; v < nvec; v++) {   /* U > 1: remainder one vector at a time */
        const size_t o = 8 * (size_t)v;
        vf yr[MAXR], yi[MAXR], hr[MAXR * MAXL], hi[MAXR * MAXL], xr[MAXL], xi[MAXL], nv[MAXL];
        UNR for (int r = 0; r < NR; r++) {
            vf_ld2(yp[r] + o, &yr[r], &yi[r]);
            UNR for (int l = 0; l < NL; l++)
                vf_ld2(hp[r * NL + l] + o, &hr[r * NL + l], &hi[r * NL + l]);
        }
        if (IRC) {
            if (rem == 0) {
                lw += NR * NR;
                rem = a->spr;
            }
            rem -= 4;
            const float *p[4] = {lw, lw, lw, lw};
            whiten(NR, p, 1, yr, yi, 1);
            UNR for (int l = 0; l < NL; l++)
                whiten(NR, p, 1, hr + l, hi + l, NL);
        }
        re_core(NR, NL, MMSE, s2, yr, yi, hr, hi, xr, xi, nv);
        UNR for (int l = 0; l < NL; l++) {
            vf_st2(xp[l] + o, xr[l], xi[l]);
            vf_st(np[l] + 4 * (size_t)v, nv[l]);
        }
    }
}

/* ---- grouped kernel: four channel groups per step ------------------- */

AI void kern_grp(const int NR, const int NL, const int MMSE, const int IRC,
                 const struct kargs *a, int nblk)
{
    const vf s2 = vf_dup(IRC ? 1.0f : a->s2);
    const int S = a->S;
    /* local pointer copies: the stores below may alias *a as far as the
     * compiler knows, which made it reload every pointer per RE vector */
    const float *yp[MAXR];
    float *xp[MAXL], *np[MAXL];
    UNR for (int r = 0; r < NR; r++)
        yp[r] = a->y[r];
    UNR for (int l = 0; l < NL; l++) {
        xp[l] = a->x[l];
        np[l] = a->nv[l];
    }
    for (int b = 0; b < nblk; b++) {
        const size_t g0 = 4 * (size_t)b;
        vf hr[MAXR * MAXL], hi[MAXR * MAXL];
        UNR for (int k = 0; k < NR * NL; k++)
            vf_ld2(a->h[k] + 2 * g0, &hr[k], &hi[k]);
        const float *p[4];
        if (IRC) {
            UNR for (int j = 0; j < 4; j++)
                p[j] = a->lw + (size_t)((a->re0 + (g0 + j) * S) / a->spr) * NR * NR;
            UNR for (int l = 0; l < NL; l++)
                whiten(NR, p, 0, hr + l, hi + l, NL);
        }
        /* W[l][r] */
        vf wr[MAXL][MAXR], wi[MAXL][MAXR], nv[MAXL];
        if (NL == 1) {
            vf g = vf_mul(hr[0], hr[0]);
            g = vf_fma(g, hi[0], hi[0]);
            UNR for (int r = 1; r < NR; r++) {
                g = vf_fma(g, hr[r], hr[r]);
                g = vf_fma(g, hi[r], hi[r]);
            }
            vf rd = vf_recip(vf_max(g, vf_dup(D_ABS)));
            UNR for (int r = 0; r < NR; r++) {
                wr[0][r] = vf_mul(hr[r], rd);
                wi[0][r] = vf_neg(vf_mul(hi[r], rd));
            }
            nv[0] = vf_mul(s2, rd);
        } else {
            vf ad[MAXL], ar[MAXL][MAXL], ai[MAXL][MAXL];
            vf lr[MAXL][MAXL], li[MAXL][MAXL], rd[MAXL], q[MAXL];
            gram(NR, NL, hr, hi, ad, ar, ai);
            if (MMSE)
                UNR for (int l = 0; l < NL; l++)
                    ad[l] = vf_add(ad[l], s2);
            ldl(NL, ad, ar, ai, lr, li, rd);
            ldl_diag(NL, lr, li, rd, q);
            vf sc[MAXL];
            UNR for (int l = 0; l < NL; l++) {
                vf one = vf_dup(1.0f), dum = one;
                sc[l] = one;
                finish(MMSE, s2, q[l], &sc[l], &dum, &nv[l]);
            }
            UNR for (int r = 0; r < NR; r++) {
                vf br[MAXL], bi[MAXL];
                UNR for (int l = 0; l < NL; l++) {
                    br[l] = hr[r * NL + l];
                    bi[l] = vf_neg(hi[r * NL + l]);
                }
                ldl_solve(NL, lr, li, rd, br, bi);
                UNR for (int l = 0; l < NL; l++) {
                    wr[l][r] = MMSE ? vf_mul(br[l], sc[l]) : br[l];
                    wi[l][r] = MMSE ? vf_mul(bi[l], sc[l]) : bi[l];
                }
            }
        }
        if (IRC) {   /* W = W' C^-1: W_lr = sum_{j>=r} W'_lj c_jr */
            UNR for (int l = 0; l < NL; l++)
                UNR for (int r = 0; r < NR; r++) {
                    vf d = coef(p, 0, r);
                    vf tr = vf_mul(wr[l][r], d), ti = vf_mul(wi[l][r], d);
                    UNR for (int j = r + 1; j < NR; j++) {
                        int o = NR + 2 * (j * (j - 1) / 2 + r);
                        vf cr = coef(p, 0, o), ci = coef(p, 0, o + 1);
                        tr = vf_fma(tr, wr[l][j], cr);
                        tr = vf_fms(tr, wi[l][j], ci);
                        ti = vf_fma(ti, wr[l][j], ci);
                        ti = vf_fma(ti, wi[l][j], cr);
                    }
                    wr[l][r] = tr;
                    wi[l][r] = ti;
                }
        }
        /* W and nvar of the four groups to a small buffer, then the apply
         * loop per group with replicated loads (LD1R, load pipe only): the
         * by-element FMLA form needed all of W in registers (2 NL NR
         * vectors, 32 for 4x4) and spilled. Layout: coefficient k of lane j
         * at wb[4 k + j]; k = wr(l, r), wi(l, r), then nvar(l). */
        float wb[4 * (2 * MAXL * MAXR + MAXL)];
        UNR for (int l = 0; l < NL; l++) {
            UNR for (int r = 0; r < NR; r++) {
                vf_st(wb + 4 * (l * NR + r), wr[l][r]);
                vf_st(wb + 4 * (NL * NR + l * NR + r), wi[l][r]);
            }
            vf_st(wb + 4 * (2 * NL * NR + l), nv[l]);
        }
        for (int j = 0; j < 4; j++) {
            vf cr[MAXL][MAXR], ci[MAXL][MAXR], nvj[MAXL];
            UNR for (int l = 0; l < NL; l++) {
                UNR for (int r = 0; r < NR; r++) {
                    cr[l][r] = vf_ld1r(wb + 4 * (l * NR + r) + j);
                    ci[l][r] = vf_ld1r(wb + 4 * (NL * NR + l * NR + r) + j);
                }
                nvj[l] = vf_ld1r(wb + 4 * (2 * NL * NR + l) + j);
            }
            for (int t = 0; t < S; t += 4) {
                const size_t re = (g0 + j) * S + t;
                vf yr[MAXR], yi[MAXR];
                UNR for (int r = 0; r < NR; r++)
                    vf_ld2(yp[r] + 2 * re, &yr[r], &yi[r]);
                UNR for (int l = 0; l < NL; l++) {
                    vf xr = vf_mul(yr[0], cr[l][0]), xi = vf_mul(yi[0], cr[l][0]);
                    xr = vf_fms(xr, yi[0], ci[l][0]);
                    xi = vf_fma(xi, yr[0], ci[l][0]);
                    UNR for (int r = 1; r < NR; r++) {
                        xr = vf_fma(xr, yr[r], cr[l][r]);
                        xr = vf_fms(xr, yi[r], ci[l][r]);
                        xi = vf_fma(xi, yi[r], cr[l][r]);
                        xi = vf_fma(xi, yr[r], ci[l][r]);
                    }
                    vf_st2(xp[l] + 2 * re, xr, xi);
                    vf_st(np[l] + re, nvj[l]);
                }
            }
        }
    }
}

/* ---- instantiation and dispatch --------------------------------------- */

_Static_assert(offsetof(struct kargs, h) == 64 && offsetof(struct kargs, x) == 320 &&
               offsetof(struct kargs, nv) == 352 && offsetof(struct kargs, s2) == 384,
               "struct kargs layout is hard-coded in eq_a55.S (eq/tools/gen_eq_a55.py)");

EQ_HIDDEN int eq_use_asm = 1;

#if EQ_NEON && defined(EQ_HAVE_A55)
/* generated assembly: per-RE kernels, white noise, U RE vectors per loop */
#define EQ_A55(R, L, M, U, f) EQ_HIDDEN void f(const struct kargs *, int);
#include "eq_a55.h"
#undef EQ_A55
static const struct { unsigned char nr, nl, mmse, u; void (*f)(const struct kargs *, int); } a55tab[] = {
#define EQ_A55(R, L, M, U, f) {R, L, M, U, f},
#include "eq_a55.h"
#undef EQ_A55
};
#define EQ_A55(R, L, M, U, f)
#define EQ_A55B(L, M, U, f) EQ_HIDDEN void f(const struct kargs *, int, float *);
#include "eq_a55.h"
#undef EQ_A55B
static const struct { unsigned char nl, mmse, u; void (*f)(const struct kargs *, int, float *); } a55btab[] = {
#define EQ_A55B(L, M, U, f) {L, M, U, f},
#include "eq_a55.h"
#undef EQ_A55B
    {0, 0, 0, 0}
};
#undef EQ_A55
#endif

typedef void (*kern_fn)(const struct kargs *, int);

/* RE vectors interleaved per step in the per-RE kernels (register budget) */
#define UNROLL(R, L) ((R) * (L) <= 1 ? 4 : (R) * (L) <= 4 ? 2 : 1)
#define INST(R, L, M, I)                                                              \
    static void kre_##R##_##L##_##M##_##I(const struct kargs *a, int n) { kern_re(R, L, M, I, UNROLL(R, L), a, n); } \
    static void kgr_##R##_##L##_##M##_##I(const struct kargs *a, int n) { kern_grp(R, L, M, I, a, n); }
#define INST_RL(R, L) INST(R, L, 0, 0) INST(R, L, 1, 0) INST(R, L, 0, 1) INST(R, L, 1, 1)
INST_RL(1, 1)
INST_RL(2, 1) INST_RL(2, 2)
INST_RL(4, 1) INST_RL(4, 2) INST_RL(4, 3) INST_RL(4, 4)
INST_RL(8, 1) INST_RL(8, 2) INST_RL(8, 3) INST_RL(8, 4)

#define ENT(R, L) {{{kre_##R##_##L##_0_0, kre_##R##_##L##_0_1}, {kre_##R##_##L##_1_0, kre_##R##_##L##_1_1}}, \
                   {{kgr_##R##_##L##_0_0, kgr_##R##_##L##_0_1}, {kgr_##R##_##L##_1_0, kgr_##R##_##L##_1_1}}}
/* [nr index][layers-1][grouped][mmse][irc] */
static const kern_fn ktab[4][4][2][2][2] = {
    {ENT(1, 1)},
    {ENT(2, 1), ENT(2, 2)},
    {ENT(4, 1), ENT(4, 2), ENT(4, 3), ENT(4, 4)},
    {ENT(8, 1), ENT(8, 2), ENT(8, 3), ENT(8, 4)},
};

static int nr_index(int n_rx)
{
    switch (n_rx) {
    case 1: return 0;
    case 2: return 1;
    case 4: return 2;
    case 8: return 3;
    }
    return -1;
}

const char *dsp_eq_impl(void) { return EQ_NEON ? "neon" : "scalar"; }

/* Whitening matrices C^-1 (R = C C^H) of four covariance groups at once,
 * lanes = groups: R + load I = L D L^H (unit lower L, as ldl() but n_rx
 * wide), C^-1 = D^-1/2 L^-1. load = 1e-6 tr(R)/n keeps a singular estimate
 * usable. Lane j reads rnn[j] and writes lw[j] (NR*NR floats, the layout of
 * struct kargs). */
AI void whiten_prep(const int NR, const float *const rnn[4], float *const lw[4])
{
    vf dg[MAXR], rr[MAXR][MAXR], ri[MAXR][MAXR];
    vf tr = vf_dup(0);
    UNR for (int i = 0; i < NR; i++) {
        const int o = 2 * (i * NR + i);
        dg[i] = vf_set(rnn[0][o], rnn[1][o], rnn[2][o], rnn[3][o]);
        tr = vf_add(tr, dg[i]);
        UNR for (int j = 0; j < i; j++) {
            const int q = 2 * (i * NR + j);
            rr[i][j] = vf_set(rnn[0][q], rnn[1][q], rnn[2][q], rnn[3][q]);
            ri[i][j] = vf_set(rnn[0][q + 1], rnn[1][q + 1], rnn[2][q + 1], rnn[3][q + 1]);
        }
    }
    const vf load = vf_fma(vf_dup(1e-30f), tr, vf_dup(1e-6f / NR));
    vf lr[MAXR][MAXR], li[MAXR][MAXR], tr_[MAXR][MAXR], ti_[MAXR][MAXR], rd[MAXR], d[MAXR];
    UNR for (int j = 0; j < NR; j++) {
        vf dj = vf_add(dg[j], load);
        UNR for (int k = 0; k < j; k++) {
            dj = vf_fms(dj, lr[j][k], tr_[j][k]);
            dj = vf_fms(dj, li[j][k], ti_[j][k]);
        }
        d[j] = vf_max(dj, load);
        rd[j] = vf_recip2(d[j]);
        UNR for (int i = j + 1; i < NR; i++) {
            vf t_r = rr[i][j], t_i = ri[i][j];
            UNR for (int k = 0; k < j; k++) {
                t_r = vf_fms(t_r, tr_[i][k], lr[j][k]);
                t_r = vf_fms(t_r, ti_[i][k], li[j][k]);
                t_i = vf_fms(t_i, ti_[i][k], lr[j][k]);
                t_i = vf_fma(t_i, tr_[i][k], li[j][k]);
            }
            tr_[i][j] = t_r;
            ti_[i][j] = t_i;
            lr[i][j] = vf_mul(t_r, rd[j]);
            li[i][j] = vf_mul(t_i, rd[j]);
        }
    }
    /* N = -(L^-1) below the diagonal; C^-1_ij = -rsd_i N_ij, C^-1_ii = rsd_i */
    vf nr_[MAXR][MAXR], ni_[MAXR][MAXR], rs[MAXR];
    UNR for (int j = 0; j < NR; j++)
        UNR for (int i = j + 1; i < NR; i++) {
            vf mr = lr[i][j], mi = li[i][j];
            UNR for (int k = j + 1; k < i; k++) {
                mr = vf_fms(mr, lr[i][k], nr_[k][j]);
                mr = vf_fma(mr, li[i][k], ni_[k][j]);
                mi = vf_fms(mi, lr[i][k], ni_[k][j]);
                mi = vf_fms(mi, li[i][k], nr_[k][j]);
            }
            nr_[i][j] = mr;
            ni_[i][j] = mi;
        }
    float t[4];
    UNR for (int i = 0; i < NR; i++) {
        rs[i] = vf_rsqrt(d[i]);
        vf_lanes(rs[i], t);
        for (int g = 0; g < 4; g++)
            lw[g][i] = t[g];
        vf nrs = vf_neg(rs[i]);
        UNR for (int j = 0; j < i; j++) {
            const int o = NR + 2 * (i * (i - 1) / 2 + j);
            vf_lanes(vf_mul(nr_[i][j], nrs), t);
            for (int g = 0; g < 4; g++)
                lw[g][o] = t[g];
            vf_lanes(vf_mul(ni_[i][j], nrs), t);
            for (int g = 0; g < 4; g++)
                lw[g][o + 1] = t[g];
        }
    }
}

#define WPREP(R) static void wprep_##R(const float *const rnn[4], float *const lw[4]) { whiten_prep(R, rnn, lw); }
WPREP(1) WPREP(2) WPREP(4) WPREP(8)

static void whitening4(int n, const float *rnn, int ng, float *lw)
{
    void (*f)(const float *const[4], float *const[4]) =
        n == 1 ? wprep_1 : n == 2 ? wprep_2 : n == 4 ? wprep_4 : wprep_8;
    for (int g = 0; g < ng; g += 4) {
        const float *rp[4];
        float *lp[4], dummy[4][MAXR * MAXR];
        for (int j = 0; j < 4; j++) {
            int gg = g + j < ng ? g + j : ng - 1;
            rp[j] = rnn + 2 * (size_t)n * n * gg;
            lp[j] = g + j < ng ? lw + (size_t)(g + j) * n * n : dummy[j];
        }
        f(rp, lp);
    }
}

#define CH 32   /* REs per chunk of the generic path */

/* Generic path for any sc_per_h and for tails: per-RE kernel on copies
 * with the channel expanded to one matrix per RE. */
static void run_expanded(kern_fn k, const struct kargs *a0, int NR, int NL, int S,
                         int re_off, int n)
{
    float yb[MAXR][2 * CH], hb[MAXR * MAXL][2 * CH], xb[MAXL][2 * CH], nb[MAXL][CH];
    struct kargs a = *a0;
    for (int c = 0; c < n; c += CH) {
        int m = n - c < CH ? n - c : CH, mv = (m + 3) & ~3;
        int base = re_off + c;
        for (int r = 0; r < NR; r++) {
            memcpy(yb[r], a0->y[r] + 2 * (size_t)base, 8 * (size_t)m);
            memset(yb[r] + 2 * m, 0, 8 * (size_t)(mv - m));
            a.y[r] = yb[r];
        }
        for (int q = 0; q < NR * NL; q++) {
            for (int i = 0; i < mv; i++) {
                int g = (base + (i < m ? i : m - 1)) / S;
                hb[q][2 * i] = a0->h[q][2 * g];
                hb[q][2 * i + 1] = a0->h[q][2 * g + 1];
            }
            a.h[q] = hb[q];
        }
        for (int l = 0; l < NL; l++) {
            a.x[l] = xb[l];
            a.nv[l] = nb[l];
        }
        a.re0 = a0->re0 + base;
        k(&a, mv / 4);
        for (int l = 0; l < NL; l++) {
            memcpy(a0->x[l] + 2 * (size_t)base, xb[l], 8 * (size_t)m);
            memcpy(a0->nv[l] + base, nb[l], 4 * (size_t)m);
        }
    }
}

/* Equalize REs [0, n) of the arrays in a (offsets already applied; h is
 * indexed from group 0 = RE 0, which starts a group). */
static void run_span(const struct kargs *a, int NR, int NL, int mmse, int irc, int S, int n)
{
    int ri = nr_index(NR);
    kern_fn kre = ktab[ri][NL - 1][0][mmse][irc];
    int done = 0;
    if (S == 1) {
        int nvec = n / 4, dv = 0;
#if EQ_NEON && defined(EQ_HAVE_A55)
        if (!irc && eq_use_asm)
            for (unsigned k = 0; k < sizeof a55tab / sizeof a55tab[0]; k++)
                if (a55tab[k].nr == NR && a55tab[k].nl == NL && a55tab[k].mmse == mmse) {
                    dv = nvec - nvec % a55tab[k].u;
                    if (dv)
                        a55tab[k].f(a, dv);
                    break;
                }
#endif
        if (dv < nvec) {
            struct kargs b = *a;
            for (int r = 0; r < NR; r++)
                b.y[r] += 8 * (size_t)dv;
            for (int q = 0; q < NR * NL; q++)
                b.h[q] += 8 * (size_t)dv;
            for (int l = 0; l < NL; l++) {
                b.x[l] += 8 * (size_t)dv;
                b.nv[l] += 4 * (size_t)dv;
            }
            b.re0 += 4 * dv;
            kre(&b, nvec - dv);
        }
        done = n & ~3;
    } else if (S % 4 == 0) {
        int nblk = n / (4 * S);
        ktab[ri][NL - 1][1][mmse][irc](a, nblk);
        done = nblk * 4 * S;
    }
    if (done < n)
        run_expanded(kre, a, NR, NL, S, done, n - done);
}

#define RNN_CHUNK 16   /* covariance groups per whitening chunk */

int dsp_eq_mimo(const struct dsp_eq_cfg *cfg, int n_re,
                const dsp_cf32_t *const y_[], const dsp_cf32_t *const h_[],
                float noise_var, const dsp_cf32_t *rnn_,
                dsp_cf32_t *const x_[], float *const nvar[])
{
    const float *const *y = (const float *const *)y_, *const *h = (const float *const *)h_;
    float *const *x = (float *const *)x_;
    const float *rnn = (const float *)rnn_;
    const int NR = cfg->n_rx, NL = cfg->n_layers, S = cfg->sc_per_h, spr = cfg->sc_per_rnn;
    if (nr_index(NR) < 0 || NL < 1 || NL > MAXL || NL > NR || S < 1 || n_re < 0 ||
        (cfg->algo != DSP_EQ_ZF && cfg->algo != DSP_EQ_MMSE))
        return -1;
    if (spr && (spr < 0 || spr % 4 || spr % S || !rnn))
        return -1;
    const int mmse = cfg->algo == DSP_EQ_MMSE && NL > 1;
    struct kargs a;
    memset(&a, 0, sizeof a);
    a.s2 = noise_var;
    a.S = S;
    for (int r = 0; r < NR; r++)
        a.y[r] = y[r];
    for (int q = 0; q < NR * NL; q++)
        a.h[q] = h[q];
    for (int l = 0; l < NL; l++) {
        a.x[l] = x[l];
        a.nv[l] = nvar[l];
    }
#if EQ_NEON && defined(EQ_HAVE_A55)
    if (eq_use_asm)
        for (unsigned k = 0; a55btab[k].f; k++)
            if (a55btab[k].nl == NL && a55btab[k].mmse == mmse) {
                a.phase_b = a55btab[k].f;
                a.phase_bu = a55btab[k].u;
            }
#endif
    if (!spr) {
        run_span(&a, NR, NL, mmse, 0, S, n_re);
        return 0;
    }
    /* IRC: whitening matrices for RNN_CHUNK covariance groups at a time */
    float lw[RNN_CHUNK * MAXR * MAXR];
    a.spr = spr;
    a.lw = lw;
    const int chunk = RNN_CHUNK * spr;
    for (int c = 0; c < n_re; c += chunk) {
        int m = n_re - c < chunk ? n_re - c : chunk;
        int ng = (m + spr - 1) / spr;
        whitening4(NR, rnn + 2 * (size_t)NR * NR * (c / spr), ng, lw);
        struct kargs b = a;
        for (int r = 0; r < NR; r++)
            b.y[r] = y[r] + 2 * (size_t)c;
        for (int q = 0; q < NR * NL; q++)
            b.h[q] = h[q] + 2 * (size_t)(c / S);
        for (int l = 0; l < NL; l++) {
            b.x[l] = x[l] + 2 * (size_t)c;
            b.nv[l] = nvar[l] + c;
        }
        b.re0 = 0;
        run_span(&b, NR, NL, mmse, 1, S, m);
    }
    return 0;
}
