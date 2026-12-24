/* Double-precision reference equalizer and test utilities (tests only). */
#ifndef EQREF_H
#define EQREF_H
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef double complex cd;

static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static inline uint64_t rng_u64(void)
{
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return rng_s;
}
static inline double rng_uni(void) { return (rng_u64() >> 11) * (1.0 / 9007199254740992.0); }
static inline double rng_gauss(void)
{
    double u = rng_uni(), v = rng_uni();
    if (u < 1e-300)
        u = 1e-300;
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}
/* circular complex Gaussian of variance var */
static inline cd rng_cn(double var)
{
    double s = sqrt(var / 2);
    return s * rng_gauss() + I * s * rng_gauss();
}

/* Solve A X = B (n x n, m right-hand sides), partial pivoting; A, B
 * row-major, overwritten. Returns 0 if singular. */
static int ref_solve(int n, int m, cd *A, cd *B)
{
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++)
            if (cabs(A[r * n + c]) > cabs(A[p * n + c]))
                p = r;
        if (cabs(A[p * n + c]) == 0)
            return 0;
        for (int k = 0; k < n; k++) { cd t = A[c * n + k]; A[c * n + k] = A[p * n + k]; A[p * n + k] = t; }
        for (int k = 0; k < m; k++) { cd t = B[c * m + k]; B[c * m + k] = B[p * m + k]; B[p * m + k] = t; }
        for (int r = 0; r < n; r++) {
            if (r == c)
                continue;
            cd f = A[r * n + c] / A[c * n + c];
            for (int k = 0; k < n; k++)
                A[r * n + k] -= f * A[c * n + k];
            for (int k = 0; k < m; k++)
                B[r * m + k] -= f * B[c * m + k];
        }
    }
    for (int c = 0; c < n; c++)
        for (int k = 0; k < m; k++)
            B[c * m + k] /= A[c * n + c];
    return 1;
}

/* Reference equalizer for one RE. H[r*nl + l], y[r]; rnn (nr x nr) or
 * NULL. Outputs x[l], nv[l] as the library defines them. */
static void ref_eq(int nr, int nl, int mmse, const cd *H0, const cd *y0, double s2,
                   const cd *rnn, cd *x, double *nv)
{
    cd H[64], y[8];
    memcpy(H, H0, sizeof(cd) * nr * nl);
    memcpy(y, y0, sizeof(cd) * nr);
    if (rnn) {
        /* whiten with C^-1, R = C C^H (Cholesky) */
        cd C[64] = {0};
        for (int j = 0; j < nr; j++) {
            double d = creal(rnn[j * nr + j]);
            for (int k = 0; k < j; k++)
                d -= creal(C[j * nr + k] * conj(C[j * nr + k]));
            d = sqrt(d);
            C[j * nr + j] = d;
            for (int i = j + 1; i < nr; i++) {
                cd s = rnn[i * nr + j];
                for (int k = 0; k < j; k++)
                    s -= C[i * nr + k] * conj(C[j * nr + k]);
                C[i * nr + j] = s / d;
            }
        }
        /* forward substitution on y and the columns of H */
        for (int i = 0; i < nr; i++) {
            for (int k = 0; k < i; k++) {
                y[i] -= C[i * nr + k] * y[k];
                for (int l = 0; l < nl; l++)
                    H[i * nl + l] -= C[i * nr + k] * H[k * nl + l];
            }
            y[i] /= C[i * nr + i];
            for (int l = 0; l < nl; l++)
                H[i * nl + l] /= C[i * nr + i];
        }
        s2 = 1;
    }
    cd A[16], B[16 * 8];
    for (int i = 0; i < nl; i++)
        for (int j = 0; j < nl; j++) {
            cd s = 0;
            for (int r = 0; r < nr; r++)
                s += conj(H[r * nl + i]) * H[r * nl + j];
            A[i * nl + j] = s + (i == j && mmse ? s2 : 0);
        }
    /* B = A^-1 [H^H | I] */
    int m = nr + nl;
    for (int i = 0; i < nl; i++) {
        for (int r = 0; r < nr; r++)
            B[i * m + r] = conj(H[r * nl + i]);
        for (int j = 0; j < nl; j++)
            B[i * m + nr + j] = i == j;
    }
    ref_solve(nl, m, A, B);
    for (int l = 0; l < nl; l++) {
        cd s = 0;
        for (int r = 0; r < nr; r++)
            s += B[l * m + r] * y[r];
        double q = creal(B[l * m + nr + l]);
        if (mmse && nl > 1) {
            double mu = 1 - s2 * q;
            x[l] = s / mu;
            nv[l] = 1 / mu - 1;
        } else if (nl == 1) {
            double g = 0;
            for (int r = 0; r < nr; r++)
                g += creal(H[r] * conj(H[r]));
            x[l] = s * (mmse ? (g + s2) / g : 1.0);
            nv[l] = s2 / g;
        } else {
            x[l] = s;
            nv[l] = s2 * q;
        }
    }
}
#endif
