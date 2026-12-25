/* ArmRAL (26.10) vs dsp_eq: MIMO equalization building blocks on the same
 * channels. AArch64 only (ArmRAL does not build elsewhere).
 *
 *   armral_vs_eq check            accuracy of both against double precision
 *   armral_vs_eq speed [n_re]     ns per RE on this core (native runs)
 *   armral_vs_eq one WHAT N       one call between two marker() calls, for
 *                                 eq/tools/mca_trace.py; WHAT = inv2 inv4
 *                                 (hermitian_mat_inverse_batch on N matrices),
 *                                 solve<L><R>[g4] (armral_solve_LxR_f32 on N
 *                                 REs, num_sc_per_g 1 or 4)
 *
 * ArmRAL provides the pieces of a linear MMSE receiver but not the whole:
 * a batched Hermitian inverse (2x2, 3x3, 4x4) and armral_solve_* (x = G y
 * with float G and cs16 y, x). The Gram matrix H^H H + s2 I and the
 * equalizer G = diag(1/mu) A^-1 H^H are left to the caller; this harness
 * computes them in plain C for the accuracy check and leaves them out of
 * ArmRAL's cycle counts (which therefore favour ArmRAL).
 *
 * Build (cross):  aarch64-linux-gnu-gcc -O2 -mcpu=cortex-a55 -Ieq/include \
 *   -I<armral>/include eq/bench/armral_vs_eq.c <build>/eq/libdsp_eq.a \
 *   <armral>/build/libarmral.a -lm -lstdc++ -static (g++ as linker driver)
 * Native (GitHub arm64 runner): gcc ... -lstdc++ -lm
 */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "dsp/eq.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

typedef double complex cd;
static uint64_t rs = 0x2545F4914F6CDD1Dull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double gauss(void)
{
    double u = ((rnd() >> 11) + 1.0) / 9007199254740993.0, v = ((rnd() >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
static cd cn(double var) { double s = sqrt(var / 2); return s * gauss() + I * s * gauss(); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* double-precision MMSE for one RE: x_l = (W y)_l / mu_l, nv_l = 1/mu_l - 1 */
static void ref_mmse(int nr, int nl, const cd *H, const cd *y, double s2, cd *x, double *nv, cd *W)
{
    cd A[16], B[16][16];
    int m = nr + nl;
    for (int i = 0; i < nl; i++)
        for (int j = 0; j < nl; j++) {
            cd s = 0;
            for (int r = 0; r < nr; r++)
                s += conj(H[r * nl + i]) * H[r * nl + j];
            A[i * nl + j] = s + (i == j ? s2 : 0);
        }
    for (int i = 0; i < nl; i++) {
        for (int r = 0; r < nr; r++)
            B[i][r] = conj(H[r * nl + i]);
        for (int j = 0; j < nl; j++)
            B[i][nr + j] = i == j;
    }
    for (int c = 0; c < nl; c++) {
        int p = c;
        for (int r = c + 1; r < nl; r++)
            if (cabs(A[r * nl + c]) > cabs(A[p * nl + c])) p = r;
        for (int k = 0; k < nl; k++) { cd t = A[c * nl + k]; A[c * nl + k] = A[p * nl + k]; A[p * nl + k] = t; }
        for (int k = 0; k < m; k++) { cd t = B[c][k]; B[c][k] = B[p][k]; B[p][k] = t; }
        for (int r = 0; r < nl; r++) {
            if (r == c) continue;
            cd f = A[r * nl + c] / A[c * nl + c];
            for (int k = 0; k < nl; k++) A[r * nl + k] -= f * A[c * nl + k];
            for (int k = 0; k < m; k++) B[r][k] -= f * B[c][k];
        }
    }
    for (int c = 0; c < nl; c++)
        for (int k = 0; k < m; k++)
            B[c][k] /= A[c * nl + c];
    for (int l = 0; l < nl; l++) {
        double mu = 1 - s2 * creal(B[l][nr + l]);
        cd s = 0;
        for (int r = 0; r < nr; r++) {
            s += B[l][r] * y[r];
            if (W)
                W[l * nr + r] = B[l][r] / mu;
        }
        x[l] = s / mu;
        nv[l] = 1 / mu - 1;
    }
}

/* ArmRAL pipeline for n REs (per-RE channel): A = H^H H + s2 I (float C),
 * A^-1 by armral_cmplx_hermitian_mat_inverse_batch_f32, G = diag(1/mu)
 * A^-1 H^H (float C), x = G y in float (the cs16 solve is separate). */
static void armral_mmse(int nr, int nl, int n, const cd *Hd, const cd *Yd, double s2, cd *x)
{
    armral_cmplx_f32_t *A = malloc(sizeof *A * nl * nl * n), *Ai = malloc(sizeof *Ai * nl * nl * n);
    for (int i = 0; i < n; i++)
        for (int a = 0; a < nl; a++)
            for (int b = 0; b < nl; b++) {
                float sr = 0, si = 0;
                for (int r = 0; r < nr; r++) {
                    float ar = (float)creal(Hd[(i * nr + r) * nl + a]), ai = (float)cimag(Hd[(i * nr + r) * nl + a]);
                    float br = (float)creal(Hd[(i * nr + r) * nl + b]), bi = (float)cimag(Hd[(i * nr + r) * nl + b]);
                    sr += ar * br + ai * bi;
                    si += ar * bi - ai * br;
                }
                if (a == b) { sr += (float)s2; si = 0; }
                A[(a * nl + b) * n + i] = (armral_cmplx_f32_t){sr, si};
            }
    armral_cmplx_hermitian_mat_inverse_batch_f32(n, nl, A, Ai);
    for (int i = 0; i < n; i++)
        for (int l = 0; l < nl; l++) {
            float mu = 1 - (float)s2 * Ai[(l * nl + l) * n + i].re;
            float complex s = 0;
            for (int r = 0; r < nr; r++) {
                float complex g = 0;   /* (A^-1 H^H)_lr */
                for (int k = 0; k < nl; k++) {
                    armral_cmplx_f32_t a = Ai[(l * nl + k) * n + i];
                    cd h = Hd[(i * nr + r) * nl + k];
                    g += (a.re + I * a.im) * (float complex)conj(h);
                }
                s += g * (float complex)Yd[i * nr + r];
            }
            x[i * nl + l] = s / mu;
        }
    free(A);
    free(Ai);
}

static void gen(int nr, int nl, int n, double s2, int corr, cd *H, cd *Y, cd *S)
{
    for (int i = 0; i < n; i++) {
        for (int q = 0; q < nr * nl; q++)
            H[i * nr * nl + q] = cn(1);
        if (corr)   /* strongly correlated receive antennas */
            for (int r = 1; r < nr; r++)
                for (int l = 0; l < nl; l++)
                    H[(i * nr + r) * nl + l] = 0.9 * H[(i * nr + r - 1) * nl + l] + 0.436 * H[(i * nr + r) * nl + l];
        for (int l = 0; l < nl; l++)
            S[i * nl + l] = ((rnd() & 1) ? 1 : -1) * M_SQRT1_2 + I * ((rnd() & 1) ? 1 : -1) * M_SQRT1_2;
        for (int r = 0; r < nr; r++) {
            cd v = cn(s2);
            for (int l = 0; l < nl; l++)
                v += H[(i * nr + r) * nl + l] * S[i * nl + l];
            Y[i * nr + r] = v;
        }
    }
}

static void check(void)
{
    static const int cfg[][2] = {{2, 2}, {4, 2}, {4, 4}};
    enum { N = 4096 };
    cd *H = malloc(sizeof(cd) * N * 32), *Y = malloc(sizeof(cd) * N * 8), *S = malloc(sizeof(cd) * N * 4);
    cd *xa = malloc(sizeof(cd) * N * 4);
    float *y[8], *h[32], *x[4], *nv[4];
    for (int k = 0; k < 8; k++) y[k] = malloc(8 * N);
    for (int k = 0; k < 32; k++) h[k] = malloc(8 * N);
    for (int k = 0; k < 4; k++) { x[k] = malloc(8 * N); nv[k] = malloc(4 * N); }
    printf("MMSE implementation error relative to the post-equalization noise (mean / max over %d REs)\n", N);
    for (unsigned c = 0; c < sizeof cfg / sizeof cfg[0]; c++)
        for (int corr = 0; corr < 2; corr++)
            for (double snr = 0; snr <= 30; snr += 15) {
                int nr = cfg[c][0], nl = cfg[c][1];
                double s2 = pow(10, -snr / 10);
                gen(nr, nl, N, s2, corr, H, Y, S);
                for (int i = 0; i < N; i++) {
                    for (int r = 0; r < nr; r++) {
                        y[r][2 * i] = (float)creal(Y[i * nr + r]);
                        y[r][2 * i + 1] = (float)cimag(Y[i * nr + r]);
                        for (int l = 0; l < nl; l++) {
                            h[r * nl + l][2 * i] = (float)creal(H[(i * nr + r) * nl + l]);
                            h[r * nl + l][2 * i + 1] = (float)cimag(H[(i * nr + r) * nl + l]);
                        }
                    }
                }
                struct dsp_eq_cfg ec = {nr, nl, DSP_EQ_MMSE, 1, 0};
                dsp_eq_mimo(&ec, N, (const dsp_cf32_t *const *)y, (const dsp_cf32_t *const *)h, (float)s2, NULL,
                            (dsp_cf32_t *const *)x, nv);
                armral_mmse(nr, nl, N, H, Y, s2, xa);
                double em[2] = {0, 0}, ex[2] = {0, 0};
                for (int i = 0; i < N; i++) {
                    cd xr[4];
                    double nvr[4];
                    ref_mmse(nr, nl, H + i * nr * nl, Y + i * nr, s2, xr, nvr, NULL);
                    for (int l = 0; l < nl; l++) {
                        double e0 = pow(cabs(x[l][2 * i] + I * x[l][2 * i + 1] - xr[l]), 2) / nvr[l];
                        double e1 = pow(cabs(xa[i * nl + l] - xr[l]), 2) / nvr[l];
                        em[0] += e0; em[1] += e1;
                        if (e0 > ex[0]) ex[0] = e0;
                        if (e1 > ex[1]) ex[1] = e1;
                    }
                }
                printf("  %dx%d %-10s SNR %2.0f dB: dsp_eq %6.1f / %6.1f dB   ArmRAL inverse %6.1f / %6.1f dB\n",
                       nr, nl, corr ? "correlated" : "iid", snr, 10 * log10(em[0] / N / nl), 10 * log10(ex[0]),
                       10 * log10(em[1] / N / nl), 10 * log10(ex[1]));
            }
    /* armral_solve on cs16: quantization floor of the Q15 interface */
    {
        int nr = 2, nl = 2;
        double s2 = 1e-3;
        gen(nr, nl, N, s2, 0, H, Y, S);
        float *gr = malloc(4 * 4 * N), *gi = malloc(4 * 4 * N);
        armral_cmplx_int16_t *yq = malloc(4 * nr * N), *xq = malloc(4 * nl * N);
        armral_fixed_point_index fy[2] = {12, 12};
        double e = 0, ps = 0;
        for (int i = 0; i < N; i++) {
            cd xr[2], W[4];
            double nvr[2];
            ref_mmse(nr, nl, H + i * nr * nl, Y + i * nr, s2, xr, nvr, W);
            for (int k = 0; k < 4; k++) {
                gr[k * N + i] = (float)creal(W[k]);
                gi[k * N + i] = (float)cimag(W[k]);
            }
            for (int r = 0; r < nr; r++) {
                yq[r * N + i].re = (int16_t)lrint(creal(Y[i * nr + r]) * 4096);
                yq[r * N + i].im = (int16_t)lrint(cimag(Y[i * nr + r]) * 4096);
            }
        }
        armral_solve_2x2_f32(N, 1, yq, 2 * N, fy, gr, gi, N, xq, 2 * N, 12);
        for (int i = 0; i < N; i++) {
            cd xr[2];
            double nvr[2];
            ref_mmse(nr, nl, H + i * nr * nl, Y + i * nr, s2, xr, nvr, NULL);
            for (int l = 0; l < nl; l++) {
                cd xs = (xq[l * N + i].re + I * xq[l * N + i].im) / 4096.0;
                e += pow(cabs(xs - xr[l]), 2);
                ps += pow(cabs(xr[l]), 2);
            }
        }
        printf("armral_solve_2x2_f32 (cs16 Q3.12 in/out, exact G): output error %.1f dB below the signal\n",
               -10 * log10(e / ps));
        free(gr); free(gi); free(yq); free(xq);
    }
}

/* ---- one call per marker pair (traces) and native timing ------------------ */

struct bufs {
    armral_cmplx_f32_t *A, *Ai;
    float *gr, *gi;
    armral_cmplx_int16_t *yq, *xq;
};

static void bufs_init(struct bufs *b, int n)
{
    b->A = malloc(sizeof *b->A * 16 * n);
    b->Ai = malloc(sizeof *b->Ai * 16 * n);
    b->gr = malloc(4 * 16 * n);
    b->gi = malloc(4 * 16 * n);
    b->yq = malloc(4 * 4 * n);
    b->xq = malloc(4 * 4 * n);
    for (int i = 0; i < 16 * n; i++) {
        b->gr[i] = (float)gauss();
        b->gi[i] = (float)gauss();
    }
    for (int i = 0; i < 4 * n; i++) {
        b->yq[i].re = (int16_t)(rnd() % 4000);
        b->yq[i].im = (int16_t)(rnd() % 4000);
    }
    /* Hermitian positive definite batches: A = I*4 + small Hermitian */
    for (int m = 0; m < n; m++)
        for (int sz = 4, a = 0; a < sz; a++)
            for (int c = 0; c <= a; c++) {
                float re = a == c ? 4.0f : 0.3f * (float)gauss(), im = a == c ? 0 : 0.3f * (float)gauss();
                b->A[(a * sz + c) * n + m] = (armral_cmplx_f32_t){re, im};
                b->A[(c * sz + a) * n + m] = (armral_cmplx_f32_t){re, -im};
            }
}

static int run_one(struct bufs *b, const char *what, int n)
{
    armral_fixed_point_index fy[4] = {12, 12, 12, 12};
    int g = strstr(what, "g4") ? 4 : 1, ng = n / g;
    if (!strcmp(what, "inv2"))
        return armral_cmplx_hermitian_mat_inverse_batch_f32(n, 2, b->A, b->Ai);
    if (!strcmp(what, "inv4"))
        return armral_cmplx_hermitian_mat_inverse_batch_f32(n, 4, b->A, b->Ai);
    if (!strncmp(what, "solve12", 7))
        return armral_solve_1x2_f32(n, g, b->yq, 2 * n, fy, b->gr, b->gi, ng, b->xq, 12);
    if (!strncmp(what, "solve14", 7))
        return armral_solve_1x4_f32(n, g, b->yq, 2 * n, fy, b->gr, b->gi, ng, b->xq, 12);
    if (!strncmp(what, "solve22", 7))
        return armral_solve_2x2_f32(n, g, b->yq, 2 * n, fy, b->gr, b->gi, ng, b->xq, 2 * n, 12);
    if (!strncmp(what, "solve24", 7))
        return armral_solve_2x4_f32(n, g, b->yq, 2 * n, fy, b->gr, b->gi, ng, b->xq, 2 * n, 12);
    if (!strncmp(what, "solve44", 7))
        return armral_solve_4x4_f32(n, g, b->yq, 2 * n, fy, b->gr, b->gi, ng, b->xq, 2 * n, 12);
    return -1;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "check")) {
        check();
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "one")) {
        int n = atoi(argv[3]);
        struct bufs b;
        bufs_init(&b, n);
        run_one(&b, argv[2], n);   /* warm */
        marker();
        int rc = run_one(&b, argv[2], n);
        marker();
        return rc != 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "speed")) {
        int n = argc > 2 ? atoi(argv[2]) : 3264;   /* multiple of 12 and 4 */
        struct bufs b;
        bufs_init(&b, n);
        static const char *what[] = {"inv2", "inv4", "solve12", "solve14", "solve22", "solve24", "solve44",
                                     "solve22g4", "solve44g4"};
        for (unsigned w = 0; w < sizeof what / sizeof what[0]; w++) {
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                int it = 0;
                double t0 = now(), t;
                do { run_one(&b, what[w], n); it++; } while ((t = now() - t0) < 0.02);
                if (t / it < best) best = t / it;
            }
            printf("ArmRAL %-10s %8.2f ns per %s\n", what[w], best * 1e9 / n, w < 2 ? "matrix" : "RE");
        }
        return 0;
    }
    fprintf(stderr, "usage: armral_vs_eq check | speed [n] | one WHAT N\n");
    return 1;
}
