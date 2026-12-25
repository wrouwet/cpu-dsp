/* Equalizer benchmark.
 *
 *   eq_bench speed [n_re]            ns per RE of every configuration
 *                                    (native timing; one core, idle machine)
 *   eq_bench one NR NL ALGO IRC S N  one dsp_eq_mimo call between two
 *                                    marker() calls, for tools/mca_trace.py
 *   eq_bench chest N                 channel estimation helpers, same
 *
 * ALGO: 0 ZF, 1 MMSE. IRC: 0/1 (one covariance per 12 REs). S: sc_per_h.
 * Environment EQ_NOASM=1: C/NEON kernels only (no generated assembly).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/eq.h"
#include "eq_internal.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static uint32_t rs = 12345;
static float frand(void)
{
    rs = rs * 1664525u + 1013904223u;
    return (float)((int32_t)rs) * (1.0f / 2147483648.0f);
}

struct setup {
    int nr, nl, algo, irc, S, n;
    float *y[8], *h[32], *x[4], *nv[4], *rnn;
};

static void setup_init(struct setup *s)
{
    int ng = (s->n + s->S - 1) / s->S;
    for (int r = 0; r < s->nr; r++) {
        s->y[r] = malloc(8 * (size_t)s->n);
        for (int i = 0; i < 2 * s->n; i++)
            s->y[r][i] = frand();
    }
    for (int q = 0; q < s->nr * s->nl; q++) {
        s->h[q] = malloc(8 * (size_t)ng);
        for (int i = 0; i < 2 * ng; i++)
            s->h[q][i] = frand();
    }
    for (int l = 0; l < s->nl; l++) {
        s->x[l] = malloc(8 * (size_t)s->n);
        s->nv[l] = malloc(4 * (size_t)s->n);
    }
    int nc = s->n / 12 + 1, m = s->nr;
    s->rnn = malloc(8 * (size_t)nc * m * m);
    for (int c = 0; c < nc; c++)
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) {
                float *p = s->rnn + 2 * ((size_t)c * m * m + i * m + j);
                p[0] = i == j ? 1.0f : 0.3f * frand();
                p[1] = i == j ? 0.0f : 0.3f * frand();
            }
    /* make it Hermitian */
    for (int c = 0; c < nc; c++)
        for (int i = 0; i < m; i++)
            for (int j = 0; j < i; j++) {
                float *a = s->rnn + 2 * ((size_t)c * m * m + i * m + j);
                float *b = s->rnn + 2 * ((size_t)c * m * m + j * m + i);
                b[0] = a[0];
                b[1] = -a[1];
            }
}

static void setup_free(struct setup *s)
{
    for (int r = 0; r < s->nr; r++) free(s->y[r]);
    for (int q = 0; q < s->nr * s->nl; q++) free(s->h[q]);
    for (int l = 0; l < s->nl; l++) { free(s->x[l]); free(s->nv[l]); }
    free(s->rnn);
}

static int run(struct setup *s)
{
    struct dsp_eq_cfg c = {s->nr, s->nl, s->algo, s->S, s->irc ? 12 : 0};
    return dsp_eq_mimo(&c, s->n, (const dsp_cf32_t *const *)s->y, (const dsp_cf32_t *const *)s->h, 0.1f,
                       (const dsp_cf32_t *)s->rnn, (dsp_cf32_t *const *)s->x, s->nv);
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv)
{
    if (getenv("EQ_NOASM"))
        eq_use_asm = 0;   /* C/NEON kernels only, for comparison */
    if (argc >= 8 && !strcmp(argv[1], "one")) {
        struct setup s = {.nr = atoi(argv[2]), .nl = atoi(argv[3]), .algo = atoi(argv[4]), .irc = atoi(argv[5]),
                          .S = atoi(argv[6]), .n = atoi(argv[7])};
        setup_init(&s);
        run(&s);   /* warm */
        marker();
        int rc = run(&s);
        marker();
        setup_free(&s);
        return rc != 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "chest")) {
        int n = atoi(argv[2]);
        float *y = malloc(8 * n), *r = malloc(8 * n), *ls = malloc(8 * n), *o = malloc(16 * n);
        for (int i = 0; i < 2 * n; i++) { y[i] = frand(); r[i] = frand(); }
        marker();
        dsp_eq_ls(n, (const dsp_cf32_t *)y, (const dsp_cf32_t *)r, 1.0f, (dsp_cf32_t *)ls);
        marker();
        dsp_eq_interp_freq(n, (const dsp_cf32_t *)ls, 0, 4, 2 * n, (dsp_cf32_t *)o);
        marker();
        float p, e = dsp_eq_noise_est(n, (const dsp_cf32_t *)ls, &p);
        marker();
        printf("%g %g\n", e, o[5]);
        return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "speed")) {
        int n = argc > 2 ? atoi(argv[2]) : 3276;
        static const int cfg[][2] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {2, 2}, {4, 2}, {8, 2}, {4, 4}, {8, 4}};
        printf("ns per RE, %d REs per call (cf32)\n", n);
        printf("%-8s %8s %8s %8s %8s %8s %8s\n", "config", "MMSE/1", "ZF/1", "IRC/1", "MMSE/4", "MMSE/12", "IRC/12");
        for (unsigned c = 0; c < sizeof cfg / sizeof cfg[0]; c++) {
            printf("%dx%-6d", cfg[c][0], cfg[c][1]);
            static const int mode[][3] = {{1, 0, 1}, {0, 0, 1}, {1, 1, 1}, {1, 0, 4}, {1, 0, 12}, {1, 1, 12}};
            for (int m = 0; m < 6; m++) {
                struct setup s = {.nr = cfg[c][0], .nl = cfg[c][1], .algo = mode[m][0], .irc = mode[m][1], .S = mode[m][2], .n = n};
                setup_init(&s);
                double best = 1e9;
                for (int rep = 0; rep < 5; rep++) {
                    int it = 0;
                    double t0 = now(), t;
                    do {
                        run(&s);
                        it++;
                    } while ((t = now() - t0) < 0.02);
                    if (t / it < best)
                        best = t / it;
                }
                printf(" %8.2f", best * 1e9 / n);
                setup_free(&s);
            }
            printf("\n");
        }
        return 0;
    }
    fprintf(stderr, "usage: eq_bench speed [n] | one NR NL ALGO IRC S N | chest N\n");
    return 1;
}
