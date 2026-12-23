/* Polar code construction, encoder and rate matching, TS 38.212 5.3.1, 5.4.1. */
#include <string.h>
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"

static int ceil_log2(unsigned x)
{
    int n = 0;
    while ((1u << n) < x)
        n++;
    return n;
}

static int popcount16(unsigned x)
{
    int c = 0;
    for (; x; x &= x - 1)
        c++;
    return c;
}

int nr5g_polar_setup(struct nr5g_polar *p, int K, int E, int nmax, int i_il, int i_bil,
                     int n_pc, int n_pc_wm)
{
    if (K < 1 || E < K + n_pc || E > 8192 || (i_il && K > 164))
        return -1;
    memset(p, 0, sizeof *p);
    p->K = K;
    p->E = E;
    p->nmax = nmax;
    p->i_il = i_il;
    p->i_bil = i_bil;
    p->n_pc = n_pc;
    p->n_pc_wm = n_pc_wm;

    /* 5.3.1: code length. */
    int c = ceil_log2(E), n1;
    if (8 * E <= 9 * (1 << (c - 1)) && 16 * K < 9 * E)
        n1 = c - 1;
    else
        n1 = c;
    int n2 = ceil_log2(8 * K);
    int n = n1 < n2 ? n1 : n2;
    n = n < nmax ? n : nmax;
    n = n > 5 ? n : 5;
    int N = 1 << n;
    if (K + n_pc > N)
        return -1;
    p->n = n;
    p->N = N;

    /* 5.4.1.1: sub-block interleaver. */
    for (int k = 0; k < N; k++) {
        int i = 32 * k / N;
        p->J[k] = nr5g_subblock_pi[i] * (N / 32) + k % (N / 32);
    }

    /* 5.3.1.1: input interleaver. */
    if (i_il) {
        int k = 0;
        for (int m = 0; m < 164; m++)
            if (nr5g_polar_il_max[m] >= 164 - K)
                p->pi[k++] = nr5g_polar_il_max[m] - (164 - K);
    }

    /* 5.4.1.1: frozen-by-rate-matching set, then the K + n_pc most
     * reliable remaining indices. */
    uint8_t ftmp[NR5G_POLAR_NMAX] = {0};
    if (E < N) {
        if (16 * K <= 7 * E) {
            p->mode = 1;
            for (int k = 0; k < N - E; k++)
                ftmp[p->J[k]] = 1;
            int lim = 4 * E >= 3 * N ? (3 * N - 2 * E + 3) / 4     /* ceil(3N/4 - E/2) */
                                     : (9 * N - 4 * E + 15) / 16;  /* ceil(9N/16 - E/4) */
            for (int k = 0; k < lim; k++)
                ftmp[k] = 1;
        } else {
            p->mode = 2;
            for (int k = E; k < N; k++)
                ftmp[p->J[k]] = 1;
        }
    }
    uint16_t qn[NR5G_POLAR_NMAX], info[NR5G_POLAR_NMAX];  /* ascending reliability */
    int nq = 0;
    for (int i = 0; i < 1024; i++)
        if (nr5g_polar_q[i] < N)
            qn[nq++] = nr5g_polar_q[i];
    int ni = 0;
    for (int i = N - 1; i >= 0 && ni < K + n_pc; i--)
        if (!ftmp[qn[i]])
            info[ni++] = qn[i];          /* info[0] is the most reliable */
    if (ni < K + n_pc)
        return -1;
    for (int i = 0; i < ni; i++)
        p->kind[info[i]] = 1;

    /* Parity-check bits: n_pc - n_pc_wm in the least reliable info indices;
     * n_pc_wm at the minimum row weight among the |Q_I| - n_pc most
     * reliable, highest reliability first. */
    for (int i = 0; i < n_pc - n_pc_wm; i++)
        p->kind[info[ni - 1 - i]] = 2;
    for (int w = 0; w < n_pc_wm; w++) {
        int best = -1, bw = 99;
        for (int i = 0; i < ni - n_pc; i++) {
            int rw = popcount16(info[i]);
            if (p->kind[info[i]] == 1 && rw < bw) {
                bw = rw;
                best = i;
            }
        }
        p->kind[info[best]] = 2;
    }
    return 0;
}

void nr5g_polar_encode(const struct nr5g_polar *p, const uint8_t *c, uint8_t *f)
{
    const int N = p->N, K = p->K, E = p->E;
    uint8_t cc[1024], u[NR5G_POLAR_NMAX];
    for (int k = 0; k < K; k++)
        cc[k] = p->i_il ? c[p->pi[k]] : c[k];

    /* u: info bits in index order, PC bits from the 5-bit cyclic register. */
    unsigned y = 0;
    for (int i = 0, k = 0; i < N; i++) {
        y = (y >> 1) | ((y & 1) << 4);
        if (p->kind[i] == 1) {
            u[i] = cc[k++];
            y ^= u[i];
        } else if (p->kind[i] == 2) {
            u[i] = y & 1;
        } else {
            u[i] = 0;
        }
    }
    /* d = u G_N */
    for (int len = 1; len < N; len <<= 1)
        for (int b = 0; b < N; b += 2 * len)
            for (int j = b; j < b + len; j++)
                u[j] ^= u[j + len];

    uint8_t e[8192];
    uint8_t *out = p->i_bil ? e : f;
    for (int k = 0; k < E; k++) {
        int pos = p->mode == 0 ? k % N : p->mode == 1 ? k + N - E : k;
        out[k] = u[p->J[pos]];
    }
    if (p->i_bil) {
        /* 5.4.1.3: triangular interleaver. */
        int T = 0;
        while (T * (T + 1) / 2 < E)
            T++;
        int k = 0;
        for (int j = 0; j < T; j++)
            for (int i = 0; i < T - j; i++) {
                /* v[i][j] holds e[idx] where idx counts row-major over the
                 * triangle: row i starts at i*T - i*(i-1)/2. */
                int idx = i * T - i * (i - 1) / 2 + j;
                if (idx < E)
                    f[k++] = e[idx];
            }
    }
}

/* Rate recovery, the inverse of the selection above. Repetition sums at
 * most E/N <= 256 int8 values, so the running sum never leaves int16 and
 * clamping the total to -32767 equals saturating each addition. */
void nr5g_polar_rate_recover(const struct nr5g_polar *p, const int8_t *f, int16_t *d)
{
    const int N = p->N, E = p->E;
    int8_t ebuf[8192];
    const int8_t *e = f;
    if (p->i_bil) {
        int T = 0;
        while (T * (T + 1) / 2 < E)
            T++;
        int rs[129], k = 0;              /* row starts of the triangle */
        for (int i = 0, r = 0; i < T; i++, r += T - i + 1)
            rs[i] = r;
        for (int j = 0; j < T; j++)
            for (int i = 0; i < T - j; i++) {
                int idx = rs[i] + j;
                if (idx < E)
                    ebuf[idx] = f[k++];
            }
        e = ebuf;
    }
    int16_t y[NR5G_POLAR_NMAX];
    if (p->mode == 0) {
        for (int k = 0; k < N; k++)
            y[k] = e[k];
        for (int b = N; b < E; b += N) {
            int n = E - b < N ? E - b : N;
            for (int k = 0; k < n; k++)
                y[k] = (int16_t)(y[k] + e[b + k]);
        }
        for (int k = 0; k < N; k++)
            y[k] = y[k] < -32767 ? -32767 : y[k];
    } else if (p->mode == 1) {
        for (int k = 0; k < N - E; k++)
            y[k] = 0;
        for (int k = 0; k < E; k++)
            y[k + N - E] = e[k];
    } else {
        for (int k = 0; k < E; k++)
            y[k] = e[k];
        for (int k = E; k < N; k++)
            y[k] = 4096;               /* shortened: known 0 */
    }
    /* d[J[k]] = y[k]: J moves blocks of N/32 in sub-block order. */
    const int B = N / 32;
    for (int i = 0; i < 32; i++) {
        int16_t *dst = d + nr5g_subblock_pi[i] * B;
        const int16_t *src = y + i * B;
        for (int r = 0; r < B; r++)
            dst[r] = src[r];
    }
}
