/* Small block codes for UCI, TS 38.212 5.3.3 (repetition, simplex, (32,K)
 * Reed-Muller based code) and rate matching 5.4.3; ML decoding. */
#include <string.h>
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"

/* Encoded sequence d[0..N-1] in symbolic form: 0..2 = c0..c2, X, Y. */
enum { S_X = 3, S_Y = 4 };

static int seq_small(int A, int Qm, uint8_t *sym)
{
    int n = 0;
    if (A == 1) {
        sym[n++] = 0;
        if (Qm >= 2)
            sym[n++] = S_Y;
        for (int i = 2; i < Qm; i++)
            sym[n++] = S_X;
    } else {
        /* Qm = 1: c0 c1 c2; Qm = 2: c0 c1 c2 c0 c1 c2; Qm >= 4: pairs of
         * the c0 c1 c2 c0 c1 c2 cycle, each followed by Qm - 2 x. */
        static const uint8_t cyc[6] = {0, 1, 2, 0, 1, 2};
        if (Qm == 1) {
            for (int i = 0; i < 3; i++)
                sym[n++] = i;
        } else {
            for (int p = 0; p < 3; p++) {
                sym[n++] = cyc[2 * p];
                sym[n++] = cyc[2 * p + 1];
                for (int i = 2; i < Qm; i++)
                    sym[n++] = S_X;
            }
        }
    }
    return n;
}

int nr5g_uci_small_encode(const uint8_t *a, int A, int Qm, int E, uint8_t *f)
{
    if (A < 1 || A > 11 || E < 1)
        return -1;
    if (A >= 3) {
        uint32_t d = 0;
        for (int i = 0; i < 32; i++) {
            int b = 0;
            for (int k = 0; k < A; k++)
                b ^= a[k] & (nr5g_rm32_basis[i] >> k);
            d |= (uint32_t)(b & 1) << i;
        }
        for (int k = 0; k < E; k++)
            f[k] = d >> (k % 32) & 1;
        return 0;
    }
    uint8_t sym[24];
    int N = seq_small(A, Qm, sym);
    uint8_t c[3] = {a[0], A == 2 ? a[1] : 0, A == 2 ? (a[0] ^ a[1]) : 0};
    for (int k = 0; k < E; k++) {
        int s = sym[k % N];
        f[k] = s == S_X ? NR5G_UCI_X : s == S_Y ? NR5G_UCI_Y : c[s];
    }
    return 0;
}

/* +-1 codebook for the (32, K) code, built on first use: cb[K][m][i]. */
static int8_t cb[12][1 << 11][32];
static int cb_ready[12];

static void cb_init(int A)
{
    for (int m = 0; m < 1 << A; m++)
        for (int i = 0; i < 32; i++) {
            int b = __builtin_popcount(m & nr5g_rm32_basis[i]) & 1;
            cb[A][m][i] = b ? -1 : 1;
        }
    __atomic_store_n(&cb_ready[A], 1, __ATOMIC_RELEASE);
}

int nr5g_uci_small_decode(const int8_t *llr, int A, int Qm, int E, uint8_t *a)
{
    if (A < 1 || A > 11 || E < 1)
        return -1;
    if (A >= 3) {
        int16_t L[32] = {0};
        for (int k = 0; k < E; k++)
            L[k % 32] += llr[k];
        if (!__atomic_load_n(&cb_ready[A], __ATOMIC_ACQUIRE))
            cb_init(A);
        int best = 0, bs = -(1 << 30);
        for (int m = 0; m < 1 << A; m++) {
            int s = 0;
            for (int i = 0; i < 32; i++)
                s += L[i] * cb[A][m][i];
            if (s > bs) {
                bs = s;
                best = m;
            }
        }
        for (int k = 0; k < A; k++)
            a[k] = best >> k & 1;
        return 0;
    }
    uint8_t sym[24];
    int N = seq_small(A, Qm, sym);
    int L[3] = {0};
    for (int k = 0; k < E; k++) {
        int s = sym[k % N];
        if (s == S_Y)
            L[0] += llr[k];          /* y repeats c0 (the bit before it) */
        else if (s != S_X)
            L[s] += llr[k];
    }
    if (A == 1) {
        a[0] = L[0] < 0;
        return 0;
    }
    int best = 0, bs = -(1 << 30);
    for (int m = 0; m < 4; m++) {
        int c0 = m & 1, c1 = m >> 1, c2 = c0 ^ c1;
        int s = (c0 ? -L[0] : L[0]) + (c1 ? -L[1] : L[1]) + (c2 ? -L[2] : L[2]);
        if (s > bs) {
            bs = s;
            best = m;
        }
    }
    a[0] = best & 1;
    a[1] = best >> 1;
    return 0;
}
