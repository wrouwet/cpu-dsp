/* LDPC encoder, TS 38.212 5.3.2. Bits are bytes; a circulant product is an
 * unaligned load from a periodically extended column, XORed 16 at a time. */
#include <string.h>
#include "ldpc_int.h"
#include "simd.h"

#define ZPAD(Z) (((Z) + 15) & ~15)
/* Column buffer: x[j mod Z] for j in [0, ZPAD + Z), so any rotation s < Z
 * is the window [s, s + ZPAD). */
#define CSTRIDE(Z) (ZPAD(Z) + (Z) + 16)

static void extend(uint8_t *buf, int Z)
{
    int n = ZPAD(Z) + Z;
    for (int j = Z; j < n; j++)
        buf[j] = buf[j - Z];
}

static inline void xor_win(uint8_t *acc, const uint8_t *src, int zp)
{
#if NR5G_NEON
    for (int i = 0; i < zp; i += 16)
        vst1q_u8(acc + i, veorq_u8(vld1q_u8(acc + i), vld1q_u8(src + i)));
#else
    for (int i = 0; i < zp; i++)
        acc[i] ^= src[i];
#endif
}

/* acc = XOR over the first n edges of row r of rot(col, shift). */
static void row_sum(const struct ldpc_graph *g, const uint8_t *x, int r, int n, uint8_t *acc)
{
    int Z = g->Z, zp = ZPAD(Z), cs = CSTRIDE(Z);
    const struct ldpc_edge *ed = &g->edge[g->row[r].first];
    memset(acc, 0, zp);
    for (int e = 0; e < n; e++)
        xor_win(acc, x + ed[e].col * cs + ed[e].shift, zp);
}

void nr5g_ldpc_encode(const struct nr5g_ldpc_seg *s, const uint8_t *c, uint8_t *d)
{
    const struct ldpc_graph *g = ldpc_graph(s->bg, s->Z);
    int Z = g->Z, kb = g->kb, zp = ZPAD(Z), cs = CSTRIDE(Z);
    uint8_t x[26 * CSTRIDE(384)] NR5G_ALIGN(16);
    uint8_t lam[4][ZPAD(384)] NR5G_ALIGN(16), acc[ZPAD(384)] NR5G_ALIGN(16);

    for (int col = 0; col < kb; col++) {
        memcpy(x + col * cs, c + col * Z, Z);
        extend(x + col * cs, Z);
    }
    /* lambda_r: information part of core rows (edges to columns < kb). */
    for (int r = 0; r < 4; r++) {
        const struct ldpc_row *rw = &g->row[r];
        int n = 0;
        while (n < rw->d && g->edge[rw->first + n].col < kb)
            n++;
        row_sum(g, x, r, n, lam[r]);
    }
    /* p_kb: rot(p_kb, p0_shift) = sum lambda_r  =>  p_kb[j] = sum[(j - p0_shift) mod Z]. */
    uint8_t *p0 = x + kb * cs;
    memset(acc, 0, zp);
    for (int r = 0; r < 4; r++)
        xor_win(acc, lam[r], zp);
    for (int j = 0; j < Z; j++)
        p0[j] = acc[(j - g->p0_shift + Z) % Z];
    extend(p0, Z);
    /* Remaining core parity: row r has one unknown column with shift 0. */
    for (int step = 0; step < 3; step++) {
        int r = g->solve_row[step], col = g->solve_col[step];
        const struct ldpc_row *rw = &g->row[r];
        memcpy(acc, lam[r], zp);
        for (int e = 0; e < rw->d; e++) {
            const struct ldpc_edge *ed = &g->edge[rw->first + e];
            if (ed->col >= kb && ed->col != col)
                xor_win(acc, x + ed->col * cs + ed->shift, zp);
        }
        memcpy(x + col * cs, acc, Z);
        extend(x + col * cs, Z);
    }
    /* Output: systematic minus the first 2Z, core parity, extension parity. */
    memcpy(d, c + 2 * Z, (size_t)(kb - 2) * Z);
    for (int p = 0; p < 4; p++)
        memcpy(d + (size_t)(kb - 2 + p) * Z, x + (kb + p) * cs, Z);
    for (int r = 4; r < g->rows; r++) {
        row_sum(g, x, r, g->row[r].d, acc);
        memcpy(d + (size_t)(g->row[r].deg1_col - 2) * Z, acc, Z);
    }
}
