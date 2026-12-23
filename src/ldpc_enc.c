/* LDPC encoder, TS 38.212 5.3.2. Both entry points run the packed-bit core
 * below; the bit-per-byte one packs its columns on the way in and unpacks
 * the parity on the way out. */
#include <stdlib.h>
#include <string.h>
#include "ldpc_int.h"
#include "simd.h"
#include "pbits.h"

/* ---- Packed encoder ------------------------------------------------------
 * Bits MSB first, 8 per byte. Each column is kept as its periodic bit
 * extension E (bit i = x[i mod Z]); rot(x, s) is then the bit window of E at
 * offset s: byte j = E[b + j] << r | E[b + j + 1] >> (8 - r), b = s / 8,
 * r = s % 8. One 16-byte vector covers 128 bits, so a circulant product is
 * Z/128 load-shift-XOR steps instead of Z/16. */
#define PWB(Z) ((((Z) + 7) / 8 + 15) & ~15)       /* window bytes */
#define PEB(Z) (PWB(Z) + ((Z) + 7) / 8 + 1)       /* extension bytes read */
#define PEB_MAX (PEB(384) + 15)

/* e holds Z valid bits from bit 0; extend periodically to PEB(Z) bytes. */
static void pextend(uint8_t *e, int Z)
{
    int n = PEB(Z), k = Z >> 3, v = Z & 7;
    if (!v) {                                   /* byte period k */
        int j = k;
#if NR5G_SIMD
        if (k >= 16)                            /* may write up to 15 bytes past n */
            for (; j < n; j += 16)
                pv_st(e + j, pv_ld(e + j - k));
#endif
        if (k >= 8)                             /* may write up to 7 bytes past n */
            for (; j < n; j += 8) {
                uint64_t w;                     /* (no fortify check call) */
                __builtin_memcpy(&w, e + j - k, 8);
                __builtin_memcpy(e + j, &w, 8);
            }
        for (; j < n; j++)
            e[j] = e[j - k];
        return;
    }
    if (Z < 8) {
        /* Double the pattern inside 64 bits, then repeat its byte period
         * Z / gcd(Z, 8) (at most 7 bytes). */
        uint64_t w = (uint64_t)(e[0] & (0xff00 >> Z)) << 56;
        for (int len = Z; len < 64; len *= 2)
            w |= w >> len;
        for (int j = 0; j < 8; j++)
            e[j] = (uint8_t)(w >> (56 - 8 * j));
        int pb = Z & 1 ? Z : Z == 6 ? 3 : 1;
        for (int j = 8; j < n; j++)
            e[j] = e[j - pb];
        return;
    }
    /* Byte k: v valid bits, then bits 0.. . Bytes after it are E shifted by
     * 8 - v bits: e[k + 1 + m] = e[m] << (8 - v) | e[m + 1] >> v. */
    e[k] = (uint8_t)((e[k] & (0xff00 >> v)) | e[0] >> v);
    int j = k + 1;
#if NR5G_SIMD
    if (k >= 16) {
        struct pshift sh = pshift_of(8 - v);
        for (; j < n; j += 16)
            pv_st(e + j, pwin(e + j - k - 1, sh));
    }
#endif
    for (; j < n; j++)
        e[j] = (uint8_t)(e[j - k - 1] << (8 - v) | e[j - k] >> v);
}

/* acc = XOR over edges [e0, e1) of row r of rot(col, shift), except column
 * skip; NV vectors of 16 bytes held in registers. */
#if NR5G_SIMD
static inline __attribute__((always_inline)) void
prow_nv(const struct ldpc_edge *ed, int n, int skip, const uint8_t *x, uint8_t *acc, const int nv)
{
    pvec a0 = PV_ZERO, a1 = PV_ZERO, a2 = PV_ZERO;
    for (int e = 0; e < n; e++) {
        if (ed[e].col == skip)
            continue;
        int s = ed[e].shift;
        const uint8_t *p = x + ed[e].col * PEB_MAX + (s >> 3);
        struct pshift k = pshift_of(s & 7);
        a0 = pv_xor(a0, pwin(p, k));
        if (nv > 1)
            a1 = pv_xor(a1, pwin(p + 16, k));
        if (nv > 2)
            a2 = pv_xor(a2, pwin(p + 32, k));
    }
    pv_st(acc, pv_xor(pv_ld(acc), a0));
    if (nv > 1)
        pv_st(acc + 16, pv_xor(pv_ld(acc + 16), a1));
    if (nv > 2)
        pv_st(acc + 32, pv_xor(pv_ld(acc + 32), a2));
}
#endif

/* acc ^= sum of the n edges ed[] (column skip excluded). */
static void pacc(int Z, const struct ldpc_edge *ed, int n, int skip, const uint8_t *x, uint8_t *acc)
{
    int wb = PWB(Z);
#if NR5G_SIMD
    switch (wb >> 4) {
    case 1: prow_nv(ed, n, skip, x, acc, 1); return;
    case 2: prow_nv(ed, n, skip, x, acc, 2); return;
    case 3: prow_nv(ed, n, skip, x, acc, 3); return;
    }
#endif
    for (int e = 0; e < n; e++) {
        if (ed[e].col == skip)
            continue;
        const uint8_t *p = x + ed[e].col * PEB_MAX + (ed[e].shift >> 3);
        int r = ed[e].shift & 7;
        for (int i = 0; i < wb; i++)
            acc[i] ^= (uint8_t)(p[i] << r | p[i + 1] >> (8 - r));
    }
}

/* Edge lists per (BG, Z) for pv_edges(): the information edges of rows 0..3
 * (slot r), then all edges of rows 4.. (slot r - 4); offsets into the
 * column buffers x (stride PEB_MAX). */
struct enc_tab {
    const struct ldpc_graph *g;
    uint16_t nlam, next;
    uint32_t e[];
};
static struct enc_tab *enc_tabs[2][385];

static const struct enc_tab *enc_tab(const struct ldpc_graph *g)
{
    struct enc_tab **slot = &enc_tabs[g->bg - 1][g->Z];
    struct enc_tab *t = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (t)
        return t;
    int n = 0;
    for (int r = 0; r < g->rows; r++)
        n += g->row[r].d;
    t = calloc(1, sizeof *t + sizeof(uint32_t) * (n + 2));
    n = 0;
    for (int r = 0; r < g->rows; r++) {
        const struct ldpc_edge *ed = &g->edge[g->row[r].first];
        for (int e = 0; e < g->row[r].d; e++) {
            if (r < 4 && ed[e].col >= g->kb)
                continue;
            int s = ed[e].shift;
            t->e[n++] = (uint32_t)(48 * (r < 4 ? r : r - 4)) << 18 |
                        (uint32_t)(ed[e].col * PEB_MAX + s / 8) << 3 | s % 8;
        }
        if (r == 3)
            t->nlam = (uint16_t)n;
    }
    t->next = (uint16_t)(n - t->nlam);
    t->g = g;
    struct enc_tab *expect = NULL;
    if (!__atomic_compare_exchange_n(slot, &expect, t, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(t);
        t = expect;
    }
    return t;
}

/* n <= 48 bytes; as up to three 16-byte vectors when room (bytes readable
 * at src and writable at dst) allows, else exactly. */
static inline void vcopy(uint8_t *dst, const uint8_t *src, int n, size_t room)
{
#if NR5G_SIMD
    if (room >= (size_t)((n + 15) & ~15)) {
        for (int i = 0; i < n; i += 16)
            pv_st(dst + i, pv_ld(src + i));
        return;
    }
#endif
    memcpy(dst, src, n);
}

/* Columns 0..kb-1 of x hold the extended information bits. Computes the
 * core parity columns kb..kb+3 (extended) and, in ro (stride 48), the
 * running XOR of the extension rows 4.. (row r - 4 = ro[r - 4] ^ ro[r - 5]). */
static void enc_core(const struct ldpc_graph *g, uint8_t *x, uint8_t *ro)
{
    const struct enc_tab *t = enc_tab(g);
    int Z = g->Z, kb = g->kb, wb = PWB(Z), nv = wb >> 4;
    uint8_t lp[4 * 48] NR5G_ALIGN(16), lam[4][48] NR5G_ALIGN(16);
    uint8_t *tmp = x + 26 * PEB_MAX;
    pv_edges(x, t->e, t->nlam, lp, nv);
    for (int i = 0; i < (wb < 48 ? wb : 48); i++) {
        lam[0][i] = lp[i];
        lam[1][i] = lp[48 + i] ^ lp[i];
        lam[2][i] = lp[96 + i] ^ lp[48 + i];
        lam[3][i] = lp[144 + i] ^ lp[96 + i];
        tmp[i] = lp[144 + i];                   /* sum of lambda_0..3 */
    }
    /* p_kb = rot(sum lambda_r, Z - p0_shift). */
    pextend(tmp, Z);
    struct ldpc_edge e0 = {26, (uint16_t)(g->p0_shift ? Z - g->p0_shift : 0)};
    uint8_t *p0 = x + kb * PEB_MAX;
#if NR5G_SIMD
    for (int i = 0; i < wb; i += 16)
        pv_st(p0 + i, PV_ZERO);
#else
    memset(p0, 0, wb);
#endif
    pacc(Z, &e0, 1, -1, x, p0);
    pextend(p0, Z);
    /* Remaining core parity: row r has one unknown column with shift 0. */
    for (int step = 0; step < 3; step++) {
        int r = g->solve_row[step], col = g->solve_col[step];
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        int n0 = 0;
        while (n0 < rw->d && ed[n0].col < kb)
            n0++;
        uint8_t *xc = x + col * PEB_MAX;
        vcopy(xc, lam[r], wb, 48);
        pacc(Z, ed + n0, rw->d - n0, col, x, xc);
        pextend(xc, Z);
    }
    pv_edges(x, t->e + t->nlam, t->next, ro, nv);
}

/* Row r >= 4 of the extension (Z bits from bit 0) into out. */
static inline void ext_row(const uint8_t *ro, int r, int wb, uint8_t *out)
{
    const uint8_t *a = ro + 48 * (r - 4);
    if (r == 4) {
        vcopy(out, a, wb, 48);
        return;
    }
#if NR5G_SIMD
    for (int i = 0; i < wb; i += 16)
        pv_st(out + i, pv_xor(pv_ld(a + i), pv_ld(a - 48 + i)));
#else
    for (int i = 0; i < wb; i++)
        out[i] = a[i] ^ a[i - 48];
#endif
}

/* ---- Small lifting sizes (Z <= 64): one column per 64-bit word ----
 * Column bits MSB first in the low Z bits of a word (position 0 = bit Z - 1);
 * rot(x, s), position i <- x[(i + s) mod Z], is a rotate left by s within Z
 * bits. For Z <= 32 the column is kept doubled (x << Z | x) and rot is one
 * shift right by Z - s; otherwise x << s | (x >> 1) >> (Z - 1 - s). Rows
 * are running sums over a flat edge list (stored after every edge, row r =
 * P_r ^ P_{r-1}, masked to Z bits), so the edge loop has no row structure
 * and unrolls freely. Edge lists per (BG, Z): row << 18 | col << 12 | b << 6
 * | a with the shift counts a = Z - s (Z <= 32), or a = s and b = Z - 1 - s;
 * the information edges of rows 0..3, then all edges of rows 4.. */
struct small_tab {
    const struct ldpc_graph *g;
    uint16_t nlam, next;
    uint32_t e[];
};
static struct small_tab *small_tabs[2][65];

static const struct small_tab *small_tab(const struct ldpc_graph *g)
{
    struct small_tab **slot = &small_tabs[g->bg - 1][g->Z];
    struct small_tab *t = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (t)
        return t;
    int n = 0;
    for (int r = 0; r < g->rows; r++)
        n += g->row[r].d;
    t = calloc(1, sizeof *t + sizeof(uint32_t) * n);
    n = 0;
    for (int r = 0; r < g->rows; r++) {
        const struct ldpc_edge *ed = &g->edge[g->row[r].first];
        for (int e = 0; e < g->row[r].d; e++)
            if (r >= 4 || ed[e].col < g->kb) {
                int sh = ed[e].shift, a = g->Z <= 32 ? g->Z - sh : sh, b = g->Z - 1 - sh;
                t->e[n++] = (uint32_t)(r < 4 ? r : r - 4) << 18 | ed[e].col << 12 | b << 6 | a;
            }
        if (r == 3)
            t->nlam = (uint16_t)n;
    }
    t->next = (uint16_t)(n - t->nlam);
    t->g = g;
    struct small_tab *expect = NULL;
    if (!__atomic_compare_exchange_n(slot, &expect, t, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(t);
        t = expect;
    }
    return t;
}

/* Running sums of rot(col, shift) over n edges into out[row]. */
static void small_run(const uint64_t *restrict x, const uint64_t *restrict xh,
                      const uint32_t *restrict e, int n, uint64_t *restrict out, int Z)
{
    uint64_t a = 0;
    int i = 0;
    if (Z <= 32) {
#define SE(v) (x[(v) >> 12 & 31] >> ((v) & 63))
        for (; i + 8 <= n; i += 8) {
            uint32_t v[8];
            uint64_t t[8];
            for (int k = 0; k < 8; k++)
                v[k] = e[i + k];
            for (int k = 0; k < 8; k++)
                t[k] = SE(v[k]);
            for (int k = 0; k < 8; k++)
                a ^= t[k], out[v[k] >> 18] = a;
        }
        for (; i < n; i++)
            a ^= SE(e[i]), out[e[i] >> 18] = a;
#undef SE
    } else {
#define SE(v) (x[(v) >> 12 & 31] << ((v) & 63) | xh[(v) >> 12 & 31] >> ((v) >> 6 & 63))
        for (; i + 2 <= n; i += 2) {
            uint32_t v0 = e[i], v1 = e[i + 1];
            uint64_t t0 = SE(v0), t1 = SE(v1);
            a ^= t0, out[v0 >> 18] = a;
            a ^= t1, out[v1 >> 18] = a;
        }
        for (; i < n; i++)
            a ^= SE(e[i]), out[e[i] >> 18] = a;
#undef SE
    }
}

/* x[0..kb-1]: information columns. Fills x[kb..kb+3] (core parity) and
 * rows[0..rows-5] (extension parity), all masked to Z bits. */
static void enc_small(const struct ldpc_graph *g, uint64_t x[26], uint64_t *rows)
{
    const int Z = g->Z, kb = g->kb;
    const uint64_t mask = Z == 64 ? ~0ull : (1ull << Z) - 1;
    const struct small_tab *t = small_tab(g);
    uint64_t xs[26], xh[26], lp[4];
    /* the shift source per column: doubled (Z <= 32) or plain plus x >> 1 */
#define SETCOL(c) (xs[c] = Z <= 32 ? x[c] << Z | x[c] : x[c], xh[c] = x[c] >> 1)
    for (int c = 0; c < kb; c++)
        SETCOL(c);
    small_run(xs, xh, t->e, t->nlam, lp, Z);
    uint64_t lam[4] = {lp[0] & mask, (lp[1] ^ lp[0]) & mask, (lp[2] ^ lp[1]) & mask,
                       (lp[3] ^ lp[2]) & mask};
    /* p_kb = rot(sum lambda_r, Z - p0_shift). */
    uint64_t sum = lp[3] & mask;
    int sh = g->p0_shift ? Z - g->p0_shift : 0;
    x[kb] = (sum << sh | (sum >> 1) >> (Z - 1 - sh)) & mask;
    SETCOL(kb);
    for (int step = 0; step < 3; step++) {
        int r = g->solve_row[step], col = g->solve_col[step];
        const struct ldpc_edge *ed = &g->edge[g->row[r].first];
        uint64_t a = lam[r];
        for (int e = 0; e < g->row[r].d; e++) {
            int c = ed[e].col, s = ed[e].shift;
            if (c >= kb && c != col)
                a ^= x[c] << s | (x[c] >> 1) >> (Z - 1 - s);
        }
        x[col] = a & mask;
        SETCOL(col);
    }
#undef SETCOL
    small_run(xs, xh, t->e + t->nlam, t->next, rows, Z);
    uint64_t prev = 0;
    for (int r = 0; r < g->rows - 4; r++) {
        uint64_t v = rows[r];
        rows[r] = (v ^ prev) & mask;
        prev = v;
    }
}

/* Z bits of v (MSB first) -> Z bytes at d; 8 at a time by a multiply
 * spread. room: bytes writable at d (>= Z); the last group of 8 may spill
 * past d + Z when room allows. */
static inline void unpack_word(uint64_t v, int Z, uint8_t *d, size_t room)
{
    int i = 0, spill = room >= (size_t)((Z + 7) & ~7);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    for (; i + 8 <= Z || (spill && i < Z); i += 8) {
        unsigned b = i + 8 <= Z ? (unsigned)(v >> (Z - 8 - i)) & 0xff
                                : (unsigned)(v << (8 - (Z - i))) & 0xff;
        uint64_t w = ((b * 0x8040201008040201ull) >> 7) & 0x0101010101010101ull;
        memcpy(d + i, &w, 8);
    }
#endif
    for (; i < Z; i++)
        d[i] = (uint8_t)(v >> (Z - 1 - i) & 1);
}

static void encode_small_bytes(const struct ldpc_graph *g, const uint8_t *c, uint8_t *d)
{
    const int Z = g->Z, kb = g->kb;
    uint64_t x[26], rows[42];
    for (int col = 0; col < kb; col++) {
        const uint8_t *cc = c + col * Z;
        uint64_t v = 0;
        int i = 0;
        for (; i + 8 <= Z; i += 8) {
            uint64_t w;
            memcpy(&w, cc + i, 8);
            v = v << 8 | (w * 0x8040201008040201ull) >> 56;
        }
        if (i < Z && Z >= 8) {                  /* tail: the last 8 bits, low Z - i of them */
            uint64_t w;
            memcpy(&w, cc + Z - 8, 8);
            v = v << (Z - i) | (((w * 0x8040201008040201ull) >> 56) & ((1u << (Z - i)) - 1));
            i = Z;
        }
        for (; i < Z; i++)
            v = v << 1 | (cc[i] & 1);
        x[col] = v;
    }
    enc_small(g, x, rows);
    const size_t N = (size_t)(kb + g->rows - 2) * Z;
    memcpy(d, c + 2 * Z, (size_t)(kb - 2) * Z);
    for (int p = 0; p < 4; p++)
        unpack_word(x[kb + p], Z, d + (size_t)(kb - 2 + p) * Z, N - (size_t)(kb - 2 + p) * Z);
    for (int r = 4; r < g->rows; r++) {
        size_t o = (size_t)(g->row[r].deg1_col - 2) * Z;
        unpack_word(rows[r - 4], Z, d + o, N - o);
    }
}

static inline uint64_t be64(const uint8_t *p)
{
    uint64_t w;
    memcpy(&w, p, 8);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    w = __builtin_bswap64(w);
#endif
    return w;
}

static inline void be64_put(uint8_t *p, uint64_t w)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    w = __builtin_bswap64(w);
#endif
    memcpy(p, &w, 8);
}

static void encode_small_packed(const struct ldpc_graph *g, const uint8_t *c, uint8_t *d)
{
    const int Z = g->Z, kb = g->kb;
    const size_t K = (size_t)kb * Z, cbytes = (K + 7) / 8;
    uint8_t cp[22 * 64 / 8 + 16];               /* c with zero padding for 9-byte reads */
    uint64_t x[26], rows[42], out[46];
    memcpy(cp, c, cbytes);
    memset(cp + cbytes, 0, 16);
    for (int col = 0; col < kb; col++) {
        size_t o = (size_t)col * Z;
        const uint8_t *q = cp + o / 8;
        int r = o & 7;
        x[col] = (be64(q) << r | (uint64_t)q[8] >> (8 - r)) >> (64 - Z);
    }
    enc_small(g, x, rows);
    /* Systematic part from bit 2Z (8 bytes per step on the padded copy). */
    size_t nsys = (size_t)(kb - 2) * Z, nb = (nsys + 7) / 8, j = 0;
    if (!((2 * Z) & 7)) {
        memcpy(d, c + 2 * Z / 8, nb);
    } else {
        int sr = (2 * Z) & 7;
        const uint8_t *q = cp + 2 * Z / 8;
        for (; j + 8 <= nb; j += 8)
            be64_put(d + j, be64(q + j) << sr | (uint64_t)q[j + 8] >> (8 - sr));
        for (; j < nb; j++)
            d[j] = (uint8_t)(q[j] << sr | q[j + 1] >> (8 - sr));
    }
    /* Parity blocks in column order through a 64-bit bit writer: acc holds
     * n < 64 pending bits (garbage above them is shifted out). */
    int np = g->rows;
    for (int p = 0; p < 4; p++)
        out[p] = x[kb + p];
    for (int r = 4; r < g->rows; r++)
        out[g->row[r].deg1_col - kb] = rows[r - 4];
    uint8_t *w = d + nsys / 8;
    int n = nsys & 7;
    uint64_t acc = n ? (uint64_t)(*w >> (8 - n)) : 0;
    for (int k = 0; k < np; k++) {
        uint64_t v = out[k];
        if (n + Z < 64) {
            acc = acc << Z | v;
            n += Z;
        } else {
            int m = 64 - n;                     /* 1..Z bits of v complete the word */
            be64_put(w, acc << 1 << (m - 1) | v >> (Z - m));
            w += 8;
            acc = v;
            n = Z - m;
        }
    }
    if (n)
        for (acc <<= 64 - n; n > 0; n -= 8, acc <<= 8)
            *w++ = (uint8_t)(acc >> 56);
}

/* The graph, from the encoder's own table cache when it is built (skips
 * ldpc_graph()'s lifting-size search). */
static const struct ldpc_graph *enc_graph(int bg, int Z)
{
    if ((bg == 1 || bg == 2) && Z >= 2 && Z <= 384) {
        const void *t = Z <= 64 ? (const void *)__atomic_load_n(&small_tabs[bg - 1][Z], __ATOMIC_ACQUIRE)
                                : (const void *)__atomic_load_n(&enc_tabs[bg - 1][Z], __ATOMIC_ACQUIRE);
        if (t)
            return Z <= 64 ? ((const struct small_tab *)t)->g : ((const struct enc_tab *)t)->g;
    }
    return ldpc_graph(bg, Z);
}

void nr5g_ldpc_encode(const struct nr5g_ldpc_seg *s, const uint8_t *c, uint8_t *d)
{
    const struct ldpc_graph *g = enc_graph(s->bg, s->Z);
    if (g->Z <= 64) {
        encode_small_bytes(g, c, d);
        return;
    }
    /* Z > 64 is a multiple of 8: columns are whole bytes of the packed
     * input, and the parity blocks are contiguous whole bytes, unpacked in
     * one pass. */
    const int Z = g->Z, kb = g->kb, wb = PWB(Z), zb = Z / 8;
    uint8_t x[27 * PEB_MAX] NR5G_ALIGN(16);
    uint8_t ro[42 * 48] NR5G_ALIGN(16);
    uint8_t cpk[22 * 48] NR5G_ALIGN(16), pp[46 * 48 + 48] NR5G_ALIGN(16);

    pack_bits(c, (size_t)kb * zb, cpk, NULL);
    for (int col = 0; col < kb; col++) {
        vcopy(x + col * PEB_MAX, cpk + col * zb, zb, 48);
        pextend(x + col * PEB_MAX, Z);
    }
    enc_core(g, x, ro);
    for (int p = 0; p < 4; p++)
        vcopy(pp + p * zb, x + (kb + p) * PEB_MAX, zb, 48);
    for (int r = 4; r < g->rows; r++)            /* in increasing order: spill is overwritten */
        ext_row(ro, r, wb, pp + (g->row[r].deg1_col - kb) * zb);
    memcpy(d, c + 2 * Z, (size_t)(kb - 2) * Z);
    unpack_bits(pp, (size_t)g->rows * Z, d + (size_t)(kb - 2) * Z);
}

void nr5g_ldpc_encode_packed(const struct nr5g_ldpc_seg *s, const uint8_t *c, uint8_t *d)
{
    const struct ldpc_graph *g = enc_graph(s->bg, s->Z);
    if (g->Z <= 64) {
        encode_small_packed(g, c, d);
        return;
    }
    /* Z > 64 is a multiple of 8: every block is whole bytes. Blocks are
     * copied as whole 16-byte vectors where the buffers allow (a block's
     * spill is overwritten by the next one), exactly at the ends. */
    const int Z = g->Z, kb = g->kb, wb = PWB(Z), zb = Z / 8;
    uint8_t x[27 * PEB_MAX] NR5G_ALIGN(16);    /* 26 columns, then a scratch one */
    uint8_t ro[42 * 48] NR5G_ALIGN(16), acc[PEB_MAX] NR5G_ALIGN(16);
    const size_t cbytes = (size_t)kb * zb, dbytes = (size_t)(kb - 2 + g->rows) * zb;

    for (int col = 0; col < kb; col++) {
        size_t o = (size_t)col * zb;
        vcopy(x + col * PEB_MAX, c + o, zb, cbytes - o);
        pextend(x + col * PEB_MAX, Z);
    }
    enc_core(g, x, ro);
    /* Systematic part from bit 2Z, then parity blocks in column order. */
    size_t o = (size_t)(kb - 2) * zb;
    memcpy(d, c + 2 * zb, o);
    for (int p = 0; p < 4; p++, o += zb)
        vcopy(d + o, x + (kb + p) * PEB_MAX, zb, dbytes - o);
    for (int r = 4; r < g->rows; r++, o += zb) {
        ext_row(ro, r, wb, acc);
        vcopy(d + o, acc, zb, dbytes - o);
    }
}
