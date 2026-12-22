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

/* ---- Packed encoder ------------------------------------------------------
 * Bits MSB first, 8 per byte. Each column is kept as its periodic bit
 * extension E (bit i = x[i mod Z]); rot(x, s) is then the bit window of E at
 * offset s: byte j = E[b + j] << r | E[b + j + 1] >> (8 - r), b = s / 8,
 * r = s % 8. One 16-byte vector covers 128 bits, so a circulant product is
 * Z/128 load-shift-XOR steps instead of Z/16. */
#define PWB(Z) ((((Z) + 7) / 8 + 15) & ~15)       /* window bytes */
#define PEB(Z) (PWB(Z) + ((Z) + 7) / 8 + 1)       /* extension bytes read */
#define PEB_MAX (PEB(384) + 15)

#if NR5G_NEON
typedef uint8x16_t pvec;
#define PV_ZERO vdupq_n_u8(0)
#define pv_xor veorq_u8
#define pv_ld vld1q_u8
#define pv_st vst1q_u8
struct pshift { int8x16_t l, r; };
static inline struct pshift pshift_of(int r)
{
    return (struct pshift){vdupq_n_s8((int8_t)r), vdupq_n_s8((int8_t)(r - 8))};
}
static inline pvec pwin(const uint8_t *p, struct pshift k)
{
    return vorrq_u8(vshlq_u8(vld1q_u8(p), k.l), vshlq_u8(vld1q_u8(p + 1), k.r));
}
#elif NR5G_SSE
typedef __m128i pvec;
#define PV_ZERO _mm_setzero_si128()
#define pv_xor _mm_xor_si128
#define pv_ld(p) _mm_loadu_si128((const __m128i *)(p))
#define pv_st(p, v) _mm_storeu_si128((__m128i *)(p), v)
struct pshift { __m128i cl, cr, ml, mr; };
static inline struct pshift pshift_of(int r)
{
    return (struct pshift){_mm_cvtsi32_si128(r), _mm_cvtsi32_si128(8 - r),
                           _mm_set1_epi8((char)(0xff << r)), _mm_set1_epi8((char)(0xff >> (8 - r)))};
}
static inline pvec pwin(const uint8_t *p, struct pshift k)
{
    return _mm_or_si128(_mm_and_si128(_mm_sll_epi16(pv_ld(p), k.cl), k.ml),
                        _mm_and_si128(_mm_srl_epi16(pv_ld(p + 1), k.cr), k.mr));
}
#endif

/* e holds Z valid bits from bit 0; extend periodically to PEB(Z) bytes. */
static void pextend(uint8_t *e, int Z)
{
    int n = PEB(Z), k = Z >> 3, v = Z & 7;
    if (!v) {
        for (int j = k; j < n; j += k)
            memcpy(e + j, e, n - j < k ? n - j : k);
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

/* n bits of src from bit offset o (src holds nbytes bytes) -> dst from bit 0. */
static void pget(uint8_t *dst, const uint8_t *src, size_t nbytes, size_t o, int n)
{
    const uint8_t *p = src + (o >> 3);
    size_t avail = nbytes - (o >> 3);
    int r = o & 7, nb = (n + 7) >> 3;
    if (!r) {
        memcpy(dst, p, nb);
        return;
    }
    for (int j = 0; j < nb; j++) {
        unsigned hi = p[j], lo = (size_t)j + 1 < avail ? p[j + 1] : 0;
        dst[j] = (uint8_t)(hi << r | lo >> (8 - r));
    }
}

/* n bits of src (from bit 0) -> dst at bit offset o. Bits of dst before o are
 * kept; the rest of the last byte is cleared (blocks are written in order). */
static void pput(uint8_t *dst, size_t o, const uint8_t *src, int n)
{
    uint8_t *p = dst + (o >> 3);
    int r = o & 7, nb = (n + 7) >> 3, tail = n & 7;
    if (!r) {
        memcpy(p, src, nb);
        if (tail)
            p[nb - 1] &= (uint8_t)(0xff00 >> tail);
        return;
    }
    uint8_t last = src[nb - 1];
    if (tail)
        last &= (uint8_t)(0xff00 >> tail);
    unsigned c = p[0] & (0xff00 >> r);
    for (int j = 0; j < nb - 1; j++) {
        p[j] = (uint8_t)(c | src[j] >> r);
        c = (uint8_t)(src[j] << (8 - r));
    }
    p[nb - 1] = (uint8_t)(c | last >> r);
    if (((r + n - 1) >> 3) == nb)
        p[nb] = (uint8_t)(last << (8 - r));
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

void nr5g_ldpc_encode_packed(const struct nr5g_ldpc_seg *s, const uint8_t *c, uint8_t *d)
{
    const struct ldpc_graph *g = ldpc_graph(s->bg, s->Z);
    int Z = g->Z, kb = g->kb, wb = PWB(Z);
    uint8_t x[27 * PEB_MAX] NR5G_ALIGN(16);    /* 26 columns, then a scratch one */
    uint8_t lam[4][PWB(384)] NR5G_ALIGN(16), acc[PEB_MAX] NR5G_ALIGN(16);
    uint8_t *tmp = x + 26 * PEB_MAX;
    size_t cbytes = ((size_t)kb * Z + 7) / 8;

    for (int col = 0; col < kb; col++) {
        pget(x + col * PEB_MAX, c, cbytes, (size_t)col * Z, Z);
        pextend(x + col * PEB_MAX, Z);
    }
    for (int r = 0; r < 4; r++) {
        const struct ldpc_row *rw = &g->row[r];
        int n = 0;
        while (n < rw->d && g->edge[rw->first + n].col < kb)
            n++;
        memset(lam[r], 0, wb);
        pacc(Z, &g->edge[rw->first], n, -1, x, lam[r]);
    }
    /* p_kb = rot(sum lambda_r, Z - p0_shift). */
    for (int i = 0; i < wb; i++)
        tmp[i] = lam[0][i] ^ lam[1][i] ^ lam[2][i] ^ lam[3][i];
    pextend(tmp, Z);
    struct ldpc_edge e0 = {26, (uint16_t)(g->p0_shift ? Z - g->p0_shift : 0)};
    uint8_t *p0 = x + kb * PEB_MAX;
    memset(p0, 0, wb);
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
        memcpy(xc, lam[r], wb);
        pacc(Z, ed + n0, rw->d - n0, col, x, xc);
        pextend(xc, Z);
    }
    /* Systematic part from bit 2Z, then parity blocks in column order. */
    size_t nsys = (size_t)(kb - 2) * Z;
    if (!((2 * Z) & 7)) {
        memcpy(d, c + 2 * Z / 8, (nsys + 7) / 8);
    } else {
        for (size_t o = 0; o < nsys; o += 8 * PWB(384)) {
            int n = nsys - o < 8 * PWB(384) ? (int)(nsys - o) : 8 * PWB(384);
            pget(acc, c, cbytes, 2 * (size_t)Z + o, n);
            pput(d, o, acc, n);
        }
    }
    for (int p = 0; p < 4; p++)
        pput(d, (size_t)(kb - 2 + p) * Z, x + (kb + p) * PEB_MAX, Z);
    for (int r = 4; r < g->rows; r++) {
        memset(acc, 0, wb);
        pacc(Z, &g->edge[g->row[r].first], g->row[r].d, -1, x, acc);
        pput(d, (size_t)(g->row[r].deg1_col - 2) * Z, acc, Z);
    }
}
