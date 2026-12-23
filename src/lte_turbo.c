/* LTE turbo code: segmentation (5.1.2), encoder (5.1.3.2), rate matching
 * (5.1.4.1), TS 36.212. */
#include <string.h>
#include "lte/lte.h"
#include "lte/tables.h"
#include "nr5g/nr5g.h"

static int qpp_index(int K)
{
    int lo = 0, hi = LTE_TURBO_NK - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (lte_qpp_tab[m].K == K)
            return m;
        if (lte_qpp_tab[m].K < K)
            lo = m + 1;
        else
            hi = m - 1;
    }
    return -1;
}

int lte_turbo_segment(uint32_t B, struct lte_seg *s)
{
    const uint32_t Z = 6144;
    uint32_t L = 0, C = 1, Bp = B;
    if (B > Z) {
        L = 24;
        C = (B + Z - L - 1) / (Z - L);
        Bp = B + C * L;
    }
    int ip = 0;
    while (ip < LTE_TURBO_NK && (uint32_t)C * lte_qpp_tab[ip].K < Bp)
        ip++;
    if (ip == LTE_TURBO_NK)
        return -1;
    s->C = C;
    s->L = L;
    s->Kplus = lte_qpp_tab[ip].K;
    if (C == 1) {
        s->Cplus = 1;
        s->Kminus = 0;
        s->Cminus = 0;
    } else {
        s->Kminus = ip > 0 ? lte_qpp_tab[ip - 1].K : 0;
        uint32_t dK = s->Kplus - s->Kminus;
        s->Cminus = (C * s->Kplus - Bp) / dK;
        s->Cplus = C - s->Cminus;
    }
    s->F = s->Cplus * s->Kplus + s->Cminus * s->Kminus - Bp;
    return 0;
}

int lte_turbo_K(const struct lte_seg *s, int r)
{
    return r < s->Cminus ? s->Kminus : s->Kplus;
}

void lte_turbo_cb_get(const struct lte_seg *s, const uint8_t *b, int r, uint8_t *c)
{
    /* Source offset of block r: blocks before it carry K - L data bits,
     * block 0 also F filler bits. */
    size_t off = 0;
    for (int i = 0; i < r; i++)
        off += lte_turbo_K(s, i) - s->L - (i == 0 ? s->F : 0);
    int K = lte_turbo_K(s, r), f = r == 0 ? s->F : 0;
    memset(c, 0, f);
    memcpy(c + f, b + off, K - s->L - f);
    if (s->L)
        nr5g_crc_attach(NR5G_CRC24B, c, K - s->L);
}

/* Constituent encoder state st = D1<<2 | D2<<1 | D3, a = u ^ D2 ^ D3,
 * parity z = a ^ D1 ^ D3, next state (a, D1, D2). Eight steps at a time:
 * rsc_tab[st][u] = parity bits << 3 | next state for input bits u (bit i
 * = step i); rsc_unpack[z] spreads 8 bits over 8 bytes. */
static uint16_t rsc_tab[8][256];
static uint64_t rsc_unpack[256];
static int rsc_ready;

static void rsc_init(void)
{
    for (int st0 = 0; st0 < 8; st0++)
        for (int u = 0; u < 256; u++) {
            int st = st0, z = 0;
            for (int i = 0; i < 8; i++) {
                int d1 = st >> 2, d2 = st >> 1 & 1, d3 = st & 1;
                int a = (u >> i & 1) ^ d2 ^ d3;
                z |= (a ^ d1 ^ d3) << i;
                st = a << 2 | d1 << 1 | d2;
            }
            rsc_tab[st0][u] = (uint16_t)(z << 3 | st);
        }
    for (int z = 0; z < 256; z++) {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++)
            v |= (uint64_t)(z >> i & 1) << (8 * i);
        rsc_unpack[z] = v;
    }
    rsc_ready = 1;
}

static void rsc(const uint8_t *u, int K, uint8_t *z, uint8_t tail[6])
{
    if (!rsc_ready)
        rsc_init();
    int st = 0, k = 0;
    for (; k + 8 <= K; k += 8) {
        uint64_t x;
        memcpy(&x, u + k, 8);
        /* bytes 0/1 -> bit i = byte i */
        int in = (int)(((x & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56);
        int t = rsc_tab[st][in];
        st = t & 7;
        uint64_t o = rsc_unpack[t >> 3];
        memcpy(z + k, &o, 8);
    }
    for (; k < K; k++) {
        int d1 = st >> 2, d2 = st >> 1 & 1, d3 = st & 1;
        int a = (u[k] & 1) ^ d2 ^ d3;
        z[k] = a ^ d1 ^ d3;
        st = a << 2 | d1 << 1 | d2;
    }
    for (int k = 0; k < 3; k++) {            /* tail: x = feedback, a = 0 */
        int d1 = st >> 2, d2 = st >> 1 & 1, d3 = st & 1;
        tail[2 * k] = d2 ^ d3;
        tail[2 * k + 1] = d1 ^ d3;
        st = d1 << 1 | d2;
    }
}

int lte_turbo_encode(int K, const uint8_t *c, uint8_t *d)
{
    int qi = qpp_index(K);
    if (qi < 0)
        return -1;
    const int D = K + 4;
    uint8_t ci[6144], z2[6144], t1[6], t2[6];
    /* Pi(i) = f1 i + f2 i^2 mod K, stepped: Pi(i + 1) = Pi(i) + g(i),
     * g(i) = f1 + f2 (2 i + 1), g(i + 1) = g(i) + 2 f2, all mod K. */
    uint32_t f1 = lte_qpp_tab[qi].f1, f2 = lte_qpp_tab[qi].f2;
    uint32_t pi = 0, g = (f1 + f2) % K, g2 = 2 * f2 % K;
    for (int i = 0; i < K; i++) {
        ci[i] = c[pi];
        pi += g;
        pi -= pi >= (uint32_t)K ? K : 0;
        g += g2;
        g -= g >= (uint32_t)K ? K : 0;
    }
    uint8_t *d0 = d, *d1 = d + D, *d2 = d + 2 * D;
    memcpy(d0, c, K);
    rsc(c, K, d1, t1);
    rsc(ci, K, z2, t2);
    memcpy(d2, z2, K);
    /* t[2k] = x_{K+k}, t[2k+1] = z_{K+k}. */
    d0[K] = t1[0];     d0[K + 1] = t1[3]; d0[K + 2] = t2[0]; d0[K + 3] = t2[3];
    d1[K] = t1[1];     d1[K + 1] = t1[4]; d1[K + 2] = t2[1]; d1[K + 3] = t2[4];
    d2[K] = t1[2];     d2[K + 1] = t1[5]; d2[K + 2] = t2[2]; d2[K + 3] = t2[5];
    return 0;
}

/* ---- rate matching ---- */

int lte_turbo_rm_params(int K, int F, int rv, uint32_t E, uint32_t Ncb, struct lte_rm *rm)
{
    if (qpp_index(K) < 0)
        return -1;
    rm->K = K;
    rm->F = F;
    rm->R = (K + 4 + 31) / 32;
    rm->Kpi = 32u * rm->R;
    rm->Kw = 3 * rm->Kpi;
    rm->Ncb = Ncb && Ncb < rm->Kw ? Ncb : rm->Kw;
    uint32_t c8r = (rm->Ncb + 8 * rm->R - 1) / (8 * rm->R);
    rm->k0 = rm->R * (2 * c8r * (rv & 3) + 2);
    rm->E = E;
    return 0;
}

/* map[k] = d-domain index (stream * (K+4) + j) of circular-buffer position
 * k < Kw, or -1 for a NULL (dummy or filler). Column c of the sub-block
 * interleaver holds positions c R .. c R + R - 1 (rows r), at y = 32 r +
 * P(c) in stream 0 and 1; stream 2 is shifted by one: (32 r + P(c) + 1)
 * mod Kpi. */
#define LTE_KW_MAX (3 * 32 * ((6144 + 4 + 31) / 32))
static void rm_map(const struct lte_rm *rm, int16_t *map)
{
    const int D = rm->K + 4, R = rm->R, ND = 32 * R - D, Kpi = rm->Kpi, F = rm->F;
    for (int c = 0; c < 32; c++)
        for (int r = 0; r < R; r++) {
            int y = 32 * r + lte_subblock_pi[c], m = c * R + r, j = y - ND;
            int y2 = y + 1 == Kpi ? 0 : y + 1, j2 = y2 - ND;
            map[m] = j < F ? -1 : j;                 /* also j < 0: F >= 0 */
            map[Kpi + 2 * m] = j < F ? -1 : D + j;
            map[Kpi + 2 * m + 1] = j2 < 0 ? -1 : 2 * D + j2;
        }
}

void lte_turbo_rate_match(const struct lte_rm *rm, const uint8_t *d, uint8_t *e)
{
    int16_t map[LTE_KW_MAX];
    rm_map(rm, map);
    const uint32_t E = rm->E, Ncb = rm->Ncb;
    uint32_t k = 0, j = rm->k0 % Ncb;
    while (k < E) {
        int p = map[j];
        if (p >= 0)
            e[k++] = d[p];
        if (++j == Ncb)
            j = 0;
    }
}

void lte_turbo_rate_recover(const struct lte_rm *rm, const int8_t *e, int8_t *w)
{
    int16_t map[LTE_KW_MAX];
    rm_map(rm, map);
    const uint32_t E = rm->E, Ncb = rm->Ncb;
    uint32_t k = 0, j = rm->k0 % Ncb;
    while (k < E) {
        int p = map[j];
        if (p >= 0) {
            int v = w[p] + e[k++];
            w[p] = v > 127 ? 127 : v < -127 ? -127 : v;
        }
        if (++j == Ncb)
            j = 0;
    }
    const int D = rm->K + 4;
    memset(w, 127, rm->F);
    memset(w + D, 127, rm->F);
}
