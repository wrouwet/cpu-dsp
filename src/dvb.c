/* DVB-S2/S2X FEC: BCH (EN 302 307-1 5.3.1) and LDPC (5.3.2).
 *
 * The LDPC code is decoded as a quasi-cyclic code with Z = 360: parity
 * accumulator address a of information group g lands in row group a mod q
 * with circulant shift (360 - a / q) mod 360; parity bit c = q t + v is
 * column group K/360 + v, position t. The staircase then consists of
 * identity blocks plus, in row group 0, a shift-359 block whose check 0
 * entry is missing (handled by the decoder's fix_row/fix_edge).
 */
#include <stdlib.h>
#include <string.h>
#include "dvb/dvb.h"
#include "ldpc_dec_int.h"
#include "dvb_int.h"

const struct dvb_code *dvb_code_find(int std, int frame, int num, int den)
{
    for (int i = 0; i < DVB_NCODES; i++) {
        const struct dvb_code *c = &dvb_codes[i];
        if (c->std == std && c->frame == frame && c->num == num && c->den == den)
            return c;
    }
    return NULL;
}

/* ---- BCH ---- */

static int bch_deg(const struct dvb_code *code) { return code->Nbch - code->Kbch; }

/* Polynomial division by g over bits[0..n-1] (bits[0] = highest power),
 * register of D = deg g bits in 3 words (bit i = coefficient of x^i).
 * encode = 1: remainder of m(x) x^D (LFSR form, for parity);
 * encode = 0: remainder of the received word r(x) itself. */
static void bch_rem(const struct dvb_code *code, const uint8_t *bits, int n, int encode,
                    uint64_t r[3])
{
    const int D = bch_deg(code);
    uint64_t g[3] = {code->g[0], code->g[1], code->g[2]}, mk[3];
    g[D / 64] &= ~(1ull << (D % 64));               /* x^D is implicit */
    for (int w = 0; w < 3; w++) {
        int nb = D - 64 * w;
        mk[w] = nb >= 64 ? ~0ull : nb > 0 ? (1ull << nb) - 1 : 0;
    }
    r[0] = r[1] = r[2] = 0;
    for (int i = 0; i < n; i++) {
        int top = (int)(r[(D - 1) / 64] >> ((D - 1) % 64) & 1);
        int fb = encode ? bits[i] ^ top : top;
        r[2] = (r[2] << 1 | r[1] >> 63) & mk[2];
        r[1] = (r[1] << 1 | r[0] >> 63) & mk[1];
        r[0] = (r[0] << 1 | (encode ? 0 : bits[i])) & mk[0];
        if (fb) {
            r[0] ^= g[0];
            r[1] ^= g[1];
            r[2] ^= g[2];
        }
    }
}

void dvb_bch_encode(const struct dvb_code *code, const uint8_t *m, uint8_t *c)
{
    const int D = bch_deg(code), K = code->Kbch;
    uint64_t r[3];
    bch_rem(code, m, K, 1, r);
    memcpy(c, m, K);
    for (int i = 0; i < D; i++)
        c[K + i] = r[(D - 1 - i) / 64] >> ((D - 1 - i) % 64) & 1;
}

/* GF(2^m) log/antilog tables, m = 14, 15, 16. */
static uint16_t *gf_exp[3], *gf_log[3];

static void gf_init(int f)
{
    if (gf_exp[f])
        return;
    int m = f == 0 ? 16 : f == 1 ? 14 : 15, n = (1 << m) - 1;
    uint16_t *ex = malloc(sizeof(uint16_t) * 2 * (n + 1)), *lg = malloc(sizeof(uint16_t) * (n + 1));
    uint32_t x = 1;
    for (int i = 0; i < n; i++) {
        ex[i] = ex[i + n] = x;
        lg[x] = i;
        x <<= 1;
        if (x >> m)
            x ^= dvb_bch_prim[f];
    }
    lg[0] = 0;
    uint16_t *expect = NULL;
    if (__atomic_compare_exchange_n(&gf_log[f], &expect, lg, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        __atomic_store_n(&gf_exp[f], ex, __ATOMIC_RELEASE);
    else
        free(ex), free(lg);
    while (!__atomic_load_n(&gf_exp[f], __ATOMIC_ACQUIRE))
        ;
}

int dvb_bch_decode(const struct dvb_code *code, uint8_t *c)
{
    const int D = bch_deg(code), N = code->Nbch, t = code->t, f = code->frame;
    const int m = f == 0 ? 16 : f == 1 ? 14 : 15, n = (1 << m) - 1;
    uint64_t r[3];
    bch_rem(code, c, N, 0, r);
    if (!(r[0] | r[1] | r[2]))
        return 0;
    gf_init(f);
    const uint16_t *ex = gf_exp[f], *lg = gf_log[f];
    /* Syndromes S_j = R(alpha^j), j = 1..2t, R = received mod g. */
    int S[2 * 12 + 1];
    for (int j = 1; j <= 2 * t; j++) {
        int s = 0;
        for (int i = 0; i < D; i++)
            if (r[i / 64] >> (i % 64) & 1)
                s ^= ex[(long)j * i % n];
        S[j] = s;
    }
    /* Berlekamp-Massey. */
    int L = 0, lam[2 * 12 + 2] = {1}, B[2 * 12 + 2] = {1}, bb = 1, mm = 1;
    for (int k = 1; k <= 2 * t; k++) {
        int dlt = S[k];
        for (int i = 1; i <= L; i++)
            if (lam[i] && S[k - i])
                dlt ^= ex[lg[lam[i]] + lg[S[k - i]]];
        if (!dlt) {
            mm++;
            continue;
        }
        int T[2 * 12 + 2];
        memcpy(T, lam, sizeof T);
        int coef = ex[(lg[dlt] + n - lg[bb]) % n];
        for (int i = 0; i + mm <= 2 * t + 1; i++)
            if (B[i])
                lam[i + mm] ^= ex[lg[coef] + lg[B[i]]];
        if (2 * L <= k - 1) {
            L = k - L;
            memcpy(B, T, sizeof B);
            bb = dlt;
            mm = 1;
        } else {
            mm++;
        }
    }
    if (L > t)
        return -1;
    /* Chien search: error at x^i iff lambda(alpha^-i) = 0, i < N. */
    int found = 0, pos[12];
    for (int i = 0; i < N && found <= L; i++) {
        int s = 0;
        for (int k = 0; k <= L; k++)
            if (lam[k])
                s ^= ex[(lg[lam[k]] + (long)(n - i % n) * k) % n];
        if (!s) {
            if (found == 12)
                return -1;
            pos[found++] = i;
        }
    }
    if (found != L)
        return -1;
    for (int k = 0; k < found; k++)
        c[N - 1 - pos[k]] ^= 1;
    return found;
}

/* ---- LDPC encoder ---- */

void dvb_ldpc_encode(const struct dvb_code *code, const uint8_t *info, uint8_t *cw)
{
    const int K = code->K, M = code->N - code->K, q = code->q;
    uint8_t *p = cw + K;
    memcpy(cw, info, K);
    memset(p, 0, M);
    for (int g = 0; g < K / 360; g++) {
        const uint16_t *a = dvb_addr + dvb_row_off[code->row0 + g];
        int na = dvb_row_off[code->row0 + g + 1] - dvb_row_off[code->row0 + g];
        for (int m = 0; m < 360; m++)
            if (info[360 * g + m])
                for (int j = 0; j < na; j++)
                    p[(a[j] + m * q) % M] ^= 1;
    }
    for (int c = 1; c < M; c++)
        p[c] ^= p[c - 1];
}

/* ---- LDPC decoder ---- */

static struct ldpc_graph *dvb_graphs[DVB_NCODES];

const struct ldpc_graph *dvb_graph(const struct dvb_code *code)
{
    int idx = code - dvb_codes;
    struct ldpc_graph *g = __atomic_load_n(&dvb_graphs[idx], __ATOMIC_ACQUIRE);
    if (g)
        return g;
    g = calloc(1, sizeof *g);
    const int kb = code->K / 360, q = code->q;
    g->bg = 0;
    g->Z = 360;
    g->rows = q;
    g->cols = kb + q;
    g->kb = kb;
    g->ncore = kb + q;
    g->npunct = 0;
    int n = 0;
    for (int v = 0; v < q; v++) {
        struct ldpc_row *rw = &g->row[v];
        rw->first = n;
        rw->deg1_col = -1;
        for (int gi = 0; gi < kb; gi++)
            for (uint32_t j = dvb_row_off[code->row0 + gi]; j < dvb_row_off[code->row0 + gi + 1]; j++)
                if (dvb_addr[j] % q == v) {
                    g->edge[n].col = gi;
                    g->edge[n].shift = (360 - dvb_addr[j] / q) % 360;
                    n++;
                }
        g->edge[n].col = kb + v;
        g->edge[n].shift = 0;
        n++;
        if (v > 0) {
            g->edge[n].col = kb + v - 1;
            g->edge[n].shift = 0;
        } else {
            g->fix_row = 0;
            g->fix_edge = n - rw->first;
            g->edge[n].col = kb + q - 1;
            g->edge[n].shift = 359;
        }
        n++;
        rw->d = n - rw->first;
    }
    ldpc_graph_finish(g);
    struct ldpc_graph *expect = NULL;
    if (!__atomic_compare_exchange_n(&dvb_graphs[idx], &expect, g, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE)) {
        free(g);
        g = expect;
    }
    return g;
}

/* Parity LLRs from accumulator order (c = q t + v) to QC column order. */
void dvb_qc_llr(const struct dvb_code *code, const int8_t *llr, int8_t *w)
{
    const int K = code->K, q = code->q;
    memcpy(w, llr, K);
    for (int t = 0; t < 360; t++)
        for (int v = 0; v < q; v++)
            w[K + v * 360 + t] = llr[K + q * t + v];
}

struct dvb_ldpc_dec {
    struct nr5g_ldpc_dec *ldpc;
    int8_t *w;
};

struct dvb_ldpc_dec *dvb_ldpc_dec_new(void)
{
    struct dvb_ldpc_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    d->ldpc = nr5g_ldpc_dec_new();
    d->w = malloc(64800 + 64);
    if (!d->ldpc || !d->w) {
        dvb_ldpc_dec_free(d);
        return NULL;
    }
    return d;
}

void dvb_ldpc_dec_free(struct dvb_ldpc_dec *d)
{
    if (!d)
        return;
    nr5g_ldpc_dec_free(d->ldpc);
    free(d->w);
    free(d);
}

int dvb_ldpc_decode(struct dvb_ldpc_dec *d, const struct dvb_code *code,
                    const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *llr, uint8_t *info)
{
    dvb_qc_llr(code, llr, d->w);
    return ldpc_decode_graph(d->ldpc, dvb_graph(code), cfg, code->N, d->w, info);
}
