/* Polar-coded control channels: DCI (7.3), PBCH (7.1.4-7.1.5) and UCI
 * (6.3.1.2.1-6.3.1.5). */
#include <string.h>
#include "nr5g/nr5g.h"

/* ---- DCI ---- */

/* c = a | CRC24C(ones24 | a), last 16 CRC bits XOR RNTI (MSB first). */
static void dci_crc(const uint8_t *a, int A, uint16_t rnti, uint8_t *crc)
{
    uint8_t buf[24 + 140];
    memset(buf, 1, 24);
    memcpy(buf + 24, a, A);
    uint32_t p = nr5g_crc(NR5G_CRC24C, buf, 24 + A);
    for (int i = 0; i < 24; i++)
        crc[i] = (p >> (23 - i)) & 1;
    for (int i = 0; i < 16; i++)
        crc[8 + i] ^= (rnti >> (15 - i)) & 1;
}

int nr5g_dci_encode(const uint8_t *a, int A, uint16_t rnti, int E, uint8_t *f)
{
    struct nr5g_polar p;
    if (A < 12 || A > 140 || nr5g_polar_setup(&p, A + 24, E, 9, 1, 0, 0, 0))
        return -1;
    uint8_t c[164];
    memcpy(c, a, A);
    dci_crc(a, A, rnti, c + A);
    nr5g_polar_encode(&p, c, f);
    return 0;
}

struct dci_ctx { int A; uint16_t rnti; };

static int dci_check(const uint8_t *c, int K, void *ctx)
{
    const struct dci_ctx *x = ctx;
    uint8_t crc[24];
    dci_crc(c, x->A, x->rnti, crc);
    return !memcmp(crc, c + x->A, 24);
}

int nr5g_dci_decode(struct nr5g_polar_dec *d, const int8_t *llr, int A, uint16_t rnti, int E,
                    uint8_t *a)
{
    const struct nr5g_polar *p;
    if (A < 12 || A > 140 || !(p = nr5g_polar_dec_code(d, A + 24, E, 9, 1, 0, 0, 0)))
        return -1;
    int16_t dl[NR5G_POLAR_NMAX];
    uint8_t c[164];
    nr5g_polar_rate_recover(p, llr, dl);
    struct dci_ctx x = {A, rnti};
    int r = nr5g_polar_decode(d, p, dl, dci_check, &x, c);
    memcpy(a, c, A);
    return r;
}

/* ---- PBCH ---- */

int nr5g_pbch_encode(const uint8_t *a, uint8_t *f)
{
    struct nr5g_polar p;
    nr5g_polar_setup(&p, 56, 864, 9, 1, 0, 0, 0);
    uint8_t c[56];
    memcpy(c, a, 32);
    nr5g_crc_attach(NR5G_CRC24C, c, 32);
    nr5g_polar_encode(&p, c, f);
    return 0;
}

static int crc_check(const uint8_t *c, int K, void *ctx)
{
    return nr5g_crc(*(const enum nr5g_crc_type *)ctx, c, K) == 0;
}

int nr5g_pbch_decode(struct nr5g_polar_dec *d, const int8_t *llr, uint8_t *a)
{
    const struct nr5g_polar *p = nr5g_polar_dec_code(d, 56, 864, 9, 1, 0, 0, 0);
    int16_t dl[NR5G_POLAR_NMAX];
    uint8_t c[56];
    enum nr5g_crc_type t = NR5G_CRC24C;
    nr5g_polar_rate_recover(p, llr, dl);
    int r = nr5g_polar_decode(d, p, dl, crc_check, &t, c);
    memcpy(a, c, 32);
    return r;
}

/* ---- UCI ---- */

struct uci_seg {
    int C, L, Ap, Kr, Er;
    enum nr5g_crc_type crc;
    struct nr5g_polar p;
};

static int uci_params(int A, int E, struct uci_seg *s, int *npc, int *wm)
{
    if (A < 12 || A > 1706)
        return -1;
    s->C = ((A >= 360 && E >= 1088) || A >= 1013) ? 2 : 1;
    s->L = A <= 19 ? 6 : 11;
    s->crc = A <= 19 ? NR5G_CRC6 : NR5G_CRC11;
    s->Ap = (A + s->C - 1) / s->C * s->C;
    s->Kr = s->Ap / s->C + s->L;
    s->Er = E / s->C;
    *npc = s->Kr >= 18 && s->Kr <= 25 ? 3 : 0;
    *wm = *npc && s->Er - s->Kr + 3 > 192;
    return 0;
}

static int uci_setup(int A, int E, struct uci_seg *s)
{
    int npc, wm;
    if (uci_params(A, E, s, &npc, &wm))
        return -1;
    return nr5g_polar_setup(&s->p, s->Kr, s->Er, 10, 0, 1, npc, wm);
}

int nr5g_uci_polar_encode(const uint8_t *a, int A, int E_uci, uint8_t *g)
{
    struct uci_seg s;
    if (uci_setup(A, E_uci, &s))
        return -1;
    uint8_t ap[1706 + 1];
    int pad = s.Ap - A;
    memset(ap, 0, pad);
    memcpy(ap + pad, a, A);
    for (int r = 0; r < s.C; r++) {
        uint8_t c[1024];
        int nd = s.Ap / s.C;
        memcpy(c, ap + r * nd, nd);
        nr5g_crc_attach(s.crc, c, nd);
        nr5g_polar_encode(&s.p, c, g + r * s.Er);
    }
    memset(g + s.C * s.Er, 0, E_uci - s.C * s.Er);
    return 0;
}

int nr5g_uci_polar_decode(struct nr5g_polar_dec *d, const int8_t *llr, int A, int E_uci,
                          uint8_t *a)
{
    struct uci_seg s;
    int npc, wm;
    const struct nr5g_polar *p;
    if (uci_params(A, E_uci, &s, &npc, &wm) ||
        !(p = nr5g_polar_dec_code(d, s.Kr, s.Er, 10, 0, 1, npc, wm)))
        return -1;
    uint8_t ap[1706 + 1];
    int ok = 0, nd = s.Ap / s.C;
    for (int r = 0; r < s.C; r++) {
        int16_t dl[NR5G_POLAR_NMAX];
        uint8_t c[1024];
        nr5g_polar_rate_recover(p, llr + r * s.Er, dl);
        if (nr5g_polar_decode(d, p, dl, crc_check, &s.crc, c))
            ok = -1;
        memcpy(ap + r * nd, c, nd);
    }
    memcpy(a, ap + (s.Ap - A), A);
    return ok;
}
