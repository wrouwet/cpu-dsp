/* Packed syndrome and CRC test for early termination (Z > 64, a multiple of
 * 8). The hard decisions of each column become its periodic bit extension,
 * as in the encoder (ldpc_enc.c), so one 16-byte vector covers 128 checks. */
#include <string.h>
#include "ldpc_dec_int.h"
#include "simd.h"
#include "pbits.h"

#define EXT 112     /* bytes per extended column: 2 * 48 + 1, rounded up */

/* Sign bits of n values (a multiple of 8), MSB first. */
static void pack_signs(const int8_t *a, int n, uint8_t *o)
{
    int i = 0;
#if NR5G_NEON
    static const uint8_t mv[16] = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
    const uint8x16_t m = vld1q_u8(mv);
#define SG(k) vandq_u8(vreinterpretq_u8_s8(vshrq_n_s8(vld1q_s8(a + i + 16 * (k)), 7)), m)
    for (; i + 64 <= n; i += 64) {
        uint8x16_t x = vpaddq_u8(SG(0), SG(1)), y = vpaddq_u8(SG(2), SG(3));
        x = vpaddq_u8(x, y);
        vst1_u8(o + i / 8, vget_low_u8(vpaddq_u8(x, x)));
    }
#undef SG
#elif NR5G_SSE
    const __m128i rev = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    for (; i + 16 <= n; i += 16) {
        int b = _mm_movemask_epi8(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(a + i)), rev));
        o[i / 8] = (uint8_t)b;
        o[i / 8 + 1] = (uint8_t)(b >> 8);
    }
#endif
    for (; i < n; i += 8) {
        int b = 0;
        for (int j = 0; j < 8; j++)
            b = b << 1 | (a[i + j] < 0);
        o[i / 8] = (uint8_t)b;
    }
}

int ldpc_syndrome_packed(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g, int nrows,
                         int hstride, const struct nr5g_ldpc_dec_cfg *cfg)
{
    const int Z = g->Z, k = Z / 8, ast = AST(Z), nv = (k + 15) / 16;
    uint8_t x[26][EXT], info[22 * 48 + 16];
    for (int c = 0; c < g->ncore; c++) {
        pack_signs(d->app + c * ast + APP_OFF, Z, x[c]);
        for (int n = k; n < 2 * k + 17 && n < EXT; n += k)
            memcpy(x[c] + n, x[c], n + k <= EXT ? k : EXT - n);
    }
    for (int r = 0; r < nrows; r++) {
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        uint8_t s[48] = {0};
        if (rw->deg1_col >= 0)
            pack_signs(d->h1 + (rw->deg1_col - g->ncore) * hstride, Z, s);
#if NR5G_SIMD
        pvec a0 = pv_ld(s), a1 = pv_ld(s + 16), a2 = pv_ld(s + 32);
        for (int e = 0; e < rw->d; e++) {
            const uint8_t *p = x[ed[e].col] + (ed[e].shift >> 3);
            struct pshift h = pshift_of(ed[e].shift & 7);
            a0 = pv_xor(a0, pwin(p, h));
            if (nv > 1)
                a1 = pv_xor(a1, pwin(p + 16, h));
            if (nv > 2)
                a2 = pv_xor(a2, pwin(p + 32, h));
        }
        pv_st(s, a0);
        pv_st(s + 16, a1);
        pv_st(s + 32, a2);
#else
        (void)nv;
        for (int e = 0; e < rw->d; e++) {
            const uint8_t *p = x[ed[e].col] + (ed[e].shift >> 3);
            int h = ed[e].shift & 7;
            for (int i = 0; i < k; i++)
                s[i] ^= (uint8_t)(p[i] << h | p[i + 1] >> (8 - h));
        }
#endif
        uint8_t bad = 0;
        for (int i = 0; i < k; i++)
            bad |= s[i];
        if (bad)
            return 0;
    }
    if (!cfg->crc_len)
        return 1;
    for (int c = 0; c < g->kb; c++)
        memcpy(info + c * k, x[c], k);
    return nr5g_crc_packed(cfg->crc, info, cfg->crc_len / 8) == 0;
}
