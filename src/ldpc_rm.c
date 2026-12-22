/* LDPC base graph selection, segmentation (5.2.2) and rate matching (5.4.2). */
#include <string.h>
#include "ldpc_int.h"
#include "nr5g/tables.h"
#include "simd.h"

int nr5g_ldpc_select_bg(uint32_t A, uint32_t R)
{
    /* 7.2.2: BG2 if A <= 292, or A <= 3824 and R <= 0.67, or R <= 0.25. */
    if (A <= 292 || (A <= 3824 && R * 100 <= 67 * 1024) || R * 4 <= 1024)
        return 2;
    return 1;
}

int nr5g_ldpc_segment(uint32_t B, int bg, struct nr5g_ldpc_seg *s)
{
    uint32_t Kcb = bg == 1 ? 8448 : 3840, L = 0, C = 1, Bp = B;
    if (B > Kcb) {
        L = 24;
        C = (B + Kcb - L - 1) / (Kcb - L);
        Bp = B + C * L;
    }
    uint32_t Kp = (Bp + C - 1) / C;
    if (Kp * C != Bp)
        return -1;  /* B' not divisible by C cannot happen for valid TBS */
    uint32_t Kb = bg == 1 ? 22 : B > 640 ? 10 : B > 560 ? 9 : B > 192 ? 8 : 6;
    uint32_t Z = 0;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) {
            uint32_t z = nr5g_lift_sets[i][j];
            if (z && Kb * z >= Kp && (!Z || z < Z))
                Z = z;
        }
    if (!Z)
        return -1;
    s->bg = bg;
    s->Z = Z;
    s->i_ls = ldpc_lift_index(Z);
    s->C = C;
    s->K = (bg == 1 ? 22 : 10) * Z;
    s->K_prime = Kp;
    s->F = s->K - Kp;
    s->L = L;
    s->N = (bg == 1 ? 66 : 50) * Z;
    return 0;
}

void nr5g_ldpc_cb_get(const struct nr5g_ldpc_seg *s, const uint8_t *b, int r, uint8_t *c)
{
    uint32_t nd = s->K_prime - s->L;
    memcpy(c, b + (size_t)r * nd, nd);
    if (s->L)
        nr5g_crc_attach(NR5G_CRC24B, c, nd);
    memset(c + s->K_prime, 0, s->F);
}

void nr5g_ldpc_rm_params(const struct nr5g_ldpc_seg *s, int rv, uint32_t E,
                         int Qm, uint32_t N_ref, struct nr5g_ldpc_rm *rm)
{
    static const uint8_t num[2][4] = {{0, 17, 33, 56}, {0, 13, 25, 43}};
    uint32_t Ncb = N_ref && N_ref < s->N ? N_ref : s->N;
    uint32_t den = s->bg == 1 ? 66 : 50;
    rm->E = E;
    rm->Ncb = Ncb;
    rm->k0 = (uint32_t)(((uint64_t)num[s->bg - 1][rv & 3] * Ncb) / ((uint64_t)den * s->Z)) * s->Z;
    rm->Qm = Qm;
}

/* Filler bits occupy d[K'-2Z .. K-2Z-1]. */
static inline uint32_t fill_lo(const struct nr5g_ldpc_seg *s) { return s->K_prime - 2 * s->Z; }
static inline uint32_t fill_hi(const struct nr5g_ldpc_seg *s) { return s->K - 2 * s->Z; }

/* Visit the circular buffer from k0, skipping filler, producing E indices
 * as runs [pos, pos+len). Calls fn(ctx, e_index, pos, len). */
#define FOR_EACH_RUN(s, rm, BODY)                                              \
    do {                                                                       \
        uint32_t _k = 0, _j = (rm)->k0, _flo = fill_lo(s), _fhi = fill_hi(s);  \
        while (_k < (rm)->E) {                                                 \
            if (_j >= (rm)->Ncb)                                               \
                _j = 0;                                                        \
            if (_j >= _flo && _j < _fhi) {                                     \
                _j = _fhi;                                                     \
                continue;                                                      \
            }                                                                  \
            uint32_t _end = (_j < _flo && _flo < (rm)->Ncb) ? _flo : (rm)->Ncb; \
            uint32_t _len = _end - _j;                                         \
            if (_len > (rm)->E - _k)                                           \
                _len = (rm)->E - _k;                                           \
            { uint32_t RUN_K = _k, RUN_POS = _j, RUN_LEN = _len; BODY }        \
            _k += _len;                                                        \
            _j += _len;                                                        \
        }                                                                      \
    } while (0)

void nr5g_ldpc_rate_match(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm,
                          const uint8_t *d, uint8_t *e)
{
    uint32_t Qm = rm->Qm, R = rm->E / Qm;
    if (Qm == 1) {
        FOR_EACH_RUN(s, rm, { memcpy(e + RUN_K, d + RUN_POS, RUN_LEN); });
        return;
    }
    /* e'[i*R + j] (bit selection order) goes to e[j*Qm + i]. */
    FOR_EACH_RUN(s, rm, {
        for (uint32_t t = 0; t < RUN_LEN; t++) {
            uint32_t k = RUN_K + t;
            e[(k % R) * Qm + k / R] = d[RUN_POS + t];
        }
    });
}

static inline int8_t sat_add8(int8_t a, int8_t b)
{
    int v = a + b;
    return v > 127 ? 127 : v < -127 ? -127 : v;
}

void nr5g_ldpc_rate_recover(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm,
                            const int8_t *e, int8_t *w)
{
    uint32_t Qm = rm->Qm, R = rm->E / Qm;
    if (Qm == 1) {
        FOR_EACH_RUN(s, rm, {
            uint32_t t = 0;
#if NR5G_NEON
            for (; t + 16 <= RUN_LEN; t += 16)
                vst1q_s8(w + RUN_POS + t, vmaxq_s8(vqaddq_s8(vld1q_s8(w + RUN_POS + t),
                                                            vld1q_s8(e + RUN_K + t)),
                                                  vdupq_n_s8(-127)));
#endif
            for (; t < RUN_LEN; t++)
                w[RUN_POS + t] = sat_add8(w[RUN_POS + t], e[RUN_K + t]);
        });
    } else {
        FOR_EACH_RUN(s, rm, {
            for (uint32_t t = 0; t < RUN_LEN; t++) {
                uint32_t k = RUN_K + t;
                w[RUN_POS + t] = sat_add8(w[RUN_POS + t], e[(k % R) * Qm + k / R]);
            }
        });
    }
    memset(w + fill_lo(s), 127, fill_hi(s) - fill_lo(s));
}
