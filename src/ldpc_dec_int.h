/* Internal: LDPC decoder state shared by the scalar and SIMD paths. */
#ifndef NR5G_LDPC_DEC_INT_H
#define NR5G_LDPC_DEC_INT_H
#include "ldpc_int.h"

#define ZPADW(Z, W) (((Z) + (W) - 1) / (W) * (W))
#define APP_OFF 32                       /* scratch before each APP column */
#define AST(Z) (APP_OFF + ZPADW(Z, 32) + 32)

struct nr5g_ldpc_dec {
    int8_t *app;     /* ncore columns, stride AST(Z) */
    int8_t *ch1;     /* degree-1 channel LLRs, stride ZPADW(Z, lanes) */
    int8_t *h1;      /* degree-1 a posteriori values (for the syndrome) */
    int8_t *c2v;
    size_t c2v_size;
};

/* Rows whose degree-1 column starts at or past n_rx carry no information. */
static inline int rows_used(const struct ldpc_graph *g, uint32_t n_rx)
{
    int r = 4;
    while (r < g->rows && (uint32_t)(g->row[r].deg1_col - 2) * g->Z < n_rx)
        r++;
    return r;
}

static inline int cmax_of(const struct nr5g_ldpc_dec_cfg *cfg)
{
    return cfg->c2v_max > 0 && cfg->c2v_max < 127 ? cfg->c2v_max : NR5G_LDPC_C2V_MAX_DEFAULT;
}

int ldpc_decode_v16(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c);
int ldpc_decode_v32(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c);
/* Test hook: 16 caps the SIMD width at 16 lanes, 0 = widest available. */
extern int ldpc_simd_width_cap;

#endif
