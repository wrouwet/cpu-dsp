/* Internal: LDPC decoder state shared by the scalar and SIMD paths. */
#ifndef NR5G_LDPC_DEC_INT_H
#define NR5G_LDPC_DEC_INT_H
#include "ldpc_int.h"

#define ZPADW(Z, W) (((Z) + (W) - 1) / (W) * (W))
#define LDPC_MAX_VW 64                   /* widest vector, lanes */
#define APP_OFF LDPC_MAX_VW              /* scratch before each APP column */
#define AST(Z) (APP_OFF + ZPADW(Z, LDPC_MAX_VW) + LDPC_MAX_VW)

struct nr5g_ldpc_dec {
    int8_t *app;     /* ncore columns, stride AST(Z); column c at app + c*AST + APP_OFF */
    int8_t *ch1;     /* degree-1 channel LLRs, stride ZPADW(Z, lanes) */
    int8_t *h1;      /* degree-1 a posteriori values (for the syndrome) */
    int8_t *c2v;
    size_t c2v_size;
};

/* Rows whose degree-1 column starts at or past n_rx carry no information
 * (5G); graphs without degree-1 columns use every row. */
static inline int rows_used(const struct ldpc_graph *g, uint32_t n_rx)
{
    if (g->rows <= 4 || g->row[4].deg1_col < 0)
        return g->rows;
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
int ldpc_decode_v64(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c);
int ldpc_decode_sve32(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c);
int ldpc_decode_sve64(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c);
/* Is early termination tested after row r? At the end of each iteration;
 * with a CRC also at three points in between when there are many rows (at
 * high rate an iteration costs little more than the test itself). */
static inline int ldpc_stop_point(const struct nr5g_ldpc_dec_cfg *cfg, int r, int nrows)
{
    if (r == nrows - 1)
        return !cfg->fixed_iter;
    return cfg->crc_len && !cfg->fixed_iter && nrows >= 16 && (r + 1) % ((nrows + 3) / 4) == 0;
}
/* Z > 64: the parity checks (with a CRC, those of the core rows) and the CRC
 * on packed hard decisions; degree-1 values every hstride bytes. */
int ldpc_syndrome_packed(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g, int nrows,
                         int hstride, const struct nr5g_ldpc_dec_cfg *cfg);
int ldpc_crc_ok(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                const struct nr5g_ldpc_dec_cfg *cfg);

/* Decode on any graph; w holds the transmitted columns (from npunct on),
 * column-major, Z LLRs each. */
int ldpc_decode_graph(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c);
int ldpc_decode_scalar(const struct ldpc_graph *g, const struct nr5g_ldpc_dec_cfg *cfg,
                       uint32_t n_rx, const int8_t *w, uint8_t *c, int8_t *a, int8_t *c2v,
                       int8_t *h1, int W);
/* Lanes (chunk width W) the decoder will use for this Z. */
int ldpc_simd_width(int Z);
/* Test hook: caps the SIMD width at this many lanes; 0 = widest available. */
extern int ldpc_simd_width_cap;

#endif
