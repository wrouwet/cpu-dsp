/* lte: 3GPP TS 36.212 turbo coding.
 *
 * Conventions as in nr5g.h: bits one per byte, LLRs int8 (or int16 where
 * stated), positive means bit 0.
 */
#ifndef LTE_H
#define LTE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* Code block segmentation (5.1.2). B = TB size + 24 (CRC24A). */
struct lte_seg {
    uint16_t C, Cplus, Cminus;
    uint16_t Kplus, Kminus;
    uint16_t F;            /* filler bits at the start of block 0 */
    uint8_t L;             /* CB CRC length: 24 if C > 1 */
};
int lte_turbo_segment(uint32_t B, struct lte_seg *s);
int lte_turbo_K(const struct lte_seg *s, int r);
/* Code block r of b[0..B-1] -> c[0..K_r-1] (filler bits as 0, CB CRC24B). */
void lte_turbo_cb_get(const struct lte_seg *s, const uint8_t *b, int r, uint8_t *c);

/* Turbo encoder (5.1.3.2): c[0..K-1] -> d[3][K+4] (d + 0, d + K+4, d + 2(K+4)),
 * including the 12 trellis termination bits. K must be a QPP size. */
int lte_turbo_encode(int K, const uint8_t *c, uint8_t *d);

/* Rate matching (5.1.4.1) for one code block. */
struct lte_rm {
    uint16_t K, F;         /* block size, filler bits (block 0 only) */
    uint16_t R;            /* sub-block interleaver rows */
    uint32_t Kpi, Kw, Ncb, k0, E;
};
/* Ncb = 0 means Kw (no soft-buffer limit). */
int lte_turbo_rm_params(int K, int F, int rv, uint32_t E, uint32_t Ncb, struct lte_rm *rm);
void lte_turbo_rate_match(const struct lte_rm *rm, const uint8_t *d, uint8_t *e);
/* LLRs e[0..E-1] are added (saturating) into the d-domain soft buffer
 * w[3][K+4] (zero it before the first transmission). Filler positions are
 * set to +127. */
void lte_turbo_rate_recover(const struct lte_rm *rm, const int8_t *e, int8_t *w);
/* HARQ: w holds one HARQ process's soft buffer for the code block; zero it on
 * new data and call lte_turbo_rate_recover once per (re)transmission (any
 * rv; incremental redundancy and chase combining). LLRs on an absolute scale,
 * not normalised per transmission. Soft-buffer limit for the downlink
 * (36.212 5.1.4.1.2): N_cb = min(floor(N_soft / (K_C K_MIMO M) / C), K_w) with
 * M = min(M_DL_HARQ, M_limit); pass it as Ncb to lte_turbo_rm_params (the
 * uplink uses Ncb = 0, i.e. K_w). Kw = 3 * 32 * ceil((K + 4) / 32). */
uint32_t lte_turbo_ncb(uint32_t N_soft, int K_C, int K_MIMO, int M_harq, int C, uint32_t Kw);

/* Max-log-MAP turbo decoder. */
struct lte_turbo_dec;
struct lte_turbo_dec *lte_turbo_dec_new(void);
void lte_turbo_dec_free(struct lte_turbo_dec *d);
/* Metric precision: 16 (default) or 8 (twice the windows per vector;
 * inputs are used as LLR/2 clamped to +-31). */
void lte_turbo_dec_set_bits(struct lte_turbo_dec *d, int bits);
typedef int (*lte_check_fn)(const uint8_t *c, int K, void *ctx);
/* w: soft buffer [3][K+4]. Decodes up to max_iter full iterations; stops
 * early when check (if given) passes on the hard decisions. Returns the
 * iterations used, negated if check never passed. */
int lte_turbo_decode(struct lte_turbo_dec *d, int K, const int8_t *w, int max_iter,
                     lte_check_fn check, void *ctx, uint8_t *c);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
