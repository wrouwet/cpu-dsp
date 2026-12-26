/* nr5g: 3GPP TS 38.212 channel coding for Arm Cortex-A55 NEON.
 *
 * Conventions
 *   bits   one bit per byte, unless a function says "packed" (packed = MSB
 *          first, 8 bits per byte). Each byte must be exactly 0 or 1.
 *   API    every function here is plain C and selects its SIMD/assembly
 *          kernels at run time; results are identical on every target.
 *          Decoder contexts: one per thread. See docs/api.md.
 *   LLRs   int8_t, positive means bit 0, range -127..127
 */
#ifndef NR5G_H
#define NR5G_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* ---- Kernel family (optional; AArch64) ---------------------------------- */

/* The library picks per call between kernels scheduled for in-order cores
 * (Cortex-A55 class) and for out-of-order cores (Cortex-A78 class) from the
 * core the calling thread runs on. A thread that knows where it runs (e.g.
 * pinned to the big cluster) can fix the choice for its own calls, which
 * also skips the per-call lookup on big.LITTLE systems. Results are
 * identical whichever kernels run; this affects speed only. Applies to all
 * nr5g_, lte_ and dvb_ calls made by the calling thread. Returns the
 * previous setting; ignored off AArch64. */
enum nr5g_core { NR5G_CORE_AUTO = 0, NR5G_CORE_LITTLE = 1, NR5G_CORE_BIG = 2 };
int nr5g_set_core(enum nr5g_core c);

/* ---- CRC (TS 38.212 5.1) ------------------------------------------------ */

enum nr5g_crc_type {
    NR5G_CRC24A, NR5G_CRC24B, NR5G_CRC24C, NR5G_CRC16, NR5G_CRC11, NR5G_CRC6,
};

/* CRC of n bits; returns the L parity bits right-aligned. */
uint32_t nr5g_crc(enum nr5g_crc_type t, const uint8_t *bits, size_t n);
/* Same over n_bytes packed bytes (n_bytes * 8 bits). */
uint32_t nr5g_crc_packed(enum nr5g_crc_type t, const uint8_t *bytes, size_t n_bytes);
/* Append L CRC bits to bits[0..n-1] at bits[n..n+L-1]; returns L. */
int nr5g_crc_attach(enum nr5g_crc_type t, uint8_t *bits, size_t n);
int nr5g_crc_len(enum nr5g_crc_type t);

void nr5g_pack(const uint8_t *bits, uint8_t *bytes, size_t nbits);
void nr5g_unpack(const uint8_t *bytes, uint8_t *bits, size_t nbits);

/* ---- LDPC (TS 38.212 5.2.2, 5.3.2, 5.4.2) ------------------------------- */

/* Base graph selection, TS 38.212 7.2.2 / 6.2.2: A = TB size, R = target code
 * rate (x1024 as in the MCS tables). */
int nr5g_ldpc_select_bg(uint32_t A, uint32_t R_x1024);

/* Code block segmentation result (5.2.2). B = TB size + TB CRC length. */
struct nr5g_ldpc_seg {
    uint8_t  bg;       /* 1 or 2 */
    uint16_t Z;        /* lifting size */
    uint8_t  i_ls;     /* lifting set index */
    uint16_t C;        /* number of code blocks */
    uint16_t K;        /* bits per code block incl. CB CRC and filler (22Z / 10Z) */
    uint16_t K_prime;  /* bits per code block incl. CB CRC, excl. filler */
    uint16_t F;        /* filler bits per code block = K - K_prime */
    uint8_t  L;        /* CB CRC length (24 when C > 1, else 0) */
    uint32_t N;        /* encoded bits per code block (66Z / 50Z) */
};
int nr5g_ldpc_segment(uint32_t B, int bg, struct nr5g_ldpc_seg *s);

/* Split TB+CRC bits b[0..B-1] into code block r (K bits: data, CB CRC24B,
 * filler as 0) at c. */
void nr5g_ldpc_cb_get(const struct nr5g_ldpc_seg *s, const uint8_t *b, int r, uint8_t *c);

/* Systematic encoder: c[0..K-1] -> d[0..N-1] (first 2Z columns punctured,
 * filler positions are output as 0). */
void nr5g_ldpc_encode(const struct nr5g_ldpc_seg *s, const uint8_t *c, uint8_t *d);
/* Same on packed bits (MSB first, 8 per byte): c[0..K/8), d[0..N/8), both
 * rounded up to whole bytes; d's padding bits are cleared. About 4-8x faster
 * than the byte version. */
void nr5g_ldpc_encode_packed(const struct nr5g_ldpc_seg *s, const uint8_t *c, uint8_t *d);

/* Rate matching parameters for one code block (5.4.2). */
struct nr5g_ldpc_rm {
    uint32_t E;        /* rate-matched length of this code block */
    uint32_t Ncb;      /* circular buffer length */
    uint32_t k0;       /* start position for rv */
    uint8_t  Qm;       /* modulation order */
};
/* N_ref = 0 means no limited buffer (Ncb = N). */
void nr5g_ldpc_rm_params(const struct nr5g_ldpc_seg *s, int rv, uint32_t E,
                         int Qm, uint32_t N_ref, struct nr5g_ldpc_rm *rm);
/* Bit selection + bit interleaving: d[0..N-1] -> e[0..E-1]. */
void nr5g_ldpc_rate_match(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm,
                          const uint8_t *d, uint8_t *e);
/* Inverse: deinterleave LLRs e[0..E-1] and add into soft buffer w[0..N-1]
 * (saturating; set w to 0 before the first transmission). Filler positions
 * are set to +127.
 * HARQ: w is the code block's soft buffer for one HARQ process. Zero it on
 * new data (NDI toggled), then call this once per (re)transmission with that
 * transmission's rv and E: incremental redundancy and chase combining both
 * follow. LLRs must be on an absolute scale (proportional to the true LLR,
 * e.g. 4 x 2y/sigma^2) so that the sum weights each transmission by its SNR;
 * do not normalise LLRs per transmission. */
void nr5g_ldpc_rate_recover(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm,
                            const int8_t *e, int8_t *w);
/* Soft-buffer extent for nr5g_ldpc_dec_cfg.n_rx: returns max(prev, highest
 * buffer index written by this transmission + 1), or Ncb once the circular
 * buffer has wrapped. Start with prev = 0 on new data and carry the result
 * across retransmissions. */
uint32_t nr5g_ldpc_rx_extent(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm,
                             uint32_t prev);
/* Limited buffer rate matching (5.4.2.1): N_ref = floor(TBS_LBRM / (C * 2/3)),
 * for nr5g_ldpc_rm_params. TBS_LBRM per TS 38.212 5.4.2.1 / 38.214 from the
 * configured maximum layers, modulation and PRBs. */
uint32_t nr5g_ldpc_lbrm_nref(uint32_t TBS_LBRM, int C);

/* Decoder. One context per thread; reusable for any (bg, Z). */
struct nr5g_ldpc_dec;
struct nr5g_ldpc_dec *nr5g_ldpc_dec_new(void);
void nr5g_ldpc_dec_free(struct nr5g_ldpc_dec *d);

struct nr5g_ldpc_dec_cfg {
    int max_iter;      /* iteration cap */
    int offset;        /* min-sum offset in LLR LSBs */
    int c2v_max;       /* check-to-variable magnitude clamp, 0 = default (31) */
    int fixed_iter;    /* nonzero: always run max_iter iterations (benchmarking) */
    uint32_t n_rx;     /* highest soft-buffer index that holds energy + 1,
                          as tracked by nr5g_ldpc_rx_extent over the HARQ
                          transmissions; rows whose parity lies beyond it are
                          skipped (same decisions, less work). 0 = N. */
    int crc_len;       /* nonzero: the first crc_len bits of the block (K') end
                          in a CRC of type crc (the CB CRC24B, or the TB CRC if
                          C = 1); stop once it and the core parity checks pass,
                          usually before every check is satisfied */
    enum nr5g_crc_type crc;
};
/* Decode soft buffer w[0..N-1] into K hard bits c (filler positions
 * included). Returns iterations used, negated if parity did not converge. */
int nr5g_ldpc_decode(struct nr5g_ldpc_dec *d, const struct nr5g_ldpc_seg *s,
                     const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *w, uint8_t *c);

/* ---- Polar (TS 38.212 5.2.1, 5.3.1, 5.4.1, 6.3.1, 7.1, 7.3) ------------- */

#define NR5G_POLAR_NMAX 1024

/* Code construction for one polar code block. */
struct nr5g_polar {
    uint16_t K, E, N;
    uint8_t n, nmax, i_il, i_bil, n_pc, n_pc_wm;
    uint8_t mode;                        /* 0 repetition, 1 puncturing, 2 shortening */
    uint8_t kind[NR5G_POLAR_NMAX];       /* per u index: 0 frozen, 1 info, 2 parity check */
    uint16_t J[NR5G_POLAR_NMAX];         /* sub-block interleaver */
    uint16_t pi[164];                    /* input interleaver (i_il) */
};
int nr5g_polar_setup(struct nr5g_polar *p, int K, int E, int nmax, int i_il, int i_bil,
                     int n_pc, int n_pc_wm);
/* c[0..K-1] -> f[0..E-1]: interleave, encode, sub-block interleave, bit
 * selection, channel interleave. */
void nr5g_polar_encode(const struct nr5g_polar *p, const uint8_t *c, uint8_t *f);
/* Rate recovery: f-domain LLRs (int8) -> d-domain LLRs (int16, N). */
void nr5g_polar_rate_recover(const struct nr5g_polar *p, const int8_t *f, int16_t *d);

/* CA-SCL decoder. check(c, K, ctx) gets a candidate in c order (after
 * de-interleaving) and returns nonzero if its CRC passes. */
struct nr5g_polar_dec;
struct nr5g_polar_dec *nr5g_polar_dec_new(int L);   /* L: list size, power of 2 <= 32 */
void nr5g_polar_dec_free(struct nr5g_polar_dec *d);
typedef int (*nr5g_polar_check_fn)(const uint8_t *c, int K, void *ctx);
/* Code construction cached in the decoder (rebuilt only when parameters
 * change); NULL if the parameters are invalid. */
const struct nr5g_polar *nr5g_polar_dec_code(struct nr5g_polar_dec *d, int K, int E, int nmax,
                                             int i_il, int i_bil, int n_pc, int n_pc_wm);
/* Returns 0 with c[0..K-1] from the best path passing check, else -1 with
 * the best path in c. */
int nr5g_polar_decode(struct nr5g_polar_dec *d, const struct nr5g_polar *p, const int16_t *llr,
                      nr5g_polar_check_fn check, void *ctx, uint8_t *c);

/* DCI (7.3): A payload bits (A >= 12; pad smaller DCI formats first),
 * CRC24C over 24 leading ones, RNTI-scrambled CRC, E coded bits. */
int nr5g_dci_encode(const uint8_t *a, int A, uint16_t rnti, int E, uint8_t *f);
int nr5g_dci_decode(struct nr5g_polar_dec *d, const int8_t *llr, int A, uint16_t rnti, int E,
                    uint8_t *a);
/* PBCH (7.1.4/7.1.5): 32 payload bits after PBCH payload processing, E = 864. */
int nr5g_pbch_encode(const uint8_t *a, uint8_t *f);
int nr5g_pbch_decode(struct nr5g_polar_dec *d, const int8_t *llr, uint8_t *a);
/* UCI with polar coding (6.3.1.2.1 - 6.3.1.5), A >= 12, on PUCCH/PUSCH:
 * segmentation, CRC6/CRC11, PC bits, channel interleaving, concatenation
 * into E_UCI bits. */
int nr5g_uci_polar_encode(const uint8_t *a, int A, int E_uci, uint8_t *g);
int nr5g_uci_polar_decode(struct nr5g_polar_dec *d, const int8_t *llr, int A, int E_uci,
                          uint8_t *a);

/* ---- Small block codes for UCI, A = 1..11 (5.3.3, 5.4.3) ----------------- */

/* Placeholder values in the encoded sequence for A = 1, 2; they are
 * resolved by scrambling, TS 38.211 6.3.1.1 / 6.3.2.5.1 / 6.3.2.6.1. */
#define NR5G_UCI_X 2
#define NR5G_UCI_Y 3
/* a[0..A-1] -> f[0..E-1]; Qm is used for A = 1, 2 only. */
int nr5g_uci_small_encode(const uint8_t *a, int A, int Qm, int E, uint8_t *f);
/* Maximum-likelihood decoding of E LLRs. Positions holding an x
 * placeholder are ignored; a y position must carry an LLR of the same bit
 * as the position before it (the caller resolves scrambling). */
int nr5g_uci_small_decode(const int8_t *llr, int A, int Qm, int E, uint8_t *a);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
