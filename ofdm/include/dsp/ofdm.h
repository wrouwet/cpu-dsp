/* dsp/ofdm.h: OFDM resource-grid, precoding and sequence kernels for
 * 5G NR (TS 38.211) and LTE (TS 36.211), tuned for Arm Cortex-A55 and
 * Cortex-A78 (NEON), with a portable scalar C path.
 *
 * Conventions
 *   bits    one bit per byte (0 or 1) unless a function says "packed";
 *           packed = MSB first, 8 bits per byte (as cpu-fec's nr5g_pack).
 *   words   "LSB-first words": uint64_t w[i] holds bits 64i..64i+63 with
 *           bit 64i in bit 0. This is the generator's native format.
 *   LLRs    int8_t, positive means bit 0, range -127..127.
 *   complex dsp_cf32_t (float re, im) or dsp_cs16_t (Q15 re, im).
 *   threads every function is reentrant; plans are read-only after
 *           creation and can be shared between threads.
 *
 * Every function selects its kernels at run time; results are identical on
 * every target (sequences bit-exact; cf32 arithmetic may differ from the
 * scalar build in the last ulp where it uses fused multiply-add).
 * See ofdm/docs/api.md.
 */
#ifndef DSP_OFDM_H
#define DSP_OFDM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* Complex sample types shared by the cpu-dsp libraries. A library header
 * that defines them first sets DSP_COMPLEX_TYPES_DEFINED. */
#ifndef DSP_COMPLEX_TYPES_DEFINED
#define DSP_COMPLEX_TYPES_DEFINED
typedef struct { float re, im; } dsp_cf32_t;
typedef struct { int16_t re, im; } dsp_cs16_t;
#endif

/* Kernel tuning on AArch64. Where the fastest Cortex-A55 and Cortex-A78
 * code differ the library carries both and picks per call from the core
 * the thread runs on (safe under big.LITTLE migration; results are
 * identical either way). DSP_OFDM_TUNE_AUTO restores the automatic choice. */
enum { DSP_OFDM_TUNE_AUTO = -1, DSP_OFDM_TUNE_A55 = 0, DSP_OFDM_TUNE_A78 = 1 };
void dsp_ofdm_set_tuning(int tuning);
int dsp_ofdm_get_tuning(void);              /* the choice for the calling thread now */

/* ======================================================================
 * Gold sequence c(n) (TS 38.211 5.2.1, TS 36.211 7.2)
 *
 * c(n) = x1(n+1600) ^ x2(n+1600), x2 initialised with c_init (31 bits).
 * "offset" is the index of the first output bit, n = offset, offset+1, ...
 * Any offset is allowed; it is reached by a polynomial jump (cost does not
 * grow with the offset beyond ~log2(offset) steps).
 * ==================================================================== */

/* Streaming generator: holds x1 and x2 for the next 512 positions. */
typedef struct { uint64_t x1[8], x2[8]; } dsp_seq_gold_state;

void dsp_seq_gold_init(dsp_seq_gold_state *g, uint32_t c_init, uint64_t offset);
/* Next 64*n_words bits as LSB-first words; the generator advances. */
void dsp_seq_gold_next(dsp_seq_gold_state *g, uint64_t *w, size_t n_words);

/* One-shot forms. Packed output writes ceil(n/8) bytes (unused low bits of
 * the last byte are zero). */
void dsp_seq_gold_words(uint32_t c_init, uint64_t offset, uint64_t *w, size_t n_words);
void dsp_seq_gold_packed(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n);
void dsp_seq_gold_bits(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n);
/* 0x00 for c=0, 0xFF for c=1 */
void dsp_seq_gold_mask(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n);
/* +1 for c=0, -1 for c=1 */
void dsp_seq_gold_pm1(uint32_t c_init, uint64_t offset, int8_t *out, size_t n);

/* Scrambling with the generated sequence, fused (in == out allowed):
 *   bits:   out = in ^ c              (one bit per byte)
 *   packed: out = in ^ c              (MSB-first bytes, n bits)
 *   llr:    out = c ? -in : in        (descrambling of int8 LLRs) */
void dsp_seq_scramble_bits(uint32_t c_init, uint64_t offset, const uint8_t *in,
                           uint8_t *out, size_t n);
void dsp_seq_scramble_packed(uint32_t c_init, uint64_t offset, const uint8_t *in,
                             uint8_t *out, size_t n);
void dsp_seq_descramble_llr(uint32_t c_init, uint64_t offset, const int8_t *in,
                            int8_t *out, size_t n);

/* QPSK reference signal r(m) = amp*(1-2c(2m)) + j*amp*(1-2c(2m+1)),
 * m = 0..n_sym-1, with c starting at bit offset (TS 38.211 7.4.1.1.1 and
 * all other DM-RS/PT-RS/CSI-RS/CRS sequences; amp is 1/sqrt(2) there). */
void dsp_seq_qpsk_cf32(uint32_t c_init, uint64_t offset, float amp,
                       dsp_cf32_t *out, size_t n_sym);
void dsp_seq_qpsk_cs16(uint32_t c_init, uint64_t offset, int16_t amp,
                       dsp_cs16_t *out, size_t n_sym);

/* ---- c_init of the standard's sequences ----------------------------- */
/* PDSCH data scrambling, 38.211 7.3.1.1: n_RNTI*2^15 + q*2^14 + n_ID */
uint32_t dsp_seq_cinit_pdsch(uint16_t n_rnti, unsigned q, unsigned n_id);
/* PUSCH data scrambling, 38.211 6.3.1.1: n_RNTI*2^15 + n_ID */
uint32_t dsp_seq_cinit_pusch(uint16_t n_rnti, unsigned n_id);
/* PDCCH scrambling, 38.211 7.3.2.3: (n_RNTI*2^16 + n_ID) mod 2^31 */
uint32_t dsp_seq_cinit_pdcch(uint16_t n_rnti, unsigned n_id);
/* PDSCH/PUSCH DM-RS, 38.211 7.4.1.1.1 / 6.4.1.1.1.1:
 * (2^17 (N_symb n_s + l + 1)(2 N_ID + 1) + 2^17 floor(lambda/2) + 2 N_ID + n_SCID) mod 2^31
 * (lambda = CDM group; pass 0 unless dmrs-Downlink-r16/Uplink-r16 applies,
 * and pass the matching N_ID / n_SCID as the spec selects them). */
uint32_t dsp_seq_cinit_dmrs(unsigned n_symb_slot, unsigned slot, unsigned l,
                            unsigned n_id, unsigned n_scid, unsigned lambda);
/* PDCCH DM-RS, 38.211 7.4.1.3.1 */
uint32_t dsp_seq_cinit_pdcch_dmrs(unsigned n_symb_slot, unsigned slot, unsigned l,
                                  unsigned n_id);
/* PBCH DM-RS, 38.211 7.4.1.4.1 (i_ssb_bar = i_SSB + 4 n_hf for L_max = 4,
 * i_SSB otherwise) */
uint32_t dsp_seq_cinit_pbch_dmrs(unsigned i_ssb_bar, unsigned n_id_cell);
/* CSI-RS, 38.211 7.4.1.5.2 */
uint32_t dsp_seq_cinit_csirs(unsigned n_symb_slot, unsigned slot, unsigned l,
                             unsigned n_id);
/* LTE cell-specific RS, 36.211 6.10.1.1 (n_cp = 1 normal CP, 0 extended) */
uint32_t dsp_seq_cinit_lte_crs(unsigned n_s, unsigned l, unsigned n_id_cell, unsigned n_cp);
/* LTE PDSCH scrambling, 36.211 6.3.1 */
uint32_t dsp_seq_cinit_lte_pdsch(uint16_t n_rnti, unsigned q, unsigned n_s,
                                 unsigned n_id_cell);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
