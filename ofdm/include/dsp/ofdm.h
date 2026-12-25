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
 * that defines them first sets DSP_COMPLEX_TYPES_DEFINED; dsp/fft.h
 * (DSP_FFT_H) defines the same two types. */
#if !defined(DSP_COMPLEX_TYPES_DEFINED) && !defined(DSP_FFT_H)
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

/* ======================================================================
 * Zadoff-Chu and low-PAPR sequences
 * ==================================================================== */
/* out[n] = x_u((n + cs) mod n_zc), x_u(m) = exp(-j pi u m (m+1) / n_zc),
 * n = 0..n_zc-1 (PRACH 38.211 6.3.3.1 with cs = C_v; LTE PSS-style ZC). */
void dsp_seq_zc_cf32(unsigned n_zc, unsigned u, unsigned cs, dsp_cf32_t *out);
void dsp_seq_zc_cs16(unsigned n_zc, unsigned u, unsigned cs, int16_t amp, dsp_cs16_t *out);
/* Its n_zc-point DFT, X(k) = sum_n out[n] e^{-j 2 pi n k / n_zc}, in closed
 * form (n_zc prime): the frequency-domain PRACH preamble y_{u,v}(k)
 * without a DFT. */
void dsp_seq_zc_dft_cf32(unsigned n_zc, unsigned u, unsigned cs, dsp_cf32_t *out);
/* PRACH logical root index i -> sequence number u (38.211 Tables
 * 6.3.3.1-3, -4, -4A, -4B for L_RA = 839, 139, 1151, 571); 0 for other L_RA. */
unsigned dsp_seq_prach_root(unsigned l_ra, unsigned i);
/* N_CS (38.211 Tables 6.3.3.1-5, -6, -7): L_RA = 839 with scs_hz 1250 or
 * 5000 and restricted_set 0 (unrestricted), 1 (type A), 2 (type B);
 * L_RA = 139, 571, 1151 (unrestricted only). -1 where undefined. */
int dsp_seq_prach_ncs(unsigned l_ra, unsigned scs_hz, unsigned zcz_config, unsigned restricted_set);
/* Physical roots u of a PRACH occasion's n_preambles (unrestricted set):
 * preamble p = root r * per_root + v uses root u[r] with cyclic shift
 * v * N_CS. Writes ceil(n_preambles / per_root) roots, returns that count
 * (-1 on bad arguments); per_root = floor(L_RA / N_CS), 1 for N_CS = 0.
 * Feeds sync/'s dsp_sync_prach_cfg (u, nroots, ncs); its zc_freq is
 * dsp_seq_zc_dft_cf32(L_RA, u[r], 0, ...) per root. */
int dsp_seq_prach_roots(unsigned l_ra, unsigned root_seq_index, unsigned ncs,
                        unsigned n_preambles, int *u, unsigned *per_root);
/* Low-PAPR sequence type 1 (38.211 5.2.2): out[n] = e^{j alpha n} r_{u,v}(n),
 * alpha = 2 pi n_cs / n_cs_max, n = 0..m_zc-1, group u 0..29, v 0..1
 * (v = 1 only for m_zc >= 72). m_zc = 6, 12, 18, 24 (tables), 30, or >= 36
 * (ZC-based). Used by NR PUCCH, PUSCH DM-RS with transform precoding, SRS.
 * Returns 0, or -1 for an invalid combination. */
int dsp_seq_low_papr_cf32(unsigned m_zc, unsigned u, unsigned v, unsigned n_cs,
                          unsigned n_cs_max, dsp_cf32_t *out);
/* LTE reference-signal base sequences (36.211 5.5.1): m_sc = 12, 24 from
 * Tables 5.5.1.2-1/-2, >= 36 ZC-based (PUSCH DM-RS, SRS, PUCCH). */
int dsp_seq_lte_base_cf32(unsigned m_sc, unsigned u, unsigned v, unsigned n_cs,
                          unsigned n_cs_max, dsp_cf32_t *out);

/* ======================================================================
 * Synchronisation signals
 * ==================================================================== */
void dsp_seq_nr_pss(unsigned n_id2, int8_t d[127]);               /* 38.211 7.4.2.2, +-1 */
void dsp_seq_nr_sss(unsigned n_id1, unsigned n_id2, int8_t d[127]); /* 38.211 7.4.2.3, +-1 */
void dsp_seq_lte_pss_cf32(unsigned n_id2, dsp_cf32_t d[62]);       /* 36.211 6.11.1 */
/* 36.211 6.11.2; subframe 0..4 gives the first-half sequence, 5..9 the second. */
void dsp_seq_lte_sss(unsigned n_id1, unsigned n_id2, unsigned subframe, int8_t d[62]);

/* ======================================================================
 * Reference-signal sequences of an allocation (values in subcarrier order)
 * ==================================================================== */
/* PDSCH/PUSCH DM-RS r(m) for one OFDM symbol (38.211 7.4.1.1.1 /
 * 6.4.1.1.1.1): PRBs crb_start .. crb_start+n_prb-1 counted from the
 * sequence reference point (CRB 0), type 1: 6 values per PRB, type 2: 4.
 * amp is beta/sqrt(2). Use dsp_seq_cinit_dmrs for c_init. */
void dsp_seq_dmrs_cf32(uint32_t c_init, int type, unsigned crb_start, unsigned n_prb,
                       float amp, dsp_cf32_t *out);
void dsp_seq_dmrs_cs16(uint32_t c_init, int type, unsigned crb_start, unsigned n_prb,
                       int16_t amp, dsp_cs16_t *out);
/* PDCCH DM-RS (7.4.1.3): 3 values per RB. */
void dsp_seq_pdcch_dmrs_cf32(uint32_t c_init, unsigned crb_start, unsigned n_rb,
                             float amp, dsp_cf32_t *out);
/* LTE CRS (36.211 6.10.1.1): the 2 N_RB^DL values used in one symbol. */
void dsp_seq_lte_crs_cf32(uint32_t c_init, unsigned n_rb_dl, dsp_cf32_t *out);
/* PBCH DM-RS (144 values), CSI-RS and PT-RS use dsp_seq_qpsk_cf32 directly
 * with the c_init helpers above and the offset of the first value. */

/* ======================================================================
 * Layer mapping (38.211 7.3.1.3 / 6.3.1.3) and precoding (6.3.1.5 / 7.3.1.4)
 * ==================================================================== */
/* One codeword onto L = 1..4 layers: x[l][i] = d[L i + l], i < n per layer.
 * Two codewords (5..8 layers): call once per codeword, codeword 0 on
 * floor(L/2) layers, codeword 1 on the remaining ones. */
void dsp_ofdm_layer_map_cf32(const dsp_cf32_t *d, unsigned n_layers, size_t n,
                             dsp_cf32_t *const *x);
void dsp_ofdm_layer_map_cs16(const dsp_cs16_t *d, unsigned n_layers, size_t n,
                             dsp_cs16_t *const *x);
/* Inverse (RX, after equalisation): d[L i + l] = x[l][i]. */
void dsp_ofdm_layer_demap_cf32(const dsp_cf32_t *const *x, unsigned n_layers, size_t n,
                               dsp_cf32_t *d);
void dsp_ofdm_layer_demap_cs16(const dsp_cs16_t *const *x, unsigned n_layers, size_t n,
                               dsp_cs16_t *d);
/* Per-layer LLRs (qm per symbol, n_sym symbols per layer) to codeword order. */
void dsp_ofdm_layer_demap_llr(const int8_t *const *llr, unsigned n_layers, unsigned qm,
                              size_t n_sym, int8_t *out);

/* Precoding y_p[i] = sum_l W[p][l] x_l[i] for 1..4 layers onto 1..16 ports.
 * x[l], y[p] separate buffers of n_re samples (not in place). w holds one
 * row-major n_ports x n_layers matrix per precoding resource group of
 * prg_re REs (prg_re = 0: one matrix for all REs); arbitrary complex
 * weights (beamforming) or a codebook matrix. Ports whose row has a single
 * non-zero weight take a scaling fast path (codebook single-layer and
 * non-coherent TPMIs, port selection).
 * cs16: Q15 weights, products rounded per term (SQRDMLAH semantics, x.im
 * negated with saturation for the -wi xi term; the scalar build gives
 * identical results), saturating. */
void dsp_ofdm_precode_cf32(const dsp_cf32_t *const *x, unsigned n_layers, dsp_cf32_t *const *y,
                           unsigned n_ports, const dsp_cf32_t *w, size_t n_re, size_t prg_re);
void dsp_ofdm_precode_cs16(const dsp_cs16_t *const *x, unsigned n_layers, dsp_cs16_t *const *y,
                           unsigned n_ports, const dsp_cs16_t *w, size_t n_re, size_t prg_re);
/* PUSCH codebook matrix W (n_ports x n_layers, row-major), 38.211 Tables
 * 6.3.1.5-1, -3..-7 (transform precoding disabled; 2 or 4 ports). Returns
 * 0 or -1 for an unsupported combination. */
int dsp_ofdm_pusch_codebook(unsigned n_ports, unsigned n_layers, unsigned tpmi, dsp_cf32_t *w);

/* ======================================================================
 * PDSCH/PUSCH resource-grid mapping (38.211 7.3.1.5 / 6.3.1.6) and RX
 * extraction, around DM-RS (type 1/2, CDM groups), PT-RS and reserved REs
 * ==================================================================== */
typedef struct {
    unsigned prb_start, n_prb;     /* allocation: PRBs of the grid (contiguous) */
    unsigned crb_start;            /* CRB of the allocation's first PRB from the
                                    * DM-RS sequence reference point (CRB 0) */
    unsigned sym_start, n_sym;     /* allocation symbols in the slot (14 per slot) */
    uint16_t dmrs_symbols;         /* bit l: DM-RS in slot symbol l (38.211
                                    * Tables 7.4.1.1.2-3/4, 6.4.1.1.3-3/4) */
    unsigned dmrs_double;          /* 1: double-symbol DM-RS (adjacent pairs) */
    unsigned dmrs_type;            /* 1 or 2 */
    unsigned n_cdm_no_data;        /* CDM groups without data: 1..2 (type 1), 1..3 (type 2) */
    unsigned dmrs_lambda_cinit;    /* 1: c_init uses lambda (dmrs-Downlink-r16) */
    unsigned n_layers;             /* 1..4 */
    uint8_t dmrs_ports[4];         /* DM-RS port (0 = 1000) of each layer */
    /* PT-RS (7.4.1.2.2): time density L_PTRS 1/2/4, frequency density
     * K_PTRS 2/4, resourceElementOffset 0..3, n_RNTI, carried by one layer */
    unsigned ptrs_enabled, ptrs_time_density, ptrs_freq_density, ptrs_re_offset;
    unsigned n_rnti, ptrs_layer;
    /* optional: n_sym x 12 n_prb bytes (allocation symbols, allocation
     * subcarriers), non-zero = RE not available (CSI-RS, SSB, LTE CRS,
     * rate-matching patterns): mapped as zero, skipped on extraction. */
    const uint8_t *reserved;
} dsp_ofdm_pxsch_cfg;

typedef struct dsp_ofdm_map_plan dsp_ofdm_map_plan;
dsp_ofdm_map_plan *dsp_ofdm_map_plan_create(const dsp_ofdm_pxsch_cfg *cfg);  /* NULL if invalid */
void dsp_ofdm_map_plan_destroy(dsp_ofdm_map_plan *plan);

enum {
    DSP_OFDM_COUNT_DATA = 0,       /* data REs per layer in the slot */
    DSP_OFDM_COUNT_DMRS0 = 1,      /* DM-RS REs of CDM group 0, 1, 2 */
    DSP_OFDM_COUNT_DMRS1 = 2,
    DSP_OFDM_COUNT_DMRS2 = 3,
    DSP_OFDM_COUNT_PTRS = 4,       /* PT-RS REs */
    DSP_OFDM_COUNT_DATA_SYM0 = 16  /* + l: data REs in slot symbol l */
};
size_t dsp_ofdm_map_count(const dsp_ofdm_map_plan *plan, int what);
uint16_t dsp_ofdm_map_ptrs_symbols(const dsp_ofdm_map_plan *plan);   /* bit l: PT-RS in slot symbol l */

/* TX: write the allocation of one layer's grid (grid[l * stride + k], slot
 * symbol l, grid subcarrier k): data symbols in order (frequency first),
 * the layer's DM-RS values (dsp_ofdm_dmrs_stream_*), PT-RS values on the
 * PT-RS layer (dsp_ofdm_ptrs_stream_cf32; may be NULL elsewhere), zeros on
 * reserved REs and on DM-RS REs of other CDM groups. Map every layer, then
 * precode the layer grids onto the port grids. */
void dsp_ofdm_map_cf32(const dsp_ofdm_map_plan *plan, unsigned layer, const dsp_cf32_t *data,
                       const dsp_cf32_t *dmrs, const dsp_cf32_t *ptrs, dsp_cf32_t *grid,
                       size_t stride);
void dsp_ofdm_map_cs16(const dsp_ofdm_map_plan *plan, unsigned layer, const dsp_cs16_t *data,
                       const dsp_cs16_t *dmrs, const dsp_cs16_t *ptrs, dsp_cs16_t *grid,
                       size_t stride);
/* RX: from one antenna's grid, the data REs (contiguous, in mapping order),
 * the DM-RS REs of each CDM group (dmrs[g], groups without buffer may be
 * NULL; dmrs itself may be NULL) and the PT-RS REs (may be NULL). */
void dsp_ofdm_extract_cf32(const dsp_ofdm_map_plan *plan, const dsp_cf32_t *grid, size_t stride,
                           dsp_cf32_t *data, dsp_cf32_t *const *dmrs, dsp_cf32_t *ptrs);
void dsp_ofdm_extract_cs16(const dsp_ofdm_map_plan *plan, const dsp_cs16_t *grid, size_t stride,
                           dsp_cs16_t *data, dsp_cs16_t *const *dmrs, dsp_cs16_t *ptrs);
/* DM-RS values of one layer for the slot in mapping order (count:
 * DSP_OFDM_COUNT_DMRS0 + its CDM group): amp w_f(k') w_t(l') r(2n+k'),
 * c_init per DM-RS symbol from (slot, n_id, n_scid); amp = beta_DMRS/sqrt(2). */
void dsp_ofdm_dmrs_stream_cf32(const dsp_ofdm_map_plan *plan, unsigned layer, unsigned slot,
                               unsigned n_id, unsigned n_scid, float amp, dsp_cf32_t *out);
void dsp_ofdm_dmrs_stream_cs16(const dsp_ofdm_map_plan *plan, unsigned layer, unsigned slot,
                               unsigned n_id, unsigned n_scid, int16_t amp, dsp_cs16_t *out);
/* PT-RS values (7.4.1.2.1: the DM-RS sequence of the first DM-RS symbol at
 * the PT-RS subcarrier), amp per component; returns the count. */
size_t dsp_ofdm_ptrs_stream_cf32(const dsp_ofdm_map_plan *plan, unsigned slot, unsigned n_id,
                                 unsigned n_scid, float amp, dsp_cf32_t *out);

/* ======================================================================
 * OFDM symbols around the FFT (38.211 5.3.1, 5.4; 36.211 6.12)
 * ==================================================================== */
/* NR cyclic prefix in samples at FFT size nfft for symbol l of a subframe
 * (l = 0 .. 14*2^mu - 1; the first symbol of each half subframe is longer). */
unsigned dsp_ofdm_cp_len(unsigned mu, unsigned nfft, int extended, unsigned l);
/* LTE: symbol l of a slot (0..6 normal, 0..5 extended). */
unsigned dsp_ofdm_lte_cp_len(unsigned nfft, int extended, unsigned l_slot);
/* RX CP removal is an offset: first sample of symbol l's FFT window in a
 * subframe buffer, cp_advance samples early (inside the CP). */
size_t dsp_ofdm_symbol_start(unsigned mu, unsigned nfft, int extended, unsigned l,
                             unsigned cp_advance);
/* TX: out[0..ncp+nfft) = CP + symbol. The in-place form takes a buffer
 * whose symbol already sits at buf + ncp (e.g. written there by the IFFT). */
void dsp_ofdm_cp_insert_cf32(const dsp_cf32_t *sym, unsigned nfft, unsigned ncp, dsp_cf32_t *out);
void dsp_ofdm_cp_insert_cs16(const dsp_cs16_t *sym, unsigned nfft, unsigned ncp, dsp_cs16_t *out);
void dsp_ofdm_cp_insert_inplace_cf32(dsp_cf32_t *buf, unsigned nfft, unsigned ncp);
void dsp_ofdm_cp_insert_inplace_cs16(dsp_cs16_t *buf, unsigned nfft, unsigned ncp);
/* Per-symbol upconversion phase of 38.211 5.4 in its per-symbol form,
 * e^{-+j 2 pi f0 (t_start,l + N_CP,l T_c)} for symbol l of a subframe (TX:
 * minus, rx = 1: plus), exact for any integer f0 in Hz. Pass it as w to
 * dsp_ofdm_grid_to_fft_* / dsp_ofdm_fft_to_grid_* (no extra pass). */
dsp_cf32_t dsp_ofdm_phase_comp(uint64_t f0_hz, unsigned mu, int extended, unsigned l, int rx);
/* Grid row (n_sc subcarriers, lowest first) <-> FFT bins (bin 0 = DC):
 * subcarrier k at frequency index k + k_shift - n_sc/2 (k_shift = k0^mu of
 * 5.3.1, 0 when the carrier is centred), LTE (lte_dc = 1) skips DC.
 * TX zero-fills unused bins. Both multiply by w (phase compensation and/or
 * scaling; w = 1 (cf32) or (32767, 0) (cs16) copies). n_sc <= nfft. */
void dsp_ofdm_grid_to_fft_cf32(const dsp_cf32_t *grid, unsigned n_sc, unsigned nfft, int k_shift,
                               int lte_dc, dsp_cf32_t w, dsp_cf32_t *fft_in);
void dsp_ofdm_fft_to_grid_cf32(const dsp_cf32_t *fft_out, unsigned n_sc, unsigned nfft, int k_shift,
                               int lte_dc, dsp_cf32_t w, dsp_cf32_t *grid);
void dsp_ofdm_grid_to_fft_cs16(const dsp_cs16_t *grid, unsigned n_sc, unsigned nfft, int k_shift,
                               int lte_dc, dsp_cs16_t w, dsp_cs16_t *fft_in);
void dsp_ofdm_fft_to_grid_cs16(const dsp_cs16_t *fft_out, unsigned n_sc, unsigned nfft, int k_shift,
                               int lte_dc, dsp_cs16_t w, dsp_cs16_t *grid);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
