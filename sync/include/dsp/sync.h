/* dsp/sync.h: receiver synchronisation and detection (cpu-dsp sync library).
 *
 *   5G NR (TS 38.211/38.213) and LTE (TS 36.211/36.213) cell search: PSS
 *   time-domain correlation, SSS detection, PBCH DMRS (i_SSB) detection;
 *   CFO / timing estimation and an NCO mixer; PRACH detection; DVB-S2
 *   (EN 302 307-1) PL frame synchronisation, PLSC decoding, symbol timing
 *   and carrier recovery; RSRP/RSRQ/SINR measurements.
 *
 * Sample formats. cf32: interleaved float I,Q. cs16: interleaved int16 I,Q.
 * Lengths and positions count complex samples. Buffers may be unaligned.
 *
 * Objects (dsp_sync_pss, dsp_sync_prach) hold scratch memory: use one per
 * thread. Everything else is reentrant. Nothing allocates in the hot path
 * except where stated. Functions that can fail return a negative value (or
 * NULL for constructors) on invalid parameters.
 *
 * See sync/docs/api.md for the integration guide, the conventions and the
 * interfaces through which the fft/ and ofdm/ libraries plug in.
 */
#ifndef DSP_SYNC_H
#define DSP_SYNC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* ---- Kernel selection --------------------------------------------------- */

/* All implementations give the same detections and, for the integer
 * kernels, bit-identical correlations; they differ in speed only. AUTO picks
 * per call from the core the calling thread runs on (big.LITTLE safe: a
 * thread migrating mid-call only runs the other core's tuning). */
enum dsp_sync_impl {
    DSP_SYNC_IMPL_AUTO = 0,
    DSP_SYNC_IMPL_GENERIC = 1,   /* portable C (also the x86 path) */
    DSP_SYNC_IMPL_A55 = 2,       /* AArch64 NEON, in-order single-pipe tuning */
    DSP_SYNC_IMPL_A78 = 3        /* AArch64 NEON, out-of-order dual-pipe tuning */
};
/* Process-wide override (for tests and benchmarks); AUTO restores the
 * default. Returns the previous setting. */
enum dsp_sync_impl dsp_sync_set_impl(enum dsp_sync_impl impl);
/* What AUTO resolves to on the calling core right now. */
enum dsp_sync_impl dsp_sync_impl_current(void);
const char *dsp_sync_impl_name(enum dsp_sync_impl impl);

/* ---- FFT plug-in ---------------------------------------------------------- */

/* Unnormalised complex DFT of power-of-two size n (the library asks for
 * 64..4096), cf32 in -> cf32 out, out-of-place (in != out). inverse = 0:
 * X[k] = sum x[n] e^{-j2pi nk/N}; inverse = 1: e^{+j...}, no 1/N. Must be
 * callable concurrently from several threads with different buffers. The
 * fft/ library provides one; NULL in a config selects the small internal
 * radix-4 FFT. */
typedef void (*dsp_sync_fft_fn)(void *ctx, int n, int inverse, const float *in, float *out);

/* The internal FFT, exported so callers can compare or reuse it. */
void dsp_sync_fft(void *ctx, int n, int inverse, const float *in, float *out);

/* ---- Sequences (reference generators; ofdm/ provides production ones) ---- */

/* NR PSS d_PSS(n), n = 0..126, as +-1 (TS 38.211 7.4.2.2). */
void dsp_sync_nr_pss_seq(int nid2, int8_t d[127]);
/* NR SSS d_SSS(n), n = 0..126, as +-1 (TS 38.211 7.4.2.3). */
void dsp_sync_nr_sss_seq(int nid1, int nid2, int8_t d[127]);
/* LTE PSS d_u(n), n = 0..61, cf32 (TS 36.211 6.11.1.1). */
void dsp_sync_lte_pss_seq(int nid2, float d[2 * 62]);
/* LTE SSS d(n), n = 0..61, +-1, subframe 0 or 5 (TS 36.211 6.11.2.1). */
void dsp_sync_lte_sss_seq(int nid1, int nid2, int subframe, int8_t d[62]);
/* Length-31 Gold sequence c(n), n = 0..len-1, one bit per byte (TS 38.211 5.2.1). */
void dsp_sync_gold(uint32_t c_init, int len, uint8_t *c);
/* PRACH Zadoff-Chu root x_u(n) = exp(-j pi u n (n+1) / L), cf32[L], and
 * its L-point DFT X_u(k) (frequency domain, sequence order), cf32[L]. */
void dsp_sync_zc(int u, int L, float *x);
void dsp_sync_zc_dft(int u, int L, float *X);

/* ---- 5G NR / LTE cell search: PSS --------------------------------------- */

#define DSP_SYNC_NR 0
#define DSP_SYNC_LTE 1

enum dsp_sync_pss_method {
    DSP_SYNC_PSS_AUTO = 0,     /* cheapest for the replica length and nseg */
    DSP_SYNC_PSS_DIRECT = 1,   /* int8 time-domain correlation (SDOT) */
    DSP_SYNC_PSS_FFT = 2       /* float overlap-save fast correlation */
};

struct dsp_sync_pss_cfg {
    int rat;        /* DSP_SYNC_NR or DSP_SYNC_LTE */
    int nfft;       /* useful symbol length at the search rate, power of two,
                       64..2048 (NR 15 kHz SCS: 128 at 1.92 Msps, 256 at 3.84,
                       512 at 7.68; LTE: 64 at 0.96 Msps, 128 at 1.92) */
    double fs;      /* sample rate in Hz (only scales the CFO outputs) */
    int k0;         /* NR: subcarrier of d_PSS(0) relative to DC; the default
                       (DSP_SYNC_K0_DEFAULT) is -64, i.e. DC at SSB subcarrier
                       120. LTE: ignored (-31..31 around an unused DC). */
    int nseg;       /* 1, 2, 4 or 8 non-coherently combined segments: 1 is
                       best without CFO; 2-4 keep detection up to about
                       0.5 x SCS of CFO (initial search). 0 means 1. */
    int method;     /* enum dsp_sync_pss_method */
    dsp_sync_fft_fn fft;   /* FFT plug-in for the FFT method; NULL = internal */
    void *fft_ctx;
};
#define DSP_SYNC_K0_DEFAULT (-100000)

struct dsp_sync_pss_peak {
    long pos;       /* lag: x[pos] is the first sample of the PSS useful part */
    int nid2;       /* 0..2 */
    float metric;   /* normalised, 0..1: sum_s |c_s|^2 nseg / (E_x E_p) */
    float cfo_hz;   /* fractional CFO from the two half-correlations at the
                       peak, |cfo| < fs / nfft (one subcarrier) */
    float snr_db;   /* correlation-based SNR estimate, metric / (1 - metric) */
};

typedef struct dsp_sync_pss dsp_sync_pss;
dsp_sync_pss *dsp_sync_pss_new(const struct dsp_sync_pss_cfg *cfg);
void dsp_sync_pss_free(dsp_sync_pss *p);
/* Replace the internal time-domain replica of nid2 (cf32[nfft], e.g. from
 * ofdm/'s PSS generator and fft/'s IDFT). Scale is irrelevant. */
int dsp_sync_pss_set_replica(dsp_sync_pss *p, int nid2, const float *td);
/* The method chosen for this configuration (after AUTO). */
int dsp_sync_pss_method(const dsp_sync_pss *p);
/* Correlate x[0..n) against the three replicas at lags 0..n-nfft.
 * metric: optional [3][n - nfft + 1] normalised metrics (NULL: none).
 * best[3]: per-nid2 best lag (optional). Returns the number of lags, or
 * < 0. Input is converted to int8 with one gain per call (DIRECT) or to
 * float (FFT); for streaming, overlap calls by nfft - 1 samples. */
long dsp_sync_pss_correlate(dsp_sync_pss *p, const int16_t *x, long n, float *metric,
                            struct dsp_sync_pss_peak best[3]);
/* Fine CFO in Hz at a known PSS position x (cf32 or cs16 x[0..nfft)): the
 * angle between the two half-correlations, |cfo| < fs / nfft. */
float dsp_sync_pss_cfo_cs16(const dsp_sync_pss *p, int nid2, const int16_t *x);
float dsp_sync_pss_cfo_cf32(const dsp_sync_pss *p, int nid2, const float *x);

/* ---- SSS --------------------------------------------------------------- */

struct dsp_sync_sss_result {
    int nid1;       /* NR 0..335, LTE 0..167 */
    int nid2;       /* as given, or detected when nid2 < 0 was passed */
    int ncellid;    /* 3 nid1 + nid2 */
    int subframe;   /* LTE: 0 or 5; NR: 0 */
    float metric;   /* normalised 0..1 */
    float ratio;    /* best / second-best metric (confidence) */
};

/* NR SSS detection from the 127 SSS subcarriers (cf32, sequence order).
 * pss: the 127 PSS subcarriers of the same SSB (optional): gives a
 * per-subcarrier channel estimate, so detection is coherent and robust to
 * frequency selectivity. Without it, nseg (1..8) frequency segments are
 * combined non-coherently. nid2 in 0..2, or -1 to test all 1008
 * hypotheses. Fast m-sequence correlation (Hadamard transform): 3 x 128-point
 * FWHT per nid2 and segment instead of 336 x 127 MACs. Returns 0. */
int dsp_sync_nr_sss_detect(const float *sss, const float *pss, int nid2, int nseg,
                           struct dsp_sync_sss_result *res);
/* LTE SSS detection from the 62 SSS subcarriers (cf32, sequence order
 * n = 0..61, i.e. subcarriers -31..-1, +1..+31), optional 62 PSS
 * subcarriers for channel estimates. Tests 168 N_ID1 x 2 subframes (x 3
 * N_ID2 when nid2 < 0) with 9 x 32-point FWHTs per nid2. */
int dsp_sync_lte_sss_detect(const float *sss, const float *pss, int nid2, int nseg,
                            struct dsp_sync_sss_result *res);
/* Brute-force references (direct correlation), same metrics. */
int dsp_sync_nr_sss_detect_ref(const float *sss, const float *pss, int nid2, int nseg,
                               struct dsp_sync_sss_result *res);
int dsp_sync_lte_sss_detect_ref(const float *sss, const float *pss, int nid2, int nseg,
                                struct dsp_sync_sss_result *res);

/* ---- PBCH DMRS --------------------------------------------------------- */

/* Extract the 144 PBCH DMRS REs of one SSB from a 4 x 240 cf32 grid
 * (symbols 0..3 of the SSB, subcarriers 0..239): symbols 1 and 3 all
 * k = 4i + v, symbol 2 k < 48 and k >= 192; v = ncellid mod 4. */
void dsp_sync_nr_pbch_dmrs_extract(const float *grid, int ncellid, float y[2 * 144]);
/* Detect i_SSB_bar (0..7: L_max = 4: i_SSB + 4 n_hf; else the 3 LSBs of
 * the SSB index) from the 144 DMRS REs. The REs are correlated in groups of
 * 6 consecutive DMRS (24 subcarriers) and combined non-coherently (robust to delay spread
 * and CFO). metric[8] (optional) gets the normalised metric per hypothesis.
 * Returns i_SSB_bar. */
int dsp_sync_nr_pbch_dmrs_detect(const float *y, int ncellid, float *metric);

/* ---- CFO / timing estimation, NCO -------------------------------------- */

struct dsp_sync_cp_est {
    long pos;       /* start of the CP with the strongest CP correlation */
    float cfo;      /* CFO in subcarriers, -0.5..0.5 */
    float metric;   /* |gamma| / energy, 0..1 */
};
/* CP correlation gamma(m) = sum_{k<ncp} x[m+k] conj(x[m+k+nfft]) at every
 * m in 0..n-nfft-ncp (running sums), best |gamma| normalised by the CP
 * energy. Combining over symbols: nsym > 1 adds gamma at m, m+L, m+2L...
 * with L = nfft + ncp (equal CP lengths), searching m < L. Returns 0. */
int dsp_sync_cp_cfo_cf32(const float *x, long n, int nfft, int ncp, int nsym,
                         struct dsp_sync_cp_est *est);
int dsp_sync_cp_cfo_cs16(const int16_t *x, long n, int nfft, int ncp, int nsym,
                         struct dsp_sync_cp_est *est);

/* Numerically controlled oscillator: phase in units of 2^-64 turns, exact
 * modulo 2^64 (no drift over any block length). y[n] = x[n] e^{j phase}. */
struct dsp_sync_nco {
    uint64_t phase;   /* current phase */
    uint64_t step;    /* phase increment per sample (two's complement) */
};
void dsp_sync_nco_init(struct dsp_sync_nco *o, double freq_hz, double fs, double phase_rad);
/* Phase-continuous: successive calls continue where the last one ended. In
 * place is allowed. cf32 error < 2e-7 relative; cs16 rounds to 16 bits. */
void dsp_sync_nco_mix_cf32(struct dsp_sync_nco *o, const float *x, float *y, long n);
void dsp_sync_nco_mix_cs16(struct dsp_sync_nco *o, const int16_t *x, int16_t *y, long n);

/* Timing offset from the phase slope across pilots. y[i] (cf32): channel
 * estimate at pilot i, or the received pilot REs when the pilot values x
 * are given (h = y conj(x)); pilots spaced `spacing` subcarriers in an
 * nfft-point OFDM symbol (DMRS type 1: 2, CRS: 6 or 3). Returns the delay in
 * samples (positive: the signal arrives later than the FFT window assumes),
 * unambiguous within +-nfft / (2 spacing). */
float dsp_sync_delay_from_pilots(const float *y, const float *x, int n, int spacing, int nfft);

/* ---- PRACH ------------------------------------------------------------- */

struct dsp_sync_prach_cfg {
    int L;              /* sequence length: 839 (NR formats 0-3, LTE 0-3) or 139
                           (NR A1..C2, LTE 4); 571 / 1151 also accepted */
    int ncs;            /* cyclic shift N_CS (0: one preamble per root) */
    int nroots;         /* number of physical roots */
    const int *u;       /* physical root indices u (the logical-to-physical
                           mapping of TS 38.211 Table 6.3.3.1-3 is ofdm/'s) */
    int npreambles;     /* preambles in the occasion, usually 64 */
    double scs;         /* PRACH subcarrier spacing in Hz (1250, 5000, 15000 2^mu,
                           LTE format 4: 7500): converts delays to seconds */
    int nifft;          /* correlation IFFT size (power of two > L); 0: 1024
                           for L = 839, 256 for L = 139 */
    float pfa;          /* target false-alarm probability per preamble per
                           occasion, used when thresh == 0 (default 1e-3) */
    float thresh;       /* peak-to-noise threshold (linear); 0: from pfa */
    const float *zc_freq;   /* optional precomputed X_u(k), cf32[nroots][L]
                               (from ofdm/); NULL: generated internally */
    dsp_sync_fft_fn fft;    /* NULL: internal */
    void *fft_ctx;
};
struct dsp_sync_prach_det {
    int preamble;       /* 0..npreambles-1 = root_index * per_root + v */
    float delay;        /* delay in sequence samples (fractional) */
    float delay_s;      /* delay in seconds */
    float peak_to_noise;
    float power;        /* peak power relative to noise (same as above, dB) */
};
typedef struct dsp_sync_prach dsp_sync_prach;
dsp_sync_prach *dsp_sync_prach_new(const struct dsp_sync_prach_cfg *cfg);
void dsp_sync_prach_free(dsp_sync_prach *p);
/* y: [nant][nrep][L] cf32 frequency-domain PRACH samples in sequence order
 * (the DFT of each received sequence repetition, from fft/). Repetitions
 * are added coherently, antennas non-coherently. Writes up to max
 * detections (strongest per preamble). Returns the count. */
int dsp_sync_prach_detect(dsp_sync_prach *p, const float *y, int nant, int nrep,
                          struct dsp_sync_prach_det *det, int max);
/* Last call's noise floor (mean PDP bin power) and the threshold used. */
float dsp_sync_prach_noise(const dsp_sync_prach *p);
float dsp_sync_prach_threshold(const dsp_sync_prach *p);
/* NR timing advance command units for a delay: T_A = delay_s / (16 * 64 *
 * Tc / 2^mu), Tc = 1 / (480e3 * 4096). Round-trip delay / 2 is the caller's. */
int dsp_sync_nr_ta(float delay_s, int mu);

/* ---- DVB-S2 ------------------------------------------------------------ */

/* PL header (SOF + PLSC) correlation on a symbol-rate stream (cf32),
 * differentially detected (immune to CFO up to about +-0.1 x Rs): metric
 * |sum SOF| + |sum PLSC pairs| at every lag, normalised by the window
 * energy. metric: optional [n - 89]. best: up to nbest strongest lags
 * (non-maximum suppressed, at least 90 symbols apart), sorted. Returns the
 * number of lags. */
struct dsp_sync_dvbs2_sof { long pos; float metric; };
long dsp_sync_dvbs2_frame_sync(const float *x, long n, float *metric,
                               struct dsp_sync_dvbs2_sof *best, int nbest);
/* Same, float reference (no int8 quantisation). */
long dsp_sync_dvbs2_frame_sync_ref(const float *x, long n, float *metric,
                                   struct dsp_sync_dvbs2_sof *best, int nbest);

struct dsp_sync_dvbs2_plsc {
    int modcod;     /* 0..31 */
    int type;       /* bit 1: short frame, bit 0: pilots */
    float metric;   /* normalised ML correlation 0..1 */
    float cfo;      /* data-aided CFO over the 90 header symbols, cycles/symbol */
    float phase;    /* carrier phase at the first header symbol, radians */
};
/* Decode the PLSC from the 90 header symbols h (cf32, SOF at h[0]) without
 * a phase reference: ML over the 128 codewords x a grid of CFO hypotheses,
 * metric |SOF correlation + PLSC correlation|^2 with two 32-point fast
 * Hadamard transforms per CFO point. max_cfo (cycles/symbol): bound on the
 * residual CFO (grid +-max_cfo); <= 0 searches +-0.03 around a
 * differential estimate. Then re-estimates CFO and phase on all 90 known
 * symbols. Returns the 7-bit PLS value (modcod << 2 | type). */
int dsp_sync_dvbs2_plsc_decode(const float *h, float max_cfo, struct dsp_sync_dvbs2_plsc *res);
/* The 90 header symbols for a PLS value (transmitter side, for tests). */
void dsp_sync_dvbs2_header(int pls, float h[2 * 90]);
/* PL scrambling sequence R_n(i) in 0..3 for i = 0..len-1 (EN 302 307-1 5.5.4). */
void dsp_sync_dvbs2_pl_scrambling(int n, int len, uint8_t *R);

/* Pilot-aided carrier estimation over one PLFRAME (after the header): x
 * points at the first symbol after the 90-symbol header, len symbols
 * (pilot blocks of 36 after every 16 slots of 90), R: scrambling sequence
 * for this frame. phase[] gets one phase per pilot block (radians,
 * unwrapped); returns the CFO in cycles/symbol from a least-squares fit, and
 * *npilot the number of blocks. */
float dsp_sync_dvbs2_pilot_est(const float *x, long len, const uint8_t *R, float *phase,
                               int *npilot);

/* Gardner timing recovery on a matched-filtered stream at 2 samples per
 * symbol, cubic Farrow interpolation, PI loop. */
struct dsp_sync_gardner {
    float eta, w;       /* interpolation-control NCO and its step (~0.5) */
    float kp, ki;       /* loop gains (set by init, may be overridden) */
    float integ;        /* loop integrator: relative symbol-rate error */
    float hist[10];     /* last 5 input samples */
    float prev[2];      /* previous symbol */
    int nh, have_prev;
};
/* bn: loop bandwidth (normalised to the symbol rate, e.g. 0.005), zeta damping. */
void dsp_sync_gardner_init(struct dsp_sync_gardner *g, float bn, float zeta);
/* in: cf32[n] at 2 sps; out: cf32 symbols (room for n/2 + 2). Returns the
 * number of symbols written. Stateful across calls. */
long dsp_sync_gardner_run(struct dsp_sync_gardner *g, const float *in, long n, float *out);

/* Decision-directed carrier PLL (second order) for QPSK, 8PSK, 16APSK and
 * 32APSK (EN 302 307-1 constellations; gamma ratios as given). */
enum dsp_sync_const { DSP_SYNC_QPSK = 2, DSP_SYNC_8PSK = 3, DSP_SYNC_16APSK = 4,
                      DSP_SYNC_32APSK = 5 };
struct dsp_sync_pll {
    float phase, freq;  /* radians, radians/symbol */
    float kp, ki;
    int mod;
    float g1, g2;       /* APSK radius ratios (16APSK: g1; 32APSK: g1, g2) */
};
void dsp_sync_pll_init(struct dsp_sync_pll *p, int mod, float g1, float g2, float bn, float zeta);
/* Derotates x in place (cf32, unit average power), tracks phase and frequency. */
void dsp_sync_pll_run(struct dsp_sync_pll *p, float *x, long n);

/* ---- Measurements ------------------------------------------------------ */

struct dsp_sync_meas {
    float rsrp;     /* average power per reference RE (linear, input units^2) */
    float noise;    /* noise + interference per RE */
    float sinr_db;
    float rssi;     /* average received power per RE over the symbol, if given */
    float rsrq_db;  /* N_RB RSRP / (nsc rssi), N_RB = nsc / 12, i.e. RSRP / (12 rssi) */
};
/* From n reference REs y with known values x (+-1 or unit modulus, cf32),
 * e.g. the 127 SSS REs, CRS REs: channel h = y conj(x) / |x|^2, smoothed over
 * `win` adjacent REs (odd, e.g. 7) for the signal part. sym (optional): all
 * nsc REs of the OFDM symbol for RSSI/RSRQ. Returns 0. */
int dsp_sync_meas_ref(const float *y, const float *x, int n, int win, const float *sym, int nsc,
                      struct dsp_sync_meas *m);
/* Mean power of n cf32 / cs16 samples. */
float dsp_sync_power_cf32(const float *x, long n);
float dsp_sync_power_cs16(const int16_t *x, long n);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
