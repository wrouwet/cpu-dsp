/* dsp/eq.h: channel estimation and MIMO equalization for OFDM receivers
 * (5G NR TS 38.211/38.214, LTE TS 36.211), part of cpu-dsp.
 *
 * Complex data are dsp_cf32_t (float re, im; the layout of `float _Complex`).
 * Arrays of resource
 * elements (REs) are contiguous per receive antenna or per layer; the
 * functions take one pointer per antenna/layer, so a caller can point into
 * any buffer layout. No alignment is required. No function allocates
 * memory or keeps state, except the dsp_eq_fi interpolator context.
 *
 * Receiver chain: FFT -> RE extraction (pilots, data) -> dsp_eq_ls /
 * dsp_eq_dmrs_ls -> dsp_eq_interp_freq -> dsp_eq_interp_time ->
 * dsp_eq_noise_est (and dsp_eq_cov for IRC) -> dsp_eq_mimo -> soft demapper.
 * docs/api.md describes the layouts and the demapper interface.
 */
#ifndef DSP_EQ_H
#define DSP_EQ_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Complex types shared by the cpu-dsp headers (fft.h, ofdm.h, eq.h, ...) */
#ifndef DSP_COMPLEX_TYPES_DEFINED
#define DSP_COMPLEX_TYPES_DEFINED
typedef struct { float re, im; } dsp_cf32_t;
typedef struct { int16_t re, im; } dsp_cs16_t;
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* ------------------------------------------------------------------ */
/* MIMO detection / equalization per resource element                  */
/* ------------------------------------------------------------------ */

enum dsp_eq_algo {
    DSP_EQ_ZF = 0,     /* zero forcing: x = (H^H H)^-1 H^H y */
    DSP_EQ_MMSE = 1    /* linear MMSE, bias removed (see below) */
};

struct dsp_eq_cfg {
    int n_rx;       /* receive antennas: 1, 2, 4 or 8 */
    int n_layers;   /* layers (streams): 1..4 and <= n_rx */
    int algo;       /* enum dsp_eq_algo */
    int sc_per_h;   /* consecutive REs sharing one channel matrix: 1 (per-RE
                       channel), or any n >= 1; multiples of 4 take the fast
                       grouped path (W computed once per group) */
    int sc_per_rnn; /* 0: white noise of variance noise_var (rnn unused).
                       > 0: MMSE-IRC / ZF-IRC; rnn holds one noise-plus-
                       interference covariance per sc_per_rnn REs, which must
                       be a multiple of 4 and of sc_per_h */
};

/* Equalizes n_re REs.
 *
 *   y[r]      received REs of antenna r, n_re cf32
 *   h[r*n_layers + l]  channel from layer l to antenna r, one cf32 per
 *             group of sc_per_h REs (ceil(n_re / sc_per_h) entries)
 *   noise_var white-noise variance per receive antenna (same units as |y|^2)
 *   rnn       IRC only: per covariance group, the n_rx x n_rx Hermitian
 *             matrix E[n n^H] row-major (n_rx*n_rx cf32; the lower triangle
 *             and the real diagonal are read)
 *   x[l]      equalized symbols of layer l, n_re cf32 (unbiased: E[x] = s)
 *   nvar[l]   post-equalization noise-plus-interference variance of layer
 *             l per RE, n_re floats, in units of the symbol energy:
 *             x = s + e, E|e|^2 = nvar, so SINR = 1 / nvar
 *
 * Soft demapper interface: for unit-energy constellations, the max-log
 * LLR of bit b is (min_{s: b=1} |x - s|^2 - min_{s: b=0} |x - s|^2) / nvar
 * (positive = bit 0). nvar is finite and > 0 for any input (deep fades give
 * large nvar, hence LLRs near 0).
 *
 * Absolute scale (HARQ): x and nvar are absolute per RE, never normalised
 * per call, block or slot. Given the transmitted constellation scale (unit
 * energy) and an absolute noise_var (or rnn) in the units of |y|^2, the
 * LLRs above are true log-likelihood ratios, so LLRs of retransmissions
 * can be added (soft combining) and REs with different channels or SNRs
 * weigh correctly. The caller must therefore pass the estimated noise
 * variance itself, not a normalised one, and must not rescale y between
 * the channel estimate and the equalizer (any common gain must be applied
 * to y, h and noise_var alike).
 *
 * MMSE: W = (H^H H + s2 I)^-1 H^H, mu_l = (W H)_ll; x_l = (W y)_l / mu_l,
 * nvar_l = 1/mu_l - 1. ZF: nvar_l = s2 [(H^H H)^-1]_ll. With one layer
 * both reduce to maximum ratio combining (x = h^H y / |h|^2,
 * nvar = s2 / |h|^2). With IRC the noise is whitened by rnn and s2 = 1.
 *
 * Returns 0, or -1 for an unsupported configuration.
 */
int dsp_eq_mimo(const struct dsp_eq_cfg *cfg, int n_re,
                const dsp_cf32_t *const y[], const dsp_cf32_t *const h[],
                float noise_var, const dsp_cf32_t *rnn,
                dsp_cf32_t *const x[], float *const nvar[]);

/* ------------------------------------------------------------------ */
/* Channel estimation helpers                                           */
/* ------------------------------------------------------------------ */

/* Least squares at pilots: out[i] = y[i] * conj(ref[i]) * scale.
 * For unit-modulus pilots scale = 1 / beta, beta the pilot amplitude
 * (e.g. the DMRS power boost of TS 38.214 Table 4.1-1). */
void dsp_eq_ls(int n, const dsp_cf32_t *y, const dsp_cf32_t *ref, float scale, dsp_cf32_t *out);

/* NR DMRS (TS 38.211 7.4.1.1 / 6.4.1.1, CP-OFDM) least squares for one
 * antenna port, one receive antenna and one DMRS symbol (or symbol pair).
 *
 *   y0      received DMRS REs of the port's CDM group in the first DMRS
 *           symbol, ascending subcarrier: 6 per PRB (type 1: k = 4n + 2k' +
 *           delta) or 4 per PRB (type 2: k = 6n + k' + delta); n_pilot REs.
 *           dsp_ofdm_extract_cf32() returns a CDM group's DM-RS REs for the
 *           slot symbol after symbol: y0 = dmrs[g] + d * n_pilot.
 *   y1      the second symbol of a double-symbol DMRS, or NULL
 *   ref0/1  the reference values on those REs for each symbol (ref1 only if
 *           y1 != NULL). Either the port-independent r(.) with port_wf,
 *           port_wt the port's OCC and scale = 1/beta, or the layer's stream
 *           from dsp_ofdm_dmrs_stream_cf32() (amplitude and OCC included:
 *           r * beta * w_f * w_t) with port_wf = port_wt = +1 and scale =
 *           1/beta^2.
 *   port_wf frequency OCC of the port, w_f(1) = +1 or -1 (TS 38.211 Table
 *           7.4.1.1.2-1/-2: ports 1000,1002,... +1; 1001,1003,... -1)
 *   port_wt time OCC w_t(1), used only if y1 != NULL
 *   cdm     1: despread the FD-OCC (needed when another port shares the CDM
 *           group): one estimate per pilot pair (n_pilot/2 outputs), at the
 *           pair's centre frequency. 0: one estimate per pilot (single port
 *           in the CDM group).
 *
 * Returns the number of estimates written to out. */
int dsp_eq_dmrs_ls(int n_pilot, const dsp_cf32_t *y0, const dsp_cf32_t *y1,
                   const dsp_cf32_t *ref0, const dsp_cf32_t *ref1, float scale,
                   int port_wf, int port_wt, int cdm, dsp_cf32_t *out);

/* Frequency interpolation. Pilot estimates est[0..n_est-1] sit on
 * subcarriers p0 + i*step (p0 and step in half subcarriers, so that CDM
 * pair centres such as k = 6n + 0.5 are exact); out receives n_sc cf32 for
 * subcarriers 0..n_sc-1. Linear interpolation inside, linear extrapolation
 * over half a pilot spacing at the band edges and constant beyond. */
void dsp_eq_interp_freq(int n_est, const dsp_cf32_t *est, int p0_half, int step_half,
                        int n_sc, dsp_cf32_t *out);

/* Wiener (LMMSE) frequency interpolator with a small number of taps, for
 * a uniform pilot grid as above. The weights are designed once for a
 * delay spread (uniform power delay profile of width tau_max * subcarrier
 * spacing, i.e. tau_max in units of the OFDM symbol length 1/scs) and a
 * pilot SNR, then reused for every symbol and antenna. */
struct dsp_eq_fi;
struct dsp_eq_fi *dsp_eq_fi_new(int n_est, int p0_half, int step_half, int n_sc,
                                int taps, float tau_max, float snr_db);
void dsp_eq_fi_run(const struct dsp_eq_fi *fi, const dsp_cf32_t *est, dsp_cf32_t *out);
void dsp_eq_fi_free(struct dsp_eq_fi *fi);

/* Time interpolation weights: for each target symbol t (sym[t]) the
 * combination h(t) = sum_d w[t*n_dmrs + d] * h_dmrs(d) of the estimates
 * at DMRS symbols dmrs_sym[0..n_dmrs-1].
 *   mode 0: average all DMRS symbols (low Doppler)
 *   mode 1: linear interpolation between neighbouring DMRS symbols,
 *           linear extrapolation outside (mean held if n_dmrs == 1) */
void dsp_eq_time_weights(int n_dmrs, const int *dmrs_sym, int n_sym, const int *sym,
                         int mode, float *w);
/* out[i] = sum_d w[d] * in[d][i], n cf32 per input. */
void dsp_eq_combine(int n, int n_in, const dsp_cf32_t *const in[], const float *w, dsp_cf32_t *out);

/* Noise variance from LS estimates on a uniform pilot grid, from the
 * third difference e_i = ls_{i-1} - 3 ls_i + 3 ls_{i+1} - ls_{i+2}, which
 * cancels any channel quadratic across four pilots: returns mean|e|^2/20. The
 * result is in units of |y|^2 / |ref * scale|^2; with unit pilots and
 * scale = 1 it is the per-RE noise variance. Optionally returns the mean
 * |ls|^2 (signal plus noise power) in *pwr. n >= 4. */
float dsp_eq_noise_est(int n, const dsp_cf32_t *ls, float *pwr);

/* Noise-plus-interference covariance for MMSE-IRC: rnn = (1/n) sum_i
 * e_i e_i^H over the n_rx-vectors e_i = (e[0][i], ..., e[n_rx-1][i]),
 * typically pilot residuals e_r = y_r - sum_l h_rl ref_l. Writes the full
 * Hermitian n_rx x n_rx matrix (row-major cf32). */
void dsp_eq_cov(int n_rx, int n, const dsp_cf32_t *const e[], dsp_cf32_t *rnn);

/* ------------------------------------------------------------------ */
/* Implementation selection (diagnostics)                               */
/* ------------------------------------------------------------------ */

/* Name of the kernel family dsp_eq_mimo uses on this CPU:
 * "neon", "scalar". */
const char *dsp_eq_impl(void);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
