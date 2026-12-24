/* dsp/filter.h: radio front-end sample processing for Arm (Cortex-A55/A78
 * NEON) with a portable C fallback. Part of cpu-dsp.
 *
 *   FIR filters      complex data, real or complex taps, cf32 and cs16
 *   Resamplers       half-band cascades (x/÷ 2, 4, 8, 16), rational 3/4,
 *                    4/3, 2/3, 3/2, 4/5, 5/4, and their combinations
 *   Pulse shaping    DVB-S2/S2X root-raised cosine, TX and RX
 *   Corrections      DC offset removal, IQ imbalance, power/peak, AGC
 *   Conversion       cs16 <-> cf32, cs8, 12-bit packed
 *   Fronthaul        O-RAN WG4 CUS-plane block floating point and mu-law
 *
 * Conventions
 *   Complex samples are interleaved (re, im): `float *` for cf32 and
 *   `int16_t *` (Q15) for cs16, `int8_t *` for cs8. Counts (n, n_in) are
 *   complex samples unless stated otherwise.
 *   Filters are causal: y[n] = sum_k h[k] x[n-k], taps in natural order.
 *   Stateful objects (FIR, resampler, DC, AGC) live in caller-owned memory:
 *   ask for the size with *_size(), pass 16-byte aligned memory to *_init()
 *   (it returns NULL on bad parameters). Processing is streaming: calling
 *   block by block with any block sizes gives the same output as one call
 *   over the concatenated input. One object per stream; objects are not
 *   shared between threads without locking. There is no global state.
 *   Kernels (scalar, NEON, the Cortex-A55- or A78-scheduled variant) are
 *   chosen inside the library; see docs/api.md. cs16 and fronthaul results
 *   are bit-identical on every target; cf32 results differ only by float
 *   rounding (summation order).
 */
#ifndef DSP_FILTER_H
#define DSP_FILTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* ---- Kernel selection (AArch64) ----------------------------------------
 * AUTO (the default) chooses at *_init() from the core the call runs on
 * (MIDR_EL1, read once per init). Every choice is correct on every core;
 * the choice only affects speed, so a thread that migrates between big
 * and LITTLE cores stays correct. Pin the choice for a known target with
 * dsp_filt_*_set_cpu(). Ignored on other architectures. */
typedef enum {
    DSP_FILT_CPU_AUTO = 0,
    DSP_FILT_CPU_A55 = 1,      /* in-order, one 128-bit pipe (also A510/A520) */
    DSP_FILT_CPU_A78 = 2,      /* out-of-order, two or more 128-bit pipes */
} dsp_filt_cpu;

/* The variant AUTO picks on the calling core right now. */
dsp_filt_cpu dsp_filt_detect_cpu(void);

/* ---- FIR filter ----------------------------------------------------------
 * CF32_RTAPS  cf32 data, real float taps (the common case)
 * CF32_CTAPS  cf32 data, complex float taps (interleaved re, im)
 * CS16_RTAPS  cs16 Q15 data, real Q15 taps:
 *             y = sat16((sum_k h[k] x[n-k] + 2^14) >> 15), i.e. the exact
 *             sum rounded half up to Q15 and saturated. Requires
 *             sum_k |h[k]| <= 65535 (gain < 2), checked by init, so the
 *             32-bit accumulation cannot overflow.
 * At most DSP_FILT_FIR_MAX_TAPS taps. */
#define DSP_FILT_FIR_MAX_TAPS 1024

typedef enum {
    DSP_FILT_CF32_RTAPS = 0,
    DSP_FILT_CF32_CTAPS = 1,
    DSP_FILT_CS16_RTAPS = 2,
} dsp_filt_fir_type;

typedef struct dsp_filt_fir dsp_filt_fir;

size_t dsp_filt_fir_size(dsp_filt_fir_type type, int ntaps);
/* taps: float[ntaps], float[2*ntaps] (CTAPS) or int16_t[ntaps] (CS16). */
dsp_filt_fir *dsp_filt_fir_init(void *mem, dsp_filt_fir_type type,
                                const void *taps, int ntaps);
void dsp_filt_fir_reset(dsp_filt_fir *f);              /* zero history */
void dsp_filt_fir_set_cpu(dsp_filt_fir *f, dsp_filt_cpu cpu);
/* n complex samples in, n out; in and out must not overlap. */
void dsp_filt_fir_cf32(dsp_filt_fir *f, const float *in, float *out, size_t n);
void dsp_filt_fir_cs16(dsp_filt_fir *f, const int16_t *in, int16_t *out, size_t n);

/* ---- Resamplers ------------------------------------------------------------
 * Fixed designs (docs/designs.md): passband 0.40 and stopband from 0.60 of
 * the lower rate, >= 80 dB rejection, so a 5G NR carrier at 80% occupancy
 * (100 MHz in 122.88 Msps) passes unchanged.
 * up/down (reduced or not) must be 2^a * R with R in {1, 3/4, 4/3, 2/3,
 * 3/2, 4/5, 5/4} and 2^|a| <= 16, e.g.
 *   1/2 1/4 1/8 1/16 2 4 8 16           half-band cascades
 *   3/4 (30.72->23.04)  2/3 (23.04->15.36)  4/5 (153.6->122.88) and inverses
 *   3/32 (245.76->23.04 Msps)  1/8 (245.76->30.72)  1/16 (491.52->30.72)
 * Decimation runs the half-band stages first, interpolation last.
 * cs16 objects run the same float kernels between NEON conversions
 * (cs16 -> cf32 exact; back with round-to-nearest-even and saturation). */
typedef enum { DSP_FILT_CF32 = 0, DSP_FILT_CS16 = 1 } dsp_filt_fmt;

typedef struct dsp_filt_resamp dsp_filt_resamp;

size_t dsp_filt_resamp_size(int up, int down, dsp_filt_fmt fmt);
dsp_filt_resamp *dsp_filt_resamp_init(void *mem, int up, int down, dsp_filt_fmt fmt);
/* Consumes all n_in inputs, returns the number of outputs written; at
 * most dsp_filt_resamp_max_out(r, n_in). Outputs follow the inputs with
 * the group delay below; the output phase is continuous across calls. */
size_t dsp_filt_resamp_cf32(dsp_filt_resamp *r, const float *in, size_t n_in, float *out);
size_t dsp_filt_resamp_cs16(dsp_filt_resamp *r, const int16_t *in, size_t n_in, int16_t *out);
size_t dsp_filt_resamp_max_out(const dsp_filt_resamp *r, size_t n_in);
/* Group delay, in input samples (all designs are linear phase). */
double dsp_filt_resamp_delay(const dsp_filt_resamp *r);
void dsp_filt_resamp_reset(dsp_filt_resamp *r);
void dsp_filt_resamp_set_cpu(dsp_filt_resamp *r, dsp_filt_cpu cpu);

/* ---- DVB-S2/S2X root-raised-cosine pulse shaping ---------------------------
 * rolloff: 0.35, 0.25, 0.20 (S2), 0.15, 0.10, 0.05 (S2X); sps: 2 or 4.
 * TX        symbols (1 per input sample) -> sps samples per symbol
 * RX        matched filter at sps samples per symbol (rate unchanged)
 * RX_DECIM  matched filter and decimation to 1 sample per symbol (output
 *           k uses the input up to sample k*sps).
 * Unit-energy pulses: TX followed by RX returns the symbols at gain 1.
 * TX -> RX_DECIM back to back from reset: output k + span is symbol k
 * (span in docs/designs.md; the filters are causal, delays add up).
 * Uses the resampler object and its processing calls. */
typedef enum { DSP_FILT_RRC_TX = 0, DSP_FILT_RRC_RX = 1, DSP_FILT_RRC_RX_DECIM = 2 } dsp_filt_rrc_mode;

size_t dsp_filt_rrc_size(float rolloff, int sps, dsp_filt_rrc_mode mode, dsp_filt_fmt fmt);
dsp_filt_resamp *dsp_filt_rrc_init(void *mem, float rolloff, int sps,
                                   dsp_filt_rrc_mode mode, dsp_filt_fmt fmt);
/* The design itself, for callers with their own filter: copies at most
 * max taps into taps and returns the length (0 if unsupported). */
int dsp_filt_rrc_taps(float rolloff, int sps, float *taps, int max);

/* ---- DC offset removal -------------------------------------------------------
 * y = x - d, where the estimate d is constant over 64-sample sub-blocks
 * and follows d += alpha * (mean of the sub-block - d) after each one
 * (time constant ~ 64/alpha samples). The cs16 version subtracts d
 * rounded to an integer, with saturation. A trailing partial sub-block is
 * kept and completed by the next call, so block sizes do not matter. */
typedef struct {
    float d_re, d_im, alpha;
    int fill;                 /* samples of the current sub-block so far */
    double acc_re, acc_im;    /* their sum */
} dsp_filt_dc;

void dsp_filt_dc_init(dsp_filt_dc *s, float alpha);
void dsp_filt_dc_cf32(dsp_filt_dc *s, const float *in, float *out, size_t n);
void dsp_filt_dc_cs16(dsp_filt_dc *s, const int16_t *in, int16_t *out, size_t n);

/* ---- IQ imbalance ------------------------------------------------------------
 * Blind estimation from second-order statistics: a proper (circular)
 * signal has E[x^2] = 0; IQ gain and phase imbalance make it improper.
 * The correction y = x + w conj(x) with w from dsp_filt_iq_coef() makes
 * E[y^2] = 0 exactly for the accumulated statistics. */
typedef struct {
    double p;                 /* sum |x|^2 */
    double z_re, z_im;        /* sum x^2 */
    double n;                 /* samples */
} dsp_filt_iq_est;

void dsp_filt_iq_est_reset(dsp_filt_iq_est *e);
void dsp_filt_iq_est_cf32(dsp_filt_iq_est *e, const float *in, size_t n);
void dsp_filt_iq_est_cs16(dsp_filt_iq_est *e, const int16_t *in, size_t n);
/* w (2 floats re, im) for dsp_filt_iq_corr_*; returns -1 if no data. */
int dsp_filt_iq_coef(const dsp_filt_iq_est *e, float w[2]);
/* Equivalent receiver model x = mu s + nu conj(s): amplitude imbalance
 * (dB, Q relative to I) and phase imbalance (degrees). */
int dsp_filt_iq_imbalance(const dsp_filt_iq_est *e, float *gain_db, float *phase_deg);
void dsp_filt_iq_corr_cf32(const float w[2], const float *in, float *out, size_t n);
/* cs16: w in Q15 (round(w * 32768)), y = sat16(x + ((w conj(x) + 2^14) >> 15)). */
void dsp_filt_iq_corr_cs16(const int16_t w_q15[2], const int16_t *in, int16_t *out, size_t n);

/* ---- Power, peak, AGC ----------------------------------------------------------
 * power = mean |x|^2, peak = max |x|^2 over the block (cs16: in LSB^2). */
typedef struct { double power, peak; } dsp_filt_stats;

dsp_filt_stats dsp_filt_stats_cf32(const float *x, size_t n);
dsp_filt_stats dsp_filt_stats_cs16(const int16_t *x, size_t n);
/* Largest |re| or |im| (for clipping checks). */
float dsp_filt_peak_abs_cf32(const float *x, size_t n);
int dsp_filt_peak_abs_cs16(const int16_t *x, size_t n);

/* Block AGC: measures the block's mean power, moves the gain toward
 * target_rms / rms (attack when the gain must fall, decay when it may
 * rise; 1 = jump), clamps it to [min_gain, max_gain] and applies it with
 * a linear ramp over the block from the previous gain (no steps). */
typedef struct {
    float gain, target_rms, attack, decay, min_gain, max_gain;
} dsp_filt_agc;

void dsp_filt_agc_init(dsp_filt_agc *a, float target_rms, float attack, float decay,
                       float min_gain, float max_gain);
void dsp_filt_agc_cf32(dsp_filt_agc *a, const float *in, float *out, size_t n);

/* ---- Sample format conversion (n complex samples) --------------------------------
 * Float -> integer: y = sat(round_half_even(x * scale)). Integer -> float:
 * y = x * scale. */
void dsp_filt_cs16_to_cf32(const int16_t *in, float *out, size_t n, float scale);
void dsp_filt_cf32_to_cs16(const float *in, int16_t *out, size_t n, float scale);
void dsp_filt_cs8_to_cf32(const int8_t *in, float *out, size_t n, float scale);
void dsp_filt_cf32_to_cs8(const float *in, int8_t *out, size_t n, float scale);
/* cs8 -> cs16: x << 8. cs16 -> cs8: sat8((x + 128) >> 8). */
void dsp_filt_cs8_to_cs16(const int8_t *in, int16_t *out, size_t n);
void dsp_filt_cs16_to_cs8(const int16_t *in, int8_t *out, size_t n);

/* 12-bit packed: one complex sample in 3 bytes, the 12 most significant
 * bits of the Q15 value: v = sat12((x + 8) >> 4); unpack gives v << 4.
 * BE: network order as in O-RAN (MSB first: I[11:4] | I[3:0] Q[11:8] | Q[7:0]).
 * LE: I[7:0] | Q[3:0] I[11:8] | Q[11:4] (the common SDR/ADC "sc12" layout). */
typedef enum { DSP_FILT_PACK12_BE = 0, DSP_FILT_PACK12_LE = 1 } dsp_filt_pack12;

void dsp_filt_cs16_to_pack12(const int16_t *in, uint8_t *out, size_t n, dsp_filt_pack12 order);
void dsp_filt_pack12_to_cs16(const uint8_t *in, int16_t *out, size_t n, dsp_filt_pack12 order);

/* ---- O-RAN fronthaul U-plane compression (WG4 CUS, split 7.2x) ---------------------
 * One PRB = 12 REs = 24 int16 (I0 Q0 I1 Q1 ...). Compressed PRB =
 * udCompParam byte + 24 mantissas of iq_width bits, packed MSB first
 * (network order), 1 + 3*iq_width bytes. The udCompParam byte carries the
 * exponent (BFP) or compShift (mu-law) in bits 3..0; bits 7..4 are written
 * as 0 and ignored by the decompressors.
 *
 * Block floating point (Annex A.1), iq_width 1..16:
 *   maxValue = max(max_i x_i, |min_i x_i| - 1) over the 24 values;
 *   exponent = max(0, bitlen(maxValue) + 1 - iq_width) (bitlen(0) = 0);
 *   mantissa = x >> exponent (arithmetic shift); decompression m << exponent.
 * mu-law (Annex A.2), iq_width 4..14 (8, 9, 14 common):
 *   compShift = min(iq_width - 1, 14 - floor(log2(max |x|))) (sat. |.|),
 *   then the three-segment companding curve of the annex with rounding and
 *   saturation to +-(2^(iq_width-1) - 1); docs/fronthaul.md has the formulas.
 * All functions return 0, or -1 for an unsupported iq_width. */
size_t dsp_fh_prb_bytes(int iq_width);
int dsp_fh_bfp_compress(const int16_t *in, uint8_t *out, size_t n_prb, int iq_width);
int dsp_fh_bfp_decompress(const uint8_t *in, int16_t *out, size_t n_prb, int iq_width);
int dsp_fh_mulaw_compress(const int16_t *in, uint8_t *out, size_t n_prb, int iq_width);
int dsp_fh_mulaw_decompress(const uint8_t *in, int16_t *out, size_t n_prb, int iq_width);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
