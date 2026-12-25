/* dsp/modem.h: constellation mapping and soft demapping for 5G NR
 * (TS 38.211 5.1), LTE (TS 36.211 7.1) and DVB-S2/S2X (EN 302 307-1/-2
 * 5.4), tuned for Arm Cortex-A55 and Cortex-A78 with a portable C path.
 *
 * Conventions (shared with the cpu-fec channel coding library):
 *   bits     one bit per byte (0 or 1), or packed 8 per byte MSB first;
 *            bit k of the stream goes to symbol k / Qm, the first bit of a
 *            symbol being its label's MSB (b(i) with the lowest i).
 *   symbols  dsp_cf32_t (float) or dsp_cs16_t (Q2.13: 1.0 = 8192), at
 *            the standards' normalisation (unit average energy).
 *   LLRs     int8_t or int16_t, positive means bit 0, scaled to
 *            4 x the natural LLR ln(P(b=0|x)/P(b=1|x)), i.e. 1 LSB = 0.25,
 *            saturated to +-127 (int8) or +-32767 (int16). -128 / -32768
 *            are never produced. This is the scale cpu-fec's decoders are
 *            tuned for.
 *   noise    n0 = E|n|^2, the complex noise variance per symbol at the
 *            demapper input (post-equalisation), or per-symbol
 *            sinr[k] = 1 / n0[k]. Symbols must be unbiased (scaled so the
 *            constellation has its nominal size): for an MMSE output
 *            x = mu s + e pass x / mu and sinr = mu^2 / var(e).
 *
 * All functions are reentrant and allocate nothing. Descriptors are const
 * objects with static storage; NULL is returned for unknown schemes.
 */
#ifndef DSP_MODEM_H
#define DSP_MODEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

/* shared by the cpu-dsp headers (fft.h, ofdm.h, ...): include in any order */
#ifndef DSP_COMPLEX_TYPES_DEFINED
#define DSP_COMPLEX_TYPES_DEFINED
typedef struct { float re, im; } dsp_cf32_t;
typedef struct { int16_t re, im; } dsp_cs16_t;
#endif
/* dsp_cf32_t has the layout of float _Complex; dsp_cs16_t is Q2.13 here */
#define DSP_CS16_ONE 8192                        /* 1.0 in dsp_cs16_t */

typedef struct dsp_mod dsp_mod_t;

/* 3GPP schemes. NR and LTE use the same constellations (LTE has no
 * pi/2-BPSK). For pi/2-BPSK the first symbol of every call has an even
 * index i (no rotation); DSP_MOD_PI2_BPSK_ODD starts at an odd index. */
enum dsp_mod_scheme {
    DSP_MOD_PI2_BPSK, DSP_MOD_BPSK, DSP_MOD_QPSK, DSP_MOD_16QAM,
    DSP_MOD_64QAM, DSP_MOD_256QAM, DSP_MOD_1024QAM, DSP_MOD_PI2_BPSK_ODD
};
const dsp_mod_t *dsp_mod_nr(enum dsp_mod_scheme s);    /* TS 38.211 5.1 */
const dsp_mod_t *dsp_mod_lte(enum dsp_mod_scheme s);   /* TS 36.211 7.1 */

/* DVB-S2/S2X by MODCOD name as in EN 302 307-2 Table 9a and cpu-fec's
 * dvb_bil_pattern(): "QPSK 3/4", "8PSK 3/5", "16APSK 2/3" (S2, ring ratio
 * from EN 302 307-1 Table 9), "32APSK 9/10", "2+4+2APSK 100/180",
 * "4+12APSK 26/45", "8+8APSK 18/30", "4+12+16rbAPSK 2/3", "4+8+4+16APSK
 * 128/180", "16+16+16+16APSK 128/180", "8+16+20+20APSK 7/9",
 * "4+12+20+28APSK 132/180", "128APSK 135/180", "256APSK 20/30",
 * "pi/2 BPSK 1/5 medium" (VL-SNR). frame: 0 normal, 1 short, 2 medium
 * (the ring ratios of some MODCODs differ between normal and short).
 * Points are normalised to unit average energy. */
const dsp_mod_t *dsp_mod_dvb(int frame, const char *modcod);

int dsp_mod_bits(const dsp_mod_t *m);            /* bits per symbol (Qm) */
const char *dsp_mod_name(const dsp_mod_t *m);
/* The 2^Qm points in label order (label = bits MSB first). */
const dsp_cf32_t *dsp_mod_points(const dsp_mod_t *m);

/* ---- mapping: bits[0 .. nsym*Qm-1] -> x[0 .. nsym-1] ---- */
void dsp_mod_map_cf32(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cf32_t *x);
void dsp_mod_map_cs16(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cs16_t *x);
/* packed input, MSB first, starting at bit 0 of bits[0] */
void dsp_mod_map_packed_cf32(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cf32_t *x);
void dsp_mod_map_packed_cs16(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cs16_t *x);

/* ---- soft demapping: x[0 .. nsym-1] -> llr[0 .. nsym*Qm-1] ----
 * Max-log-MAP. Square QAM (all 3GPP schemes) uses the exact max-log
 * per-bit piecewise-linear functions; APSK/PSK the exact max-log over the
 * constellation (folded to one quadrant where the labelling allows).
 * sinr == NULL: n0 applies to the whole block; otherwise sinr[k] = 1/n0
 * of symbol k and n0 is ignored. */
void dsp_demod_llr_cf32_i8(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym,
                           float n0, const float *sinr, int8_t *llr);
void dsp_demod_llr_cf32_i16(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym,
                            float n0, const float *sinr, int16_t *llr);
void dsp_demod_llr_cs16_i8(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym,
                           float n0, const float *sinr, int8_t *llr);
void dsp_demod_llr_cs16_i16(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym,
                            float n0, const float *sinr, int16_t *llr);

/* Descrambling fused into demapping (TS 38.211 6.3.1.1 / 7.3.1.1, TS
 * 36.211 5.3.1 / 6.3.1): the LLR of bit k is negated where c(k) = 1.
 * c is the scrambling sequence packed MSB first (c(k) is bit 7 - k%8 of
 * c[k/8]), as produced by any Gold-sequence generator; nsym*Qm bits. */
void dsp_demod_llr_cs16_i8_descr(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym,
                                 float n0, const float *sinr, const uint8_t *c, int8_t *llr);
void dsp_demod_llr_cf32_i8_descr(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym,
                                 float n0, const float *sinr, const uint8_t *c, int8_t *llr);

/* ---- hard decisions (nearest point; one bit per byte) and EVM ---- */
void dsp_demod_hard_cf32(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym, uint8_t *bits);
void dsp_demod_hard_cs16(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym, uint8_t *bits);
/* Mean squared error to the nearest point, relative to the unit average
 * symbol energy: EVM(rms) = sqrt(result), MER(dB) = -10 log10(result). */
float dsp_demod_evm_cf32(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
