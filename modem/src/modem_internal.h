/* Internal definitions of the modem library. */
#ifndef DSP_MODEM_INTERNAL_H
#define DSP_MODEM_INTERNAL_H

#include <stdint.h>
#include "dsp/modem.h"

#if defined(__aarch64__) && !defined(DSP_MODEM_NO_SIMD)
#define DSP_MODEM_NEON 1
#endif

enum mod_kind {
    MODK_PI2BPSK,   /* even start index */
    MODK_PI2BPSK_ODD,
    MODK_BPSK,
    MODK_QAM,       /* square Gray QAM, 3GPP labelling; m bits per dimension (QPSK: m = 1) */
    MODK_APSK,      /* table constellation, max-log over a (folded) base set */
};

/* For APSK the demapper works in a frame rotated by (rot_c, rot_s)
 * (x' = x * (rot_c + j rot_s)); 8PSK uses -pi/8, everything else 0.
 * If pbit/qbit >= 0, flipping label bit pbit (qbit) mirrors the point
 * about the imaginary (real) axis in that frame, and the base set holds
 * the nbase = M/4 points of the open first quadrant; p0/q0 are the values
 * of the p/q bits there. Base point k carries the label whose other bits,
 * read MSB first, form k. Otherwise the base set is the whole
 * constellation in label order. */
struct dsp_mod {
    const char *name;
    uint8_t kind, bits, m, frames;
    int8_t pbit, qbit;
    uint8_t p0, q0;
    uint16_t nbase;
    float rot_c, rot_s;
    const float *pts;       /* 2*2^bits, label order */
    const int16_t *pts16;   /* same in Q2.13 */
    const float *base;      /* 8*nbase: x, y, E = x^2+y^2, -2x, -2y, 4x, 4y, 0 */
    const int16_t *base16;  /* 8*nbase: x, y (Q2.13), E (Q5.10), 2x, 2y, 0, 0, 0 */
};

/* generated tables */
extern const struct dsp_mod dsp_nr_mods[8];   /* indexed by enum dsp_mod_scheme */
extern const struct dsp_mod dsp_dvb_mods[];
extern const int dsp_dvb_nmods;

/* QAM per-dimension half-spacing d = 1/sqrt(norm) for m = 1..5 */
extern const float dsp_qam_d[6];

/* Square-QAM demapper parameters per m (bits per dimension), generated
 * (nr_const.c); see demod_qam.c. */
struct qam_par {
    int m;
    int16_t T[6], W[6], C[6];   /* slope changes, w clamp, fold threshold (plane k >= 1) */
    int16_t C2, D, R;           /* 2d, d, J = sqdmulh(|z|, R) >> s */
    int s, sh;                  /* sh: input shift (0 QPSK, else 1) */
    float fd, f2d, finv2d;
};
extern const struct qam_par dsp_qam_par[6];

/* ---- fixed-point scale: out = sat(G * f) with f = M * 2^e / 32768 ----
 * int8 output: sqrdmulh(sqshl(G, e), M); int16 output:
 * sqshl(sqrdmulh(G, M), e). See demod_qam.c. */
struct qscale { int16_t M; int8_t e; };
struct qscale dsp_qscale(float f);

/* kernels: scalar reference model and NEON, bit-identical */
void dsp_qam_llr_cs16(const struct dsp_mod *m, const dsp_cs16_t *x, size_t n, float n0,
                      const float *sinr, void *llr, int out16);
void dsp_qam_llr_cf32(const struct dsp_mod *m, const dsp_cf32_t *x, size_t n, float n0,
                      const float *sinr, void *llr, int out16);
void dsp_apsk_llr_cs16(const struct dsp_mod *m, const dsp_cs16_t *x, size_t n, float n0,
                       const float *sinr, void *llr, int out16);
void dsp_apsk_llr_cf32(const struct dsp_mod *m, const dsp_cf32_t *x, size_t n, float n0,
                       const float *sinr, void *llr, int out16);

/* Kernel loop over blocks of 8 symbols, U blocks per iteration in one
 * basic block so the scheduler can interleave independent blocks (the
 * in-order Cortex-A55 needs that to hide latencies), then single blocks.
 * The body sees 'k', the first symbol of its block. */
#define KLOOP8(U, ...)                                                               \
    do {                                                                             \
        size_t k0_ = 0;                                                              \
        for (; k0_ + 8 * (size_t)(U) <= n; k0_ += 8 * (size_t)(U)) {                 \
            _Pragma("GCC unroll 16") for (int u_ = 0; u_ < (U); u_++) {              \
                const size_t k = k0_ + 8 * (size_t)u_;                               \
                __VA_ARGS__                                                          \
            }                                                                        \
        }                                                                            \
        for (; k0_ + 8 <= n; k0_ += 8) {                                             \
            const size_t k = k0_;                                                    \
            __VA_ARGS__                                                              \
        }                                                                            \
    } while (0)

#endif
