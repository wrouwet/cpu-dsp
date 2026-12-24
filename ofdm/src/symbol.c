/* OFDM symbol processing around the FFT (TS 38.211 5.3.1, 5.4; TS 36.211
 * 6.12): cyclic-prefix lengths, insertion and removal, the per-symbol
 * upconversion phase, and the map between the resource grid and FFT bins
 * (centring, k0 shift, LTE DC), fused with a complex scale. */
#include <math.h>
#include <string.h>
#include "internal.h"

/* ---- cyclic prefix ------------------------------------------------------- */
/* N_CP in units of the FFT size: NR normal 144/2048 N (+16 kappa = 16 * 2^mu
 * /2048 N for l = 0 and l = 7 * 2^mu of every subframe), extended 512/2048 N. */
unsigned dsp_ofdm_cp_len(unsigned mu, unsigned nfft, int extended, unsigned l)
{
    if (extended) return 512u * nfft / 2048u;
    unsigned half = 7u << mu;
    unsigned cp = 144u * nfft / 2048u;
    if (l % half == 0) cp += (16u << mu) * nfft / 2048u;
    return cp;
}

/* LTE (36.211 Table 6.12-1): normal 160/144 (l = 0 of each slot), extended 512. */
unsigned dsp_ofdm_lte_cp_len(unsigned nfft, int extended, unsigned l_slot)
{
    if (extended) return 512u * nfft / 2048u;
    return (l_slot == 0 ? 160u : 144u) * nfft / 2048u;
}

/* First sample of symbol l's FFT window in a subframe of samples, minus
 * cp_advance samples taken from the cyclic prefix (RX timing margin). */
size_t dsp_ofdm_symbol_start(unsigned mu, unsigned nfft, int extended, unsigned l,
                             unsigned cp_advance)
{
    size_t t = 0;
    for (unsigned i = 0; i < l; i++) t += nfft + dsp_ofdm_cp_len(mu, nfft, extended, i);
    return t + dsp_ofdm_cp_len(mu, nfft, extended, l) - cp_advance;
}

#define GEN_CP(NAME, NAME_IP, T)                                                   \
void NAME(const T *sym, unsigned nfft, unsigned ncp, T *out)                       \
{                                                                                  \
    ofdm_copy((uint8_t *)out, (const uint8_t *)(sym + nfft - ncp), ncp * sizeof(T)); \
    ofdm_copy((uint8_t *)(out + ncp), (const uint8_t *)sym, nfft * sizeof(T));     \
}                                                                                  \
void NAME_IP(T *buf, unsigned nfft, unsigned ncp)                                  \
{                                                                                  \
    /* buf + ncp holds the symbol; source and destination do not overlap */      \
    ofdm_copy((uint8_t *)buf, (const uint8_t *)(buf + nfft), ncp * sizeof(T));    \
}
GEN_CP(dsp_ofdm_cp_insert_cf32, dsp_ofdm_cp_insert_inplace_cf32, dsp_cf32_t)
GEN_CP(dsp_ofdm_cp_insert_cs16, dsp_ofdm_cp_insert_inplace_cs16, dsp_cs16_t)

/* ---- upconversion phase (38.211 5.4) -------------------------------------- */
/* Symbol l of a subframe starts its useful part at
 * n = sum_{i<l}(N_u + N_CP,i) + N_CP,l in units of T_c = 1/(480000*4096) s;
 * the phase f0 * n * T_c is evaluated exactly in integers (f0 in Hz). */
dsp_cf32_t dsp_ofdm_phase_comp(uint64_t f0_hz, unsigned mu, int extended, unsigned l, int rx)
{
    const uint64_t kappa = 64, tc_per_s = 480000ull * 4096ull;
    uint64_t nu = (2048 * kappa) >> mu, n = 0;
    for (unsigned i = 0; i <= l; i++) {
        uint64_t cp = extended ? (512 * kappa) >> mu
                               : ((144 * kappa) >> mu) + ((i % (7u << mu)) == 0 ? 16 * kappa : 0);
        n += cp + (i < l ? nu : 0);
    }
    /* cycles = f0 * n / tc_per_s, fractional part exactly */
    unsigned __int128 p = (unsigned __int128)f0_hz * n;
    uint64_t rem = (uint64_t)(p % tc_per_s);
    double a = 2.0 * 3.14159265358979323846 * (double)rem / (double)tc_per_s;
    dsp_cf32_t c;
    c.re = (float)cos(a);
    c.im = (float)(rx ? sin(a) : -sin(a));   /* TX e^{-j..}, RX e^{+j..} */
    return c;
}

/* ---- grid <-> FFT bins ---------------------------------------------------- */
/* y[i] = w * x[i] */
static void cmul_cf32(const dsp_cf32_t *x, dsp_cf32_t w, dsp_cf32_t *y, size_t n)
{
    if (w.re == 1.0f && w.im == 0.0f) { memmove(y, x, n * sizeof *y); return; }
    size_t i = 0;
#if OFDM_NEON
    /* w x = a x + B rev64(x), B = (-b, b, -b, b): the sign sits in the
     * weight vector, two FP ops per vector; 8 samples per step so that the
     * in-order A55 has independent work behind each 4-cycle FMUL. */
    const float32x4_t a = vdupq_n_f32(w.re);
    const float bb_[4] = {-w.im, w.im, -w.im, w.im};
    const float32x4_t bv = vld1q_f32(bb_);
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32((const float *)(x + i)), x1 = vld1q_f32((const float *)(x + i + 2));
        float32x4_t x2 = vld1q_f32((const float *)(x + i + 4)), x3 = vld1q_f32((const float *)(x + i + 6));
        float32x4_t r0 = vrev64q_f32(x0), r1 = vrev64q_f32(x1), r2 = vrev64q_f32(x2), r3 = vrev64q_f32(x3);
        float32x4_t y0 = vmulq_f32(x0, a), y1 = vmulq_f32(x1, a), y2 = vmulq_f32(x2, a), y3 = vmulq_f32(x3, a);
        y0 = vfmaq_f32(y0, r0, bv); y1 = vfmaq_f32(y1, r1, bv);
        y2 = vfmaq_f32(y2, r2, bv); y3 = vfmaq_f32(y3, r3, bv);
        vst1q_f32((float *)(y + i), y0); vst1q_f32((float *)(y + i + 2), y1);
        vst1q_f32((float *)(y + i + 4), y2); vst1q_f32((float *)(y + i + 6), y3);
    }
#endif
    for (; i < n; i++) {
        dsp_cf32_t v = x[i];
        y[i].re = v.re * w.re - v.im * w.im;
        y[i].im = v.im * w.re + v.re * w.im;
    }
}

/* Q15: (x * w) with rounding, SQRDMULH/SQRDMLAH semantics (identical in
 * the scalar build). */
static inline int16_t q15_rdmlah(int16_t acc, int16_t a, int16_t b)
{
    int64_t v = ((int64_t)acc << 16) + 2 * (int64_t)a * b + (1 << 15);
    v >>= 16;
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

static void cmul_cs16(const dsp_cs16_t *x, dsp_cs16_t w, dsp_cs16_t *y, size_t n)
{
    if (w.re == 32767 && w.im == 0) { memmove(y, x, n * sizeof *y); return; }
    size_t i = 0;
#if OFDM_NEON
    static const uint16_t ev_[8] = {0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0};
    const uint16x8_t ev = vld1q_u16(ev_);
    const int16x8_t a = vdupq_n_s16(w.re), b = vdupq_n_s16(w.im);
    for (; i + 4 <= n; i += 4) {
        int16x8_t v = vld1q_s16((const int16_t *)(x + i));
        int16x8_t r = vrev32q_s16(v);
        int16x8_t s = vbslq_s16(ev, vqnegq_s16(r), r);
        int16x8_t t = vqrdmlahq_s16(vdupq_n_s16(0), v, a);
        vst1q_s16((int16_t *)(y + i), vqrdmlahq_s16(t, s, b));
    }
#endif
    for (; i < n; i++) {
        dsp_cs16_t v = x[i];
        int16_t ni = v.im == INT16_MIN ? INT16_MAX : (int16_t)-v.im;
        y[i].re = q15_rdmlah(q15_rdmlah(0, v.re, w.re), ni, w.im);
        y[i].im = q15_rdmlah(q15_rdmlah(0, v.im, w.re), v.re, w.im);
    }
}

/* Grid subcarrier k (0 .. n_sc-1, lowest first) sits at frequency
 * (k + k_shift - n_sc/2) * delta_f (38.211 5.3.1 with k_shift = k0^mu); LTE
 * (36.211 6.12) skips DC: k < n_sc/2 at -(n_sc/2 - k), k >= n_sc/2 at
 * k - n_sc/2 + 1. Bins: the frequency index mod nfft. Two contiguous
 * pieces, one on each side of DC. */
static void pieces(unsigned n_sc, unsigned nfft, int k_shift, int lte_dc,
                   unsigned *k_split, unsigned *bin_lo, unsigned *bin_hi)
{
    int f0 = k_shift - (int)(n_sc / 2);          /* frequency of k = 0 */
    /* k_split: first k with frequency >= 0 (bins 0..) */
    int ks = -f0;
    if (ks < 0) ks = 0;
    if (ks > (int)n_sc) ks = (int)n_sc;
    *k_split = (unsigned)ks;
    *bin_lo = (unsigned)(((f0 % (int)nfft) + (int)nfft) % (int)nfft);   /* bin of k = 0 */
    *bin_hi = (unsigned)(f0 + ks) + (lte_dc ? 1u : 0u);                  /* bin of k = k_split */
}

#define GEN_GRID(T, CMUL)                                                           \
void dsp_ofdm_grid_to_fft_##T(const dsp_##T##_t *grid, unsigned n_sc, unsigned nfft,  \
                              int k_shift, int lte_dc, dsp_##T##_t w, dsp_##T##_t *fft) \
{                                                                                   \
    unsigned ks, blo, bhi;                                                          \
    pieces(n_sc, nfft, k_shift, lte_dc, &ks, &blo, &bhi);                           \
    memset(fft, 0, nfft * sizeof *fft);                                             \
    if (ks) CMUL(grid, w, fft + blo, ks);                                           \
    if (ks < n_sc) CMUL(grid + ks, w, fft + bhi, n_sc - ks);                        \
}                                                                                   \
void dsp_ofdm_fft_to_grid_##T(const dsp_##T##_t *fft, unsigned n_sc, unsigned nfft,   \
                              int k_shift, int lte_dc, dsp_##T##_t w, dsp_##T##_t *grid) \
{                                                                                   \
    unsigned ks, blo, bhi;                                                          \
    pieces(n_sc, nfft, k_shift, lte_dc, &ks, &blo, &bhi);                           \
    if (ks) CMUL(fft + blo, w, grid, ks);                                           \
    if (ks < n_sc) CMUL(fft + bhi, w, grid + ks, n_sc - ks);                        \
}
GEN_GRID(cf32, cmul_cf32)
GEN_GRID(cs16, cmul_cs16)
