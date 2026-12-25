/* Descriptors, mapping, hard decisions, EVM and the public demapper entry
 * points. */
#include <math.h>
#include <string.h>
#include "modem_internal.h"

#ifdef DSP_MODEM_NEON
#include <arm_neon.h>
#endif

/* ---------------------------------------------------------------- descriptors */

const dsp_mod_t *dsp_mod_nr(enum dsp_mod_scheme s)
{
    if ((unsigned)s > DSP_MOD_PI2_BPSK_ODD)
        return NULL;
    return &dsp_nr_mods[s];
}

const dsp_mod_t *dsp_mod_lte(enum dsp_mod_scheme s)
{
    if (s == DSP_MOD_PI2_BPSK || s == DSP_MOD_PI2_BPSK_ODD)
        return NULL;
    return dsp_mod_nr(s);
}

const dsp_mod_t *dsp_mod_dvb(int frame, const char *modcod)
{
    if (!modcod || frame < 0 || frame > 2)
        return NULL;
    if (!strncmp(modcod, "pi/2 BPSK ", 10) || !strncmp(modcod, "BPSK ", 5) ||
        !strncmp(modcod, "BPSK-S ", 7) || !strcmp(modcod, "pi/2 BPSK"))
        return &dsp_nr_mods[DSP_MOD_PI2_BPSK];
    if (!strncmp(modcod, "QPSK ", 5) || !strcmp(modcod, "QPSK"))
        return &dsp_nr_mods[DSP_MOD_QPSK];
    if (frame == 2)
        return NULL;   /* medium FECFRAMEs carry BPSK and QPSK only */
    if (!strncmp(modcod, "8PSK ", 5) || !strcmp(modcod, "8PSK"))
        modcod = "8PSK";
    for (int i = 0; i < dsp_dvb_nmods; i++)
        if ((dsp_dvb_mods[i].frames >> frame & 1) && !strcmp(dsp_dvb_mods[i].name, modcod))
            return &dsp_dvb_mods[i];
    return NULL;
}

int dsp_mod_bits(const dsp_mod_t *m) { return m->bits; }
const char *dsp_mod_name(const dsp_mod_t *m) { return m->name; }
const dsp_cf32_t *dsp_mod_points(const dsp_mod_t *m) { return (const dsp_cf32_t *)m->pts; }

/* ---------------------------------------------------------------- mapping */

/* Label of symbol k from one-bit-per-byte input. */
static inline unsigned label_unpacked(const uint8_t *b, int q)
{
    unsigned l = 0;
    for (int i = 0; i < q; i++)
        l = 2 * l + b[i];
    return l;
}

/* pi/2-BPSK: odd symbols (relative to the first one of an even start)
 * are rotated by j. Point tables hold the even-index points. */
static inline int pi2_odd(const struct dsp_mod *m, size_t k)
{
    return (int)((k + (m->kind == MODK_PI2BPSK_ODD)) & 1);
}

#ifdef DSP_MODEM_NEON
/* Packed QPSK / 16QAM / 256QAM (bytes hold whole symbols): see map_neon.c. */
int dsp_map_packed_neon_cs16(const struct dsp_mod *m, const uint8_t *bits, size_t nsym, dsp_cs16_t *x);
int dsp_map_packed_neon_cf32(const struct dsp_mod *m, const uint8_t *bits, size_t nsym, dsp_cf32_t *x);
#endif

#define MAP_BODY(T, PTS, ROT)                                                         \
    const T *p = (const T *)m->PTS;                                                   \
    const int q = m->bits;                                                            \
    if (m->kind == MODK_PI2BPSK || m->kind == MODK_PI2BPSK_ODD) {                     \
        for (size_t k = 0; k < nsym; k++) {                                           \
            T v = p[GETBITS(k, 1)];                                                   \
            if (pi2_odd(m, k)) ROT;                                                   \
            x[k] = v;                                                                 \
        }                                                                             \
        return;                                                                       \
    }                                                                                 \
    for (size_t k = 0; k < nsym; k++)                                                 \
        x[k] = p[GETBITS(k, q)];

void dsp_mod_map_cf32(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cf32_t *x)
{
#define GETBITS(k, q) label_unpacked(bits + (k) * (q), q)
    MAP_BODY(dsp_cf32_t, pts, (v = (dsp_cf32_t){-v.im, v.re}))
#undef GETBITS
}

void dsp_mod_map_cs16(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cs16_t *x)
{
#define GETBITS(k, q) label_unpacked(bits + (k) * (q), q)
    MAP_BODY(dsp_cs16_t, pts16, (v = (dsp_cs16_t){(int16_t)-v.im, v.re}))
#undef GETBITS
}

/* q bits starting at bit position pos of a packed MSB-first stream. */
static inline unsigned label_packed(const uint8_t *b, size_t pos, int q)
{
    size_t i = pos >> 3;
    unsigned w = (unsigned)b[i] << 16;
    if ((pos & 7) + q > 8)
        w |= (unsigned)b[i + 1] << 8;
    if ((pos & 7) + q > 16)
        w |= b[i + 2];
    return (w >> (24 - (pos & 7) - q)) & ((1u << q) - 1);
}

void dsp_mod_map_packed_cf32(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cf32_t *x)
{
#ifdef DSP_MODEM_NEON
    if (dsp_map_packed_neon_cf32(m, bits, nsym, x))
        return;
#endif
#define GETBITS(k, q) label_packed(bits, (k) * (q), q)
    MAP_BODY(dsp_cf32_t, pts, (v = (dsp_cf32_t){-v.im, v.re}))
#undef GETBITS
}

void dsp_mod_map_packed_cs16(const dsp_mod_t *m, const uint8_t *bits, size_t nsym, dsp_cs16_t *x)
{
#ifdef DSP_MODEM_NEON
    if (dsp_map_packed_neon_cs16(m, bits, nsym, x))
        return;
#endif
#define GETBITS(k, q) label_packed(bits, (k) * (q), q)
    MAP_BODY(dsp_cs16_t, pts16, (v = (dsp_cs16_t){(int16_t)-v.im, v.re}))
#undef GETBITS
}

/* ---------------------------------------------------------------- soft demapping */

void dsp_demod_llr_cf32_i8(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym, float n0,
                           const float *sinr, int8_t *llr)
{
    if (m->kind == MODK_APSK)
        dsp_apsk_llr_cf32(m, x, nsym, n0, sinr, llr, 0);
    else
        dsp_qam_llr_cf32(m, x, nsym, n0, sinr, llr, 0);
}

void dsp_demod_llr_cf32_i16(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym, float n0,
                            const float *sinr, int16_t *llr)
{
    if (m->kind == MODK_APSK)
        dsp_apsk_llr_cf32(m, x, nsym, n0, sinr, llr, 1);
    else
        dsp_qam_llr_cf32(m, x, nsym, n0, sinr, llr, 1);
}

void dsp_demod_llr_cs16_i8(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym, float n0,
                           const float *sinr, int8_t *llr)
{
    if (m->kind == MODK_APSK)
        dsp_apsk_llr_cs16(m, x, nsym, n0, sinr, llr, 0);
    else
        dsp_qam_llr_cs16(m, x, nsym, n0, sinr, llr, 0);
}

void dsp_demod_llr_cs16_i16(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym, float n0,
                            const float *sinr, int16_t *llr)
{
    if (m->kind == MODK_APSK)
        dsp_apsk_llr_cs16(m, x, nsym, n0, sinr, llr, 1);
    else
        dsp_qam_llr_cs16(m, x, nsym, n0, sinr, llr, 1);
}

/* Negate llr[k] where bit k of the packed sequence c is 1. */
static void descramble(int8_t *llr, const uint8_t *c, size_t n)
{
    size_t k = 0;
#ifdef DSP_MODEM_NEON
    const uint8x16_t bitsel = vreinterpretq_u8_u64(vdupq_n_u64(0x0102040810204080ull));
    const uint8x16_t idx = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    for (; k + 16 <= n; k += 16) {
        uint8x8_t cb = vreinterpret_u8_u16(vld1_dup_u16((const uint16_t *)(c + k / 8)));
        uint8x16_t msk = vtstq_u8(vqtbl1q_u8(vcombine_u8(cb, cb), idx), bitsel);
        int8x16_t v = vld1q_s8(llr + k);
        int8x16_t s = vreinterpretq_s8_u8(msk);
        vst1q_s8(llr + k, vsubq_s8(veorq_s8(v, s), s));
    }
#endif
    for (; k < n; k++)
        if (c[k >> 3] >> (7 - (k & 7)) & 1)
            llr[k] = (int8_t)-llr[k];
}

#define DESCR_CHUNK 256   /* symbols per pass: LLRs stay in L1 between the two passes */

void dsp_demod_llr_cs16_i8_descr(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym, float n0,
                                 const float *sinr, const uint8_t *c, int8_t *llr)
{
    const size_t q = m->bits;
    for (size_t k = 0; k < nsym; k += DESCR_CHUNK) {
        size_t n = nsym - k < DESCR_CHUNK ? nsym - k : DESCR_CHUNK;
        dsp_demod_llr_cs16_i8(m, x + k, n, n0, sinr ? sinr + k : NULL, llr + k * q);
        descramble(llr + k * q, c + k * q / 8, n * q);   /* DESCR_CHUNK * q is a multiple of 8 */
    }
}

void dsp_demod_llr_cf32_i8_descr(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym, float n0,
                                 const float *sinr, const uint8_t *c, int8_t *llr)
{
    const size_t q = m->bits;
    for (size_t k = 0; k < nsym; k += DESCR_CHUNK) {
        size_t n = nsym - k < DESCR_CHUNK ? nsym - k : DESCR_CHUNK;
        dsp_demod_llr_cf32_i8(m, x + k, n, n0, sinr ? sinr + k : NULL, llr + k * q);
        descramble(llr + k * q, c + k * q / 8, n * q);
    }
}

/* ---------------------------------------------------------------- hard decisions, EVM */

/* Nearest point, float. QAM: per-dimension slicing; others: search over
 * the constellation. Returns the label; *e2 = squared error. */
static unsigned nearest(const struct dsp_mod *m, float re, float im, size_t k, float *e2)
{
    if (m->kind == MODK_QAM) {
        const int mm = m->m, L = 1 << mm;
        const float d = dsp_qam_d[mm];
        int li = (int)floorf(re / (2 * d)) + L / 2, lq = (int)floorf(im / (2 * d)) + L / 2;
        li = li < 0 ? 0 : li >= L ? L - 1 : li;
        lq = lq < 0 ? 0 : lq >= L ? L - 1 : lq;
        float xi = (2 * li - L + 1) * d, xq = (2 * lq - L + 1) * d;
        *e2 = (re - xi) * (re - xi) + (im - xq) * (im - xq);
        /* label of the nearest point: slice its plane variables (sign,
         * then the folded magnitude halves, as in the soft demapper) */
        unsigned lab = 0;
        float zi = xi, zq = xq;
        for (int b = 0; b < mm; b++) {
            unsigned bi, bq;
            if (b == 0) {
                bi = zi < 0;
                bq = zq < 0;
                zi = fabsf(zi) - (float)(L / 2) * d;
                zq = fabsf(zq) - (float)(L / 2) * d;
            } else {
                bi = zi > 0;
                bq = zq > 0;
                zi = fabsf(zi) - (float)(L >> (b + 1)) * d;
                zq = fabsf(zq) - (float)(L >> (b + 1)) * d;
            }
            lab = lab << 2 | bi << 1 | bq;
        }
        return lab;
    }
    const float *p = m->pts;
    const int M = 1 << m->bits;
    int odd = (m->kind == MODK_PI2BPSK || m->kind == MODK_PI2BPSK_ODD) && pi2_odd(m, k);
    if (odd) {   /* rotate x back by -j */
        float t = re;
        re = im;
        im = -t;
    }
    unsigned best = 0;
    float bd = INFINITY;
    for (int i = 0; i < M; i++) {
        float dr = re - p[2 * i], di = im - p[2 * i + 1];
        float dd = dr * dr + di * di;
        if (dd < bd) {
            bd = dd;
            best = (unsigned)i;
        }
    }
    *e2 = bd;
    return best;
}

void dsp_demod_hard_cf32(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym, uint8_t *bits)
{
    const int q = m->bits;
    for (size_t k = 0; k < nsym; k++) {
        float e2;
        unsigned l = nearest(m, x[k].re, x[k].im, k, &e2);
        for (int i = 0; i < q; i++)
            bits[k * q + i] = (uint8_t)(l >> (q - 1 - i) & 1);
    }
}

void dsp_demod_hard_cs16(const dsp_mod_t *m, const dsp_cs16_t *x, size_t nsym, uint8_t *bits)
{
    const int q = m->bits;
    const float s = 1.0f / DSP_CS16_ONE;
    for (size_t k = 0; k < nsym; k++) {
        float e2;
        unsigned l = nearest(m, x[k].re * s, x[k].im * s, k, &e2);
        for (int i = 0; i < q; i++)
            bits[k * q + i] = (uint8_t)(l >> (q - 1 - i) & 1);
    }
}

float dsp_demod_evm_cf32(const dsp_mod_t *m, const dsp_cf32_t *x, size_t nsym)
{
    double acc = 0;
    for (size_t k = 0; k < nsym; k++) {
        float e2;
        nearest(m, x[k].re, x[k].im, k, &e2);
        acc += e2;
    }
    return nsym ? (float)(acc / (double)nsym) : 0.0f;
}
