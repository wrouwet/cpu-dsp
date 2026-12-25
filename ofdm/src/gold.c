/* Gold sequence c(n) (TS 38.211 5.2.1) and fused scrambling.
 *
 * Generator. Both m-sequences are kept as a 512-bit window x(P..P+511) of
 * LSB-first bits. Powers of the characteristic polynomials give
 * recurrences whose taps all lie far back:
 *
 *   p1 = D^31 + D^3 + 1               p1^16 = D^496 + D^48 + 1
 *   p2 = D^31 + D^3 + D^2 + D + 1     p2^16 = D^496 + D^48 + D^32 + D^16 + 1
 *
 * so x1(m) = x1(m-448) ^ x1(m-496) and x2(m) = x2(m-448) ^ x2(m-464) ^
 * x2(m-480) ^ x2(m-496). All lags are whole bytes and exceed 384, so a new
 * 128-bit block is a few byte extracts (EXT) of the two oldest blocks of
 * the window, and four consecutive blocks are independent: per 128 output
 * bits 2+4 EXT and 1+3+1 EOR = 11 NEON instructions with no dependency on
 * the previous block (the in-order Cortex-A55 is not latency-bound), 0.086
 * cycles per bit at one NEON instruction per cycle.
 * The scalar path uses p^4 (lags 112..124) on 64-bit words: EXTR + EOR.
 *
 * Start. The window at n = 1600 comes from tables (x1 is constant, x2 is
 * linear in c_init: 8 nibble lookups for 128 bits, extended by the
 * recurrence). An offset s is reached by a(D) = D^s mod p(D)
 * (square-and-multiply on 31-bit polynomials, the matrix jump in
 * polynomial form): x(1600+s+i) = sum_k a_k x(1600+k+i). Short offsets
 * are skipped by running the generator, which is cheaper below 4096 bits.
 */
#include <string.h>
#include "internal.h"

#define M31 0x7fffffffull
#define WIN 8                                     /* window words */

static inline uint64_t extr(uint64_t hi, uint64_t lo, unsigned s)
{
    return (lo >> s) | (hi << (64 - s));          /* s in 1..63 */
}
static inline uint64_t next1(uint64_t lo, uint64_t hi)   /* lags 112, 124 */
{
    return extr(hi, lo, 16) ^ extr(hi, lo, 4);
}
static inline uint64_t next2(uint64_t lo, uint64_t hi)   /* lags 112..124 */
{
    return (extr(hi, lo, 16) ^ extr(hi, lo, 12)) ^ (extr(hi, lo, 8) ^ extr(hi, lo, 4));
}

/* Scalar generation of n words; the window advances by n words. */
static void gen_scalar(dsp_seq_gold_state *g, uint64_t *out, size_t n)
{
    uint64_t a1[WIN], a2[WIN];
    memcpy(a1, g->x1, sizeof a1); memcpy(a2, g->x2, sizeof a2);
    for (size_t i = 0; i < n; i++) {
        unsigned j = (unsigned)i & (WIN - 1);
        out[i] = a1[j] ^ a2[j];
        a1[j] = next1(a1[(j + 6) & 7], a1[(j + 7) & 7]);
        a2[j] = next2(a2[(j + 6) & 7], a2[(j + 7) & 7]);
    }
    unsigned r = (unsigned)n & (WIN - 1);
    for (unsigned k = 0; k < WIN; k++) {
        g->x1[k] = a1[(k + r) & 7];
        g->x2[k] = a2[(k + r) & 7];
    }
}
static inline uint64_t step64(dsp_seq_gold_state *g)
{
    uint64_t c;
    gen_scalar(g, &c, 1);
    return c;
}

/* From x(P..P+127) in w[0..1], fill w[2..WIN-1]. */
static void extend(uint64_t *w, int p2)
{
    for (int k = 2; k < WIN; k++) w[k] = p2 ? next2(w[k - 2], w[k - 1]) : next1(w[k - 2], w[k - 1]);
}

/* ---- polynomial jump ------------------------------------------------- */
static inline uint64_t spread(uint64_t v)       /* bit i -> bit 2i, i < 32 */
{
    v = (v | (v << 16)) & 0x0000ffff0000ffffull;
    v = (v | (v << 8)) & 0x00ff00ff00ff00ffull;
    v = (v | (v << 4)) & 0x0f0f0f0f0f0f0f0full;
    v = (v | (v << 2)) & 0x3333333333333333ull;
    v = (v | (v << 1)) & 0x5555555555555555ull;
    return v;
}
/* Reduce modulo D^31 + T(D). */
static inline uint64_t reduce(uint64_t v, int p2)
{
    while (v >> 31) {
        uint64_t h = v >> 31;
        v = (v & M31) ^ h ^ (h << 3);
        if (p2) v ^= (h << 1) ^ (h << 2);
    }
    return v;
}
static uint64_t powmod(uint64_t s, int p2)      /* D^s mod p */
{
    uint64_t r = 1;
    int top = 63 - __builtin_clzll(s);
    for (int b = top; b >= 0; b--) {
        r = reduce(spread(r), p2);
        if ((s >> b) & 1) r = reduce(r << 1, p2);
    }
    return r;
}
/* w (window at position P) -> window at P + s, a = D^s mod p. */
static void jump(uint64_t *w, uint64_t a, int p2)
{
    uint64_t lo = 0, hi = 0;
    while (a) {
        unsigned k = (unsigned)__builtin_ctzll(a);
        a &= a - 1;
        if (k == 0) { lo ^= w[0]; hi ^= w[1]; }
        else { lo ^= extr(w[1], w[0], k); hi ^= extr(w[2], w[1], k); }
    }
    w[0] = lo; w[1] = hi;
    extend(w, p2);
}

#define SKIP_LIMIT 4096

void dsp_seq_gold_init(dsp_seq_gold_state *g, uint32_t c_init, uint64_t offset)
{
    uint64_t lo = 0, hi = 0;
    c_init &= 0x7fffffffu;
    for (int j = 0; j < 8; j++) {
        unsigned v = (c_init >> (4 * j)) & 15;
        lo ^= ofdm_gold_x2_1600[j][v][0];
        hi ^= ofdm_gold_x2_1600[j][v][1];
    }
    g->x2[0] = lo; g->x2[1] = hi;
    extend(g->x2, 1);
    memcpy(g->x1, ofdm_gold_x1_1600, sizeof g->x1);
    if (offset == 0) return;
    if (offset < SKIP_LIMIT) {
        uint64_t tmp[64];
        for (uint64_t q = offset >> 6; q; ) {
            size_t k = q > 64 ? 64 : (size_t)q;
            dsp_seq_gold_next(g, tmp, k);
            q -= k;
        }
        unsigned r = offset & 63;
        if (r) {
            dsp_seq_gold_state t = *g;
            (void)step64(&t);                 /* t.x[WIN-1] = the word after the window */
            for (int i = 0; i < WIN - 1; i++) {
                g->x1[i] = extr(g->x1[i + 1], g->x1[i], r);
                g->x2[i] = extr(g->x2[i + 1], g->x2[i], r);
            }
            g->x1[WIN - 1] = extr(t.x1[WIN - 1], g->x1[WIN - 1], r);
            g->x2[WIN - 1] = extr(t.x2[WIN - 1], g->x2[WIN - 1], r);
        }
        return;
    }
    jump(g->x1, powmod(offset, 0), 0);
    jump(g->x2, powmod(offset, 1), 1);
}

#if OFDM_NEON
/* One 128-bit block: c = x1 ^ x2 of the oldest window block (a); the new
 * block x(P+512..) is computed from (a, b) and overwrites a. Callers
 * rotate the roles of the four window registers. */
#define GOLD128(c, a1, b1, a2, b2) do {                                       \
    c = veorq_u8(a1, a2);                                                     \
    uint8x16_t t1_ = veorq_u8(vextq_u8(a1, b1, 8), vextq_u8(a1, b1, 2));      \
    uint8x16_t t2_ = veorq_u8(vextq_u8(a2, b2, 8), vextq_u8(a2, b2, 6));      \
    uint8x16_t t3_ = veorq_u8(vextq_u8(a2, b2, 4), vextq_u8(a2, b2, 2));      \
    a1 = t1_; a2 = veorq_u8(t2_, t3_);                                        \
} while (0)

#define GOLD_LOAD(g)                                                          \
    uint8x16_t A1 = vld1q_u8((const uint8_t *)&(g)->x1[0]);                   \
    uint8x16_t B1 = vld1q_u8((const uint8_t *)&(g)->x1[2]);                   \
    uint8x16_t C1 = vld1q_u8((const uint8_t *)&(g)->x1[4]);                   \
    uint8x16_t D1 = vld1q_u8((const uint8_t *)&(g)->x1[6]);                   \
    uint8x16_t A2 = vld1q_u8((const uint8_t *)&(g)->x2[0]);                   \
    uint8x16_t B2 = vld1q_u8((const uint8_t *)&(g)->x2[2]);                   \
    uint8x16_t C2 = vld1q_u8((const uint8_t *)&(g)->x2[4]);                   \
    uint8x16_t D2 = vld1q_u8((const uint8_t *)&(g)->x2[6])
#define GOLD_ST4(g, p, q, r, s, P, Q, R, S) do {                              \
    vst1q_u8((uint8_t *)&(g)->x1[0], p); vst1q_u8((uint8_t *)&(g)->x1[2], q); \
    vst1q_u8((uint8_t *)&(g)->x1[4], r); vst1q_u8((uint8_t *)&(g)->x1[6], s); \
    vst1q_u8((uint8_t *)&(g)->x2[0], P); vst1q_u8((uint8_t *)&(g)->x2[2], Q); \
    vst1q_u8((uint8_t *)&(g)->x2[4], R); vst1q_u8((uint8_t *)&(g)->x2[6], S); \
} while (0)

/* Loop over nb 128-bit blocks; the body sees the block in 'c', index 'i'. */
#define GOLD_LOOP(g, nb, ...) do {                                            \
    GOLD_LOAD(g);                                                             \
    size_t i_ = 0, nb_ = (nb);                                                \
    for (; i_ + 4 <= nb_; i_ += 4) {                                          \
        uint8x16_t c; size_t i = i_;                                          \
        GOLD128(c, A1, B1, A2, B2); { __VA_ARGS__ }                           \
        i = i_ + 1; GOLD128(c, B1, C1, B2, C2); { __VA_ARGS__ }               \
        i = i_ + 2; GOLD128(c, C1, D1, C2, D2); { __VA_ARGS__ }               \
        i = i_ + 3; GOLD128(c, D1, A1, D2, A2); { __VA_ARGS__ }               \
    }                                                                         \
    size_t r_ = nb_ - i_;                                                     \
    if (r_ >= 1) { uint8x16_t c; size_t i = i_; GOLD128(c, A1, B1, A2, B2); { __VA_ARGS__ } } \
    if (r_ >= 2) { uint8x16_t c; size_t i = i_ + 1; GOLD128(c, B1, C1, B2, C2); { __VA_ARGS__ } } \
    if (r_ >= 3) { uint8x16_t c; size_t i = i_ + 2; GOLD128(c, C1, D1, C2, D2); { __VA_ARGS__ } } \
    switch (r_) {                                                             \
    case 0: GOLD_ST4(g, A1, B1, C1, D1, A2, B2, C2, D2); break;               \
    case 1: GOLD_ST4(g, B1, C1, D1, A1, B2, C2, D2, A2); break;               \
    case 2: GOLD_ST4(g, C1, D1, A1, B1, C2, D2, A2, B2); break;               \
    default: GOLD_ST4(g, D1, A1, B1, C1, D2, A2, B2, C2); break;              \
    }                                                                         \
} while (0)
#endif

#if OFDM_NEON
/* Cortex-A55 assembly (gold_a55.S, generated by tools/gen_gold_a55.py):
 * whole iterations of four 128-bit blocks on the generator window. */
typedef void gold_a55_fn(uint64_t *st, const uint8_t *in, uint8_t *out, long n4);
gold_a55_fn ofdm_gold_words_a55, ofdm_gold_packed_a55, ofdm_gold_mask_a55, ofdm_gold_bits_a55,
            ofdm_gold_pm1_a55, ofdm_gold_scr_a55, ofdm_gold_llr_a55;
/* On A55 cores, run the first 4*floor(nb/4) blocks in the assembly and
 * return how many blocks it did (the C loop continues from there). */
static inline size_t a55_run(gold_a55_fn *fn, dsp_seq_gold_state *g, const void *in, void *out,
                             size_t nb)
{
    if (nb < 4 || ofdm_tune() != OFDM_TUNE_A55) return 0;
    long n4 = (long)(nb >> 2);
    fn(&g->x1[0], (const uint8_t *)in, (uint8_t *)out, n4);
    return (size_t)n4 << 2;
}
#endif

void dsp_seq_gold_next(dsp_seq_gold_state *g, uint64_t *w, size_t n_words)
{
    size_t i = 0;
#if OFDM_NEON
    size_t nb = n_words >> 1;
    size_t d4 = a55_run(ofdm_gold_words_a55, g, NULL, w, nb);
    uint64_t *wb = w + 2 * d4;
    GOLD_LOOP(g, nb - d4, { vst1q_u8((uint8_t *)(wb + 2 * i), c); });
    i = 2 * nb;
#endif
    if (i < n_words) gen_scalar(g, w + i, n_words - i);
}

void dsp_seq_gold_words(uint32_t c_init, uint64_t offset, uint64_t *w, size_t n_words)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    dsp_seq_gold_next(&g, w, n_words);
}

/* Tail: the remaining n < 128 bits as two words. */
static inline void tail_words(dsp_seq_gold_state *g, uint64_t t[2])
{
    gen_scalar(g, t, 2);
}
#define BIT(t, k) ((unsigned)((t)[(k) >> 6] >> ((k) & 63)) & 1u)

static inline uint8_t rbit8(uint8_t b)
{
    b = (uint8_t)((b & 0xf0) >> 4 | (b & 0x0f) << 4);
    b = (uint8_t)((b & 0xcc) >> 2 | (b & 0x33) << 2);
    b = (uint8_t)((b & 0xaa) >> 1 | (b & 0x55) << 1);
    return b;
}

void dsp_seq_gold_packed(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t nb = n >> 7, done = 0;
#if OFDM_NEON
    size_t d4 = a55_run(ofdm_gold_packed_a55, &g, NULL, out, nb);
    uint8_t *ob = out + 16 * d4;
    GOLD_LOOP(&g, nb - d4, { vst1q_u8(ob + 16 * i, vrbitq_u8(c)); });
    done = nb << 7;
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        for (int b = 0; b < 8; b++) out[8 * i + b] = rbit8((uint8_t)(c >> (8 * b)));
    }
    done = nb << 7;
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        size_t nbytes = (n - done + 7) >> 3;
        for (size_t b = 0; b < nbytes; b++) {
            uint8_t v = rbit8((uint8_t)(t[b >> 3] >> (8 * (b & 7))));
            size_t valid = n - done - 8 * b;
            if (valid < 8) v &= (uint8_t)(0xff00u >> valid);
            out[(done >> 3) + b] = v;
        }
    }
}

#if OFDM_NEON
/* Expansion of a 128-bit block: byte-replicate two source bytes per output
 * vector (TBL) and test one bit per lane (CMTST): 0x00 / 0xFF masks. */
#define EXPAND_SETUP                                                          \
    static const uint8_t sel_[16] = {1, 2, 4, 8, 16, 32, 64, 128,             \
                                     1, 2, 4, 8, 16, 32, 64, 128};            \
    const uint8x16_t sel = vld1q_u8(sel_);                                    \
    uint8x16_t idx[8];                                                        \
    for (int j_ = 0; j_ < 8; j_++)                                            \
        idx[j_] = vcombine_u8(vdup_n_u8((uint8_t)(2 * j_)), vdup_n_u8((uint8_t)(2 * j_ + 1)))
#define MASK16(c, j) vtstq_u8(vqtbl1q_u8(c, idx[j]), sel)
#endif

/* kind: 0 bits, 1 mask, 2 +-1 */
static void gold_expand(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n, int kind)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t nb = n >> 7, done = nb << 7;
#if OFDM_NEON
    EXPAND_SETUP;
    const uint8x16_t one = vdupq_n_u8(1);
    size_t d4 = a55_run(kind == 0 ? ofdm_gold_bits_a55 : kind == 1 ? ofdm_gold_mask_a55 : ofdm_gold_pm1_a55,
                        &g, NULL, out, nb);
    uint8_t *ob = out + 128 * d4;
    nb -= d4;
    if (kind == 0) {
        GOLD_LOOP(&g, nb, {
            uint8_t *o = ob + 128 * i;
            for (int j = 0; j < 8; j++) vst1q_u8(o + 16 * j, vandq_u8(MASK16(c, j), one));
        });
    } else if (kind == 1) {
        GOLD_LOOP(&g, nb, {
            uint8_t *o = ob + 128 * i;
            for (int j = 0; j < 8; j++) vst1q_u8(o + 16 * j, MASK16(c, j));
        });
    } else {
        GOLD_LOOP(&g, nb, {
            uint8_t *o = ob + 128 * i;
            for (int j = 0; j < 8; j++) vst1q_u8(o + 16 * j, vorrq_u8(MASK16(c, j), one));
        });
    }
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        uint8_t *o = out + 64 * i;
        for (int b = 0; b < 64; b++) {
            unsigned v = (unsigned)(c >> b) & 1;
            o[b] = (uint8_t)(kind == 0 ? v : kind == 1 ? 0u - v : 1u - 2u * v);
        }
    }
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        for (size_t k = 0; k < n - done; k++) {
            unsigned v = BIT(t, k);
            out[done + k] = (uint8_t)(kind == 0 ? v : kind == 1 ? 0u - v : 1u - 2u * v);
        }
    }
}

void dsp_seq_gold_bits(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n)
{ gold_expand(c_init, offset, out, n, 0); }
void dsp_seq_gold_mask(uint32_t c_init, uint64_t offset, uint8_t *out, size_t n)
{ gold_expand(c_init, offset, out, n, 1); }
void dsp_seq_gold_pm1(uint32_t c_init, uint64_t offset, int8_t *out, size_t n)
{ gold_expand(c_init, offset, (uint8_t *)out, n, 2); }

void dsp_seq_scramble_bits(uint32_t c_init, uint64_t offset, const uint8_t *in,
                           uint8_t *out, size_t n)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t nb = n >> 7, done = nb << 7;
#if OFDM_NEON
    EXPAND_SETUP;
    const uint8x16_t one = vdupq_n_u8(1);
    size_t d4 = a55_run(ofdm_gold_scr_a55, &g, in, out, nb);
    const uint8_t *ib = in + 128 * d4;
    uint8_t *ob = out + 128 * d4;
    GOLD_LOOP(&g, nb - d4, {
        const uint8_t *s = ib + 128 * i;
        uint8_t *o = ob + 128 * i;
        for (int j = 0; j < 8; j++)
            vst1q_u8(o + 16 * j, vandq_u8(veorq_u8(vld1q_u8(s + 16 * j), MASK16(c, j)), one));
    });
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        for (int b = 0; b < 64; b++)
            out[64 * i + b] = (uint8_t)(in[64 * i + b] ^ ((c >> b) & 1));
    }
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        for (size_t k = 0; k < n - done; k++) out[done + k] = (uint8_t)(in[done + k] ^ BIT(t, k));
    }
}

void dsp_seq_scramble_packed(uint32_t c_init, uint64_t offset, const uint8_t *in,
                             uint8_t *out, size_t n)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t nb = n >> 7, done = nb << 7;
#if OFDM_NEON
    GOLD_LOOP(&g, nb, {
        vst1q_u8(out + 16 * i, veorq_u8(vld1q_u8(in + 16 * i), vrbitq_u8(c)));
    });
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        for (int b = 0; b < 8; b++)
            out[8 * i + b] = (uint8_t)(in[8 * i + b] ^ rbit8((uint8_t)(c >> (8 * b))));
    }
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        size_t nbytes = (n - done + 7) >> 3;
        for (size_t b = 0; b < nbytes; b++) {
            uint8_t v = rbit8((uint8_t)(t[b >> 3] >> (8 * (b & 7))));
            size_t valid = n - done - 8 * b;
            if (valid < 8) v &= (uint8_t)(0xff00u >> valid);   /* keep the pad bits of in */
            out[(done >> 3) + b] = (uint8_t)(in[(done >> 3) + b] ^ v);
        }
    }
}

void dsp_seq_descramble_llr(uint32_t c_init, uint64_t offset, const int8_t *in,
                            int8_t *out, size_t n)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t nb = n >> 7, done = nb << 7;
#if OFDM_NEON
    EXPAND_SETUP;
    size_t d4 = a55_run(ofdm_gold_llr_a55, &g, in, out, nb);
    const int8_t *ib = in + 128 * d4;
    int8_t *ob = out + 128 * d4;
    GOLD_LOOP(&g, nb - d4, {
        const int8_t *s = ib + 128 * i;
        int8_t *o = ob + 128 * i;
        for (int j = 0; j < 8; j++) {
            int8x16_t m = vreinterpretq_s8_u8(MASK16(c, j));
            vst1q_s8(o + 16 * j, vsubq_s8(veorq_s8(vld1q_s8(s + 16 * j), m), m));
        }
    });
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        for (int b = 0; b < 64; b++) {
            int8_t m = (int8_t)(0 - (int)((c >> b) & 1));
            out[64 * i + b] = (int8_t)((in[64 * i + b] ^ m) - m);
        }
    }
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        for (size_t k = 0; k < n - done; k++) {
            int8_t m = (int8_t)(0 - (int)BIT(t, k));
            out[done + k] = (int8_t)((in[done + k] ^ m) - m);
        }
    }
}

void dsp_seq_qpsk_cf32(uint32_t c_init, uint64_t offset, float amp,
                       dsp_cf32_t *out, size_t n_sym)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t n = 2 * n_sym, nb = n >> 7, done = nb << 7;
    float *o = (float *)out;
#if OFDM_NEON
    /* float k takes bit k: 4 bits per vector, from one replicated byte. */
    static const uint32_t lo_[4] = {1, 2, 4, 8};
    const uint32x4_t sel_lo = vld1q_u32(lo_), sel_hi = vshlq_n_u32(sel_lo, 4);
    const float32x4_t pos = vdupq_n_f32(amp), neg = vdupq_n_f32(-amp);
    GOLD_LOOP(&g, nb, {
        float *p = o + 128 * i;
#define Q_(n) { uint32x4_t r = vreinterpretq_u32_u8(vdupq_laneq_u8(c, n));                 \
              vst1q_f32(p + 8 * (n), vbslq_f32(vtstq_u32(r, sel_lo), neg, pos));         \
              vst1q_f32(p + 8 * (n) + 4, vbslq_f32(vtstq_u32(r, sel_hi), neg, pos)); }
        Q_(0) Q_(1) Q_(2) Q_(3) Q_(4) Q_(5) Q_(6) Q_(7)
        Q_(8) Q_(9) Q_(10) Q_(11) Q_(12) Q_(13) Q_(14) Q_(15)
    });
#undef Q_
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        for (int b = 0; b < 64; b++) o[64 * i + b] = ((c >> b) & 1) ? -amp : amp;
    }
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        for (size_t k = 0; k < n - done; k++) o[done + k] = BIT(t, k) ? -amp : amp;
    }
}

void dsp_seq_qpsk_cs16(uint32_t c_init, uint64_t offset, int16_t amp,
                       dsp_cs16_t *out, size_t n_sym)
{
    dsp_seq_gold_state g;
    dsp_seq_gold_init(&g, c_init, offset);
    size_t n = 2 * n_sym, nb = n >> 7, done = nb << 7;
    int16_t *o = (int16_t *)out;
    int16_t namp = (int16_t)-amp;
#if OFDM_NEON
    static const uint16_t sel_[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint16x8_t sel = vld1q_u16(sel_);
    const int16x8_t pos = vdupq_n_s16(amp), neg = vdupq_n_s16(namp);
#define B_(src, n, k) vst1q_s16(p + 8 * (k), vbslq_s16(vtstq_u16(vdupq_laneq_u16(src, n), sel), neg, pos));
    GOLD_LOOP(&g, nb, {
        int16_t *p = o + 128 * i;
        uint8x16_t z = vzip1q_u8(c, c), y = vzip2q_u8(c, c);   /* bytes doubled */
        uint16x8_t zl = vreinterpretq_u16_u8(z), zh = vreinterpretq_u16_u8(y);
        B_(zl, 0, 0) B_(zl, 1, 1) B_(zl, 2, 2) B_(zl, 3, 3)
        B_(zl, 4, 4) B_(zl, 5, 5) B_(zl, 6, 6) B_(zl, 7, 7)
        B_(zh, 0, 8) B_(zh, 1, 9) B_(zh, 2, 10) B_(zh, 3, 11)
        B_(zh, 4, 12) B_(zh, 5, 13) B_(zh, 6, 14) B_(zh, 7, 15)
    });
#undef B_
#else
    for (size_t i = 0; i < 2 * nb; i++) {
        uint64_t c = step64(&g);
        for (int b = 0; b < 64; b++) o[64 * i + b] = ((c >> b) & 1) ? namp : amp;
    }
#endif
    if (done < n) {
        uint64_t t[2];
        tail_words(&g, t);
        for (size_t k = 0; k < n - done; k++) o[done + k] = BIT(t, k) ? namp : amp;
    }
}

/* ---- c_init ------------------------------------------------------------ */
uint32_t dsp_seq_cinit_pdsch(uint16_t n_rnti, unsigned q, unsigned n_id)
{ return (uint32_t)(((uint64_t)n_rnti << 15) + ((uint64_t)q << 14) + n_id) & 0x7fffffffu; }
uint32_t dsp_seq_cinit_pusch(uint16_t n_rnti, unsigned n_id)
{ return (uint32_t)(((uint64_t)n_rnti << 15) + n_id) & 0x7fffffffu; }
uint32_t dsp_seq_cinit_pdcch(uint16_t n_rnti, unsigned n_id)
{ return (uint32_t)((((uint64_t)n_rnti << 16) + n_id) & 0x7fffffffu); }
uint32_t dsp_seq_cinit_dmrs(unsigned n_symb_slot, unsigned slot, unsigned l,
                            unsigned n_id, unsigned n_scid, unsigned lambda)
{
    uint64_t v = ((uint64_t)(n_symb_slot * slot + l + 1) * (2ull * n_id + 1) << 17) +
                 ((uint64_t)(lambda >> 1) << 17) + 2ull * n_id + n_scid;
    return (uint32_t)(v & 0x7fffffffu);
}
uint32_t dsp_seq_cinit_pdcch_dmrs(unsigned n_symb_slot, unsigned slot, unsigned l, unsigned n_id)
{
    uint64_t v = ((uint64_t)(n_symb_slot * slot + l + 1) * (2ull * n_id + 1) << 17) + 2ull * n_id;
    return (uint32_t)(v & 0x7fffffffu);
}
uint32_t dsp_seq_cinit_pbch_dmrs(unsigned i_ssb_bar, unsigned n_id_cell)
{
    return (uint32_t)((((i_ssb_bar + 1) * (n_id_cell / 4 + 1)) << 11) +
                      ((i_ssb_bar + 1) << 6) + (n_id_cell % 4));
}
uint32_t dsp_seq_cinit_csirs(unsigned n_symb_slot, unsigned slot, unsigned l, unsigned n_id)
{
    uint64_t v = ((uint64_t)(n_symb_slot * slot + l + 1) * (2ull * n_id + 1) << 10) + n_id;
    return (uint32_t)(v & 0x7fffffffu);
}
uint32_t dsp_seq_cinit_lte_crs(unsigned n_s, unsigned l, unsigned n_id_cell, unsigned n_cp)
{
    uint64_t v = ((uint64_t)(7 * (n_s + 1) + l + 1) * (2ull * n_id_cell + 1) << 10) +
                 2ull * n_id_cell + n_cp;
    return (uint32_t)(v & 0x7fffffffu);
}
uint32_t dsp_seq_cinit_lte_pdsch(uint16_t n_rnti, unsigned q, unsigned n_s, unsigned n_id_cell)
{
    return (uint32_t)((((uint64_t)n_rnti << 14) + ((uint64_t)q << 13) +
                       ((uint64_t)(n_s / 2) << 9) + n_id_cell) & 0x7fffffffu);
}
