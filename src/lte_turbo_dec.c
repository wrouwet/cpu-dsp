/* LTE turbo decoder: max-log-MAP over W parallel windows, int16.
 *
 * Arithmetic model (identical in every kernel, so they are bit-exact):
 *   A = sat(Ls + La), B = Lp; g0 = sat(A + B), g1 = sat(A - B);
 *   gamma(u, p) = g0 (0,0), g1 (0,1), -g1 (1,0), -g0 (1,1)
 *   (the usual factor 1/2 folded in; all metrics are doubled).
 *   alpha/beta: max of the two incoming sat(metric +/- g); every 8 steps
 *   within a window all states drop state 0's value.
 *   Le = sat((sat(m0 - m1) >> 1) - A), then Le - (Le >> 2), clamped to
 *   +-T_LE.
 * Two metric types: int16 (inputs as given, Le within +-2047, normalize
 * every 8 steps) and int8 (inputs LLR/2 clamped to +-31, Le within +-63,
 * normalize every step), the latter with twice the windows per vector.
 * The block is split into W windows of M = K/W steps (one window per SIMD
 * lane). A window starts from the alpha its left neighbour ended with in
 * the previous iteration and ends with the beta its right neighbour started
 * with (zeros in the first iteration); window 0 starts in state 0 and the
 * last window's beta comes from the trellis tail.
 */
#include <stdlib.h>
#include <string.h>
#include "lte/lte.h"
#include "lte/tables.h"
#include "lte_turbo_int.h"
#include "simd.h"

/* ---- scalar emulation of an N-lane vector of type T (reference) ---- */
#define DEF_REF(N, T, LO, HI, NAME)                                                          \
    typedef struct { T v[N]; } NAME;                                                       \
    static inline NAME NAME##_ld(const T *p) { NAME r; memcpy(r.v, p, sizeof r.v); return r; } \
    static inline void NAME##_st(T *p, NAME a) { memcpy(p, a.v, sizeof a.v); }             \
    static inline NAME NAME##_dup(int x) { NAME r; for (int i = 0; i < N; i++) r.v[i] = x; return r; } \
    static inline T NAME##_s(int x) { return x > HI ? HI : x < LO ? LO : x; }              \
    static inline NAME NAME##_qadd(NAME a, NAME b) { for (int i = 0; i < N; i++) a.v[i] = NAME##_s(a.v[i] + b.v[i]); return a; } \
    static inline NAME NAME##_qsub(NAME a, NAME b) { for (int i = 0; i < N; i++) a.v[i] = NAME##_s(a.v[i] - b.v[i]); return a; } \
    static inline NAME NAME##_max(NAME a, NAME b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return a; } \
    static inline NAME NAME##_min(NAME a, NAME b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return a; } \
    static inline NAME NAME##_sra1(NAME a) { for (int i = 0; i < N; i++) a.v[i] >>= 1; return a; } \
    static inline NAME NAME##_sra2(NAME a) { for (int i = 0; i < N; i++) a.v[i] >>= 2; return a; }
DEF_REF(8, int16_t, -32768, 32767, r16x8)
DEF_REF(16, int16_t, -32768, 32767, r16x16)
DEF_REF(16, int8_t, -128, 127, r8x16)
DEF_REF(32, int8_t, -128, 127, r8x32)

#define TW 8
#define TT int16_t
#define T_MINV -32767
#define T_LE LTE_LE_MAX
#define TNORM 8
#define T_NARROW 0
#define tv r16x8
#define t_ld r16x8_ld
#define t_st r16x8_st
#define t_dup r16x8_dup
#define t_qadd r16x8_qadd
#define t_qsub r16x8_qsub
#define t_max r16x8_max
#define t_min r16x8_min
#define t_sra1 r16x8_sra1
#define t_sra2 r16x8_sra2
#define TN(x) x##_ref16x8_impl
#include "lte_turbo_kernel.inc"
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef tv
#undef TN
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#define TW 16
#define TT int16_t
#define T_MINV -32767
#define T_LE LTE_LE_MAX
#define TNORM 8
#define T_NARROW 0
#define tv r16x16
#define t_ld r16x16_ld
#define t_st r16x16_st
#define t_dup r16x16_dup
#define t_qadd r16x16_qadd
#define t_qsub r16x16_qsub
#define t_max r16x16_max
#define t_min r16x16_min
#define t_sra1 r16x16_sra1
#define t_sra2 r16x16_sra2
#define TN(x) x##_ref16x16_impl
#include "lte_turbo_kernel.inc"
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef tv
#undef TN
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#define TW 16
#define TT int8_t
#define T_MINV -127
#define T_LE LTE_LE8_MAX
#define TNORM 1
#define T_NARROW 1
#define tv r8x16
#define t_ld r8x16_ld
#define t_st r8x16_st
#define t_dup r8x16_dup
#define t_qadd r8x16_qadd
#define t_qsub r8x16_qsub
#define t_max r8x16_max
#define t_min r8x16_min
#define t_sra1 r8x16_sra1
#define t_sra2 r8x16_sra2
#define TN(x) x##_ref8x16_impl
#include "lte_turbo_kernel.inc"
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef tv
#undef TN
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#define TW 32
#define TT int8_t
#define T_MINV -127
#define T_LE LTE_LE8_MAX
#define TNORM 1
#define T_NARROW 1
#define tv r8x32
#define t_ld r8x32_ld
#define t_st r8x32_st
#define t_dup r8x32_dup
#define t_qadd r8x32_qadd
#define t_qsub r8x32_qsub
#define t_max r8x32_max
#define t_min r8x32_min
#define t_sra1 r8x32_sra1
#define t_sra2 r8x32_sra2
#define TN(x) x##_ref8x32_impl
#include "lte_turbo_kernel.inc"
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef tv
#undef TN
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2

/* ---- 128-bit SIMD: int16 x 8 and int8 x 16 ---- */
#if NR5G_NEON
#define S16_ld vld1q_s16
#define S16_st vst1q_s16
#define S16_dup vdupq_n_s16
#define S16_qadd vqaddq_s16
#define S16_qsub vqsubq_s16
#define S16_max vmaxq_s16
#define S16_min vminq_s16
#define S16_sra1(a) vshrq_n_s16(a, 1)
#define S16_sra2(a) vshrq_n_s16(a, 2)
#define S8_ld vld1q_s8
#define S8_st vst1q_s8
#define S8_dup vdupq_n_s8
#define S8_qadd vqaddq_s8
#define S8_qsub vqsubq_s8
#define S8_max vmaxq_s8
#define S8_min vminq_s8
#define S8_sra1(a) vshrq_n_s8(a, 1)
#define S8_sra2(a) vshrq_n_s8(a, 2)
#define V16T int16x8_t
#define V8T int8x16_t
#elif NR5G_SSE
#define S16_ld(p) _mm_loadu_si128((const __m128i *)(p))
#define S16_st(p, a) _mm_storeu_si128((__m128i *)(p), a)
#define S16_dup _mm_set1_epi16
#define S16_qadd _mm_adds_epi16
#define S16_qsub _mm_subs_epi16
#define S16_max _mm_max_epi16
#define S16_min _mm_min_epi16
#define S16_sra1(a) _mm_srai_epi16(a, 1)
#define S16_sra2(a) _mm_srai_epi16(a, 2)
#define S8_ld S16_ld
#define S8_st S16_st
#define S8_dup _mm_set1_epi8
#define S8_qadd _mm_adds_epi8
#define S8_qsub _mm_subs_epi8
#define S8_max _mm_max_epi8
#define S8_min _mm_min_epi8
/* int8 arithmetic shift via 16-bit shifts: shift the high byte as int16,
 * and the low byte after moving it up. */
static inline __m128i sse_sra8(__m128i a, int n)
{
    __m128i hi = _mm_srai_epi16(a, n);
    __m128i lo = _mm_srai_epi16(_mm_slli_epi16(a, 8), n);
    return _mm_blendv_epi8(_mm_srli_epi16(lo, 8), hi, _mm_set1_epi16((short)0xff00));
}
#define S8_sra1(a) sse_sra8(a, 1)
#define S8_sra2(a) sse_sra8(a, 2)
#define V16T __m128i
#define V8T __m128i
#endif
#if NR5G_SIMD
#define TW 8
#define TT int16_t
#define T_MINV -32767
#define T_LE LTE_LE_MAX
#define TNORM 8
#define T_NARROW 0
#define tv V16T
#define t_ld S16_ld
#define t_st S16_st
#define t_dup S16_dup
#define t_qadd S16_qadd
#define t_qsub S16_qsub
#define t_max S16_max
#define t_min S16_min
#define t_sra1 S16_sra1
#define t_sra2 S16_sra2
#define TN(x) x##_v16x8_impl
#if NR5G_NEON && defined(__aarch64__)
/* Recursions scheduled for the Cortex-A55 (lte_turbo_a55.S, generated by
 * tools/gen_turbo_a55.py). */
void lte_a55_fw16(const int16_t *L, const int16_t *La, const int16_t *B, long M, int16_t st[8][8],
                  int16_t *alpha);
void lte_a55_bw16(const int16_t *L, const int16_t *La, const int16_t *B, long M, int16_t st[8][8],
                  const int16_t *alpha, int16_t *Le, const int16_t k[3][8]);
void lte_a55_fw8(const int8_t *L, const int8_t *La, const int8_t *B, long M, int8_t st[8][16],
                 int8_t *alpha);
void lte_a55_bw8(const int8_t *L, const int8_t *La, const int8_t *B, long M, int8_t st[8][16],
                 const int8_t *alpha, int8_t *Le, const int8_t k[3][16]);
#define T_ASM_FW lte_a55_fw16
#define T_ASM_BW lte_a55_bw16
#endif
#include "lte_turbo_kernel.inc"
#undef T_ASM_FW
#undef T_ASM_BW
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef tv
#undef TN
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#define TW 16
#define TT int8_t
#define T_MINV -127
#define T_LE LTE_LE8_MAX
#define TNORM 1
#define T_NARROW 1
#define tv V8T
#define t_ld S8_ld
#define t_st S8_st
#define t_dup S8_dup
#define t_qadd S8_qadd
#define t_qsub S8_qsub
#define t_max S8_max
#define t_min S8_min
#define t_sra1 S8_sra1
#define t_sra2 S8_sra2
#define TN(x) x##_v8x16_impl
#if NR5G_NEON && defined(__aarch64__)
#define T_ASM_FW lte_a55_fw8
#define T_ASM_BW lte_a55_bw8
#endif
#include "lte_turbo_kernel.inc"
#undef T_ASM_FW
#undef T_ASM_BW
#undef TW
#undef TT
#undef T_MINV
#undef T_LE
#undef TNORM
#undef T_NARROW
#undef tv
#undef TN
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#endif

int lte_turbo_mode;

/* ---- driver ---- */

#define KMAX 6144

struct lte_turbo_dec {
    int16_t *ls, *lp1, *lp2, *lsi, *la1, *le1, *la2, *le2, *alpha;  /* int16 or int8 data */
    uint16_t *perm;          /* dec-2 transposed index -> dec-1 transposed index */
    uint16_t *nat;           /* transposed index -> natural bit index */
    /* QPP rows: dec-2 step j reads dec-1 row prow[j] with lanes permuted
     * (pidx), and writes back with the inverse permutation (pinv); byte
     * shuffle indices for rows of W * sizeof(metric) bytes. */
    uint16_t *prow;
    uint8_t *pidx, *pinv;
    int perm_K, perm_W, perm_sz, bits;
    int16_t ainit[2][32 * 8], binit[2][32 * 8];
};

struct lte_turbo_dec *lte_turbo_dec_new(void)
{
    struct lte_turbo_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    int16_t **bufs[] = {&d->ls, &d->lp1, &d->lp2, &d->lsi, &d->la1, &d->le1, &d->la2, &d->le2};
    for (unsigned i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        *bufs[i] = aligned_alloc(64, KMAX * 2);
    d->alpha = aligned_alloc(64, (KMAX / 8 + 1) * 8 * 32 * 2);
    d->perm = aligned_alloc(64, KMAX * 2);
    d->nat = aligned_alloc(64, KMAX * 2);
    d->prow = aligned_alloc(64, KMAX * 2);
    d->pidx = aligned_alloc(64, KMAX * 2);
    d->pinv = aligned_alloc(64, KMAX * 2);
    d->bits = 16;
    return d;
}

void lte_turbo_dec_free(struct lte_turbo_dec *d)
{
    if (!d)
        return;
    int16_t *bufs[] = {d->ls, d->lp1, d->lp2, d->lsi, d->la1, d->le1, d->la2, d->le2, d->alpha};
    for (unsigned i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        free(bufs[i]);
    free(d->perm);
    free(d->nat);
    free(d->prow);
    free(d->pidx);
    free(d->pinv);
    free(d);
}

void lte_turbo_dec_set_bits(struct lte_turbo_dec *d, int bits)
{
    d->bits = bits == 8 ? 8 : 16;
}

/* QPP with M | K: Pi(j + tM) mod M = Pi(j) mod M, so every lane of dec-2
 * step j comes from dec-1 row Pi(j) mod M; only the window (lane) changes. */
static void lte_turbo_perm(struct lte_turbo_dec *d, int K, int qi, int W, int sz)
{
    if (d->perm_K == K && d->perm_W == W && d->perm_sz == sz)
        return;
    const int M = K / W;
    uint32_t f1 = lte_qpp_tab[qi].f1, f2 = lte_qpp_tab[qi].f2;
    for (int t = 0; t < K; t++)
        d->nat[t] = (t % W) * M + t / W;
    for (int t2 = 0; t2 < K; t2++) {
        int i = d->nat[t2];
        int k = (f1 * (uint32_t)i + (uint64_t)f2 * i * i) % K;
        d->perm[t2] = (k % M) * W + k / M;
    }
    for (int j = 0; j < M; j++) {
        d->prow[j] = d->perm[j * W] / W;
        for (int w = 0; w < W; w++) {
            int src = d->perm[j * W + w] % W;            /* lane of dec-1 row */
            for (int b = 0; b < sz; b++) {
                d->pidx[(j * W + w) * sz + b] = src * sz + b;
                d->pinv[(j * W + src) * sz + b] = w * sz + b;
            }
        }
    }
    d->perm_K = K;
    d->perm_W = W;
    d->perm_sz = sz;
}

/* dst = src with bytes shuffled by idx; rows of 16 bytes (SSE/NEON),
 * 32 bytes (AVX2, lte_turbo_dec_avx2.c) or any size (scalar). */
static void rowperm_c(void *dst, const void *src, const uint8_t *idx, int bytes)
{
    const uint8_t *s = src;
    uint8_t *o = dst;
    for (int b = 0; b < bytes; b++)
        o[b] = s[idx[b]];
}
#if NR5G_NEON
static void rowperm_16(void *dst, const void *src, const uint8_t *idx, int bytes)
{
    (void)bytes;
    vst1q_u8(dst, vqtbl1q_u8(vld1q_u8(src), vld1q_u8(idx)));
}
#elif NR5G_SSE
static void rowperm_16(void *dst, const void *src, const uint8_t *idx, int bytes)
{
    (void)bytes;
    _mm_storeu_si128(dst, _mm_shuffle_epi8(_mm_loadu_si128(src), _mm_loadu_si128((const __m128i *)idx)));
}
#endif
typedef void (*rowperm_fn)(void *, const void *, const uint8_t *, int);

static inline int16_t sat16(int x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : x; }
static inline int8_t sat8(int x) { return x > 127 ? 127 : x < -128 ? -128 : x; }
static inline int8_t in8(int x) { x >>= 1; return x > 31 ? 31 : x < -31 ? -31 : x; }

/* Hard decisions c[nat[t]] = (Ls + La + Le)[t] < 0. nat maps the
 * window-transposed index t = j W + w to bit w M + j, so a block of 8
 * steps by 8 windows is an 8 x 8 byte transpose. */
#if NR5G_NEON
static inline void transpose8(const uint8x8_t r[8], uint8x8_t o[8])
{
    uint8x8x2_t a0 = vtrn_u8(r[0], r[1]), a1 = vtrn_u8(r[2], r[3]);
    uint8x8x2_t a2 = vtrn_u8(r[4], r[5]), a3 = vtrn_u8(r[6], r[7]);
#define U16(x) vreinterpret_u16_u8(x)
#define U32(x) vreinterpret_u32_u16(x)
    uint16x4x2_t b0 = vtrn_u16(U16(a0.val[0]), U16(a1.val[0])), b1 = vtrn_u16(U16(a0.val[1]), U16(a1.val[1]));
    uint16x4x2_t b2 = vtrn_u16(U16(a2.val[0]), U16(a3.val[0])), b3 = vtrn_u16(U16(a2.val[1]), U16(a3.val[1]));
    uint32x2x2_t c0 = vtrn_u32(U32(b0.val[0]), U32(b2.val[0])), c1 = vtrn_u32(U32(b1.val[0]), U32(b3.val[0]));
    uint32x2x2_t c2 = vtrn_u32(U32(b0.val[1]), U32(b2.val[1])), c3 = vtrn_u32(U32(b1.val[1]), U32(b3.val[1]));
#undef U16
#undef U32
    o[0] = vreinterpret_u8_u32(c0.val[0]);
    o[1] = vreinterpret_u8_u32(c1.val[0]);
    o[2] = vreinterpret_u8_u32(c2.val[0]);
    o[3] = vreinterpret_u8_u32(c3.val[0]);
    o[4] = vreinterpret_u8_u32(c0.val[1]);
    o[5] = vreinterpret_u8_u32(c1.val[1]);
    o[6] = vreinterpret_u8_u32(c2.val[1]);
    o[7] = vreinterpret_u8_u32(c3.val[1]);
}
#endif

static void hard_16(uint8_t *c, const int16_t *ls, const int16_t *la, const int16_t *le, int K,
                    int W, const uint16_t *nat, int fast)
{
    int t = 0;
#if NR5G_NEON
    if (fast && W == 8) {
        const int M = K / 8;
        for (int j0 = 0; j0 + 8 <= M; j0 += 8) {
            uint8x8_t r[8], o[8];
            for (int k = 0; k < 8; k++) {
                int q = (j0 + k) * 8;       /* |sum| <= 127 + 2 * 2047: no overflow */
                int16x8_t v = vaddq_s16(vaddq_s16(vld1q_s16(ls + q), vld1q_s16(la + q)), vld1q_s16(le + q));
                r[k] = vshr_n_u8(vmovn_u16(vcltzq_s16(v)), 7);
            }
            transpose8(r, o);
            for (int w = 0; w < 8; w++)
                vst1_u8(c + w * M + j0, o[w]);
        }
        t = M / 8 * 64;
        for (; t < K; t++)
            c[nat[t]] = ls[t] + la[t] + le[t] < 0;
        return;
    }
#endif
    (void)W;
    (void)fast;
    for (; t < K; t++)
        c[nat[t]] = ls[t] + la[t] + le[t] < 0;
}

static void hard_8(uint8_t *c, const int8_t *ls, const int8_t *la, const int8_t *le, int K,
                   int W, const uint16_t *nat, int fast)
{
    int t = 0;
#if NR5G_NEON
    if (fast && W == 16) {
        const int M = K / 16;
        for (int j0 = 0; j0 + 16 <= M; j0 += 16) {
            uint8x8_t lo[2][8], hi[2][8], o[8];
            for (int k = 0; k < 16; k++) {
                int q = (j0 + k) * 16;
                /* |Ls + La| <= 94 is exact; saturating the last add keeps the sign */
                int8x16_t v = vqaddq_s8(vaddq_s8(vld1q_s8(ls + q), vld1q_s8(la + q)), vld1q_s8(le + q));
                uint8x16_t m = vshrq_n_u8(vcltzq_s8(v), 7);
                lo[k >> 3][k & 7] = vget_low_u8(m);
                hi[k >> 3][k & 7] = vget_high_u8(m);
            }
            for (int h = 0; h < 2; h++) {
                for (int half = 0; half < 2; half++) {
                    transpose8(half ? hi[h] : lo[h], o);
                    for (int w = 0; w < 8; w++)
                        vst1_u8(c + (8 * half + w) * M + j0 + 8 * h, o[w]);
                }
            }
        }
        t = M / 16 * 256;
        for (; t < K; t++)
            c[nat[t]] = ls[t] + la[t] + le[t] < 0;
        return;
    }
#endif
    (void)W;
    (void)fast;
    for (; t < K; t++)
        c[nat[t]] = ls[t] + la[t] + le[t] < 0;
}

/* Channel values into the window-transposed layout: o[j W + w] =
 * TIN(in[nat[j W + w]]) = TIN(in[w M + j]), by 8 x 8 transposes on NEON. */
static void load_16(int16_t *o, const int8_t *in, int K, int W, const uint16_t *nat, int fast)
{
    int t = 0;
#if NR5G_NEON
    if (fast && W == 8) {
        const int M = K / 8;
        for (int j0 = 0; j0 + 8 <= M; j0 += 8) {
            uint8x8_t r[8], c[8];
            for (int w = 0; w < 8; w++)
                r[w] = vld1_u8((const uint8_t *)in + w * M + j0);
            transpose8(r, c);
            for (int k = 0; k < 8; k++)
                vst1q_s16(o + (j0 + k) * 8, vmovl_s8(vreinterpret_s8_u8(c[k])));
        }
        t = M / 8 * 64;
    }
#endif
    (void)W;
    (void)fast;
    for (; t < K; t++)
        o[t] = in[nat[t]];
}

static void load_8(int8_t *o, const int8_t *in, int K, int W, const uint16_t *nat, int fast)
{
    int t = 0;
#if NR5G_NEON
    if (fast && W == 16) {
        const int M = K / 16;
        for (int j0 = 0; j0 + 16 <= M; j0 += 16)
            for (int h = 0; h < 2; h++) {
                uint8x8_t r[8], c[2][8];
                for (int g = 0; g < 2; g++) {
                    for (int w = 0; w < 8; w++)
                        r[w] = vld1_u8((const uint8_t *)in + (8 * g + w) * M + j0 + 8 * h);
                    transpose8(r, c[g]);
                }
                for (int k = 0; k < 8; k++) {
                    int8x16_t v = vreinterpretq_s8_u8(vcombine_u8(c[0][k], c[1][k]));
                    v = vmaxq_s8(vminq_s8(vshrq_n_s8(v, 1), vdupq_n_s8(31)), vdupq_n_s8(-31));
                    vst1q_s8(o + (j0 + 8 * h + k) * 16, v);
                }
            }
        t = M / 16 * 256;
    }
#endif
    (void)W;
    (void)fast;
    for (; t < K; t++)
        o[t] = in8(in[nat[t]]);
}

/* QPP between the decoders, row by row: dst row j = src row prow[j]
 * permuted (fwd), or dst row prow[j] = src row j permuted (inverse). Rows
 * of 16 bytes are shuffled inline rather than through rowperm. */
static void perm_rows(uint8_t *dst, const uint8_t *src, const uint16_t *prow, const uint8_t *idx,
                      int M, int rb, int inv, rowperm_fn rowperm)
{
#if NR5G_SIMD
    if (rowperm == rowperm_16) {
        for (int j = 0; j < M; j++) {
            uint8_t *o = dst + (size_t)(inv ? prow[j] : j) * 16;
            const uint8_t *i = src + (size_t)(inv ? j : prow[j]) * 16;
#if NR5G_NEON
            vst1q_u8(o, vqtbl1q_u8(vld1q_u8(i), vld1q_u8(idx + j * 16)));
#else
            _mm_storeu_si128((__m128i *)o, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)i),
                                                            _mm_loadu_si128((const __m128i *)(idx + j * 16))));
#endif
        }
        return;
    }
#endif
    for (int j = 0; j < M; j++)
        rowperm(dst + (size_t)(inv ? prow[j] : j) * rb, src + (size_t)(inv ? j : prow[j]) * rb,
                idx + (size_t)j * rb, rb);
}

#define TT int16_t
#define THARD hard_16
#define TLOAD load_16
#define TSAT sat16
#define TIN(x) (x)
#define T_MINF LTE_MINF
#define DN(x) x##_16
#include "lte_turbo_drv.inc"
#undef TT
#undef TSAT
#undef THARD
#undef TLOAD
#undef TIN
#undef T_MINF
#undef DN
#define TT int8_t
#define THARD hard_8
#define TLOAD load_8
#define TSAT sat8
#define TIN(x) in8(x)
#define T_MINF LTE_MINF8
#define DN(x) x##_8
#include "lte_turbo_drv.inc"
#undef TT
#undef TSAT
#undef THARD
#undef TLOAD
#undef TIN
#undef T_MINF
#undef DN

int lte_turbo_decode(struct lte_turbo_dec *d, int K, const int8_t *w, int max_iter,
                     lte_check_fn check, void *ctx, uint8_t *c)
{
    int qi = -1;
    for (int i = 0; i < LTE_TURBO_NK; i++)
        if (lte_qpp_tab[i].K == K)
            qi = i;
    if (qi < 0)
        return 0;
    const int ref = lte_turbo_mode & LTE_MODE_REF, narrow = lte_turbo_mode & LTE_MODE_W8;
    const int avx2 =
#if defined(__x86_64__) && NR5G_SSE
        !narrow && (ref || __builtin_cpu_supports("avx2"));
#else
        0;
#endif
    (void)narrow;
    rowperm_fn rp16 =
#if NR5G_SIMD
        ref ? rowperm_c : rowperm_16;
#else
        rowperm_c;
#endif
#if defined(__x86_64__) && NR5G_SSE
    rowperm_fn rp32 = ref ? rowperm_c : lte_rowperm_32;
#else
    rowperm_fn rp32 = rowperm_c;      /* 32-lane paths exist only with AVX2 */
#endif
    if (d->bits == 8) {
        /* int8: 32 windows (AVX2) for K >= 1024, 16 windows (128-bit) for
         * K >= 256; smaller blocks use int16. */
        if (avx2 && K % 32 == 0 && K >= 1024)
            return decode_8(d, K, qi, w, max_iter, check, ctx, c, 32,
                            ref ? siso_ref8x32_impl : lte_siso8_v32, rp32);
        if (K % 16 == 0 && K >= 256)
            return decode_8(d, K, qi, w, max_iter, check, ctx, c, 16,
#if NR5G_SIMD
                            ref ? siso_ref8x16_impl : siso_v8x16_impl, rp16);
#else
                            siso_ref8x16_impl, rp16);
#endif
    }
    if (avx2 && K % 16 == 0 && K >= 256)
        return decode_16(d, K, qi, w, max_iter, check, ctx, c, 16,
                         ref ? siso_ref16x16_impl : lte_siso_v16, rp32);
    return decode_16(d, K, qi, w, max_iter, check, ctx, c, 8,
#if NR5G_SIMD
                     ref ? siso_ref16x8_impl : siso_v16x8_impl, rp16);
#else
                     siso_ref16x8_impl, rp16);
#endif
}
