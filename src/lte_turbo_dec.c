/* LTE turbo decoder: max-log-MAP over W parallel windows, int16.
 *
 * Arithmetic model (identical in every kernel, so they are bit-exact):
 *   A = sat(Ls + La), B = Lp; g0 = sat(A + B), g1 = sat(A - B);
 *   gamma(u, p) = g0 (0,0), g1 (0,1), -g1 (1,0), -g0 (1,1)
 *   (the usual factor 1/2 folded in; all metrics are doubled).
 *   alpha/beta: max of the two incoming sat(metric +/- g); every 8 steps
 *   within a window all states drop state 0's value.
 *   Le = sat((sat(m0 - m1) >> 1) - A), then Le - (Le >> 2), clamped to
 *   +-LTE_LE_MAX.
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

/* ---- 8-lane scalar emulation (reference) ---- */
#define DEF_REF(N)                                                                         \
    typedef struct { int16_t v[N]; } tr##N;                                                \
    static inline int16_t s16_##N(int x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : x; } \
    static inline tr##N r##N##_ld(const int16_t *p) { tr##N r; memcpy(r.v, p, sizeof r.v); return r; } \
    static inline void r##N##_st(int16_t *p, tr##N a) { memcpy(p, a.v, sizeof a.v); }     \
    static inline tr##N r##N##_dup(int x) { tr##N r; for (int i = 0; i < N; i++) r.v[i] = x; return r; } \
    static inline tr##N r##N##_qadd(tr##N a, tr##N b) { for (int i = 0; i < N; i++) a.v[i] = s16_##N(a.v[i] + b.v[i]); return a; } \
    static inline tr##N r##N##_qsub(tr##N a, tr##N b) { for (int i = 0; i < N; i++) a.v[i] = s16_##N(a.v[i] - b.v[i]); return a; } \
    static inline tr##N r##N##_max(tr##N a, tr##N b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return a; } \
    static inline tr##N r##N##_min(tr##N a, tr##N b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return a; } \
    static inline tr##N r##N##_sra1(tr##N a) { for (int i = 0; i < N; i++) a.v[i] >>= 1; return a; } \
    static inline tr##N r##N##_sra2(tr##N a) { for (int i = 0; i < N; i++) a.v[i] >>= 2; return a; }
DEF_REF(8)
DEF_REF(16)

#define TW 8
#define tv tr8
#define t_ld r8_ld
#define t_st r8_st
#define t_dup r8_dup
#define t_qadd r8_qadd
#define t_qsub r8_qsub
#define t_max r8_max
#define t_min r8_min
#define t_sra1 r8_sra1
#define t_sra2 r8_sra2
#define TN(x) x##_ref8_impl
#include "lte_turbo_kernel.inc"
#undef TW
#undef tv
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#undef TN
void lte_siso_ref8(const int16_t *A, const int16_t *B, int M, int16_t *ai, int16_t *bi,
                   int16_t *al, int16_t *Le) { siso_ref8_impl(A, B, M, ai, bi, al, Le); }

#define TW 16
#define tv tr16
#define t_ld r16_ld
#define t_st r16_st
#define t_dup r16_dup
#define t_qadd r16_qadd
#define t_qsub r16_qsub
#define t_max r16_max
#define t_min r16_min
#define t_sra1 r16_sra1
#define t_sra2 r16_sra2
#define TN(x) x##_ref16_impl
#include "lte_turbo_kernel.inc"
#undef TW
#undef tv
#undef t_ld
#undef t_st
#undef t_dup
#undef t_qadd
#undef t_qsub
#undef t_max
#undef t_min
#undef t_sra1
#undef t_sra2
#undef TN
void lte_siso_ref16(const int16_t *A, const int16_t *B, int M, int16_t *ai, int16_t *bi,
                    int16_t *al, int16_t *Le) { siso_ref16_impl(A, B, M, ai, bi, al, Le); }

/* ---- 8-lane SIMD ---- */
#if NR5G_SIMD
#define TW 8
#if NR5G_NEON
#define tv int16x8_t
#define t_ld vld1q_s16
#define t_st vst1q_s16
#define t_dup vdupq_n_s16
#define t_qadd vqaddq_s16
#define t_qsub vqsubq_s16
#define t_max vmaxq_s16
#define t_min vminq_s16
#define t_sra1(a) vshrq_n_s16(a, 1)
#define t_sra2(a) vshrq_n_s16(a, 2)
#else
#define tv __m128i
#define t_ld(p) _mm_loadu_si128((const __m128i *)(p))
#define t_st(p, a) _mm_storeu_si128((__m128i *)(p), a)
#define t_dup _mm_set1_epi16
#define t_qadd _mm_adds_epi16
#define t_qsub _mm_subs_epi16
#define t_max _mm_max_epi16
#define t_min _mm_min_epi16
#define t_sra1(a) _mm_srai_epi16(a, 1)
#define t_sra2(a) _mm_srai_epi16(a, 2)
#endif
#define TN(x) x##_v8_impl
#include "lte_turbo_kernel.inc"
void lte_siso_v8(const int16_t *A, const int16_t *B, int M, int16_t *ai, int16_t *bi,
                 int16_t *al, int16_t *Le) { siso_v8_impl(A, B, M, ai, bi, al, Le); }
#else
void lte_siso_v8(const int16_t *A, const int16_t *B, int M, int16_t *ai, int16_t *bi,
                 int16_t *al, int16_t *Le) { siso_ref8_impl(A, B, M, ai, bi, al, Le); }
#endif

int lte_turbo_mode;

/* ---- driver ---- */

#define KMAX 6144

struct lte_turbo_dec {
    int16_t *ls, *lp1, *lp2, *lsi, *la1, *le1, *la2, *le2, *a, *alpha;
    uint16_t *perm;          /* dec-2 transposed index -> dec-1 transposed index */
    uint16_t *nat;           /* transposed index -> natural bit index */
    int perm_K, perm_W;
    int16_t ainit[2][16 * 8], binit[2][16 * 8];
};

struct lte_turbo_dec *lte_turbo_dec_new(void)
{
    struct lte_turbo_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    int16_t **bufs[] = {&d->ls, &d->lp1, &d->lp2, &d->lsi, &d->la1, &d->le1, &d->la2, &d->le2, &d->a};
    for (unsigned i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        *bufs[i] = aligned_alloc(64, KMAX * 2);
    d->alpha = aligned_alloc(64, (KMAX / 8 + 1) * 8 * 16 * 2);
    d->perm = aligned_alloc(64, KMAX * 2);
    d->nat = aligned_alloc(64, KMAX * 2);
    return d;
}

void lte_turbo_dec_free(struct lte_turbo_dec *d)
{
    if (!d)
        return;
    int16_t *bufs[] = {d->ls, d->lp1, d->lp2, d->lsi, d->la1, d->le1, d->la2, d->le2, d->a, d->alpha};
    for (unsigned i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        free(bufs[i]);
    free(d->perm);
    free(d->nat);
    free(d);
}

/* beta at step K from the three tail steps (no a priori), normalized. */
static void tail_beta(const int16_t xs[3], const int16_t zs[3], int16_t *beta)
{
    int b[8];
    for (int s = 0; s < 8; s++)
        b[s] = s ? LTE_MINF : 0;
    for (int t = 2; t >= 0; t--) {
        int nb[8];
        for (int s = 0; s < 8; s++) {
            int d1 = s >> 2, d2 = s >> 1 & 1, d3 = s & 1;
            int u = d2 ^ d3, z = d1 ^ d3, n = d1 << 1 | d2;
            nb[s] = b[n] + (u ? -xs[t] : xs[t]) + (z ? -zs[t] : zs[t]);
        }
        memcpy(b, nb, sizeof b);
    }
    for (int s = 0; s < 8; s++) {
        int v = b[s] - b[0];
        beta[s] = v < LTE_MINF ? LTE_MINF : v;
    }
}

static inline int16_t sat16(int x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : x; }

int lte_turbo_decode(struct lte_turbo_dec *d, int K, const int8_t *w, int max_iter,
                     lte_check_fn check, void *ctx, uint8_t *c)
{
    int qi = -1;
    for (int i = 0; i < LTE_TURBO_NK; i++)
        if (lte_qpp_tab[i].K == K)
            qi = i;
    if (qi < 0)
        return 0;
    /* Lanes: 16 with AVX2 when windows stay >= 16 steps, else 8. */
    const int ref = lte_turbo_mode & LTE_MODE_REF;
    int W = 8;
    lte_siso_fn siso = ref ? lte_siso_ref8 : lte_siso_v8;
#if defined(__x86_64__) && NR5G_SSE
    if (!(lte_turbo_mode & LTE_MODE_W8) && K % 16 == 0 && K >= 256 &&
        (ref || __builtin_cpu_supports("avx2"))) {
        W = 16;
        siso = ref ? lte_siso_ref16 : lte_siso_v16;
    }
#endif
    const int M = K / W, D = K + 4;
    const int8_t *d0 = w, *d1 = w + D, *d2 = w + 2 * D;
    uint32_t f1 = lte_qpp_tab[qi].f1, f2 = lte_qpp_tab[qi].f2;
    if (d->perm_K != K || d->perm_W != W) {
        for (int t = 0; t < K; t++)
            d->nat[t] = (t % W) * M + t / W;
        for (int t2 = 0; t2 < K; t2++) {
            int i = d->nat[t2];
            int k = (f1 * (uint32_t)i + (uint64_t)f2 * i * i) % K;
            d->perm[t2] = (k % M) * W + k / M;
        }
        d->perm_K = K;
        d->perm_W = W;
    }
    for (int t = 0; t < K; t++) {
        int k = d->nat[t];
        d->ls[t] = d0[k];
        d->lp1[t] = d1[k];
        d->lp2[t] = d2[k];
        d->la1[t] = 0;
    }
    for (int t2 = 0; t2 < K; t2++)
        d->lsi[t2] = d->ls[d->perm[t2]];
    /* Boundaries: zeros, window 0 starts in state 0, last window from the tail. */
    memset(d->ainit, 0, sizeof d->ainit);
    memset(d->binit, 0, sizeof d->binit);
    for (int e = 0; e < 2; e++)
        for (int s = 1; s < 8; s++)
            d->ainit[e][s] = LTE_MINF;
    int16_t x1[3] = {d0[K], d2[K], d1[K + 1]}, z1[3] = {d1[K], d0[K + 1], d2[K + 1]};
    int16_t x2[3] = {d0[K + 2], d2[K + 2], d1[K + 3]}, z2[3] = {d1[K + 2], d0[K + 3], d2[K + 3]};
    tail_beta(x1, z1, d->binit[0] + (W - 1) * 8);
    tail_beta(x2, z2, d->binit[1] + (W - 1) * 8);

    int it;
    for (it = 1; it <= max_iter; it++) {
        for (int t = 0; t < K; t++)
            d->a[t] = sat16(d->ls[t] + d->la1[t]);
        siso(d->a, d->lp1, M, d->ainit[0], d->binit[0], d->alpha, d->le1);
        for (int t2 = 0; t2 < K; t2++) {
            d->la2[t2] = d->le1[d->perm[t2]];
            d->a[t2] = sat16(d->lsi[t2] + d->la2[t2]);
        }
        siso(d->a, d->lp2, M, d->ainit[1], d->binit[1], d->alpha, d->le2);
        for (int t2 = 0; t2 < K; t2++)
            d->la1[d->perm[t2]] = d->le2[t2];
        if (check || it == max_iter) {
            for (int t = 0; t < K; t++)
                c[d->nat[t]] = d->ls[t] + d->la1[t] + d->le1[t] < 0;
            if (check && check(c, K, ctx))
                return it;
        }
    }
    return check ? -max_iter : max_iter;
}
