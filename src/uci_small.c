/* Small block codes for UCI, TS 38.212 5.3.3 (repetition, simplex, (32,K)
 * Reed-Muller based code) and rate matching 5.4.3; ML decoding. */
#include <string.h>
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"
#include "simd.h"

/* Encoded sequence d[0..N-1] in symbolic form: 0..2 = c0..c2, X, Y. */
enum { S_X = 3, S_Y = 4 };

static int seq_small(int A, int Qm, uint8_t *sym)
{
    int n = 0;
    if (A == 1) {
        sym[n++] = 0;
        if (Qm >= 2)
            sym[n++] = S_Y;
        for (int i = 2; i < Qm; i++)
            sym[n++] = S_X;
    } else {
        /* Qm = 1: c0 c1 c2; Qm = 2: c0 c1 c2 c0 c1 c2; Qm >= 4: pairs of
         * the c0 c1 c2 c0 c1 c2 cycle, each followed by Qm - 2 x. */
        static const uint8_t cyc[6] = {0, 1, 2, 0, 1, 2};
        if (Qm == 1) {
            for (int i = 0; i < 3; i++)
                sym[n++] = i;
        } else {
            for (int p = 0; p < 3; p++) {
                sym[n++] = cyc[2 * p];
                sym[n++] = cyc[2 * p + 1];
                for (int i = 2; i < Qm; i++)
                    sym[n++] = S_X;
            }
        }
    }
    return n;
}

/* Column k of Table 5.3.3.3-1 as a 32-bit word, bit i = M_{i,k}. */
static const uint32_t rm_col[11] = {
    0xffffffff, 0x4ba5a933, 0x7d910e5a, 0x6d26339c, 0x71c7c3e0, 0x7e0ffc00,
    0x731d8e64, 0x6b44f5b0, 0x7dc218ec, 0x4da1b746, 0x42f0ffff,
};

/* f[0..E-1] = p[k % N]: one period, then doubling copies. */
static void repeat(uint8_t *f, int E, int N)
{
    for (int n = N; n < E; n *= 2)
        memcpy(f + n, f, (size_t)(n < E - n ? n : E - n));
}

int nr5g_uci_small_encode(const uint8_t *a, int A, int Qm, int E, uint8_t *f)
{
    if (A < 1 || A > 11 || E < 1)
        return -1;
    if (A >= 3) {
        uint32_t d = 0;
        for (int k = 0; k < A; k++)
            d ^= rm_col[k] & -(uint32_t)(a[k] & 1);
        uint8_t p[32];
        for (int j = 0; j < 4; j++) {
            uint64_t v = ((d >> (8 * j) & 255) * 0x0101010101010101ull) & 0x8040201008040201ull;
            v = ((v + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
            memcpy(p + 8 * j, &v, 8);
        }
        memcpy(f, p, (size_t)(E < 32 ? E : 32));
        repeat(f, E, 32);
        return 0;
    }
    uint8_t sym[24];
    int N = seq_small(A, Qm, sym);
    uint8_t c[5] = {a[0], A == 2 ? a[1] : 0, A == 2 ? (a[0] ^ a[1]) : 0, NR5G_UCI_X, NR5G_UCI_Y};
    for (int k = 0; k < N && k < E; k++)
        f[k] = c[sym[k]];
    repeat(f, E, N);
    return 0;
}

/* ML decoding of the (32, K) code. Column 0 is all ones and columns 1..5
 * are the bits of a 5-bit label v_i that takes every value once, so with
 * m = m0 | w << 1 | h << 6 (h: the mask columns 6..10)
 *   S(m) = sum_i L_i (-1)^popcount(m & M_i)
 *        = (-1)^m0 * FHT_32(y_h)[w],  y_h[v_i] = L_i (-1)^popcount(h & M_i >> 6).
 * One 32-point fast Hadamard transform per mask h gives all 64 scores of
 * that h. The exhaustive search keeps the first m (ascending) of maximal
 * S; S(m0 = 1) = -S(m0 = 0), so that is the first (h, w) of maximal |S|,
 * with m0 = S < 0: decisions are identical, ties included.
 * SIMD: lanes = 8 masks h, 32 vectors (one per label v), int16, used when
 * sum |L_i| <= 32767 so that no partial sum can overflow; otherwise int32
 * scalar. */
static void fht32(int32_t *y, int n)
{
    for (int d = 1; d < n; d *= 2)
        for (int j = 0; j < n; j += 2 * d)
            for (int i = j; i < j + d; i++) {
                int32_t u = y[i], v = y[i + d];
                y[i] = u + v;
                y[i + d] = u - v;
            }
}

/* Scalar: masks h0 <= h < h1 with labels folded to n = 2^nw bins. */
static void rm_search_scalar(const int16_t *L, int nh, int nw, int *m)
{
    int n = 1 << nw, best = -1, bh = 0, bw = 0, bneg = 0;
    for (int h = 0; h < nh; h++) {
        int32_t y[32] = {0};
        for (int i = 0; i < 32; i++) {
            uint32_t B = nr5g_rm32_basis[i];
            int s = __builtin_popcount(h & (B >> 6)) & 1;
            y[(B >> 1) & (n - 1)] += s ? -L[i] : L[i];
        }
        fht32(y, n);
        for (int w = 0; w < n; w++) {
            int v = y[w] < 0 ? -y[w] : y[w];
            if (v > best) {
                best = v;
                bh = h;
                bw = w;
                bneg = y[w] < 0;
            }
        }
    }
    *m = bneg | bw << 1 | bh << 6;
}

#if NR5G_SIMD
#if NR5G_NEON
typedef int16x8_t v16;
#define V_ADD vaddq_s16
#define V_SUB vsubq_s16
#define V_ABS vabsq_s16
#define V_MAX vmaxq_s16
#define V_LOAD(p) vld1q_s16(p)
#define V_STORE(p, v) vst1q_s16(p, v)
#define V_DUP(x) vdupq_n_s16(x)
#define V_HMAX(v) vmaxvq_s16(v)
#else
typedef __m128i v16;
#define V_ADD _mm_add_epi16
#define V_SUB _mm_sub_epi16
#define V_ABS _mm_abs_epi16
#define V_MAX _mm_max_epi16
#define V_LOAD(p) _mm_loadu_si128((const __m128i *)(p))
#define V_STORE(p, v) _mm_storeu_si128((__m128i *)(p), v)
#define V_DUP(x) _mm_set1_epi16(x)
static inline int16_t V_HMAX(__m128i v)
{
    v = _mm_max_epi16(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_max_epi16(v, _mm_shuffle_epi32(v, 0xB1));
    v = _mm_max_epi16(v, _mm_shufflelo_epi16(v, 0xB1));
    return (int16_t)_mm_cvtsi128_si32(v);
}
#endif

/* Basis row with label v (columns 1..5 of Table 5.3.3.3-1 read as a
 * number), and the +-1 of mask h = 8g + lane for that row:
 * rm_sv[g][v][lane] = (-1)^popcount(h & M_row >> 6). */
static const uint8_t rm_row_of_label[32] = {
    31, 0, 20, 1, 2, 21, 3, 4, 22, 5, 6, 23, 7, 8, 9, 24,
    19, 25, 10, 11, 12, 13, 26, 27, 14, 15, 28, 16, 17, 18, 29, 30,
};
static const int16_t rm_sv[4][32][8] = {
    {
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
    },
    {
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        {-1, -1, -1, -1, -1, -1, -1, -1},
        {-1,  1, -1,  1,  1, -1,  1, -1},
        {-1, -1, -1, -1, -1, -1, -1, -1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        {-1,  1, -1,  1,  1, -1,  1, -1},
        {-1, -1, -1, -1,  1,  1,  1,  1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        {-1,  1, -1,  1, -1,  1, -1,  1},
        {-1,  1,  1, -1,  1, -1, -1,  1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        {-1,  1,  1, -1, -1,  1,  1, -1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        {-1, -1, -1, -1,  1,  1,  1,  1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        {-1,  1,  1, -1, -1,  1,  1, -1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        {-1,  1, -1,  1, -1,  1, -1,  1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        {-1,  1,  1, -1,  1, -1, -1,  1},
    },
    {
        { 1,  1,  1,  1,  1,  1,  1,  1},
        {-1, -1, -1, -1, -1, -1, -1, -1},
        {-1,  1, -1,  1, -1,  1, -1,  1},
        {-1, -1, -1, -1, -1, -1, -1, -1},
        {-1,  1, -1,  1,  1, -1,  1, -1},
        {-1, -1, -1, -1, -1, -1, -1, -1},
        {-1, -1, -1, -1,  1,  1,  1,  1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        {-1,  1,  1, -1,  1, -1, -1,  1},
        {-1,  1, -1,  1,  1, -1,  1, -1},
        {-1, -1, -1, -1,  1,  1,  1,  1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        {-1,  1, -1,  1, -1,  1, -1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        {-1,  1,  1, -1, -1,  1,  1, -1},
        {-1,  1,  1, -1, -1,  1,  1, -1},
        {-1,  1, -1,  1,  1, -1,  1, -1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        {-1,  1,  1, -1, -1,  1,  1, -1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        {-1,  1,  1, -1,  1, -1, -1,  1},
    },
    {
        { 1,  1,  1,  1,  1,  1,  1,  1},
        {-1, -1, -1, -1, -1, -1, -1, -1},
        {-1,  1, -1,  1, -1,  1, -1,  1},
        { 1,  1,  1,  1,  1,  1,  1,  1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1,  1,  1,  1,  1,  1,  1,  1},
        {-1, -1, -1, -1,  1,  1,  1,  1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        {-1,  1,  1, -1,  1, -1, -1,  1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        {-1,  1,  1, -1,  1, -1, -1,  1},
        { 1, -1,  1, -1,  1, -1,  1, -1},
        {-1,  1,  1, -1, -1,  1,  1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        {-1,  1, -1,  1,  1, -1,  1, -1},
        { 1,  1, -1, -1, -1, -1,  1,  1},
        { 1,  1, -1, -1,  1,  1, -1, -1},
        {-1, -1, -1, -1,  1,  1,  1,  1},
        {-1, -1,  1,  1,  1,  1, -1, -1},
        {-1, -1,  1,  1, -1, -1,  1,  1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1,  1, -1, -1,  1, -1,  1},
        {-1,  1, -1,  1, -1,  1, -1,  1},
        { 1,  1,  1,  1, -1, -1, -1, -1},
        { 1, -1, -1,  1,  1, -1, -1,  1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
        { 1, -1, -1,  1, -1,  1,  1, -1},
    },
};

static void rm_search_simd(const int16_t *L, int A, int *m)
{
    int ng = A >= 9 ? 1 << (A - 9) : 1, nh = 1 << (A - 6);
    int16_t out[4][32][8], lmx[4][8], M = -1, lp[32];
    for (int v = 0; v < 32; v++)
        lp[v] = L[rm_row_of_label[v]];
    for (int g = 0; g < ng; g++) {
        v16 y[32];
#if NR5G_NEON
        v16 c[4] = {V_LOAD(lp), V_LOAD(lp + 8), V_LOAD(lp + 16), V_LOAD(lp + 24)};
#define RM_Y(v, j) y[v] = vmulq_laneq_s16(V_LOAD(rm_sv[g][v]), c[(v) >> 3], j)
#define RM_Y8(b) RM_Y(b, 0); RM_Y(b + 1, 1); RM_Y(b + 2, 2); RM_Y(b + 3, 3); \
                 RM_Y(b + 4, 4); RM_Y(b + 5, 5); RM_Y(b + 6, 6); RM_Y(b + 7, 7)
        RM_Y8(0); RM_Y8(8); RM_Y8(16); RM_Y8(24);
#undef RM_Y8
#undef RM_Y
#else
        for (int v = 0; v < 32; v++)
            y[v] = _mm_mullo_epi16(V_LOAD(rm_sv[g][v]), _mm_set1_epi16(lp[v]));
#endif
        /* Distance-16 butterflies, then each half as a 16-point transform
         * held in registers, reduced and stored before the next half. */
        v16 vm = V_DUP(-1);
#pragma GCC unroll 16
        for (int i = 0; i < 16; i++) {
            v16 u = y[i], t = y[i + 16];
            y[i] = V_ADD(u, t);
            y[i + 16] = V_SUB(u, t);
        }
#pragma GCC unroll 2
        for (int hb = 0; hb < 32; hb += 16) {
#pragma GCC unroll 4
            for (int d = 8; d >= 1; d /= 2)
#pragma GCC unroll 16
                for (int i = hb; i < hb + 16; i++)
                    if (!(i & d)) {
                        v16 u = y[i], t = y[i + d];
                        y[i] = V_ADD(u, t);
                        y[i + d] = V_SUB(u, t);
                    }
#pragma GCC unroll 16
            for (int w = hb; w < hb + 16; w++) {
                V_STORE(out[g][w], y[w]);
                vm = V_MAX(vm, V_ABS(y[w]));
            }
        }
        if (nh < 8) {           /* lanes h >= 2^(A-6): not codewords of this K */
            static const int16_t lane[8] = {0, 1, 2, 3, 4, 5, 6, 7};
#if NR5G_NEON
            vm = vbslq_s16(vcltq_s16(vld1q_s16(lane), vdupq_n_s16((int16_t)nh)), vm, vdupq_n_s16(-1));
#else
            __m128i ok = _mm_cmplt_epi16(V_LOAD(lane), _mm_set1_epi16((int16_t)nh));
            vm = _mm_or_si128(_mm_and_si128(ok, vm), _mm_andnot_si128(ok, _mm_set1_epi16(-1)));
#endif
        }
        V_STORE(lmx[g], vm);
        int16_t gm = V_HMAX(vm);
        M = gm > M ? gm : M;
    }
    for (int g = 0; g < ng; g++)
        for (int j = 0; j < 8; j++)
            if (lmx[g][j] == M)
                for (int w = 0; w < 32; w++) {
                    int s = out[g][w][j];
                    if ((s < 0 ? -s : s) == M) {
                        *m = (s < 0) | w << 1 | (8 * g + j) << 6;
                        return;
                    }
                }
}

/* A = 3..6: one mask (h = 0); the 32 labels as 4 int16 vectors, v = 8j +
 * lane. Distances 16 and 8 pair whole vectors; 4, 2, 1 pair lanes: with u
 * the lane-swapped copy, x' = u + x * (+1 low lane, -1 high lane). Only
 * w < 2^(A-1) are codewords (columns 1..A-1). */
static void rm_small_simd(const int16_t *L, int A, int *m)
{
    int16_t lp[32], res[32];
    for (int v = 0; v < 32; v++)
        lp[v] = L[rm_row_of_label[v]];
    v16 x0 = V_LOAD(lp), x1 = V_LOAD(lp + 8), x2 = V_LOAD(lp + 16), x3 = V_LOAD(lp + 24), t;
    t = x0; x0 = V_ADD(t, x2); x2 = V_SUB(t, x2);
    t = x1; x1 = V_ADD(t, x3); x3 = V_SUB(t, x3);
    t = x0; x0 = V_ADD(t, x1); x1 = V_SUB(t, x1);
    t = x2; x2 = V_ADD(t, x3); x3 = V_SUB(t, x3);
#if NR5G_NEON
    static const int16_t sg[3][8] = {{1, 1, 1, 1, -1, -1, -1, -1}, {1, 1, -1, -1, 1, 1, -1, -1},
                                     {1, -1, 1, -1, 1, -1, 1, -1}};
    int16x8_t s4 = vld1q_s16(sg[0]), s2 = vld1q_s16(sg[1]), s1 = vld1q_s16(sg[2]);
#define ST4(x) x = vmlaq_s16(vextq_s16(x, x, 4), x, s4)
#define ST2(x) x = vmlaq_s16(vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(x))), x, s2)
#define ST1(x) x = vmlaq_s16(vrev32q_s16(x), x, s1)
#else
    const __m128i s4 = _mm_setr_epi16(1, 1, 1, 1, -1, -1, -1, -1);
    const __m128i s2 = _mm_setr_epi16(1, 1, -1, -1, 1, 1, -1, -1);
    const __m128i s1 = _mm_setr_epi16(1, -1, 1, -1, 1, -1, 1, -1);
#define ST4(x) x = _mm_add_epi16(_mm_shuffle_epi32(x, 0x4E), _mm_sign_epi16(x, s4))
#define ST2(x) x = _mm_add_epi16(_mm_shuffle_epi32(x, 0xB1), _mm_sign_epi16(x, s2))
#define ST1(x) x = _mm_add_epi16(_mm_shufflehi_epi16(_mm_shufflelo_epi16(x, 0xB1), 0xB1), \
                                 _mm_sign_epi16(x, s1))
#endif
    ST4(x0); ST4(x1); ST4(x2); ST4(x3);
    ST2(x0); ST2(x1); ST2(x2); ST2(x3);
    ST1(x0); ST1(x1); ST1(x2); ST1(x3);
#undef ST4
#undef ST2
#undef ST1
    V_STORE(res, x0); V_STORE(res + 8, x1); V_STORE(res + 16, x2); V_STORE(res + 24, x3);
    int nw = 1 << (A - 1), M = -1;
    if (nw >= 8) {
        v16 vm = V_ABS(x0);
        if (nw >= 16)
            vm = V_MAX(vm, V_ABS(x1));
        if (nw == 32)
            vm = V_MAX(vm, V_MAX(V_ABS(x2), V_ABS(x3)));
        M = V_HMAX(vm);
    } else {
        for (int w = 0; w < nw; w++)
            M = (res[w] < 0 ? -res[w] : res[w]) > M ? (res[w] < 0 ? -res[w] : res[w]) : M;
    }
    for (int w = 0;; w++)
        if ((res[w] < 0 ? -res[w] : res[w]) == M) {
            *m = (res[w] < 0) | w << 1;
            return;
        }
}
#endif

int nr5g_uci_small_decode(const int8_t *llr, int A, int Qm, int E, uint8_t *a)
{
    if (A < 1 || A > 11 || E < 1)
        return -1;
    if (A >= 3) {
        /* int16 accumulation, wrapping like the reference. */
        int16_t L[32] = {0};
        int k = 0;
        for (; k + 32 <= E; k += 32)
            for (int i = 0; i < 32; i++)
                L[i] = (int16_t)(L[i] + llr[k + i]);
        for (int i = 0; k < E; k++, i++)
            L[i] = (int16_t)(L[i] + llr[k]);
        int m;
#if NR5G_SIMD
        int sum = 0;
        for (int i = 0; i < 32; i++)
            sum += L[i] < 0 ? -L[i] : L[i];
        if (sum <= 32767) {
            if (A >= 7)
                rm_search_simd(L, A, &m);
            else
                rm_small_simd(L, A, &m);
        } else
#endif
            rm_search_scalar(L, A > 6 ? 1 << (A - 6) : 1, A < 6 ? A - 1 : 5, &m);
        for (int j = 0; j < A; j++)
            a[j] = m >> j & 1;
        return 0;
    }
    uint8_t sym[24];
    int N = seq_small(A, Qm, sym);
    int L[5] = {0};
    for (int k = 0, j = 0; k < E; k++) {
        L[sym[j]] += llr[k];
        if (++j == N)
            j = 0;
    }
    L[0] += L[S_Y];              /* y repeats c0 (the bit before it) */
    if (A == 1) {
        a[0] = L[0] < 0;
        return 0;
    }
    int best = 0, bs = -(1 << 30);
    for (int m = 0; m < 4; m++) {
        int c0 = m & 1, c1 = m >> 1, c2 = c0 ^ c1;
        int s = (c0 ? -L[0] : L[0]) + (c1 ? -L[1] : L[1]) + (c2 ? -L[2] : L[2]);
        if (s > bs) {
            bs = s;
            best = m;
        }
    }
    a[0] = best & 1;
    a[1] = best >> 1;
    return 0;
}
