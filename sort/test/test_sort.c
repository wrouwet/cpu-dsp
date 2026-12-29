/* Correctness tests for dsp_sort against simple reference implementations.
 * Every kernel variant available on the target is tested (scalar always;
 * a55 and a78 on AArch64). "quick" as argument skips the largest sizes. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsp/sort.h"

static int fails, quick;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

/* ---- reference orders ---- */
static int32_t f2k(uint32_t x) { return (int32_t)(x ^ ((uint32_t)((int32_t)x >> 31) >> 1)); }
static int64_t d2k(uint64_t x) { return (int64_t)(x ^ ((uint64_t)((int64_t)x >> 63) >> 1)); }

#define CMPF(name, T, KEY) static int name(const void *a, const void *b) { T x = KEY(*(const T *)a), y = KEY(*(const T *)b); return (x > y) - (x < y); }
#define ID(x) (x)
CMPF(c_i8, int8_t, ID) CMPF(c_u8, uint8_t, ID) CMPF(c_i16, int16_t, ID) CMPF(c_u16, uint16_t, ID)
CMPF(c_i32, int32_t, ID) CMPF(c_u32, uint32_t, ID) CMPF(c_i64, int64_t, ID) CMPF(c_u64, uint64_t, ID)
static int c_f32(const void *a, const void *b) { int32_t x = f2k(*(const uint32_t *)a), y = f2k(*(const uint32_t *)b); return (x > y) - (x < y); }
static int c_f64(const void *a, const void *b) { int64_t x = d2k(*(const uint64_t *)a), y = d2k(*(const uint64_t *)b); return (x > y) - (x < y); }

static void reverse(void *a, size_t n, size_t es)
{
    char *p = a, t[8];
    for (size_t i = 0; i < n / 2; i++) {
        memcpy(t, p + i * es, es);
        memcpy(p + i * es, p + (n - 1 - i) * es, es);
        memcpy(p + (n - 1 - i) * es, t, es);
    }
}

/* ---- input generators: fill raw 64-bit words, truncated per type ---- */
enum { D_RAND, D_SMALL, D_SORTED, D_REV, D_ORGAN, D_EQUAL, D_FEW, D_FLOATS, ND };
static const char *dname[ND] = {"rand", "small", "sorted", "rev", "organ", "equal", "few", "floats"};

static void gen(uint64_t *w, size_t n, int d, int bits)
{
    for (size_t i = 0; i < n; i++) {
        uint64_t r = rnd();
        switch (d) {
        case D_RAND: w[i] = r; break;
        case D_SMALL: w[i] = (uint64_t)((int64_t)(r % 21) - 10); break;
        case D_SORTED: w[i] = (uint64_t)(i * 3) - (n * 3 / 2); break;
        case D_REV: w[i] = (uint64_t)(n - i) * 5 - n; break;
        case D_ORGAN: w[i] = i < n / 2 ? i : n - i; break;
        case D_EQUAL: w[i] = 7; break;
        case D_FEW: w[i] = (r % 4) * 0x0102030405060708ull; break;
        default: {
            /* special floats: NaN of both signs, +-0, +-inf, normals */
            static const uint32_t s32[] = {0x7fc00000, 0xffc00000, 0x7f800001, 0x00000000, 0x80000000,
                                           0x7f800000, 0xff800000, 0x3f800000, 0xbf800000, 0x00000001};
            static const uint64_t s64[] = {0x7ff8000000000000ull, 0xfff8000000000000ull, 0, 0x8000000000000000ull,
                                           0x7ff0000000000000ull, 0xfff0000000000000ull, 0x3ff0000000000000ull,
                                           0xbff0000000000000ull, 1};
            if (bits == 32)
                w[i] = r % 3 ? s32[r % 10] : (uint32_t)(r >> 32);
            else
                w[i] = r % 3 ? s64[r % 9] : r;
        }
        }
    }
}

#define SORT_TEST(NAME, T, FN, CMP, BITS) \
static void NAME(size_t n, int d, unsigned fl, int usetmp) \
{ \
    uint64_t *w = malloc((n + 1) * 8); \
    T *a = malloc((n + 1) * sizeof(T)), *r = malloc((n + 1) * sizeof(T)); \
    void *tmp = usetmp ? malloc(dsp_sort_tmp_bytes(n, sizeof(T), 0)) : NULL; \
    gen(w, n, d, BITS); \
    for (size_t i = 0; i < n; i++) { T v; memcpy(&v, &w[i], sizeof v); a[i] = r[i] = v; } \
    qsort(r, n, sizeof(T), CMP); \
    if (fl & DSP_SORT_DESC) reverse(r, n, sizeof(T)); \
    FN(a, n, fl, tmp); \
    CHECK(!memcmp(a, r, n * sizeof(T)), "%s n=%zu dist=%s flags=%u tmp=%d", #FN, n, dname[d], fl, usetmp); \
    free(w); free(a); free(r); free(tmp); \
}
SORT_TEST(t_i8, int8_t, dsp_sort_i8, c_i8, 8)
SORT_TEST(t_u8, uint8_t, dsp_sort_u8, c_u8, 8)
SORT_TEST(t_i16, int16_t, dsp_sort_i16, c_i16, 16)
SORT_TEST(t_u16, uint16_t, dsp_sort_u16, c_u16, 16)
SORT_TEST(t_i32, int32_t, dsp_sort_i32, c_i32, 32)
SORT_TEST(t_u32, uint32_t, dsp_sort_u32, c_u32, 32)
SORT_TEST(t_f32, float, dsp_sort_f32, c_f32, 32)
SORT_TEST(t_i64, int64_t, dsp_sort_i64, c_i64, 64)
SORT_TEST(t_u64, uint64_t, dsp_sort_u64, c_u64, 64)
SORT_TEST(t_f64, double, dsp_sort_f64, c_f64, 64)

static void sort_all(size_t n, int d)
{
    for (unsigned fl = 0; fl < 2; fl++) {
        int ut = (int)(rnd() & 1);
        t_i8(n, d, fl, ut); t_u8(n, d, fl, ut); t_i16(n, d, fl, ut); t_u16(n, d, fl, ut);
        t_i32(n, d, fl, ut); t_u32(n, d, fl, ut); t_f32(n, d, fl, ut);
        t_i64(n, d, fl, ut); t_u64(n, d, fl, ut); t_f64(n, d, fl, ut);
    }
}

/* all permutations of 0..n-1 (n <= 8) through the int32 sort */
static void perms(int n)
{
    int32_t p[8], a[8];
    for (int i = 0; i < n; i++)
        p[i] = i;
    for (;;) {
        memcpy(a, p, sizeof a);
        dsp_sort_i32(a, (size_t)n, 0, NULL);
        for (int i = 0; i < n; i++)
            CHECK(a[i] == i, "perm n=%d", n);
        int i = n - 2;
        while (i >= 0 && p[i] >= p[i + 1])
            i--;
        if (i < 0)
            break;
        int j = n - 1;
        while (p[j] <= p[i])
            j--;
        int32_t t = p[i]; p[i] = p[j]; p[j] = t;
        for (int l = i + 1, r = n - 1; l < r; l++, r--) { t = p[l]; p[l] = p[r]; p[r] = t; }
    }
}

/* 0-1 inputs for sizes up to 20 exhaustively, larger randomly */
static void zero_one(int n)
{
    int32_t a[64];
    int ex = quick ? 14 : 20;
    unsigned long lim = n <= ex ? 1ul << n : (quick ? 3000 : 100000);
    for (unsigned long m = 0; m < lim; m++) {
        uint64_t bits = n <= ex ? m : rnd();
        int ones = 0;
        for (int i = 0; i < n; i++) {
            a[i] = (int32_t)((bits >> i) & 1);
            ones += a[i];
        }
        dsp_sort_i32(a, (size_t)n, 0, NULL);
        for (int i = 0; i < n; i++)
            CHECK(a[i] == (i >= n - ones), "0-1 n=%d", n);
    }
}

/* ---- pairs: stable reference by insertion on (key order, position) ---- */
static int pair_cmp_key(uint64_t a, uint64_t b, int kind, int bits)
{
    /* returns <0, 0, >0 by the key total order */
    if (bits == 32) {
        uint32_t x = (uint32_t)a, y = (uint32_t)b;
        if (kind == 2) { int32_t p = f2k(x), q = f2k(y); return (p > q) - (p < q); }
        if (kind == 1) return (x > y) - (x < y);
        return ((int32_t)x > (int32_t)y) - ((int32_t)x < (int32_t)y);
    }
    if (kind == 2) { int64_t p = d2k(a), q = d2k(b); return (p > q) - (p < q); }
    if (kind == 1) return (a > b) - (a < b);
    return ((int64_t)a > (int64_t)b) - ((int64_t)a < (int64_t)b);
}

static uint32_t *ref_perm(const uint64_t *k, size_t n, int kind, int bits, int desc)
{
    /* stable merge sort of indices */
    uint32_t *p = malloc(n * 4 + 4), *t = malloc(n * 4 + 4);
    for (size_t i = 0; i < n; i++)
        p[i] = (uint32_t)i;
    for (size_t w = 1; w < n; w *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * w) {
            size_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = mid, o = lo;
            while (i < mid && j < hi) {
                int c = pair_cmp_key(k[p[j]], k[p[i]], kind, bits);
                if (desc) c = -c;
                t[o++] = c < 0 ? p[j++] : p[i++];
            }
            while (i < mid) t[o++] = p[i++];
            while (j < hi) t[o++] = p[j++];
        }
        uint32_t *s = p; p = t; t = s;
    }
    free(t);
    return p;
}

#define PAIR_TEST(NAME, KT, VT, FN, KIND, BITS) \
static void NAME(size_t n, int d, unsigned fl, int usetmp) \
{ \
    uint64_t *w = malloc((n + 1) * 8), *kw = malloc((n + 1) * 8); \
    KT *k = malloc((n + 1) * sizeof(KT)); VT *v = malloc((n + 1) * sizeof(VT)); \
    void *tmp = usetmp ? malloc(dsp_sort_tmp_bytes(n, sizeof(KT), sizeof(VT))) : NULL; \
    gen(w, n, d, BITS); \
    for (size_t i = 0; i < n; i++) { memcpy(&k[i], &w[i], sizeof(KT)); kw[i] = 0; memcpy(&kw[i], &w[i], sizeof(KT)); v[i] = (VT)((uint64_t)i * 2654435761u + ((uint64_t)i << 40)); } \
    uint32_t *p = ref_perm(kw, n, KIND, BITS, fl & 1); \
    FN(k, v, n, fl, tmp); \
    int ok = 1; \
    for (size_t j = 0; j < n && ok; j++) { \
        KT ek; memcpy(&ek, &kw[p[j]], sizeof ek); \
        ok = !memcmp(&k[j], &ek, sizeof ek) && v[j] == (VT)((uint64_t)p[j] * 2654435761u + ((uint64_t)p[j] << 40)); \
    } \
    CHECK(ok, "%s n=%zu dist=%s flags=%u", #FN, n, dname[d], fl); \
    free(w); free(kw); free(k); free(v); free(p); free(tmp); \
}
PAIR_TEST(p_i32_u32, int32_t, uint32_t, dsp_sort_pairs_i32_u32, 0, 32)
PAIR_TEST(p_u32_u32, uint32_t, uint32_t, dsp_sort_pairs_u32_u32, 1, 32)
PAIR_TEST(p_f32_u32, float, uint32_t, dsp_sort_pairs_f32_u32, 2, 32)
PAIR_TEST(p_i32_u64, int32_t, uint64_t, dsp_sort_pairs_i32_u64, 0, 32)
PAIR_TEST(p_u32_u64, uint32_t, uint64_t, dsp_sort_pairs_u32_u64, 1, 32)
PAIR_TEST(p_f32_u64, float, uint64_t, dsp_sort_pairs_f32_u64, 2, 32)
PAIR_TEST(p_i64_u32, int64_t, uint32_t, dsp_sort_pairs_i64_u32, 0, 64)
PAIR_TEST(p_u64_u32, uint64_t, uint32_t, dsp_sort_pairs_u64_u32, 1, 64)
PAIR_TEST(p_f64_u32, double, uint32_t, dsp_sort_pairs_f64_u32, 2, 64)
PAIR_TEST(p_i64_u64, int64_t, uint64_t, dsp_sort_pairs_i64_u64, 0, 64)
PAIR_TEST(p_u64_u64, uint64_t, uint64_t, dsp_sort_pairs_u64_u64, 1, 64)
PAIR_TEST(p_f64_u64, double, uint64_t, dsp_sort_pairs_f64_u64, 2, 64)

#define ARG_TEST(NAME, KT, FN, KIND, BITS, SIGNEXT) \
static void NAME(size_t n, int d, unsigned fl) \
{ \
    uint64_t *w = malloc((n + 1) * 8), *kw = malloc((n + 1) * 8); \
    KT *k = malloc((n + 1) * sizeof(KT)); uint32_t *ix = malloc((n + 1) * 4); \
    gen(w, n, d, BITS == 16 ? 32 : BITS); \
    for (size_t i = 0; i < n; i++) { memcpy(&k[i], &w[i], sizeof(KT)); \
        kw[i] = SIGNEXT ? (uint64_t)(int64_t)(int32_t)k[i] : 0; if (!SIGNEXT) memcpy(&kw[i], &w[i], sizeof(KT)); } \
    uint32_t *p = ref_perm(kw, n, KIND, BITS == 16 ? 32 : BITS, fl & 1); \
    void *tm = (rnd() & 1) ? malloc(dsp_sort_tmp_bytes(n, sizeof(KT), 4)) : NULL; \
    FN(k, ix, n, fl, tm); \
    free(tm); \
    CHECK(!memcmp(ix, p, n * 4), "%s n=%zu dist=%s flags=%u", #FN, n, dname[d], fl); \
    free(w); free(kw); free(k); free(ix); free(p); \
}
ARG_TEST(a_i16, int16_t, dsp_sort_argsort_i16, 0, 16, 1)
ARG_TEST(a_i32, int32_t, dsp_sort_argsort_i32, 0, 32, 0)
ARG_TEST(a_u32, uint32_t, dsp_sort_argsort_u32, 1, 32, 0)
ARG_TEST(a_f32, float, dsp_sort_argsort_f32, 2, 32, 0)
ARG_TEST(a_i64, int64_t, dsp_sort_argsort_i64, 0, 64, 0)
ARG_TEST(a_f64, double, dsp_sort_argsort_f64, 2, 64, 0)

static void pairs_all(size_t n, int d)
{
    for (unsigned fl = 0; fl < 2; fl++) {
        int ut = (int)(rnd() & 1);
        p_i32_u32(n, d, fl, ut); p_u32_u32(n, d, fl, ut); p_f32_u32(n, d, fl, ut);
        p_i32_u64(n, d, fl, ut); p_u32_u64(n, d, fl, ut); p_f32_u64(n, d, fl, ut);
        p_i64_u32(n, d, fl, ut); p_u64_u32(n, d, fl, ut); p_f64_u32(n, d, fl, ut);
        p_i64_u64(n, d, fl, ut); p_u64_u64(n, d, fl, ut); p_f64_u64(n, d, fl, ut);
        a_i16(n, d, fl); a_i32(n, d, fl); a_u32(n, d, fl); a_f32(n, d, fl); a_i64(n, d, fl); a_f64(n, d, fl);
    }
}

/* ---- selection ---- */
static void topk_test(size_t n, int d)
{
    uint64_t *w = malloc((n + 1) * 8), *kw = malloc((n + 1) * 8);
    int32_t *x = malloc((n + 1) * 4), *v = malloc((n + 1) * 4);
    int16_t *x16 = malloc((n + 1) * 2), *v16 = malloc((n + 1) * 2);
    float *xf = malloc((n + 1) * 4), *vf = malloc((n + 1) * 4);
    uint32_t *ix = malloc((n + 1) * 4);
    gen(w, n, d, 32);
    for (size_t i = 0; i < n; i++) {
        x[i] = (int32_t)w[i];
        x16[i] = (int16_t)w[i];
        memcpy(&xf[i], &w[i], 4);
    }
    size_t ks[] = {1, 2, 3, 8, 16, 33, 100, n / 2, n};
    for (unsigned fl = 0; fl < 2; fl++)
        for (int t = 0; t < 3; t++) {
            for (size_t i = 0; i < n; i++)
                kw[i] = t == 0 ? (uint32_t)x[i] : t == 1 ? (uint64_t)(int64_t)x16[i] : (uint32_t)w[i];
            uint32_t *p = ref_perm(kw, n, t == 2 ? 2 : 0, 32, fl);
            for (size_t ki = 0; ki < sizeof ks / sizeof *ks; ki++) {
                size_t k = ks[ki], e = k < n ? k : n, r;
                if (k == 0)
                    continue;
                if (t == 0) r = dsp_sort_topk_i32(x, n, k, fl, v, ix);
                else if (t == 1) r = dsp_sort_topk_i16(x16, n, k, fl, v16, ix);
                else r = dsp_sort_topk_f32(xf, n, k, fl, vf, ix);
                int ok = r == e && !memcmp(ix, p, e * 4);
                for (size_t j = 0; ok && j < e; j++)
                    ok = t == 0 ? v[j] == x[p[j]] : t == 1 ? v16[j] == x16[p[j]] : !memcmp(&vf[j], &xf[p[j]], 4);
                CHECK(ok, "topk type=%d n=%zu k=%zu dist=%s flags=%u", t, n, k, dname[d], fl);
            }
            if (t == 2 && n > 0) {
                /* streaming top-k in random blocks */
                size_t k = 1 + rnd() % 40;
                void *mem = malloc(dsp_sort_stream_bytes(k));
                dsp_sort_stream *s = dsp_sort_stream_init(mem, k, fl);
                for (size_t o = 0; o < n;) {
                    size_t b = 1 + rnd() % 300;
                    if (b > n - o) b = n - o;
                    dsp_sort_stream_push_f32(s, xf + o, b);
                    o += b;
                }
                uint64_t gi[64];
                size_t r = dsp_sort_stream_get_f32(s, vf, gi), e = k < n ? k : n;
                int ok = r == e;
                for (size_t j = 0; ok && j < e; j++)
                    ok = gi[j] == p[j] && !memcmp(&vf[j], &xf[p[j]], 4);
                CHECK(ok, "stream f32 n=%zu k=%zu dist=%s flags=%u", n, k, dname[d], fl);
                free(mem);
            }
            if (t == 0 && n > 0) {
                size_t k = 1 + rnd() % 40;
                void *mem = malloc(dsp_sort_stream_bytes(k));
                dsp_sort_stream *s = dsp_sort_stream_init(mem, k, fl);
                for (size_t o = 0; o < n;) {
                    size_t b = 1 + rnd() % 300;
                    if (b > n - o) b = n - o;
                    dsp_sort_stream_push_i32(s, x + o, b);
                    o += b;
                }
                uint64_t gi[64];
                size_t r = dsp_sort_stream_get_i32(s, v, gi), e = k < n ? k : n;
                int ok = r == e;
                for (size_t j = 0; ok && j < e; j++)
                    ok = gi[j] == p[j] && v[j] == x[p[j]];
                CHECK(ok, "stream i32 n=%zu k=%zu dist=%s flags=%u", n, k, dname[d], fl);
                free(mem);
            }
            free(p);
        }
    free(w); free(kw); free(x); free(v); free(x16); free(v16); free(xf); free(vf); free(ix);
}

static void nth_test(size_t n, int d)
{
    if (n == 0)
        return;
    uint64_t *w = malloc(n * 8);
    int32_t *a = malloc(n * 4), *r = malloc(n * 4);
    float *f = malloc(n * 4), *fr = malloc(n * 4);
    int64_t *l = malloc(n * 8), *lr = malloc(n * 8);
    gen(w, n, d, 32);
    for (size_t i = 0; i < n; i++) {
        r[i] = (int32_t)w[i];
        memcpy(&fr[i], &w[i], 4);
        lr[i] = (int64_t)(w[i] * 0x9e3779b97f4a7c15ull);
    }
    qsort(r, n, 4, c_i32);
    qsort(fr, n, 4, c_f32);
    qsort(lr, n, 8, c_i64);
    for (int rep = 0; rep < 4; rep++) {
        size_t k = rep == 0 ? 0 : rep == 1 ? n - 1 : rnd() % n;
        for (unsigned fl = 0; fl < 2; fl++) {
            size_t kk = fl ? n - 1 - k : k;
            for (size_t i = 0; i < n; i++) {
                a[i] = (int32_t)w[i];
                memcpy(&f[i], &w[i], 4);
                l[i] = (int64_t)(w[i] * 0x9e3779b97f4a7c15ull);
            }
            int32_t v = dsp_sort_nth_i32(a, n, k, fl);
            int ok = v == r[kk];
            for (size_t i = 0; i < n && ok; i++)
                ok = fl ? (i < k ? a[i] >= v : i > k ? a[i] <= v : 1) : (i < k ? a[i] <= v : i > k ? a[i] >= v : 1);
            CHECK(ok, "nth_i32 n=%zu k=%zu dist=%s fl=%u", n, k, dname[d], fl);
            float fv = dsp_sort_nth_f32(f, n, k, fl);
            CHECK(!memcmp(&fv, &fr[kk], 4), "nth_f32 n=%zu k=%zu dist=%s", n, k, dname[d]);
            int64_t lv = dsp_sort_nth_i64(l, n, k, fl);
            CHECK(lv == lr[kk], "nth_i64 n=%zu k=%zu dist=%s", n, k, dname[d]);
            for (size_t i = 0; i < n; i++)
                a[i] = (int32_t)w[i];
            dsp_sort_partial_i32(a, n, k + 1, fl);
            ok = 1;
            for (size_t i = 0; i <= k && ok; i++)
                ok = a[i] == r[fl ? n - 1 - i : i];
            CHECK(ok, "partial n=%zu k=%zu", n, k + 1);
        }
    }
    int32_t med = dsp_sort_median_i32((int32_t *)r, n, NULL);
    CHECK(med == r[(n - 1) / 2], "median i32 n=%zu", n);
    /* float median / quantile against the sorted reference (non-NaN data) */
    for (size_t i = 0; i < n; i++)
        f[i] = (float)(int32_t)(w[i] % 1000) - 500.0f;
    memcpy(fr, f, n * 4);
    qsort(fr, n, 4, c_f32);
    float em = n & 1 ? fr[n / 2] : (float)(((double)fr[n / 2 - 1] + fr[n / 2]) * 0.5);
    CHECK(dsp_sort_median_f32(f, n, NULL) == em, "median f32 n=%zu", n);
    float q = (float)(rnd() % 1001) / 1000.0f;
    double pos = (double)q * (double)(n - 1);
    size_t lo = (size_t)pos;
    double eq = lo + 1 < n ? fr[lo] + (pos - lo) * ((double)fr[lo + 1] - fr[lo]) : fr[lo];
    CHECK(fabs(dsp_sort_quantile_f32(f, n, q, NULL) - eq) < 1e-3, "quantile n=%zu q=%g", n, q);
    free(w); free(a); free(r); free(f); free(fr); free(l); free(lr);
}

static void quantile_infinity_test(void)
{
    const float pos[] = {INFINITY, INFINITY}, neg[] = {-INFINITY, -INFINITY};
    const float mixed[] = {8.0f, -INFINITY}, both[] = {-INFINITY, INFINITY};
    CHECK(dsp_sort_quantile_f32(pos, 2, 0.5f, NULL) == INFINITY, "quantile repeated +inf");
    CHECK(dsp_sort_quantile_f32(neg, 2, 0.5f, NULL) == -INFINITY, "quantile repeated -inf");
    CHECK(dsp_sort_quantile_f32(mixed, 2, 0.75f, NULL) == -INFINITY, "quantile -inf to finite");
    CHECK(dsp_sort_quantile_f32(mixed, 2, 1.0f, NULL) == 8.0f, "quantile finite endpoint");
    CHECK(isnan(dsp_sort_quantile_f32(both, 2, 0.5f, NULL)), "quantile opposite infinities");
}

static void lbest_test(void)
{
    for (int it = 0; it < 20000; it++) {
        unsigned L = 1 + (unsigned)(rnd() % 32), n = it & 1 ? 2 * L : 1 + (unsigned)(rnd() % 64);
        if (n > 64) n = 64;
        int32_t m[64];
        int big = (it % 7) == 0;
        for (unsigned j = 0; j < n; j++)
            m[j] = big ? (int32_t)rnd() : (int32_t)(rnd() % (it % 3 ? 50 : 1000000));
        uint8_t keep[64], ord[64];
        uint64_t kw[64];
        for (unsigned j = 0; j < n; j++)
            kw[j] = (uint32_t)m[j];
        uint32_t *p = ref_perm(kw, n, 0, 32, 0);
        unsigned c = L < n ? L : n;
        unsigned r = dsp_sort_lbest_i32(m, n, L, keep, (it & 2) ? ord : NULL);
        int ok = r == c;
        uint8_t ek[64] = {0};
        for (unsigned j = 0; j < c; j++)
            ek[p[j]] = 1;
        ok = ok && !memcmp(keep, ek, n);
        if (it & 2)
            for (unsigned j = 0; ok && j < c; j++)
                ok = ord[j] == p[j];
        CHECK(ok, "lbest n=%u L=%u big=%d", n, L, big);
        free(p);
    }
}

static void merge_test(size_t na, size_t nb)
{
    int32_t *a = malloc((na + 1) * 4), *b = malloc((nb + 1) * 4), *o = malloc((na + nb + 1) * 4), *r = malloc((na + nb + 1) * 4);
    int64_t *a6 = malloc((na + 1) * 8), *b6 = malloc((nb + 1) * 8), *o6 = malloc((na + nb + 1) * 8);
    int mod = (int)(rnd() % 5);
    int64_t off = (int64_t)(rnd() % (na + nb + 1));
    for (size_t i = 0; i < na; i++)
        a[i] = mod == 3 ? (int32_t)i : mod == 4 ? (int32_t)(i < na / 2 ? i : 1000000 + i)
             : mod ? (int32_t)(rnd() % (mod == 1 ? 10 : 100000)) : (int32_t)rnd();
    for (size_t i = 0; i < nb; i++)   /* 3: overlapping ranges; 4: b between a's halves */
        b[i] = mod == 3 ? (int32_t)(off + (int64_t)i) : mod == 4 ? (int32_t)(500000 + i)
             : mod ? (int32_t)(rnd() % (mod == 1 ? 10 : 100000)) : (int32_t)rnd();
    qsort(a, na, 4, c_i32);
    qsort(b, nb, 4, c_i32);
    memcpy(r, a, na * 4);
    memcpy(r + na, b, nb * 4);
    qsort(r, na + nb, 4, c_i32);
    dsp_sort_merge_i32(a, na, b, nb, o);
    CHECK(!memcmp(o, r, (na + nb) * 4), "merge_i32 %zu+%zu", na, nb);
    for (size_t i = 0; i < na; i++) a6[i] = a[i];
    for (size_t i = 0; i < nb; i++) b6[i] = b[i];
    dsp_sort_merge_i64(a6, na, b6, nb, o6);
    int ok = 1;
    for (size_t i = 0; i < na + nb; i++) ok &= o6[i] == r[i];
    CHECK(ok, "merge_i64 %zu+%zu", na, nb);
    float *af = malloc((na + 1) * 4), *bf = malloc((nb + 1) * 4), *of = malloc((na + nb + 1) * 4);
    for (size_t i = 0; i < na; i++) af[i] = (float)a[i];
    for (size_t i = 0; i < nb; i++) bf[i] = (float)b[i];
    dsp_sort_merge_f32(af, na, bf, nb, of);
    ok = 1;
    for (size_t i = 0; i < na + nb; i++) ok &= of[i] == (float)r[i];
    CHECK(ok, "merge_f32 %zu+%zu", na, nb);
    /* unique */
    size_t u = dsp_sort_unique_i32(r, na + nb);
    ok = 1;
    for (size_t i = 1; i < u; i++) ok &= r[i] > r[i - 1];
    CHECK(ok && (na + nb == 0 || u >= 1), "unique");
    free(a); free(b); free(o); free(r); free(a6); free(b6); free(o6); free(af); free(bf); free(of);
}

/* ---- search ---- */
static void search_test(size_t n)
{
    int32_t *x = malloc((n + 1) * 4);
    int16_t *h = malloc((n + 1) * 2);
    float *f = malloc((n + 1) * 4);
    int mod = (int)(rnd() % 4);
    for (size_t i = 0; i < n; i++) {
        x[i] = mod == 0 ? (int32_t)rnd() : (int32_t)(rnd() % (mod == 1 ? 3 : 1000)) - (mod == 3 ? INT32_MAX : 0);
        h[i] = (int16_t)(mod == 0 ? (int16_t)rnd() : (int16_t)(rnd() % 7));
        f[i] = mod == 3 && rnd() % 5 == 0 ? NAN : (float)(int32_t)(rnd() % 100) - (mod == 2 ? 1e9f : 0);
    }
    if (n && mod == 3 && (rnd() & 1))
        for (size_t i = 0; i < n; i++)
            f[i] = NAN;
    /* argmax/argmin reference */
    size_t emx = 0, emn = 0, hmx = 0, hmn = 0, fmx = 0, fmn = 0;
    int fset = 0;
    for (size_t i = 1; i < n; i++) {
        if (x[i] > x[emx]) emx = i;
        if (x[i] < x[emn]) emn = i;
        if (h[i] > h[hmx]) hmx = i;
        if (h[i] < h[hmn]) hmn = i;
    }
    for (size_t i = 0; i < n; i++) {
        if (f[i] != f[i]) continue;
        if (!fset) { fmx = fmn = i; fset = 1; continue; }
        if (f[i] > f[fmx]) fmx = i;
        if (f[i] < f[fmn]) fmn = i;
    }
    CHECK(dsp_search_argmax_i32(x, n) == emx, "argmax_i32 n=%zu", n);
    CHECK(dsp_search_argmin_i32(x, n) == emn, "argmin_i32 n=%zu", n);
    CHECK(dsp_search_argmax_i16(h, n) == hmx, "argmax_i16 n=%zu", n);
    CHECK(dsp_search_argmin_i16(h, n) == hmn, "argmin_i16 n=%zu", n);
    CHECK(dsp_search_argmax_f32(f, n) == fmx, "argmax_f32 n=%zu mod=%d got %zu want %zu", n, mod, dsp_search_argmax_f32(f, n), fmx);
    CHECK(dsp_search_argmin_f32(f, n) == fmn, "argmin_f32 n=%zu", n);
    size_t ix;
    if (n) {
        CHECK(dsp_search_max_i32(x, n, &ix) == x[emx] && ix == emx, "max_i32");
        CHECK(dsp_search_min_i16(h, n, &ix) == h[hmn] && ix == hmn, "min_i16");
    }
    /* counts */
    int32_t t = n ? x[rnd() % n] : 0;
    size_t cg = 0, cl = 0, cgh = 0, cgf = 0;
    for (size_t i = 0; i < n; i++) {
        cg += x[i] > t;
        cl += x[i] < t;
        cgh += h[i] > 3;
        cgf += f[i] > 10.0f;
    }
    CHECK(dsp_search_count_gt_i32(x, n, t) == cg, "count_gt_i32");
    CHECK(dsp_search_count_lt_i32(x, n, t) == cl, "count_lt_i32");
    CHECK(dsp_search_count_gt_i16(h, n, 3) == cgh, "count_gt_i16");
    CHECK(dsp_search_count_gt_f32(f, n, 10.0f) == cgf, "count_gt_f32");
    /* bounds on sorted data */
    int32_t *s = malloc((n + 1) * 4);
    memcpy(s, x, n * 4);
    qsort(s, n, 4, c_i32);
    void *tm = malloc(dsp_search_btree_bytes(n));
    dsp_search_btree *bt = dsp_search_btree_build(tm, s, n);
    int32_t q[67];
    uint32_t qo[67], qb[67];
    for (int j = 0; j < 67; j++)
        q[j] = n && (rnd() & 1) ? s[rnd() % n] + (int32_t)(rnd() % 3) - 1 : (int32_t)rnd();
    q[0] = INT32_MIN;
    q[1] = INT32_MAX;
    dsp_search_lower_bound_batch_i32(s, n, q, 67, qo);
    dsp_search_btree_lower_bound_batch(bt, q, 67, qb);
    for (int j = 0; j < 67; j++) {
        size_t lb = 0, ub = 0;
        while (lb < n && s[lb] < q[j]) lb++;
        while (ub < n && s[ub] <= q[j]) ub++;
        CHECK(dsp_search_lower_bound_i32(s, n, q[j]) == lb, "lower_bound n=%zu", n);
        CHECK(dsp_search_upper_bound_i32(s, n, q[j]) == ub, "upper_bound n=%zu", n);
        CHECK(qo[j] == lb, "lower_bound batch n=%zu", n);
        CHECK(qb[j] == lb, "btree n=%zu q=%d got %u want %zu", n, q[j], qb[j], lb);
        CHECK(dsp_search_btree_lower_bound(bt, q[j]) == lb, "btree single n=%zu", n);
        int64_t *s6 = malloc((n + 1) * 8);
        for (size_t i = 0; i < n; i++) s6[i] = s[i];
        CHECK(dsp_search_lower_bound_i64(s6, n, q[j]) == lb, "lower_bound_i64");
        CHECK(dsp_search_upper_bound_i64(s6, n, q[j]) == ub, "upper_bound_i64");
        free(s6);
    }
    free(tm);
    free(s);
    free(x); free(h); free(f);
}

/* brute-force peak reference */
static size_t ref_peaks(const int32_t *x, size_t n, int32_t thr, size_t md, int circ, uint32_t *out, size_t maxp)
{
    uint32_t *c = malloc((n + 1) * 4);
    uint8_t *st = calloc(n + 1, 1);
    size_t nc = 0;
    for (size_t i = 0; i < n; i++) {
        if (!(x[i] > thr)) continue;
        int okl = 1, okr = 1;
        if (i > 0) okl = x[i] > x[i - 1]; else if (circ && n > 1) okl = x[0] > x[n - 1];
        if (i + 1 < n) okr = x[i] >= x[i + 1]; else if (circ && n > 1) okr = x[i] >= x[0];
        if (okl && okr) c[nc++] = (uint32_t)i;
    }
    size_t kept = 0;
    for (;;) {
        /* highest open candidate, lowest index on ties */
        size_t b = SIZE_MAX;
        for (size_t j = 0; j < nc; j++)
            if (!st[j] && (b == SIZE_MAX || x[c[j]] > x[c[b]])) b = j;
        if (b == SIZE_MAX || kept == maxp) break;
        st[b] = 1;
        kept++;
        for (size_t j = 0; j < nc; j++) {
            if (st[j]) continue;
            size_t d = c[j] > c[b] ? c[j] - c[b] : c[b] - c[j];
            if (circ && n - d < d) d = n - d;
            if (d < md) st[j] = 2;
        }
    }
    size_t w = 0;
    for (size_t j = 0; j < nc; j++)
        if (st[j] == 1) out[w++] = c[j];
    free(c); free(st);
    return w;
}

static void peak_test(size_t n)
{
    int32_t *x = malloc((n + 1) * 4);
    float *f = malloc((n + 1) * 4);
    uint32_t *o = malloc((n + 1) * 4), *r = malloc((n + 1) * 4);
    int mod = (int)(rnd() % 3);
    for (size_t i = 0; i < n; i++) {
        x[i] = mod == 0 ? (int32_t)(rnd() % 1000) : mod == 1 ? (int32_t)(rnd() % 4) : (int32_t)((rnd() % 100) < 3 ? 500 + rnd() % 50 : rnd() % 100);
        f[i] = (float)x[i];
    }
    int32_t thr = (int32_t)(rnd() % 600) - 50;
    size_t md = rnd() % 6 == 0 ? 0 : 1 + rnd() % 20, maxp = rnd() % 4 == 0 ? 1 + rnd() % 5 : n + 1;
    for (int circ = 0; circ < 2; circ++) {
        size_t e = ref_peaks(x, n, thr, md, circ, r, maxp);
        size_t g = dsp_search_peaks_i32(x, n, thr, md, circ ? DSP_SEARCH_CIRCULAR : 0, o, maxp);
        CHECK(g == e && !memcmp(o, r, e * 4), "peaks_i32 n=%zu thr=%d md=%zu circ=%d got %zu want %zu", n, thr, md, circ, g, e);
        g = dsp_search_peaks_f32(f, n, (float)thr, md, circ ? DSP_SEARCH_CIRCULAR : 0, o, maxp);
        CHECK(g == e && !memcmp(o, r, e * 4), "peaks_f32 n=%zu", n);
    }
    /* crossings */
    size_t ec = 0;
    for (size_t i = 1; i < n; i++)
        if (x[i - 1] < thr && x[i] >= thr) r[ec++] = (uint32_t)i;
    size_t gc = dsp_search_crossings_i32(x, n, thr, o, n + 1);
    CHECK(gc == ec && !memcmp(o, r, ec * 4), "crossings");
    /* histograms */
    uint32_t hh[256], eh[256] = {0};
    uint8_t *b8 = malloc(n + 1);
    for (size_t i = 0; i < n; i++) { b8[i] = (uint8_t)x[i]; eh[b8[i]]++; }
    dsp_search_hist_u8(b8, n, hh);
    CHECK(!memcmp(hh, eh, sizeof hh), "hist_u8");
    int16_t *h16 = malloc((n + 1) * 2);
    uint32_t hb[16], eb[16] = {0};
    for (size_t i = 0; i < n; i++) {
        h16[i] = (int16_t)rnd();
        int32_t bb = (h16[i] + 1000) >> 10;
        eb[bb < 0 ? 0 : bb > 15 ? 15 : bb]++;
    }
    dsp_search_hist_i16(h16, n, -1000, 10, 16, hb);
    CHECK(!memcmp(hb, eb, sizeof hb), "hist_i16");
    free(b8); free(h16);
    free(x); free(f); free(o); free(r);
}

static void run_all(void)
{
    for (int n = 2; n <= 8; n++)
        perms(n);
    for (int n = 2; n <= 64; n++)
        zero_one(n);
    for (size_t n = 0; n <= 140; n++)
        for (int d = 0; d < ND; d++) {
            sort_all(n, d);
            if (n % 3 == 0)
                pairs_all(n, d);
        }
    size_t big[] = {255, 256, 257, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 10007, 65537, 300000};
    for (size_t i = 0; i < sizeof big / sizeof *big; i++) {
        if (quick && big[i] > 70000)
            continue;
        for (int d = 0; d < ND; d++) {
            sort_all(big[i], d);
            if (big[i] < 20000)
                pairs_all(big[i], d);
        }
    }
    for (size_t n = 0; n < 300; n += 1 + n / 8)
        for (int d = 0; d < ND; d++) {
            topk_test(n, d);
            nth_test(n, d);
        }
    for (int d = 0; d < ND; d++) {
        topk_test(5000, d);
        nth_test(5000, d);
        if (!quick)
            nth_test(100000, d);
    }
    quantile_infinity_test();
    lbest_test();
    for (int i = 0; i < 2000; i++)
        merge_test(rnd() % (i < 200 ? 40 : 3000), rnd() % (i < 200 ? 40 : 3000));
    for (size_t n = 0; n < 400; n++)
        search_test(n);
    search_test(10000);
    search_test(100003);
    for (size_t n = 0; n < 300; n++)
        peak_test(n);
    peak_test(5000);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *only = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "quick"))
            quick = 1;
        else
            only = argv[i];          /* a55, a78 or scalar: test one variant */
    (void)only;
    }
#ifdef PUBLIC_ONLY
    printf("variant %s\n", dsp_sort_variant());
    run_all();
#else
    static const int vs[] = {DSP_SORT_VARIANT_SCALAR, DSP_SORT_VARIANT_INORDER, DSP_SORT_VARIANT_OOO};
    for (int i = 0; i < 3; i++) {
        dsp_sort_set_variant(vs[i]);
        const char *name = dsp_sort_variant();
        if (i > 0 && !strcmp(name, "scalar"))
            break;                       /* no NEON variants on this target */
        if (only && strcmp(only, name))
            continue;
        printf("variant %s\n", name);
        int f0 = fails;
        run_all();
        printf("  %s\n", fails == f0 ? "ok" : "FAILED");
    }
#endif
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails);
    return fails != 0;
}
