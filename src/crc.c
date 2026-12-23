/* CRC, TS 38.212 5.1, MSB first.
 *
 * Leading zero bits do not change a CRC with zero initial value, so every
 * input is padded at the front to whole bytes (table path) or whole
 * 128-bit blocks (carry-less multiply path); no bit-serial step is left.
 *
 * Carry-less multiply path (Arm PMULL, x86 PCLMULQDQ; chosen at run time):
 * the message is folded 128 bits at a time, X <- X_hi * (x^192 mod P) +
 * X_lo * (x^128 mod P) + next block, which keeps X congruent to the message
 * mod P. Bit-per-byte input is packed to a 128-bit block in registers on
 * the fly. The last X is folded to 64 bits and Barrett-reduced. Packed
 * input runs four such chains 512 bits apart.
 *
 * Table path (no carry-less multiply, scalar builds): slicing-by-8.
 * All tables and constants are const (src/crc_tables.c). */
#include <string.h>
#include "nr5g/nr5g.h"
#include "simd.h"
#include "crc_int.h"

#if NR5G_NEON && defined(__aarch64__)
#if defined(__linux__) && !defined(__ARM_FEATURE_AES)
#include <sys/auxv.h>
#endif
#define CRC_PMULL 1
#else
#define CRC_PMULL 0
#endif
#if NR5G_SSE && defined(__x86_64__)
#define CRC_PCLMUL 1
#else
#define CRC_PCLMUL 0
#endif

static const struct { uint32_t poly; int len; } crc_def[] = {
    [NR5G_CRC24A] = {0x864CFB, 24}, [NR5G_CRC24B] = {0x800063, 24},
    [NR5G_CRC24C] = {0xB2B117, 24}, [NR5G_CRC16]  = {0x1021, 16},
    [NR5G_CRC11]  = {0x621, 11},    [NR5G_CRC6]   = {0x21, 6},
};

#define crc_tab nr5g_crc_tab
#define crc_k nr5g_crc_k
int nr5g_crc_clmul = CRC_PMULL || CRC_PCLMUL ? -1 : 0;

/* All tables are const; only the CPU feature probe is lazy, and it is an
 * idempotent relaxed-atomic store. */
static inline int use_clmul(void)
{
    int c = __atomic_load_n(&nr5g_crc_clmul, __ATOMIC_RELAXED);
    if (c < 0) {
        c = 0;
#if CRC_PMULL && defined(__ARM_FEATURE_AES)
        c = 1;
#elif CRC_PMULL && defined(__linux__)
        c = (getauxval(AT_HWCAP) & HWCAP_PMULL) != 0;
#elif CRC_PCLMUL
        c = __builtin_cpu_supports("pclmul");
#endif
        __atomic_store_n(&nr5g_crc_clmul, c, __ATOMIC_RELAXED);
    }
    return c;
}

int nr5g_crc_len(enum nr5g_crc_type t) { return crc_def[t].len; }

static inline uint32_t load_be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

/* Table path: left-aligned register r over n bytes. */
static uint32_t crc_bytes(int t, uint32_t r, const uint8_t *p, size_t n)
{
    const uint32_t (*T)[256] = crc_tab[t];
    for (; n >= 8; n -= 8, p += 8) {
        uint32_t a = r ^ load_be32(p), b = load_be32(p + 4);
        r = T[7][a >> 24] ^ T[6][a >> 16 & 255] ^ T[5][a >> 8 & 255] ^ T[4][a & 255] ^
            T[3][b >> 24] ^ T[2][b >> 16 & 255] ^ T[1][b >> 8 & 255] ^ T[0][b & 255];
    }
    for (; n; n--)
        r = (r << 8) ^ T[0][(r >> 24) ^ *p++];
    return r;
}

static uint32_t crc_bits_tab(int t, const uint8_t *bits, size_t n)
{
    size_t lead = n & 7;
    uint32_t r = 0;
    uint8_t buf[256];
    if (lead) {
        unsigned v = 0;
        for (size_t i = 0; i < lead; i++)
            v = v << 1 | (bits[i] & 1);
        r = crc_bytes(t, 0, (const uint8_t[]){(uint8_t)v}, 1);
        bits += lead;
        n -= lead;
    }
    while (n) {
        size_t nb = n / 8 > sizeof buf ? sizeof buf : n / 8;
        nr5g_pack(bits, buf, nb * 8);
        r = crc_bytes(t, r, buf, nb);
        bits += nb * 8;
        n -= nb * 8;
    }
    return r;
}

#if CRC_PMULL
#define CLMUL_FN __attribute__((target("+aes")))
typedef uint64x2_t blk;

/* 128 bits (one per byte, 0/1, in v[0..7]) -> 16 bytes in memory order,
 * each LSB first: the block bit-reflected, first bit at bit 0. */
static inline uint8x16_t tree128(const uint8x16_t *v)
{
    uint8x16_t a0 = vpaddq_u8(v[0], v[1]), a1 = vpaddq_u8(v[2], v[3]);
    uint8x16_t a2 = vpaddq_u8(v[4], v[5]), a3 = vpaddq_u8(v[6], v[7]);
    return vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(a2, a3));
}

static inline void load128(uint8x16_t *v, const uint8_t *b, int8x16_t sh)
{
    for (int k = 0; k < 8; k++)
        v[k] = vshlq_u8(vld1q_u8(b + 16 * k), sh);
}

static const uint8_t rev_tab[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};

/* X * x^D + d, with k = {x^D mod P, x^(D+64) mod P}. */
CLMUL_FN static inline blk fold(blk x, poly64x2_t k, uint8x16_t d)
{
    poly128_t lo = vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(x), 0), vgetq_lane_p64(k, 0));
    poly128_t hi = vmull_high_p64(vreinterpretq_p64_u64(x), k);
    return veorq_u64(veorq_u64(vreinterpretq_u64_p128(lo), vreinterpretq_u64_p128(hi)),
                     vreinterpretq_u64_u8(d));
}

static inline poly64x2_t kpair(uint64_t a, uint64_t b)
{
    return vreinterpretq_p64_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b)));
}

/* X (congruent to the message mod P) -> CRC, all in vector registers:
 * z = X_hi * (x^64 mod P), y = z_hi * (x^64 mod P) + z_lo + X_lo (< 64 bits),
 * Barrett: q = y + floor(y * mu / x^64), crc = low L bits of q * P, with
 * q * P = y * P + floor(y * mu / x^64) * P to skip a lane move. */
CLMUL_FN static uint32_t clmul_finish(int t, blk x)
{
    const struct nr5g_crc_k *c = &crc_k[t];
    poly64x2_t kk = vreinterpretq_p64_u64(vdupq_n_u64(c->k64));
    poly64x2_t pp = vreinterpretq_p64_u64(vdupq_n_u64(c->poly));
    uint64x2_t z = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(x), kk));
    uint64x2_t w = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(z), kk));
    uint64x2_t y = veorq_u64(w, veorq_u64(z, x));
    poly64_t y0 = vgetq_lane_p64(vreinterpretq_p64_u64(y), 0);
    uint64x2_t tq = vreinterpretq_u64_p128(vmull_p64(y0, (poly64_t)c->mu));
    uint64x2_t r = veorq_u64(vreinterpretq_u64_p128(vmull_p64(y0, (poly64_t)c->poly)),
                             vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(tq), pp)));
    return (uint32_t)vgetq_lane_u64(r, 0) & ((1u << crc_def[t].len) - 1);
}

/* Bit-per-byte input is folded bit-reflected (register bit j = x^(127-j)),
 * which the pack tree yields directly: clmul of two reflected 64-bit
 * values is the reflected product times x, so the constants are
 * x^191 and x^127 mod P. The next block's loads overlap the current fold. */
CLMUL_FN static uint32_t crc_bits_clmul(int t, const uint8_t *bits, size_t n)
{
    static const int8_t shv[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    int8x16_t sh = vld1q_s8(shv);
    poly64x2_t k = kpair(crc_k[t].kr191, crc_k[t].kr127);
    size_t nblk = (n + 127) / 128, lead = n - (nblk - 1) * 128;
    uint8x16_t v[8];
    if (lead < 128) {
        uint8_t tmp[128];
        memset(tmp, 0, sizeof tmp);
        memcpy(tmp + 128 - lead, bits, lead);
        load128(v, tmp, sh);
    } else {
        load128(v, bits, sh);
    }
    blk x = vreinterpretq_u64_u8(tree128(v));
    bits += lead;
    if (nblk > 1) {
        load128(v, bits, sh);
        if (nblk > 2) {
            /* Hand-scheduled for the in-order A55: one q-form op per cycle
             * in the first issue slot, the next block's loads beside them
             * (19 cycles per 128 bits under llvm-mca, 33 as compiled). */
            uint64_t cnt = nblk - 2;
            uint8x16_t a0, a1, a2, a3, p0, p1;
            __asm__("1:\n\t"
                    "addp %[a0].16b, %[s0].16b, %[s1].16b\n\t"
                    "ldr %q[s0], [%[p], #128]\n\t"
                    "addp %[a2].16b, %[s4].16b, %[s5].16b\n\t"
                    "ldr %q[s1], [%[p], #144]\n\t"
                    "addp %[a1].16b, %[s2].16b, %[s3].16b\n\t"
                    "ldr %q[s3], [%[p], #176]\n\t"
                    "addp %[a3].16b, %[s6].16b, %[s7].16b\n\t"
                    "ldr %q[s6], [%[p], #224]\n\t"
                    "ushl %[s1].16b, %[s1].16b, %[sh].16b\n\t"
                    "ldr %q[s5], [%[p], #208]\n\t"
                    "ushl %[s3].16b, %[s3].16b, %[sh].16b\n\t"
                    "ldr %q[s4], [%[p], #192]\n\t"
                    "ushl %[s6].16b, %[s6].16b, %[sh].16b\n\t"
                    "ldr %q[s2], [%[p], #160]\n\t"
                    "pmull2 %[p1].1q, %[x].2d, %[k].2d\n\t"
                    "pmull %[p0].1q, %[x].1d, %[k].1d\n\t"
                    "addp %[a2].16b, %[a2].16b, %[a3].16b\n\t"
                    "ldr %q[s7], [%[p], #240]\n\t"
                    "ushl %[s2].16b, %[s2].16b, %[sh].16b\n\t"
                    "ushl %[s4].16b, %[s4].16b, %[sh].16b\n\t"
                    "addp %[a0].16b, %[a0].16b, %[a1].16b\n\t"
                    "ushl %[s5].16b, %[s5].16b, %[sh].16b\n\t"
                    "add %[p], %[p], #128\n\t"
                    "ushl %[s0].16b, %[s0].16b, %[sh].16b\n\t"
                    "subs %[n], %[n], #1\n\t"
                    "addp %[a0].16b, %[a0].16b, %[a2].16b\n\t"
                    "ushl %[s7].16b, %[s7].16b, %[sh].16b\n\t"
                    "eor %[p0].16b, %[p0].16b, %[p1].16b\n\t"
                    "eor %[x].16b, %[p0].16b, %[a0].16b\n\t"
                    "b.ne 1b"
                    : [x] "+w"(x), [s0] "+w"(v[0]), [s1] "+w"(v[1]), [s2] "+w"(v[2]),
                      [s3] "+w"(v[3]), [s4] "+w"(v[4]), [s5] "+w"(v[5]), [s6] "+w"(v[6]),
                      [s7] "+w"(v[7]), [p] "+r"(bits), [n] "+r"(cnt), [a0] "=&w"(a0),
                      [a1] "=&w"(a1), [a2] "=&w"(a2), [a3] "=&w"(a3), [p0] "=&w"(p0),
                      [p1] "=&w"(p1)
                    : [k] "w"(k), [sh] "w"(sh)
                    : "memory", "cc");
        }
        x = fold(x, k, tree128(v));
    }
    /* Back to plain order: reverse the bits of each byte, then the bytes. */
    x = vreinterpretq_u64_u8(vqtbl1q_u8(vrbitq_u8(vreinterpretq_u8_u64(x)), vld1q_u8(rev_tab)));
    return clmul_finish(t, x);
}

CLMUL_FN static uint32_t crc_packed_clmul(int t, const uint8_t *p, size_t n)
{
    uint8x16_t rev = vld1q_u8(rev_tab);
    poly64x2_t k = kpair(crc_k[t].k128, crc_k[t].k192);
    size_t nblk = (n + 15) / 16, lead = n - (nblk - 1) * 16;
    blk x;
    if (lead < 16) {
        uint8_t tmp[16];
        memset(tmp, 0, sizeof tmp);
        memcpy(tmp + 16 - lead, p, lead);
        x = vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(tmp), rev));
    } else {
        x = vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(p), rev));
    }
    p += lead;
    nblk--;
    if (nblk >= 7) {
        poly64x2_t k4 = kpair(crc_k[t].k512, crc_k[t].k576);
        blk x1 = vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(p), rev));
        blk x2 = vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(p + 16), rev));
        blk x3 = vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(p + 32), rev));
        p += 48;
        nblk -= 3;
        /* nblk >= 4 here. The asm loop folds one 64-byte group and loads
         * the next, ordered so that short ops rarely wait on in-order
         * retirement behind PMULL/TBL (27 cycles per 64 bytes under
         * llvm-mca, 33 as compiled; 8 PMULL at 2 cycles each bound it). */
        uint8x16_t r0 = vld1q_u8(p), r1 = vld1q_u8(p + 16);
        uint8x16_t r2 = vld1q_u8(p + 32), r3 = vld1q_u8(p + 48);
        uint64_t cnt = nblk / 4 - 1;
        nblk -= 4 * (cnt + 1);
        if (cnt) {
            uint8x16_t p0, p1, p2, p3, q0, q1, q2, q3;
            __asm__("1:\n\t"
                    "tbl %[r0].16b, {%[r0].16b}, %[rev].16b\n\t"
                    "tbl %[r2].16b, {%[r2].16b}, %[rev].16b\n\t"
                    "pmull %[p0].1q, %[x0].1d, %[k].1d\n\t"
                    "pmull2 %[q0].1q, %[x0].2d, %[k].2d\n\t"
                    "pmull2 %[q1].1q, %[x1].2d, %[k].2d\n\t"
                    "pmull2 %[q3].1q, %[x3].2d, %[k].2d\n\t"
                    "pmull2 %[q2].1q, %[x2].2d, %[k].2d\n\t"
                    "tbl %[r3].16b, {%[r3].16b}, %[rev].16b\n\t"
                    "pmull %[p3].1q, %[x3].1d, %[k].1d\n\t"
                    "pmull %[p1].1q, %[x1].1d, %[k].1d\n\t"
                    "tbl %[r1].16b, {%[r1].16b}, %[rev].16b\n\t"
                    "pmull %[p2].1q, %[x2].1d, %[k].1d\n\t"
                    "subs %[n], %[n], #1\n\t"
                    "eor %[x0].16b, %[p0].16b, %[q0].16b\n\t"
                    "eor %[x1].16b, %[p1].16b, %[q1].16b\n\t"
                    "eor %[x3].16b, %[p3].16b, %[q3].16b\n\t"
                    "eor %[x3].16b, %[x3].16b, %[r3].16b\n\t"
                    "eor %[x0].16b, %[x0].16b, %[r0].16b\n\t"
                    "eor %[x1].16b, %[x1].16b, %[r1].16b\n\t"
                    "eor %[x2].16b, %[p2].16b, %[q2].16b\n\t"
                    "eor %[x2].16b, %[x2].16b, %[r2].16b\n\t"
                    "ldr %q[r3], [%[p], #112]\n\t"
                    "ldr %q[r1], [%[p], #80]\n\t"
                    "ldr %q[r0], [%[p], #64]\n\t"
                    "ldr %q[r2], [%[p], #96]\n\t"
                    "add %[p], %[p], #64\n\t"
                    "b.ne 1b"
                    : [x0] "+w"(x), [x1] "+w"(x1), [x2] "+w"(x2), [x3] "+w"(x3),
                      [r0] "+w"(r0), [r1] "+w"(r1), [r2] "+w"(r2), [r3] "+w"(r3),
                      [p] "+r"(p), [n] "+r"(cnt), [p0] "=&w"(p0), [p1] "=&w"(p1),
                      [p2] "=&w"(p2), [p3] "=&w"(p3), [q0] "=&w"(q0), [q1] "=&w"(q1),
                      [q2] "=&w"(q2), [q3] "=&w"(q3)
                    : [k] "w"(k4), [rev] "w"(rev)
                    : "memory", "cc");
        }
        x = fold(x, k4, vqtbl1q_u8(r0, rev));
        x1 = fold(x1, k4, vqtbl1q_u8(r1, rev));
        x2 = fold(x2, k4, vqtbl1q_u8(r2, rev));
        x3 = fold(x3, k4, vqtbl1q_u8(r3, rev));
        p += 64;
        x = fold(x, k, vreinterpretq_u8_u64(x1));
        x = fold(x, k, vreinterpretq_u8_u64(x2));
        x = fold(x, k, vreinterpretq_u8_u64(x3));
    }
    for (; nblk; nblk--, p += 16)
        x = fold(x, k, vqtbl1q_u8(vld1q_u8(p), rev));
    return clmul_finish(t, x);
}
#endif /* CRC_PMULL */

#if CRC_PCLMUL
#define CLMUL_FN __attribute__((target("pclmul,sse4.1")))
typedef __m128i blk;

/* 128 bits (one per byte, 0/1) -> 128-bit block, first bit at bit 127. */
static inline uint32_t pack32(const uint8_t *b)
{
#ifdef __AVX2__
    const __m256i rev = _mm256_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
                                         15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i *)b), 7);
    uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_shuffle_epi8(v, rev));
#else
    const __m128i rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    uint32_t m0 = (uint32_t)_mm_movemask_epi8(_mm_shuffle_epi8(
        _mm_slli_epi16(_mm_loadu_si128((const __m128i *)b), 7), rev));
    uint32_t m1 = (uint32_t)_mm_movemask_epi8(_mm_shuffle_epi8(
        _mm_slli_epi16(_mm_loadu_si128((const __m128i *)(b + 16)), 7), rev));
    uint32_t m = m0 | m1 << 16;
#endif
    return m << 16 | m >> 16;
}

static inline __m128i pack128(const uint8_t *b)
{
    uint64_t hi = (uint64_t)pack32(b) << 32 | pack32(b + 32);
    uint64_t lo = (uint64_t)pack32(b + 64) << 32 | pack32(b + 96);
    return _mm_set_epi64x((long long)hi, (long long)lo);
}

static inline __m128i load_rev(const uint8_t *p)
{
    const __m128i rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    return _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), rev);
}

/* X * x^D + d, with k = {lo: x^D mod P, hi: x^(D+64) mod P}. */
CLMUL_FN static inline __m128i fold(__m128i x, __m128i k, __m128i d)
{
    return _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x, k, 0x00),
                                       _mm_clmulepi64_si128(x, k, 0x11)), d);
}

static inline __m128i kpair(uint64_t a, uint64_t b) { return _mm_set_epi64x((long long)b, (long long)a); }

CLMUL_FN static inline uint64_t clmul64(uint64_t a, uint64_t b, int hi)
{
    __m128i r = _mm_clmulepi64_si128(_mm_cvtsi64_si128((long long)a), _mm_cvtsi64_si128((long long)b), 0);
    return hi ? (uint64_t)_mm_extract_epi64(r, 1) : (uint64_t)_mm_cvtsi128_si64(r);
}

CLMUL_FN static uint32_t clmul_finish(int t, __m128i x)
{
    uint64_t k64 = crc_k[t].k64;
    uint64_t xh = (uint64_t)_mm_extract_epi64(x, 1), xl = (uint64_t)_mm_cvtsi128_si64(x);
    uint64_t zl = clmul64(xh, k64, 0) ^ xl, zh = clmul64(xh, k64, 1);
    uint64_t y = clmul64(zh, k64, 0) ^ zl;
    uint64_t q = y ^ clmul64(y, crc_k[t].mu, 1);
    return (uint32_t)clmul64(q, crc_k[t].poly, 0) & ((1u << crc_def[t].len) - 1);
}

CLMUL_FN static uint32_t crc_bits_clmul(int t, const uint8_t *bits, size_t n)
{
    __m128i k = kpair(crc_k[t].k128, crc_k[t].k192);
    size_t nblk = (n + 127) / 128, lead = n - (nblk - 1) * 128;
    __m128i x;
    if (lead < 128) {
        uint8_t tmp[128];
        memset(tmp, 0, sizeof tmp);
        memcpy(tmp + 128 - lead, bits, lead);
        x = pack128(tmp);
    } else {
        x = pack128(bits);
    }
    bits += lead;
    for (size_t i = 1; i < nblk; i++, bits += 128)
        x = fold(x, k, pack128(bits));
    return clmul_finish(t, x);
}

CLMUL_FN static uint32_t crc_packed_clmul(int t, const uint8_t *p, size_t n)
{
    __m128i k = kpair(crc_k[t].k128, crc_k[t].k192);
    size_t nblk = (n + 15) / 16, lead = n - (nblk - 1) * 16;
    __m128i x;
    if (lead < 16) {
        uint8_t tmp[16];
        memset(tmp, 0, sizeof tmp);
        memcpy(tmp + 16 - lead, p, lead);
        x = load_rev(tmp);
    } else {
        x = load_rev(p);
    }
    p += lead;
    nblk--;
    if (nblk >= 7) {
        __m128i k4 = kpair(crc_k[t].k512, crc_k[t].k576);
        __m128i x1 = load_rev(p), x2 = load_rev(p + 16), x3 = load_rev(p + 32);
        p += 48;
        nblk -= 3;
        for (; nblk >= 4; nblk -= 4, p += 64) {
            x = fold(x, k4, load_rev(p));
            x1 = fold(x1, k4, load_rev(p + 16));
            x2 = fold(x2, k4, load_rev(p + 32));
            x3 = fold(x3, k4, load_rev(p + 48));
        }
        x = fold(x, k, x1);
        x = fold(x, k, x2);
        x = fold(x, k, x3);
    }
    for (; nblk; nblk--, p += 16)
        x = fold(x, k, load_rev(p));
    return clmul_finish(t, x);
}
#endif /* CRC_PCLMUL */

uint32_t nr5g_crc_packed(enum nr5g_crc_type t, const uint8_t *bytes, size_t n)
{
    if (!n)
        return 0;
#if CRC_PMULL || CRC_PCLMUL
    if (use_clmul())
        return crc_packed_clmul(t, bytes, n);
#endif
    return crc_bytes(t, 0, bytes, n) >> (32 - crc_def[t].len);
}

uint32_t nr5g_crc(enum nr5g_crc_type t, const uint8_t *bits, size_t n)
{
    if (!n)
        return 0;
#if CRC_PMULL || CRC_PCLMUL
    if (use_clmul())
        return crc_bits_clmul(t, bits, n);
#endif
    return crc_bits_tab(t, bits, n) >> (32 - crc_def[t].len);
}

int nr5g_crc_attach(enum nr5g_crc_type t, uint8_t *bits, size_t n)
{
    int L = crc_def[t].len;
    uint32_t c = nr5g_crc(t, bits, n);
    for (int i = 0; i < L; i++)
        bits[n + i] = (c >> (L - 1 - i)) & 1;
    return L;
}
