/* DVB-S2/S2X FEC: BCH (EN 302 307-1 5.3.1) and LDPC (5.3.2).
 *
 * The LDPC code is decoded as a quasi-cyclic code with Z = 360: parity
 * accumulator address a of information group g lands in row group a mod q
 * with circulant shift (360 - a / q) mod 360; parity bit c = q t + v is
 * column group K/360 + v, position t. The staircase then consists of
 * identity blocks plus, in row group 0, a shift-359 block whose check 0
 * entry is missing (handled by the decoder's fix_row/fix_edge).
 */
#include <stdlib.h>
#include <string.h>
#include "dvb/dvb.h"
#include "ldpc_dec_int.h"
#include "dvb_int.h"
#include "pbits.h"
#if NR5G_NEON && defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#define BCH_PMULL 1
#ifdef __clang__
#define BCH_PMULL_TARGET "aes"
#else
#define BCH_PMULL_TARGET "+aes"
#endif
#else
#define BCH_PMULL 0
#endif

const struct dvb_code *dvb_code_find(int std, int frame, int num, int den)
{
    for (int i = 0; i < DVB_NCODES; i++) {
        const struct dvb_code *c = &dvb_codes[i];
        if (c->std == std && c->frame == frame && c->num == num && c->den == den)
            return c;
    }
    return NULL;
}

/* ---- BCH ----
 * Encoder and receiver remainder: an MSB-first LFSR on packed bits, 16
 * bits per step with two 256-entry tables (byte b times x^D and x^(D+8)
 * mod g). The register is left-aligned in W = 2 or 3 64-bit words, so the
 * next input bits are XORed straight into its top. */

static int bch_deg(const struct dvb_code *code) { return code->Nbch - code->Kbch; }

struct bch_tab {
    int D, W;
    uint64_t t0[256][4], t1[256][4];            /* [3] unused (32-byte rows) */
    uint64_t g[3];                              /* g without x^D, left-aligned */
    uint64_t kf[3][4], kf2[3][4];                          /* x^e mod g, e = 256 + 64 i: piece j
                                                   (bits 64 j ..) of e index i; kf2:
                                                   e = 512 + 64 i */
};
static struct bch_tab *bch_tabs[3][13];         /* per frame size and t */

/* One input bit (bit-serial step) on a left-aligned register. */
static inline void bch_bit(const struct bch_tab *tb, uint64_t s[3], unsigned bit)
{
    uint64_t fb = (s[0] >> 63 ^ bit) & 1, m = 0 - fb;
    s[0] = (s[0] << 1 | s[1] >> 63) ^ (tb->g[0] & m);
    s[1] = (s[1] << 1 | s[2] >> 63) ^ (tb->g[1] & m);
    s[2] = (s[2] << 1) ^ (tb->g[2] & m);
}

static const struct bch_tab *bch_tab(const struct dvb_code *code)
{
    struct bch_tab **slot = &bch_tabs[code->frame][code->t];
    struct bch_tab *tb = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (tb)
        return tb;
    tb = calloc(1, sizeof *tb);
    const int D = bch_deg(code), W = D > 128 ? 3 : 2, sh = 64 * W - D;
    tb->D = D;
    tb->W = W;
    /* g mod x^D, bit i = x^i, shifted up by sh into words (word 0 high). */
    uint64_t g[4] = {code->g[0], code->g[1], code->g[2], code->g[3]};
    g[D / 64] &= ~(1ull << (D % 64));
    for (int i = 0; i < D; i++)
        if (g[i / 64] >> (i % 64) & 1) {
            int b = i + sh;                     /* bit position in the W-word register */
            tb->g[W - 1 - b / 64] |= 1ull << (b % 64);
        }
    for (int b = 0; b < 256; b++)
        for (int k = 0; k < 2; k++) {
            uint64_t s[3] = {0, 0, 0};
            for (int i = 7; i >= 0; i--)
                bch_bit(tb, s, b >> i & 1);
            if (k)
                for (int i = 0; i < 8; i++)
                    bch_bit(tb, s, 0);
            memcpy(k ? tb->t1[b] : tb->t0[b], s, sizeof s);
        }
    /* Folding constants x^e mod g (bit i = x^i), e = 256, 320, 384, 448. */
    {
        uint64_t x[3] = {1, 0, 0};
        for (int e = 1; e <= 704; e++) {
            int top = (int)(x[(D - 1) / 64] >> ((D - 1) % 64) & 1);
            x[2] = x[2] << 1 | x[1] >> 63;
            x[1] = x[1] << 1 | x[0] >> 63;
            x[0] <<= 1;
            if (D < 192)
                x[D / 64] &= (1ull << (D % 64)) - 1;
            if (top)
                for (int w = 0; w < 3; w++)
                    x[w] ^= g[w];
            if (e >= 256 && e < 512 && e % 64 == 0)
                for (int j = 0; j < 3; j++)
                    tb->kf[j][(e - 256) / 64] = x[j];
            if (e >= 512 && e % 64 == 0)
                for (int j = 0; j < 3; j++)
                    tb->kf2[j][(e - 512) / 64] = x[j];
        }
    }
    struct bch_tab *expect = NULL;
    if (!__atomic_compare_exchange_n(slot, &expect, tb, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(tb);
        tb = expect;
    }
    return tb;
}

static inline uint64_t be64(const uint8_t *p)
{
    uint64_t w;
    memcpy(&w, p, 8);
    return __builtin_bswap64(w);
}

/* Feed n packed bytes into the register s. */
static void bch_lfsr(const struct bch_tab *tb, const uint8_t *pk, size_t n, uint64_t s[3])
{
    size_t i = 0;
    if (tb->W == 2) {
        uint64_t h = s[0], l = s[1];
        for (; i + 8 <= n; i += 8) {
            h ^= be64(pk + i);
            for (int k = 0; k < 4; k++) {
                const uint64_t *x = tb->t1[h >> 56], *y = tb->t0[h >> 48 & 0xff];
                h = (h << 16 | l >> 48) ^ x[0] ^ y[0];
                l = (l << 16) ^ x[1] ^ y[1];
            }
        }
        for (; i < n; i++) {
            const uint64_t *y = tb->t0[(h >> 56) ^ pk[i]];
            h = (h << 8 | l >> 56) ^ y[0];
            l = (l << 8) ^ y[1];
        }
        s[0] = h, s[1] = l;
    } else {
        uint64_t h = s[0], m = s[1], l = s[2];
        for (; i + 8 <= n; i += 8) {
            h ^= be64(pk + i);
            for (int k = 0; k < 4; k++) {
                const uint64_t *x = tb->t1[h >> 56], *y = tb->t0[h >> 48 & 0xff];
                h = (h << 16 | m >> 48) ^ x[0] ^ y[0];
                m = (m << 16 | l >> 48) ^ x[1] ^ y[1];
                l = (l << 16) ^ x[2] ^ y[2];
            }
        }
        for (; i < n; i++) {
            const uint64_t *y = tb->t0[(h >> 56) ^ pk[i]];
            h = (h << 8 | m >> 56) ^ y[0];
            m = (m << 8 | l >> 56) ^ y[1];
            l = (l << 8) ^ y[2];
        }
        s[0] = h, s[1] = m, s[2] = l;
    }
}

#if BCH_PMULL
void bch_fold_a55(const uint8_t *pk, long npair, uint8x16_t st[4], const poly64x2_t k[6]);

/* One fold step on a 256-bit value (a1 = high 128 bits, a0 = low): the
 * pieces a_i x^(64 i) times x^(E + 64 i) mod g (constants kx: i = 0, 1,
 * ky: i = 2, 3), i.e. A x^E reduced to 256 bits, plus the block (c1, c0). */
__attribute__((target(BCH_PMULL_TARGET))) static inline void
bch_fold1(uint8x16_t *a1, uint8x16_t *a0, const poly64x2_t *kx, const poly64x2_t *ky,
          uint8x16_t c1, uint8x16_t c0)
{
    const uint8x16_t z = vdupq_n_u8(0);
    poly64x2_t p0 = vreinterpretq_p64_u8(*a0), p1 = vreinterpretq_p64_u8(*a1);
    uint8x16_t sj[3];
    for (int j = 0; j < 3; j++) {
        uint8x16_t u = vreinterpretq_u8_p128(vmull_p64(vgetq_lane_p64(p0, 0), vgetq_lane_p64(kx[j], 0)));
        uint8x16_t v = vreinterpretq_u8_p128(vmull_high_p64(p0, kx[j]));
        uint8x16_t w = vreinterpretq_u8_p128(vmull_p64(vgetq_lane_p64(p1, 0), vgetq_lane_p64(ky[j], 0)));
        uint8x16_t x = vreinterpretq_u8_p128(vmull_high_p64(p1, ky[j]));
        sj[j] = veorq_u8(veorq_u8(u, v), veorq_u8(w, x));
    }
    *a0 = veorq_u8(veorq_u8(sj[0], vextq_u8(z, sj[1], 8)), c0);
    *a1 = veorq_u8(veorq_u8(sj[2], vextq_u8(sj[1], z, 8)), c1);
}

/* Carry-less folding (PMULL) over whole 32-byte blocks: a 256-bit value
 * congruent to the processed prefix mod g, A <- A x^256 + block, each 64-bit
 * piece of A multiplied by the matching 192-bit x^e mod g. Two chains over
 * alternate blocks (A <- A x^512 + block) hide the multiply latency; they
 * are joined as A x^256 + B. Returns the bytes consumed; a[] gets the value
 * (32 bytes, MSB first) to finish with the LFSR. n >= 64. */
__attribute__((target(BCH_PMULL_TARGET))) static size_t
bch_fold(const struct bch_tab *tb, const uint8_t *pk, size_t n, uint8_t a[32])
{
    static const uint8_t rvi[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    const uint8x16_t rv = vld1q_u8(rvi);
    poly64x2_t kx[3], ky[3], kx2[3], ky2[3];
    for (int j = 0; j < 3; j++) {
        kx[j] = vreinterpretq_p64_u64(vld1q_u64(&tb->kf[j][0]));     /* e = 256, 320 */
        ky[j] = vreinterpretq_p64_u64(vld1q_u64(&tb->kf[j][2]));     /* e = 384, 448 */
        kx2[j] = vreinterpretq_p64_u64(vld1q_u64(&tb->kf2[j][0]));   /* e = 512, 576 */
        ky2[j] = vreinterpretq_p64_u64(vld1q_u64(&tb->kf2[j][2]));   /* e = 640, 704 */
    }
#define BLK(i, k) vqtbl1q_u8(vld1q_u8(pk + 32 * (i) + 16 * (k)), rv)
    size_t nblk = n / 32;
    uint8x16_t a1 = BLK(0, 0), a0 = BLK(0, 1), b1 = BLK(1, 0), b0 = BLK(1, 1);
    size_t i = 2;
    if (nblk >= 4) {                            /* src/enc_a55.S, scheduled for the A55 */
        uint8x16_t st[4] = {a1, a0, b1, b0};
        const poly64x2_t k[6] = {kx2[0], kx2[1], kx2[2], ky2[0], ky2[1], ky2[2]};
        long np = (long)(nblk - 2) / 2;
        bch_fold_a55(pk + 64, np, st, k);
        a1 = st[0], a0 = st[1], b1 = st[2], b0 = st[3];
        i += 2 * (size_t)np;
    }
    bch_fold1(&a1, &a0, kx, ky, b1, b0);
    if (i < nblk)
        bch_fold1(&a1, &a0, kx, ky, BLK(i, 0), BLK(i, 1));
#undef BLK
    vst1q_u8(a, vqtbl1q_u8(a1, rv));
    vst1q_u8(a + 16, vqtbl1q_u8(a0, rv));
    return 32 * nblk;
}
#endif

/* Register after feeding bits[0..n-1] (one per byte) from zero; cp gets a
 * copy of the bits when non-NULL. */
static void bch_feed(const struct bch_tab *tb, const uint8_t *bits, int n, uint8_t *cp,
                     uint64_t s[3])
{
    uint8_t pk[64800 / 8 + 8] NR5G_ALIGN(16);
    size_t nb = (size_t)n / 8;
    s[0] = s[1] = s[2] = 0;
    pack_bits(bits, nb, pk, cp);
    size_t done = 0;
#if BCH_PMULL
    if (nb >= 64 && (getauxval(AT_HWCAP) & HWCAP_PMULL)) {
        uint8_t a[32];
        done = bch_fold(tb, pk, nb, a);
        bch_lfsr(tb, a, 32, s);
    }
#endif
    bch_lfsr(tb, pk + done, nb - done, s);
    if (tb->W == 2)
        s[2] = 0;
    for (int i = 8 * (int)nb; i < n; i++) {
        bch_bit(tb, s, bits[i]);
        if (cp)
            cp[i] = bits[i];
    }
}

/* Left-aligned bit i of the W-word register (i = 0: top). */
static inline unsigned bch_regbit(const uint64_t s[3], int i)
{
    return s[i / 64] >> (63 - i % 64) & 1;
}

static void bch_encode_len(const struct dvb_code *code, int K, const uint8_t *m, uint8_t *c)
{
    const struct bch_tab *tb = bch_tab(code);
    uint64_t s[3];
    bch_feed(tb, m, K, c, s);
    int i = 0;
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    for (; i + 8 <= tb->D; i += 8) {            /* 8 register bits -> 8 bytes (spread) */
        uint64_t b = s[i / 64] >> (56 - i % 64) & 0xff;
        uint64_t w = ((b * 0x8040201008040201ull) >> 7) & 0x0101010101010101ull;
        memcpy(c + K + i, &w, 8);
    }
#endif
    for (; i < tb->D; i++)
        c[K + i] = (uint8_t)bch_regbit(s, i);
}

/* GF(2^m) log/antilog tables, m = 14, 15, 16. */
static uint16_t *gf_exp[3], *gf_log[3];

static void gf_init(int f)
{
    if (gf_exp[f])
        return;
    int m = f == 0 ? 16 : f == 1 ? 14 : 15, n = (1 << m) - 1;
    uint16_t *ex = malloc(sizeof(uint16_t) * 2 * (n + 1)), *lg = malloc(sizeof(uint16_t) * (n + 1));
    uint32_t x = 1;
    for (int i = 0; i < n; i++) {
        ex[i] = ex[i + n] = x;
        lg[x] = i;
        x <<= 1;
        if (x >> m)
            x ^= dvb_bch_prim[f];
    }
    lg[0] = 0;
    uint16_t *expect = NULL;
    if (__atomic_compare_exchange_n(&gf_log[f], &expect, lg, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        __atomic_store_n(&gf_exp[f], ex, __ATOMIC_RELEASE);
    else
        free(ex), free(lg);
    while (!__atomic_load_n(&gf_exp[f], __ATOMIC_ACQUIRE))
        ;
}

void dvb_bch_encode(const struct dvb_code *code, const uint8_t *m, uint8_t *c)
{
    bch_encode_len(code, code->Kbch, m, c);
}

/* Chien search over positions 0..N-1 for the NT nonzero terms lambda_k
 * (k = dg[], log cl[]) plus lambda_0 = 1; term k at position i is
 * ex[cl - k i mod n]. The logs are kept in [0, 2n) of the doubled table and
 * only decrement by k, with a renormalization every 1024 positions
 * (12 * 1024 < n). A degree-L polynomial has at most L roots, so the search
 * stops at the L-th. Returns the number of roots found (positions in pos). */
static inline __attribute__((always_inline)) int
chien(const uint16_t *ex, int n, int N, int L, const unsigned *cl, const unsigned *dg, int *pos,
      const int NT)
{
    unsigned c[NT], d[NT];
    for (int k = 0; k < NT; k++)
        c[k] = cl[k] + n, d[k] = dg[k];
    int found = 0;
    for (int i0 = 0; i0 < N; i0 += 1024) {
        int i1 = N - i0 < 1024 ? N : i0 + 1024;
        for (int i = i0; i < i1; i++) {
            unsigned v = 1;
            for (int k = 0; k < NT; k++) {
                v ^= ex[c[k]];
                c[k] -= d[k];
            }
            if (__builtin_expect(!v, 0)) {
                pos[found++] = i;
                if (found == L)
                    return found;
            }
        }
        for (int k = 0; k < NT; k++)
            c[k] += c[k] < (unsigned)n ? (unsigned)n : 0;
    }
    return found;
}

/* Decode a (possibly shortened) word of N bits. */
static int bch_decode_len(const struct dvb_code *code, int N, uint8_t *c)
{
    const int D = bch_deg(code), t = code->t, f = code->frame;
    const int m = f == 0 ? 16 : f == 1 ? 14 : 15, n = (1 << m) - 1;
    /* R = received mod g = (first N - D bits) x^D mod g + last D bits. */
    const struct bch_tab *tb = bch_tab(code);
    uint64_t s[3];
    bch_feed(tb, c, N - D, NULL, s);
    int i = 0;
    for (; i + 8 <= D; i += 8) {                /* 8 bits -> one register byte */
        uint64_t w;
        memcpy(&w, c + N - D + i, 8);
        s[i / 64] ^= ((w * 0x8040201008040201ull) >> 56) << (56 - i % 64);
    }
    for (; i < D; i++)
        s[i / 64] ^= (uint64_t)(c[N - D + i] & 1) << (63 - i % 64);
    if (!(s[0] | s[1] | s[2]))
        return 0;
    gf_init(f);
    const uint16_t *ex = gf_exp[f], *lg = gf_log[f];
    /* Syndromes S_j = R(alpha^j), j = 1..2t: odd j from the set bits of R
     * (x^i is register bit D - 1 - i), even j as S_{j/2}^2. */
    int S[2 * 12 + 1], nz = 0;
    uint16_t e1[192];
    for (int i = 0; i < D; i++)
        if (bch_regbit(s, D - 1 - i))
            e1[nz++] = (uint16_t)i;
    for (int j = 1; j <= 2 * t; j++) {
        if (!(j & 1)) {
            int h = S[j / 2];
            S[j] = h ? ex[2 * lg[h]] : 0;
            continue;
        }
        int v = 0;                              /* j i <= 23 * 191 < n: no reduction */
        for (int k = 0; k < nz; k++)
            v ^= ex[j * e1[k]];
        S[j] = v;
    }
    /* Berlekamp-Massey. */
    int L = 0, lam[2 * 12 + 2] = {1}, B[2 * 12 + 2] = {1}, bb = 1, mm = 1;
    for (int k = 1; k <= 2 * t; k++) {
        int dlt = S[k];
        for (int i = 1; i <= L; i++)
            if (lam[i] && S[k - i])
                dlt ^= ex[lg[lam[i]] + lg[S[k - i]]];
        if (!dlt) {
            mm++;
            continue;
        }
        int T[2 * 12 + 2];
        memcpy(T, lam, sizeof T);
        int coef = ex[(lg[dlt] + n - lg[bb]) % n];
        for (int i = 0; i + mm <= 2 * t + 1; i++)
            if (B[i])
                lam[i + mm] ^= ex[lg[coef] + lg[B[i]]];
        if (2 * L <= k - 1) {
            L = k - L;
            memcpy(B, T, sizeof B);
            bb = dlt;
            mm = 1;
        } else {
            mm++;
        }
    }
    if (L > t)
        return -1;
    /* Chien search: error at x^i iff lambda(alpha^-i) = 0, i < N. */
    int pos[12], nt = 0;
    unsigned cl[12], dg[12];
    for (int k = 1; k <= L; k++)
        if (lam[k]) {
            cl[nt] = lg[lam[k]];
            dg[nt++] = (unsigned)k;
        }
    int found;
    switch (nt) {
#define CH(k) case k: found = chien(ex, n, N, L, cl, dg, pos, k); break;
    CH(1) CH(2) CH(3) CH(4) CH(5) CH(6) CH(7) CH(8) CH(9) CH(10) CH(11) CH(12)
#undef CH
    default: found = 0; break;
    }
    if (found != L)
        return -1;
    for (int k = 0; k < found; k++)
        c[N - 1 - pos[k]] ^= 1;
    return found;
}

int dvb_bch_decode(const struct dvb_code *code, uint8_t *c)
{
    return bch_decode_len(code, code->Nbch, c);
}

/* ---- LDPC encoder ----
 * Quasi-cyclic form (see the top of the file): parity row v (bits c = q t + v,
 * t = 0..359) is the XOR of the 360-bit information groups g rotated by
 * the edge shifts, R_v[t] = sum info_g[(t + shift) mod 360]. On packed bits
 * each group is kept as its periodic extension (two periods plus a window),
 * so a rotation is a byte-offset window shifted by shift % 8 bits: three
 * 128-bit load-shift-XOR steps per edge with the row sum in registers. The
 * accumulator p[c] ^= p[c - 1] becomes a prefix over v (Q_v = R_0 ^ .. ^ R_v)
 * plus, for every v, the exclusive bit prefix over t of Q_{q-1}. The output
 * (one bit per byte, c = q t + v) is a transpose: 16x16 byte transposes of
 * the packed rows, then one shift pair per 16 output bytes. */
#define DEB 112                                 /* bytes per extended group */
#define DMAXG 180                               /* K / 360 */
#define DMAXQ 144                               /* q rounded up to 16 */

struct dvb_etab {
    uint16_t rs[DMAXQ + 1];                     /* row v: edges e[rs[v] .. rs[v + 1]) */
    uint8_t empty;                              /* some row has no edge */
    uint32_t e[];                               /* 48 v << 18 | (g DEB + shift / 8) << 3 | shift % 8 */
};
static struct dvb_etab *dvb_etabs[DVB_NCODES];

static const struct dvb_etab *dvb_etab(const struct dvb_code *code)
{
    int idx = code - dvb_codes;
    struct dvb_etab *t = __atomic_load_n(&dvb_etabs[idx], __ATOMIC_ACQUIRE);
    if (t)
        return t;
    const int kb = code->K / 360, q = code->q;
    const uint32_t a0 = dvb_row_off[code->row0], a1 = dvb_row_off[code->row0 + kb];
    t = calloc(1, sizeof *t + sizeof(uint32_t) * (a1 - a0 + 2));   /* + look-ahead pad */
    for (uint32_t j = a0; j < a1; j++)
        t->rs[dvb_addr[j] % q + 1]++;
    for (int v = 0; v < q; v++)
        t->rs[v + 1] += t->rs[v];
    uint16_t fill[DMAXQ];
    memcpy(fill, t->rs, sizeof fill);
    for (int g = 0; g < kb; g++)
        for (uint32_t j = dvb_row_off[code->row0 + g]; j < dvb_row_off[code->row0 + g + 1]; j++) {
            int v = dvb_addr[j] % q, sh = (360 - dvb_addr[j] / q) % 360;
            t->e[fill[v]++] = (uint32_t)(48 * v) << 18 | (uint32_t)(g * DEB + sh / 8) << 3 | sh % 8;
        }
    for (int v = 0; v < q; v++)
        t->empty |= t->rs[v] == t->rs[v + 1];
    struct dvb_etab *expect = NULL;
    if (!__atomic_compare_exchange_n(&dvb_etabs[idx], &expect, t, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE)) {
        free(t);
        t = expect;
    }
    return t;
}

#if NR5G_NEON
/* In place 16x16 byte transpose. */
static inline void tr16(uint8x16_t r[16])
{
    for (int i = 0; i < 16; i += 2) {
        uint8x16x2_t t = vtrnq_u8(r[i], r[i + 1]);
        r[i] = t.val[0], r[i + 1] = t.val[1];
    }
    for (int i = 0; i < 16; i += 4)
        for (int k = 0; k < 2; k++) {
            uint16x8x2_t t = vtrnq_u16(vreinterpretq_u16_u8(r[i + k]), vreinterpretq_u16_u8(r[i + k + 2]));
            r[i + k] = vreinterpretq_u8_u16(t.val[0]), r[i + k + 2] = vreinterpretq_u8_u16(t.val[1]);
        }
    for (int i = 0; i < 16; i += 8)
        for (int k = 0; k < 4; k++) {
            uint32x4x2_t t = vtrnq_u32(vreinterpretq_u32_u8(r[i + k]), vreinterpretq_u32_u8(r[i + k + 4]));
            r[i + k] = vreinterpretq_u8_u32(t.val[0]), r[i + k + 4] = vreinterpretq_u8_u32(t.val[1]);
        }
    for (int k = 0; k < 8; k++) {
        uint64x2_t a = vreinterpretq_u64_u8(r[k]), b = vreinterpretq_u64_u8(r[k + 8]);
        r[k] = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
        r[k + 8] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
    }
}
#elif NR5G_SSE
static inline void tr16(__m128i r[16])
{
    __m128i t[16];
    for (int i = 0; i < 8; i++) {
        t[i] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        t[i + 8] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int h = 0; h < 16; h += 8)
        for (int i = 0; i < 4; i++) {
            r[h + i] = _mm_unpacklo_epi16(t[h + 2 * i], t[h + 2 * i + 1]);
            r[h + i + 4] = _mm_unpackhi_epi16(t[h + 2 * i], t[h + 2 * i + 1]);
        }
    for (int h = 0; h < 16; h += 4)
        for (int i = 0; i < 2; i++) {
            t[h + i] = _mm_unpacklo_epi32(r[h + 2 * i], r[h + 2 * i + 1]);
            t[h + i + 2] = _mm_unpackhi_epi32(r[h + 2 * i], r[h + 2 * i + 1]);
        }
    for (int h = 0; h < 16; h += 2) {
        r[h] = _mm_unpacklo_epi64(t[h], t[h + 1]);
        r[h + 1] = _mm_unpackhi_epi64(t[h], t[h + 1]);
    }
}
#endif

void dvb_ldpc_encode(const struct dvb_code *code, const uint8_t *info, uint8_t *cw)
{
    const int K = code->K, q = code->q, kb = K / 360;
    const struct dvb_etab *et = dvb_etab(code);
    uint8_t pk[DMAXG * 45 + 64] NR5G_ALIGN(16);
    uint8_t ext[DMAXG * DEB] NR5G_ALIGN(16);
    uint8_t rb[DMAXQ * 48] NR5G_ALIGN(16);      /* rows Q_v, 45 bytes used of 48 */
    uint8_t sp[48] NR5G_ALIGN(16);
    uint8_t *p = cw + K;

    pack_bits(info, (size_t)K / 8, pk, cw);
    for (int g = 0; g < kb; g++) {              /* E = x x (first 16 bytes of x) */
        uint8_t *e = ext + g * DEB;
        const uint8_t *s = pk + 45 * g;
#if NR5G_SIMD
        pvec v0 = pv_ld(s), v1 = pv_ld(pv_base(s + 16)), v2 = pv_ld(pv_base(s + 32));
        pv_st(e, v0), pv_st(e + 16, v1), pv_st(e + 32, v2);
        pv_st(e + 45, v0), pv_st(e + 61, v1), pv_st(e + 77, v2);
        pv_st(e + 90, v0);
#else
        memcpy(e, s, 45);
        memcpy(e + 45, s, 45);
        memcpy(e + 90, s, 16);
#endif
    }
    /* Rows R_v, prefix Q_v = R_0 ^ .. ^ R_v: a running sum over the edges in
     * row order, stored at row v after each of its edges. */
    pv_edges(ext, et->e, et->rs[q], rb, 3);
    if (et->empty)
        for (int v = 0; v < q; v++)
            if (et->rs[v] == et->rs[v + 1]) {
                if (v)
                    memcpy(rb + 48 * v, rb + 48 * (v - 1), 48);
                else
                    memset(rb, 0, 48);
            }
    /* sp[t] = XOR of S[t'] for t' < t, S = Q_{q-1} (exclusive bit prefix). */
    {
        const uint8_t *S = rb + 48 * (q - 1);
        unsigned carry = 0;
        for (int j = 0; j < 45; j++) {
            unsigned b = S[j], y = b ^ b >> 1;
            y ^= y >> 2;
            y ^= y >> 4;
            y ^= carry;                         /* carry is 0 or 0xff */
            sp[j] = (uint8_t)(y ^ b);
            carry = y & 1 ? 0xff : 0;
        }
        memset(sp + 45, 0, 3);
    }
    /* Output c = q t + v: bit t of row v, XOR sp[t]. */
#if NR5G_SIMD
    const int nb = (q + 15) / 16;
    uint8_t tb[48 * DMAXQ] NR5G_ALIGN(16);      /* tb[j * DMAXQ + v] = byte j of row v */
    for (int v = q; v < 16 * nb; v++)
        memset(rb + 48 * v, 0, 48);
    for (int vb = 0; vb < nb; vb++)
        for (int jb = 0; jb < 3; jb++) {
            pvec r[16];
            for (int i = 0; i < 16; i++)
                r[i] = pv_ld(rb + 48 * (16 * vb + i) + 16 * jb);
            tr16(r);
            for (int i = 0; i < 16; i++)
                pv_st(tb + (16 * jb + i) * DMAXQ + 16 * vb, r[i]);
        }
    uint8_t last[16];
    const uint8_t *pe = p + 360 * q;
    for (int j = 0; j < 45; j++) {
        pvec tv[DMAXQ / 16];
#if NR5G_NEON
        uint8x16_t s = vdupq_n_u8(sp[j]);
#else
        __m128i s = _mm_set1_epi8((char)sp[j]), one = _mm_set1_epi8(1);
#endif
        for (int vb = 0; vb < nb; vb++)
            tv[vb] = pv_xor(pv_ld(tb + j * DMAXQ + 16 * vb), s);
        uint8_t *o = p + (size_t)q * 8 * j;
#if NR5G_NEON
#define DBIT(i) (i ? vshrq_n_u8(vshlq_n_u8(tv[vb], i), 7) : vshrq_n_u8(tv[vb], 7))
#else
#define DBIT(i) _mm_and_si128(_mm_srli_epi16(tv[vb], 7 - i), one)
#endif
#define DROW(i)                                                                                    \
        for (int vb = nb - 1; vb >= 0; vb--)                                                       \
            pv_st(o + q * i + 16 * vb, DBIT(i));
#define DROWC(i)                                                                                   \
        for (int vb = nb - 1; vb >= 0; vb--) {                                                     \
            if (o + q * i + 16 * vb + 16 > pe) {        /* would pass the end */                  \
                pv_st(last, DBIT(i));                                                              \
                memcpy(o + q * i + 16 * vb, last, (size_t)(pe - (o + q * i + 16 * vb)));          \
            } else                                                                                 \
                pv_st(o + q * i + 16 * vb, DBIT(i));                                               \
        }
        if (j < 43) {           /* q >= 5: only rows t > 360 - 16 / q can pass the end */
            DROW(0) DROW(1) DROW(2) DROW(3) DROW(4) DROW(5) DROW(6) DROW(7)
        } else {
            DROWC(0) DROWC(1) DROWC(2) DROWC(3) DROWC(4) DROWC(5) DROWC(6) DROWC(7)
        }
#undef DROW
#undef DROWC
#undef DBIT
    }
#else
    for (int t = 0; t < 360; t++) {
        int j = t >> 3, sh = 7 - (t & 7);
        unsigned m = sp[j] >> sh & 1;
        for (int v = 0; v < q; v++)
            p[q * t + v] = (uint8_t)((rb[48 * v + j] >> sh & 1) ^ m);
    }
#endif
}

/* ---- LDPC decoder ---- */

static struct ldpc_graph *dvb_graphs[DVB_NCODES];

const struct ldpc_graph *dvb_graph(const struct dvb_code *code)
{
    int idx = code - dvb_codes;
    struct ldpc_graph *g = __atomic_load_n(&dvb_graphs[idx], __ATOMIC_ACQUIRE);
    if (g)
        return g;
    g = calloc(1, sizeof *g);
    const int kb = code->K / 360, q = code->q;
    g->bg = 0;
    g->Z = 360;
    g->rows = q;
    g->cols = kb + q;
    g->kb = kb;
    g->ncore = kb + q;
    g->npunct = 0;
    int n = 0;
    for (int v = 0; v < q; v++) {
        struct ldpc_row *rw = &g->row[v];
        rw->first = n;
        rw->deg1_col = -1;
        for (int gi = 0; gi < kb; gi++)
            for (uint32_t j = dvb_row_off[code->row0 + gi]; j < dvb_row_off[code->row0 + gi + 1]; j++)
                if (dvb_addr[j] % q == v) {
                    g->edge[n].col = gi;
                    g->edge[n].shift = (360 - dvb_addr[j] / q) % 360;
                    n++;
                }
        g->edge[n].col = kb + v;
        g->edge[n].shift = 0;
        n++;
        if (v > 0) {
            g->edge[n].col = kb + v - 1;
            g->edge[n].shift = 0;
        } else {
            g->fix_row = 0;
            g->fix_edge = n - rw->first;
            g->edge[n].col = kb + q - 1;
            g->edge[n].shift = 359;
        }
        n++;
        rw->d = n - rw->first;
    }
    ldpc_graph_finish(g);
    struct ldpc_graph *expect = NULL;
    if (!__atomic_compare_exchange_n(&dvb_graphs[idx], &expect, g, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE)) {
        free(g);
        g = expect;
    }
    return g;
}

/* Parity LLRs from accumulator order (c = q t + v) to QC column order. */
void dvb_qc_llr(const struct dvb_code *code, const int8_t *llr, int8_t *w)
{
    const int K = code->K, q = code->q;
    memcpy(w, llr, K);
    for (int t = 0; t < 360; t++)
        for (int v = 0; v < q; v++)
            w[K + v * 360 + t] = llr[K + q * t + v];
}

struct dvb_ldpc_dec {
    struct nr5g_ldpc_dec *ldpc;
    int8_t *w;
};

struct dvb_ldpc_dec *dvb_ldpc_dec_new(void)
{
    struct dvb_ldpc_dec *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    d->ldpc = nr5g_ldpc_dec_new();
    d->w = malloc(64800 + 64);
    if (!d->ldpc || !d->w) {
        dvb_ldpc_dec_free(d);
        return NULL;
    }
    return d;
}

void dvb_ldpc_dec_free(struct dvb_ldpc_dec *d)
{
    if (!d)
        return;
    nr5g_ldpc_dec_free(d->ldpc);
    free(d->w);
    free(d);
}

int dvb_ldpc_decode(struct dvb_ldpc_dec *d, const struct dvb_code *code,
                    const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *llr, uint8_t *info)
{
    dvb_qc_llr(code, llr, d->w);
    return ldpc_decode_graph(d->ldpc, dvb_graph(code), cfg, code->N, d->w, info);
}

/* ---- bit interleaver (EN 302 307-1 5.3.3, EN 302 307-2 5.3.3) ---- */

static int mod_bits(const char *modcod)
{
    static const struct { const char *p; int b; } t[] = {
        {"QPSK", 0}, {"BPSK", 0}, {"pi/2 BPSK", 0}, {"8PSK", 3}, {"2+4+2APSK", 3},
        {"16APSK", 4}, {"4+12APSK", 4}, {"8+8APSK", 4}, {"32APSK", 5}, {"4+12+16rbAPSK", 5},
        {"4+8+4+16APSK", 5}, {"64APSK", 6}, {"8+16+20+20APSK", 6}, {"16+16+16+16APSK", 6},
        {"4+12+20+28APSK", 6}, {"128APSK", 7}, {"256APSK", 8},
    };
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
        size_t n = strlen(t[i].p);
        if (!strncmp(modcod, t[i].p, n) && modcod[n] == ' ')
            return t[i].b;
    }
    return -1;
}

int dvb_bil_pattern(int std, int frame, const char *modcod, uint8_t *pat)
{
    int cols = mod_bits(modcod);
    if (cols <= 0)
        return cols;
    if (std == 2) {
        for (int i = 0; i < DVB_NBIL; i++)
            if (dvb_bil_tab[i].frame == (frame == 1) && !strcmp(dvb_bil_tab[i].modcod, modcod)) {
                for (int j = 0; j < cols; j++)
                    pat[j] = dvb_bil_tab[i].pattern[j] - '0';
                return cols;
            }
    }
    /* EN 302 307-1: rows read left to right, except 8PSK 3/5 (right to left). */
    int rev = !strcmp(modcod, "8PSK 3/5");
    for (int j = 0; j < cols; j++)
        pat[j] = rev ? cols - 1 - j : j;
    return cols;
}

/* Written column-wise (column c holds in[c R .. c R + R - 1]), read
 * row-wise in pattern order. N is padded with zeros to a multiple of cols
 * (128APSK). out holds R * cols bits. Blocks of 16 rows (16 cols output
 * bytes) are one byte shuffle: NEON tbl over the column vectors, SSE pshufb;
 * the last rows (and those touching the padding) are scalar. */

#if NR5G_SIMD
/* Shuffle indices for 16 rows of C columns: interleave output byte 16 o + b
 * is column (16 o + b) % C, row (16 o + b) / C; tbl index = column * 16 +
 * row, split into columns 0..3 (lo) and 4..7 (hi, minus 64); 0xff = none. */
static void il_index(int C, uint8_t lo[8][16], uint8_t hi[8][16], int inverse)
{
    for (int o = 0; o < C; o++)
        for (int b = 0; b < 16; b++) {
            int pos = 16 * o + b, x;
            /* interleave: output pos <- column pos % C, row pos / C;
             * deinterleave: column o, row b <- input byte b * C + o. */
            x = inverse ? (b * C + o) : ((pos % C) * 16 + pos / C);
            lo[o][b] = x < 64 ? (uint8_t)x : 0xff;
            hi[o][b] = x >= 64 ? (uint8_t)(x - 64) : 0xff;
        }
}

#endif

#if NR5G_SIMD
static inline __attribute__((always_inline)) void
il_blocks(const uint8_t *in, int R, int rl, const uint8_t *pat, uint8_t *out, const int C,
          int inverse)
{
    uint8_t lo[8][16], hi[8][16];
    il_index(C, lo, hi, inverse);
    /* column pointers: input columns, or output columns when inverse */
    const uint8_t *src[8];
    uint8_t *dst[8];
    for (int j = 0; j < C; j++) {
        src[j] = inverse ? in + 16 * j : in + (size_t)pat[j] * R;
        dst[j] = inverse ? out + (size_t)pat[j] * R : out + 16 * j;
    }
    const size_t si = inverse ? 16 * (size_t)C : 16, di = inverse ? 16 : 16 * (size_t)C;
#if NR5G_NEON
    uint8x16_t il[8], ih[8];
    for (int o = 0; o < C; o++) {
        il[o] = vld1q_u8(lo[o]);
        ih[o] = vld1q_u8(hi[o]);
    }
    if (C == 3 || C == 4) {                     /* structure loads/stores */
        for (int r = 0; r + 16 <= rl; r += 16) {
            if (!inverse && C == 3)
                vst3q_u8(out + 3 * (size_t)r, ((uint8x16x3_t){{vld1q_u8(src[0] + r),
                          vld1q_u8(src[1] + r), vld1q_u8(src[2] + r)}}));
            else if (!inverse)
                vst4q_u8(out + 4 * (size_t)r, ((uint8x16x4_t){{vld1q_u8(src[0] + r),
                          vld1q_u8(src[1] + r), vld1q_u8(src[2] + r), vld1q_u8(src[3] + r)}}));
            else if (C == 3) {
                uint8x16x3_t t = vld3q_u8(in + 3 * (size_t)r);
                vst1q_u8(dst[0] + r, t.val[0]), vst1q_u8(dst[1] + r, t.val[1]);
                vst1q_u8(dst[2] + r, t.val[2]);
            } else {
                uint8x16x4_t t = vld4q_u8(in + 4 * (size_t)r);
                vst1q_u8(dst[0] + r, t.val[0]), vst1q_u8(dst[1] + r, t.val[1]);
                vst1q_u8(dst[2] + r, t.val[2]), vst1q_u8(dst[3] + r, t.val[3]);
            }
        }
        return;
    }
    if (C == 6 || C == 8) {                     /* byte pairs, then 16-bit st3/st4 (ld3/ld4) */
        const int H = C / 2;
        for (int r = 0; r + 16 <= rl; r += 16) {
            uint16x8_t lo16[4], hi16[4];
            if (!inverse) {
                for (int k = 0; k < H; k++) {
                    uint8x16_t a = vld1q_u8(src[2 * k] + r), b = vld1q_u8(src[2 * k + 1] + r);
                    lo16[k] = vreinterpretq_u16_u8(vzip1q_u8(a, b));
                    hi16[k] = vreinterpretq_u16_u8(vzip2q_u8(a, b));
                }
                uint16_t *o = (uint16_t *)(out + (size_t)C * r);
                if (C == 6) {
                    vst3q_u16(o, ((uint16x8x3_t){{lo16[0], lo16[1], lo16[2]}}));
                    vst3q_u16(o + 24, ((uint16x8x3_t){{hi16[0], hi16[1], hi16[2]}}));
                } else {
                    vst4q_u16(o, ((uint16x8x4_t){{lo16[0], lo16[1], lo16[2], lo16[3]}}));
                    vst4q_u16(o + 32, ((uint16x8x4_t){{hi16[0], hi16[1], hi16[2], hi16[3]}}));
                }
            } else {
                const uint16_t *ip = (const uint16_t *)(in + (size_t)C * r);
                if (C == 6) {
                    uint16x8x3_t a = vld3q_u16(ip), b = vld3q_u16(ip + 24);
                    for (int k = 0; k < 3; k++)
                        lo16[k] = a.val[k], hi16[k] = b.val[k];
                } else {
                    uint16x8x4_t a = vld4q_u16(ip), b = vld4q_u16(ip + 32);
                    for (int k = 0; k < 4; k++)
                        lo16[k] = a.val[k], hi16[k] = b.val[k];
                }
                for (int k = 0; k < H; k++) {
                    uint8x16_t a = vreinterpretq_u8_u16(lo16[k]), b = vreinterpretq_u8_u16(hi16[k]);
                    vst1q_u8(dst[2 * k] + r, vuzp1q_u8(a, b));
                    vst1q_u8(dst[2 * k + 1] + r, vuzp2q_u8(a, b));
                }
            }
        }
        return;
    }
    for (int r = 0; r + 16 <= rl; r += 16) {
        uint8x16_t v[8];
        for (int j = 0; j < C; j++)
            v[j] = vld1q_u8(pv_base(src[j] + r / 16 * si));
        for (int o = 0; o < C; o++) {
            uint8x16_t t = C == 3 ? vqtbl3q_u8((uint8x16x3_t){{v[0], v[1], v[2]}}, il[o])
                                  : vqtbl4q_u8((uint8x16x4_t){{v[0], v[1], v[2], v[3]}}, il[o]);
            if (C == 5)
                t = vqtbx1q_u8(t, v[4], ih[o]);
            else if (C == 6)
                t = vqtbx2q_u8(t, (uint8x16x2_t){{v[4], v[5]}}, ih[o]);
            else if (C == 7)
                t = vqtbx3q_u8(t, (uint8x16x3_t){{v[4], v[5], v[6]}}, ih[o]);
            else if (C == 8)
                t = vqtbx4q_u8(t, (uint8x16x4_t){{v[4], v[5], v[6], v[7]}}, ih[o]);
            vst1q_u8(dst[o] + r / 16 * di, t);
        }
    }
#else
    /* pshufb per (output, column) pair; lanes from other columns -> 0x80. */
    __m128i m[8][8];
    for (int o = 0; o < C; o++)
        for (int j = 0; j < C; j++) {
            uint8_t b[16];
            for (int l = 0; l < 16; l++) {
                int x = j < 4 ? lo[o][l] : hi[o][l];
                int k = x == 0xff ? -1 : x - 16 * (j & 3);
                b[l] = k >= 0 && k < 16 ? (uint8_t)k : 0x80;
            }
            m[o][j] = _mm_loadu_si128((const __m128i *)b);
        }
    for (int r = 0; r + 16 <= rl; r += 16) {
        __m128i v[8];
        for (int j = 0; j < C; j++)
            v[j] = _mm_loadu_si128((const __m128i *)(src[j] + r / 16 * si));
        for (int o = 0; o < C; o++) {
            __m128i t = _mm_shuffle_epi8(v[0], m[o][0]);
            for (int j = 1; j < C; j++)
                t = _mm_or_si128(t, _mm_shuffle_epi8(v[j], m[o][j]));
            _mm_storeu_si128((__m128i *)(dst[o] + r / 16 * di), t);
        }
    }
#endif
}

/* Rows [0, return) handled with SIMD. */
static int il_simd(const uint8_t *in, int N, int cols, const uint8_t *pat, uint8_t *out, int inverse)
{
    const int R = (N + cols - 1) / cols;
    int rl = N - (cols - 1) * R;                /* rows with every k < N */
    rl = (rl < R ? rl : R) & ~15;
    switch (cols) {
    case 3: il_blocks(in, R, rl, pat, out, 3, inverse); break;
    case 4: il_blocks(in, R, rl, pat, out, 4, inverse); break;
    case 5: il_blocks(in, R, rl, pat, out, 5, inverse); break;
    case 6: il_blocks(in, R, rl, pat, out, 6, inverse); break;
    case 7: il_blocks(in, R, rl, pat, out, 7, inverse); break;
    case 8: il_blocks(in, R, rl, pat, out, 8, inverse); break;
    default: return 0;
    }
    return rl > 0 ? rl : 0;
}
#endif

void dvb_bit_interleave(const uint8_t *in, int N, int cols, const uint8_t *pat, uint8_t *out)
{
    const int R = (N + cols - 1) / cols;
    int r0 = 0;
#if NR5G_SIMD
    r0 = il_simd(in, N, cols, pat, out, 0);
#endif
    for (int j = 0; j < cols; j++) {
        const uint8_t *src = in + (size_t)pat[j] * R;
        int lim = N - pat[j] * R;
        lim = lim < R ? lim : R;
        int r = r0;
        for (; r < lim; r++)
            out[r * cols + j] = src[r];
        for (; r < R; r++)
            out[r * cols + j] = 0;
    }
}

void dvb_bit_deinterleave_llr(const int8_t *in, int N, int cols, const uint8_t *pat, int8_t *out)
{
    const int R = (N + cols - 1) / cols;
    int r0 = 0;
#if NR5G_SIMD
    r0 = il_simd((const uint8_t *)in, N, cols, pat, (uint8_t *)out, 1);
#endif
    for (int j = 0; j < cols; j++) {
        int8_t *dst = out + (size_t)pat[j] * R;
        int lim = N - pat[j] * R;
        lim = lim < R ? lim : R;
        for (int r = r0; r < lim; r++)
            dst[r] = in[r * cols + j];
    }
}

/* ---- VL-SNR shortening and puncturing (EN 302 307-2 5.5.2.6) ---- */

int dvb_vlsnr_get(const char *modcod, struct dvb_vlsnr_info *vi)
{
    for (int i = 0; i < DVB_NVLSNR; i++) {
        const struct dvb_vlsnr *v = &dvb_vlsnr_tab[i];
        if (strcmp(v->modcod, modcod))
            continue;
        int frame = strstr(modcod, "normal") ? 0 : strstr(modcod, "medium") ? 2 : 1;
        int num, den;
        const char *r = strchr(modcod, '/');
        while (r && !(r[-1] >= '0' && r[-1] <= '9'))
            r = strchr(r + 1, '/');
        if (!r)
            return -1;
        const char *q = r;
        while (q > modcod && q[-1] >= '0' && q[-1] <= '9')
            q--;
        num = atoi(q);
        den = atoi(r + 1);
        /* Short 1/5 and 1/3 VL-SNR use the DVB-S2 short 1/4 and 1/3 codes. */
        const struct dvb_code *c = dvb_code_find(2, frame, num, den);
        if (!c && frame == 1 && num == 1 && den == 5)
            c = dvb_code_find(1, 1, 1, 4);
        if (!c && frame == 1)
            c = dvb_code_find(1, 1, num, den);
        if (!c)
            return -1;
        vi->v = v;
        vi->code = c;
        vi->Nbch = c->K - v->Xs;
        vi->Kbch = vi->Nbch - (c->Nbch - c->Kbch);
        vi->Ntx = c->N - v->Xs - v->Xp;
        return 0;
    }
    return -1;
}

/* Parity bit j is punctured iff j % P == 0 and j / P < Xp. */
void dvb_vlsnr_encode(const struct dvb_vlsnr_info *vi, const uint8_t *m, uint8_t *tx)
{
    const struct dvb_code *c = vi->code;
    uint8_t *info = malloc(c->K), *cw = malloc(c->N);
    memset(info, 0, vi->v->Xs);
    bch_encode_len(c, vi->Kbch, m, info + vi->v->Xs);
    dvb_ldpc_encode(c, info, cw);
    /* Information after the shortened part, then parity without the
     * punctured bits P i, i < Xp, copied as runs between them. */
    const uint32_t M = c->N - c->K, P = vi->v->P;
    uint32_t n = c->K - vi->v->Xs, j = 0;
    memcpy(tx, cw + vi->v->Xs, n);
    for (uint32_t i = 0; i < vi->v->Xp && P * i < M; i++) {
        memcpy(tx + n, cw + c->K + j, P * i - j);
        n += P * i - j;
        j = P * i + 1;
    }
    memcpy(tx + n, cw + c->K + j, M - j);
    free(info);
    free(cw);
}

int dvb_vlsnr_decode(struct dvb_ldpc_dec *d, const struct dvb_vlsnr_info *vi,
                     const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *llr, uint8_t *m)
{
    const struct dvb_code *c = vi->code;
    int8_t *full = malloc(c->N);
    uint8_t *info = malloc(c->K);
    const uint32_t M = c->N - c->K, P = vi->v->P;
    uint32_t n = c->K - vi->v->Xs, j = 0;
    memset(full, 127, vi->v->Xs);                 /* shortened: known zeros */
    memcpy(full + vi->v->Xs, llr, n);
    for (uint32_t i = 0; i < vi->v->Xp && P * i < M; i++) {   /* punctured: LLR 0 */
        memcpy(full + c->K + j, llr + n, P * i - j);
        n += P * i - j;
        full[c->K + P * i] = 0;
        j = P * i + 1;
    }
    memcpy(full + c->K + j, llr + n, M - j);
    dvb_ldpc_decode(d, c, cfg, full, info);
    int r = bch_decode_len(c, vi->Nbch, info + vi->v->Xs);
    memcpy(m, info + vi->v->Xs, vi->Kbch);
    free(full);
    free(info);
    return r;
}
