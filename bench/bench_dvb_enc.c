/* DVB-S2/S2X encoder-side throughput on one core: BCH encode, BCH decode
 * (clean word and t errors), LDPC encode, bit interleaver and LLR
 * deinterleaver. Times per frame in microseconds.
 * bench_dvb_enc [seconds_per_case] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dvb/dvb.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs >> 32; }

static double secs;
#define TIME(expr, out)                                                                            \
    do {                                                                                           \
        long n_ = 0;                                                                               \
        double t0_ = now(), t_;                                                                    \
        do {                                                                                       \
            for (int f_ = 0; f_ < 4; f_++, n_++)                                                   \
                expr;                                                                              \
            t_ = now() - t0_;                                                                      \
        } while (t_ < secs);                                                                       \
        out = t_ / n_ * 1e6;                                                                       \
    } while (0)

int main(int argc, char **argv)
{
    secs = argc > 1 ? atof(argv[1]) : 0.5;
    static const struct { int std, frame, num, den; const char *mod; } cs[] = {
        {1, 0, 1, 2, "8PSK 3/5"}, {1, 0, 9, 10, "32APSK 9/10"}, {1, 1, 1, 2, "8PSK 3/5"},
        {2, 0, 13, 45, "QPSK 13/45"}, {2, 0, 154, 180, "4+12APSK 154/180"},
        {2, 0, 135, 180, "128APSK 135/180"},
    };
    static uint8_t m[64800], c[64800], w[64800], cw[64800], il[64808];
    static int8_t llr[64808], dl[64808];
    printf("%-20s %9s %9s %9s %9s %9s %9s  (us/frame)\n", "code", "bch enc", "bch dec0",
           "bch dec t", "ldpc enc", "bil", "bdil llr");
    for (unsigned i = 0; i < sizeof cs / sizeof cs[0]; i++) {
        const struct dvb_code *code = dvb_code_find(cs[i].std, cs[i].frame, cs[i].num, cs[i].den);
        for (uint32_t k = 0; k < code->Kbch; k++)
            m[k] = rnd() & 1;
        double t[6];
        TIME(dvb_bch_encode(code, m, c), t[0]);
        TIME((memcpy(w, c, code->Nbch), dvb_bch_decode(code, w)), t[1]);
        uint32_t pos[12];
        for (int e = 0; e < code->t; e++)
            pos[e] = (uint32_t)(rnd() % code->Nbch);
        TIME((memcpy(w, c, code->Nbch), ({
                  for (int e = 0; e < code->t; e++)
                      w[pos[e]] ^= 1;
              }),
              dvb_bch_decode(code, w)),
             t[2]);
        TIME(dvb_ldpc_encode(code, c, cw), t[3]);
        uint8_t pat[8];
        int cols = dvb_bil_pattern(code->std, code->frame, cs[i].mod, pat);
        for (uint32_t k = 0; k < code->N; k++)
            llr[k] = (int8_t)rnd();
        t[4] = t[5] = 0;
        if (cols > 0) {
            TIME(dvb_bit_interleave(cw, code->N, cols, pat, il), t[4]);
            TIME(dvb_bit_deinterleave_llr(llr, code->N, cols, pat, dl), t[5]);
        }
        char name[32];
        snprintf(name, sizeof name, "S2%s %d/%d N=%u", code->std == 2 ? "X" : "", code->num,
                 code->den, code->N);
        printf("%-20s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f\n", name, t[0], t[1], t[2], t[3], t[4],
               t[5]);
    }
    return 0;
}
