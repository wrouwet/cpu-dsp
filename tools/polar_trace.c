/* One polar decode (or, with "enc", one encode) between two marker calls,
 * for instruction-trace cost models (tools/polar_a55.py).
 * "miss" makes the traced decode rebuild the cached construction.
 * polar_trace <case 0..5> <L> [enc|miss] */
#include <stdio.h>
#include <stdlib.h>
#include "nr5g/nr5g.h"

__attribute__((noinline)) void trace_begin(void) { __asm__ volatile(""); }
__attribute__((noinline)) void trace_end(void) { __asm__ volatile(""); }

int main(int argc, char **argv)
{
    static const struct { int type, A, E; } cases[] = {
        {2, 32, 864}, {1, 40, 216}, {1, 60, 864}, {0, 20, 100}, {0, 100, 300}, {0, 500, 1200},
    };
    int c = argc > 1 ? atoi(argv[1]) : 0, L = argc > 2 ? atoi(argv[2]) : 8;
    int A = cases[c].A, E = cases[c].E, type = cases[c].type;
    static uint8_t a[1706], b[1706], f[8192];
    static int8_t llr[8192];
    int enc = argc > 3 && argv[3][0] == 'e', miss = argc > 3 && argv[3][0] == 'm';
    srand(1);
    for (int k = 0; k < A; k++)
        a[k] = rand() & 1;
    for (int it = 0; it < 1 + enc; it++) {
        if (it) trace_begin();
        if (type == 0) nr5g_uci_polar_encode(a, A, E, f);
        else if (type == 1) nr5g_dci_encode(a, A, 0x4321, E, f);
        else nr5g_pbch_encode(a, f);
        if (it) trace_end();
    }
    for (int i = 0; i < E; i++)
        llr[i] = (f[i] ? -12 : 12) + (rand() % 17 - 8);
    struct nr5g_polar_dec *d = nr5g_polar_dec_new(L);
    int r = 0;
    for (int it = 0; it < 2; it++) {
        int Ed = miss && !it ? E + 8 : E;  /* another code first */
        if (it && !enc) trace_begin();
        if (type == 0) r = nr5g_uci_polar_decode(d, llr, A, Ed, b);
        else if (type == 1) r = nr5g_dci_decode(d, llr, A, 0x4321, Ed, b);
        else r = nr5g_pbch_decode(d, llr, b);
        if (it && !enc) trace_end();
    }
    int bad = 0;
    for (int k = 0; k < A; k++)
        bad += a[k] != b[k];
    printf("case %d L %d r %d biterr %d\n", c, L, r, bad);
    nr5g_polar_dec_free(d);
    return 0;
}
