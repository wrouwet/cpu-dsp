/* 64-lane AVX-512BW instance of the LDPC decoder kernel (x86; selected at
 * run time when the CPU has AVX-512BW and Z >= 64). Built with -mavx512bw. */
#include <string.h>
#include "ldpc_dec_int.h"
#include "vec64.h"

#define VW 64
#define vec v64
#define KN(x) x##_v64
#define STRADDLE(g) ((g)->straddle64)
#include "ldpc_kernel.inc"
int ldpc_decode_v64(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c)
{
    return decode_v64(d, g, cfg, n_rx, w, c);
}
