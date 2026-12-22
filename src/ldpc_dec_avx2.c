/* 32-lane AVX2 instance of the LDPC decoder kernel (x86; selected at run
 * time when the CPU has AVX2 and Z >= 32). Built with -mavx2. */
#include <string.h>
#include "ldpc_dec_int.h"
#include "vec32.h"

#define VW 32
#define vec v32
#define KN(x) x##_v32
#define STRADDLE(g) ((g)->straddle32)
#include "ldpc_kernel.inc"
int ldpc_decode_v32(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                    const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                    const int8_t *w, uint8_t *c)
{
    return decode_v32(d, g, cfg, n_rx, w, c);
}
