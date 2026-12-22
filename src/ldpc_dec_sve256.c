/* 32-lane SVE instance (256-bit vectors, e.g. Neoverse V1). Built with
 * -mcpu=neoverse-v1 -msve-vector-bits=256. */
#define SVE_BITS 256
#include "ldpc_dec_sve.inc"
int ldpc_decode_sve32(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c)
{
    return decode_sve32(d, g, cfg, n_rx, w, c);
}
