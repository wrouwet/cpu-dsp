/* 64-lane SVE instance (512-bit vectors, e.g. A64FX). Built with
 * -mcpu=a64fx -msve-vector-bits=512. */
#define SVE_BITS 512
#include "ldpc_dec_sve.inc"
int ldpc_decode_sve64(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                      const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                      const int8_t *w, uint8_t *c)
{
    return decode_sve64(d, g, cfg, n_rx, w, c);
}
