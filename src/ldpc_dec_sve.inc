/* Fixed-length SVE instance of the LDPC decoder kernel; included by
 * ldpc_dec_sve256.c / ldpc_dec_sve512.c with SVE_BITS set. Chosen at run
 * time when the CPU has SVE with exactly that vector length. */
#include <string.h>
#include "ldpc_dec_int.h"
#include "vecsve.h"

#define VW (SVE_BITS / 8)
#define vec vsve
#if SVE_BITS == 256
#define KN(x) x##_sve32
#define STRADDLE(g) ((g)->straddle32)
#else
#define KN(x) x##_sve64
#define STRADDLE(g) ((g)->straddle64)
#endif
#include "ldpc_kernel.inc"
