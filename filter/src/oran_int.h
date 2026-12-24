/* Internal: O-RAN compression helpers shared by the portable and NEON paths. */
#ifndef ORAN_INT_H
#define ORAN_INT_H
#include <stddef.h>
#include <stdint.h>

void fh_pack(const int16_t *v, uint8_t *o, int w);
void fh_unpack(const uint8_t *p, int16_t *v, int w);
int fh_bfp_exponent(const int16_t *x, int w);
int fh_mulaw_shift(const int16_t *x, int w);
int16_t fh_mulaw_cval(int16_t x, int s, int w);
int16_t fh_mulaw_dval(int16_t c, int s, int w);

void fh_bfp_c_ref(const int16_t *in, uint8_t *out, size_t n, int w);
void fh_bfp_d_ref(const uint8_t *in, int16_t *out, size_t n, int w);
void fh_mulaw_c_ref(const int16_t *in, uint8_t *out, size_t n, int w);
void fh_mulaw_d_ref(const uint8_t *in, int16_t *out, size_t n, int w);

/* NEON kernels: return 0 when the width has no NEON kernel. */
int fh_bfp_c_neon(const int16_t *in, uint8_t *out, size_t n, int w);
int fh_bfp_d_neon(const uint8_t *in, int16_t *out, size_t n, int w);
int fh_mulaw_c_neon(const int16_t *in, uint8_t *out, size_t n, int w);
int fh_mulaw_d_neon(const uint8_t *in, int16_t *out, size_t n, int w);
#endif
