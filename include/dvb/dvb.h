/* dvb: DVB-S2 / DVB-S2X FEC (ETSI EN 302 307-1/-2): BCH outer code and
 * LDPC inner code for normal (64800), short (16200) and medium (32400)
 * frames.
 *
 * Conventions as in nr5g.h: bits one per byte, LLRs int8 with positive
 * meaning bit 0. Bit order is transmission order.
 */
#ifndef DVB_H
#define DVB_H

#include <stdint.h>
#include "dvb/tables.h"
#include "nr5g/nr5g.h"

#ifdef __cplusplus
extern "C" {
#endif

/* std: 1 = DVB-S2, 2 = DVB-S2X; frame: 0 normal, 1 short, 2 medium.
 * Returns NULL if the code does not exist. */
const struct dvb_code *dvb_code_find(int std, int frame, int num, int den);

/* BCH: m[0..Kbch-1] -> c[0..Nbch-1] (systematic, parity appended). */
void dvb_bch_encode(const struct dvb_code *code, const uint8_t *m, uint8_t *c);
/* Corrects c[0..Nbch-1] in place. Returns the number of corrected bits, or
 * -1 if the word is not decodable. */
int dvb_bch_decode(const struct dvb_code *code, uint8_t *c);

/* LDPC: info[0..K-1] -> cw[0..N-1] (information then accumulator parity). */
void dvb_ldpc_encode(const struct dvb_code *code, const uint8_t *info, uint8_t *cw);

/* LDPC decoder (layered offset min-sum, same kernels and settings as the
 * 5G decoder). llr[0..N-1] -> info[0..K-1]. Returns iterations used,
 * negated if parity did not converge. */
struct dvb_ldpc_dec;
struct dvb_ldpc_dec *dvb_ldpc_dec_new(void);
void dvb_ldpc_dec_free(struct dvb_ldpc_dec *d);
int dvb_ldpc_decode(struct dvb_ldpc_dec *d, const struct dvb_code *code,
                    const struct nr5g_ldpc_dec_cfg *cfg, const int8_t *llr, uint8_t *info);

#ifdef __cplusplus
}
#endif
#endif
