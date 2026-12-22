/* Internal: DVB LDPC as a quasi-cyclic graph (for tests). */
#ifndef DVB_INT_H
#define DVB_INT_H
#include "dvb/dvb.h"
#include "ldpc_int.h"
const struct ldpc_graph *dvb_graph(const struct dvb_code *code);
void dvb_qc_llr(const struct dvb_code *code, const int8_t *llr, int8_t *w);
#endif
