/* Internal: compiled LDPC graph for one (base graph, Z). */
#ifndef NR5G_LDPC_INT_H
#define NR5G_LDPC_INT_H
#include <stdint.h>
#include "nr5g/nr5g.h"

/* Sized for 5G NR (46 x 68, 316 edges) and DVB-S2/S2X (up to 140 row
 * groups, 180 column groups, row degree 30, Z = 360). */
#define LDPC_MAX_ROWS 140
#define LDPC_MAX_COLS 180
#define LDPC_MAX_EDGES 1024
#define LDPC_MAX_ROWDEG 32      /* non-degree-1 edges per row */
#define NR5G_LDPC_C2V_MAX_DEFAULT 31   /* tuned for LLR scale 4 (1 LSB = 0.25), offset 2 */

struct ldpc_edge {
    uint8_t col;
    uint16_t shift;              /* V mod Z: check i touches VN (i + shift) mod Z */
};

struct ldpc_row {
    uint16_t first;              /* index of first edge in edges[] */
    uint8_t d;                   /* edges to columns of degree > 1 */
    int16_t deg1_col;            /* the degree-1 column of this row, or -1 */
    uint32_t dup;                /* bit e: edge e repeats a column of an earlier
                                    edge of this row (weight-2 circulant) */
};

struct ldpc_graph {
    uint8_t bg, i_ls;
    uint16_t Z;
    uint8_t rows, cols;
    uint8_t kb;                  /* information columns: 22 or 10 (5G), K/Z */
    uint8_t ncore;               /* columns with degree > 1 (APP columns) */
    uint8_t npunct;              /* leading columns not transmitted (LLR 0) */
    int16_t fix_row;             /* row with one missing circulant entry, or -1: */
    uint8_t fix_edge;            /* its edge lacks check 0 (DVB staircase) */
    struct ldpc_row row[LDPC_MAX_ROWS];
    struct ldpc_edge edge[LDPC_MAX_EDGES];   /* per row: d core edges, then deg-1 edge */
    /* Core parity solution, see ldpc_graph.c. */
    uint16_t p0_shift;           /* sum of rows 0..3 = rot(p_kb, p0_shift) */
    uint8_t solve_row[3], solve_col[3];
    /* Decoder: bit e of straddleW[r][k] is set when the W-lane window of
     * edge e in check chunk k reaches the end of its column, i.e.
     * (shift + Wk) mod Z >= Z - W; the next chunk wraps to 0. */
    uint32_t straddle16[LDPC_MAX_ROWS][24];  /* Z >= 16 */
    uint32_t straddle32[LDPC_MAX_ROWS][12];  /* Z >= 32 */
    uint32_t straddle64[LDPC_MAX_ROWS][6];   /* Z >= 64 */
};

const struct ldpc_graph *ldpc_graph(int bg, int Z);
void ldpc_graph_finish(struct ldpc_graph *g);
int ldpc_lift_index(int Z);

#endif
