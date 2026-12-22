#include <stdlib.h>
#include <string.h>
#include "ldpc_int.h"
#include "nr5g/tables.h"

int ldpc_lift_index(int Z)
{
    for (int s = 0; s < 8; s++)
        for (int j = 0; j < 8; j++)
            if (nr5g_lift_sets[s][j] == Z)
                return s;
    return -1;
}

static int z_slot(int Z)
{
    int n = 0;
    for (int s = 0; s < 8; s++)
        for (int j = 0; j < 8; j++)
            if (nr5g_lift_sets[s][j] && nr5g_lift_sets[s][j] < Z)
                n++;
    return n;
}

/* Rows 0..3 with parity columns kb..kb+3 form the dual-diagonal core. The
 * XOR of the four rows cancels every parity column except p_kb, which is
 * left rotated by p0_shift. The other three are then found one per row. */
static void solve_core(struct ldpc_graph *g)
{
    int kb = g->kb;
    int cnt[4][384 + 1];
    memset(cnt, 0, sizeof cnt);
    for (int r = 0; r < 4; r++) {
        const struct ldpc_row *rw = &g->row[r];
        for (int e = 0; e < rw->d; e++) {
            const struct ldpc_edge *ed = &g->edge[rw->first + e];
            if (ed->col >= kb)
                cnt[ed->col - kb][ed->shift] ^= 1;
        }
    }
    int left = 0;
    for (int p = 0; p < 4; p++)
        for (int s = 0; s < g->Z; s++)
            if (cnt[p][s]) {
                if (p != 0 || left)
                    abort();
                g->p0_shift = s;
                left = 1;
            }
    if (!left)
        abort();
    int known = 1;  /* bit p: p_{kb+p} known */
    for (int step = 0; step < 3; step++) {
        int found = 0;
        for (int r = 0; r < 4 && !found; r++) {
            const struct ldpc_row *rw = &g->row[r];
            int unk = -1, n_unk = 0;
            for (int e = 0; e < rw->d; e++) {
                const struct ldpc_edge *ed = &g->edge[rw->first + e];
                if (ed->col >= kb && !(known >> (ed->col - kb) & 1)) {
                    n_unk++;
                    unk = e;
                }
            }
            if (n_unk == 1 && g->edge[rw->first + unk].shift == 0) {
                g->solve_row[step] = r;
                g->solve_col[step] = g->edge[rw->first + unk].col;
                known |= 1 << (g->edge[rw->first + unk].col - kb);
                found = 1;
            }
        }
        if (!found)
            abort();
    }
}

static void build(struct ldpc_graph *g, int bg, int Z)
{
    const struct nr5g_bg_edge *src = bg == 1 ? nr5g_bg1_edges : nr5g_bg2_edges;
    int nnz = bg == 1 ? NR5G_BG1_NNZ : NR5G_BG2_NNZ;
    g->bg = bg;
    g->Z = Z;
    g->i_ls = ldpc_lift_index(Z);
    g->rows = bg == 1 ? NR5G_BG1_ROWS : NR5G_BG2_ROWS;
    g->cols = bg == 1 ? NR5G_BG1_COLS : NR5G_BG2_COLS;
    g->kb = bg == 1 ? 22 : 10;
    g->ncore = g->kb + 4;
    g->npunct = 2;
    g->fix_row = -1;
    int n = 0;
    for (int r = 0; r < g->rows; r++) {
        struct ldpc_row *rw = &g->row[r];
        rw->first = n;
        rw->d = 0;
        rw->deg1_col = -1;
        for (int i = 0; i < nnz; i++)
            if (src[i].row == r && src[i].col < g->ncore) {
                g->edge[n].col = src[i].col;
                g->edge[n].shift = src[i].v[g->i_ls] % Z;
                n++;
                rw->d++;
            }
        for (int i = 0; i < nnz; i++)
            if (src[i].row == r && src[i].col >= g->ncore) {
                if (rw->deg1_col >= 0 || src[i].v[g->i_ls] != 0)
                    abort();
                rw->deg1_col = src[i].col;
                g->edge[n].col = src[i].col;
                g->edge[n].shift = 0;
                n++;
            }
    }
    solve_core(g);
    ldpc_graph_finish(g);
}

/* Duplicate masks and straddle tables, for any graph. */
void ldpc_graph_finish(struct ldpc_graph *g)
{
    const int Z = g->Z;
    for (int r = 0; r < g->rows; r++) {
        struct ldpc_row *rw = &g->row[r];
        rw->dup = 0;
        for (int e = 0; e < rw->d; e++)
            for (int f = 0; f < e; f++)
                if (g->edge[rw->first + f].col == g->edge[rw->first + e].col)
                    rw->dup |= 1u << e;
    }
    for (int r = 0; r < g->rows; r++)
        for (int e = 0; e < g->row[r].d; e++) {
            int sh = g->edge[g->row[r].first + e].shift;
            for (int k = 0; Z >= 16 && k < (Z + 15) / 16; k++)
                if ((sh + 16 * k) % Z >= Z - 16)
                    g->straddle16[r][k] |= 1u << e;
            for (int k = 0; Z >= 32 && k < (Z + 31) / 32; k++)
                if ((sh + 32 * k) % Z >= Z - 32)
                    g->straddle32[r][k] |= 1u << e;
            for (int k = 0; Z >= 64 && k < (Z + 63) / 64; k++)
                if ((sh + 64 * k) % Z >= Z - 64)
                    g->straddle64[r][k] |= 1u << e;
        }
}

static struct ldpc_graph *graphs[2][51];

const struct ldpc_graph *ldpc_graph(int bg, int Z)
{
    if ((bg != 1 && bg != 2) || ldpc_lift_index(Z) < 0)
        return NULL;
    struct ldpc_graph **slot = &graphs[bg - 1][z_slot(Z)];
    struct ldpc_graph *g = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (g)
        return g;
    g = calloc(1, sizeof *g);
    build(g, bg, Z);
    struct ldpc_graph *expect = NULL;
    if (!__atomic_compare_exchange_n(slot, &expect, g, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(g);
        g = expect;
    }
    return g;
}
