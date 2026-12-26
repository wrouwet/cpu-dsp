/* LDPC decoder SIMD kernel template. Include after defining:
 *   VW          lanes per vector (16 or 32)
 *   vec, v_*    the vector type and ops (vec16.h / vec32.h)
 *   KN(x)       name mangling for this width
 *   STRADDLE(g) the graph's straddle table for VW
 * See ldpc_dec.c for the arithmetic model and memory layout. */

struct KN(row_ctx) {
    int8_t *ptr[LDPC_MAX_ROWDEG];    /* column data + shift */
    const int8_t *ch;                /* degree-1 column or NULL */
    int8_t *h;                       /* degree-1 a posteriori out */
    int8_t *c2v;                     /* [k][e][VW] */
    const uint32_t *straddle;        /* per chunk, bit per edge */
    uint32_t dup;                    /* bit per edge: delta update (weight-2 circulant) */
    int Z, nchunks;
    vec off, cmax, last_mask;
#ifdef LAYER_ASM_SELECT
    asm_tab_t *asm_tab;              /* row kernels for this core type */
#endif
};

/* One chunk of VW checks; p[] advanced to the next chunk.
 * FAST (rows without repeated columns): columns carry a mirror of their
 * first VW bytes at +Z, so every window is one load and one store; the
 * pointer of an edge whose window reached Z steps back by Z. The caller
 * repairs the mirror after the row (KN(mirror_fix)).
 * Otherwise the straddle chunk of an edge selects lanes from both ends
 * (the lanes still inside the column number end[e] - p[e]) and stores at
 * both; the mirror is rewritten from the head after the row. */
static inline __attribute__((always_inline)) void
KN(chunk)(int8_t **p, int8_t *const *end, uint32_t st, uint32_t dup, const int8_t *ch, int8_t *h,
      int8_t *restrict cv, int Z, vec off, vec cmax, vec live,
      const int D, const int DEG1, const int LAST, const int FAST)
{
    vec v[LDPC_MAX_ROWDEG + 1], mag[LDPC_MAX_ROWDEG + 1];
    vec m1, m2 = v_dup(127), S;
#pragma GCC unroll 32
    for (int e = 0; e < D + DEG1; e++) {
        vec a;
        if (e < D) {
            a = v_ld(p[e]);
            if (!FAST && __builtin_expect(st >> e & 1, 0)) {
                a = v_sel(v_lanes_below(end[e] - p[e]), a, v_ld(p[e] - Z));
            }
            v[e] = v_qsub(a, v_ld(cv + VW * e));
        } else {
            v[e] = v_ld(ch);
        }
        mag[e] = v_mag(v[e]);
        if (e == 0) {
            m1 = mag[0];
            S = v[0];
        } else {
            m2 = e == 1 ? v_umax(m1, mag[1]) : v_umin(m2, v_umax(m1, mag[e]));
            m1 = v_umin(m1, mag[e]);
            S = v_xor(S, v[e]);
        }
    }
    /* Where v = -128 gives |v| = 128 (x86) the selection below still
     * matches |v| = 127: it can only differ where m1 = m2 = 127. */
    vec u1 = v_uqsub(v_magfix(m1), off);
    vec u2 = v_uqsub(v_magfix(m2), off);
    vec o1 = v_min(u1, cmax);
    vec o2 = v_min(u2, cmax);
    if (LAST) {
        o1 = v_and(o1, live);
        o2 = v_and(o2, live);
        u1 = v_and(u1, live);
        u2 = v_and(u2, live);
    }
    /* sign(c2v_e) = sign(v_e) * sign(S): fold sign(S) into the magnitudes once. */
    o1 = v_cneg(o1, S);
    o2 = v_cneg(o2, S);
    /* The degree-1 edge's c2v is clamped to int8 only: that column feeds
     * nothing but the syndrome (see ldpc_decode_scalar). */
    if (DEG1) {
        u1 = v_cneg(u1, S);
        u2 = v_cneg(u2, S);
    }
#pragma GCC unroll 32
    for (int e = 0; e < D + DEG1; e++) {
        /* High-degree rows recompute |v| rather than hold D more registers. */
        vec mag_e = mag[e];
        if (D > 10) {
            vec ve = v[e];
            v_opaque(ve);
            mag_e = v_mag(ve);
        }
        vec cvn = e < D ? v_cneg(v_sel(v_eq(mag_e, m1), o2, o1), v[e])
                        : v_cneg(v_sel(v_eq(mag_e, m1), u2, u1), v[e]);
        vec an;
        if (!FAST && e < D && __builtin_expect(dup >> e & 1, 0)) {
            /* Repeated column: add this edge's change to the APP as it is
             * now, after the row's earlier edges were stored. */
            vec cur = v_ld(p[e]);
            if (st >> e & 1)
                cur = v_sel(v_lanes_below(end[e] - p[e]), cur, v_ld(p[e] - Z));
            an = v_qadd(cur, v_qsub(cvn, v_ld(cv + VW * e)));
        } else {
            an = v_qadd(v[e], cvn);
        }
        if (e < D) {
            v_st(p[e], an);
            v_st(cv + VW * e, cvn);
            if (FAST) {
                p[e] += st >> e & 1 ? VW - Z : VW;
            } else if (__builtin_expect(st >> e & 1, 0)) {
                v_st(p[e] - Z, an);
                p[e] += VW - Z;
            } else {
                p[e] += VW;
            }
        } else {
            v_st(h, an);
        }
    }
}

/* One layer, D degree>1 edges, optional degree-1 edge. end[e] = column
 * data + Z. */
static inline __attribute__((always_inline)) void
KN(layer)(const struct KN(row_ctx) *x, int8_t *const *end, const int D, const int DEG1,
          const int FAST)
{
    int8_t *p[LDPC_MAX_ROWDEG];
#pragma GCC unroll 32
    for (int e = 0; e < D; e++)
        p[e] = x->ptr[e];
    const int Z = x->Z, nk = x->nchunks;
    const vec off = x->off, cmax = x->cmax;
    const int8_t *ch = x->ch;
    int8_t *h = x->h;
    const uint32_t *st = x->straddle;
    const uint32_t dup = x->dup;
    int8_t *restrict cv = x->c2v;
    int k = 0;
#ifdef LAYER_ASM
    /* The assembly kernel loads chunk k+1 before it stores chunk k: with two
     * chunks the last one's dead lanes would read chunk 0 stale. */
    if (FAST && LAYER_ASM_OK(D, DEG1) && nk > 2) {
        LAYER_ASM(D, DEG1)(p, st, cv, ch, h, nk, -Z, off, cmax, x->last_mask);
        return;
    }
    if (FAST && LAYER_ASM_OK(D, DEG1) && nk == 2) {
        LAYER_ASM(D, DEG1)(p, st, cv, ch, h, 1, -Z, off, cmax, v_dup(-1));
        k = 1;
        cv += VW * D;
        ch += VW;
        h += VW;
    }
#endif
    for (; k < nk - 1; k++) {
        KN(chunk)(p, end, st[k], dup, ch, h, cv, Z, off, cmax, off, D, DEG1, 0, FAST);
        cv += VW * D;
        ch += VW;
        h += VW;
    }
    KN(chunk)(p, end, st[nk - 1], dup, ch, h, cv, Z, off, cmax, x->last_mask, D, DEG1, 1, FAST);
}

typedef void (*KN(layer_fn))(const struct KN(row_ctx) *, int8_t *const *);
#define LF(D, G) \
    static void KN(layer_##D##_##G)(const struct KN(row_ctx) *x, int8_t *const *end) \
    { KN(layer)(x, end, D, G, 1); } \
    static void KN(dlayer_##D##_##G)(const struct KN(row_ctx) *x, int8_t *const *end) \
    { KN(layer)(x, end, D, G, 0); }
#define LF0(D) LF(D, 0)
LF0(1) LF0(2) LF0(3) LF0(4) LF0(5) LF0(6) LF0(7) LF0(8) LF0(9) LF0(10) LF0(11) LF0(12) LF0(13)
LF0(14) LF0(15) LF0(16) LF0(17) LF0(18) LF0(19) LF0(20) LF0(21) LF0(22) LF0(23) LF0(24)
LF0(25) LF0(26) LF0(27) LF0(28) LF0(29) LF0(30) LF0(31) LF0(32)
LF(1, 1) LF(2, 1) LF(3, 1) LF(4, 1) LF(5, 1) LF(6, 1) LF(7, 1) LF(8, 1) LF(9, 1) LF(10, 1)
#define E0(P, D) [D] = KN(P##_##D##_0)
#define E1(P, D) [D] = KN(P##_##D##_1)
#define TAB(P) \
    {{E0(P, 1), E0(P, 2), E0(P, 3), E0(P, 4), E0(P, 5), E0(P, 6), E0(P, 7), E0(P, 8), E0(P, 9), \
      E0(P, 10), E0(P, 11), E0(P, 12), E0(P, 13), E0(P, 14), E0(P, 15), E0(P, 16), E0(P, 17), \
      E0(P, 18), E0(P, 19), E0(P, 20), E0(P, 21), E0(P, 22), E0(P, 23), E0(P, 24), E0(P, 25), \
      E0(P, 26), E0(P, 27), E0(P, 28), E0(P, 29), E0(P, 30), E0(P, 31), E0(P, 32)}, \
     {E1(P, 1), E1(P, 2), E1(P, 3), E1(P, 4), E1(P, 5), E1(P, 6), E1(P, 7), E1(P, 8), E1(P, 9), \
      E1(P, 10)}}
/* [straddle select / repeated columns][degree-1 edge][D] */
static const KN(layer_fn) KN(layer_tab)[2][2][LDPC_MAX_ROWDEG + 1] = {TAB(layer), TAB(dlayer)};
#undef TAB
#undef E0
#undef E1
#undef LF0
#undef LF

/* After a row: lanes below f of the first VW bytes are current in the
 * mirror (written through it before the edge's pointer wrapped), the rest
 * in the head. Merge and store to both. */
static inline void KN(mirror_fix)(int8_t *b, int Z, int f)
{
    vec m = v_sel(v_lanes_below(f), v_ld(b + Z), v_ld(b));
    v_st(b, m);
    v_st(b + Z, m);
}

/* Syndrome of rows 0..n-1 from the stored APP
 * (mirrors current) and degree-1 values, first nk chunks of each; stops at
 * the first failing chunk. */
static int KN(syndrome_ok)(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                            int n, int nk, vec last_mask)
{
    const int Z = g->Z, zp = ZPADW(Z, VW), ast = AST(Z), last = zp / VW - 1;
    for (int r = 0; r < n; r++) {
        const struct ldpc_row *rw = &g->row[r];
        const struct ldpc_edge *ed = &g->edge[rw->first];
        const int8_t *h = rw->deg1_col >= 0 ? d->h1 + (rw->deg1_col - g->ncore) * zp : NULL;
        const int8_t *b[LDPC_MAX_ROWDEG];
        int q[LDPC_MAX_ROWDEG];
        for (int e = 0; e < rw->d; e++) {
            b[e] = d->app + ed[e].col * ast + APP_OFF;
            q[e] = ed[e].shift;
        }
        for (int k = 0; k < nk; k++) {
            vec p = h ? v_ld(h + VW * k) : v_dup(0);
            for (int e = 0; e < rw->d; e++) {
                vec a = v_ld(b[e] + q[e]);
                if (k == 0 && r == g->fix_row && e == g->fix_edge)
                    a = v_sel(v_lanes_below(1), v_dup(0), a);   /* no check 0 */
                p = v_xor(p, a);
                q[e] += VW;
                q[e] -= q[e] >= Z ? Z : 0;
            }
            if (v_anyneg(k == last ? v_and(p, last_mask) : p))
                return 0;
        }
    }
    return 1;
}

/* Early termination test. */
static int KN(stop_ok)(const struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                       const struct nr5g_ldpc_dec_cfg *cfg, int nrows, vec last_mask)
{
    const int zp = ZPADW(g->Z, VW), n = cfg->crc_len && nrows > 4 ? 4 : nrows;
    if (g->Z <= 64 || g->Z % 8 || g->fix_row >= 0 || g->ncore > 26 || cfg->crc_len % 8)
        return KN(syndrome_ok)(d, g, n, zp / VW, last_mask) &&
               (!cfg->crc_len || ldpc_crc_ok(d, g, cfg));
    /* the first chunk of each row rejects most unconverged blocks */
    return KN(syndrome_ok)(d, g, n, 1, last_mask) && ldpc_syndrome_packed(d, g, n, zp, cfg);
}

static int KN(decode)(struct nr5g_ldpc_dec *d, const struct ldpc_graph *g,
                       const struct nr5g_ldpc_dec_cfg *cfg, uint32_t n_rx,
                       const int8_t *w, uint8_t *c)
{
    const int Z = g->Z, zp = ZPADW(Z, VW), ast = AST(Z), nchunks = zp / VW;
    const int nrows = rows_used(g, n_rx);
    /* APP init; degree-1 channel copy padded to ZPAD. */
    for (int col = 0; col < g->ncore; col++) {
        int8_t *b = d->app + col * ast + APP_OFF;
        if (col < g->npunct)
            memset(b, 0, Z);
        else
            memcpy(b, w + (col - g->npunct) * Z, Z);
        memcpy(b + Z, b, VW);
    }
    for (int r = 0; r < nrows; r++) {
        int col = g->row[r].deg1_col;
        if (col >= 0)
            memcpy(d->ch1 + (col - g->ncore) * zp, w + (col - g->npunct) * Z, Z);
    }
    size_t nc2v = 0;
    for (int r = 0; r < nrows; r++)
        nc2v += g->row[r].d;
    memset(d->c2v, 0, nc2v * zp);

    struct KN(row_ctx) x;
    x.Z = Z;
    x.nchunks = nchunks;
    x.off = v_dup(cfg->offset);
    x.cmax = v_dup(cmax_of(cfg));
    int8_t lm[VW];
    for (int i = 0; i < VW; i++)
        lm[i] = (nchunks - 1) * VW + i < Z ? -1 : 0;
    x.last_mask = v_ld(lm);
#ifdef LAYER_ASM_SELECT
    LAYER_ASM_SELECT(x);
#endif

    int it;
    for (it = 1; it <= cfg->max_iter; it++) {
        int8_t *cv = d->c2v;
        for (int r = 0; r < nrows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            const struct ldpc_edge *ed = &g->edge[rw->first];
            int8_t *end[LDPC_MAX_ROWDEG];
            for (int e = 0; e < rw->d; e++) {
                int8_t *b = d->app + ed[e].col * ast + APP_OFF;
                x.ptr[e] = b + ed[e].shift;
                end[e] = b + Z;
            }
            x.ch = rw->deg1_col >= 0 ? d->ch1 + (rw->deg1_col - g->ncore) * zp : NULL;
            x.h = rw->deg1_col >= 0 ? d->h1 + (rw->deg1_col - g->ncore) * zp : NULL;
            x.c2v = cv;
            x.straddle = STRADDLE(g)[r];
            x.dup = rw->dup;
            const int slow = rw->dup || r == g->fix_row;
            if (r != g->fix_row) {
                KN(layer_tab)[slow][rw->deg1_col >= 0][rw->d](&x, end);
            } else {
                /* Edge fix_edge lacks check 0: present v = +127 there, then
                 * undo the APP and c2v writes of that lane. */
                const struct ldpc_edge *fe = &ed[g->fix_edge];
                int8_t *ap = d->app + fe->col * ast + APP_OFF + fe->shift;
                int8_t save = *ap;
                *ap = 127;
                cv[VW * g->fix_edge] = 0;
                KN(layer_tab)[1][rw->deg1_col >= 0][rw->d](&x, end);
                *ap = save;
                cv[VW * g->fix_edge] = 0;
            }
            for (int e = 0; e < rw->d; e++) {
                /* Lanes below min(s, (s - Z) mod VW) went through the mirror. */
                int s = ed[e].shift, f = ((s - Z) % VW + VW) % VW;
                KN(mirror_fix)(end[e] - Z, Z, slow ? 0 : f < s ? f : s);
            }
            cv += rw->d * zp;
            if (ldpc_stop_point(cfg, r, nrows) && KN(stop_ok)(d, g, cfg, nrows, x.last_mask))
                goto done;
        }
    }
done:;
    int conv = it <= cfg->max_iter;
    if (!conv)
        it = cfg->max_iter;
    for (int col = 0; col < g->kb; col++) {
        const int8_t *b = d->app + col * ast + APP_OFF;
        uint8_t *o = c + col * Z;
        int i = 0;
        for (; i + VW <= Z; i += VW)
            v_st(o + i, v_hard(v_ld(b + i)));
        for (; i < Z; i++)
            o[i] = b[i] < 0;
    }
    return conv ? it : -it;
}
