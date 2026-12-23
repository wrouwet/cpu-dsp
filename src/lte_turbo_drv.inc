/* LTE turbo driver template: one decode for metric type TT with W windows.
 * Include after defining TT, TSAT(x) (saturate an int to TT), THARD (hard
 * decisions), TLOAD (channel values in), TIN(x) (input LLR int8 -> TT
 * channel value), T_MINF, and DN(x) name mangling. */

/* beta at step K from the three tail steps (no a priori), normalized. */
static void DN(tail_beta)(const int xs[3], const int zs[3], TT *beta)
{
    int b[8];
    for (int s = 0; s < 8; s++)
        b[s] = s ? T_MINF : 0;
    for (int t = 2; t >= 0; t--) {
        int nb[8];
        for (int s = 0; s < 8; s++) {
            int d1 = s >> 2, d2 = s >> 1 & 1, d3 = s & 1;
            int u = d2 ^ d3, z = d1 ^ d3, n = d1 << 1 | d2;
            nb[s] = b[n] + (u ? -xs[t] : xs[t]) + (z ? -zs[t] : zs[t]);
        }
        memcpy(b, nb, sizeof b);
    }
    for (int s = 0; s < 8; s++) {
        int v = b[s] - b[0];
        beta[s] = v < T_MINF ? T_MINF : v;
    }
}

static int DN(decode)(struct lte_turbo_dec *d, int K, int qi, const int8_t *w, int max_iter,
                      lte_check_fn check, void *ctx, uint8_t *c, int W,
                      void (*siso)(const TT *, const TT *, const TT *, int, TT *, TT *, TT *,
                                   TT *),
                      rowperm_fn rowperm)
{
    const int M = K / W, D = K + 4;
    const int8_t *d0 = w, *d1 = w + D, *d2 = w + 2 * D;
    TT *ls = (TT *)d->ls, *lp1 = (TT *)d->lp1, *lp2 = (TT *)d->lp2, *lsi = (TT *)d->lsi;
    TT *la1 = (TT *)d->la1, *le1 = (TT *)d->le1, *la2 = (TT *)d->la2, *le2 = (TT *)d->le2;
    TT *alpha = (TT *)d->alpha;
    TT (*ainit)[32 * 8] = (TT (*)[32 * 8])d->ainit, (*binit)[32 * 8] = (TT (*)[32 * 8])d->binit;
    const int rb = W * (int)sizeof(TT);       /* row bytes */
    lte_turbo_perm(d, K, qi, W, sizeof(TT));
    const int fast = rowperm != rowperm_c;
    TLOAD(ls, d0, K, W, d->nat, fast);
    TLOAD(lp1, d1, K, W, d->nat, fast);
    TLOAD(lp2, d2, K, W, d->nat, fast);
    memset(la1, 0, sizeof(TT) * (unsigned)K);
    if (fast) {
        perm_rows((uint8_t *)lsi, (const uint8_t *)ls, d->prow, d->pidx, M, rb, 0, rowperm);
    } else {
        for (int t2 = 0; t2 < K; t2++)
            lsi[t2] = ls[d->perm[t2]];
    }
    /* Boundaries: zeros, window 0 starts in state 0, last window from the tail. */
    memset(ainit, 0, 2 * sizeof ainit[0]);
    memset(binit, 0, 2 * sizeof binit[0]);
    for (int e = 0; e < 2; e++)
        for (int s = 1; s < 8; s++)
            ainit[e][s] = T_MINF;
    int x1[3] = {TIN(d0[K]), TIN(d2[K]), TIN(d1[K + 1])}, z1[3] = {TIN(d1[K]), TIN(d0[K + 1]), TIN(d2[K + 1])};
    int x2[3] = {TIN(d0[K + 2]), TIN(d2[K + 2]), TIN(d1[K + 3])};
    int z2[3] = {TIN(d1[K + 2]), TIN(d0[K + 3]), TIN(d2[K + 3])};
    DN(tail_beta)(x1, z1, binit[0] + (W - 1) * 8);
    DN(tail_beta)(x2, z2, binit[1] + (W - 1) * 8);

    for (int it = 1; it <= max_iter; it++) {
        siso(ls, la1, lp1, M, ainit[0], binit[0], alpha, le1);
        perm_rows((uint8_t *)la2, (const uint8_t *)le1, d->prow, d->pidx, M, rb, 0, rowperm);
        siso(lsi, la2, lp2, M, ainit[1], binit[1], alpha, le2);
        perm_rows((uint8_t *)la1, (const uint8_t *)le2, d->prow, d->pinv, M, rb, 1, rowperm);
        if (check || it == max_iter) {
            THARD(c, ls, la1, le1, K, W, d->nat, fast);
            if (check && check(c, K, ctx))
                return it;
        }
    }
    return check ? -max_iter : max_iter;
}
