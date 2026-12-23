/* LTE turbo SISO kernel template (max-log-MAP over W parallel windows).
 * Include after defining:
 *   TW          lanes per vector = windows
 *   TT          metric type (int16_t or int8_t)
 *   T_MINV      most negative metric used as -infinity in max (-32767, -127)
 *   T_LE        extrinsic clamp
 *   TNORM       normalize state metrics every TNORM steps (8 for int16, 1 for int8)
 *   T_NARROW    1 for int8: normalize to the largest state (metrics <= 0, so
 *               only unlikely states saturate) and form the LLR as
 *               (m0 >> 1) - (m1 >> 1), which cannot saturate
 *   tv, t_*     vector type and ops (see lte_turbo_dec.c)
 *   TN(x)       name mangling
 * Data are in window-transposed layout: index j*TW + w is step j of
 * window w (bit k = w*M + j). See lte_turbo_dec.c for the model. */

/* One constituent decoder pass. A = sat(L + La), B = Lp (transposed, M steps).
 * ainit/binit: [TW][8] boundary metrics (in/out, updated for the next
 * iteration). alpha: scratch [(M + 1) * 8 * TW]. Le: extrinsic out. */
static void TN(siso)(const TT *L, const TT *La, const TT *B, int M, TT *ainit, TT *binit,
                     TT *alpha, TT *Le)
{
    tv a[8], b[8];
    /* Load boundary metrics: lane w of state s. */
    for (int s = 0; s < 8; s++) {
        TT la[TW], lb[TW];
        for (int w = 0; w < TW; w++) {
            la[w] = ainit[w * 8 + s];
            lb[w] = binit[w * 8 + s];
        }
        a[s] = t_ld(la);
        b[s] = t_ld(lb);
    }
    /* Forward. */
    for (int s = 0; s < 8; s++)
        t_st(alpha + s * TW, a[s]);
#ifdef T_ASM_FW
    {
        TT st[8][TW];
        for (int s = 0; s < 8; s++)
            t_st(st[s], a[s]);
        T_ASM_FW(L, La, B, M, st, alpha + 8 * TW);
    }
#else
    for (int j = 0; j < M; j++) {
        tv x = t_qadd(t_ld(L + j * TW), t_ld(La + j * TW)), y = t_ld(B + j * TW);
        tv g0 = t_qadd(x, y), g1 = t_qsub(x, y);
        tv n[8];
        /* next[s'] = max over its two predecessors (state, u, parity) of
         * a[s] + gamma(u, parity); verified against the encoder; decode tests catch errors. */
#define FW(S1, U1, P1, S2, U2, P2)                                                        \
        t_max(U1 ? (P1 ? t_qsub(a[S1], g0) : t_qsub(a[S1], g1))                          \
                 : (P1 ? t_qadd(a[S1], g1) : t_qadd(a[S1], g0)),                         \
              U2 ? (P2 ? t_qsub(a[S2], g0) : t_qsub(a[S2], g1))                          \
                 : (P2 ? t_qadd(a[S2], g1) : t_qadd(a[S2], g0)))
        /* Butterflies: states 2i, 2i+1 feed i and i+4, so each old pair
         * dies right away (16 vector registers on x86). */
        n[0] = FW(0, 0, 0, 1, 1, 1);
        n[4] = FW(0, 1, 1, 1, 0, 0);
        n[1] = FW(2, 1, 0, 3, 0, 1);
        n[5] = FW(2, 0, 1, 3, 1, 0);
        n[2] = FW(4, 0, 1, 5, 1, 0);
        n[6] = FW(4, 1, 0, 5, 0, 1);
        n[3] = FW(6, 1, 1, 7, 0, 0);
        n[7] = FW(6, 0, 0, 7, 1, 1);
#undef FW
        if ((j + 1) % TNORM == 0) {
            tv z = T_NARROW ? t_max(t_max(t_max(n[0], n[1]), t_max(n[2], n[3])),
                                    t_max(t_max(n[4], n[5]), t_max(n[6], n[7])))
                            : n[0];
            for (int s = 0; s < 8; s++)
                n[s] = t_qsub(n[s], z);
        }
        for (int s = 0; s < 8; s++) {
            a[s] = n[s];
            t_st(alpha + ((j + 1) * 8 + s) * TW, a[s]);
        }
    }
#endif
    /* Backward with LLRs. */
#ifdef T_ASM_BW
    {
        static const TT k[3][TW] = {{[0 ... TW - 1] = T_MINV}, {[0 ... TW - 1] = -T_LE},
                                    {[0 ... TW - 1] = T_LE}};
        TT st[8][TW];
        for (int s = 0; s < 8; s++)
            t_st(st[s], b[s]);
        T_ASM_BW(L, La, B, M, st, alpha, Le, k);
        for (int s = 0; s < 8; s++)
            b[s] = t_ld(st[s]);
    }
#else
    for (int j = M - 1; j >= 0; j--) {
        tv x = t_qadd(t_ld(L + j * TW), t_ld(La + j * TW)), y = t_ld(B + j * TW);
        tv g0 = t_qadd(x, y), g1 = t_qsub(x, y);
        const TT *al = alpha + j * 8 * TW;
        tv m0 = t_dup(T_MINV), m1 = t_dup(T_MINV), nb[8];
        /* For state s: u = 0 goes to N0 with parity P0, u = 1 to N1 with
         * parity !P0 (verified against the encoder; decode tests catch errors). */
#define BW(S, N0, P0, N1)                                                                    \
        do {                                                                                 \
            tv c0 = P0 ? t_qadd(b[N0], g1) : t_qadd(b[N0], g0);                              \
            tv c1 = P0 ? t_qsub(b[N1], g1) : t_qsub(b[N1], g0);                              \
            tv as = t_ld(al + S * TW);                                                       \
            m0 = t_max(m0, t_qadd(as, c0));                                                  \
            m1 = t_max(m1, t_qadd(as, c1));                                                  \
            nb[S] = t_max(c0, c1);                                                           \
        } while (0)
        BW(0, 0, 0, 4);
        BW(1, 4, 0, 0);
        BW(2, 5, 1, 1);
        BW(3, 1, 1, 5);
        BW(4, 2, 1, 6);
        BW(5, 6, 1, 2);
        BW(6, 7, 0, 3);
        BW(7, 3, 0, 7);
#undef BW
        if ((M - j) % TNORM == 0) {
            tv z = T_NARROW ? t_max(t_max(t_max(nb[0], nb[1]), t_max(nb[2], nb[3])),
                                    t_max(t_max(nb[4], nb[5]), t_max(nb[6], nb[7])))
                            : nb[0];
            for (int s = 0; s < 8; s++)
                nb[s] = t_qsub(nb[s], z);
        }
        for (int s = 0; s < 8; s++)
            b[s] = nb[s];
        tv l = T_NARROW ? t_qsub(t_qsub(t_sra1(m0), t_sra1(m1)), x)
                        : t_qsub(t_sra1(t_qsub(m0, m1)), x);
        l = t_qsub(l, t_sra2(l));
        l = t_min(t_max(l, t_dup(-T_LE)), t_dup(T_LE));
        t_st(Le + j * TW, l);
    }
#endif
    /* Boundaries for the next iteration: window w starts where window w-1
     * ended (alpha), ends where window w+1 started (beta). */
    TT ae[8][TW], bs[8][TW];
    for (int s = 0; s < 8; s++) {
        t_st(ae[s], t_qsub(t_ld(alpha + (M * 8 + s) * TW), t_ld(alpha + M * 8 * TW)));
        t_st(bs[s], t_qsub(b[s], b[0]));
    }
    for (int w = 1; w < TW; w++)
        for (int s = 0; s < 8; s++) {
            ainit[w * 8 + s] = ae[s][w - 1];
            binit[(w - 1) * 8 + s] = bs[s][w];
        }
}
