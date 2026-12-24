/* HARQ bookkeeping: soft-buffer extent for the LDPC decoder's row skipping,
 * limited buffer rate matching (LBRM) sizes for 5G and LTE. Soft combining
 * itself is nr5g_ldpc_rate_recover / lte_turbo_rate_recover, which add each
 * transmission into the caller's buffer. */
#include "nr5g/nr5g.h"
#include "lte/lte.h"

uint32_t nr5g_ldpc_rx_extent(const struct nr5g_ldpc_seg *s, const struct nr5g_ldpc_rm *rm,
                             uint32_t prev)
{
    /* Same walk as the bit selection: from k0 around the circular buffer
     * of Ncb positions, skipping the filler d[K'-2Z .. K-2Z-1]. */
    const uint32_t flo = s->K_prime - 2u * s->Z, fhi = s->K - 2u * s->Z, Ncb = rm->Ncb;
    uint32_t j = rm->k0, left = rm->E, end;
    if (j >= flo && j < fhi)
        j = fhi;
    if (j < flo && left > flo - j) {
        left -= flo - j;
        j = fhi;
    }
    end = j + left;
    if (end > Ncb || rm->E >= Ncb)
        end = Ncb;                  /* wrapped: the whole buffer has energy */
    return end > prev ? end : prev;
}

uint32_t nr5g_ldpc_lbrm_nref(uint32_t TBS_LBRM, int C)
{
    /* TS 38.212 5.4.2.1: N_ref = floor(TBS_LBRM / (C * R_LBRM)), R_LBRM = 2/3. */
    if (C < 1)
        return 0;
    return (uint32_t)((3ull * TBS_LBRM) / (2ull * (uint32_t)C));
}

uint32_t lte_turbo_ncb(uint32_t N_soft, int K_C, int K_MIMO, int M_harq, int C, uint32_t Kw)
{
    /* TS 36.212 5.1.4.1.2: N_IR = floor(N_soft / (K_C K_MIMO min(M_DL_HARQ,
     * M_limit))), N_cb = min(floor(N_IR / C), K_w). Pass the min() as M_harq. */
    if (K_C < 1 || K_MIMO < 1 || M_harq < 1 || C < 1)
        return Kw;
    uint32_t nir = N_soft / ((uint32_t)K_C * (uint32_t)K_MIMO * (uint32_t)M_harq);
    uint32_t ncb = nir / (uint32_t)C;
    return ncb < Kw ? ncb : Kw;
}
