/* NEON mapping for packed input. */
#include "modem_internal.h"

#ifdef DSP_MODEM_NEON
#include <arm_neon.h>

int dsp_map_packed_neon_cs16(const struct dsp_mod *m, const uint8_t *bits, size_t nsym, dsp_cs16_t *x)
{
    (void)m; (void)bits; (void)nsym; (void)x;
    return 0;
}

int dsp_map_packed_neon_cf32(const struct dsp_mod *m, const uint8_t *bits, size_t nsym, dsp_cf32_t *x)
{
    (void)m; (void)bits; (void)nsym; (void)x;
    return 0;
}
#endif
