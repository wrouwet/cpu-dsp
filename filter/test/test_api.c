/* Links against the public library only (internal symbols are local). */
#include <stdio.h>
#include <stdlib.h>
#include "dsp/filter.h"

int main(void)
{
    float taps[5] = { 0.1f, 0.2f, 0.4f, 0.2f, 0.1f }, x[64] = { 1 }, y[64];
    void *m = NULL, *mr = NULL;
    if (posix_memalign(&m, 16, dsp_filt_fir_size(DSP_FILT_CF32_RTAPS, 5)))
        return 1;
    dsp_filt_fir *f = dsp_filt_fir_init(m, DSP_FILT_CF32_RTAPS, taps, 5);
    dsp_filt_fir_cf32(f, x, y, 32);
    int ok = f && y[0] == 0.1f && y[4] == 0.4f && y[8] == 0.1f;
    if (posix_memalign(&mr, 16, dsp_filt_resamp_size(3, 4, DSP_FILT_CF32)))
        return 1;
    dsp_filt_resamp *r = dsp_filt_resamp_init(mr, 3, 4, DSP_FILT_CF32);
    ok &= r && dsp_filt_resamp_cf32(r, x, 32, y) == 24;
    printf("%s\n", ok ? "test_api: OK" : "test_api: FAILED");
    free(m);
    free(mr);
    return !ok;
}
