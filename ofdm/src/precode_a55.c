/* Precoding kernels scheduled for the Cortex-A55 (see precode_kern.h). */
#define PK(name) ofdm_##name##_a55
#define PRECODE16_VECB 1
#include "precode_kern.h"
