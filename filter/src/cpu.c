/* Kernel variant selection. */
#include "filt_int.h"

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_CPUID
#define HWCAP_CPUID (1 << 11)
#endif
#endif

/* MIDR_EL1 of the calling core (Linux emulates the read when HWCAP_CPUID is
 * set). Little cores (in-order, one 128-bit pipe) get the A55 schedule,
 * everything else the A78 one. */
dsp_filt_cpu dsp_filt_detect_cpu(void)
{
#if defined(__aarch64__) && defined(__linux__)
    if (getauxval(AT_HWCAP) & HWCAP_CPUID) {
        uint64_t midr;
        __asm__ volatile("mrs %0, midr_el1" : "=r"(midr));
        unsigned impl = (unsigned)(midr >> 24) & 0xff, part = (unsigned)(midr >> 4) & 0xfff;
        if (impl == 0x41 && (part == 0xd03 || part == 0xd04 || part == 0xd05 ||
                             part == 0xd46 || part == 0xd80))   /* A53 A35 A55 A510 A520 */
            return DSP_FILT_CPU_A55;
        return DSP_FILT_CPU_A78;
    }
    return DSP_FILT_CPU_A55;
#else
    return DSP_FILT_CPU_A55;
#endif
}

int filt_cpu_resolve(dsp_filt_cpu cpu)
{
    if (cpu == DSP_FILT_CPU_A55 || cpu == DSP_FILT_CPU_A78)
        return cpu;
    return dsp_filt_detect_cpu();
}
