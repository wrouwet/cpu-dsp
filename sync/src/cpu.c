/* Run-time kernel selection.
 *
 * Every kernel variant is correct on every AArch64 core (the A55 and A78
 * variants use the same instructions, Armv8.2-A + dot product, and give
 * bit-identical integer results); they differ only in scheduling. So the
 * selection only has to be cheap, never exact: a thread that migrates
 * between a LITTLE and a big core during a call just runs the other core's
 * tuning until the next call.
 *
 * Per call: sched_getcpu() (glibc reads it from the rseq area, a few ns)
 * and a lookup in a per-CPU table of core classes. A table entry is filled
 * on first use from sysfs (midr_el1 of that CPU) with an idempotent relaxed
 * atomic store: two threads racing compute the same value. */
#define _GNU_SOURCE
#include <stdio.h>
#include "sync_internal.h"

#if defined(__linux__) && defined(__aarch64__)
#include <sched.h>
#include <sys/auxv.h>
#ifndef HWCAP_CPUID
#define HWCAP_CPUID (1 << 11)
#endif
#endif

static int sync_override;   /* enum dsp_sync_impl, atomic access */

enum dsp_sync_impl dsp_sync_set_impl(enum dsp_sync_impl impl)
{
    return (enum dsp_sync_impl)__atomic_exchange_n(&sync_override, (int)impl, __ATOMIC_RELAXED);
}

const char *dsp_sync_impl_name(enum dsp_sync_impl impl)
{
    switch (impl) {
    case DSP_SYNC_IMPL_AUTO: return "auto";
    case DSP_SYNC_IMPL_GENERIC: return "generic";
    case DSP_SYNC_IMPL_A55: return "a55";
    case DSP_SYNC_IMPL_A78: return "a78";
    }
    return "?";
}

#ifdef SYNC_NEON
/* MIDR part numbers of Arm in-order cores: A53, A55, A510, A520. */
static int midr_inorder(unsigned long midr)
{
    unsigned impl = (midr >> 24) & 0xff, part = (midr >> 4) & 0xfff;
    if (impl != 0x41) return 0;
    return part == 0xd03 || part == 0xd05 || part == 0xd46 || part == 0xd80;
}

#define SYNC_MAXCPU 256
static unsigned char cpu_class[SYNC_MAXCPU];   /* 0 unknown, else enum dsp_sync_impl */

static int classify(int cpu)
{
#if defined(__linux__)
    char path[96];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
    FILE *f = fopen(path, "r");
    if (f) {
        unsigned long midr = 0;
        int ok = fscanf(f, "%lx", &midr) == 1;
        fclose(f);
        if (ok) return midr_inorder(midr) ? DSP_SYNC_IMPL_A55 : DSP_SYNC_IMPL_A78;
    }
    if (getauxval(AT_HWCAP) & HWCAP_CPUID) {   /* kernel-emulated MIDR read of this core */
        unsigned long midr;
        __asm__ volatile("mrs %0, midr_el1" : "=r"(midr));
        return midr_inorder(midr) ? DSP_SYNC_IMPL_A55 : DSP_SYNC_IMPL_A78;
    }
#endif
    (void)cpu;
    return DSP_SYNC_IMPL_A55;   /* in-order tuning is the safe default */
}
#endif

enum dsp_sync_impl dsp_sync_impl_current(void)
{
#ifdef SYNC_NEON
    int cpu = 0;
#if defined(__linux__)
    cpu = sched_getcpu();
    if (cpu < 0 || cpu >= SYNC_MAXCPU) cpu = SYNC_MAXCPU - 1;
#endif
    int c = __atomic_load_n(&cpu_class[cpu], __ATOMIC_RELAXED);
    if (!c) {
        c = classify(cpu);
        __atomic_store_n(&cpu_class[cpu], (unsigned char)c, __ATOMIC_RELAXED);
    }
    return (enum dsp_sync_impl)c;
#else
    return DSP_SYNC_IMPL_GENERIC;
#endif
}

enum dsp_sync_impl sync_impl(void)
{
    int o = __atomic_load_n(&sync_override, __ATOMIC_RELAXED);
#ifdef SYNC_NEON
    if (o != DSP_SYNC_IMPL_AUTO) return (enum dsp_sync_impl)o;
    return dsp_sync_impl_current();
#else
    (void)o;
    return DSP_SYNC_IMPL_GENERIC;
#endif
}
