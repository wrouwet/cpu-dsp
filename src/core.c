/* Kernel family selection: in-order (Cortex-A55 class) or out-of-order
 * (Cortex-A78 class) kernels, per call. See core.h.
 *
 * Order of precedence:
 *   1. fec_core_force (tests; CPUFEC_CORE=little|big in the environment)
 *   2. the calling thread's hint, nr5g_set_core()
 *   3. automatic: the type of the core the thread runs on.
 *
 * Automatic detection reads every CPU's MIDR_EL1 once from
 * /sys/devices/system/cpu/cpuN/regs/identification/midr_el1. When all CPUs
 * are of one kind (most systems) the answer is a constant. On big.LITTLE
 * systems each call asks sched_getcpu() (glibc >= 2.35 reads the rseq
 * area: about 27 instructions, no system call) and looks the CPU up.
 * Without sysfs the library reads MIDR_EL1 of the current CPU once (the
 * kernel emulates the MRS for EL0, at the cost of a trap) and treats the
 * system as homogeneous. A thread can migrate right after the check; the
 * call then runs the other family's kernels on the wrong core, with
 * identical results. */
#define _GNU_SOURCE
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core.h"
#include "nr5g/nr5g.h"

int fec_core_force = -1;

int fec_core_midr_big(unsigned long midr)
{
    unsigned impl = (unsigned)(midr >> 24) & 0xff, part = (unsigned)(midr >> 4) & 0xfff;
    if (impl == 0x41) {             /* Arm: the in-order application cores */
        switch (part) {
        case 0xd01: case 0xd02: case 0xd03: case 0xd04: case 0xd05:   /* A32 A34 A53 A35 A55 */
        case 0xd46: case 0xd80:                                        /* A510 A520 */
            return 0;
        }
        return 1;
    }
    if (impl == 0x51) {             /* Qualcomm Kryo "Silver" (A53/A55 derivatives) */
        switch (part) {
        case 0x801: case 0x803: case 0x805:
            return 0;
        }
        return 1;
    }
    return 1;                       /* other implementers build out-of-order cores */
}

#if defined(__aarch64__) && defined(__linux__) && !defined(NR5G_NO_SIMD)
#include <sched.h>
#include <sys/auxv.h>
#include <unistd.h>
#ifndef HWCAP_CPUID
#define HWCAP_CPUID (1 << 11)
#endif

#define CORE_MAXCPU 1024
static _Thread_local signed char core_hint;          /* enum nr5g_core */
static atomic_int core_mode = -1;                    /* -1 unset, 0/1 all, 2 mixed */
static unsigned char core_tab[CORE_MAXCPU];          /* per CPU, valid when mixed */
static int core_dflt;

static __attribute__((noinline, cold)) int core_init(void)
{
    const char *e = getenv("CPUFEC_CORE");
    if (e && fec_core_force < 0) {
        if (!strcmp(e, "little") || !strcmp(e, "a55"))
            fec_core_force = 0;
        else if (!strcmp(e, "big") || !strcmp(e, "a78"))
            fec_core_force = 1;
    }
    long n = sysconf(_SC_NPROCESSORS_CONF);
    if (n > CORE_MAXCPU)
        n = CORE_MAXCPU;
    int seen[2] = {0, 0};
    for (long c = 0; c < n; c++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/regs/identification/midr_el1", c);
        FILE *f = fopen(path, "r");
        unsigned long midr;
        int ok = f && fscanf(f, "%lx", &midr) == 1;
        if (f)
            fclose(f);
        core_tab[c] = ok ? (unsigned char)fec_core_midr_big(midr) : 2;   /* 2: unknown */
        if (ok)
            seen[core_tab[c]] = 1;
    }
    int mode;
    if (seen[0] && seen[1]) {
        core_dflt = 0;
        for (long c = 0; c < n; c++)
            if (core_tab[c] == 2)
                core_tab[c] = 0;
        mode = 2;
    } else if (seen[0] || seen[1]) {
        mode = seen[1];
    } else if (getauxval(AT_HWCAP) & HWCAP_CPUID) {
        unsigned long midr;
        __asm__ volatile("mrs %0, midr_el1" : "=r"(midr));
        mode = fec_core_midr_big(midr);
    } else {
        mode = 0;                   /* unknown: the in-order kernels run well everywhere */
    }
    atomic_store_explicit(&core_mode, mode, memory_order_release);
    return mode;
}

int fec_core_big(void)
{
    int m = atomic_load_explicit(&core_mode, memory_order_acquire);
    if (__builtin_expect(m < 0, 0))
        m = core_init();
    if (fec_core_force >= 0)
        return fec_core_force;
    if (core_hint)
        return core_hint == NR5G_CORE_BIG;
    if (m < 2)
        return m;
    int c = sched_getcpu();
    return c >= 0 && c < CORE_MAXCPU ? core_tab[c] : core_dflt;
}

int nr5g_set_core(enum nr5g_core c)
{
    int old = core_hint;
    if (c == NR5G_CORE_AUTO || c == NR5G_CORE_LITTLE || c == NR5G_CORE_BIG)
        core_hint = (signed char)c;
    return old;
}
#else
int fec_core_big(void) { return 0; }

static _Thread_local signed char core_hint;
int nr5g_set_core(enum nr5g_core c)
{
    int old = core_hint;
    if (c == NR5G_CORE_AUTO || c == NR5G_CORE_LITTLE || c == NR5G_CORE_BIG)
        core_hint = (signed char)c;
    return old;
}
#endif
