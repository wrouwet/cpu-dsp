/* Run-time choice between the Cortex-A55 and Cortex-A78 schedules.
 *
 * Both variants of a kernel give identical results; the choice is only a
 * speed matter, so it may be stale. On big.LITTLE parts a thread can
 * migrate between an A55 and an A78 core at any time: the class is looked
 * up per call from the CPU the thread is running on (sched_getcpu, which
 * glibc serves from the rseq area without a system call) in a table of
 * the cores' MIDR part numbers read once from sysfs. A migration in the
 * middle of a call only costs speed.
 *
 * The table is built by whichever thread gets there first, published with
 * a release store and read with acquire loads: no unsynchronised lazy
 * initialisation. dsp_ofdm_set_tuning() overrides the automatic choice.
 */
#if defined(__linux__)
#define _GNU_SOURCE
#include <sched.h>
#endif
#include <stdatomic.h>
#include <stdio.h>
#include "internal.h"

#define MAX_CPUS 64

static _Atomic int forced = -1;                 /* -1 auto, else OFDM_TUNE_* */
#if defined(__aarch64__) && defined(__linux__)
static _Atomic int table_state;                 /* 0 none, 1 building, 2 ready */
static _Atomic unsigned char cls[MAX_CPUS];
static _Atomic int any_big;

static int class_of_part(unsigned part)
{
    switch (part) {
    case 0xd03: case 0xd04: case 0xd05:         /* A53, A35, A55 */
    case 0xd46: case 0xd80:                     /* A510, A520 */
        return OFDM_TUNE_A55;
    default:
        return OFDM_TUNE_A78;                   /* out-of-order cores */
    }
}

static void build_table(void)
{
    int big = 0;
    for (int c = 0; c < MAX_CPUS; c++) {
        int k = OFDM_TUNE_A55;
        char path[96];
        snprintf(path, sizeof path,
                 "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", c);
        FILE *f = fopen(path, "r");
        if (f) {
            unsigned long long midr = 0;
            if (fscanf(f, "%llx", &midr) == 1) k = class_of_part((unsigned)(midr >> 4) & 0xfff);
            fclose(f);
        }
        big |= k == OFDM_TUNE_A78;
        atomic_store_explicit(&cls[c], (unsigned char)k, memory_order_relaxed);
    }
    atomic_store_explicit(&any_big, big, memory_order_relaxed);
}
#endif

int ofdm_tune(void)
{
    int f = atomic_load_explicit(&forced, memory_order_relaxed);
    if (f >= 0) return f;
#if defined(__aarch64__) && defined(__linux__)
    int st = atomic_load_explicit(&table_state, memory_order_acquire);
    if (st != 2) {
        int expect = 0;
        if (atomic_compare_exchange_strong(&table_state, &expect, 1)) {
            build_table();
            atomic_store_explicit(&table_state, 2, memory_order_release);
        } else {
            return OFDM_TUNE_A55;               /* another thread is building it */
        }
    }
    if (!atomic_load_explicit(&any_big, memory_order_relaxed)) return OFDM_TUNE_A55;
    int cpu = sched_getcpu();
    if (cpu < 0 || cpu >= MAX_CPUS) return OFDM_TUNE_A78;
    return atomic_load_explicit(&cls[cpu], memory_order_relaxed);
#else
    return OFDM_TUNE_A55;
#endif
}

void dsp_ofdm_set_tuning(int tuning)
{
    atomic_store_explicit(&forced, tuning < 0 ? -1 : (tuning ? OFDM_TUNE_A78 : OFDM_TUNE_A55),
                          memory_order_relaxed);
}

int dsp_ofdm_get_tuning(void)
{
    return ofdm_tune();
}
