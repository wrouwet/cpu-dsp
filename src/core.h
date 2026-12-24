/* Internal: which kernel family to run on the calling thread's core.
 *
 * AArch64 kernels come in up to two variants: scheduled for in-order cores
 * (Cortex-A55 class, "little") and for out-of-order cores (Cortex-A78
 * class, "big"). Both are bit-exact to the scalar model, so a thread that
 * migrates between clusters mid-call only loses speed. See core.c and
 * docs/design.md for the selection rules and their cost. */
#ifndef FEC_CORE_H
#define FEC_CORE_H

/* 1: use the big-core (out-of-order) kernels for this call, 0: little.
 * Cheap: a thread-local hint, then either a cached constant (all cores of
 * one kind, the usual case) or sched_getcpu() plus a table lookup. Always
 * 0 off AArch64. */
int fec_core_big(void);

/* Test hook: -1 automatic (default), 0 force little, 1 force big. Also set
 * at start-up from the environment variable CPUFEC_CORE=little|big. */
extern int fec_core_force;

/* MIDR_EL1 -> 1 for out-of-order cores (exposed for tests). */
int fec_core_midr_big(unsigned long midr);

#endif
