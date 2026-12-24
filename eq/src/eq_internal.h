/* Internal declarations of the equalizer library (not installed). */
#ifndef EQ_INTERNAL_H
#define EQ_INTERNAL_H

#define EQ_HIDDEN __attribute__((visibility("hidden")))

/* 1 (default): use the generated Cortex-A55 assembly kernels where they
 * exist; 0: C/NEON kernels only (the tests compare both, bit for bit). */
EQ_HIDDEN extern int eq_use_asm;

#endif
