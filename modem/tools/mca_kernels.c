/* One non-inlined wrapper per kernel variant, for llvm-mca
 * (tools/mca_loops.py compiles this file to assembly and measures the
 * main loop of each wrapper). Not part of the library. */
#ifndef MCA_APSK
#include "../src/demod_qam.c"
#else
#include "../src/demod_apsk.c"
#endif

#define NOI __attribute__((noinline))

#ifndef U16
#define U16 1
#endif
#ifndef UF
#define UF 1
#endif
#define QW(M)                                                                                       \
    NOI void q16_##M##_i8(const dsp_cs16_t *x, size_t n, void *l)                                    \
    { struct qam_par p; qam_par_init(&p, M); struct qscale sc = {1000, 0};                           \
      qam_neon16(&p, x, n, sc, NULL, 0, l, 0, M, 0, U16); }                                              \
    NOI void q16_##M##_i16(const dsp_cs16_t *x, size_t n, void *l)                                   \
    { struct qam_par p; qam_par_init(&p, M); struct qscale sc = {1000, 0};                           \
      qam_neon16(&p, x, n, sc, NULL, 0, l, 1, M, 0, U16); }                                              \
    NOI void q16_##M##_i8_sinr(const dsp_cs16_t *x, size_t n, const float *s, void *l)               \
    { struct qam_par p; qam_par_init(&p, M); struct qscale sc = {1000, 0};                           \
      qam_neon16(&p, x, n, sc, s, 0.01f, l, 0, M, 1, U16); }                                             \
    NOI void qf_##M##_i8(const dsp_cf32_t *x, size_t n, void *l)                                     \
    { struct qam_par p; qam_par_init(&p, M); qam_neonf(&p, x, n, 10.0f, NULL, 0, l, 0, M, 0, UF); }      \
    NOI void qf_##M##_i16(const dsp_cf32_t *x, size_t n, void *l)                                    \
    { struct qam_par p; qam_par_init(&p, M); qam_neonf(&p, x, n, 10.0f, NULL, 0, l, 1, M, 0, UF); }

#ifndef MCA_APSK
QW(1) QW(2) QW(3) QW(4) QW(5)
#else

#ifndef UA
#define UA 1
#endif
#define AW(NAME, IDX, K, NB, FOLD, ROT)                                                             \
    NOI void a16_##NAME##_i8(const dsp_cs16_t *x, size_t n, void *l)                                 \
    { struct qscale sc = {1000, 0}; apsk_neon16(&dsp_dvb_mods[IDX], x, n, sc, NULL, l, 0, K, NB, FOLD, ROT, UA); } \
    NOI void a16_##NAME##_i16(const dsp_cs16_t *x, size_t n, void *l)                                \
    { struct qscale sc = {1000, 0}; apsk_neon16(&dsp_dvb_mods[IDX], x, n, sc, NULL, l, 1, K, NB, FOLD, ROT, UA); } \
    NOI void af_##NAME##_i8(const dsp_cf32_t *x, size_t n, void *l)                                  \
    { apsk_neonf(&dsp_dvb_mods[IDX], x, n, 10.0f, NULL, l, 0, K, NB, FOLD, ROT, UA); }                   \
    NOI void af_##NAME##_i16(const dsp_cf32_t *x, size_t n, void *l)                                 \
    { apsk_neonf(&dsp_dvb_mods[IDX], x, n, 10.0f, NULL, l, 1, K, NB, FOLD, ROT, UA); }

/* indices into dsp_dvb_mods (see dvb_const.c) */
AW(8psk, 0, 2, 3, 1, 1)
AW(16apsk, 1, 4, 4, 1, 0)
AW(32apsk_s2, 7, 32, 5, 0, 0)
AW(apsk_242, 12, 8, 3, 0, 0)
AW(32apsk_rb, 30, 8, 5, 1, 0)
AW(64apsk, 36, 16, 6, 1, 0)
AW(128apsk, 41, 32, 7, 1, 0)
AW(256apsk, 43, 64, 8, 1, 0)
#endif
