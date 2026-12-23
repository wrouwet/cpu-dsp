/* Internal: fixed-length SVE vector ops (VW = SVE_BITS / 8 lanes of int8),
 * same names and semantics as vec16.h. The file using it is built with
 * -msve-vector-bits=SVE_BITS and only runs when the CPU's vector length is
 * exactly that. Base SVE only (Neoverse V1 and A64FX have no SVE2). */
#ifndef NR5G_VECSVE_H
#define NR5G_VECSVE_H
#include <stdint.h>
#include <arm_sve.h>
typedef svint8_t vsve __attribute__((arm_sve_vector_bits(SVE_BITS)));
#define SV_PT          svptrue_b8()
#define v_ld(p)        ((vsve)svld1_s8(SV_PT, (const int8_t *)(p)))
#define v_st(p, x)     svst1_s8(SV_PT, (int8_t *)(p), x)
#define v_dup(n)       ((vsve)svdup_n_s8(n))
#define v_qsub(a, b)   ((vsve)svqsub_s8(a, b))
#define v_qadd(a, b)   ((vsve)svqadd_s8(a, b))
#define v_sub(a, b)    ((vsve)svsub_s8_x(SV_PT, a, b))
#define v_qabs(a)      ((vsve)svreinterpret_s8_u8(svmin_n_u8_x(SV_PT, \
                           svreinterpret_u8_s8(svabs_s8_x(SV_PT, a)), 127)))
#define v_mag(a)       ((vsve)svabs_s8_x(SV_PT, a))       /* |a|, 0..128 unsigned */
#define v_magfix(m)    ((vsve)svreinterpret_s8_u8(svmin_n_u8_x(SV_PT, svreinterpret_u8_s8(m), 127)))
#define v_umin(a, b)   ((vsve)svreinterpret_s8_u8(svmin_u8_x(SV_PT, svreinterpret_u8_s8(a), \
                                                          svreinterpret_u8_s8(b))))
#define v_umax(a, b)   ((vsve)svreinterpret_s8_u8(svmax_u8_x(SV_PT, svreinterpret_u8_s8(a), \
                                                          svreinterpret_u8_s8(b))))
#define v_min(a, b)    ((vsve)svmin_s8_x(SV_PT, a, b))
#define v_max(a, b)    ((vsve)svmax_s8_x(SV_PT, a, b))
#define v_xor(a, b)    ((vsve)sveor_s8_x(SV_PT, a, b))
#define v_and(a, b)    ((vsve)svand_s8_x(SV_PT, a, b))
#define v_or(a, b)     ((vsve)svorr_s8_x(SV_PT, a, b))
#define v_uqsub(a, b)  ((vsve)svreinterpret_s8_u8(svqsub_u8(svreinterpret_u8_s8(a), \
                                                             svreinterpret_u8_s8(b))))
#define v_sel(m, a, b) ((vsve)svsel_s8(svcmpne_n_s8(SV_PT, m, 0), a, b))   /* m ? a : b */
#define v_eq(a, b)     ((vsve)svdup_n_s8_z(svcmpeq_s8(SV_PT, a, b), -1))
#define v_signmask(a)  ((vsve)svasr_n_s8_x(SV_PT, a, 7))
#define v_cneg(a, s)   ((vsve)svneg_s8_m(a, svcmplt_n_s8(SV_PT, s, 0), a)) /* s < 0 ? -a : a */
#define v_opaque(a)    __asm__("" : "+w"(a))
#define v_anyneg(a)    svptest_any(SV_PT, svcmplt_n_s8(SV_PT, a, 0))
#define v_hard(a)      ((vsve)svreinterpret_s8_u8(svlsr_n_u8_x(SV_PT, svreinterpret_u8_s8(a), 7)))
static inline vsve v_lanes_below(int n)
{
    return svdup_n_s8_z(svwhilelt_b8_s32(0, n), -1);
}
#endif
