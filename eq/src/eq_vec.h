/* Four-lane float vectors for the equalizer kernels: NEON on AArch64, a
 * plain struct elsewhere (and with -DNR5G_NO_SIMD / -DDSP_NO_SIMD). The
 * kernels work across REs (lane i = RE i), so complex numbers are kept as
 * separate real and imaginary vectors and no lane shuffles are needed. */
#ifndef EQ_VEC_H
#define EQ_VEC_H

#include <math.h>
#define AI static inline __attribute__((always_inline))

#if defined(__aarch64__) && !defined(NR5G_NO_SIMD) && !defined(DSP_NO_SIMD)
#define EQ_NEON 1
#include <arm_neon.h>
typedef float32x4_t vf;
AI vf vf_dup(float a) { return vdupq_n_f32(a); }
AI vf vf_add(vf a, vf b) { return vaddq_f32(a, b); }
AI vf vf_sub(vf a, vf b) { return vsubq_f32(a, b); }
AI vf vf_mul(vf a, vf b) { return vmulq_f32(a, b); }
AI vf vf_neg(vf a) { return vnegq_f32(a); }
AI vf vf_fma(vf c, vf a, vf b) { return vfmaq_f32(c, a, b); }  /* c + a*b */
AI vf vf_fms(vf c, vf a, vf b) { return vfmsq_f32(c, a, b); }  /* c - a*b */
AI vf vf_max(vf a, vf b) { return vmaxq_f32(a, b); }
AI vf vf_min(vf a, vf b) { return vminq_f32(a, b); }
/* 1/d: estimate (8 bits) and one Newton step, relative error < 1e-5;
 * three q-form ops against a 10-cycle-throughput FDIV on the A55. */
AI vf vf_recip(vf d)
{
    vf e = vrecpeq_f32(d);
    return vmulq_f32(e, vrecpsq_f32(d, e));
}
/* 1/d to full float precision: two Newton steps (LDL pivots, whose
 * error the condition number amplifies). */
AI vf vf_recip2(vf d)
{
    vf e = vrecpeq_f32(d);
    e = vmulq_f32(e, vrecpsq_f32(d, e));
    return vmulq_f32(e, vrecpsq_f32(d, e));
}
#ifndef EQ_LD2
/* Deinterleave with two LDR Q + UZP1/UZP2 rather than LD2: in the
 * Cortex-A55 model LD2 occupies the load pipe 4 cycles and its 7-cycle
 * in-order write-back holds back the FP ops behind it; likewise ZIP + STR
 * rather than ST2. */
/* 1/sqrt(d): estimate and two Newton steps */
AI vf vf_rsqrt(vf d)
{
    vf e = vrsqrteq_f32(d);
    e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(d, e), e));
    return vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(d, e), e));
}
AI void vf_lanes(vf a, float *t) { vst1q_f32(t, a); }
AI void vf_ld2(const float *p, vf *re, vf *im)
{
    vf a = vld1q_f32(p), b = vld1q_f32(p + 4);
    *re = vuzp1q_f32(a, b);
    *im = vuzp2q_f32(a, b);
}
AI void vf_st2(float *p, vf re, vf im)
{
    vst1q_f32(p, vzip1q_f32(re, im));
    vst1q_f32(p + 4, vzip2q_f32(re, im));
}
#else
AI void vf_ld2(const float *p, vf *re, vf *im)
{
    float32x4x2_t t = vld2q_f32(p);
    *re = t.val[0];
    *im = t.val[1];
}
AI void vf_st2(float *p, vf re, vf im)
{
    float32x4x2_t t;
    t.val[0] = re;
    t.val[1] = im;
    vst2q_f32(p, t);
}
#endif
AI vf vf_ld(const float *p) { return vld1q_f32(p); }
AI void vf_st(float *p, vf a) { vst1q_f32(p, a); }
AI vf vf_ld1r(const float *p) { return vld1q_dup_f32(p); }
/* c + a * b[lane], c - a * b[lane] */
#define vf_fma_lane(c, a, b, l) vfmaq_laneq_f32(c, a, b, l)
#define vf_fms_lane(c, a, b, l) vfmsq_laneq_f32(c, a, b, l)
#define vf_dup_lane(a, l) vdupq_laneq_f32(a, l)
AI vf vf_set(float a, float b, float c, float d)
{
    float t[4] = {a, b, c, d};
    return vld1q_f32(t);
}
#else
#define EQ_NEON 0
typedef struct { float v[4]; } vf;
#define VF_MAP2(name, expr) \
    AI vf name(vf a, vf b) { vf r; for (int i = 0; i < 4; i++) r.v[i] = (expr); return r; }
AI vf vf_dup(float a) { vf r; for (int i = 0; i < 4; i++) r.v[i] = a; return r; }
VF_MAP2(vf_add, a.v[i] + b.v[i])
VF_MAP2(vf_sub, a.v[i] - b.v[i])
VF_MAP2(vf_mul, a.v[i] * b.v[i])
VF_MAP2(vf_max, a.v[i] > b.v[i] ? a.v[i] : b.v[i])
VF_MAP2(vf_min, a.v[i] < b.v[i] ? a.v[i] : b.v[i])
AI vf vf_neg(vf a) { vf r; for (int i = 0; i < 4; i++) r.v[i] = -a.v[i]; return r; }
AI vf vf_fma(vf c, vf a, vf b) { vf r; for (int i = 0; i < 4; i++) r.v[i] = c.v[i] + a.v[i] * b.v[i]; return r; }
AI vf vf_fms(vf c, vf a, vf b) { vf r; for (int i = 0; i < 4; i++) r.v[i] = c.v[i] - a.v[i] * b.v[i]; return r; }
AI vf vf_recip(vf d) { vf r; for (int i = 0; i < 4; i++) r.v[i] = 1.0f / d.v[i]; return r; }
AI vf vf_recip2(vf d) { return vf_recip(d); }
AI vf vf_rsqrt(vf d) { vf r; for (int i = 0; i < 4; i++) r.v[i] = 1.0f / sqrtf(d.v[i]); return r; }
AI void vf_lanes(vf a, float *t) { for (int i = 0; i < 4; i++) t[i] = a.v[i]; }
AI void vf_ld2(const float *p, vf *re, vf *im)
{
    for (int i = 0; i < 4; i++) { re->v[i] = p[2 * i]; im->v[i] = p[2 * i + 1]; }
}
AI void vf_st2(float *p, vf re, vf im)
{
    for (int i = 0; i < 4; i++) { p[2 * i] = re.v[i]; p[2 * i + 1] = im.v[i]; }
}
AI vf vf_ld(const float *p) { vf r; for (int i = 0; i < 4; i++) r.v[i] = p[i]; return r; }
AI void vf_st(float *p, vf a) { for (int i = 0; i < 4; i++) p[i] = a.v[i]; }
AI vf vf_ld1r(const float *p) { return vf_dup(*p); }
AI vf vf_fma_lane_(vf c, vf a, vf b, int l) { return vf_fma(c, a, vf_dup(b.v[l])); }
AI vf vf_fms_lane_(vf c, vf a, vf b, int l) { return vf_fms(c, a, vf_dup(b.v[l])); }
#define vf_fma_lane(c, a, b, l) vf_fma_lane_(c, a, b, l)
#define vf_fms_lane(c, a, b, l) vf_fms_lane_(c, a, b, l)
#define vf_dup_lane(a, l) vf_dup((a).v[l])
AI vf vf_set(float a, float b, float c, float d) { vf r = {{a, b, c, d}}; return r; }
#endif

#endif
