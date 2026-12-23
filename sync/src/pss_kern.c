/* PSS sliding correlation kernels: int8 I/Q samples against three int8
 * replicas, |c|^2 summed over nseg segments, for every lag.
 *
 * Layout trick ("lanes are lags"): SDOT by element multiplies the four
 * 4-byte groups of a 16-byte sample load by one 4-byte group of the
 * replica. A 4-byte group is two complex samples, so lane j of a load at
 * sample n + k holds samples n + k + 2j, n + k + 2j + 1: exactly what lag
 * n + 2j needs at taps k, k + 1. A second load at n + 1 + k serves the odd
 * lags. Every multiply is useful (16 MACs per SDOT), no horizontal
 * reductions are needed, and the replica stays in four-tap-pair registers:
 *   re: bytes (pr_k, pi_k, pr_k+1, pi_k+1)  . (xr, xi, xr, xi) = Re x conj p
 *   im: bytes (-pi_k, pr_k, -pi_k+1, pr_k+1) . (xr, xi, xr, xi) = Im x conj p
 * Per 8 taps and 8 lags: 8 sample loads, 6 replica loads, 48 SDOTs for the
 * three hypotheses (0.25 SDOT per complex MAC).
 *
 * Packed replica (pss_pack): for h in 0..2, group g in 0..L/8-1:
 *   rep[(h * L/8 + g) * 32 + 0..15]  re pattern, taps 8g..8g+7
 *   rep[(h * L/8 + g) * 32 + 16..31] im pattern
 * Accumulators are exact int32 (|x|,|p| <= 128, at most 2 x 2048 products
 * per lane); |c_s|^2 is formed in float. */
#include "sync_internal.h"

void sync_pss_corr_s8_c(const int8_t *x, const int8_t *rep, int L, int nseg, long nlag,
                        float *out, long ostride)
{
    int G = L / 8, gs = G / nseg;
    for (long n = 0; n < nlag; n++) {
        for (int h = 0; h < 3; h++) {
            float m = 0;
            for (int s = 0; s < nseg; s++) {
                int32_t cr = 0, ci = 0;
                for (int g = s * gs; g < (s + 1) * gs; g++) {
                    const int8_t *r = rep + (h * G + g) * 32;
                    const int8_t *xs = x + 2 * (n + 8 * g);
                    for (int b = 0; b < 16; b++) {
                        cr += xs[b] * r[b];
                        ci += xs[b] * r[16 + b];
                    }
                }
                m += (float)cr * (float)cr + (float)ci * (float)ci;
            }
            out[h * ostride + n] = m;
        }
    }
}

#ifdef SYNC_NEON
/* Intrinsics version: 8 lags per iteration, all three hypotheses. */
void sync_pss_corr_s8_neon(const int8_t *x, const int8_t *rep, int L, int nseg, long nlag,
                           float *out, long ostride)
{
    int G = L / 8, gs = G / nseg;
    for (long n = 0; n < nlag; n += 8) {
        float32x4_t me[3], mo[3];
        for (int h = 0; h < 3; h++) me[h] = mo[h] = vdupq_n_f32(0);
        for (int s = 0; s < nseg; s++) {
            int32x4_t ae[3][2], ao[3][2];
            for (int h = 0; h < 3; h++)
                ae[h][0] = ae[h][1] = ao[h][0] = ao[h][1] = vdupq_n_s32(0);
            for (int g = s * gs; g < (s + 1) * gs; g++) {
                const int8_t *xs = x + 2 * (n + 8 * g);
                int8x16_t xe0 = vld1q_s8(xs), xe1 = vld1q_s8(xs + 4), xe2 = vld1q_s8(xs + 8),
                          xe3 = vld1q_s8(xs + 12);
                int8x16_t xo0 = vld1q_s8(xs + 2), xo1 = vld1q_s8(xs + 6), xo2 = vld1q_s8(xs + 10),
                          xo3 = vld1q_s8(xs + 14);
                for (int h = 0; h < 3; h++) {
                    const int8_t *r = rep + (h * G + g) * 32;
                    int8x16_t rr = vld1q_s8(r), ri = vld1q_s8(r + 16);
                    ae[h][0] = vdotq_laneq_s32(ae[h][0], xe0, rr, 0);
                    ae[h][1] = vdotq_laneq_s32(ae[h][1], xe0, ri, 0);
                    ao[h][0] = vdotq_laneq_s32(ao[h][0], xo0, rr, 0);
                    ao[h][1] = vdotq_laneq_s32(ao[h][1], xo0, ri, 0);
                    ae[h][0] = vdotq_laneq_s32(ae[h][0], xe1, rr, 1);
                    ae[h][1] = vdotq_laneq_s32(ae[h][1], xe1, ri, 1);
                    ao[h][0] = vdotq_laneq_s32(ao[h][0], xo1, rr, 1);
                    ao[h][1] = vdotq_laneq_s32(ao[h][1], xo1, ri, 1);
                    ae[h][0] = vdotq_laneq_s32(ae[h][0], xe2, rr, 2);
                    ae[h][1] = vdotq_laneq_s32(ae[h][1], xe2, ri, 2);
                    ao[h][0] = vdotq_laneq_s32(ao[h][0], xo2, rr, 2);
                    ao[h][1] = vdotq_laneq_s32(ao[h][1], xo2, ri, 2);
                    ae[h][0] = vdotq_laneq_s32(ae[h][0], xe3, rr, 3);
                    ae[h][1] = vdotq_laneq_s32(ae[h][1], xe3, ri, 3);
                    ao[h][0] = vdotq_laneq_s32(ao[h][0], xo3, rr, 3);
                    ao[h][1] = vdotq_laneq_s32(ao[h][1], xo3, ri, 3);
                }
            }
            for (int h = 0; h < 3; h++) {
                float32x4_t er = vcvtq_f32_s32(ae[h][0]), ei = vcvtq_f32_s32(ae[h][1]);
                float32x4_t orr = vcvtq_f32_s32(ao[h][0]), oi = vcvtq_f32_s32(ao[h][1]);
                me[h] = vfmaq_f32(vfmaq_f32(me[h], er, er), ei, ei);
                mo[h] = vfmaq_f32(vfmaq_f32(mo[h], orr, orr), oi, oi);
            }
        }
        for (int h = 0; h < 3; h++) {
            vst1q_f32(out + h * ostride + n, vzip1q_f32(me[h], mo[h]));
            vst1q_f32(out + h * ostride + n + 4, vzip2q_f32(me[h], mo[h]));
        }
    }
}
#endif
