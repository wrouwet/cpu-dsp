/* ArmRAL 26.10 vs cpu-dsp sync on the overlapping primitives. AArch64 only.
 *
 * A PSS search is a sliding complex correlation: with ArmRAL it is one
 * armral_cmplx_vecdot_* per lag and hypothesis (the replica conjugated
 * once), or armral_corr_coeff_i16 per lag for a normalised metric; sync
 * does all lags and hypotheses in one call (dsp_sync_pss_correlate). PRACH
 * needs an element-wise complex multiply (armral_cmplx_vecmul_f32).
 *
 *   armral_vs_sync check                 same correlation peaks
 *   armral_vs_sync mark <case>           one run between sync_mark() calls
 *                                        (tools/mca_trace.py)
 *   armral_vs_sync time <case>           wall clock (native Arm only)
 * Cases: sync_pss, armral_vecdot_i16, armral_vecdot_i16_32bit,
 *        armral_vecdot_f32, armral_corr_coeff, armral_vecmul839
 * (NR PSS, L = 128, 2048 lags x 3 hypotheses).
 *
 * Build (cross): aarch64-linux-gnu-gcc -O2 -mcpu=cortex-a55 -c this.c -I<armral>/include
 *   -Isync/include; link with g++ -static ... libdsp_sync.a libarmral.a -lm.
 * Native: gcc ... -lstdc++ -lm. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "dsp/sync.h"

#define L 128
#define NLAG 2048

__attribute__((noinline)) void sync_mark(void) { __asm__ volatile("" ::: "memory"); }

static int16_t xs[2 * (NLAG + L)];
static float xf[2 * (NLAG + L)];
static armral_cmplx_int16_t xq[NLAG + L], xa[NLAG + L], pa[3][L], pn[3][L];   /* conj / plain replica */
static armral_cmplx_f32_t xfa[NLAG + L], pfa[3][L];
static float rep[3][2 * L];
static float met[3][NLAG];
static dsp_sync_pss *pss;

static void setup(void)
{
    uint64_t s = 1;
    for (int i = 0; i < 2 * (NLAG + L); i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        xs[i] = (int16_t)((int)(s >> 52) - 2048);
    }
    for (int h = 0; h < 3; h++) {   /* the NR PSS replica */
        int8_t d[127];
        float X[2 * L] = {0};
        dsp_sync_nr_pss_seq(h, d);
        for (int n = 0; n < 127; n++) X[2 * ((n - 64 + L) % L)] = d[n];
        dsp_sync_fft(NULL, L, 1, X, rep[h]);
        float mx = 0;
        for (int i = 0; i < 2 * L; i++) mx = fmaxf(mx, fabsf(rep[h][i]));
        for (int k = 0; k < L; k++) {
            pa[h][k].re = (int16_t)lrintf(rep[h][2 * k] / mx * 16000);
            pa[h][k].im = (int16_t)lrintf(-rep[h][2 * k + 1] / mx * 16000);   /* conj */
            pn[h][k].re = pa[h][k].re;
            pn[h][k].im = (int16_t)-pa[h][k].im;   /* corr_coeff conjugates itself */
            pfa[h][k].re = rep[h][2 * k];
            pfa[h][k].im = -rep[h][2 * k + 1];
        }
    }
    /* plant PSS 1 at lag 700 */
    float mx = 0;
    for (int i = 0; i < 2 * L; i++) mx = fmaxf(mx, fabsf(rep[1][i]));
    for (int k = 0; k < L; k++) {
        xs[2 * (700 + k)] += (int16_t)(rep[1][2 * k] / mx * 3000);
        xs[2 * (700 + k) + 1] += (int16_t)(rep[1][2 * k + 1] / mx * 3000);
    }
    for (int i = 0; i < NLAG + L; i++) {
        xa[i].re = xs[2 * i]; xa[i].im = xs[2 * i + 1];
        /* corr_coeff overflows (wrong peak) at full 13-bit input; 2 bits of headroom */
        xq[i].re = (int16_t)(xs[2 * i] / 4); xq[i].im = (int16_t)(xs[2 * i + 1] / 4);
        xf[2 * i] = xs[2 * i]; xf[2 * i + 1] = xs[2 * i + 1];
        xfa[i].re = xf[2 * i]; xfa[i].im = xf[2 * i + 1];
    }
    struct dsp_sync_pss_cfg c = {.rat = DSP_SYNC_NR, .nfft = L, .fs = 1.92e6, .k0 = DSP_SYNC_K0_DEFAULT,
                                 .method = DSP_SYNC_PSS_DIRECT};
    pss = dsp_sync_pss_new(&c);
}

static double run(const char *c)
{
    double sink = 0;
    if (!strcmp(c, "sync_pss")) {
        struct dsp_sync_pss_peak b[3];
        dsp_sync_pss_correlate(pss, xs, NLAG + L - 1, &met[0][0], b);
        sink = b[1].pos;
    } else if (!strncmp(c, "armral_vecdot", 13)) {
        int mode = !strcmp(c, "armral_vecdot_f32") ? 2 : !strcmp(c, "armral_vecdot_i16_32bit") ? 1 : 0;
        for (int l = 0; l < NLAG; l++)
            for (int h = 0; h < 3; h++) {
                if (mode == 2) {
                    armral_cmplx_f32_t r;
                    armral_cmplx_vecdot_f32(L, xfa + l, pfa[h], &r);
                    met[h][l] = r.re * r.re + r.im * r.im;
                } else {
                    armral_cmplx_int16_t r;
                    if (mode) armral_cmplx_vecdot_i16_32bit(L, xa + l, pa[h], &r);
                    else armral_cmplx_vecdot_i16(L, xa + l, pa[h], &r);
                    met[h][l] = (float)r.re * r.re + (float)r.im * r.im;
                }
            }
        sink = met[1][700];
    } else if (!strcmp(c, "armral_corr_coeff")) {
        for (int l = 0; l < NLAG; l++)
            for (int h = 0; h < 3; h++) {
                armral_cmplx_int16_t r;
                armral_corr_coeff_i16(L, xq + l, pn[h], &r);
                met[h][l] = (float)r.re * r.re + (float)r.im * r.im;
            }
        sink = met[1][700];
    } else if (!strcmp(c, "armral_vecmul839")) {
        static armral_cmplx_f32_t a[839], b[839], o[839];
        armral_cmplx_vecmul_f32(839, a, b, o);
        sink = o[0].re;
    }
    return sink;
}

static long argmax(const float *m, long n)
{
    long b = 0;
    for (long i = 1; i < n; i++) if (m[i] > m[b]) b = i;
    return b;
}

int main(int argc, char **argv)
{
    const char *im = getenv("DSP_SYNC_IMPL");   /* a55 | a78: force sync's kernel variant */
    if (im) dsp_sync_set_impl(!strcmp(im, "a55") ? DSP_SYNC_IMPL_A55 : DSP_SYNC_IMPL_A78);
    setup();
    if (argc < 2 || !strcmp(argv[1], "check")) {
        static const char *cs[] = {"sync_pss", "armral_vecdot_i16_32bit", "armral_vecdot_f32", "armral_corr_coeff"};
        int fail = 0;
        for (int i = 0; i < 4; i++) {
            run(cs[i]);
            long b1 = argmax(met[1], NLAG);
            printf("%-26s peak of hypothesis 1 at lag %ld\n", cs[i], b1);
            fail += b1 != 700;
        }
        return fail;
    }
    if (argc < 3) return 1;
    run(argv[2]);
    if (!strcmp(argv[1], "mark")) {
        sync_mark();
        run(argv[2]);
        sync_mark();
        return 0;
    }
    struct timespec t0, t1;
    int it = 0;
    double el;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    do {
        run(argv[2]);
        it++;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        el = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    } while (el < 1.0);
    printf("%-26s %10.2f us per call (%d lags x 3 hypotheses)\n", argv[2], el / it * 1e6, NLAG);
    return 0;
}
