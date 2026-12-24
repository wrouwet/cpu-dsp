/* Streaming FIR filters: object handling and the portable kernels. */
#include <stdlib.h>
#include <string.h>
#include "filt_int.h"

struct dsp_filt_fir {
    int type, T, H, cpu;
    void *taps;               /* reversed taps; CTAPS: re[Tp] then im[Tp] */
    void *hist;               /* H samples */
    void *stage;              /* 2H samples */
};

static size_t samp_bytes(int type) { return type == DSP_FILT_CS16_RTAPS ? 4 : 8; }
static int pad8(int n) { return (n + 7) & ~7; }

static size_t taps_bytes(int type, int T)
{
    switch (type) {
    case DSP_FILT_CF32_RTAPS: return (size_t)pad8(T) * 4;
    case DSP_FILT_CF32_CTAPS: return (size_t)pad8(T) * 8;
    default: return (size_t)pad8(T) * 2;
    }
}

size_t dsp_filt_fir_size(dsp_filt_fir_type type, int T)
{
    if (T < 1 || T > DSP_FILT_FIR_MAX_TAPS || (unsigned)type > DSP_FILT_CS16_RTAPS)
        return 0;
    size_t sb = samp_bytes(type);
    return FILT_ALIGN(sizeof(struct dsp_filt_fir)) + FILT_ALIGN(taps_bytes(type, T)) +
           FILT_ALIGN((size_t)(T - 1) * sb) + FILT_ALIGN((size_t)2 * (T - 1) * sb);
}

dsp_filt_fir *dsp_filt_fir_init(void *mem, dsp_filt_fir_type type, const void *taps, int T)
{
    if (!mem || !taps || ((uintptr_t)mem & 15) || !dsp_filt_fir_size(type, T))
        return NULL;
    if (type == DSP_FILT_CS16_RTAPS) {
        long s = 0;
        for (int k = 0; k < T; k++)
            s += labs((long)((const int16_t *)taps)[k]);
        if (s > 65535)
            return NULL;
    }
    struct dsp_filt_fir *f = mem;
    size_t sb = samp_bytes(type);
    char *p = (char *)mem + FILT_ALIGN(sizeof(*f));
    memset(f, 0, sizeof(*f));
    f->type = type;
    f->T = T;
    f->H = T - 1;
    f->cpu = filt_cpu_resolve(DSP_FILT_CPU_AUTO);
    f->taps = p;
    memset(p, 0, taps_bytes(type, T));
    p += FILT_ALIGN(taps_bytes(type, T));
    f->hist = p;
    p += FILT_ALIGN((size_t)f->H * sb);
    f->stage = p;
    int Tp = pad8(T);
    for (int u = 0; u < T; u++) {
        int k = T - 1 - u;
        if (type == DSP_FILT_CF32_RTAPS)
            ((float *)f->taps)[u] = ((const float *)taps)[k];
        else if (type == DSP_FILT_CF32_CTAPS) {
            ((float *)f->taps)[u] = ((const float *)taps)[2 * k];
            ((float *)f->taps)[Tp + u] = ((const float *)taps)[2 * k + 1];
        } else
            ((int16_t *)f->taps)[u] = ((const int16_t *)taps)[k];
    }
    dsp_filt_fir_reset(f);
    return f;
}

void dsp_filt_fir_reset(dsp_filt_fir *f)
{
    memset(f->hist, 0, (size_t)f->H * samp_bytes(f->type));
}

void dsp_filt_fir_set_cpu(dsp_filt_fir *f, dsp_filt_cpu cpu)
{
    f->cpu = filt_cpu_resolve(cpu);
}

/* ---- portable kernels ---- */

void filt_fir_rf32_ref(const float *x, float *y, size_t n, const float *r, int T)
{
    for (size_t j = 0; j < n; j++) {
        float ar = 0, ai = 0;
        const float *xs = x + 2 * j;
        for (int u = 0; u < T; u++) {
            ar += r[u] * xs[2 * u];
            ai += r[u] * xs[2 * u + 1];
        }
        y[2 * j] = ar;
        y[2 * j + 1] = ai;
    }
}

void filt_fir_cf32c_ref(const float *x, float *y, size_t n, const float *rc, int T)
{
    const float *rr = rc, *ri = rc + pad8(T);
    for (size_t j = 0; j < n; j++) {
        float ar = 0, ai = 0;
        const float *xs = x + 2 * j;
        for (int u = 0; u < T; u++) {
            ar += rr[u] * xs[2 * u] - ri[u] * xs[2 * u + 1];
            ai += rr[u] * xs[2 * u + 1] + ri[u] * xs[2 * u];
        }
        y[2 * j] = ar;
        y[2 * j + 1] = ai;
    }
}

static inline int16_t sat16(int32_t v)
{
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

void filt_fir_rs16_ref(const int16_t *x, int16_t *y, size_t n, const int16_t *r, int T)
{
    for (size_t j = 0; j < n; j++) {
        int32_t ar = 0, ai = 0;
        const int16_t *xs = x + 2 * j;
        for (int u = 0; u < T; u++) {
            ar += (int32_t)r[u] * xs[2 * u];
            ai += (int32_t)r[u] * xs[2 * u + 1];
        }
        /* |acc| <= 32768 * 65535 < 2^31; + 2^14 cannot overflow either */
        y[2 * j] = sat16((int32_t)(((int64_t)ar + 16384) >> 15));
        y[2 * j + 1] = sat16((int32_t)(((int64_t)ai + 16384) >> 15));
    }
}

/* ---- streaming driver ---- */

static void run(const struct dsp_filt_fir *f, const void *x, void *y, size_t n)
{
#if FILT_NEON
    switch (f->type) {
    case DSP_FILT_CF32_RTAPS: filt_fir_rf32_neon(x, y, n, f->taps, f->T, f->cpu); break;
    case DSP_FILT_CF32_CTAPS: filt_fir_cf32c_neon(x, y, n, f->taps, f->T, f->cpu); break;
    default: filt_fir_rs16_neon(x, y, n, f->taps, f->T, f->cpu); break;
    }
#else
    switch (f->type) {
    case DSP_FILT_CF32_RTAPS: filt_fir_rf32_ref(x, y, n, f->taps, f->T); break;
    case DSP_FILT_CF32_CTAPS: filt_fir_cf32c_ref(x, y, n, f->taps, f->T); break;
    default: filt_fir_rs16_ref(x, y, n, f->taps, f->T); break;
    }
#endif
}

/* Output j uses the virtual stream hist ++ in at [j, j+H]. The first
 * min(n, H) outputs come from stage = hist ++ in[0..H-1], the rest straight
 * from in. */
static void fir_process(dsp_filt_fir *f, const void *in, void *out, size_t n)
{
    size_t sb = samp_bytes(f->type), H = (size_t)f->H;
    const char *ci = in;
    char *co = out;
    if (n == 0)
        return;
    if (H == 0) {
        run(f, in, out, n);
        return;
    }
    size_t m = n < H ? n : H;
    memcpy(f->stage, f->hist, H * sb);
    memcpy((char *)f->stage + H * sb, ci, m * sb);
    run(f, f->stage, co, m);
    if (n > H)
        run(f, ci, co + H * sb, n - H);
    if (n >= H)
        memcpy(f->hist, ci + (n - H) * sb, H * sb);
    else
        memcpy(f->hist, (char *)f->stage + n * sb, H * sb);
}

void dsp_filt_fir_cf32(dsp_filt_fir *f, const float *in, float *out, size_t n)
{
    if (f->type != DSP_FILT_CS16_RTAPS)
        fir_process(f, in, out, n);
}

void dsp_filt_fir_cs16(dsp_filt_fir *f, const int16_t *in, int16_t *out, size_t n)
{
    if (f->type == DSP_FILT_CS16_RTAPS)
        fir_process(f, in, out, n);
}
