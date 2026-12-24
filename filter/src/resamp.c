/* Resamplers and RRC pulse shaping: stage cascades and the streaming driver. */
#include <math.h>
#include <string.h>
#include "filt_int.h"

#define MAX_STAGES 6
#define CHUNK 1024            /* input samples per pass through the cascade */

struct dsp_filt_resamp {
    int fmt, ns, cpu, up, down;
    struct filt_stage st[MAX_STAGES];
    float *buf[MAX_STAGES];   /* cs16: the last stage's cf32 output (stages feed the next one in place) */
    size_t bufn[MAX_STAGES];  /* its capacity, complex samples */
    float *cin;               /* cs16 input converted to cf32, CHUNK samples */
    double delay;             /* in input samples */
};

/* ---- portable stage kernels ---- */

static void poly_ref(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    int L = st->L, M = st->M, T = st->T;
    for (size_t j = 0; j < J; j++)
        for (int q = 0; q < L; q++) {
            const float *xs = x + 2 * (j * M + st->off[q]);
            const float *r = st->taps + (size_t)st->ph[q] * T;
            float ar = 0, ai = 0;
            for (int i = 0; i < T; i++) {
                ar += r[i] * xs[2 * i];
                ai += r[i] * xs[2 * i + 1];
            }
            y[2 * (j * L + q)] = ar;
            y[2 * (j * L + q) + 1] = ai;
        }
}

static void hbdec_ref(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    int K = st->K;
    for (size_t j = 0; j < J; j++) {
        const float *xs = x + 4 * j;
        float ar = 0.5f * xs[2 * (2 * K - 1)], ai = 0.5f * xs[2 * (2 * K - 1) + 1];
        for (int u = 0; u < 2 * K; u++) {
            ar += st->taps[u] * xs[4 * u];
            ai += st->taps[u] * xs[4 * u + 1];
        }
        y[2 * j] = ar;
        y[2 * j + 1] = ai;
    }
}

static void hbint_ref(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    int K = st->K;
    for (size_t j = 0; j < J; j++) {
        const float *xs = x + 2 * j;
        float ar = 0, ai = 0;
        for (int u = 0; u < 2 * K; u++) {
            ar += st->taps[u] * xs[2 * u];
            ai += st->taps[u] * xs[2 * u + 1];
        }
        y[4 * j] = ar;
        y[4 * j + 1] = ai;
        y[4 * j + 2] = xs[2 * K];
        y[4 * j + 3] = xs[2 * K + 1];
    }
}

void filt_stage_run_ref(const struct filt_stage *st, const float *x, float *y, size_t J)
{
    switch (st->type) {
    case ST_FIR: filt_fir_rf32_ref(x, y, J, st->taps, st->T); break;
    case ST_HBDEC: hbdec_ref(st, x, y, J); break;
    case ST_HBINT: hbint_ref(st, x, y, J); break;
    default: poly_ref(st, x, y, J); break;
    }
}

static void stage_run(const struct filt_stage *st, const float *x, float *y, size_t J, int cpu)
{
    if (J == 0)
        return;
#if FILT_NEON
    filt_stage_run_neon(st, x, y, J, cpu);
#else
    (void)cpu;
    filt_stage_run_ref(st, x, y, J);
#endif
}

/* Streaming driver. Period j of this call starts at virtual index
 * pos + j*M of hist ++ in and needs S samples. */
static size_t stage_process(struct filt_stage *st, const float *in, size_t n, float *out, int cpu)
{
    /* hist is the front of a work buffer (H history samples, then room for
     * a chunk). Later stages write their input there in place, so one kernel
     * call covers the chunk. The first stage reads the caller's buffer: only
     * the periods whose window starts in the history (rounded up to whole
     * kernel blocks) run from the work buffer, the rest straight from `in`;
     * copying all input costs about 2 A55 cycles per sample. */
    size_t H = (size_t)st->H, M = (size_t)st->M, pos = (size_t)st->pos, S = (size_t)st->S;
    size_t J = n > pos ? (n - 1 - pos) / M + 1 : 0;
    float *w = st->hist;
    if (in == w + 2 * H) {
        stage_run(st, w + 2 * pos, out, J, cpu);
        if (n >= H)
            filt_copy(w, w + 2 * n, 2 * H);
        else
            memmove(w, w + 2 * n, H * 8);
    } else {
        size_t Js = H > pos ? (H - pos + M - 1) / M : 0;
        Js = (Js + 15) & ~(size_t)15;
        if (Js > J)
            Js = J;
        size_t need = Js ? pos + (Js - 1) * M + S - H : 0;
        if (need > n)
            need = n;
        filt_copy(w + 2 * H, in, 2 * need);
        stage_run(st, w + 2 * pos, out, Js, cpu);
        if (J > Js)
            stage_run(st, in + 2 * (pos + Js * M - H), out + 2 * Js * (size_t)st->L, J - Js, cpu);
        if (n >= H)
            filt_copy(w, in + 2 * (n - H), 2 * H);
        else {
            memmove(w, w + 2 * n, (H - n) * 8);
            filt_copy(w + 2 * (H - n), in, 2 * n);
        }
    }
    st->pos = (int)(pos + J * M - n);
    return J * (size_t)st->L;
}

static size_t stage_max_out(const struct filt_stage *st, size_t n)
{
    return (n / (size_t)st->M + 1) * (size_t)st->L;
}

/* ---- construction ---- */

static int pow2_of(int v)
{
    int k = 0;
    while (v > 1 && !(v & 1)) {
        v >>= 1;
        k++;
    }
    return v == 1 ? k : -1;
}

static int gcd(int a, int b)
{
    while (b) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Stage descriptions without memory; filled by plan(). */
struct sdesc {
    int type, idx;            /* HB: design index; POLY: rational index or -1 - rrc index */
    int L, M, T, K;
    const float *proto;       /* POLY/FIR prototype (natural order), length N */
    int N;
};

static int plan_resamp(int up, int down, struct sdesc *d)
{
    if (up < 1 || down < 1)
        return 0;
    int g = gcd(up, down);
    up /= g;
    down /= g;
    int best = -2, bestk = 99, bestdir = 0;
    for (int i = -1; i < FILT_RAT_N; i++) {
        int L = i < 0 ? 1 : filt_rat_designs[i].L, M = i < 0 ? 1 : filt_rat_designs[i].M;
        long num = (long)up * M, den = (long)down * L;
        long gg = num, b = den;
        while (b) {
            long t = gg % b;
            gg = b;
            b = t;
        }
        num /= gg;
        den /= gg;
        int k, dir;
        if (den == 1 && num <= 16 && (k = pow2_of((int)num)) >= 0)
            dir = 1;
        else if (num == 1 && den <= 16 && (k = pow2_of((int)den)) >= 0)
            dir = -1;
        else
            continue;
        if (k < bestk) {
            best = i;
            bestk = k;
            bestdir = dir;
        }
    }
    if (best == -2)
        return 0;
    int n = 0;
    struct sdesc rat = {0};
    int have_rat = best >= 0;
    if (have_rat) {
        const struct filt_rat_design *r = &filt_rat_designs[best];
        rat.type = ST_POLY;
        rat.idx = best;
        rat.L = r->L;
        rat.M = r->M;
        rat.T = r->T;
        rat.proto = r->h;
        rat.N = r->T * r->L;
    }
    int rat_dec = have_rat && rat.L < rat.M;
    /* HB stage designs: index 0 = HB1 (next to the low rate) */
    if (bestdir < 0) {
        if (!(rat_dec && bestk > 0) && have_rat)
            d[n++] = rat;
        for (int s = bestk - 1; s >= 0; s--) {
            d[n].type = ST_HBDEC;
            d[n].idx = s;
            d[n].L = 1;
            d[n].M = 2;
            d[n].K = filt_hb_designs[s].K;
            n++;
        }
        if (rat_dec && bestk > 0)
            d[n++] = rat;
    } else {
        if (have_rat)
            d[n++] = rat;
        for (int s = 0; s < bestk; s++) {
            d[n].type = ST_HBINT;
            d[n].idx = s;
            d[n].L = 2;
            d[n].M = 1;
            d[n].K = filt_hb_designs[s].K;
            n++;
        }
    }
    if (n == 0) {             /* up == down: a plain copy through a 1-tap FIR */
        static const float one = 1.0f;
        d[0].type = ST_FIR;
        d[0].L = d[0].M = 1;
        d[0].T = 1;
        d[0].proto = &one;
        d[0].N = 1;
        n = 1;
    }
    return n;
}

static const struct filt_rrc_design *rrc_find(float rolloff, int sps)
{
    int pct = (int)lrintf(rolloff * 100.0f);
    if (fabsf(rolloff * 100.0f - (float)pct) > 0.01f)
        return NULL;
    for (int i = 0; i < FILT_RRC_N; i++)
        if (filt_rrc_designs[i].rolloff_pct == pct && filt_rrc_designs[i].sps == sps)
            return &filt_rrc_designs[i];
    return NULL;
}

static int plan_rrc(float rolloff, int sps, int mode, struct sdesc *d)
{
    const struct filt_rrc_design *r = rrc_find(rolloff, sps);
    if (!r || (unsigned)mode > DSP_FILT_RRC_RX_DECIM)
        return 0;
    memset(d, 0, sizeof(*d));
    d->proto = r->h;
    d->N = r->n;
    if (mode == DSP_FILT_RRC_TX) {
        d->type = ST_POLY;
        d->L = sps;
        d->M = 1;
        d->T = (r->n + sps - 1) / sps;
    } else if (mode == DSP_FILT_RRC_RX) {
        d->type = ST_FIR;
        d->L = d->M = 1;
        d->T = r->n;
    } else {
        d->type = ST_POLY;
        d->L = 1;
        d->M = sps;
        d->T = r->n;
    }
    return 1;
}

static size_t stage_bytes(const struct sdesc *d, int *S_out, size_t maxin)
{
    int S, ntaps, nq = 0;
    switch (d->type) {
    case ST_FIR: S = d->T; ntaps = d->T; break;
    case ST_HBDEC: S = 4 * d->K - 1; ntaps = 2 * d->K; break;
    case ST_HBINT: S = 2 * d->K; ntaps = 2 * d->K; break;
    default: {
        int T = (d->T + 1) & ~1;
        S = (d->L - 1) * d->M / d->L + T;
        ntaps = 3 * d->L * T;     /* reversed, then duplicated [t0 t0 t1 t1 ..] */
        nq = d->L;
    }
    }
    *S_out = S;
    return FILT_ALIGN((size_t)(S - 1 + maxin) * 8) +
           FILT_ALIGN((size_t)ntaps * 4) + FILT_ALIGN((size_t)nq * 2 * sizeof(int));
}

static size_t total_bytes(const struct sdesc *d, int n, int fmt)
{
    size_t b = FILT_ALIGN(sizeof(struct dsp_filt_resamp)), cnt = CHUNK;
    for (int i = 0; i < n; i++) {
        int S;
        b += stage_bytes(&d[i], &S, cnt);
        cnt = (cnt / (size_t)d[i].M + 1) * (size_t)d[i].L;
        if (i == n - 1 && fmt == DSP_FILT_CS16)
            b += FILT_ALIGN(cnt * 8);
    }
    if (fmt == DSP_FILT_CS16)
        b += FILT_ALIGN((size_t)CHUNK * 8);
    return b;
}

static struct dsp_filt_resamp *build(void *mem, const struct sdesc *d, int n, int fmt, int up, int down)
{
    struct dsp_filt_resamp *r = mem;
    char *p = (char *)mem + FILT_ALIGN(sizeof(*r));
    memset(r, 0, sizeof(*r));
    r->fmt = fmt;
    r->ns = n;
    r->up = up;
    r->down = down;
    r->cpu = filt_cpu_resolve(DSP_FILT_CPU_AUTO);
    size_t cnt = CHUNK;
    double rate = 1.0;        /* stage input rate relative to the resampler input */
    for (int i = 0; i < n; i++) {
        struct filt_stage *st = &r->st[i];
        int S;
        size_t sb = stage_bytes(&d[i], &S, cnt);
        char *p0 = p;
        memset(st, 0, sizeof(*st));
        st->type = d[i].type;
        st->L = d[i].L;
        st->M = d[i].M;
        st->S = S;
        st->H = S - 1;
        st->K = d[i].K;
        st->hist = (float *)p;                 /* H history + cnt input samples */
        p += FILT_ALIGN((size_t)(st->H + cnt) * 8);
        float *taps = (float *)p;
        if (st->type == ST_HBDEC || st->type == ST_HBINT) {
            const float *g = filt_hb_designs[d[i].idx].g;
            int K = st->K;
            for (int u = 0; u < 2 * K; u++)
                taps[u] = (st->type == ST_HBINT ? 2.0f : 1.0f) * g[2 * K - 1 - u];
            p += FILT_ALIGN((size_t)2 * K * 4);
            st->delay = st->type == ST_HBDEC ? 2 * K - 1 : K - 0.5;
        } else if (st->type == ST_FIR) {
            st->T = d[i].T;
            for (int u = 0; u < st->T; u++)
                taps[u] = d[i].proto[st->T - 1 - u];
            p += FILT_ALIGN((size_t)st->T * 4);
            st->delay = (d[i].N - 1) / 2.0;
        } else {
            int L = st->L, M = st->M, T = (d[i].T + 1) & ~1;
            st->T = T;
            for (int ph = 0; ph < L; ph++)
                for (int k = 0; k < T; k++) {
                    int n0 = ph + (T - 1 - k) * L;
                    float v = n0 < d[i].N ? d[i].proto[n0] : 0.0f;
                    taps[ph * T + k] = v;
                    taps[L * T + 2 * (ph * T + k)] = v;
                    taps[L * T + 2 * (ph * T + k) + 1] = v;
                }
            p += FILT_ALIGN((size_t)3 * L * T * 4);
            st->off = (int *)p;
            st->ph = st->off + L;
            for (int q = 0; q < L; q++) {
                st->off[q] = q * M / L;
                st->ph[q] = q * M % L;
            }
            st->pos0 = st->off[L - 1];   /* output q = L-1 then ends on its base sample */
            p += FILT_ALIGN((size_t)L * 2 * sizeof(int));
            st->delay = (d[i].N - 1) / (2.0 * L);
        }
        st->taps = taps;
        p = p0 + sb;
        r->delay += st->delay / rate;
        rate = rate * st->L / st->M;
        cnt = stage_max_out(st, cnt);
        if (i == n - 1 && fmt == DSP_FILT_CS16) {
            r->buf[i] = (float *)p;
            r->bufn[i] = cnt;
            p += FILT_ALIGN(cnt * 8);
        }
    }
    if (fmt == DSP_FILT_CS16)
        r->cin = (float *)p;
    dsp_filt_resamp_reset(r);
    return r;
}

size_t dsp_filt_resamp_size(int up, int down, dsp_filt_fmt fmt)
{
    struct sdesc d[MAX_STAGES];
    int n = plan_resamp(up, down, d);
    if (!n || (unsigned)fmt > DSP_FILT_CS16)
        return 0;
    return total_bytes(d, n, fmt);
}

dsp_filt_resamp *dsp_filt_resamp_init(void *mem, int up, int down, dsp_filt_fmt fmt)
{
    struct sdesc d[MAX_STAGES];
    int n = plan_resamp(up, down, d);
    if (!n || !mem || ((uintptr_t)mem & 15) || (unsigned)fmt > DSP_FILT_CS16)
        return NULL;
    return build(mem, d, n, fmt, up, down);
}

size_t dsp_filt_rrc_size(float rolloff, int sps, dsp_filt_rrc_mode mode, dsp_filt_fmt fmt)
{
    struct sdesc d;
    if (!plan_rrc(rolloff, sps, mode, &d) || (unsigned)fmt > DSP_FILT_CS16)
        return 0;
    return total_bytes(&d, 1, fmt);
}

dsp_filt_resamp *dsp_filt_rrc_init(void *mem, float rolloff, int sps, dsp_filt_rrc_mode mode,
                                   dsp_filt_fmt fmt)
{
    struct sdesc d;
    if (!plan_rrc(rolloff, sps, mode, &d) || !mem || ((uintptr_t)mem & 15) ||
        (unsigned)fmt > DSP_FILT_CS16)
        return NULL;
    d.idx = -1;
    return build(mem, &d, 1, fmt, d.L, d.M);
}

int dsp_filt_rrc_taps(float rolloff, int sps, float *taps, int max)
{
    const struct filt_rrc_design *r = rrc_find(rolloff, sps);
    if (!r)
        return 0;
    for (int i = 0; i < r->n && i < max; i++)
        taps[i] = r->h[i];
    return r->n;
}

void dsp_filt_resamp_reset(dsp_filt_resamp *r)
{
    for (int i = 0; i < r->ns; i++) {
        memset(r->st[i].hist, 0, (size_t)r->st[i].H * 8);
        r->st[i].pos = r->st[i].pos0;
    }
}

void dsp_filt_resamp_set_cpu(dsp_filt_resamp *r, dsp_filt_cpu cpu)
{
    r->cpu = filt_cpu_resolve(cpu);
}

size_t dsp_filt_resamp_max_out(const dsp_filt_resamp *r, size_t n_in)
{
    /* outputs come in whole periods (L per M inputs) of each stage */
    size_t c = n_in;
    for (int i = 0; i < r->ns; i++)
        c = stage_max_out(&r->st[i], c);
    return c;
}

double dsp_filt_resamp_delay(const dsp_filt_resamp *r)
{
    return r->delay;
}

/* One chunk (<= CHUNK inputs) through all stages; the last stage writes to
 * out. Returns the outputs. */
static size_t run_chunk(dsp_filt_resamp *r, const float *in, size_t n, float *out)
{
    const float *src = in;
    for (int i = 0; i < r->ns; i++) {
        float *dst = (i == r->ns - 1) ? out : r->st[i + 1].hist + 2 * r->st[i + 1].H;
        n = stage_process(&r->st[i], src, n, dst, r->cpu);
        src = dst;
    }
    return n;
}

size_t dsp_filt_resamp_cf32(dsp_filt_resamp *r, const float *in, size_t n_in, float *out)
{
    size_t total = 0;
    if (r->fmt != DSP_FILT_CF32)
        return 0;
    while (n_in) {
        size_t c = n_in < CHUNK ? n_in : CHUNK;
        total += run_chunk(r, in, c, out + 2 * total);
        in += 2 * c;
        n_in -= c;
    }
    return total;
}

size_t dsp_filt_resamp_cs16(dsp_filt_resamp *r, const int16_t *in, size_t n_in, int16_t *out)
{
    size_t total = 0;
    if (r->fmt != DSP_FILT_CS16)
        return 0;
    float *last = r->buf[r->ns - 1];
    while (n_in) {
        size_t c = n_in < CHUNK ? n_in : CHUNK;
        filt_cs16_to_cf32_q15(in, r->cin, c);
        size_t m = run_chunk(r, r->cin, c, last);
        filt_cf32_to_cs16_q15(last, out + 2 * total, m);
        total += m;
        in += 2 * c;
        n_in -= c;
    }
    return total;
}
