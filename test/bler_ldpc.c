/* BLER of the int8 decoder vs a floating-point layered BP decoder (exact
 * box-plus) on identical frames: encode, rate match (rv0), QPSK over AWGN,
 * rate recover, decode.
 *
 * bler_ldpc <bg> <K'> <E> <snr_lo> <snr_hi> <step> <frames> [max_iter] [scale] [offset] [c2v_max]
 * SNR is Es/N0 in dB for QPSK.
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nr5g/nr5g.h"
#include "ldpc_int.h"

static struct nr5g_ldpc_seg seg;
static struct nr5g_ldpc_rm rm;
static int frames, max_iter = 10, offset = 2, cmax = 0;
static double scale = 4, sigma;

struct result { long fx, ff, itx, itf; };

static uint64_t xs(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
static double gauss(uint64_t *s)
{
    double u = ((xs(s) >> 11) + 1.0) / 9007199254740993.0, v = ((xs(s) >> 11) + 1.0) / 9007199254740993.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

static int syndrome_ok_float(const struct ldpc_graph *g, const float *a)
{
    int Z = g->Z;
    for (int r = 0; r < g->rows; r++) {
        const struct ldpc_row *rw = &g->row[r];
        int n = rw->d + (rw->deg1_col >= 0);
        for (int i = 0; i < Z; i++) {
            int p = 0;
            for (int e = 0; e < n; e++) {
                const struct ldpc_edge *ed = &g->edge[rw->first + e];
                p ^= a[ed->col * Z + (i + ed->shift) % Z] < 0;
            }
            if (p)
                return 0;
        }
    }
    return 1;
}

/* Floating-point layered BP, exact check update via tanh. */
static int decode_float(const struct ldpc_graph *g, const float *w, uint8_t *c, float *a, float *c2v)
{
    int Z = g->Z, it;
    for (int col = 0; col < g->cols; col++)
        for (int i = 0; i < Z; i++)
            a[col * Z + i] = col < 2 ? 0 : w[(col - 2) * Z + i];
    memset(c2v, 0, sizeof(float) * LDPC_MAX_EDGES * Z);
    for (it = 1; it <= max_iter; it++) {
        int fail = 0;
        for (int r = 0; r < g->rows; r++) {
            const struct ldpc_row *rw = &g->row[r];
            int n = rw->d + (rw->deg1_col >= 0);
            const struct ldpc_edge *ed = &g->edge[rw->first];
            float *cv = c2v + rw->first * Z;
            for (int i = 0; i < Z; i++) {
                float v[LDPC_MAX_ROWDEG + 1], t[LDPC_MAX_ROWDEG + 1], prod = 1;
                int hard = 0;
                for (int e = 0; e < n; e++) {
                    int idx = ed[e].col * Z + (i + ed[e].shift) % Z;
                    v[e] = a[idx] - cv[e * Z + i];
                    float x = tanhf(fminf(fmaxf(v[e] * 0.5f, -15.f), 15.f));
                    if (fabsf(x) < 1e-7f)
                        x = x < 0 ? -1e-7f : 1e-7f;
                    t[e] = x;
                    prod *= x;
                }
                for (int e = 0; e < n; e++) {
                    float q = prod / t[e];
                    q = fminf(fmaxf(q, -0.9999999f), 0.9999999f);
                    float cvn = 2 * atanhf(q);
                    int idx = ed[e].col * Z + (i + ed[e].shift) % Z;
                    a[idx] = v[e] + cvn;
                    cv[e * Z + i] = cvn;
                    hard ^= a[idx] < 0;
                }
                fail |= hard;
            }
        }
        if (!fail && syndrome_ok_float(g, a))
            break;
    }
    for (int j = 0; j < g->kb * Z; j++)
        c[j] = a[j] < 0;
    return it <= max_iter ? it : -max_iter;
}

static int nthreads = 4, next_frame;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static void *worker(void *arg)
{
    struct result *res = arg;
    const struct ldpc_graph *g = ldpc_graph(seg.bg, seg.Z);
    struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
    uint8_t *c = malloc(8448), *d = malloc(68 * 384), *e = malloc(rm.E), *o = malloc(8448);
    int8_t *el = malloc(rm.E), *w = malloc(68 * 384);
    float *ef = malloc(sizeof(float) * rm.E), *wf = malloc(sizeof(float) * 68 * 384);
    float *a = malloc(sizeof(float) * 68 * 384), *c2v = malloc(sizeof(float) * LDPC_MAX_EDGES * 384);
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = max_iter, .offset = offset, .c2v_max = cmax,
                                    .n_rx = rm.E + seg.F < seg.N ? rm.E + seg.F : seg.N};
    for (;;) {
        pthread_mutex_lock(&mu);
        int f = next_frame++;
        pthread_mutex_unlock(&mu);
        if (f >= frames)
            break;
        uint64_t s = 0x9E3779B97F4A7C15ull * (f + 1) ^ (uint64_t)(sigma * 1e6);
        for (int i = 0; i < seg.K; i++)
            c[i] = i < seg.K_prime ? xs(&s) & 1 : 0;
        nr5g_ldpc_encode(&seg, c, d);
        nr5g_ldpc_rate_match(&seg, &rm, d, e);
        for (uint32_t i = 0; i < rm.E; i++) {
            /* QPSK: each bit sees real-valued noise of variance sigma^2. */
            double y = (e[i] ? -1 : 1) + sigma * gauss(&s);
            double L = 2 * y / (sigma * sigma);
            ef[i] = L;
            long q = lrint(L * scale);
            el[i] = q > 127 ? 127 : q < -127 ? -127 : q;
        }
        memset(w, 0, seg.N);
        nr5g_ldpc_rate_recover(&seg, &rm, el, w);
        /* Float soft buffer: same bit selection, unquantised. */
        memset(wf, 0, sizeof(float) * seg.N);
        {
            uint32_t k = 0, j = rm.k0, R = rm.E / rm.Qm;
            uint32_t flo = seg.K_prime - 2 * seg.Z, fhi = seg.K - 2 * seg.Z;
            while (k < rm.E) {
                if (j >= rm.Ncb) j = 0;
                if (j >= flo && j < fhi) { j++; continue; }
                wf[j] += ef[(k % R) * rm.Qm + k / R];
                k++; j++;
            }
            for (uint32_t i = flo; i < fhi; i++)
                wf[i] = 1e4f;
        }
        int r1 = nr5g_ldpc_decode(dec, &seg, &cfg, w, o);
        int bad1 = memcmp(o, c, seg.K_prime) != 0;
        int r2 = decode_float(g, wf, o, a, c2v);
        int bad2 = memcmp(o, c, seg.K_prime) != 0;
        pthread_mutex_lock(&mu);
        res->fx += bad1;
        res->ff += bad2;
        res->itx += abs(r1);
        res->itf += abs(r2);
        pthread_mutex_unlock(&mu);
    }
    free(c); free(d); free(e); free(o); free(el); free(w); free(ef); free(wf); free(a); free(c2v);
    nr5g_ldpc_dec_free(dec);
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: %s bg K' E snr_lo snr_hi step frames [max_iter] [scale] [offset] [c2v_max]\n", argv[0]);
        return 1;
    }
    int bg = atoi(argv[1]);
    uint32_t Kp = atoi(argv[2]), E = atoi(argv[3]);
    double lo = atof(argv[4]), hi = atof(argv[5]), step = atof(argv[6]);
    frames = atoi(argv[7]);
    if (argc > 8) max_iter = atoi(argv[8]);
    if (argc > 9) scale = atof(argv[9]);
    if (argc > 10) offset = atoi(argv[10]);
    if (argc > 11) cmax = atoi(argv[11]);
    if (nr5g_ldpc_segment(Kp, bg, &seg) || seg.C != 1) {
        fprintf(stderr, "K' must fit one code block\n");
        return 1;
    }
    nr5g_ldpc_rm_params(&seg, 0, E, 2, 0, &rm);
    printf("# bg%d Z=%d K'=%d E=%u R=%.3f iter<=%d scale=%g offset=%d c2v_max=%d frames=%d\n",
           bg, seg.Z, seg.K_prime, E, (double)Kp / E, max_iter, scale, offset, cmax, frames);
    printf("# EsN0_dB  BLER_int8  BLER_float  avg_it_int8  avg_it_float\n");
    for (double snr = lo; snr <= hi + 1e-9; snr += step) {
        /* QPSK, Es = 1: each bit has amplitude 1/sqrt(2) and noise variance
         * N0/2; normalised to amplitude 1 that is sigma^2 = N0 = 1/(Es/N0). */
        sigma = sqrt(1.0 / pow(10, snr / 10));
        struct result res = {0};
        next_frame = 0;
        pthread_t th[16];
        for (int t = 0; t < nthreads; t++)
            pthread_create(&th[t], NULL, worker, &res);
        for (int t = 0; t < nthreads; t++)
            pthread_join(th[t], NULL);
        printf("%7.2f  %9.5f  %10.5f  %11.2f  %12.2f\n", snr, (double)res.fx / frames,
               (double)res.ff / frames, (double)res.itx / frames, (double)res.itf / frames);
        fflush(stdout);
    }
    return 0;
}
