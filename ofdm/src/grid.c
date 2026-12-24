/* PDSCH/PUSCH resource-element mapping and extraction (TS 38.211 7.3.1.5,
 * 7.4.1.1.2, 7.4.1.2.2 / 6.3.1.6, 6.4.1.1.3, 6.4.1.2.2).
 *
 * Plan. Every RE of the allocation gets a class: data, DM-RS of CDM group
 * 0/1/2, PT-RS, or zero (reserved: CSI-RS, SSB, rate-matching patterns,
 * and DM-RS CDM groups without data that the layer does not use). Each
 * symbol's class row is compressed into segments:
 *   RUN  n REs of one class (data symbols: one segment per symbol),
 *   ALT  alternating classes a b a b ... (DM-RS type 1 symbols),
 *   PER  a period of up to 12 REs made of up to 6 runs, repeated
 *        (DM-RS type 2 symbols: e.g. 2 DM-RS + 4 data per 6 REs).
 * A PT-RS RE or a reserved RE splits the segments locally.
 *
 * Execution is copying only: a source per class (the layer's data, DM-RS
 * or PT-RS stream, or zeros) and one kernel per segment kind: memcpy-like
 * runs, ST2/LD2 for ALT (one instruction interleaves two streams), and
 * whole-register copies for the PER runs (2 or 4 REs). No gathers or
 * scatters, no per-RE branches. The same plan drives TX mapping (per
 * layer) and RX extraction (per antenna, into contiguous data, per-CDM
 * group DM-RS and PT-RS buffers for the channel estimator and equaliser).
 */
#include <stdlib.h>
#include <string.h>
#include "internal.h"

extern const int8_t ofdm_ptrs_kref[2][6][4] OFDM_HIDDEN;

enum { CL_DATA = 0, CL_DMRS0 = 1, CL_PTRS = 4, CL_ZERO = 5, NCL = 6 };
enum { SEG_RUN, SEG_ALT, SEG_PER };

struct seg {
    uint8_t kind, nchunk, period, pad;
    uint8_t cls[6], len[6];
    uint32_t start;                    /* first RE (relative to the allocation) */
    uint32_t count;                    /* RUN: REs, ALT: pairs, PER: periods */
};

struct dsp_ofdm_map_plan {
    dsp_ofdm_pxsch_cfg cfg;
    unsigned n_sc;                     /* 12 n_prb */
    uint32_t seg_first[15];            /* segments of symbol l: seg_first[l] .. seg_first[l+1] */
    struct seg *segs;
    uint16_t ptrs_symbols;
    uint32_t n_cls[NCL];               /* REs per class over the slot (DM-RS: per group) */
    uint32_t n_data_sym[14];
    uint8_t *ptrs_k;                   /* PT-RS subcarrier flags, n_sc */
};

/* ---- plan construction ------------------------------------------------ */
static unsigned cdm_group(unsigned type, unsigned port)
{
    return type == 2 ? (port >> 1) % 3 : (port >> 1) & 1;
}

/* 38.211 7.4.1.2.2 time pattern, relative to the allocation start. */
static uint16_t ptrs_time(const dsp_ofdm_pxsch_cfg *c)
{
    uint16_t dm = (uint16_t)(c->dmrs_symbols >> c->sym_start);
    unsigned L = c->ptrs_time_density, n = c->n_sym;
    uint16_t out = 0;
    int i = 0, lref = 0;
    for (;;) {
        for (;;) {
            int lo = lref + (i - 1) * (int)L + 1;
            if (lo < lref) lo = lref;
            int hi = lref + i * (int)L, hit = -1;
            for (int l = lo; l <= hi && l < (int)n; l++)
                if ((dm >> l) & 1) hit = l;
            if (hit < 0) break;
            /* double-symbol DM-RS: the second symbol of the pair */
            if (c->dmrs_double && hit + 1 < (int)n && ((dm >> (hit + 1)) & 1)) hit++;
            i = 1;
            lref = hit;
            if (lref + i * (int)L >= (int)n) return out;
        }
        out |= (uint16_t)(1u << (lref + i * (int)L));
        i++;
        if (lref + i * (int)L >= (int)n) return out;
    }
}

static void push(struct seg **v, unsigned *n, unsigned *cap, const struct seg *s)
{
    if (*n == *cap) {
        *cap = *cap ? 2 * *cap : 64;
        *v = realloc(*v, *cap * sizeof **v);
    }
    (*v)[(*n)++] = *s;
}

/* Compress one class row into segments. */
static void compress(const uint8_t *c, unsigned n, struct seg **v, unsigned *nv, unsigned *cap)
{
    unsigned k = 0;
    while (k < n) {
        unsigned r = 1;
        while (k + r < n && c[k + r] == c[k]) r++;
        struct seg s;
        memset(&s, 0, sizeof s);
        s.start = k;
        if (r >= 8 || k + r == n) {
            s.kind = SEG_RUN; s.cls[0] = c[k]; s.count = r;
            push(v, nv, cap, &s); k += r; continue;
        }
        /* alternating pairs */
        if (r == 1 && k + 1 < n) {
            unsigned m = 0;
            while (k + 2 * m + 1 < n && c[k + 2 * m] == c[k] && c[k + 2 * m + 1] == c[k + 1]) m++;
            if (m >= 4) {
                s.kind = SEG_ALT; s.cls[0] = c[k]; s.cls[1] = c[k + 1]; s.count = m;
                push(v, nv, cap, &s); k += 2 * m; continue;
            }
        }
        /* periodic patterns of period 6 or 12 */
        int done = 0;
        for (unsigned per = 6; per <= 12 && !done; per += 6) {
            if (k + 2 * per > n) break;
            unsigned m = 1;
            while (k + (m + 1) * per <= n && !memcmp(c + k, c + k + m * per, per)) m++;
            if (m < 2) continue;
            unsigned nc = 0, j = 0;
            while (j < per && nc <= 6) {
                unsigned q = 1;
                while (j + q < per && c[k + j + q] == c[k + j]) q++;
                if (nc < 6) { s.cls[nc] = c[k + j]; s.len[nc] = (uint8_t)q; }
                nc++; j += q;
            }
            if (nc > 6) continue;
            s.kind = SEG_PER; s.nchunk = (uint8_t)nc; s.period = (uint8_t)per; s.count = m;
            push(v, nv, cap, &s); k += m * per; done = 1;
        }
        if (done) continue;
        s.kind = SEG_RUN; s.cls[0] = c[k]; s.count = r;
        push(v, nv, cap, &s); k += r;
    }
}

dsp_ofdm_map_plan *dsp_ofdm_map_plan_create(const dsp_ofdm_pxsch_cfg *cfg)
{
    const dsp_ofdm_pxsch_cfg *c = cfg;
    if (c->n_prb == 0 || c->n_sym == 0 || c->sym_start + c->n_sym > 14 ||
        (c->dmrs_type != 1 && c->dmrs_type != 2) || c->n_cdm_no_data < 1 ||
        c->n_cdm_no_data > (c->dmrs_type == 2 ? 3u : 2u) || c->n_layers < 1 || c->n_layers > 4)
        return NULL;
    dsp_ofdm_map_plan *p = calloc(1, sizeof *p);
    p->cfg = *c;
    p->n_sc = 12 * c->n_prb;
    unsigned n = p->n_sc;
    /* PT-RS subcarriers (7.4.1.2.2): k = k_ref_re + (i K + k_ref_rb) 12 */
    p->ptrs_k = calloc(n, 1);
    if (c->ptrs_enabled) {
        p->ptrs_symbols = ptrs_time(c);
        unsigned K = c->ptrs_freq_density, nrb = c->n_prb;
        unsigned krb = (nrb % K == 0) ? c->n_rnti % K : c->n_rnti % (nrb % K);
        unsigned port = c->dmrs_ports[c->ptrs_layer];
        int kre = port < 6 ? ofdm_ptrs_kref[c->dmrs_type - 1][port][c->ptrs_re_offset & 3] : -1;
        if (kre < 0) kre = 0;
        for (unsigned i = 0;; i++) {
            unsigned k = (unsigned)kre + (i * K + krb) * 12;
            if (k >= n) break;
            p->ptrs_k[k] = 1;
        }
    }
    uint8_t *row = malloc(n);
    unsigned nv = 0, cap = 0;
    for (unsigned l = 0; l < 14; l++) {
        p->seg_first[l] = nv;
        if (l < c->sym_start || l >= c->sym_start + c->n_sym) continue;
        int is_dmrs = (c->dmrs_symbols >> l) & 1;
        int is_ptrs = !is_dmrs && ((p->ptrs_symbols >> (l - c->sym_start)) & 1);
        for (unsigned k = 0; k < n; k++) {
            uint8_t cl = CL_DATA;
            if (is_dmrs) {
                unsigned g = c->dmrs_type == 1 ? k & 1 : (k % 6) >> 1;
                if (g < c->n_cdm_no_data) cl = (uint8_t)(CL_DMRS0 + g);
            } else if (is_ptrs && p->ptrs_k[k]) {
                cl = CL_PTRS;
            }
            if ((cl == CL_DATA || cl == CL_PTRS) && c->reserved &&
                c->reserved[(size_t)(l - c->sym_start) * n + k])
                cl = CL_ZERO;
            row[k] = cl;
            p->n_cls[cl]++;
            if (cl == CL_DATA) p->n_data_sym[l]++;
        }
        compress(row, n, &p->segs, &nv, &cap);
    }
    p->seg_first[14] = nv;
    free(row);
    return p;
}

void dsp_ofdm_map_plan_destroy(dsp_ofdm_map_plan *p)
{
    if (!p) return;
    free(p->segs);
    free(p->ptrs_k);
    free(p);
}

size_t dsp_ofdm_map_count(const dsp_ofdm_map_plan *p, int what)
{
    switch (what) {
    case DSP_OFDM_COUNT_DATA: return p->n_cls[CL_DATA];
    case DSP_OFDM_COUNT_DMRS0: case DSP_OFDM_COUNT_DMRS1: case DSP_OFDM_COUNT_DMRS2:
        return p->n_cls[CL_DMRS0 + (what - DSP_OFDM_COUNT_DMRS0)];
    case DSP_OFDM_COUNT_PTRS: return p->n_cls[CL_PTRS];
    default:
        if (what >= DSP_OFDM_COUNT_DATA_SYM0 && what < DSP_OFDM_COUNT_DATA_SYM0 + 14)
            return p->n_data_sym[what - DSP_OFDM_COUNT_DATA_SYM0];
        return 0;
    }
}

uint16_t dsp_ofdm_map_ptrs_symbols(const dsp_ofdm_map_plan *p)
{
    return (uint16_t)(p->ptrs_symbols << p->cfg.sym_start);
}

/* ---- execution ------------------------------------------------------------ */
static const uint64_t zeros[8] __attribute__((aligned(16)));

/* E: element size (8 cf32, 4 cs16). Sources: s[c] and step st[c] (0 for
 * zero sources). */
static inline __attribute__((always_inline)) void
run_tx(uint8_t *dst, const uint8_t **s, const unsigned *st, const struct seg *g, const unsigned E)
{
    switch (g->kind) {
    case SEG_RUN: {
        unsigned c = g->cls[0];
        size_t b = (size_t)g->count * E;
        if (st[c]) { ofdm_copy(dst, s[c], b); s[c] += b; }
        else ofdm_zero(dst, b);
        break;
    }
    case SEG_ALT: {
        const uint8_t *a = s[g->cls[0]], *b = s[g->cls[1]];
        unsigned sa = st[g->cls[0]], sb = st[g->cls[1]];
        size_t m = g->count, i = 0;
#if OFDM_NEON
        if (E == 8) {
            for (; i + 2 <= m; i += 2) {
                uint64x2x2_t v = {{vld1q_u64((const uint64_t *)a), vld1q_u64((const uint64_t *)b)}};
                vst2q_u64((uint64_t *)(dst + 16 * i), v);
                a += 2 * sa; b += 2 * sb;
            }
        } else {
            for (; i + 4 <= m; i += 4) {
                uint32x4x2_t v = {{vld1q_u32((const uint32_t *)a), vld1q_u32((const uint32_t *)b)}};
                vst2q_u32((uint32_t *)(dst + 8 * i), v);
                a += 4 * sa; b += 4 * sb;
            }
        }
#endif
        for (; i < m; i++) {
            memcpy(dst + 2 * E * i, a, E);
            memcpy(dst + 2 * E * i + E, b, E);
            a += sa; b += sb;
        }
        s[g->cls[0]] = a; s[g->cls[1]] = b;
        break;
    }
    default: {
        unsigned nc = g->nchunk;
        size_t m = g->count;
        uint8_t *d = dst;
        for (size_t i = 0; i < m; i++)
            for (unsigned j = 0; j < nc; j++) {
                unsigned c = g->cls[j], q = g->len[j];
                size_t b = (size_t)q * E;
                if (b == 16) memcpy(d, s[c], 16);
                else if (b == 32) memcpy(d, s[c], 32);
                else if (b == 8) memcpy(d, s[c], 8);
                else memcpy(d, s[c], b);
                if (st[c]) s[c] += b;
                d += b;
            }
        break;
    }
    }
}

static inline __attribute__((always_inline)) void
run_rx(const uint8_t *src, uint8_t **o, const struct seg *g, const unsigned E)
{
    switch (g->kind) {
    case SEG_RUN: {
        unsigned c = g->cls[0];
        size_t b = (size_t)g->count * E;
        if (o[c]) { ofdm_copy(o[c], src, b); o[c] += b; }
        break;
    }
    case SEG_ALT: {
        uint8_t *a = o[g->cls[0]], *b = o[g->cls[1]];
        size_t m = g->count, i = 0;
        uint64_t sink[4];
        int ka = a != NULL, kb = b != NULL;
        if (!ka) a = (uint8_t *)sink;
        if (!kb) b = (uint8_t *)sink;
#if OFDM_NEON
        if (E == 8) {
            for (; i + 2 <= m; i += 2) {
                uint64x2x2_t v = vld2q_u64((const uint64_t *)(src + 16 * i));
                vst1q_u64((uint64_t *)a, v.val[0]); vst1q_u64((uint64_t *)b, v.val[1]);
                a += 16 * ka; b += 16 * kb;
            }
        } else {
            for (; i + 4 <= m; i += 4) {
                uint32x4x2_t v = vld2q_u32((const uint32_t *)(src + 8 * i));
                vst1q_u32((uint32_t *)a, v.val[0]); vst1q_u32((uint32_t *)b, v.val[1]);
                a += 16 * ka; b += 16 * kb;
            }
        }
#endif
        for (; i < m; i++) {
            memcpy(a, src + 2 * E * i, E);
            memcpy(b, src + 2 * E * i + E, E);
            a += E * ka; b += E * kb;
        }
        if (ka) o[g->cls[0]] = a;
        if (kb) o[g->cls[1]] = b;
        break;
    }
    default: {
        unsigned nc = g->nchunk;
        const uint8_t *s = src;
        for (size_t i = 0; i < g->count; i++)
            for (unsigned j = 0; j < nc; j++) {
                unsigned c = g->cls[j];
                size_t b = (size_t)g->len[j] * E;
                if (o[c]) {
                    if (b == 16) memcpy(o[c], s, 16);
                    else if (b == 32) memcpy(o[c], s, 32);
                    else memcpy(o[c], s, b);
                    o[c] += b;
                }
                s += b;
            }
        break;
    }
    }
}

static void map_layer(const dsp_ofdm_map_plan *p, unsigned layer, const void *data,
                      const void *dmrs, const void *ptrs, void *grid, size_t stride, unsigned E)
{
    const dsp_ofdm_pxsch_cfg *c = &p->cfg;
    const uint8_t *s[NCL];
    unsigned st[NCL];
    for (int k = 0; k < NCL; k++) { s[k] = (const uint8_t *)zeros; st[k] = 0; }
    s[CL_DATA] = data; st[CL_DATA] = E;
    unsigned g = cdm_group(c->dmrs_type, c->dmrs_ports[layer]);
    if (dmrs) { s[CL_DMRS0 + g] = dmrs; st[CL_DMRS0 + g] = E; }
    if (ptrs && c->ptrs_enabled && layer == c->ptrs_layer) { s[CL_PTRS] = ptrs; st[CL_PTRS] = E; }
    for (unsigned l = c->sym_start; l < c->sym_start + c->n_sym; l++) {
        uint8_t *row = (uint8_t *)grid + ((size_t)l * stride + 12u * c->prb_start) * E;
        for (uint32_t k = p->seg_first[l]; k < p->seg_first[l + 1]; k++) {
            const struct seg *sg = &p->segs[k];
            if (E == 8) run_tx(row + (size_t)sg->start * 8, s, st, sg, 8);
            else run_tx(row + (size_t)sg->start * 4, s, st, sg, 4);
        }
    }
}

static void extract(const dsp_ofdm_map_plan *p, const void *grid, size_t stride, void *data,
                    void *const *dmrs, void *ptrs, unsigned E)
{
    const dsp_ofdm_pxsch_cfg *c = &p->cfg;
    uint8_t *o[NCL] = {0};
    o[CL_DATA] = data;
    for (unsigned g = 0; g < 3; g++) o[CL_DMRS0 + g] = dmrs ? dmrs[g] : NULL;
    o[CL_PTRS] = ptrs;
    for (unsigned l = c->sym_start; l < c->sym_start + c->n_sym; l++) {
        const uint8_t *row = (const uint8_t *)grid + ((size_t)l * stride + 12u * c->prb_start) * E;
        for (uint32_t k = p->seg_first[l]; k < p->seg_first[l + 1]; k++) {
            const struct seg *sg = &p->segs[k];
            if (E == 8) run_rx(row + (size_t)sg->start * 8, o, sg, 8);
            else run_rx(row + (size_t)sg->start * 4, o, sg, 4);
        }
    }
}

void dsp_ofdm_map_cf32(const dsp_ofdm_map_plan *p, unsigned layer, const dsp_cf32_t *data,
                       const dsp_cf32_t *dmrs, const dsp_cf32_t *ptrs, dsp_cf32_t *grid,
                       size_t stride)
{
    map_layer(p, layer, data, dmrs, ptrs, grid, stride, 8);
}
void dsp_ofdm_map_cs16(const dsp_ofdm_map_plan *p, unsigned layer, const dsp_cs16_t *data,
                       const dsp_cs16_t *dmrs, const dsp_cs16_t *ptrs, dsp_cs16_t *grid,
                       size_t stride)
{
    map_layer(p, layer, data, dmrs, ptrs, grid, stride, 4);
}
void dsp_ofdm_extract_cf32(const dsp_ofdm_map_plan *p, const dsp_cf32_t *grid, size_t stride,
                           dsp_cf32_t *data, dsp_cf32_t *const *dmrs, dsp_cf32_t *ptrs)
{
    extract(p, grid, stride, data, (void *const *)dmrs, ptrs, 8);
}
void dsp_ofdm_extract_cs16(const dsp_ofdm_map_plan *p, const dsp_cs16_t *grid, size_t stride,
                           dsp_cs16_t *data, dsp_cs16_t *const *dmrs, dsp_cs16_t *ptrs)
{
    extract(p, grid, stride, data, (void *const *)dmrs, ptrs, 4);
}

/* ---- reference-signal streams ------------------------------------------- */
/* DM-RS of one layer for the whole slot, in mapping order:
 * beta w_f(k') w_t(l') r(2n + k'), r from c_init of each DM-RS symbol. */
static void dmrs_stream(const dsp_ofdm_map_plan *p, unsigned layer, unsigned slot,
                        unsigned n_id, unsigned n_scid, float beta, dsp_cf32_t *out,
                        dsp_cs16_t *out16, int16_t beta16)
{
    const dsp_ofdm_pxsch_cfg *c = &p->cfg;
    unsigned port = c->dmrs_ports[layer], per = c->dmrs_type == 2 ? 4 : 6;
    int wf_neg = port & 1;
    int wt_neg = c->dmrs_type == 2 ? port >= 6 : port >= 4;
    unsigned lam = cdm_group(c->dmrs_type, port);
    size_t m = (size_t)per * c->n_prb, o = 0;
    int second = 0;
    for (unsigned l = c->sym_start; l < c->sym_start + c->n_sym; l++) {
        if (!((c->dmrs_symbols >> l) & 1)) { second = 0; continue; }
        unsigned lp = c->dmrs_double ? (unsigned)second : 0;
        second = !second;
        uint32_t ci = dsp_seq_cinit_dmrs(14, slot, l, n_id, n_scid,
                                         c->dmrs_lambda_cinit ? lam : 0);
        if (out) {
            dsp_seq_dmrs_cf32(ci, (int)c->dmrs_type, c->crb_start, c->n_prb, beta, out + o);
            for (size_t j = 0; j < m; j++) {
                int neg = ((j & 1) && wf_neg) ^ (lp && wt_neg);
                if (neg) { out[o + j].re = -out[o + j].re; out[o + j].im = -out[o + j].im; }
            }
        } else {
            dsp_seq_dmrs_cs16(ci, (int)c->dmrs_type, c->crb_start, c->n_prb, beta16, out16 + o);
            for (size_t j = 0; j < m; j++) {
                int neg = ((j & 1) && wf_neg) ^ (lp && wt_neg);
                if (neg) { out16[o + j].re = (int16_t)-out16[o + j].re; out16[o + j].im = (int16_t)-out16[o + j].im; }
            }
        }
        o += m;
    }
}

void dsp_ofdm_dmrs_stream_cf32(const dsp_ofdm_map_plan *p, unsigned layer, unsigned slot,
                               unsigned n_id, unsigned n_scid, float beta, dsp_cf32_t *out)
{
    dmrs_stream(p, layer, slot, n_id, n_scid, beta, out, NULL, 0);
}
void dsp_ofdm_dmrs_stream_cs16(const dsp_ofdm_map_plan *p, unsigned layer, unsigned slot,
                               unsigned n_id, unsigned n_scid, int16_t beta, dsp_cs16_t *out)
{
    dmrs_stream(p, layer, slot, n_id, n_scid, 0, NULL, out, beta);
}

/* PT-RS values (7.4.1.2.1): r(2m + k') of the DM-RS sequence of the first
 * DM-RS symbol l0 at the PT-RS subcarrier, scaled by beta. */
size_t dsp_ofdm_ptrs_stream_cf32(const dsp_ofdm_map_plan *p, unsigned slot, unsigned n_id,
                                 unsigned n_scid, float beta, dsp_cf32_t *out)
{
    const dsp_ofdm_pxsch_cfg *c = &p->cfg;
    if (!c->ptrs_enabled || !c->dmrs_symbols) return 0;
    unsigned l0 = (unsigned)__builtin_ctz(c->dmrs_symbols);
    unsigned port = c->dmrs_ports[c->ptrs_layer];
    unsigned lam = cdm_group(c->dmrs_type, port);
    unsigned delta = c->dmrs_type == 2 ? 2 * lam : lam;
    uint32_t ci = dsp_seq_cinit_dmrs(14, slot, l0, n_id, n_scid, c->dmrs_lambda_cinit ? lam : 0);
    /* one value per PT-RS subcarrier, the same in every PT-RS symbol */
    dsp_cf32_t v[276];
    unsigned nk = 0;
    for (unsigned k = 0; k < p->n_sc && nk < 276; k++) {
        if (!p->ptrs_k[k]) continue;
        unsigned kk = k + 12 * c->crb_start - delta;      /* from the reference point */
        unsigned idx = c->dmrs_type == 1 ? kk / 2 : 2 * (kk / 6) + (kk % 6);
        dsp_seq_qpsk_cf32(ci, 2ull * idx, beta, &v[nk], 1);
        nk++;
    }
    size_t o = 0;
    for (unsigned l = c->sym_start; l < c->sym_start + c->n_sym; l++) {
        if (!((p->ptrs_symbols >> (l - c->sym_start)) & 1) || ((c->dmrs_symbols >> l) & 1)) continue;
        for (unsigned k = 0, j = 0; k < p->n_sc; k++) {
            if (!p->ptrs_k[k]) continue;
            if (!c->reserved || !c->reserved[(size_t)(l - c->sym_start) * p->n_sc + k])
                out[o++] = v[j];
            j++;
        }
    }
    return o;
}
