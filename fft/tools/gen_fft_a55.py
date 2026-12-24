#!/usr/bin/env python3
"""Generates fft/src/fft_a55.S: software-pipelined FFT passes scheduled for
the Cortex-A55 (tools/a55gen.py), checked with llvm-mca.

  gen_fft_a55.py [--check] --header=fft/src/fft_a55.h > fft/src/fft_a55.S

Kernels (float, split re/im planes, see src/fft_neon_f32.c):
  fft_a55_f32_mid4s4   radix-4 middle pass with stride s = 4, one group per p
  fft_a55_f32_mid4q    radix-4 middle pass, s >= 8, two groups per iteration
  fft_a55_f32_first4*  radix-4 first pass over p from interleaved input
  fft_a55_f32_last4*   radix-4 last pass to interleaved output (ST2)
"""
import sys

from a55gen import Kernel, allocate, emit, mca_cycles, modulo_schedule, steady_lines

VPOOL = ['v%d' % i for i in list(range(0, 8)) + list(range(16, 32))]
VPOOL_ALL = VPOOL + ['v%d' % i for i in range(8, 16)]


def dft4(k, g, r, i):
    """Forward radix-4 on lists r[4], i[4] of value names; returns (R, I)."""
    v = k.v
    t0r = v('fadd', g + 't0r', r[0], r[2]); t0i = v('fadd', g + 't0i', i[0], i[2])
    t1r = v('fsub', g + 't1r', r[0], r[2]); t1i = v('fsub', g + 't1i', i[0], i[2])
    t2r = v('fadd', g + 't2r', r[1], r[3]); t2i = v('fadd', g + 't2i', i[1], i[3])
    t3r = v('fsub', g + 't3r', r[1], r[3]); t3i = v('fsub', g + 't3i', i[1], i[3])
    R = [v('fadd', g + 'y0r', t0r, t2r), v('fadd', g + 'y1r', t1r, t3i),
         v('fsub', g + 'y2r', t0r, t2r), v('fsub', g + 'y3r', t1r, t3i)]
    I = [v('fadd', g + 'y0i', t0i, t2i), v('fsub', g + 'y1i', t1i, t3r),
         v('fsub', g + 'y2i', t0i, t2i), v('fadd', g + 'y3i', t1i, t3r)]
    return R, I


def cmul_lane(k, g, yr, yi, t, L):
    """(yr, yi) * (t[L], t[L+1]) with by-element multiplies."""
    v = k.v
    a = v('fmul', g + 'a', yr, t, lane=L)
    a = v('fmls', g + 'a2', a, yi, t, tied=True, lane=L + 1)
    b = v('fmul', g + 'b', yr, t, lane=L + 1)
    b = v('fmla', g + 'b2', b, yi, t, tied=True, lane=L)
    return a, b


def cmul_vec(k, g, yr, yi, wr, wi):
    v = k.v
    a = v('fmul', g + 'a', yr, wr)
    a = v('fmls', g + 'a2', a, yi, wi, tied=True)
    b = v('fmul', g + 'b', yr, wi)
    b = v('fmla', g + 'b2', b, yi, wr, tied=True)
    return a, b


# --------------------------------------------------------------- kernels

def mid4s4():
    """void fft_a55_f32_mid4s4(const float *x, float *y, long m, const float *T,
                               long sm_bytes, long nc_bytes)
    Radix-4 pass with s = 4: group p reads x[4p + sm*j] (+nc for im),
    writes y[16p + 4j], twiddles T[8p..8p+5]. Needs m >= nstage."""
    k = Kernel('f32_mid4s4')
    k.count = 'x2'
    offs = {(0, 0): None, (1, 0): 'x6', (2, 0): 'x7', (3, 0): 'x8',
            (0, 1): 'x9', (1, 1): 'x10', (2, 1): 'x11', (3, 1): 'x12'}
    r, i = [], []
    for j in range(4):
        for c, lst in ((0, r), (1, i)):
            o = offs[(j, c)]
            name = 'x%d%s' % (j, 'ri'[c])
            if o is None:
                k.ldq(name, 'x0', 0)
            else:
                k.ldq(name, 'x0', 0, regoff=o)
            lst.append(name)
    k.ldq('tw0', 'x3', 0)
    k.ldq('tw1', 'x3', 16)
    R, I = dft4(k, '', r, i)
    R[1], I[1] = cmul_lane(k, 'c1', R[1], I[1], 'tw0', 0)
    R[2], I[2] = cmul_lane(k, 'c2', R[2], I[2], 'tw0', 2)
    R[3], I[3] = cmul_lane(k, 'c3', R[3], I[3], 'tw1', 0)
    k.stp(R[0], R[1], 'x1', 0); k.stp(R[2], R[3], 'x1', 32)
    k.stp(I[0], I[1], 'x13', 0); k.stp(I[2], I[3], 'x13', 32)
    k.bump('x0', 16); k.bump('x1', 64); k.bump('x13', 64); k.bump('x3', 32)
    pro = ['\tadd\tx6, x4, xzr', '\tadd\tx7, x4, x4', '\tadd\tx8, x7, x4',
           '\tadd\tx9, x5, xzr', '\tadd\tx10, x5, x6', '\tadd\tx11, x5, x7', '\tadd\tx12, x5, x8',
           '\tadd\tx13, x1, x5']
    return k, pro


def mid4q():
    """void fft_a55_f32_mid4q(const float *x, float *y, long npairs, const float *tw,
                              long sm_bytes, long nc_bytes, long s_bytes)
    Radix-4 pass for one p with s >= 8: pairs of groups (q, q+4) read
    x[q + sm*j] (+nc), write y[q + s*j] (+nc); twiddles tw[0..5] fixed."""
    k = Kernel('f32_mid4q')
    k.count = 'x2'
    k.fixed = {'tw0': 'v30', 'tw1': 'v31'}
    offs = {(0, 0): None, (1, 0): 'x7', (2, 0): 'x8', (3, 0): 'x9',
            (0, 1): 'x10', (1, 1): 'x11', (2, 1): 'x12', (3, 1): 'x13'}
    outs = []
    for gi, base in enumerate(('x0', 'x14')):
        g = 'g%d' % gi
        r, i = [], []
        for j in range(4):
            for c, lst in ((0, r), (1, i)):
                o = offs[(j, c)]
                name = g + 'x%d%s' % (j, 'ri'[c])
                if o is None:
                    k.ldq(name, base, 0)
                else:
                    k.ldq(name, base, 0, regoff=o)
                lst.append(name)
        R, I = dft4(k, g, r, i)
        R[1], I[1] = cmul_lane(k, g + 'c1', R[1], I[1], 'tw0', 0)
        R[2], I[2] = cmul_lane(k, g + 'c2', R[2], I[2], 'tw0', 2)
        R[3], I[3] = cmul_lane(k, g + 'c3', R[3], I[3], 'tw1', 0)
        outs.append((R, I))
    for j, p in enumerate(('x1', 'x15', 'x16', 'x17')):
        k.stp(outs[0][0][j], outs[1][0][j], p, 0)
    for j, p in enumerate(('x3', 'x4', 'x5', 'x6')):
        k.stp(outs[0][1][j], outs[1][1][j], p, 0)
    for p in ('x0', 'x14', 'x1', 'x15', 'x16', 'x17', 'x3', 'x4', 'x5', 'x6'):
        k.bump(p, 32)
    pro = ['\tldp\tq30, q31, [x3]',
           '\tmov\tx7, x4', '\tadd\tx8, x4, x4', '\tadd\tx9, x8, x4',
           '\tmov\tx10, x5', '\tadd\tx11, x5, x4', '\tadd\tx12, x5, x8', '\tadd\tx13, x5, x9',
           '\tadd\tx14, x0, #16',
           '\tadd\tx15, x1, x6', '\tadd\tx16, x15, x6', '\tadd\tx17, x16, x6',
           '\tadd\tx3, x1, x5', '\tadd\tx4, x3, x6', '\tadd\tx5, x4, x6', '\tadd\tx6, x5, x6']
    return k, pro, ['\tret'], [r for r in VPOOL_ALL if r not in ('v30', 'v31')]


def first4(inv):
    """void fft_a55_f32_first4[i](const dsp_cf32_t *in, float *yr, float *yi, long ngroups,
                                  const float *T, long m)
    First radix-4 pass over p (four p per group) from interleaved input:
    LDR pairs and UZP1/UZP2 instead of LD2 (LD2's 7-cycle write-back blocks
    the in-order pipeline), vector twiddles T[c*m + p], ST4 into the planes."""
    k = Kernel('f32_first4' + ('i' if inv else ''))
    k.count = 'x3'
    r, i = [], []
    offs = [None, 'x7', 'x8', 'x9']
    for j in range(4):
        a, b = 'in%da' % j, 'in%db' % j
        if offs[j] is None:
            k.ldq(a, 'x0', 0); k.ldq(b, 'x0', 16)
        else:
            k.ldq(a, 'x0', 0, regoff=offs[j]); k.ldq(b, 'x14', 0, regoff=offs[j])
        re_ = k.v('uzp1', 'u%dr' % j, a, b)
        im_ = k.v('uzp2', 'u%di' % j, a, b)
        if inv:
            re_, im_ = im_, re_
        r.append(re_); i.append(im_)
    tw = []
    toffs = [None, 'x10', 'x11', 'x12', 'x13', 'x15']
    for c in range(6):
        if toffs[c] is None:
            k.ldq('w%d' % c, 'x4', 0)
        else:
            k.ldq('w%d' % c, 'x4', 0, regoff=toffs[c])
        tw.append('w%d' % c)
    R, I = dft4(k, '', r, i)
    for j in range(1, 4):
        R[j], I[j] = cmul_vec(k, 'c%d' % j, R[j], I[j], tw[2 * j - 2], tw[2 * j - 1])
    k.stn(4, R, 'x1')
    k.stn(4, I, 'x2')
    for p, inc in (('x0', 32), ('x14', 32), ('x4', 16), ('x1', 64), ('x2', 64)):
        k.bump(p, inc)
    pro = ['\tlsl\tx7, x5, #3', '\tadd\tx8, x7, x7', '\tadd\tx9, x8, x7',
           '\tadd\tx14, x0, #16',
           '\tlsl\tx10, x5, #2', '\tadd\tx11, x10, x10', '\tadd\tx12, x11, x10',
           '\tadd\tx13, x12, x10', '\tadd\tx15, x13, x10']
    return k, pro, ['\tret'], VPOOL


def last4(inv):
    """void fft_a55_f32_last4[i](const float *xr, dsp_cf32_t *out, long ngroups,
                                 long s_bytes, long nc_bytes)
    Last radix-4 pass (no twiddles): x[q + s*j] (+nc) -> out[q + s*j] (ST2)."""
    k = Kernel('f32_last4' + ('i' if inv else ''))
    k.count = 'x2'
    offs = {(0, 0): None, (1, 0): 'x7', (2, 0): 'x8', (3, 0): 'x9',
            (0, 1): 'x10', (1, 1): 'x11', (2, 1): 'x12', (3, 1): 'x13'}
    r, i = [], []
    for j in range(4):
        for c, lst in ((0, r), (1, i)):
            o = offs[(j, c)]
            name = 'x%d%s' % (j, 'ri'[c])
            if o is None:
                k.ldq(name, 'x0', 0)
            else:
                k.ldq(name, 'x0', 0, regoff=o)
            lst.append(name)
    R, I = dft4(k, '', r, i)
    for j, p in enumerate(('x1', 'x15', 'x16', 'x17')):
        a, b = (I[j], R[j]) if inv else (R[j], I[j])
        k.stn(2, [a, b], p)
    k.bump('x0', 16)
    for p in ('x1', 'x15', 'x16', 'x17'):
        k.bump(p, 32)
    pro = ['\tmov\tx7, x3', '\tadd\tx8, x3, x3', '\tadd\tx9, x8, x3',
           '\tmov\tx10, x4', '\tadd\tx11, x4, x3', '\tadd\tx12, x4, x8', '\tadd\tx13, x4, x9',
           '\tadd\tx15, x1, x3, lsl #1', '\tadd\tx16, x15, x3, lsl #1',
           '\tadd\tx17, x16, x3, lsl #1']
    return k, pro, ['\tret'], VPOOL


def last8(inv):
    """void fft_a55_f32_last8[i](const float *xr, dsp_cf32_t *out, long ngroups,
                                 long s_bytes, long nc_bytes)
    Last radix-8 pass (no twiddles): x[q + s*j] -> out[q + s*j] (ST2)."""
    k = Kernel('f32_last8' + ('i' if inv else ''))
    k.count = 'x2'
    k.fixed = {'cst': 'v31'}
    offs = [None, 'x4', 'x5', 'x6', 'x7', 'x8', 'x9', 'x10']
    r, i = [], []
    for j in range(8):
        for c, base, lst in ((0, 'x0', r), (1, 'x3', i)):
            name = 'x%d%s' % (j, 'ri'[c])
            if offs[j] is None:
                k.ldq(name, base, 0)
            else:
                k.ldq(name, base, 0, regoff=offs[j])
            lst.append(name)
    v = k.v
    ER, EI = dft4(k, 'e', r[0::2], i[0::2])
    OR, OI = dft4(k, 'o', r[1::2], i[1::2])
    # o1 *= W8, o3 *= W8^3 (cst = [R2, -R2, ..]); o2 *= -j folded below
    s1 = v('fadd', 'w1s', OR[1], OI[1]); d1 = v('fsub', 'w1d', OI[1], OR[1])
    OR[1] = v('fmul', 'w1r', s1, 'cst', lane=0); OI[1] = v('fmul', 'w1i', d1, 'cst', lane=0)
    s3 = v('fadd', 'w3s', OR[3], OI[3]); d3 = v('fsub', 'w3d', OI[3], OR[3])
    OR[3] = v('fmul', 'w3r', d3, 'cst', lane=0); OI[3] = v('fmul', 'w3i', s3, 'cst', lane=1)
    YR, YI = [None] * 8, [None] * 8
    for q in range(4):
        if q == 2:
            YR[2] = v('fadd', 'y2r', ER[2], OI[2]); YI[2] = v('fsub', 'y2i', EI[2], OR[2])
            YR[6] = v('fsub', 'y6r', ER[2], OI[2]); YI[6] = v('fadd', 'y6i', EI[2], OR[2])
        else:
            YR[q] = v('fadd', 'y%dr' % q, ER[q], OR[q]); YI[q] = v('fadd', 'y%di' % q, EI[q], OI[q])
            YR[q + 4] = v('fsub', 'y%dr' % (q + 4), ER[q], OR[q])
            YI[q + 4] = v('fsub', 'y%di' % (q + 4), EI[q], OI[q])
    outp = ['x1', 'x11', 'x12', 'x13', 'x14', 'x15', 'x16', 'x17']
    for j in range(8):
        a, b = (YI[j], YR[j]) if inv else (YR[j], YI[j])
        k.stn(2, [a, b], outp[j])
    k.bump('x0', 16); k.bump('x3', 16)
    for p in outp:
        k.bump(p, 32)
    pro = ['\tadd\tx0, x0, xzr', '\tmov\tx5, x3',             # x5 = s
           '\tadd\tx3, x0, x4',                                  # im base
           '\tmov\tx4, x5', '\tadd\tx5, x4, x4', '\tadd\tx6, x5, x4', '\tadd\tx7, x6, x4',
           '\tadd\tx8, x7, x4', '\tadd\tx9, x8, x4', '\tadd\tx10, x9, x4',
           '\tadd\tx11, x1, x4, lsl #1', '\tadd\tx12, x11, x4, lsl #1',
           '\tadd\tx13, x12, x4, lsl #1', '\tadd\tx14, x13, x4, lsl #1',
           '\tadd\tx15, x14, x4, lsl #1', '\tadd\tx16, x15, x4, lsl #1',
           '\tadd\tx17, x16, x4, lsl #1',
           '\tadrp\tx9, .Lc_r2', '\tldr\tq31, [x9, :lo12:.Lc_r2]',
           '\tadd\tx9, x8, x4']
    return k, pro, ['\tret'], [r for r in VPOOL if r != 'v31']


# --------------------------------------------------------------- Q15 kernels

def dft4_s16(k, g, r, i, h0, h1):
    v = k.v
    A = (lambda h: 'srhadd' if h else 'sqadd')
    S = (lambda h: 'shsub' if h else 'sqsub')
    t0r = v(A(h0), g + 't0r', r[0], r[2], arr='8h'); t0i = v(A(h0), g + 't0i', i[0], i[2], arr='8h')
    t1r = v(S(h0), g + 't1r', r[0], r[2], arr='8h'); t1i = v(S(h0), g + 't1i', i[0], i[2], arr='8h')
    t2r = v(A(h0), g + 't2r', r[1], r[3], arr='8h'); t2i = v(A(h0), g + 't2i', i[1], i[3], arr='8h')
    t3r = v(S(h0), g + 't3r', r[1], r[3], arr='8h'); t3i = v(S(h0), g + 't3i', i[1], i[3], arr='8h')
    R = [v(A(h1), g + 'y0r', t0r, t2r, arr='8h'), v(A(h1), g + 'y1r', t1r, t3i, arr='8h'),
         v(S(h1), g + 'y2r', t0r, t2r, arr='8h'), v(S(h1), g + 'y3r', t1r, t3i, arr='8h')]
    I = [v(A(h1), g + 'y0i', t0i, t2i, arr='8h'), v(S(h1), g + 'y1i', t1i, t3r, arr='8h'),
         v(S(h1), g + 'y2i', t0i, t2i, arr='8h'), v(A(h1), g + 'y3i', t1i, t3r, arr='8h')]
    return R, I


def cmul_s16(k, g, yr, yi, wr, wi, lane=None):
    """Q15 (yr, yi) * (wr, wi); with lane: wr = t[lane], wi = t[lane+1] (t = wr)."""
    v = k.v
    if lane is None:
        a = v('sqrdmulh', g + 'a', yr, wr, arr='8h')
        a = v('sqrdmlsh', g + 'a2', a, yi, wi, tied=True, arr='8h')
        b = v('sqrdmulh', g + 'b', yr, wi, arr='8h')
        b = v('sqrdmlah', g + 'b2', b, yi, wr, tied=True, arr='8h')
    else:
        a = v('sqrdmulh', g + 'a', yr, wr, arr='8h', lane=lane)
        a = v('sqrdmlsh', g + 'a2', a, yi, wr, tied=True, arr='8h', lane=lane + 1)
        b = v('sqrdmulh', g + 'b', yr, wr, arr='8h', lane=lane + 1)
        b = v('sqrdmlah', g + 'b2', b, yi, wr, tied=True, arr='8h', lane=lane)
    return a, b


def s16_first4(inv, h):
    """void fft_a55_s16_first4[i]_h(const int16_t *in, int16_t *yr, int16_t *yi, long ngroups,
                                    const int16_t *T, long m)
    First radix-4 pass over p, eight p per group; h = both levels halve."""
    k = Kernel('s16_first4%s_%d' % ('i' if inv else '', h))
    k.count = 'x3'
    r, i = [], []
    offs = [None, 'x7', 'x8', 'x9']
    for j in range(4):
        a, b = 'in%da' % j, 'in%db' % j
        if offs[j] is None:
            k.ldq(a, 'x0', 0); k.ldq(b, 'x0', 16)
        else:
            k.ldq(a, 'x0', 0, regoff=offs[j]); k.ldq(b, 'x14', 0, regoff=offs[j])
        re_ = k.v('uzp1', 'u%dr' % j, a, b, arr='8h')
        im_ = k.v('uzp2', 'u%di' % j, a, b, arr='8h')
        if inv:
            re_, im_ = im_, re_
        r.append(re_); i.append(im_)
    tw = []
    toffs = [None, 'x10', 'x11', 'x12', 'x13', 'x15']
    for c in range(6):
        if toffs[c] is None:
            k.ldq('w%d' % c, 'x4', 0)
        else:
            k.ldq('w%d' % c, 'x4', 0, regoff=toffs[c])
        tw.append('w%d' % c)
    R, I = dft4_s16(k, '', r, i, h, h)
    for j in range(1, 4):
        R[j], I[j] = cmul_s16(k, 'c%d' % j, R[j], I[j], tw[2 * j - 2], tw[2 * j - 1])
    k.stn(4, R, 'x1', arr='8h')
    k.stn(4, I, 'x2', arr='8h')
    for p, inc in (('x0', 32), ('x14', 32), ('x4', 16), ('x1', 64), ('x2', 64)):
        k.bump(p, inc)
    pro = ['\tlsl\tx7, x5, #2', '\tadd\tx8, x7, x7', '\tadd\tx9, x8, x7',
           '\tadd\tx14, x0, #16',
           '\tlsl\tx10, x5, #1', '\tadd\tx11, x10, x10', '\tadd\tx12, x11, x10',
           '\tadd\tx13, x12, x10', '\tadd\tx15, x13, x10']
    return k, pro, ['\tret'], VPOOL


def s16_mid4s4(h):
    """void fft_a55_s16_mid4s4_h(const int16_t *x, int16_t *y, long npairs, const int16_t *T,
                                 long sm_bytes, long nc_bytes)
    s = 4 pass on (p, p+1) pairs: x[4p + sm*j] (8 lanes), pair twiddles
    T[48 pair ..], outputs regrouped by 64-bit zips, y[16p ..]."""
    k = Kernel('s16_mid4s4_%d' % h)
    k.count = 'x2'
    offs = {(0, 0): None, (1, 0): 'x6', (2, 0): 'x7', (3, 0): 'x8',
            (0, 1): 'x9', (1, 1): 'x10', (2, 1): 'x11', (3, 1): 'x12'}
    r, i = [], []
    for j in range(4):
        for c, lst in ((0, r), (1, i)):
            o = offs[(j, c)]
            name = 'x%d%s' % (j, 'ri'[c])
            if o is None:
                k.ldq(name, 'x0', 0)
            else:
                k.ldq(name, 'x0', 0, regoff=o)
            lst.append(name)
    tw = []
    for c in range(6):
        k.ldq('w%d' % c, 'x3', 16 * c)
        tw.append('w%d' % c)
    R, I = dft4_s16(k, '', r, i, h, h)
    for j in range(1, 4):
        R[j], I[j] = cmul_s16(k, 'c%d' % j, R[j], I[j], tw[2 * j - 2], tw[2 * j - 1])
    v = k.v
    for lst, p in ((R, 'x1'), (I, 'x13')):
        tag = 'r' if p == 'x1' else 'i'
        z0 = v('zip1', 'z0' + tag, lst[0], lst[1], arr='2d'); z1 = v('zip1', 'z1' + tag, lst[2], lst[3], arr='2d')
        z2 = v('zip2', 'z2' + tag, lst[0], lst[1], arr='2d'); z3 = v('zip2', 'z3' + tag, lst[2], lst[3], arr='2d')
        k.stp(z0, z1, p, 0)
        k.stp(z2, z3, p, 32)
    k.bump('x0', 16); k.bump('x1', 64); k.bump('x13', 64); k.bump('x3', 96)
    pro = ['\tmov\tx6, x4', '\tadd\tx7, x4, x4', '\tadd\tx8, x7, x4',
           '\tmov\tx9, x5', '\tadd\tx10, x5, x6', '\tadd\tx11, x5, x7', '\tadd\tx12, x5, x8',
           '\tadd\tx13, x1, x5']
    return k, pro, ['\tret'], VPOOL


def s16_mid4q(h):
    """void fft_a55_s16_mid4q_h(const int16_t *x, int16_t *y, long npairs, const int16_t *tw,
                                long sm_bytes, long nc_bytes, long s_bytes)
    One p, s >= 16: pairs of groups (q, q+8), twiddles tw[0..5] fixed."""
    k = Kernel('s16_mid4q_%d' % h)
    k.count = 'x2'
    k.fixed = {'tw': 'v15'}      # by-element .h operands must be v0-v15
    offs = {(0, 0): None, (1, 0): 'x7', (2, 0): 'x8', (3, 0): 'x9',
            (0, 1): 'x10', (1, 1): 'x11', (2, 1): 'x12', (3, 1): 'x13'}
    outs = []
    for gi, base in enumerate(('x0', 'x14')):
        g = 'g%d' % gi
        r, i = [], []
        for j in range(4):
            for c, lst in ((0, r), (1, i)):
                o = offs[(j, c)]
                name = g + 'x%d%s' % (j, 'ri'[c])
                if o is None:
                    k.ldq(name, base, 0)
                else:
                    k.ldq(name, base, 0, regoff=o)
                lst.append(name)
        R, I = dft4_s16(k, g, r, i, h, h)
        for j in range(1, 4):
            R[j], I[j] = cmul_s16(k, g + 'c%d' % j, R[j], I[j], 'tw', None, lane=2 * j - 2)
        outs.append((R, I))
    for j, p in enumerate(('x1', 'x15', 'x16', 'x17')):
        k.stp(outs[0][0][j], outs[1][0][j], p, 0)
    for j, p in enumerate(('x3', 'x4', 'x5', 'x6')):
        k.stp(outs[0][1][j], outs[1][1][j], p, 0)
    for p in ('x0', 'x14', 'x1', 'x15', 'x16', 'x17', 'x3', 'x4', 'x5', 'x6'):
        k.bump(p, 32)
    pro = ['\tldr\tq15, [x3]',
           '\tmov\tx7, x4', '\tadd\tx8, x4, x4', '\tadd\tx9, x8, x4',
           '\tmov\tx10, x5', '\tadd\tx11, x5, x4', '\tadd\tx12, x5, x8', '\tadd\tx13, x5, x9',
           '\tadd\tx14, x0, #16',
           '\tadd\tx15, x1, x6', '\tadd\tx16, x15, x6', '\tadd\tx17, x16, x6',
           '\tadd\tx3, x1, x5', '\tadd\tx4, x3, x6', '\tadd\tx5, x4, x6', '\tadd\tx6, x5, x6']
    return k, pro, ['\tret'], [r for r in VPOOL_ALL if r != 'v15']


def s16_last4(inv, h):
    """void fft_a55_s16_last4[i]_h(const int16_t *xr, int16_t *out, long ngroups,
                                   long s_bytes, long nc_bytes)"""
    k = Kernel('s16_last4%s_%d' % ('i' if inv else '', h))
    k.count = 'x2'
    offs = {(0, 0): None, (1, 0): 'x7', (2, 0): 'x8', (3, 0): 'x9',
            (0, 1): 'x10', (1, 1): 'x11', (2, 1): 'x12', (3, 1): 'x13'}
    r, i = [], []
    for j in range(4):
        for c, lst in ((0, r), (1, i)):
            o = offs[(j, c)]
            name = 'x%d%s' % (j, 'ri'[c])
            if o is None:
                k.ldq(name, 'x0', 0)
            else:
                k.ldq(name, 'x0', 0, regoff=o)
            lst.append(name)
    R, I = dft4_s16(k, '', r, i, h, h)
    for j, p in enumerate(('x1', 'x15', 'x16', 'x17')):
        a, b = (I[j], R[j]) if inv else (R[j], I[j])
        k.stn(2, [a, b], p, arr='8h')
    k.bump('x0', 16)
    for p in ('x1', 'x15', 'x16', 'x17'):
        k.bump(p, 32)
    pro = ['\tmov\tx7, x3', '\tadd\tx8, x3, x3', '\tadd\tx9, x8, x3',
           '\tmov\tx10, x4', '\tadd\tx11, x4, x3', '\tadd\tx12, x4, x8', '\tadd\tx13, x4, x9',
           '\tadd\tx15, x1, x3, lsl #1', '\tadd\tx16, x15, x3, lsl #1',
           '\tadd\tx17, x16, x3, lsl #1']
    return k, pro, ['\tret'], VPOOL


def build(k, pool=VPOOL, tries=6, seeds=6):
    """Modulo-schedule and allocate; over the first few feasible IIs and a
    few random priority seeds keep the schedule llvm-mca rates best (the
    model is close but not exact)."""
    def sched(ii, seed):
        k.ops = [o for o in k.ops if not isinstance(o.ptr, tuple)]
        modulo_schedule(k, ii_min=ii, max_ii=ii, seed=seed)
        allocate(k, pool)

    k.ops = [o for o in k.ops if not isinstance(o.ptr, tuple)]
    ii0 = modulo_schedule(k)
    best, feasible, err = None, 0, None
    for ii in range(ii0, ii0 + 60):
        found = False
        for seed in range(seeds):
            try:
                sched(ii, seed)
            except RuntimeError as e:
                err = e
                continue
            found = True
            c = mca_cycles(steady_lines(k)) / k.U
            if best is None or c < best[0]:
                best = (c, ii, seed)
        feasible += found
        if feasible >= tries:
            break
    if best is None:
        raise err
    c, ii, seed = best
    sched(ii, seed)
    k.mca = c
    return k


def mid4s4_k():
    k, pro = mid4s4()
    return k, pro, ['\tret'], VPOOL


KERNELS = [('fft_a55_f32_mid4s4', mid4s4_k), ('fft_a55_f32_mid4q', mid4q),
           ('fft_a55_f32_first4', lambda: first4(False)), ('fft_a55_f32_first4i', lambda: first4(True)),
           ('fft_a55_f32_last4', lambda: last4(False)), ('fft_a55_f32_last4i', lambda: last4(True)),
           ('fft_a55_f32_last8', lambda: last8(False)), ('fft_a55_f32_last8i', lambda: last8(True))]
for _h in (0, 1):
    KERNELS += [('fft_a55_s16_first4_%d' % _h, lambda h=_h: s16_first4(False, h)),
                ('fft_a55_s16_first4i_%d' % _h, lambda h=_h: s16_first4(True, h)),
                ('fft_a55_s16_mid4s4_%d' % _h, lambda h=_h: s16_mid4s4(h)),
                ('fft_a55_s16_mid4q_%d' % _h, lambda h=_h: s16_mid4q(h)),
                ('fft_a55_s16_last4_%d' % _h, lambda h=_h: s16_last4(False, h)),
                ('fft_a55_s16_last4i_%d' % _h, lambda h=_h: s16_last4(True, h))]


def main():
    check = '--check' in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    out = ['/* Generated by tools/gen_fft_a55.py. Do not edit. */',
           '\t.section\t.rodata', '\t.p2align 4',
           '.Lc_r2:\t.float 0.70710678118654752, -0.70710678118654752, 0, 0',
           '\t.text', '\t.arch armv8.2-a+rdm']
    hdr = ['/* Generated by tools/gen_fft_a55.py. Do not edit. */',
           '/* Minimum iteration count of each generated kernel (pipeline depth). */']
    for name, fn in KERNELS:
        if only and name not in only:
            continue
        k, pro, epi, pool = fn()
        build(k, pool)
        hdr.append('#define %s_MIN %d' % (name.upper(), max(1, k.nstage - 1)))
        if check:
            print('%-22s II %3d stages %d unroll %d  llvm-mca %.1f cycles/iteration, %d ops' %
                  (name, k.ii, k.nstage, k.U, k.mca, len(k.ops)), file=sys.stderr)
        out += ['', '/* %s: II %d, %d stages, llvm-mca A55 %.1f cycles per iteration */' %
                (name, k.ii, k.nstage, k.mca),
                '\t.p2align 6', '\t.globl\t' + name, '\t.hidden\t' + name,
                '\t.type\t%s, %%function' % name, name + ':']
        if any(8 <= r < 16 for r in k.used_v):
            pro = ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
                   '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]'] + pro
            epi = ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
                   '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64'] + epi
        out += emit(k, pro, epi, loop_label='.L' + name)
        out += ['\t.size\t%s, .-%s' % (name, name)]
    print('\n'.join(out))
    for a in sys.argv[1:]:
        if a.startswith('--header='):
            with open(a.split('=', 1)[1], 'w') as f:
                f.write('\n'.join(hdr) + '\n')


if __name__ == '__main__':
    main()
