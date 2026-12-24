#!/usr/bin/env python3
"""Generates fft/src/fft_a55.S: software-pipelined FFT passes scheduled for
the Cortex-A55 (tools/a55gen.py), checked with llvm-mca.

  gen_fft_a55.py [--check] > fft/src/fft_a55.S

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
    Radix-4 pass for one p with s >= 8: pairs of groups q, q+4 read
    x[q + sm*j], write y[q + s*j]; twiddles tw[0..5] fixed."""
    k = Kernel('f32_mid4q')
    k.count = 'x2'
    k.fixed = {'tw0': 'v8', 'tw1': 'v9'}
    # input offsets: j*sm (+nc); ldr q imm for the second group (+16) is not
    # possible with register offsets, so the second group uses x14 = x0 + 16
    offs = {(0, 0): None, (1, 0): 'x6', (2, 0): 'x7', (3, 0): 'x8',
            (0, 1): 'x9', (1, 1): 'x10', (2, 1): 'x11', (3, 1): 'x12'}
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
    # output j of both groups is contiguous: stp to y + s*j (+nc)
    for j, p in enumerate(('x1', 'x15', 'x16', 'x17')):
        k.stp(outs[0][0][j], outs[1][0][j], p, 0)
    for j, p in enumerate(('x13', 'x19', 'x20', 'x21')):
        k.stp(outs[0][1][j], outs[1][1][j], p, 0)
    for p in ('x0', 'x14'):
        k.bump(p, 32)
    for p in ('x1', 'x15', 'x16', 'x17', 'x13', 'x19', 'x20', 'x21'):
        k.bump(p, 32)
    pro = ['\tstp\tx19, x20, [sp, #-32]!', '\tstr\tx21, [sp, #16]',
           '\tstp\td8, d9, [sp, #-16]!',
           '\tldp\tq8, q9, [x3]',
           '\tadd\tx6, x4, xzr', '\tadd\tx7, x4, x4', '\tadd\tx8, x7, x4',
           '\tadd\tx9, x5, xzr', '\tadd\tx10, x5, x6', '\tadd\tx11, x5, x7', '\tadd\tx12, x5, x8',
           '\tadd\tx14, x0, #16',
           '\tadd\tx15, x1, x6', '\tadd\tx16, x15, x6', '\tadd\tx17, x16, x6',
           '\tadd\tx13, x1, x5', '\tadd\tx19, x13, x6', '\tadd\tx20, x19, x6', '\tadd\tx21, x20, x6']
    # x6 holds s_bytes for the output pointers: set after the input offsets
    pro = pro[:4] + ['\tadd\tx6, x4, xzr', '\tadd\tx7, x4, x4', '\tadd\tx8, x7, x4',
                     '\tadd\tx9, x5, xzr', '\tadd\tx10, x5, x4', '\tadd\tx11, x5, x7',
                     '\tadd\tx12, x5, x8', '\tadd\tx14, x0, #16',
                     '\tadd\tx15, x1, x18', '\tadd\tx16, x15, x18', '\tadd\tx17, x16, x18',
                     '\tadd\tx13, x1, x5', '\tadd\tx19, x13, x18', '\tadd\tx20, x19, x18',
                     '\tadd\tx21, x20, x18']
    epi = ['\tldp\td8, d9, [sp], #16', '\tldr\tx21, [sp, #16]', '\tldp\tx19, x20, [sp], #32']
    return k, pro, epi


def build(k, pool=VPOOL, tries=6):
    """Modulo-schedule and allocate; of the first few feasible IIs keep the
    one llvm-mca rates best (the model is close but not exact)."""
    import copy
    base, best, err = None, None, None
    feasible = 0
    for _ in range(80):
        k.ops = [o for o in k.ops if not isinstance(o.ptr, tuple)]
        modulo_schedule(k, ii_min=base)
        base = k.ii + 1
        try:
            allocate(k, pool)
        except RuntimeError as e:
            err = e
            continue
        c = mca_cycles(steady_lines(k))
        if best is None or c < best[0]:
            best = (c, copy.deepcopy([(o.t) for o in k.ops]), k.ii, k.nstage)
        feasible += 1
        if feasible >= tries:
            break
    if best is None:
        raise err
    c, ts, ii, ns = best
    k.ops = [o for o in k.ops if not isinstance(o.ptr, tuple)]
    modulo_schedule(k, ii_min=ii)
    allocate(k, pool)
    k.mca = c
    return k


def main():
    check = '--check' in sys.argv
    out = ['/* Generated by tools/gen_fft_a55.py. Do not edit. */',
           '\t.text', '\t.arch armv8.2-a+rdm']
    k, pro = mid4s4()
    build(k)
    if check:
        print('mid4s4: II %d stages %d mca %.1f' % (k.ii, k.nstage, k.mca),
              file=sys.stderr)
    out += ['', '\t.p2align 6', '\t.globl\tfft_a55_f32_mid4s4', '\t.hidden\tfft_a55_f32_mid4s4',
            '\t.type\tfft_a55_f32_mid4s4, %function', 'fft_a55_f32_mid4s4:']
    out += emit(k, pro, ['\tret'])
    out += ['\t.size\tfft_a55_f32_mid4s4, .-fft_a55_f32_mid4s4']
    print('\n'.join(out))


if __name__ == '__main__':
    main()
