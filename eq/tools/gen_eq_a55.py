#!/usr/bin/env python3
"""Generate eq/src/eq_a55.S: the per-RE equalizer kernels (ZF and MMSE,
white noise, one channel matrix per RE) as AArch64 assembly scheduled for
the Cortex-A55 with eq/tools/eqsched.py, against llvm-mca's A55 rules
(in-order write-back, one q-form ASIMD op per cycle in the first issue
slot, one load and one store per cycle, LD2/ST2 holding their pipe four
cycles).

The arithmetic is exactly that of kern_re() in eq_mimo.c (same operations
in the same association), so the assembly and the C/NEON kernel give
bit-identical results; eq_test checks that. Each function

  void eq_a55_<nr>x<nl>_<zf|mmse>(const struct kargs *a, int nvec)

processes nvec RE vectors (4 REs each), nvec a positive multiple of the
kernel's U (vectors per loop iteration; eq_a55_tab[] lists U). The loop is
software pipelined where the registers allow: one iteration finishes the
solve and stores of vectors i while it loads the next U vectors and forms
their Gram matrix and matched filter.

Usage: eq/tools/gen_eq_a55.py > eq/src/eq_a55.S   (takes a few minutes)
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqsched import Block, Op, finalize, fmt, improve, schedule, sim_cost  # noqa: E402

# struct kargs offsets (checked by _Static_assert in eq_mimo.c)
OFF_Y, OFF_H, OFF_X, OFF_NV, OFF_S2 = 0, 64, 320, 352, 384
D_REL_BITS = 0x35800000      # 2^-20
D_ABS_BITS = 0x0DA24260      # 1e-30f
SEARCH = int(os.environ.get('EQ_SEARCH', '60000'))
POLISH = int(os.environ.get('EQ_POLISH', '1500'))   # llvm-mca-evaluated moves per kernel


def mca_cycles(lines, iters=10):
    """llvm-mca -mcpu=cortex-a55 cycles per pass of a loop body."""
    import subprocess
    import tempfile
    src = '.Lt:\n' + '\n'.join(l.replace('1b', '.Lt') for l in lines) + '\n'
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write(src)
        fn = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a55', '-iterations=%d' % iters,
                            '-resource-pressure=false', '-instruction-info=false', fn],
                           capture_output=True, text=True)
    finally:
        os.unlink(fn)
    import re as _re
    return int(_re.search(r'Total Cycles:\s+(\d+)', r.stdout).group(1)) / iters


def polish(out, rng, steps):
    """Hill climbing on the scheduled loop body with llvm-mca as the cost
    (the model in eqsched is close but not exact): move one instruction
    between its nearest physical-register dependences."""
    ins = [(o, reg) for o, reg, _ in out]

    def regs(x):
        o, reg = x
        return ({reg[v] for v in o.src if v in reg}, {reg[v] for v in o.dst if v in reg})

    def dep(a, b):
        sa, da = regs(a)
        sb, db = regs(b)
        return bool(da & sb or db & sa or da & db) or a[0].br or b[0].br

    def lines(l):
        return [fmt(o, reg) for o, reg in l]
    cost = mca_cycles(lines(ins))
    n = len(ins)
    for step in range(steps):
        i = rng.randrange(n)
        lo = i
        while lo > 0 and not dep(ins[lo - 1], ins[i]):
            lo -= 1
        hi = i
        while hi < n - 1 and not dep(ins[i], ins[hi + 1]):
            hi += 1
        if lo == hi:
            continue
        j = rng.randint(lo, hi)
        if j == i:
            continue
        new = list(ins)
        x = new.pop(i)
        new.insert(j, x)
        c = mca_cycles(lines(new))
        if c <= cost:
            ins, cost = new, c
    return cost, [(o, reg, 0) for o, reg in ins]

VEC3 = {'fmul', 'fadd', 'fsub', 'fmax', 'frecps', 'uzp1', 'uzp2', 'zip1', 'zip2'}


class Dag:
    """SSA dataflow of one kernel step, mirroring eq_mimo.c."""

    def __init__(s, prefix='q'):
        s.ops = []
        s.k = 0
        s.prefix = prefix

    def new(s):
        s.k += 1
        return '%s%d' % (s.prefix, s.k)

    def op(s, mn, srcs, **kw):
        d = s.new()
        s.ops.append(dict(mn=mn, dst=[d], src=list(srcs), **kw))
        return d

    def mul(s, a, b): return s.op('fmul', [a, b])
    def add(s, a, b): return s.op('fadd', [a, b])
    def sub(s, a, b): return s.op('fsub', [a, b])
    def max(s, a, b): return s.op('fmax', [a, b])
    def fma(s, c, a, b): return s.op('fmla', [c, a, b])
    def fms(s, c, a, b): return s.op('fmls', [c, a, b])

    def recip(s, d, steps):
        e = s.op('frecpe', [d])
        for _ in range(steps):
            e = s.mul(e, s.op('frecps', [d, e]))
        return e

    def load(s, ptr, off):
        a = s.op('ldr', [ptr], off=off)
        b = s.op('ldr', [ptr], off=off + 16)
        return s.op('uzp1', [a, b]), s.op('uzp2', [a, b])

    def store(s, ptr, off, re, im):
        s.ops.append(dict(mn='st2x', dst=[], src=[re, im, ptr], off=off))

    def store1(s, ptr, off, v):
        s.ops.append(dict(mn='str', dst=[], src=[v, ptr], off=off))


# ---- the arithmetic of eq_mimo.c ------------------------------------------

def gram(g, NR, NL, hr, hi):
    ad, ar, ai = [None] * NL, {}, {}
    for i in range(NL):
        d = g.mul(hr[i], hr[i])
        d = g.fma(d, hi[i], hi[i])
        for r in range(1, NR):
            d = g.fma(d, hr[r * NL + i], hr[r * NL + i])
            d = g.fma(d, hi[r * NL + i], hi[r * NL + i])
        ad[i] = d
        for j in range(i):
            sr, si = g.mul(hr[i], hr[j]), g.mul(hr[i], hi[j])
            sr = g.fma(sr, hi[i], hi[j])
            si = g.fms(si, hi[i], hr[j])
            for r in range(1, NR):
                air, aii = hr[r * NL + i], hi[r * NL + i]
                ajr, aji = hr[r * NL + j], hi[r * NL + j]
                sr = g.fma(sr, air, ajr)
                sr = g.fma(sr, aii, aji)
                si = g.fma(si, air, aji)
                si = g.fms(si, aii, ajr)
            ar[i, j], ai[i, j] = sr, si
    return ad, ar, ai


def matched(g, NR, NL, hr, hi, yr, yi):
    zr, zi = [None] * NL, [None] * NL
    for l in range(NL):
        sr, si = g.mul(hr[l], yr[0]), g.mul(hr[l], yi[0])
        sr = g.fma(sr, hi[l], yi[0])
        si = g.fms(si, hi[l], yr[0])
        for r in range(1, NR):
            sr = g.fma(sr, hr[r * NL + l], yr[r])
            sr = g.fma(sr, hi[r * NL + l], yi[r])
            si = g.fma(si, hr[r * NL + l], yi[r])
            si = g.fms(si, hi[r * NL + l], yr[r])
        zr[l], zi[l] = sr, si
    return zr, zi


def ldl(g, NL, ad, ar, ai, C):
    lr, li, tr, ti, rd = {}, {}, {}, {}, [None] * NL
    for j in range(NL):
        fl = g.max(g.mul(ad[j], C['drel']), C['dabs'])   # before the chain consumes ad[j]
        dj = ad[j]
        for k in range(j):
            dj = g.fms(dj, lr[j, k], tr[j, k])
            dj = g.fms(dj, li[j, k], ti[j, k])
        dj = g.max(dj, fl)
        rd[j] = g.recip(dj, 2)
        for i in range(j + 1, NL):
            t_r, t_i = ar[i, j], ai[i, j]
            for k in range(j):
                t_r = g.fms(t_r, tr[i, k], lr[j, k])
                t_r = g.fms(t_r, ti[i, k], li[j, k])
                t_i = g.fms(t_i, ti[i, k], lr[j, k])
                t_i = g.fma(t_i, tr[i, k], li[j, k])
            tr[i, j], ti[i, j] = t_r, t_i
            lr[i, j], li[i, j] = g.mul(t_r, rd[j]), g.mul(t_i, rd[j])
    return lr, li, rd


def ldl_solve(g, NL, lr, li, rd, wr, wi):
    wr, wi = list(wr), list(wi)
    for i in range(1, NL):
        for k in range(i):
            wr[i] = g.fms(wr[i], lr[i, k], wr[k])
            wr[i] = g.fma(wr[i], li[i, k], wi[k])
            wi[i] = g.fms(wi[i], lr[i, k], wi[k])
            wi[i] = g.fms(wi[i], li[i, k], wr[k])
    for i in range(NL):
        wr[i], wi[i] = g.mul(wr[i], rd[i]), g.mul(wi[i], rd[i])
    for i in range(NL - 2, -1, -1):
        for k in range(i + 1, NL):
            wr[i] = g.fms(wr[i], lr[k, i], wr[k])
            wr[i] = g.fms(wr[i], li[k, i], wi[k])
            wi[i] = g.fms(wi[i], lr[k, i], wi[k])
            wi[i] = g.fma(wi[i], li[k, i], wr[k])
    return wr, wi


def ldl_diag(g, NL, lr, li, rd):
    nr, ni = {}, {}
    for j in range(NL):
        for i in range(j + 1, NL):
            mr, mi = lr[i, j], li[i, j]
            for k in range(j + 1, i):
                mr = g.fms(mr, lr[i, k], nr[k, j])
                mr = g.fma(mr, li[i, k], ni[k, j])
                mi = g.fms(mi, lr[i, k], ni[k, j])
                mi = g.fms(mi, li[i, k], nr[k, j])
            nr[i, j], ni[i, j] = mr, mi
    q = [None] * NL
    for i in range(NL):
        if i == NL - 1:
            q[i] = rd[i]
            break
        acc = None
        for k in range(i + 1, NL):
            m2 = g.fma(g.mul(nr[k, i], nr[k, i]), ni[k, i], ni[k, i])
            acc = g.mul(m2, rd[k]) if k == i + 1 else g.fma(acc, m2, rd[k])
        q[i] = g.add(acc, rd[i])
    return q


def stage_a(g, NR, NL, MMSE, C, u, U, reload=False):
    """Loads of vector u and its Gram matrix / matched filter. reload: load
    H a second time for the matched filter (fewer live registers)."""
    yr, yi, hr, hi = [], [], [None] * (NR * NL), [None] * (NR * NL)
    if reload:
        for k in range(NR * NL):
            hr[k], hi[k] = g.load('H%d' % k, 32 * u)
        ad, ar, ai = gram(g, NR, NL, hr, hi)       # first pass: H only
        h2r, h2i = [None] * (NR * NL), [None] * (NR * NL)
        for r in range(NR):
            a, b = g.load('Y%d' % r, 32 * u)
            yr.append(a)
            yi.append(b)
            for l in range(NL):
                h2r[r * NL + l], h2i[r * NL + l] = g.load('H%d' % (r * NL + l), 32 * u)
        zr, zi = matched(g, NR, NL, h2r, h2i, yr, yi)
        if MMSE:
            ad = [g.add(a, C['s2']) for a in ad]
        out = {}
        for l in range(NL):
            out['ad%d' % l], out['zr%d' % l], out['zi%d' % l] = ad[l], zr[l], zi[l]
        for (i, j), v in ar.items():
            out['ar%d%d' % (i, j)] = v
            out['ai%d%d' % (i, j)] = ai[i, j]
        return out
    for r in range(NR):
        a, b = g.load('Y%d' % r, 32 * u)
        yr.append(a)
        yi.append(b)
        for l in range(NL):
            hr[r * NL + l], hi[r * NL + l] = g.load('H%d' % (r * NL + l), 32 * u)
    zr, zi = matched(g, NR, NL, hr, hi, yr, yi)
    if NL == 1:
        gg = g.mul(hr[0], hr[0])
        gg = g.fma(gg, hi[0], hi[0])
        for r in range(1, NR):
            gg = g.fma(gg, hr[r], hr[r])
            gg = g.fma(gg, hi[r], hi[r])
        return {'g': gg, 'zr0': zr[0], 'zi0': zi[0]}
    ad, ar, ai = gram(g, NR, NL, hr, hi)
    if MMSE:
        ad = [g.add(a, C['s2']) for a in ad]
    out = {}
    for l in range(NL):
        out['ad%d' % l] = ad[l]
        out['zr%d' % l] = zr[l]
        out['zi%d' % l] = zi[l]
    for (i, j), v in ar.items():
        out['ar%d%d' % (i, j)] = v
        out['ai%d%d' % (i, j)] = ai[i, j]
    return out


def stage_b(g, NR, NL, MMSE, C, u, ins):
    if NL == 1:
        rd = g.recip(g.max(ins['g'], C['dabs']), 1)
        xr, xi = [g.mul(ins['zr0'], rd)], [g.mul(ins['zi0'], rd)]
        nv = [g.mul(C['s2'], rd)]
    else:
        ad = [ins['ad%d' % l] for l in range(NL)]
        ar = {(i, j): ins['ar%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        ai = {(i, j): ins['ai%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        lr, li, rd = ldl(g, NL, ad, ar, ai, C)
        xr, xi = ldl_solve(g, NL, lr, li, rd, [ins['zr%d' % l] for l in range(NL)],
                           [ins['zi%d' % l] for l in range(NL)])
        q = ldl_diag(g, NL, lr, li, rd)
        nv = [None] * NL
        for l in range(NL):
            if MMSE:
                mu = g.max(g.sub(C['one'], g.mul(C['s2'], q[l])), C['mufl'])
                inv = g.recip(mu, 1)
                xr[l], xi[l] = g.mul(xr[l], inv), g.mul(xi[l], inv)
                nv[l] = g.sub(inv, C['one'])
            else:
                nv[l] = g.mul(C['s2'], q[l])
    for l in range(NL):
        g.store('X%d' % l, 32 * u, xr[l], xi[l])
        g.store1('N%d' % l, 16 * u, nv[l])


# ---- lowering to scheduler ops ------------------------------------------------

FMT = {
    'fmul': 'fmul\t{d0}.4s, {s0}.4s, {s1}.4s', 'fadd': 'fadd\t{d0}.4s, {s0}.4s, {s1}.4s',
    'fsub': 'fsub\t{d0}.4s, {s0}.4s, {s1}.4s', 'fmax': 'fmax\t{d0}.4s, {s0}.4s, {s1}.4s',
    'frecps': 'frecps\t{d0}.4s, {s0}.4s, {s1}.4s', 'frecpe': 'frecpe\t{d0}.4s, {s0}.4s',
    'uzp1': 'uzp1\t{d0}.4s, {s0}.4s, {s1}.4s', 'uzp2': 'uzp2\t{d0}.4s, {s0}.4s, {s1}.4s',
    'zip1': 'zip1\t{d0}.4s, {s0}.4s, {s1}.4s', 'zip2': 'zip2\t{d0}.4s, {s0}.4s, {s1}.4s',
    'fmla': 'fmla\t{d0}.4s, {s1}.4s, {s2}.4s', 'fmls': 'fmls\t{d0}.4s, {s1}.4s, {s2}.4s',
    'mov': 'mov\t{d0}.16b, {s0}.16b',
}
LATV = {'uzp1': 2, 'uzp2': 2, 'zip1': 2, 'zip2': 2, 'mov': 1}
ACC = ('fmla', 'fmls')


def prepare(ops, fixed_in):
    """Resolve the destructive accumulators of FMLA/FMLS.

    A chain of FMLA/FMLS starting from a loop-carried (fixed) value runs in
    that fixed register (the values are renamed to it), if the fixed value's
    other readers come before the chain; otherwise the chain starts with a
    copy. Elsewhere the accumulator's other readers are ordered before the
    FMLA. Returns (ops, rename, order pairs)."""
    ops = [dict(o) for o in ops]
    readers = {}
    for i, o in enumerate(ops):
        for v in o['src']:
            readers.setdefault(v, []).append(i)
    prod = {d: i for i, o in enumerate(ops) for d in o['dst']}
    rename = {}
    out = []
    for i, o in enumerate(ops):
        if o['mn'] in ACC and o['src'][0] in fixed_in:
            root = o['src'][0]
            first = all(j < i for j in readers[root] if j != i) and root not in rename.values()
            if first:
                # follow the chain while each value has this op as only reader
                v, k = o['dst'][0], i
                rename[v] = root
                while True:
                    rs = readers.get(v, [])
                    nxt = [j for j in rs if ops[j]['mn'] in ACC and ops[j]['src'][0] == v]
                    if len(nxt) == 1 and len(rs) == 1:
                        v = ops[nxt[0]]['dst'][0]
                        rename[v] = root
                    else:
                        break
                # readers of the final value must not see a later redefinition
                fixed_in = fixed_in | {root}
            else:
                c = '%s_c%d' % (root, i)
                out.append(dict(mn='mov', dst=[c], src=[root]))
                o = dict(o)
                o['src'] = [c] + o['src'][1:]
        out.append(o)
    return out, rename


def tie_pairs(ops, rename):
    prod, readers = {}, {}
    for i, o in enumerate(ops):
        for d in o['dst']:
            prod[d] = i
        for v in o['src']:
            readers.setdefault(v, []).append(i)
    succ = {i: set() for i in range(len(ops))}
    for i, o in enumerate(ops):
        for v in o['src']:
            if v in prod:
                succ[prod[v]].add(i)
    extra = []
    for i, o in enumerate(ops):
        if o['mn'] not in ACC or o['dst'][0] in rename:
            continue
        acc = o['src'][0]
        others = [j for j in readers.get(acc, []) if j != i]
        if not others:
            continue
        seen, st = set(), [i]
        while st:
            k = st.pop()
            for n in succ[k]:
                if n not in seen:
                    seen.add(n)
                    st.append(n)
        for j in others:
            if j in seen:
                raise RuntimeError('accumulator %s needs a copy' % acc)
            extra.append((j, i))
    return extra


def use(uses_old, op, v):
    uses_old.setdefault(v, []).append(op)


def lower(ops, b, uses, rename, st2, steps, fixed_names):
    """Append the dag ops to block b. rename: SSA name -> fixed name."""
    nm = lambda v: rename.get(v, v)
    first = len(b.ops)
    idx = []            # block index of each dag op (its main instruction)
    prod = {}
    for o in ops:
        mn = o['mn']
        dst = [nm(v) for v in o['dst']]
        src = [nm(v) for v in o['src']]
        if mn in ('ldr', 'ldr1'):
            op = Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % o['off'], dst, src, lat=3, ld=1)
            op.p1 = True     # held back when registers run short (eqsched res)
        elif mn == 'str':
            op = Op('str', 'str\tq{s0n}, [{s1}, #%d]' % o['off'], [], src, lat=1, st=1, ooo=True)
        elif mn == 'st2x':
            re, im, p = src
            pr = prod.get(re)
            pi = prod.get(im)
            ok = st2 and pr is not None and pi is not None and pr.mn in ('fmul',) and \
                pi.mn in ('fmul',) and re not in fixed_names and im not in fixed_names
            if ok:
                pr.respair = (re, im)
                pi.after.add(b.ops.index(pr))
                if o['off']:
                    t = 'ta%d' % len(b.ops)
                    a = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % o['off'], [t], [p], lat=3, alu=1))
                    use(uses, a, p)
                    addr = t
                else:
                    addr = p
                op = Op('st2', 'st2\t{{{s0}.4s, {s1}.4s}}, [{s2}]', [], [re, im, addr], lat=5, st=4,
                        ooo=True)
            else:
                lo, hi = 'zl%d' % len(b.ops), 'zh%d' % len(b.ops)
                b.add(Op('zip1', FMT['zip1'], [lo], [re, im], lat=2, fp=2))
                b.add(Op('zip2', FMT['zip2'], [hi], [re, im], lat=2, fp=2))
                s1 = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % o['off'], [], [lo, p], lat=1, st=1,
                              ooo=True))
                use(uses, s1, p)
                op = Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (o['off'] + 16), [], [hi, p], lat=1, st=1,
                        ooo=True)
        elif mn in ACC:
            op = Op(mn, FMT[mn], dst, src, lat=4, fp=2)
            if dst[0] in fixed_names:
                op.redef = dst[0]
            else:
                op.tied = True
        else:
            op = Op(mn, FMT[mn], dst, src, lat=LATV.get(mn, 4), fp=2)
            if dst and dst[0] in fixed_names:
                op.redef = dst[0]
        b.add(op)
        idx.append(len(b.ops) - 1)
        for d in dst:
            prod[d] = op
        for v in src:
            use(uses, op, v)
    for p, step in steps:
        op = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % step, [p], [p], lat=3, alu=1))
        op.redef = p
        use(uses, op, p)
    return idx


def build_kernel(NR, NL, MMSE, U, piped, st2):
    C = {'s2': 'CS2', 'dabs': 'CABS', 'drel': 'CREL', 'one': 'CONE', 'mufl': 'CREL'}
    consts = set(C.values())

    ga = Dag('qa')
    outs = {}
    for u in range(U):
        o = stage_a(ga, NR, NL, MMSE, C, u, U)
        for k, v in o.items():
            outs['F%d_%s' % (u, k)] = v
    keys = sorted(outs)
    inmap = [{k.split('_', 1)[1]: k for k in keys if k.startswith('F%d_' % u)} for u in range(U)]
    # stage A: every output chain runs in its fixed register
    ren_a = {}
    prod = {d: o for o in ga.ops for d in o['dst']}
    nread = {}
    for o in ga.ops:
        for v in o['src']:
            nread[v] = nread.get(v, 0) + 1
    for name, v in outs.items():
        while True:
            ren_a[v] = name
            o = prod[v]
            if o['mn'] in ACC and nread.get(o['src'][0], 0) == 1:
                v = o['src'][0]
            else:
                break
    gb = Dag('qb')
    for u in range(U):
        stage_b(gb, NR, NL, MMSE, C, u, inmap[u])
    ops_b, ren_b = prepare(gb.ops, set(keys))
    gf = Dag('qf')
    for u in range(U):
        o = stage_a(gf, NR, NL, MMSE, C, u, U)
        stage_b(gf, NR, NL, MMSE, C, u, o)
    ystep = [('Y%d' % r, 32 * U) for r in range(NR)] + [('H%d' % k, 32 * U) for k in range(NR * NL)]
    xstep = [('X%d' % l, 32 * U) for l in range(NL)] + [('N%d' % l, 16 * U) for l in range(NL)]
    fixed_names = set(keys)

    def block(kind):
        b = Block()
        uses = {}
        parts = []
        if kind == 'flat':
            parts.append((gf.ops, {}, ystep + xstep))
        if kind in ('body', 'epi'):
            parts.append((ops_b, ren_b, xstep))
        if kind in ('pro', 'body'):
            parts.append((ga.ops, ren_a, ystep))
        for ops, ren, steps in parts:
            idx = lower(ops, b, uses, ren, st2, steps, fixed_names)
            for j, i in tie_pairs(ops, ren):
                b.ops[idx[i]].after.add(idx[j])
        if kind in ('body', 'flat'):
            b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['CNT', 'nzcv'], ['CNT'], lat=3, alu=1))
            br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
            br.after = set(range(len(b.ops) - 1))
        finalize(b, uses)
        return b

    return block, keys


def phase_keys(NL):
    """Buffer layout between the phases, q registers per RE vector (the C
    phase A in eq_mimo.c writes the same): diagonal, strictly lower real
    parts row by row, imaginary parts, z real, z imaginary."""
    low = [(i, j) for i in range(NL) for j in range(i)]
    return (['ad%d' % l for l in range(NL)] + ['ar%d%d' % ij for ij in low] +
            ['ai%d%d' % ij for ij in low] + ['zr%d' % l for l in range(NL)] + ['zi%d' % l for l in range(NL)])


def build_phase(NR, NL, MMSE, U, phase):
    """Two-phase kernels for many layers: 'A' = loads, Gram matrix and
    matched filter, results stored to the scratch buffer B (NA q registers
    per RE vector); 'B' = reload, LDL^H, solve, noise, stores."""
    C = {'s2': 'CS2', 'dabs': 'CABS', 'drel': 'CREL', 'one': 'CONE', 'mufl': 'CREL'}
    keys = phase_keys(NL)
    NA = len(keys)
    g = Dag('qf')
    for u in range(U):
        if phase == 'A':
            o = stage_a(g, NR, NL, MMSE, C, u, U, reload=NL >= 3)
            for k, name in enumerate(keys):
                g.store1('B', 16 * (u * NA + k), o[name])
        else:
            ins = {name: g.op('ldr1', ['B'], off=16 * (u * NA + k)) for k, name in enumerate(keys)}
            stage_b(g, NR, NL, MMSE, C, u, ins)
    if phase == 'A':
        steps = [('Y%d' % r, 32 * U) for r in range(NR)] + [('H%d' % k, 32 * U) for k in range(NR * NL)]
    else:
        steps = [('X%d' % l, 32 * U) for l in range(NL)] + [('N%d' % l, 16 * U) for l in range(NL)]
    steps.append(('B', 16 * NA * U))

    def block(kind):
        b = Block()
        uses = {}
        idx = lower(g.ops, b, uses, {}, True, steps, set())
        for j, i in tie_pairs(g.ops, {}):
            b.ops[idx[i]].after.add(idx[j])
        b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['CNT', 'nzcv'], ['CNT'], lat=3, alu=1))
        br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
        br.after = set(range(len(b.ops) - 1))
        finalize(b, uses)
        return b
    return block, keys, NA


VALL = ['v%d' % r for r in range(32)]
# pointer registers: x1 is the count; x16 is set-up scratch, then a temporary
XPTR = ['x%d' % r for r in list(range(2, 16)) + list(range(19, 31)) + [17, 0]]


def gen(NR, NL, MMSE, U, piped, st2, seed, do_polish=False, phase=None):
    if phase:
        block, keys, _ = build_phase(NR, NL, MMSE, U, phase)
        piped = False
    else:
        block, keys = build_kernel(NR, NL, MMSE, U, piped, st2)
    if phase == 'B':
        name = 'eq_a55_l%d_%s_b' % (NL, 'mmse' if MMSE else 'zf')
    else:
        name = 'eq_a55_%dx%d_%s' % (NR, NL, 'mmse' if MMSE and NL > 1 else 'zf') + \
            ('_' + phase.lower() if phase else '')
    consts = ['CS2', 'CABS', 'CREL'] + (['CONE'] if MMSE and NL > 1 else [])
    fixed = {'CNT': 'x1', 'nzcv': 'nzcv'}
    vfree = list(VALL)
    for c in consts:
        fixed[c] = vfree.pop()
    if piped:
        if len(keys) + len(consts) > 24:
            return None
        for k in keys:
            fixed[k] = vfree.pop()
    if phase == 'A':
        ptrs = ['B'] + ['Y%d' % r for r in range(NR)] + ['H%d' % k for k in range(NR * NL)]
    elif phase == 'B':
        ptrs = ['B'] + ['X%d' % l for l in range(NL)] + ['N%d' % l for l in range(NL)]
    else:
        ptrs = ['Y%d' % r for r in range(NR)] + ['H%d' % k for k in range(NR * NL)] + \
            ['X%d' % l for l in range(NL)] + ['N%d' % l for l in range(NL)]
    if len(ptrs) > len(XPTR):
        return None
    xp = list(XPTR)
    for p in ptrs:
        fixed[p] = xp.pop(0)
    xfree = [r for r in xp if r != 'x0'] + ['x16']
    if st2 and not xfree:
        return None
    rng = random.Random(seed)

    def best_of(kind, tries, steady):
        b = block(kind)
        best = None
        for t in range(tries):
            r = schedule(b, fixed, vfree, xfree, rng, jitter=0.0 if t < 4 else 3.0, fpfirst=t % 2 == 0,
                         res=(2, 4, 6, 8)[t % 4])
            if r is None:
                continue
            out, m = r
            cost = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                             for o, reg, _ in out], 3) if steady else m.t
            if best is None or cost < best[0]:
                best = (cost, out)
        return best

    if piped:
        pro = best_of('pro', 6, False)
        body = best_of('body', 16, True)
        epi = best_of('epi', 6, False)
        if not (pro and body and epi):
            return None
        body = improve(body[1], 3, rng, SEARCH)
        pro = improve(pro[1], 1, rng, SEARCH // 8)
        epi = improve(epi[1], 1, rng, SEARCH // 8)
    else:
        body = best_of('flat', 16, True)
        if not body:
            return None
        if phase:
            assert fixed['B'] == 'x2', 'the buffer pointer arrives in x2'

        body = improve(body[1], 3, rng, SEARCH)
        pro = epi = (0, [])
    if do_polish and POLISH:
        body = polish(body[1], rng, POLISH)
    allregs = set()
    for part in (pro[1], body[1], epi[1]):
        for o, reg, _ in part:
            allregs |= {reg[v] for v in o.src + o.dst if v in reg}
    allregs |= {fixed[p] for p in ptrs} | {fixed[c] for c in consts}
    saved_x = sorted((r for r in allregs if r[0] == 'x' and 19 <= int(r[1:]) <= 30), key=lambda r: int(r[1:]))
    saved_d = sorted((r for r in allregs if r[0] == 'v' and 8 <= int(r[1:]) <= 15), key=lambda r: int(r[1:]))
    L = ['', '\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %d RE vector(s) per iteration, %.1f cycles per RE (model), %s' %
         (name, U, body[0] / (4.0 * U), ('phase ' + phase) if phase else 'pipelined' if piped else 'not pipelined')]
    slots = ['d' + r[1:] for r in saved_d] + saved_x
    frame = (8 * len(slots) + 15) & ~15
    if slots:
        L.append('\tsub\tsp, sp, #%d' % frame)
        for k, r in enumerate(slots):
            L.append('\tstr\t%s, [sp, #%d]' % (r, 8 * k))
    sh = {1: 0, 2: 1, 4: 2}[U]
    if sh:
        L.append('\tlsr\tw1, w1, #%d' % sh)
    L.append('\tadd\tx16, x0, #%d' % OFF_S2)
    L.append('\tld1r\t{%s.4s}, [x16]' % fixed['CS2'])
    L.append('\tmov\tw16, #0x%x' % (D_ABS_BITS & 0xffff))
    L.append('\tmovk\tw16, #0x%x, lsl #16' % (D_ABS_BITS >> 16))
    L.append('\tdup\t%s.4s, w16' % fixed['CABS'])
    L.append('\tmov\tw16, #0x%x' % D_REL_BITS)
    L.append('\tdup\t%s.4s, w16' % fixed['CREL'])
    if 'CONE' in fixed:
        L.append('\tfmov\t%s.4s, #1.0' % fixed['CONE'])
    loads = [(fixed['Y%d' % r], OFF_Y + 8 * r) for r in range(NR) if 'Y%d' % r in fixed]
    loads += [(fixed['H%d' % k], OFF_H + 8 * k) for k in range(NR * NL) if 'H%d' % k in fixed]
    loads += [(fixed['X%d' % l], OFF_X + 8 * l) for l in range(NL) if 'X%d' % l in fixed]
    loads += [(fixed['N%d' % l], OFF_NV + 8 * l) for l in range(NL) if 'N%d' % l in fixed]
    loads.sort(key=lambda t: t[0] == 'x0')        # the struct pointer last
    for r, off in loads:
        L.append('\tldr\t%s, [x0, #%d]' % (r, off))
    if piped:
        L += [fmt(o, reg) for o, reg, _ in pro[1]]
        L += ['\tsubs\tx1, x1, #1', '\tb.eq\t2f', '1:']
        L += [fmt(o, reg) for o, reg, _ in body[1]]
        L.append('2:')
        L += [fmt(o, reg) for o, reg, _ in epi[1]]
    else:
        L.append('1:')
        L += [fmt(o, reg) for o, reg, _ in body[1]]
    for k, r in enumerate(slots):
        L.append('\tldr\t%s, [sp, #%d]' % (r, 8 * k))
    if slots:
        L.append('\tadd\tsp, sp, #%d' % frame)
    L += ['\tret', '\t.size\t%s, .-%s' % (name, name)]
    return name, U, body[0] / (4.0 * U), L


CONFIGS = [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (8, 2), (4, 3), (4, 4)]


def variants(NR, NL):
    for U in ([1, 2, 4] if NR * NL <= 2 else [1, 2] if NR * NL <= 4 else [1]):
        for piped in (True, False):
            for st2 in (True, False):
                yield U, piped, st2


if __name__ == '__main__':
    only = [tuple(int(c) for c in a.split('x')) for a in sys.argv[1:]]
    print('// Generated by eq/tools/gen_eq_a55.py. Do not edit.')
    print('// Kernels: per-RE ZF/MMSE (white noise) for the n_rx x n_layers configurations in eq_a55.h;')
    print('// regenerate both with: EQ_SEARCH=6000 EQ_POLISH=600 eq/tools/gen_eq_a55.py > eq/src/eq_a55.S')
    print('\t.text')
    tab = []
    for NR, NL in CONFIGS:
        if only and (NR, NL) not in only:
            continue
        for MMSE in ([0] if NL == 1 else [0, 1]):
            cand = []
            for U, piped, st2 in variants(NR, NL):
                try:
                    r = gen(NR, NL, MMSE, U, piped, st2, 1)
                except RuntimeError as e:
                    sys.stderr.write('%dx%d: %s\n' % (NR, NL, e))
                    r = None
                if r is None:
                    continue
                sys.stderr.write('%dx%d mmse=%d U=%d piped=%d st2=%d: %.2f cycles/RE (model)\n' %
                                 (NR, NL, MMSE, U, piped, st2, r[2]))
                cand.append((r[2], (U, piped, st2)))
            cand.sort()
            best = None
            for _, (U, piped, st2) in cand[:2]:
                r = gen(NR, NL, MMSE, U, piped, st2, 1, do_polish=True)
                sys.stderr.write('  polished U=%d piped=%d st2=%d: %.2f cycles/RE (llvm-mca)\n' %
                                 (U, piped, st2, r[2]))
                if best is None or r[2] < best[2]:
                    best = r
            if best:
                print('\n'.join(best[3]))
                tab.append((NR, NL, MMSE, best[0], best[1]))
    # solve phase (after the C Gram/matched-filter phase) for 3 and 4 layers;
    # it does not depend on n_rx
    for NL in (3, 4):
        if only and not any(o[1] == NL for o in only):
            continue
        for MMSE in (0, 1):
            best = None
            for U in (1, 2):
                r = gen(4, NL, MMSE, U, False, True, 1, do_polish=True, phase='B')
                if r is None:
                    continue
                sys.stderr.write('l%d mmse=%d phase B U=%d: %.2f cycles/RE (llvm-mca)\n' % (NL, MMSE, U, r[2]))
                if best is None or r[2] < best[2]:
                    best = r
            if best:
                print('\n'.join(best[3]))
                tab.append((0, NL, MMSE, best[0], best[1]))
    print('\t.section\t.note.GNU-stack,"",%progbits')
    sys.stderr.write('kernels: %s\n' % ' '.join('%s/U%d' % (t[3], t[4]) for t in tab))
    if not only:
        write_header(tab)


def write_header(tab, path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'eq_a55.h')
    with open(path, 'w') as f:
        f.write('/* Generated by eq/tools/gen_eq_a55.py with eq_a55.S. Do not edit.\n'
                ' * EQ_A55(n_rx, n_layers, mmse, U, function) */\n')
        f.write('#ifndef EQ_A55B\n#define EQ_A55B(n_layers, mmse, U, function)\n#define EQ_A55B_DEFAULT\n#endif\n')
        for NR, NL, MMSE, name, U in tab:
            if NR == 0:
                f.write('EQ_A55B(%d, %d, %d, %s)\n' % (NL, MMSE, U, name))
            else:
                f.write('EQ_A55(%d, %d, %d, %d, %s)\n' % (NR, NL, MMSE, U, name))
        f.write('#ifdef EQ_A55B_DEFAULT\n#undef EQ_A55B\n#undef EQ_A55B_DEFAULT\n#endif\n')
