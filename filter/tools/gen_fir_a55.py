#!/usr/bin/env python3
"""Generate src/fir_a55.S: the 16-output by-element FIR block, scheduled
for the Cortex-A55 with the repository's tools/a55sched.py (the llvm-mca
rules: register writes retire in program order, one q-form ASIMD op per
cycle in the first issue slot, one load and one store per cycle).

  void filt_fir16_a55(const float *x, const float *r, long np, float *y,
                      const float *acc);

Sixteen complex outputs: y[j] = acc[j] + sum_{u < 8 np} r[u] x[j + u],
j = 0..15 (cf32, interleaved), np >= 1 pairs of four-tap groups. The
eight accumulators (two outputs each) take one FMLA by element per tap;
the loop is software pipelined: while the 32 FMLAs of one group run, the
18 windows of the next group load into the registers their last readers
have released, and its tap vector into the other of two tap registers.

Usage: tools/gen_fir_a55.py > src/fir_a55.S
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from a55sched import Block, Op, finalize, fmt, improve, schedule, sim_cost  # noqa: E402

SEARCH = 300


def build(b, kind):
    """pro: load group 0 (windows, H0). body: FMAs of groups 2i (H0) and
    2i + 1 (H1), loading groups 2i + 1 and 2i + 2. epi: the last pair."""
    uses_old = {}

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)

    def fmas(h):
        for k in range(4):
            for p in range(8):
                w = 'W%d' % (2 * p + k)
                o = b.add(Op('fmla', 'fmla\t{d0}.4s, {s1}.4s, {s2}.s[%d]' % k, ['A%d' % p],
                             ['A%d' % p, w, h], lat=4, fp=2))
                o.redef = 'A%d' % p
                use(o, 'A%d' % p, w, h)

    def loads(grp, h):
        for s in range(18):
            off = 32 * grp + 8 * s
            f = 'ldr\tq{d0n}, [{s0}, #%d]' % off if off % 16 == 0 else 'ldur\tq{d0n}, [{s0}, #%d]' % off
            o = b.add(Op('ldr', f, ['W%d' % s], ['X'], lat=3, ld=1))
            o.redef = 'W%d' % s
            use(o, 'X')
        o = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % (16 * grp), [h], ['R'], lat=3, ld=1))
        o.redef = h
        use(o, 'R')

    if kind == 'pro':
        loads(0, 'H0')
        return uses_old
    fmas('H0')
    loads(1, 'H1')
    fmas('H1')
    if kind == 'body':
        loads(2, 'H0')
        o = b.add(Op('add', 'add\t{d0}, {s0}, #64', ['X'], ['X'], lat=3, alu=1))
        o.redef = 'X'
        o = b.add(Op('add', 'add\t{d0}, {s0}, #32', ['R'], ['R'], lat=3, alu=1))
        o.redef = 'R'
    return uses_old


def gen_loop(name, fixed, vpool, xpool, pre, post, comment, seed, nreg='x2'):
    def block(kind):
        b = Block()
        u = build(b, kind)
        if kind == 'body':
            b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['N', 'nzcv'], ['N'], lat=3, alu=1))
            br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
            br.after = set(range(len(b.ops) - 1))
        finalize(b, u)
        return b

    fixed = dict(fixed, N=nreg, nzcv='nzcv')
    rng = random.Random(seed)

    def best_of(kind, tries, steady):
        b = block(kind)
        best = None
        for t in range(tries):
            r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if t < 10 else 3.0,
                         fpfirst=t % 2 == 0)
            if r is None:
                continue
            out, m = r
            cost = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                             for o, reg, _ in out], 3) if steady else m.t
            if best is None or cost < best[0]:
                best = (cost, out)
        if best is None:
            raise RuntimeError('schedule failed: ' + name)
        return best

    pro = best_of('pro', 40, False)
    body = best_of('body', 200, True)
    epi = best_of('epi', 40, False)
    for _ in range(2):
        body = improve(body[1], 3, rng, SEARCH * len(body[1]))
    epi = improve(epi[1], 1, rng, SEARCH * len(epi[1]) // 4)
    L = ['\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %.1f cycles per %s (model)' % (name, body[0], comment)]
    L += pre
    L += [fmt(o, reg) for o, reg, _ in pro[1]]
    L += ['\tsubs\t%s, %s, #1' % (nreg, nreg), '\tb.eq\t2f', '1:']
    L += [fmt(o, reg) for o, reg, _ in body[1]]
    L.append('2:')
    L += [fmt(o, reg) for o, reg, _ in epi[1]]
    L += post
    L += ['\tret', '\t.size\t%s, .-%s' % (name, name)]
    return L, body[0]


def main():
    fixed = {'X': 'x0', 'R': 'x1'}
    for p in range(8):
        fixed['A%d' % p] = 'v%d' % p
    for s in range(18):
        fixed['W%d' % s] = 'v%d' % (8 + s)
    fixed['H0'] = 'v26'
    fixed['H1'] = 'v27'
    # d8-d15 are callee-saved (AAPCS64): the windows use v8-v25
    pre = ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
           '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    pre += ['\tldr\tq%d, [x4, #%d]' % (p, 16 * p) for p in range(8)]
    post = ['\tstr\tq%d, [x3, #%d]' % (p, 16 * p) for p in range(8)]
    post += ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
             '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64']
    L, c = gen_loop('filt_fir16_a55', fixed, ['v28', 'v29', 'v30', 'v31'],
                    ['x%d' % r for r in range(9, 16)], pre, post, '8 taps x 16 outputs', 1)
    print('/* Generated by tools/gen_fir_a55.py. Do not edit. */')
    print('\t.text')
    print('\n'.join(L))
    print('\t.section\t.note.GNU-stack,"",%progbits')
    sys.stderr.write('filt_fir16_a55: %.1f cycles per 8 taps (64 FMLA)\n' % c)


if __name__ == '__main__':
    main()
