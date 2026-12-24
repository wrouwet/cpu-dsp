#!/usr/bin/env python3
"""Generate src/lte_turbo_a55.S: the forward and backward recursions of the
LTE turbo SISO (lte_turbo_kernel.inc) for int16 x 8 and int8 x 16 windows as
AArch64 assembly scheduled for the Cortex-A55 (tools/a55sched.py).

  void lte_a55_fw<b>(const T *L, const T *La, const T *B, long M, T st[8][TW],
                     T *alpha);
      alpha recursion over steps 0..M-1; st holds the 8 state vectors (in
      and out); step j's states are stored at alpha + (8 j + s) TW.
  void lte_a55_bw<b>(const T *L, const T *La, const T *B, long M, T st[8][TW],
                     const T *alpha, T *Le, const T k[3][TW]);
      A = sat(L + La) is formed on the fly.
      beta recursion and extrinsic output over steps M-1..0; alpha + 8 j TW
      holds the states before step j; k = {T_MINV, -T_LE, T_LE}.

The arithmetic is that of TN(siso), step for step: int16 normalizes to
state 0 after every 8th step of a window, int8 to the largest state after
every step. The step loop is unrolled U times (8 for int16, so that the
normalization falls at the end of the body) with a one-step loop for the
remainder.

Usage: tools/gen_turbo_a55.py > src/lte_turbo_a55.S
"""
import os
import random
import sys

from a55sched import VEC, Block, Op, finalize, fmt, improve, pair_stores, schedule, sim_cost

SEARCH = int(os.environ.get("GEN_SEARCH", 300))   # annealing steps per instruction

# forward: next[s'] = max of two (state, u, parity) terms (as FW in the kernel)
FWT = {0: ((0, 0, 0), (1, 1, 1)), 4: ((0, 1, 1), (1, 0, 0)), 1: ((2, 1, 0), (3, 0, 1)),
       5: ((2, 0, 1), (3, 1, 0)), 2: ((4, 0, 1), (5, 1, 0)), 6: ((4, 1, 0), (5, 0, 1)),
       3: ((6, 1, 1), (7, 0, 0)), 7: ((6, 0, 0), (7, 1, 1))}
FWORDER = (0, 4, 1, 5, 2, 6, 3, 7)
# backward: (S, N0, P0, N1) as BW in the kernel
BWT = ((0, 0, 0, 4), (1, 4, 0, 0), (2, 5, 1, 1), (3, 1, 1, 5), (4, 2, 1, 6), (5, 6, 1, 2),
       (6, 7, 0, 3), (7, 3, 0, 7))


class Gen:
    def __init__(s, bits):
        s.bits = bits
        s.E = '8h' if bits == 16 else '16b'
        s.narrow = bits == 8

    def v(s, b, mn, d, *srcs, imm=None):
        E = s.E
        if imm is not None:
            f = '%s\t{d0}.%s, {s0}.%s, #%d' % (mn, E, E, imm)
        elif mn == 'eor0':
            return b.add(Op('eor', 'eor\t{d0}.16b, {d0}.16b, {d0}.16b', [d], [], lat=1, fp=2))
        else:
            f = '%s\t{d0}.%s, {s0}.%s, {s1}.%s' % (mn, E, E, E)
        return b.add(Op(mn, f, [d], list(srcs)))

    def ldx(s, b, u, off, prev):
        """x = sat(L + La) of step u at byte offset off; loads after op prev."""
        for d, p in (('xl%d' % u, 'L'), ('xa%d' % u, 'La')):
            o = s.ld(b, d, p, off)
            if prev is not None:
                o.after.add(prev)
        s.v(b, 'sqadd', 'x%d' % u, 'xl%d' % u, 'xa%d' % u)

    def ld(s, b, d, ptr, off):
        return b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % off, [d], [ptr], lat=3, ld=1))

    def st(s, b, val, ptr, off):
        return b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % off, [], [val, ptr], lat=1, st=1,
                        ooo=True))

    def norm(s, b, n, tag, every):
        """Normalize the state values n[0..7] (names) in place of new names."""
        if not every:
            return n
        if s.narrow:
            t = []
            for k in range(4):
                t.append('z%s_%d' % (tag, k))
                s.v(b, 'smax', t[-1], n[2 * k], n[2 * k + 1])
            s.v(b, 'smax', 'z%s_4' % tag, t[0], t[1])
            s.v(b, 'smax', 'z%s_5' % tag, t[2], t[3])
            s.v(b, 'smax', 'z%s' % tag, 'z%s_4' % tag, 'z%s_5' % tag)
            z = 'z%s' % tag
            out = []
            for k in range(8):
                s.v(b, 'sqsub', 'nz%s_%d' % (tag, k), n[k], z)
                out.append('nz%s_%d' % (tag, k))
            return out
        # int16: subtract state 0 (state 0 itself becomes 0)
        out = ['nz%s_0' % tag]
        s.v(b, 'eor0', out[0])
        for k in range(1, 8):
            s.v(b, 'sqsub', 'nz%s_%d' % (tag, k), n[k], n[0])
            out.append('nz%s_%d' % (tag, k))
        return out

    def fw_block(s, U, normed, last_norm_only):
        """U forward steps from state S0..S7 (fixed) back into S0..S7."""
        b = Block()
        cur = ['S%d' % k for k in range(8)]
        prev = None
        for u in range(U):
            s.ldx(b, u, 16 * u, prev)
            ly = s.ld(b, 'y%d' % u, 'B', 16 * u)
            if prev is not None:             # bound the loads in flight
                ly.after.add(prev)
            prev = len(b.ops)
            g0, g1 = 'g0_%d' % u, 'g1_%d' % u
            s.v(b, 'sqadd', g0, 'x%d' % u, 'y%d' % u)
            s.v(b, 'sqsub', g1, 'x%d' % u, 'y%d' % u)
            n = {}
            for sp in FWORDER:
                terms = []
                for k, (S, U1, P1) in enumerate(FWT[sp]):
                    t = 'f%d_%d_%d' % (u, sp, k)
                    if U1:
                        s.v(b, 'sqsub', t, cur[S], g0 if P1 else g1)
                    else:
                        s.v(b, 'sqadd', t, cur[S], g1 if P1 else g0)
                    terms.append(t)
                n[sp] = 'n%d_%d' % (u, sp)
                s.v(b, 'smax', n[sp], terms[0], terms[1])
            nl = [n[k] for k in range(8)]
            do_norm = normed and (not last_norm_only or u == U - 1)
            nl = s.norm(b, nl, '%d' % u, do_norm)
            for k in range(8):
                s.st(b, nl[k], 'al', (8 * u + k) * 16)
            cur = nl
        s.rename(b, cur)
        s.ptr_steps(b, (('L', 16 * U), ('La', 16 * U), ('B', 16 * U), ('al', 128 * U)))
        return b

    def bw_block(s, U, normed, last_norm_only, W=3):
        """U backward steps; pointers address the lowest step of the block."""
        b = Block()
        cur = ['S%d' % k for k in range(8)]
        prev = None
        nbop = []
        for u in range(U):
            r = U - 1 - u                    # row within the block
            s.ldx(b, u, 16 * r, prev)
            ly = s.ld(b, 'y%d' % u, 'B', 16 * r)
            if prev is not None:             # bound the loads in flight
                ly.after.add(prev)
            g0, g1 = 'g0_%d' % u, 'g1_%d' % u
            s.v(b, 'sqadd', g0, 'x%d' % u, 'y%d' % u)
            s.v(b, 'sqsub', g1, 'x%d' % u, 'y%d' % u)
            m0, m1 = 'MINV', 'MINV'
            nb = {}
            for i, (S, N0, P0, N1) in enumerate(BWT):
                c0, c1 = 'c0_%d_%d' % (u, S), 'c1_%d_%d' % (u, S)
                o0 = s.v(b, 'sqadd', c0, cur[N0], g1 if P0 else g0)
                o1 = s.v(b, 'sqsub', c1, cur[N1], g1 if P0 else g0)
                if len(nbop) >= W:           # at most W states in flight
                    o0.after.add(nbop[-W])
                    o1.after.add(nbop[-W])
                a = 'as%d_%d' % (u, S)
                s.ld(b, a, 'al', (8 * r + S) * 16).after.add(len(b.ops) - 2)
                s.v(b, 'sqadd', 'q0_%d_%d' % (u, S), a, c0)
                s.v(b, 'sqadd', 'q1_%d_%d' % (u, S), a, c1)
                if s.narrow and i == 0:
                    # int8: max(T_MINV, t) differs from t only for t = -128,
                    # and -128 >> 1 = -127 >> 1, so the extrinsic is the same
                    m0, m1 = 'q0_%d_%d' % (u, S), 'q1_%d_%d' % (u, S)
                else:
                    s.v(b, 'smax', 'm0_%d_%d' % (u, S), m0, 'q0_%d_%d' % (u, S))
                    s.v(b, 'smax', 'm1_%d_%d' % (u, S), m1, 'q1_%d_%d' % (u, S))
                    m0, m1 = 'm0_%d_%d' % (u, S), 'm1_%d_%d' % (u, S)
                nb[S] = 'nb%d_%d' % (u, S)
                nbop.append(len(b.ops))
                s.v(b, 'smax', nb[S], c0, c1)
            prev = nbop[-4]
            nl = [nb[k] for k in range(8)]
            do_norm = normed and (not last_norm_only or u == U - 1)
            nl = s.norm(b, nl, '%d' % u, do_norm)
            x = 'x%d' % u
            if s.narrow:
                s.v(b, 'sshr', 'h0_%d' % u, m0, imm=1)
                s.v(b, 'sshr', 'h1_%d' % u, m1, imm=1)
                s.v(b, 'sqsub', 'l0_%d' % u, 'h0_%d' % u, 'h1_%d' % u)
            else:
                s.v(b, 'sqsub', 'h0_%d' % u, m0, m1)
                s.v(b, 'sshr', 'l0_%d' % u, 'h0_%d' % u, imm=1)
            s.v(b, 'sqsub', 'l1_%d' % u, 'l0_%d' % u, x)
            s.v(b, 'sshr', 'l2_%d' % u, 'l1_%d' % u, imm=2)
            s.v(b, 'sqsub', 'l3_%d' % u, 'l1_%d' % u, 'l2_%d' % u)
            s.v(b, 'smax', 'l4_%d' % u, 'l3_%d' % u, 'LEN')
            s.v(b, 'smin', 'l5_%d' % u, 'l4_%d' % u, 'LEP')
            s.st(b, 'l5_%d' % u, 'le', 16 * r)
            cur = nl
        s.rename(b, cur)
        s.ptr_steps(b, (('L', -16 * U), ('La', -16 * U), ('B', -16 * U), ('al', -128 * U),
                        ('le', -16 * U)))
        return b

    def rename(s, b, cur):
        """Loop-carried: the last step's states become S0..S7."""
        late = []
        for k in range(8):
            o = next(op for op in b.ops if cur[k] in op.dst)
            o.dst[o.dst.index(cur[k])] = 'S%d' % k
            o.redef = 'S%d' % k
            late.append(o)
            for op in b.ops:
                if op is not o and cur[k] in op.src:
                    op.src = ['S%d' % k if x == cur[k] else x for x in op.src]
                    late.append(op)
        # the new states (and their readers) go after every read of the old
        # ones in list order, which is what the dependence rules go by
        late = [op for op in b.ops if any(op is x for x in late)]
        for op in b.ops:                     # 'after' holds list indices
            op.after = [b.ops[i] for i in op.after]
        b.ops = [op for op in b.ops if not any(op is x for x in late)] + late
        pos = {id(op): i for i, op in enumerate(b.ops)}
        for op in b.ops:
            op.after = {pos[id(x)] for x in op.after}

    def ptr_steps(s, b, steps):
        for p, d in steps:
            f = 'add\t{d0}, {s0}, #%d' % d if d > 0 else 'sub\t{d0}, {s0}, #%d' % -d
            o = b.add(Op('add', f, [p], [p], lat=3, alu=1))
            o.redef = p
        b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['n', 'nzcv'], ['n'], lat=3, alu=1))
        br = b.add(Op('b.ne', 'b.ne\tLBL', [], ['nzcv'], lat=1, br=1, ooo=True))
        br.after = set(range(len(b.ops) - 1))


def sched(b, fixed, vpool, rng, tries, steady):
    finalize(b, {})
    best = None
    for k in range(tries):
        r = schedule(b, fixed, vpool, [], rng, jitter=0.0 if k == 0 else 3.0, borrow=True)
        if r is None:
            continue
        out, m = r
        c = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                      for o, reg, _ in out], 3)
        if best is None or c < best[0]:
            best = (c, out)
    if best is None:
        raise RuntimeError('schedule failed')
    return best


def fmtx(o, reg, label):
    return fmt(o, reg).replace('LBL', label)


def gen(bits, kind):
    g = Gen(bits)
    rng = random.Random(bits * 10 + (kind == 'bw'))
    fixed = {'S%d' % k: 'v%d' % k for k in range(8)}
    fixed.update({'L': 'x0', 'La': 'x1', 'B': 'x2', 'n': 'x9', 'nzcv': 'nzcv', 'al': 'x5', 'le': 'x6'})
    nv = 8
    if kind == 'bw':
        fixed.update({'MINV': 'v8', 'LEN': 'v9', 'LEP': 'v10'})
        nv = 11
    vpool = ['v%d' % r for r in range(nv, 32)]
    build = g.fw_block if kind == 'fw' else g.bw_block
    if bits == 16:
        mains = [(8, True, True)]
        tail = (1, False, False)
    else:
        mains = [(1, True, False), (2, True, False), (4, True, False)]
        tail = (1, True, False)
    Ws = (1, 2, 3, 99) if kind == 'bw' else (None,)

    def best_of(U, nrm, last):
        r = None
        for W in Ws:
            try:
                x = sched(build(U, nrm, last, *([W] if W else [])), fixed, vpool, rng, 20, True)
            except RuntimeError:
                continue
            if r is None or x[0] < r[0]:
                r = x
        if r is None:
            raise RuntimeError('schedule failed')
        return r

    best = None
    for U, nrm, last in mains:
        c, out = best_of(U, nrm, last)
        if best is None or c / U < best[0] / best[1]:
            best = (c, U, out)
    tc, tout = best_of(*tail)
    c, U, out = best
    if SEARCH:
        c, out = improve(out, 3, rng, SEARCH * len(out))
        tc, tout = improve(tout, 3, rng, SEARCH * len(tout))
    name = 'lte_a55_%s%d' % (kind, bits)
    L = ['\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name, '\t.type\t%s, %%function' % name,
         '%s:\t// %.1f cycles per step (model), %d-step body' % (name, c / U, U)]
    L += ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
          '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    L += ['\tldp\tq0, q1, [x4]', '\tldp\tq2, q3, [x4, #32]', '\tldp\tq4, q5, [x4, #64]',
          '\tldp\tq6, q7, [x4, #96]']
    if kind == 'bw':
        L += ['\tldp\tq8, q9, [x7]', '\tldr\tq10, [x7, #32]']
        # pointers to the lowest step of the first U-step block (row M - U)
        L += ['\tsub\tx10, x3, #%d' % U, '\tadd\tx0, x0, x10, lsl #4', '\tadd\tx1, x1, x10, lsl #4',
              '\tadd\tx2, x2, x10, lsl #4', '\tadd\tx6, x6, x10, lsl #4',
              '\tadd\tx5, x5, x10, lsl #7']
    if U == 1:
        L += ['\tmov\tx9, x3', '1:']
        L += pair_stores([fmtx(o, reg, '1b') for o, reg, _ in out])
        L += ['\tb\t4f', '2:']
    else:
        L += ['\tlsr\tx9, x3, #%d' % {2: 1, 4: 2, 8: 3}[U], '\tcbz\tx9, 2f', '1:']
        L += pair_stores([fmtx(o, reg, '1b') for o, reg, _ in out])
        L += ['2:', '\tands\tx9, x3, #%d' % (U - 1), '\tb.eq\t4f']
    if kind == 'bw':
        # one-step blocks: the pointers move from row M - U - ... to the row
        # of the next step
        L += ['\tadd\tx0, x0, #%d' % (16 * (U - 1)), '\tadd\tx1, x1, #%d' % (16 * (U - 1)),
              '\tadd\tx2, x2, #%d' % (16 * (U - 1)), '\tadd\tx6, x6, #%d' % (16 * (U - 1)),
              '\tadd\tx5, x5, #%d' % (128 * (U - 1))]
    L += ['3:']
    L += pair_stores([fmtx(o, reg, '3b') for o, reg, _ in tout])
    L += ['4:', '\tstp\tq0, q1, [x4]', '\tstp\tq2, q3, [x4, #32]', '\tstp\tq4, q5, [x4, #64]',
          '\tstp\tq6, q7, [x4, #96]']
    L += ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]', '\tldp\td14, d15, [sp, #48]',
          '\tldp\td8, d9, [sp], #64', '\tret', '\t.size\t%s, .-%s' % (name, name)]
    return L, c / U, tc


def main():
    out = ['// Generated by tools/gen_turbo_a55.py; do not edit.',
           '// LTE turbo SISO recursions for AArch64, scheduled for the Cortex-A55.',
           '#if defined(__aarch64__) && !defined(NR5G_NO_SIMD)', '\t.text']
    import multiprocessing
    jobs = [(bits, kind) for bits in (16, 8) for kind in ('fw', 'bw')]
    with multiprocessing.Pool() as pool:
        res = pool.starmap(gen, jobs)
    for (bits, kind), (L, c, tc) in zip(jobs, res):
        print('%s%d: %.1f cycles per step, tail %d' % (kind, bits, c, tc), file=sys.stderr)
        out += L + ['']
    out += ['#endif', '#if defined(__linux__) && defined(__ELF__)',
            '\t.section\t.note.GNU-stack,"",%progbits', '#endif']
    print('\n'.join(out))


if __name__ == '__main__':
    main()
