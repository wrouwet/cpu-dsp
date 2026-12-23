#!/usr/bin/env python3
"""Generate src/enc_a55.S: the packed-bit circulant accumulation loop of the
LDPC encoders (DVB and 5G) as AArch64 assembly scheduled for the Cortex-A55
with tools/a55sched.py (the llvm-mca rules: in-order write-back, one q-form
ASIMD op per cycle in the first slot, one load and one store per cycle).

  void enc_a55_nv<NV>(const uint8_t *ext, const uint32_t *e, long n,
                      uint8_t *out, const int8_t *sh);

For each of the n >= 1 edges e[i] = rowoff << 18 | off << 3 | r it XORs the
NV x 16-byte bit window at ext + off shifted left by r bits (byte j =
ext[off + j] << r | ext[off + j + 1] >> (8 - r)) into a running sum A and
stores A at out + rowoff. The sum is never cleared, so the value left at a
row's offset by its last edge is the XOR of all edges up to that row (a
prefix over rows); edges must come in row order. sh points at 8 pairs of
16-byte shift vectors (r, r - 8). e[n] and e[n + 1] are read (look-ahead) but not used.

The loop is software pipelined over three edges: one iteration finishes
edge i (shifts, XORs, stores), loads edge i + 1 and computes the addresses
of edge i + 2.

  void pack_a55(const uint8_t *in, long nblk, uint8_t *out);
  void pack_a55_copy(const uint8_t *in, long nblk, uint8_t *out, uint8_t *cp);
  void unpack_a55(const uint8_t *in, long nblk, uint8_t *out);

pack 128-byte blocks of bits (one per byte, 0/1) into 16 bytes MSB first
(and copy the input to cp); unpack 16 bytes into 128 bit bytes. nblk >= 1.

Usage: tools/gen_enc_a55.py > src/enc_a55.S
"""
import random
import sys

from a55sched import Block, Op, finalize, fmt, improve, schedule, sim_cost

SEARCH = 400


def build(b, NV, p2, p1, p0):
    uses_old = {}

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)
    if p2:
        for j in range(NV):
            u = b.add(Op('ushl', 'ushl\t{d0}.16b, {s0}.16b, {s1}.16b', ['u%d' % j], ['L%d' % j, 'K0'],
                         lat=2, fp=2))
            use(u, 'L%d' % j, 'K0')
            v = b.add(Op('ushl', 'ushl\t{d0}.16b, {s0}.16b, {s1}.16b', ['v%d' % j], ['M%d' % j, 'K1'],
                         lat=2, fp=2))
            use(v, 'M%d' % j, 'K1')
            b.add(Op('orr', 'orr\t{d0}.16b, {s0}.16b, {s1}.16b', ['w%d' % j], ['u%d' % j, 'v%d' % j],
                     lat=1, fp=2))
            a = b.add(Op('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', ['A%d' % j], ['A%d' % j, 'w%d' % j],
                         lat=1, fp=2))
            a.redef = 'A%d' % j
            use(a, 'A%d' % j)
        for j in range(NV):
            s = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * j), [], ['A%d' % j, 'O'],
                         lat=1, st=1, ooo=True))
            use(s, 'O')
    if p1:
        # edge i + 1: loads through TW, TK (computed one iteration earlier)
        for j in range(NV):
            for nm, off in (('L', 0), ('M', 1)):
                ld = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % (16 * j + off), ['%s%d' % (nm, j)],
                              ['TW'], lat=3, ld=1))
                if off:
                    ld.fmt = 'ldur\tq{d0n}, [{s0}, #%d]' % (16 * j + off)
                ld.redef = '%s%d' % (nm, j)
                use(ld, 'TW')
        for k in range(2):
            ld = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % (16 * k), ['K%d' % k], ['TK'], lat=3, ld=1))
            ld.redef = 'K%d' % k
            use(ld, 'TK')
        o = b.add(Op('mov', 'mov\t{d0}, {s0}', ['O'], ['ON'], lat=3, alu=1))
        o.redef = 'O'
        use(o, 'ON')
    if p0:
        # edge i + 2: addresses from XN; then XN <- e[i + 3]
        o = b.add(Op('ubfx', 'ubfx\t{d0}, {s0}, #3, #15', ['toff'], ['XN'], lat=3, alu=1))
        use(o, 'XN')
        o = b.add(Op('add', 'add\t{d0}, {s0}, {s1}', ['TW'], ['EXT', 'toff'], lat=3, alu=1))
        o.redef = 'TW'
        o = b.add(Op('ubfiz', 'ubfiz\t{d0}, {s0}, #5, #3', ['tk0'], ['XN'], lat=3, alu=1))
        use(o, 'XN')
        o = b.add(Op('add', 'add\t{d0}, {s0}, {s1}', ['TK'], ['SH', 'tk0'], lat=3, alu=1))
        o.redef = 'TK'
        o = b.add(Op('add', 'add\t{d0}, {s0}, {s1}, lsr #18', ['ON'], ['OUT', 'XN'], lat=3, alu=1))
        o.redef = 'ON'
        use(o, 'XN')
        x = b.add(Op('ldr', 'ldr\t{d0w}, [{s0}]', ['XN'], ['E'], lat=3, ld=1))
        x.redef = 'XN'
        use(x, 'E')
        e = b.add(Op('add', 'add\t{d0}, {s0}, #4', ['E'], ['E'], lat=3, alu=1))
        e.redef = 'E'
    return uses_old


def gen_loop(name, build, fixed, vpool, xpool, pre, comment, seed, nreg='x2'):
    """Software-pipelined loop: build(b, kind) adds the ops of the prologue
    ('pro': loads of the first iteration), body ('body': finish iteration i,
    start i + 1) or epilogue ('epi': finish the last one). The count is in
    nreg (>= 1). pre: lines before the prologue."""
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
    pro = improve(pro[1], 1, rng, SEARCH * len(pro[1]) // 4)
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
    L += ['\tret', '\t.size\t%s, .-%s' % (name, name)]
    return L, body[0]


VREGS = ['v%d' % r for r in list(range(0, 8)) + list(range(16, 32))]


def gen(NV):
    fixed = {'EXT': 'x0', 'E': 'x1', 'OUT': 'x3', 'SH': 'x4', 'XN': 'x5', 'O': 'x6',
             'ON': 'x7', 'TW': 'x8', 'TK': 'x9'}
    k = 0
    for j in range(NV):
        fixed['A%d' % j] = VREGS[k]; k += 1
    for j in range(NV):
        fixed['L%d' % j] = VREGS[k]; k += 1
        fixed['M%d' % j] = VREGS[k]; k += 1
    fixed['K0'] = VREGS[k]; k += 1
    fixed['K1'] = VREGS[k]; k += 1
    # edge 0's addresses; then the scheduled prologue loads edge 0 and
    # computes edge 1's addresses (XN = e[1]), leaving XN = e[2]
    pre = ['\tmovi\t%s.16b, #0' % fixed['A%d' % j] for j in range(NV)]
    pre += ['\tldr\tw5, [x1]', '\tubfx\tx10, x5, #3, #15', '\tubfiz\tx11, x5, #5, #3',
            '\tadd\tx8, x0, x10', '\tadd\tx9, x4, x11', '\tadd\tx7, x3, x5, lsr #18',
            '\tldr\tw5, [x1, #4]', '\tadd\tx1, x1, #8']
    return gen_loop('enc_a55_nv%d' % NV,
                    lambda b, kind: build(b, NV, kind != 'pro', kind != 'epi', kind != 'epi'),
                    fixed, VREGS[k:], ['x%d' % r for r in range(10, 18)], pre, 'edge', NV)


def build_pack(b, kind, copy):
    """pack: 128 bytes (0/1) -> 16 bytes MSB first; L0..L7 loaded, SH the
    per-lane shifts 7..0."""
    uses_old = {}

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)
    if kind != 'pro':
        t = []
        for k in range(8):
            o = b.add(Op('ushl', 'ushl\t{d0}.16b, {s0}.16b, {s1}.16b', ['s%dv' % k], ['L%d' % k, 'SH'],
                         lat=2, fp=2))
            use(o, 'L%d' % k)
            t.append('s%dv' % k)
        lvl = 0
        while len(t) > 1:
            nt = []
            for k in range(0, len(t), 2):
                d = 'p%d_%dv' % (lvl, k)
                b.add(Op('addp', 'addp\t{d0}.16b, {s0}.16b, {s1}.16b', [d], [t[k], t[k + 1]],
                         lat=3, fp=2))
                nt.append(d)
            t, lvl = nt, lvl + 1
        o = b.add(Op('str', 'str\tq{s0n}, [{s1}]', [], [t[0], 'OUT'], lat=1, st=1, ooo=True))
        use(o, 'OUT')
        o = b.add(Op('add', 'add\t{d0}, {s0}, #16', ['OUT'], ['OUT'], lat=3, alu=1))
        o.redef = 'OUT'
        if copy:
            for k in range(8):
                o = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * k), [], ['L%d' % k, 'CP'],
                             lat=1, st=1, ooo=True))
                use(o, 'L%d' % k, 'CP')
            o = b.add(Op('add', 'add\t{d0}, {s0}, #128', ['CP'], ['CP'], lat=3, alu=1))
            o.redef = 'CP'
    if kind != 'epi':
        for k in range(8):
            o = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % (16 * k), ['L%d' % k], ['IN'], lat=3, ld=1))
            o.redef = 'L%d' % k
            use(o, 'IN')
        o = b.add(Op('add', 'add\t{d0}, {s0}, #128', ['IN'], ['IN'], lat=3, alu=1))
        o.redef = 'IN'
    return uses_old


def gen_pack(copy):
    fixed = {'IN': 'x0', 'OUT': 'x2', 'SH': 'v16', 'CP': 'x3'}
    for k in range(8):
        fixed['L%d' % k] = VREGS[k]
    vpool = [v for v in VREGS if v not in fixed.values()]
    name = 'pack_a55_copy' if copy else 'pack_a55'
    pre = ['\tadr\tx9, 3f', '\tldr\tq16, [x9]']
    L, c = gen_loop(name, lambda b, kind: build_pack(b, kind, copy), fixed, vpool,
                    ['x%d' % r for r in range(10, 18)], pre, '128 bytes', 10 + copy, nreg='x1')
    L.insert(-1, '\t.p2align\t4')
    L.insert(-1, '3:\t.byte\t7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0')
    return L, c


def build_unpack(b, kind):
    """unpack: 16 bytes -> 128 bytes (0/1); S loaded, R0..R7 the tbl
    indices {2k x8, 2k+1 x8}, M the bit masks."""
    uses_old = {}

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)
    if kind != 'pro':
        for k in range(8):
            o = b.add(Op('tbl', 'tbl\t{d0}.16b, {{{s0}.16b}}, {s1}.16b', ['a%dv' % k], ['S', 'R%d' % k],
                         lat=4, fp=2))
            use(o, 'S')
            b.add(Op('cmtst', 'cmtst\t{d0}.16b, {s0}.16b, {s1}.16b', ['b%dv' % k], ['a%dv' % k, 'M'],
                     lat=3, fp=2))
            b.add(Op('ushr', 'ushr\t{d0}.16b, {s0}.16b, #7', ['c%dv' % k], ['b%dv' % k], lat=2, fp=1))
            o = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * k), [], ['c%dv' % k, 'OUT'],
                         lat=1, st=1, ooo=True))
            use(o, 'OUT')
        o = b.add(Op('add', 'add\t{d0}, {s0}, #128', ['OUT'], ['OUT'], lat=3, alu=1))
        o.redef = 'OUT'
    if kind != 'epi':
        o = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}]', ['S'], ['IN'], lat=3, ld=1))
        o.redef = 'S'
        use(o, 'IN')
        o = b.add(Op('add', 'add\t{d0}, {s0}, #16', ['IN'], ['IN'], lat=3, alu=1))
        o.redef = 'IN'
    return uses_old


def gen_unpack():
    fixed = {'IN': 'x0', 'OUT': 'x2', 'S': 'v0', 'M': 'v1'}
    for k in range(8):
        fixed['R%d' % k] = 'v%d' % (16 + k)
    vpool = [v for v in VREGS if v not in fixed.values()]
    pre = ['\tadr\tx9, 3f', '\tldr\tq1, [x9]', '\tldr\tq16, [x9, #16]', '\tmovi\tv24.16b, #2',
           '\tadd\tv17.16b, v16.16b, v24.16b', '\tadd\tv18.16b, v17.16b, v24.16b',
           '\tadd\tv19.16b, v18.16b, v24.16b', '\tadd\tv20.16b, v19.16b, v24.16b',
           '\tadd\tv21.16b, v20.16b, v24.16b', '\tadd\tv22.16b, v21.16b, v24.16b',
           '\tadd\tv23.16b, v22.16b, v24.16b']
    L, c = gen_loop('unpack_a55', build_unpack, fixed, vpool, ['x%d' % r for r in range(10, 18)],
                    pre, '128 bytes', 20, nreg='x1')
    L.insert(-1, '\t.p2align\t4')
    L.insert(-1, '3:\t.byte\t128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1')
    L.insert(-1, '\t.byte\t0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1')
    return L, c


def main():
    out = ['// Generated by tools/gen_enc_a55.py; do not edit.',
           '// LDPC encoder circulant accumulation (packed bits) for AArch64, scheduled',
           '// for the Cortex-A55. See the generator for the interface.',
           '#if defined(__aarch64__) && !defined(NR5G_NO_SIMD)',
           '\t.text']
    for NV in (1, 2, 3):
        L, c = gen(NV)
        print('NV=%d %.1f cycles per edge' % (NV, c), file=sys.stderr)
        out += L + ['']
    for copy in (0, 1):
        L, c = gen_pack(copy)
        print('pack%s %.1f cycles per 128 bytes' % (' copy' if copy else '', c), file=sys.stderr)
        out += L + ['']
    L, c = gen_unpack()
    print('unpack %.1f cycles per 128 bytes' % c, file=sys.stderr)
    out += L + ['']
    out.append('#endif')
    out.append('#if defined(__linux__) && defined(__ELF__)')
    out.append('\t.section\t.note.GNU-stack,"",%progbits')
    out.append('#endif')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
