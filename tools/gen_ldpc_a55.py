#!/usr/bin/env python3
"""Generate src/ldpc_dec_a55.S: the LDPC row kernel (fast path, 16 lanes) as
AArch64 assembly scheduled for the Cortex-A55 in-order pipeline.

The arithmetic is exactly that of KN(chunk) in ldpc_kernel.inc with FAST=1,
LAST=0. The loop is software pipelined: one iteration finishes chunk k
(c2v, APP update, stores, pointer step) and starts chunk k+1 (loads, v, |v|,
min1/min2, sign). Instructions are placed by a list scheduler and an
annealer driven by the issue rules measured on a Cortex-A55 (i.MX 95; see
a55sched.HwMachine and docs/design.md). GEN_MODEL=mca schedules with
llvm-mca's rules instead.

  void ldpc_a55_<D>_<G>(int8_t **p, const uint32_t *st, int8_t *cv,
                        const int8_t *ch, int8_t *h, long n, long negz,
                        int8x16_t off, int8x16_t cmax, int8x16_t live);

processes chunks 0..n-1 (n >= 1) and leaves the advanced column pointers in
p[]. negz = -Z; live masks the lanes of chunk n-1 (the last chunk of a row
has lanes past Z). Chunk k+1 is loaded before chunk k is stored, so the
caller must not let one call cover chunks whose windows overlap (Z < 32)
or the last chunk of a row with two chunks.

Usage: tools/gen_ldpc_a55.py 60 > src/ldpc_dec_a55.S   (60 list schedules per block)
       GEN_TARGET=a78 tools/gen_ldpc_a55.py > src/ldpc_dec_a78.S

GEN_TARGET=a78 emits the out-of-order variant ldpc_a78_<D>_<G> (same
interface and arithmetic): column stores are ST1 through an address
register (one ASIMD store-data op on Neoverse-N1-class pipelines against
two for STR Q at a register offset), adjacent c2v stores are paired (STP Q,
as in the A55 kernels), and of the list schedules tried the one with the
fewest llvm-mca -mcpu=cortex-a78 cycles is kept (no annealing: issue order
matters little to an out-of-order core).
"""
import os
import random
import sys

import a55sched
from a55sched import Block, Op, finalize, fmt, improve, pair_stores, schedule, sim_cost, vop

# The kernels to generate: (D, G). 5G NR needs D <= 19 without and D <= 10
# with a degree-1 edge (DVB rows beyond that use the C kernel).
KERNELS = [(d, 0) for d in range(2, 20)] + [(d, 1) for d in range(1, 11)]
MAXD0, MAXD1 = 19, 10
SEARCH = int(os.environ.get("GEN_SEARCH", 300))   # annealing steps per instruction
TARGET = os.environ.get("GEN_TARGET", "a55")
ST1 = TARGET == 'a78'   # a78: column stores as ST1 (off when GPRs run out)
ROUNDS = 2
# The A55 kernels are scheduled with the issue rules measured on silicon
# (a55sched.HwMachine). SPLIT: 16-byte loads done as LDR D + LDR X + INS,
# whose three parts each pair with an ASIMD op where LDR Q blocks two cycles
# ('a': columns, 'c': c2v and channel); chosen per kernel by modelled cycles.
HW = a55sched.HW = TARGET == 'a55' and os.environ.get("GEN_MODEL", "hw") == 'hw'
SPLIT = ''


def load16(b, d, fq, flo, fhi, sq, slo, shi, split, blk, tag, after=(), redef=None):
    """Load 16 bytes into value d; returns the op that defines d."""
    if not split:
        o = b.add(Op('ldr', 'ldr\tq{d0n}, ' + fq, [d], sq, lat=(5 if HW else 4) if sq[-1] == 'xl' else (5 if HW else 3), ld=1))
        o.blk = 2 * blk
        o.after |= set(after)
        o.redef = redef
        return o
    lo = d if redef else 'lo' + tag
    l = b.add(Op('ldr', 'ldr\td{d0n}, ' + flo, [lo], slo, lat=4, ld=1))
    l.after |= set(after)
    l.redef = redef
    h = b.add(Op('ldr', 'ldr\t{d0}, ' + fhi, ['th' + tag], shi, lat=3, ld=1))
    h.after |= set(after) | {len(b.ops) - 2}
    l.blk = h.blk = blk
    o = b.add(Op('ins', 'ins\t{d0}.d[1], {s1}', [d], [lo, 'th' + tag], lat=2, alu=1))
    o.tied = redef is None
    return o


def build_chunk_ops(b, D, G, do_p2, do_p1, keep_mag, W=99, K=0, live_off=0,
                    sp='p', np='q', movback=True):
    """Emit ops finishing chunk k (phase 2) and/or starting chunk k+1 (phase 1).
    Loop-carried values: V<e>, M<e> (|v|, if keep_mag), m1, m2, S.
    Pointers: chunk k is stored through <sp><e>; the first K edges write the
    next pointer to <np><e>, so their next loads need not wait for this
    chunk's stores (movback: copy it back to p<e> at the end); the others
    step p<e> in place. Offsets: stores at [ptr, xs] (16k), loads at
    [ptr, xl] (16(k+1); 0 in the prologue); c2v of chunk k at cv."""
    E = D + G
    uses_old = {}    # loop-carried value -> ops reading the old instance

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)

    def sptr(e):
        return (sp if e < K else 'p') + str(e)

    tail = []        # ops that must follow phase 1 in list order (redefinitions)
    first, last = [], []
    if do_p2:
        m1, m2, S = 'm1', 'm2', 'S'
        o1 = vop(b, 'uqsub', 'o1a', m1, 'off'); use(o1, m1)
        o2 = vop(b, 'uqsub', 'o2a', m2, 'off'); use(o2, m2)
        vop(b, 'smin', 'o1b', 'o1a', 'cmax')
        vop(b, 'smin', 'o2b', 'o2a', 'cmax')
        if not do_p1:   # last chunk of the call: lanes past Z get c2v = 0
            b.add(Op('ldr', 'ldr\tq{d0n}, [sp, #%d]' % live_off, ['live'], [], lat=3, ld=1))
            vop(b, 'and', 'o1m', 'o1b', 'live')
            vop(b, 'and', 'o2m', 'o2b', 'live')
        sS = vop(b, 'sshr', 'sS', S); use(sS, S)
        vop(b, 'eor', 'o1c', 'o1m' if not do_p1 else 'o1b', 'sS')
        vop(b, 'eor', 'o2c', 'o2m' if not do_p1 else 'o2b', 'sS')
        vop(b, 'sub', 'P1', 'o1c', 'sS')
        vop(b, 'sub', 'P2', 'o2c', 'sS')
        if G:   # degree-1 edge: c2v clamped to int8 only (feeds the syndrome alone)
            if not do_p1:
                vop(b, 'and', 'o1u', 'o1a', 'live')
                vop(b, 'and', 'o2u', 'o2a', 'live')
            vop(b, 'eor', 'u1c', 'o1u' if not do_p1 else 'o1a', 'sS')
            vop(b, 'eor', 'u2c', 'o2u' if not do_p1 else 'o2a', 'sS')
            vop(b, 'sub', 'U1', 'u1c', 'sS')
            vop(b, 'sub', 'U2', 'u2c', 'sS')
        for e in range(E):
            first.append(len(b.ops))
            ve = 'V%d' % e
            if keep_mag:
                me = 'M%d' % e
            else:
                me = 'MG%d' % e
                use(vop(b, 'sqabs', me, ve), ve)
            q = vop(b, 'cmeq', 'eq%d' % e, me, m1); use(q, m1)
            if keep_mag:
                use(q, me)
            # bsl: eq ? P2 : P1, result in the eq register
            sel = Op('bsl', 'bsl\t{d0}.16b, {s1}.16b, {s2}.16b', ['sel%d' % e],
                     ['eq%d' % e, 'P2', 'P1'] if e < D else ['eq%d' % e, 'U2', 'U1'])
            sel.tied = True
            b.add(sel)
            sm = vop(b, 'sshr', 'sm%d' % e, ve); use(sm, ve)
            vop(b, 'eor', 'x%d' % e, 'sel%d' % e, 'sm%d' % e)
            vop(b, 'sub', 'cvn%d' % e, 'x%d' % e, 'sm%d' % e)
            an = vop(b, 'sqadd', 'an%d' % e, ve, 'cvn%d' % e); use(an, ve)
            if e < D and ST1:
                ad = b.add(Op('add', 'add\t{d0}, {s0}, {s1}', ['ta%d' % e], [sptr(e), 'xs'],
                              lat=1, alu=1))
                use(ad, sptr(e), 'xs')
                s1 = b.add(Op('st1', 'st1\t{{{s0}.16b}}, [{s1}]', [], ['an%d' % e, 'ta%d' % e],
                              lat=1, st=1, ooo=True))
            if e < D:
                if not ST1:
                    s1 = b.add(Op('str', 'str\tq{s0n}, [{s1}, {s2}]', [], ['an%d' % e, sptr(e), 'xs'],
                                      lat=1, st=1, ooo=True))
                    s1.blk = int(HW)        # columns: most shifts are unaligned
                    use(s1, sptr(e), 'xs')
                s2 = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * e), [], ['cvn%d' % e, 'cv'],
                              lat=1, st=1, ooo=True))
                use(s2, 'cv')
            else:
                s1 = b.add(Op('str', 'str\tq{s0n}, [{s1}, {s2}]', [], ['an%d' % e, 'h', 'xs'],
                              lat=1, st=1, ooo=True))
                use(s1, 'xs')
            last.append(len(b.ops) - 1)
            if e >= W:      # at most W edges in flight (register pressure)
                b.ops[first[e]].after.add(last[e - W])
        # pointer step: p_e -= Z after the chunk where its window reached Z
        w = b.add(Op('ldr', 'ldr\t{d0w}, [{s0}]', ['wst'], ['st'], lat=3, ld=1))
        w.redef = 'wst'
        use(w, 'st')
        w = b.add(Op('add', 'add\t{d0}, {s0}, #4', ['st'], ['st'], lat=3, alu=1))
        w.redef = 'st'
        for e in range(D):
            u = b.add(Op('ubfx', 'ubfx\t{d0}, {s0}, #%d, #1' % e, ['t%d' % e], ['wst'], lat=3, alu=1))
            if ST1:     # not before the edge's store: frees GPR temporaries
                u.after.add(last[e])
            dst = (np if (e < K and (do_p1 or sp != 'p')) else 'p') + str(e)
            m = b.add(Op('smaddl', 'smaddl\t{d0}, {s0w}, {s1w}, {s2}', [dst], ['t%d' % e, 'negz', sptr(e)],
                         lat=3, mac=1) if HW else   # MADD X holds the multiplier for two cycles
                      Op('madd', 'madd\t{d0}, {s0}, {s1}, {s2}', [dst], ['t%d' % e, 'negz', sptr(e)],
                         lat=4, mac=1))
            m.redef = dst
            if e < K and do_p1 and movback and dst != 'p%d' % e:
                m = Op('mov', 'mov\t{d0}, {s0}', ['p%d' % e], [dst], lat=3, alu=1)
                m.redef = 'p%d' % e
                tail.append(m)
        x = b.add(Op('add', 'add\t{d0}, {s0}, #16', ['xs'], ['xs'], lat=3, alu=1)); x.redef = 'xs'
    np2 = len(b.ops)
    if do_p1:
        coff = 16 * D if do_p2 else 0
        acc_m1 = acc_m2 = acc_S = None
        fm1, fm2, fS = 'm1', 'm2', 'S'
        for e in range(E):
            ve, me = 'V%d' % e, ('M%d' % e if keep_mag else 'mg%d' % e)
            if e < D:
                pe = (np if (e < K and do_p2) else 'p') + str(e)
                aft = [first[e]] if do_p2 else []   # not before this chunk's edge e is under way
                co = coff + 16 * e
                load16(b, 'a%d' % e, '[{s0}, {s1}]', '[{s0}, {s1}]', '[{s0}, {s1}]', [pe, 'xl'],
                       [pe, 'xl'], [pe, 'xm'], 'a' in SPLIT, int(HW), 'a%d' % e, aft)
                load16(b, 'c%d' % e, '[{s0}, #%d]' % co, '[{s0}, #%d]' % co, '[{s0}, #%d]' % (co + 8),
                       ['cv'], ['cv'], ['cv'], 'c' in SPLIT, 0, 'c%d' % e, aft)
                o = vop(b, 'sqsub', ve, 'a%d' % e, 'c%d' % e)
            else:
                o = load16(b, ve, '[{s0}, {s1}]', '[{s0}, {s1}]', '[{s0}, {s1}]', ['ch', 'xl'],
                           ['ch', 'xl'], ['ch', 'xm'], 'c' in SPLIT, 0, 'h', (), ve)
            if e < D:
                o.redef = ve
            o = vop(b, 'sqabs', me, ve)
            if keep_mag:
                o.redef = me
            lst = e == E - 1
            if e == 0:
                acc_m1, acc_S = me, ve
            elif e == 1:
                o = vop(b, 'smax', fm2 if lst else 'm2_1', acc_m1, me)
                if lst: o.redef = fm2
                acc_m2 = fm2 if lst else 'm2_1'
                o = vop(b, 'smin', fm1 if lst else 'm1_1', acc_m1, me)
                if lst: o.redef = fm1
                acc_m1 = fm1 if lst else 'm1_1'
                o = vop(b, 'eor', fS if lst else 'S_1', acc_S, ve)
                if lst: o.redef = fS
                acc_S = fS if lst else 'S_1'
            else:
                vop(b, 'smax', 'mx_%d' % e, acc_m1, me)
                o = vop(b, 'smin', fm2 if lst else 'm2_%d' % e, acc_m2, 'mx_%d' % e)
                if lst: o.redef = fm2
                acc_m2 = fm2 if lst else 'm2_%d' % e
                o = vop(b, 'smin', fm1 if lst else 'm1_%d' % e, acc_m1, me)
                if lst: o.redef = fm1
                acc_m1 = fm1 if lst else 'm1_%d' % e
                o = vop(b, 'eor', fS if lst else 'S_%d' % e, acc_S, ve)
                if lst: o.redef = fS
                acc_S = fS if lst else 'S_%d' % e
        if E == 1:   # single edge: m2 stays 127 (never generated; D >= 2 or G)
            raise ValueError
        if do_p2:
            x = Op('add', 'add\t{d0}, {s0}, #16', ['xl'], ['xl'], lat=3, alu=1); x.redef = 'xl'
            tail.append(x)
            if SPLIT:
                x = Op('add', 'add\t{d0}, {s0}, #16', ['xm'], ['xm'], lat=1, alu=1); x.redef = 'xm'
                tail.append(x)
    for o in b.ops[np2:]:
        o.p1 = do_p2      # next-chunk work: must not starve the current chunk of registers
    if do_p2:
        x = Op('add', 'add\t{d0}, {s0}, #%d' % (16 * D), ['cv'], ['cv'], lat=3, alu=1); x.redef = 'cv'
        tail.append(x)
    for o in tail:
        o.p1 = do_p2
        b.add(o)
    return uses_old


def mca_cost(lines, loop):
    """llvm-mca -mcpu=cortex-a78 cycles of a body (per iteration when loop;
    the loop branch is in the body) or of straight-line code."""
    import re
    import subprocess
    body = pair_stores(lines) if loop else lines
    txt = 'Lloop:\n' + '\n'.join(x.replace('\t1b', '\tLloop') for x in body) + '\n'
    it = 100 if loop else 1
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a78', '-iterations=%d' % it],
                       input=txt, capture_output=True, text=True)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    return int(m.group(1)) / it if m else 1e9


def gen_kernel(D, G, tries):
    global ST1
    if TARGET == 'a78':
        try:
            return gen_kernel_a(D, G, tries)
        except RuntimeError:
            ST1 = False
    return gen_kernel_a(D, G, tries)


def gen_kernel_a(D, G, tries):
    global SPLIT
    best = None
    for keep_mag in (True, False):
        for split in ('', 'c', 'a', 'ac') if HW else ('',):
            SPLIT = split
            try:
                r = gen_kernel_1(D, G, tries, keep_mag, False)
            except RuntimeError:
                continue
            if best is None or r[1] < best[1]:
                best = r + (keep_mag, split)
    if best is None:
        raise RuntimeError('schedule failed D=%d G=%d' % (D, G))
    SPLIT = best[3]
    return gen_kernel_1(D, G, tries, best[2], SEARCH > 0 and TARGET != 'a78')


def gen_kernel_1(D, G, tries, keep_mag, anneal):
    """One kernel; keep_mag: hold |v| of every edge across the chunk."""
    E = D + G
    if 5 + E * (2 if keep_mag else 1) > 26:
        raise RuntimeError
    # physical register plan
    fixed = {'off': 'v0', 'cmax': 'v1'}
    nv = 2
    for x in ('m1', 'm2', 'S'):
        fixed[x] = 'v%d' % nv
        nv += 1
    for e in range(E):
        fixed['V%d' % e] = 'v%d' % nv
        nv += 1
        if keep_mag:
            fixed['M%d' % e] = 'v%d' % nv
            nv += 1
    vpool = ['v%d' % r for r in range(nv, 32)]
    gp = ['x0', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6'] + ['x%d' % r for r in range(7, 18)] + \
         ['x%d' % r for r in range(19, 29)] + ['x30']
    fixed.update({'st': 'x1', 'cv': 'x2', 'n': 'x5', 'negz': 'x6', 'nzcv': 'nzcv'})
    args = ['x0', 'x1', 'x2', 'x5', 'x6']
    if G:
        fixed.update({'ch': 'x3', 'h': 'x4'})
        args += ['x3', 'x4']
    free = [r for r in gp if r not in args]
    fixed['xs'] = free.pop(0)
    fixed['xl'] = free.pop(0)
    if SPLIT:
        fixed['xm'] = free.pop(0)       # xl + 8
    fixed['wst'] = free.pop(0)
    if HW:      # x0 (reloaded at the end) and x29 are free after the pointer loads
        free += ['x29', 'x0']
    for e in range(D):
        fixed['p%d' % e] = free.pop(0)
    K = 0 if TARGET == 'a78' else max(0, min(D, len(free) - 3))
    for e in range(K):
        fixed['q%d' % e] = free.pop(0)
    xpool = free[:4]
    if len(xpool) < 2:
        raise ValueError('out of GPRs')
    used_x = set(v for v in fixed.values() if v[0] == 'x') | set(xpool)
    csx = sorted([r for r in used_x if r in ['x%d' % i for i in range(19, 31)]],
                 key=lambda r: int(r[1:]))
    csx_pairs = [csx[i:i + 2] for i in range(0, len(csx), 2)]
    live_off = 16 * len(csx_pairs) + 64
    save0 = 'x0' in used_x      # x0 lent out: saved after the live mask
    frame = live_off + 16 + 16 * save0
    def block(kind, W=99):
        b = Block()
        a = dict(W=W, K=K, live_off=live_off)
        if kind == 'pro':
            u = build_chunk_ops(b, D, G, False, True, keep_mag, **a)
        elif kind == 'body':
            u = build_chunk_ops(b, D, G, True, True, keep_mag, sp='p', np='q', movback=True, **a)
        else:
            u = build_chunk_ops(b, D, G, True, False, keep_mag, sp='p', np='p', **a)
        if kind == 'body':     # loop control
            b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['n', 'nzcv'], ['n'], lat=3, alu=1))
            br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
            br.after = set(range(len(b.ops) - 1))
            b.ops[-1].p1 = b.ops[-2].p1 = True
        finalize(b, u)
        return b

    rng = random.Random(D * 100 + G)
    blocks = {}

    def sched_best(kind, n, steady=False):
        best = None
        for k in range(n):
            W = (99, 6, 4, 3, 2)[k % 5]
            if (kind, W) not in blocks:
                blocks[kind, W] = block(kind, W)
            b = blocks[kind, W]
            r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if k < 40 else 3.0,
                         res=(2, 3, 4, 6)[k // 5 % 4], fpfirst=k // 20 % 2 == 0,
                         slack=a55sched.SLACK)
            if r is None:
                continue
            out, m = r
            if TARGET == 'a78':
                cost = mca_cost([fmt(o, reg) for o, reg, _ in out], kind == 'body')
            else:
                cost = steady_cost(out) if steady else m.t
            if best is None or cost < best[0]:
                best = (cost, out)
        if best is None:
            raise RuntimeError('schedule failed D=%d G=%d' % (D, G))
        return best

    def steady_cost(out):
        return sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                         for o, reg, _ in out], 3)

    nside = max(20, tries // 4)
    pro = sched_best('pro', nside)
    body = sched_best('body', tries, steady=True)
    epi = sched_best('epi', nside)
    if anneal:
        for _ in range(ROUNDS):     # reheat from the best order found so far
            body = improve(body[1], 3, rng, SEARCH * len(body[1]))
        pro = improve(pro[1], 1, rng, SEARCH * len(pro[1]) // 4)
        epi = improve(epi[1], 1, rng, SEARCH * len(epi[1]) // 4)
    bc = body[0]
    name = 'ldpc_%s_%d_%d' % (TARGET, D, G)
    L = []
    L.append('\t.p2align\t4')
    L.append('\t.globl\t%s' % name)
    L.append('\t.hidden\t%s' % name)
    L.append('\t.type\t%s, %%function' % name)
    L.append('%s:\t// %.1f cycles per chunk (model%s)' % (name, bc, ', llvm-mca cortex-a78' if TARGET == 'a78' else ''))
    L.append('\tsub\tsp, sp, #%d' % frame)
    L.append('\tstp\td8, d9, [sp]')
    L.append('\tstp\td10, d11, [sp, #16]')
    L.append('\tstp\td12, d13, [sp, #32]')
    L.append('\tstp\td14, d15, [sp, #48]')
    L.append('\tstr\tq2, [sp, #%d]' % live_off)
    for k, pr in enumerate(csx_pairs):
        if len(pr) == 2:
            L.append('\tstp\t%s, %s, [sp, #%d]' % (pr[0], pr[1], 64 + 16 * k))
        else:
            L.append('\tstr\t%s, [sp, #%d]' % (pr[0], 64 + 16 * k))
    L.append('\tmov\t%s, xzr' % fixed['xs'])
    L.append('\tmov\t%s, xzr' % fixed['xl'])
    for e in range(0, D, 2):
        if e + 1 < D:
            L.append('\tldp\t%s, %s, [x0, #%d]' % (fixed['p%d' % e], fixed['p%d' % (e + 1)], 8 * e))
        else:
            L.append('\tldr\t%s, [x0, #%d]' % (fixed['p%d' % e], 8 * e))
    if SPLIT:
        L.append('\tmov\t%s, #8' % fixed['xm'])
    if save0:
        L.append('\tstr\tx0, [sp, #%d]' % (live_off + 16))
    emit = lambda out: [L.append(fmt(o, reg)) for o, reg, _ in out]
    emit(pro[1])
    L.append('\tmov\t%s, #16' % fixed['xl'])
    if SPLIT:
        L.append('\tmov\t%s, #24' % fixed['xm'])
    L.append('\tsubs\tx5, x5, #1')
    L.append('\tb.eq\t2f')
    L.append('1:')
    if HW:      # STP Q costs as much as two STR Q, which can pair with loads
        emit(body[1])
    else:
        L.extend(pair_stores([fmt(o, reg) for o, reg, _ in body[1]]))
    L.append('2:')
    emit(epi[1])
    if save0:
        L.append('\tldr\tx0, [sp, #%d]' % (live_off + 16))
    for e in range(D):
        L.append('\tadd\t%s, %s, %s' % (fixed['p%d' % e], fixed['p%d' % e], fixed['xs']))
    for e in range(0, D, 2):
        if e + 1 < D:
            L.append('\tstp\t%s, %s, [x0, #%d]' % (fixed['p%d' % e], fixed['p%d' % (e + 1)], 8 * e))
        else:
            L.append('\tstr\t%s, [x0, #%d]' % (fixed['p%d' % e], 8 * e))
    for k, pr in enumerate(csx_pairs):
        if len(pr) == 2:
            L.append('\tldp\t%s, %s, [sp, #%d]' % (pr[0], pr[1], 64 + 16 * k))
        else:
            L.append('\tldr\t%s, [sp, #%d]' % (pr[0], 64 + 16 * k))
    L.append('\tldp\td8, d9, [sp]')
    L.append('\tldp\td10, d11, [sp, #16]')
    L.append('\tldp\td12, d13, [sp, #32]')
    L.append('\tldp\td14, d15, [sp, #48]')
    L.append('\tadd\tsp, sp, #%d' % frame)
    L.append('\tret')
    L.append('\t.size\t%s, .-%s' % (name, name))
    return L, bc


def main():
    global KERNELS
    tries = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    if len(sys.argv) > 2:
        KERNELS = [tuple(map(int, k.split(','))) for k in sys.argv[2:]]
    out = ['// Generated by tools/gen_ldpc_a55.py%s; do not edit.' % (' (GEN_TARGET=a78)' if TARGET == 'a78' else ''),
           '// LDPC row kernels (16 lanes, rows without repeated columns) for AArch64,',
           '// scheduled for the Cortex-%s. See the generator for the interface.' % TARGET.upper(),
           '#if defined(__aarch64__) && !defined(NR5G_NO_SIMD)',
           '\t.text']
    import multiprocessing
    with multiprocessing.Pool(int(os.environ.get('GEN_JOBS', 0)) or None) as pool:
        res = pool.starmap(gen_kernel, [(D, G, tries) for D, G in KERNELS])
    for (D, G), (L, bc) in zip(KERNELS, res):
        print('D=%d G=%d %.1f cycles per chunk' % (D, G, bc), file=sys.stderr)
        out += L + ['']
    out.append('#endif')
    out.append('#if defined(__linux__) && defined(__ELF__)')
    out.append('\t.section\t.note.GNU-stack,"",%progbits')
    out.append('#endif')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
