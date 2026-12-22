#!/usr/bin/env python3
"""Generate src/ldpc_dec_a55.S: the LDPC row kernel (fast path, 16 lanes) as
AArch64 assembly scheduled for the Cortex-A55 in-order pipeline.

The arithmetic is exactly that of KN(chunk) in ldpc_kernel.inc with FAST=1,
LAST=0. The loop is software pipelined: one iteration finishes chunk k
(c2v, APP update, stores, pointer step) and starts chunk k+1 (loads, v, |v|,
min1/min2, sign). Instructions are placed by a list scheduler driven by a
model of the A55 issue rules as llvm-mca implements them: two instructions
per cycle in order, a 128-bit ASIMD op takes both FP pipes for a cycle, one
load and one store per cycle, and register writes retire in program order
(a short-latency op cannot issue until it would write back no earlier than
the op before it).

  void ldpc_a55_<D>_<G>(int8_t **p, const uint32_t *st, int8_t *cv,
                        const int8_t *ch, int8_t *h, long n, long negz,
                        int8x16_t off, int8x16_t cmax, int8x16_t live);

processes chunks 0..n-1 (n >= 1) and leaves the advanced column pointers in
p[]. negz = -Z; live masks the lanes of chunk n-1 (the last chunk of a row
has lanes past Z). Chunk k+1 is loaded before chunk k is stored, so the
caller must not let one call cover chunks whose windows overlap (Z < 32)
or the last chunk of a row with two chunks.

Usage: tools/gen_ldpc_a55.py > src/ldpc_dec_a55.S
"""
import os
import random
import sys

# mnemonic -> latency, FP pipes (2: q-form op, both pipes; 1: one pipe)
VEC = {'sqsub': (3, 2), 'sqadd': (3, 2), 'uqsub': (3, 2), 'sqabs': (4, 2), 'smin': (2, 2),
       'smax': (2, 2), 'eor': (1, 2), 'sub': (2, 2), 'cmeq': (2, 2), 'bsl': (4, 2),
       'sshr': (2, 1), 'mov': (1, 2), 'and': (1, 2)}

# The kernels to generate: (D, G). 5G NR needs D <= 19 without and D <= 10
# with a degree-1 edge (DVB rows beyond that use the C kernel).
KERNELS = [(d, 0) for d in range(2, 20)] + [(d, 1) for d in range(1, 11)]
MAXD0, MAXD1 = 19, 10
DEBUG = False
LOOPPRIO = True
SLACK = 0
SEARCH = int(os.environ.get("GEN_SEARCH", 300))   # annealing steps per instruction


class Op:
    def __init__(s, mn, fmt, dst, src, lat=None, fp=0, ld=0, st=0, alu=0, mac=0, br=0, ooo=False):
        s.mn, s.fmt, s.dst, s.src = mn, fmt, dst, src
        if mn in VEC and lat is None:
            lat, fp = VEC[mn]
        s.lat, s.fp, s.ld, s.st, s.alu, s.mac, s.br, s.ooo = lat, fp, ld, st, alu, mac, br, ooo
        s.after = set()          # extra ordering (anti) dependencies: op indices
        s.prio = 0


class Block:
    """A DAG of ops over virtual values. Values are names; a value bound in
    `fixed` lives in that physical register (loop-carried state, pointers)."""

    def __init__(s):
        s.ops = []

    def add(s, op):
        s.ops.append(op)
        return op


def vop(b, mn, d, *srcs):
    """q-form vector op, d = srcs[0] for bsl (destructive)."""
    n = len(srcs)
    if mn == 'sshr':
        fmt = 'sshr\t{d0}.16b, {s0}.16b, #7'
    elif mn == 'sqabs':
        fmt = 'sqabs\t{d0}.16b, {s0}.16b'
    elif mn == 'bsl':
        fmt = 'bsl\t{d0}.16b, {s1}.16b, {s2}.16b'
    else:
        fmt = mn + '\t{d0}.16b, {s0}.16b, {s1}.16b'
    return b.add(Op(mn, fmt, [d], list(srcs)))


def build_chunk_ops(b, D, G, do_p2, do_p1, keep_mag, W=99, K=0, live_off=0):
    """Emit ops finishing chunk k (phase 2) and/or starting chunk k+1 (phase 1).
    Loop-carried values: V<e>, M<e> (|v|, if keep_mag), m1, m2, S. The first K
    edges compute their next pointer into q<e>, so their next loads need not
    wait for this chunk's stores; the others step p<e> in place.
    Offsets: stores at [p, xs] (16k), loads at [p, xl] (16(k+1); 0 in the
    prologue); c2v of chunk k at cv."""
    E = D + G
    uses_old = {}    # loop-carried value -> ops reading the old instance

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)

    tail = []        # ops that must follow phase 1 in list order (redefinitions)
    if do_p2:
        o1 = vop(b, 'uqsub', 'o1a', 'm1', 'off'); use(o1, 'm1')
        o2 = vop(b, 'uqsub', 'o2a', 'm2', 'off'); use(o2, 'm2')
        vop(b, 'smin', 'o1b', 'o1a', 'cmax')
        vop(b, 'smin', 'o2b', 'o2a', 'cmax')
        if not do_p1:   # last chunk of the call: lanes past Z get c2v = 0
            b.add(Op('ldr', 'ldr\tq{d0n}, [sp, #%d]' % live_off, ['live'], [], lat=3, ld=1))
            vop(b, 'and', 'o1m', 'o1b', 'live')
            vop(b, 'and', 'o2m', 'o2b', 'live')
        sS = vop(b, 'sshr', 'sS', 'S'); use(sS, 'S')
        vop(b, 'eor', 'o1c', 'o1m' if not do_p1 else 'o1b', 'sS')
        vop(b, 'eor', 'o2c', 'o2m' if not do_p1 else 'o2b', 'sS')
        vop(b, 'sub', 'P1', 'o1c', 'sS')
        vop(b, 'sub', 'P2', 'o2c', 'sS')
        first, last = [], []
        for e in range(E):
            first.append(len(b.ops))
            ve = 'V%d' % e
            if keep_mag:
                me = 'M%d' % e
            else:
                me = 'MG%d' % e
                use(vop(b, 'sqabs', me, ve), ve)
            q = vop(b, 'cmeq', 'eq%d' % e, me, 'm1'); use(q, 'm1')
            if keep_mag:
                use(q, me)
            # bsl: eq ? P2 : P1, result in the eq register
            sel = Op('bsl', 'bsl\t{d0}.16b, {s1}.16b, {s2}.16b', ['sel%d' % e], ['eq%d' % e, 'P2', 'P1'])
            sel.tied = True
            b.add(sel)
            sm = vop(b, 'sshr', 'sm%d' % e, ve); use(sm, ve)
            vop(b, 'eor', 'x%d' % e, 'sel%d' % e, 'sm%d' % e)
            vop(b, 'sub', 'cvn%d' % e, 'x%d' % e, 'sm%d' % e)
            an = vop(b, 'sqadd', 'an%d' % e, ve, 'cvn%d' % e); use(an, ve)
            if e < D:
                s1 = b.add(Op('str', 'str\tq{s0n}, [{s1}, {s2}]', [], ['an%d' % e, 'p%d' % e, 'xs'],
                              lat=1, st=1, ooo=True))
                use(s1, 'p%d' % e, 'xs')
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
        use(w, 'st')
        w = b.add(Op('add', 'add\t{d0}, {s0}, #4', ['st'], ['st'], lat=3, alu=1))
        w.redef = 'st'
        for e in range(D):
            b.add(Op('ubfx', 'ubfx\t{d0}, {s0}, #%d, #1' % e, ['t%d' % e], ['wst'], lat=3, alu=1))
            if e < K and do_p1:
                b.add(Op('madd', 'madd\t{d0}, {s0}, {s1}, {s2}', ['q%d' % e], ['t%d' % e, 'negz', 'p%d' % e],
                         lat=4, mac=1))
                m = Op('mov', 'mov\t{d0}, {s0}', ['p%d' % e], ['q%d' % e], lat=3, alu=1)
                m.redef = 'p%d' % e
                tail.append(m)
            else:
                m = b.add(Op('madd', 'madd\t{d0}, {s0}, {s1}, {s2}', ['p%d' % e],
                             ['t%d' % e, 'negz', 'p%d' % e], lat=4, mac=1))
                m.redef = 'p%d' % e
        x = b.add(Op('add', 'add\t{d0}, {s0}, #16', ['xs'], ['xs'], lat=3, alu=1)); x.redef = 'xs'
    np2 = len(b.ops)
    if do_p1:
        coff = 16 * D if do_p2 else 0
        acc_m1 = acc_m2 = acc_S = None
        for e in range(E):
            ve, me = 'V%d' % e, ('M%d' % e if keep_mag else 'mg%d' % e)
            if e < D:
                pe = 'q%d' % e if (e < K and do_p2) else 'p%d' % e
                la = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, {s1}]', ['a%d' % e], [pe, 'xl'], lat=4, ld=1))
                lc = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % (coff + 16 * e), ['c%d' % e], ['cv'],
                              lat=3, ld=1))
                if do_p2:   # not before this chunk's edge e is under way
                    la.after.add(first[e])
                    lc.after.add(first[e])
                o = vop(b, 'sqsub', ve, 'a%d' % e, 'c%d' % e)
            else:
                o = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, {s1}]', [ve], ['ch', 'xl'], lat=4, ld=1))
            o.redef = ve
            o = vop(b, 'sqabs', me, ve)
            if keep_mag:
                o.redef = me
            last = e == E - 1
            if e == 0:
                acc_m1, acc_S = me, ve
            elif e == 1:
                o = vop(b, 'smax', 'm2' if last else 'm2_1', acc_m1, me)
                if last: o.redef = 'm2'
                acc_m2 = 'm2' if last else 'm2_1'
                o = vop(b, 'smin', 'm1' if last else 'm1_1', acc_m1, me)
                if last: o.redef = 'm1'
                acc_m1 = 'm1' if last else 'm1_1'
                o = vop(b, 'eor', 'S' if last else 'S_1', acc_S, ve)
                if last: o.redef = 'S'
                acc_S = 'S' if last else 'S_1'
            else:
                vop(b, 'smax', 'mx_%d' % e, acc_m1, me)
                o = vop(b, 'smin', 'm2' if last else 'm2_%d' % e, acc_m2, 'mx_%d' % e)
                if last: o.redef = 'm2'
                acc_m2 = 'm2' if last else 'm2_%d' % e
                o = vop(b, 'smin', 'm1' if last else 'm1_%d' % e, acc_m1, me)
                if last: o.redef = 'm1'
                acc_m1 = 'm1' if last else 'm1_%d' % e
                o = vop(b, 'eor', 'S' if last else 'S_%d' % e, acc_S, ve)
                if last: o.redef = 'S'
                acc_S = 'S' if last else 'S_%d' % e
        if E == 1:   # single edge: m2 stays 127 (never generated; D >= 2 or G)
            raise ValueError
        if do_p2:
            x = Op('add', 'add\t{d0}, {s0}, #16', ['xl'], ['xl'], lat=3, alu=1); x.redef = 'xl'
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


def finalize(b, uses_old):
    """Turn values into a dependency graph. A redefinition of a loop-carried
    or pointer value must follow every read of the old instance."""
    idx = {id(o): i for i, o in enumerate(b.ops)}
    defs = {}
    for i, o in enumerate(b.ops):
        o.preds = set(o.after)
        for v in o.src:
            if v in defs:
                o.preds.add(defs[v])
        if getattr(o, 'redef', None):
            for u in uses_old.get(o.redef, []):
                j = idx[id(u)]
                if j != i:
                    o.preds.add(j)
            # also every in-block reader of the previous in-block def
        for v in o.dst:
            defs[v] = i
    # in-block reads of a value redefined later in the block (pointer steps)
    for i, o in enumerate(b.ops):
        rd = getattr(o, 'redef', None)
        if not rd:
            continue
        for j, u in enumerate(b.ops):
            if j < i and rd in u.src and j not in o.preds and j != i:
                # u reads the old instance if its producer is not o
                o.preds.add(j)
    for i, o in enumerate(b.ops):
        o.succs = set()
    for i, o in enumerate(b.ops):
        for p in o.preds:
            b.ops[p].succs.add(i)
    # priority: latency-weighted height; a loop-carried value also feeds
    # the next iteration's readers, about II cycles later
    ii = 0.5 * (sum(1 for o in b.ops if o.fp == 2) + sum(1 for o in b.ops if o.fp == 1) // 2)
    idx = {id(o): i for i, o in enumerate(b.ops)}
    for o in b.ops:
        o.prio = 0
    for _ in range(3):
        for i in reversed(range(len(b.ops))):
            o = b.ops[i]
            h = max([b.ops[s].prio for s in o.succs], default=0)
            rd = getattr(o, 'redef', None)
            if rd and LOOPPRIO:
                h = max([h] + [b.ops[idx[id(u)]].prio - ii for u in uses_old.get(rd, [])])
            o.prio = o.lat + h


class Machine:
    def __init__(s):
        s.t = 0
        s.n = 0              # issued this cycle
        s.fp = [0, 0]
        s.ld = s.st = s.mac = s.br = 0
        s.alu = [0, 0]
        s.lastwb = 0
        s.qt = s.fpt = s.ldt = -1
        s.ready = {}         # physical reg -> cycle

    def earliest(s, o, srcregs):
        t = s.t
        n = s.n
        while True:
            ok = n < 2
            ok = ok and all(s.ready.get(r, 0) <= t for r in srcregs)
            # q-form op: one FP pipe for two cycles, one such op per cycle
            # and no ASIMD op may precede it in its issue cycle
            ok = ok and not (o.fp == 2 and (s.fpt == t or (s.fp[0] > t and s.fp[1] > t)))
            ok = ok and not (o.fp == 1 and s.fp[0] > t and s.fp[1] > t)
            ok = ok and not (o.fp and s.ldt == t)     # nor after any other op
            ok = ok and not (o.ld and s.ld > t) and not (o.st and s.st > t)
            ok = ok and not (o.mac and s.mac > t) and not (o.br and s.br > t)
            ok = ok and not (o.alu and s.alu[0] > t and s.alu[1] > t)
            ok = ok and (o.ooo or t + o.lat >= s.lastwb)
            if ok:
                return t
            t += 1
            n = 0

    def issue(s, o, t, srcregs, dstregs):
        if t > s.t:
            s.t, s.n = t, 0
        s.n += 1
        if o.fp:
            s.fp[0 if s.fp[0] <= t else 1] = t + o.fp
        if o.fp == 2:
            s.qt = t
        if o.fp:
            s.fpt = t
        if o.ld:
            s.ld = t + 1
        if not o.fp:
            s.ldt = t
        if o.st:
            s.st = t + 1
        if o.mac:
            s.mac = t + 1
        if o.br:
            s.br = t + 1
        if o.alu:
            s.alu[0 if s.alu[0] <= t else 1] = t + 1
        for r in dstregs:
            s.ready[r] = t + o.lat
        if not o.ooo:
            s.lastwb = t + o.lat


def schedule(b, fixed, vpool, xpool, rng, mach=None, jitter=0.0, res=3, fpfirst=True, slack=0):
    """List-schedule block b. fixed: value -> phys reg. Returns (order of
    (op, regs-map snapshot)) or None if registers ran out."""
    mach = mach or Machine()
    n = len(b.ops)
    npred = [len(o.preds) for o in b.ops]
    cands = {i for i in range(n) if npred[i] == 0}
    # remaining readers per value (for freeing registers)
    readers = {}
    for i, o in enumerate(b.ops):
        for v in o.src:
            readers.setdefault(v, set()).add(i)
    reg = dict(fixed)
    freev, freex = list(vpool), list(xpool)
    out = []
    noise = [rng.random() * jitter for _ in range(n)]
    left_p2 = sum(1 for o in b.ops if not getattr(o, 'p1', False))
    while cands:
        best = None
        evals = []
        for i in cands:
            o = b.ops[i]
            need_v = sum(1 for v in o.dst if v not in fixed and not getattr(o, 'tied', False)
                         and (v[0] not in 'tw'))
            need_x = sum(1 for v in o.dst if v not in fixed and v[0] in 't')
            if need_v > len(freev) + sum(1 for v in o.src if v not in fixed and readers.get(v) == {i}
                                         and v in reg and reg[v].startswith('v')):
                continue
            if need_x > len(freex):
                continue
            if getattr(o, 'p1', False) and need_v and len(freev) - need_v < res and left_p2:
                continue
            srcregs = [reg[v] for v in o.src if v in reg]
            t = mach.earliest(o, srcregs)
            # an ASIMD op can only lead a cycle: give it the first slot
            lead = 0 if (o.fp or not fpfirst or t > mach.t or mach.n) else 1
            evals.append((t, lead, -(o.prio + noise[i]), i, srcregs))
        if evals:
            # highest priority among the ops that can issue within `slack`
            # cycles of the earliest one
            tmin = min(e[0] for e in evals)
            k = min((e[1], e[2], e[0]) + e[3:] for e in evals if e[0] <= tmin + slack)
            best = (None, k[3], k[2], k[4])
        if best is None:
            if DEBUG:
                print('deadlock: free v', freev, 'x', freex, file=sys.stderr)
                for i in cands:
                    o = b.ops[i]
                    print('  cand', o.mn, o.dst, o.src, file=sys.stderr)
            return None
        _, i, t, srcregs = best
        o = b.ops[i]
        cands.discard(i)
        if not getattr(o, 'p1', False):
            left_p2 -= 1
        # free registers of values whose last reader this is
        dying = []
        for v in o.src:
            r = readers.get(v)
            if r is not None:
                r.discard(i)
                if not r and v not in fixed and v in reg:
                    dying.append(v)
        for v in set(dying):
            (freev if reg[v].startswith('v') else freex).append(reg[v])
        dstregs = []
        for v in o.dst:
            if v in fixed:
                r = fixed[v]
            elif getattr(o, 'tied', False):
                r = reg[o.src[0]]
                if r in freev:
                    freev.remove(r)
            elif v[0] == 't':
                r = freex.pop(0)
            else:
                # prefer the register just freed by a source (keeps pressure low)
                r = freev.pop(0)
            reg[v] = r
            dstregs.append(r)
        mach.issue(o, t, srcregs, dstregs)
        out.append((o, dict(reg), t))
        for s_ in o.succs:
            npred[s_] -= 1
            if npred[s_] == 0:
                cands.add(s_)
        # values with no readers at all die immediately
        for v in o.dst:
            if v not in fixed and not readers.get(v) and v in reg:
                (freev if reg[v].startswith('v') else freex).append(reg[v])
    return out, mach


def fmt(o, reg):
    d = {}
    for k, v in enumerate(o.dst):
        r = reg[v]
        d['d%d' % k] = r
        d['d%dn' % k] = r[1:]
        d['d%dw' % k] = 'w' + r[1:]
    for k, v in enumerate(o.src):
        r = reg[v]
        d['s%d' % k] = r
        d['s%dn' % k] = r[1:]
    return '\t' + o.fmt.format(**d)


def sim_cost(ins, iters):
    """Cycles per pass of the instruction list (op, srcregs, dstregs), run
    `iters` times back to back; the last pass is measured."""
    m = Machine()
    start = 0
    for it in range(iters):
        if it == iters - 1:
            start = m.t
        for o, sr, dr in ins:
            m.issue(o, m.earliest(o, sr), sr, dr)
    return m.t - start


def fast_cost(ins, iters, nreg):
    """sim_cost on packed instructions (same model as Machine)."""
    ready = [0] * nreg
    t = n = 0
    fp0 = fp1 = ld = st = mac = br = alu0 = alu1 = 0
    qt = fpt = nft = -1
    lastwb = 0
    start = 0
    for it in range(iters):
        if it == iters - 1:
            start = t
        for lat, fp, isld, isst, isalu, ismac, isbr, ooo, src, dst in ins:
            while True:
                if n < 2 and all(ready[r] <= t for r in src):
                    ok = True
                    if fp:
                        if nft == t or (fp0 > t and fp1 > t) or (fp == 2 and fpt == t):
                            ok = False
                    elif (isld and ld > t) or (isst and st > t) or (ismac and mac > t) or \
                            (isbr and br > t) or (isalu and alu0 > t and alu1 > t):
                        ok = False
                    if ok and (ooo or t + lat >= lastwb):
                        break
                t += 1
                n = 0
            n += 1
            if fp:
                if fp0 <= t:
                    fp0 = t + fp
                else:
                    fp1 = t + fp
                fpt = t
            else:
                nft = t
                if isld:
                    ld = t + 1
                if isst:
                    st = t + 1
                if ismac:
                    mac = t + 1
                if isbr:
                    br = t + 1
                if isalu:
                    if alu0 <= t:
                        alu0 = t + 1
                    else:
                        alu1 = t + 1
            for r in dst:
                ready[r] = t + lat
            if not ooo:
                lastwb = t + lat
    return t - start


def improve(out, iters, rng, steps):
    """Simulated annealing over the scheduled order: move one instruction to
    another place between its nearest dependences (physical registers;
    loads and stores of different chunks never alias), keep the result
    with the fewest modelled cycles."""
    ins = []
    for o, reg, _ in out:
        sr = [reg[v] for v in o.src if v in reg]
        dr = [reg[v] for v in o.dst]
        ins.append((o, sr, dr, reg))
    n = len(ins)

    def dep(a, b):      # must a stay before b?
        oa, sa, da, _ = a
        ob, sb, db, _ = b
        return bool(set(da) & set(sb) or set(db) & set(sa) or set(da) & set(db)) or oa.br or ob.br

    regid = {}
    for o, sr, dr, _ in ins:
        for r in sr + dr:
            regid.setdefault(r, len(regid))
    packed = {id(x): (x[0].lat, x[0].fp, x[0].ld, x[0].st, x[0].alu, x[0].mac, x[0].br, x[0].ooo,
                      tuple(regid[r] for r in x[1]), tuple(regid[r] for r in x[2])) for x in ins}
    nreg = len(regid)

    def cost_of(l):
        return fast_cost([packed[id(x)] for x in l], iters, nreg)

    cost = cost_of(ins)
    best = (cost, list(ins))
    temp = 1.0
    for step in range(steps):
        temp = 1.5 * (1 - step / steps) + 0.05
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
        c = cost_of(new)
        if c <= cost or rng.random() < pow(2.718, (cost - c) / temp):
            ins, cost = new, c
            if c < best[0]:
                best = (c, list(new))
    return best[0], [(o, reg, 0) for o, sr, dr, reg in best[1]]


def gen_kernel(D, G, tries):
    best = None
    for keep_mag in (True, False):
        try:
            r = gen_kernel_1(D, G, tries, keep_mag, False)
        except RuntimeError:
            continue
        if best is None or r[1] < best[1]:
            best = r + (keep_mag,)
    if best is None:
        raise RuntimeError('schedule failed D=%d G=%d' % (D, G))
    return gen_kernel_1(D, G, tries, best[2], SEARCH > 0)


def gen_kernel_1(D, G, tries, keep_mag, anneal):
    E = D + G
    if keep_mag and 5 + 2 * E > 26:
        raise RuntimeError
    # physical register plan
    fixed = {'off': 'v0', 'cmax': 'v1', 'm1': 'v2', 'm2': 'v3', 'S': 'v4'}
    nv = 5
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
    fixed['wst'] = free.pop(0)
    for e in range(D):
        fixed['p%d' % e] = free.pop(0)
    K = max(0, min(D, len(free) - 3))
    for e in range(K):
        fixed['q%d' % e] = free.pop(0)
    xpool = free[:4]
    if len(xpool) < 2:
        raise ValueError('out of GPRs')
    used_x = set(v for v in fixed.values() if v[0] == 'x') | set(xpool)
    csx = sorted([r for r in used_x if r in ['x%d' % i for i in range(19, 29)] + ['x30']],
                 key=lambda r: int(r[1:]))
    csx_pairs = [csx[i:i + 2] for i in range(0, len(csx), 2)]
    live_off = 16 * len(csx_pairs) + 64
    frame = live_off + 16
    used_v = set(range(32))

    def block(p2, p1, W=99):
        b = Block()
        u = build_chunk_ops(b, D, G, p2, p1, keep_mag, W, K, live_off)
        if p2 and p1:     # loop control
            b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['n', 'nzcv'], ['n'], lat=3, alu=1))
            br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
            br.after = set(range(len(b.ops) - 1))
            b.ops[-1].p1 = b.ops[-2].p1 = True
        finalize(b, u)
        return b

    rng = random.Random(D * 100 + G)
    blocks = {}

    def sched_best(p2, p1, n, steady=False):
        best = None
        for k in range(n):
            W = (99, 6, 4, 3, 2)[k % 5]
            if (p2, p1, W) not in blocks:
                blocks[p2, p1, W] = block(p2, p1, W)
            b = blocks[p2, p1, W]
            r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if k < 40 else 3.0,
                         res=(2, 3, 4, 6)[k // 5 % 4], fpfirst=k // 20 % 2 == 0,
                         slack=SLACK)
            if r is None:
                continue
            out, m = r
            if steady:
                # cost: cycles of two back-to-back iterations of the body, second one
                lines = [x for x in out]
                cost = steady_cost(lines)
            else:
                cost = m.t
            if best is None or cost < best[0]:
                best = (cost, out)
        if best is None:
            raise RuntimeError('schedule failed D=%d G=%d' % (D, G))
        return best

    def steady_cost(out):
        m = Machine()
        start = 0
        for it in range(3):
            if it == 2:
                start = m.t
            for o, reg, _ in out:
                srcregs = [reg[v] for v in o.src if v in reg]
                dstregs = [reg[v] for v in o.dst]
                t = m.earliest(o, srcregs)
                m.issue(o, t, srcregs, dstregs)
        # include the loop branch cost roughly
        return m.t - start

    pc, pro_out = sched_best(False, True, max(20, tries // 4))
    bc, body_out = sched_best(True, True, tries, steady=True)
    ec, epi_out = sched_best(True, False, max(20, tries // 4))
    if anneal:
        bc, body_out = improve(body_out, 3, rng, SEARCH * len(body_out))
        pc, pro_out = improve(pro_out, 1, rng, SEARCH * len(pro_out) // 4)
        ec, epi_out = improve(epi_out, 1, rng, SEARCH * len(epi_out) // 4)
    name = 'ldpc_a55_%d_%d' % (D, G)
    L = []
    L.append('\t.p2align\t4')
    L.append('\t.globl\t%s' % name)
    L.append('\t.type\t%s, %%function' % name)
    L.append('%s:\t// body %d cycles (model)' % (name, bc))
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
    for o, reg, _ in pro_out:
        L.append(fmt(o, reg))
    L.append('\tmov\t%s, #16' % fixed['xl'])
    L.append('\tsubs\tx5, x5, #1')
    L.append('\tb.eq\t2f')
    L.append('1:')
    for o, reg, _ in body_out:
        L.append(fmt(o, reg))
    L.append('2:')
    for o, reg, _ in epi_out:
        L.append(fmt(o, reg))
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
    out = ['// Generated by tools/gen_ldpc_a55.py; do not edit.',
           '// LDPC row kernels (16 lanes, rows without repeated columns) for AArch64,',
           '// scheduled for the Cortex-A55. See the generator for the interface.',
           '#if defined(__aarch64__) && !defined(NR5G_NO_SIMD)',
           '\t.text']
    import multiprocessing
    with multiprocessing.Pool() as pool:
        res = pool.starmap(gen_kernel, [(D, G, tries) for D, G in KERNELS])
    for (D, G), (L, bc) in zip(KERNELS, res):
        print('D=%d G=%d body %d cycles' % (D, G, bc), file=sys.stderr)
        out += L + ['']
    out.append('#endif')
    out.append('#if defined(__linux__) && defined(__ELF__)')
    out.append('\t.section\t.note.GNU-stack,"",%progbits')
    out.append('#endif')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
