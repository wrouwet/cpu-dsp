"""A list scheduler and simulated annealer for AArch64 code on the
Cortex-A55, against a model of llvm-mca's A55 rules (see docs/design.md):
two instructions per cycle in order; register writes retire in program
order; one q-form ASIMD op per cycle, holding one FP pipe for two cycles,
and only in the first issue slot; immediate shifts take one pipe for one
cycle; one load and one store per cycle. Used by the gen_*_a55.py
generators. With HW set, HwMachine's rules, measured on silicon, are used
instead (gen_ldpc_a55.py).

A Block is a DAG of Ops over named values; values bound in `fixed` live in
that register (loop-carried state, pointers); names starting with 't' are
general-purpose temporaries, all others vector temporaries. An op whose
`redef` names a value redefines it: every earlier reader in list order must
precede it.
"""
import sys

DEBUG = False
HW = False      # True: schedule with HwMachine (rules measured on silicon)
LOOPPRIO = True
SLACK = 0

# mnemonic -> latency, FP pipes (2: q-form op, both pipes; 1: one pipe)
VEC = {'sqsub': (3, 2), 'sqadd': (3, 2), 'uqsub': (3, 2), 'sqabs': (4, 2), 'smin': (2, 2),
       'smax': (2, 2), 'eor': (1, 2), 'sub': (2, 2), 'cmeq': (2, 2), 'bsl': (4, 2),
       'sshr': (2, 1), 'mov': (1, 2), 'and': (1, 2)}

class Op:
    def __init__(s, mn, fmt, dst, src, lat=None, fp=0, ld=0, st=0, alu=0, mac=0, br=0, ooo=False):
        s.mn, s.fmt, s.dst, s.src = mn, fmt, dst, src
        if mn in VEC and lat is None:
            lat, fp = VEC[mn]
        s.lat, s.fp, s.ld, s.st, s.alu, s.mac, s.br, s.ooo = lat, fp, ld, st, alu, mac, br, ooo
        s.blk = 0                # HwMachine: cycles issue is blocked after this op
        s.after = set()          # extra ordering (anti) dependencies: op indices
        s.prio = 0

    def kind(s):
        if s.fp:
            return 'v'
        if s.ld:
            return 'L' if 'q{' in s.fmt else 'l'
        return 'S' if s.st else 'm' if s.mac else 'b' if s.br else 'i' if s.mn == 'ins' else 'a'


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


class HwMachine:
    """Cortex-A55 issue rules as measured on an i.MX 95 (r2p0, 1.8 GHz) with
    probe loops; see docs/design.md. Two instructions per cycle in order, and:
      - one q-form ASIMD op per cycle, only in the first issue slot; a 64-bit
        load, an ALU op or INS from a GPR may follow it in the same cycle,
        LDR Q and vector stores may not;
      - LDR Q takes the load pipe for two cycles, during which no ASIMD op
        issues;
      - STR Q takes one cycle, paired only with a load or ALU op (LDR Q only
        in front of it);
      - an access that is not naturally aligned blocks issue for `blk` more
        cycles (1 for LDR D/X and STR Q, 2 for LDR Q), and no load or store
        issues in the cycle after that;
      - there is no in-order write-back rule: a short-latency op may
        complete before an older long-latency one.
    Op kinds (Op.kind()): v q-form ASIMD, i INS from GPR, L LDR Q, l 64-bit
    or smaller load, S STR Q, a ALU, m multiply-add, b branch."""
    CONFLICT = {frozenset(p) for p in ('v', 'vL', 'vS', 'Si', 'Sm', 'S', 'Li', 'l', 'lL', 'L', 'm', 'b')}

    GAP = 1     # cycles after that during which no load or store issues

    def __init__(s):
        s.t = 0
        s.now = ''           # kinds issued this cycle
        s.vb = s.lb = s.ab = s.mb = 0   # ASIMD / load / everything / load+store blocked until
        s.ready = {}

    @property
    def n(s):
        return len(s.now)

    def earliest(s, o, srcregs):
        k = o.kind()
        t = max([s.t, s.ab] + [s.ready.get(r, 0) for r in srcregs])
        if k in 'vi':
            t = max(t, s.vb)
        if k in 'lL':
            t = max(t, s.lb)
        if k in 'lLS':
            t = max(t, s.mb)
        if t == s.t and (len(s.now) >= 2 or k == 'v' and s.now
                         or k == 'L' and 'S' in s.now or any(frozenset(k + x) in s.CONFLICT for x in s.now)):
            t = max(t + 1, s.vb if k in 'vi' else 0, s.lb if k in 'lL' else 0,
                    s.mb if k in 'lLS' else 0)
        return t

    def issue(s, o, t, srcregs, dstregs):
        k = o.kind()
        if t > s.t:
            s.t, s.now = t, ''
        s.now += k
        if k == 'L':
            s.vb = s.lb = t + 2
        if o.blk:
            s.ab = t + 1 + o.blk
            s.mb = s.ab + s.GAP
        for r in dstregs:
            s.ready[r] = t + o.lat


_HWC = r"""
#include <string.h>
/* HwMachine on packed ops: k kind, lat, blk, 4 sources, 2 destinations (-1: none) */
int hw_cost(const int *op, const int *order, int n, int iters)
{
    int ready[80], t = 0, cnt = 0, vb = 0, lb = 0, ab = 0, mb = 0, start = 0;
    unsigned now = 0;
    enum { V, I, LQ, L, SQ, A, M, B };
    static const unsigned conf[8] = {
        [V] = 255, [I] = 1 << SQ | 1 << LQ, [LQ] = 1 << V | 1 << I | 1 << L | 1 << LQ | 1 << SQ,
        [L] = 1 << L | 1 << LQ, [SQ] = 1 << V | 1 << I | 1 << SQ | 1 << M, [A] = 0, [M] = 1 << M | 1 << SQ, [B] = 1 << B};
    memset(ready, 0, sizeof ready);
    for (int it = 0; it < iters; it++) {
        if (it == iters - 1)
            start = t;
        for (int i = 0; i < n; i++) {
            const int *o = op + 9 * order[i];
            int k = o[0], u = t > ab ? t : ab, r = 0;
            for (int j = 3; j < 7; j++)
                if (o[j] >= 0 && ready[o[j]] > u)
                    u = ready[o[j]];
            if (k <= I) r = vb;
            if (k == LQ || k == L) r = lb;
            if ((k == LQ || k == L || k == SQ) && mb > r) r = mb;
            if (r > u) u = r;
            if (u == t && (cnt >= 2 || (conf[k] & now))) {
                u++;
                if (r > u) u = r;
            }
            if (u > t) { t = u; cnt = 0; now = 0; }
            cnt++;
            now |= 1u << k;
            if (k == LQ) vb = lb = t + 2;
            if (o[2]) { ab = t + 1 + o[2]; mb = ab + 1; }
            for (int j = 7; j < 9; j++)
                if (o[j] >= 0) ready[o[j]] = t + o[1];
        }
    }
    return t - start;
}
"""


def _hw_lib():
    """hw_cost compiled with the host's cc (the annealer calls it ~1e5 times)."""
    import ctypes
    import os
    import subprocess
    import tempfile
    if not hasattr(_hw_lib, 'f'):
        with tempfile.TemporaryDirectory() as d:
            c, so = os.path.join(d, 'hw.c'), os.path.join(d, 'hw.so')
            open(c, 'w').write(_HWC)
            subprocess.run(['cc', '-O2', '-shared', '-fPIC', '-o', so, c], check=True)
            _hw_lib.f = ctypes.CDLL(so).hw_cost
    return _hw_lib.f


def hw_coster(ins, iters, regid):
    """Cost function over permutations (lists of the same ins entries)."""
    import ctypes
    flat = []
    for o, sr, dr, _ in ins:
        a, b = [regid[r] for r in dict.fromkeys(sr)], [regid[r] for r in dr]
        flat += ['viLlSamb'.index(o.kind()), o.lat, o.blk] + a + [-1] * (4 - len(a)) + b + [-1] * (2 - len(b))
    ops = (ctypes.c_int * len(flat))(*flat)
    idx = {id(x): i for i, x in enumerate(ins)}
    order = (ctypes.c_int * len(ins))()
    f = _hw_lib()

    def cost(l):
        order[:] = [idx[id(x)] for x in l]
        return f(ops, order, len(l), iters)
    return cost


def schedule(b, fixed, vpool, xpool, rng, mach=None, jitter=0.0, res=3, fpfirst=True, slack=0,
             borrow=False):
    """List-schedule block b. fixed: value -> phys reg. Returns (order of
    (op, regs-map snapshot)) or None if registers ran out. borrow: a fixed
    vector register is lent to temporaries between the last read of its old
    value and its redefinition."""
    mach = mach or (HwMachine() if HW else Machine())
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
    redef_at, old_left = {}, {}
    if borrow:
        for i, o in enumerate(b.ops):
            rd = getattr(o, 'redef', None)
            if rd in fixed and fixed[rd].startswith('v') and rd not in redef_at:
                redef_at[rd] = i
        for v, i in redef_at.items():
            old_left[v] = {j for j in readers.get(v, ()) if j < i}
            if not old_left[v]:
                freev.append(fixed[v])
    redef_by = {i: v for v, i in redef_at.items()}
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
            if i in redef_by and fixed[redef_by[i]] not in freev and not any(
                    reg.get(v) == fixed[redef_by[i]] and readers.get(v) == {i} for v in o.src):
                continue        # its register is still lent out
            if getattr(o, 'p1', False) and need_v and len(freev) - need_v < res and left_p2:
                continue
            srcregs = [reg[v] for v in o.src if v in reg]
            t = mach.earliest(o, srcregs)
            # an ASIMD op can only lead a cycle: give it the first slot
            lead = 0 if (o.fp or HW or not fpfirst or t > mach.t or mach.n) else 1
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
        for v, left in old_left.items():
            if i in left:
                left.discard(i)
                if not left and redef_at[v] > i:
                    freev.append(fixed[v])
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
        for v in dict.fromkeys(dying):
            (freev if reg[v].startswith('v') else freex).append(reg[v])
        if i in redef_by:
            freev.remove(fixed[redef_by[i]])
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
    if len(out) < n:
        raise RuntimeError('dependence cycle')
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
        d['s%dw' % k] = 'w' + r[1:]
    return '\t' + o.fmt.format(**d)


def sim_cost(ins, iters):
    """Cycles per pass of the instruction list (op, srcregs, dstregs), run
    `iters` times back to back; the last pass is measured."""
    m = HwMachine() if HW else Machine()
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

    if HW:
        cost_of = hw_coster(ins, iters, regid)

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


# ---- store pairing (post-pass on scheduled assembly text) ------------------

_REG = __import__('re')


def _regs_written(ln):
    """Registers an instruction line writes, as ('v'|'x', number)."""
    re = _REG
    t = ln.split('//')[0].strip()
    if not t or t.endswith(':'):
        return set()
    mn, _, ops = t.partition('\t') if '\t' in t else t.partition(' ')
    ops = ops.strip()
    out = set()

    def reg(s):
        m = re.match(r'([vqdsbhxw])(\d+)', s.strip())
        if not m:
            return None
        return ('x' if m.group(1) in 'xw' else 'v', int(m.group(2)))

    args = [a.strip() for a in re.split(r',(?![^\[]*\])(?![^{]*})', ops)] if ops else []
    if mn.startswith('st') or mn.startswith('b') or mn in ('cmp', 'cmn', 'tst', 'ret', 'prfm', 'nop'):
        pass
    elif mn in ('ldp', 'ldnp'):
        out |= {reg(args[0]), reg(args[1])}
    elif mn.startswith('ld'):
        if args and args[0].startswith('{'):
            for r in re.findall(r'v(\d+)', args[0]):
                out.add(('v', int(r)))
        elif args:
            out.add(reg(args[0]))
    elif args:
        out.add(reg(args[0]))
    m = re.search(r'\[(x\d+|sp)[^\]]*\](!|,\s*(#|x))', ops)
    if m and m.group(1) != 'sp':             # pre/post-index writeback
        out.add(('x', int(m.group(1)[1:])))
    if mn in ('subs', 'adds', 'ands', 'cmp', 'cmn', 'tst'):
        out.add(('f', 0))
    out.discard(None)
    return out


def pair_stores(lines):
    """Merge `str qA, [xB, #o]` and `str qC, [xB, #o+16]` of one basic block
    into `stp qA, qC, [xB, #o]` at the position of the later store. The
    first store's register and the base must not be written in between, and
    no load in between may read through the same base at an overlapping
    offset, and no other store through it may overlap (accesses through other bases are assumed not to alias: true for the
    generated kernels, whose stores and loads use distinct buffers). On the
    in-order A55 (llvm-mca) an STP Q takes the store slot of one STR Q; on
    out-of-order cores it halves the store uops."""
    re = _REG
    pat = re.compile(r'^\s*str\s+q(\d+),\s*\[(x\d+)(?:,\s*#(-?\d+))?\]\s*$')
    lpat = re.compile(r'^\s*(?:ld|st)\w*\s.*\[(x\d+)(?:,\s*#(-?\d+))?\]')
    L = list(lines)
    st = {}
    for i, ln in enumerate(L):
        m = pat.match(ln.split('//')[0])
        if m:
            st[i] = (int(m.group(1)), m.group(2), int(m.group(3) or 0))
    used = set()
    for i in sorted(st):
        if i in used:
            continue
        ri, bi, oi = st[i]
        for j in sorted(st):
            if j <= i or j in used:
                continue
            rj, bj, oj = st[j]
            if bj != bi or abs(oj - oi) != 16:
                continue
            lo = min(oi, oj)
            if lo < -1024 or lo > 1008 or ri == rj:
                continue
            ok = True
            for k in range(i + 1, j):
                w = _regs_written(L[k])
                t = L[k].split('//')[0].strip()
                if ('x', int(bi[1:])) in w or ('v', ri) in w or t.endswith(':') or \
                        t.startswith('b') or t.startswith('ret'):
                    ok = False
                    break
                m = lpat.match(L[k].split('//')[0])
                if m and m.group(1) == bi:
                    lo2 = int(m.group(2) or 0)
                    if lo2 < oi + 16 and oi < lo2 + 32:
                        ok = False
                        break
            if not ok:
                continue
            a, b = (ri, rj) if oi < oj else (rj, ri)
            off = ', #%d' % lo if lo else ''
            L[j] = '\tstp\tq%d, q%d, [%s%s]' % (a, b, bi, off)
            L[i] = None
            used |= {i, j}
            break
    return [x for x in L if x is not None]
